"""Register, install and activate a built Brewery release from the controller host."""

import argparse
from contextlib import closing, contextmanager
import fcntl
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sqlite3
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

import release_plan
from release_plan import require


DROP_IN = "99-brewery-release-activation.conf"
STATUS = "/api/releases/activation"
PROTOCOL = "brewery-release-activation-v1"
DBS = ("controller.db", "admin.db")


def say(message, *, error=False):
    """Print if somebody still reads. A closed terminal or pipe changes nothing."""
    try:
        print(message, file=sys.stderr if error else sys.stdout, flush=True)
    except (OSError, ValueError):
        pass


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            write(temp)
            temp.flush()
            os.fsync(temp.fileno())
            name.replace(path)
            sync_dir(path.parent)
        finally:
            name.unlink(missing_ok=True)


def save(path, value):
    atomic_write(path, lambda f: f.write((json.dumps(value, indent=2) + "\n").encode()))


@contextmanager
def lock(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "rb") as file:
        # The controller takes this lock for a moment to see if an activator is alive.
        limit = time.monotonic() + 5
        while True:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > limit:
                    raise
                time.sleep(0.05)
        yield


def systemctl(*args):
    return subprocess.run(
        ["systemctl", "--user", *args], timeout=90, check=True, text=True, stdout=subprocess.PIPE
    ).stdout.strip()


def live_process(unit):
    pid = int(systemctl("show", "-p", "MainPID", "--value", unit))
    require(pid > 0, "Controller service is not running.")
    return Path(f"/proc/{pid}")


def request(port, path, payload=None):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as conn:
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        conn.request("GET" if payload is None else "POST", path, payload, headers)
        with conn.getresponse() as response:
            require(response.status == 200, f"{path} returned HTTP {response.status}.")
            return json.load(response)


def ready(port, id_, timeout, *, exe=None, unit=None):
    limit = time.monotonic() + timeout
    wanted = "ready" if exe is None else "activating"
    error = None
    while time.monotonic() < limit:
        try:
            status = request(port, STATUS)
            if status["id"] == id_ and status["state"] == wanted and status["busy"] is False:
                if exe is None or (live_process(unit) / "exe").readlink() == exe:
                    return
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            http.client.HTTPException,
            subprocess.SubprocessError,
        ) as exc:
            error = exc
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {wanted}.") from error


def history(port, path, key):
    rows, query = [], "?limit=200"
    while True:
        page = request(port, path + query)
        rows += page[key]
        if page["next_cursor"] is None:
            return rows
        query = f"?limit=200&cursor={page['next_cursor']}"


def snapshot(port, directory, label):
    state = request(port, "/api/state")
    # A release with a paged history keeps only the last ended rows in the
    # state and the conversion list. An older release returns all of them.
    paged = "ended_jobs_total" in state
    if paged:
        state["jobs"] = history(port, "/api/jobs", "jobs")
    save(directory / f"state.{label}.json", state)
    save(directory / f"settings.{label}.json", request(port, "/api/settings"))
    save(
        directory / f"conversions.{label}.json",
        history(port, "/api/conversions/history", "conversions")
        if paged
        else request(port, "/api/conversions"),
    )
    tools = request(port, "/mcp", b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}')
    names = {tool["name"] for tool in tools["result"]["tools"]}
    require(
        {"get_state", "get_release_activation", "create_job", "create_conversion"} <= names,
        "The required MCP tools are missing.",
    )
    save(directory / f"mcp.{label}.json", sorted(names))
    state = request(
        port,
        "/mcp",
        b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":'
        b'{"name":"get_state","arguments":{"capabilities_only":true}}}',
    )["result"]
    require(
        not state["isError"] and isinstance(state["structuredContent"]["capabilities"], dict),
        "MCP get_state did not return capabilities.",
    )
    save(directory / f"mcp-state.{label}.json", state["structuredContent"])


def kept(old, new):
    """Every recorded field keeps its value. A new release can add fields."""
    if isinstance(old, dict):
        return isinstance(new, dict) and all(k in new and kept(v, new[k]) for k, v in old.items())
    if isinstance(old, list):
        return isinstance(new, list) and len(old) == len(new) and all(map(kept, old, new))
    return old == new


def verify(directory, label):
    def before_after(name):
        return [json.loads((directory / f"{name}.{tag}.json").read_text()) for tag in ("before", label)]

    old, new = before_after("state")
    for kind, fields in (
        ("jobs", ("state", "kind")),
        ("models", ("kind", "host", "path", "sha256")),
        ("prompts", ("name", "text")),
    ):

        def records(state):
            return {row["id"]: tuple(row.get(field) for field in fields) for row in state[kind]}

        require(records(old) == records(new), f"State check did not preserve {kind}.")
    require(
        isinstance(new["event_cursor"], int) and new["event_cursor"] >= old["event_cursor"],
        "The event cursor moved backwards.",
    )
    require(
        isinstance(new["capabilities"], dict) and isinstance(new["hosts"], list),
        "The state response has no host capabilities.",
    )
    old, new = before_after("settings")
    fields = (
        "revision",
        "benchmark_targets",
        "enabled_suites",
        "baseline_endpoints",
        "evaluation_enabled",
        "saved_profile",
    )
    new_hosts = {row["id"]: row for row in new["hosts"]}
    require(kept(old["trace"], new["trace"]), "Trace settings changed.")
    for row in old["hosts"]:
        host = row["id"]
        require(
            host in new_hosts and all(row.get(k) == new_hosts[host].get(k) for k in fields),
            f"Worker settings changed: {host}.",
        )
    old, new = before_after("conversions")
    new_rows = {row["id"]: row for row in new}
    require(
        len(old) == len(new) and all(row["id"] in new_rows and kept(row, new_rows[row["id"]]) for row in old),
        "Conversion records changed.",
    )
    old, new = before_after("mcp")
    require(set(old) <= set(new), "The MCP list lost existing tools.")


def settings_kept(before, after):
    """Every saved worker setting of the old database is still there."""

    def saved(path):
        if not path.is_file():
            return {}
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='infra_host_policy'").fetchone():
                return {}
            return {
                worker: json.loads(body).get("lanes", {})
                for worker, body in db.execute("SELECT worker, body FROM infra_host_policy")
            }

    new = saved(after)
    for worker, lanes in saved(before).items():
        require(not lanes or kept(lanes, new.get(worker, {})), f"Saved worker settings were lost: {worker}.")


def backup(data, directory):
    with lock(data / "controller.lock"):
        for name in DBS:
            db = data / name
            if db.is_file():
                with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as source:
                    with closing(sqlite3.connect(directory / name.replace(".db", ".before.db"))) as dest:
                        source.backup(dest)
        require((directory / "controller.before.db").is_file(), "No controller database backup.")
        sync_dir(directory)


def restore(data, directory):
    with lock(data / "controller.lock"):
        for name in DBS:
            source = directory / name.replace(".db", ".before.db")
            for suffix in ("-wal", "-shm", "-journal"):
                (data / (name + suffix)).unlink(missing_ok=True)
            if source.exists():
                with source.open("rb") as file:
                    atomic_write(data / name, lambda f: shutil.copyfileobj(file, f))
            else:
                (data / name).unlink(missing_ok=True)
        sync_dir(data)


def show(unit, name):
    return systemctl("show", "-p", name, "--value", unit)


def exec_argv(unit):
    value = show(unit, "ExecStart")
    require(value.count("argv[]=") == 1, f"{unit} must have exactly one ExecStart.")
    return value.split("argv[]=", 1)[1].split(" ; ignore_errors=", 1)[0].split()


def config_home():
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def drop_ins(unit):
    """The drop-ins of this unit that belong to this user."""
    own = config_home() / "systemd/user" / f"{unit}.d"
    return [path for text in show(unit, "DropInPaths").split() if (path := Path(text)).parent == own]


def read_env(path):
    try:
        return release_plan.environment_lines(Path(path).read_text())
    except OSError:
        return {}


def unit_environment(unit):
    """The environment that systemd gives the next start of the unit."""
    env = dict(row.partition("=")[::2] for row in shlex.split(show(unit, "Environment")))
    # "path (ignore_errors=no)" for each file.
    for path in re.findall(r"(?m)^(.*?) \(ignore_errors=(?:yes|no)\)$", show(unit, "EnvironmentFiles")):
        env.update(read_env(path))
    return env


def process_environment(proc):
    return dict(
        os.fsdecode(row).partition("=")[::2] for row in (proc / "environ").read_bytes().split(b"\0") if row
    )


def pairs(values, option):
    result = {}
    for item in values:
        name, separator, value = item.partition("=")
        require(separator and name and value.startswith("/"), f"{option} takes NAME=/absolute/path.")
        result[name] = value
    return result


def drop_in_text(sections, service):
    sections = {name: list(lines) for name, lines in sections.items()}
    sections["[Service]"] = service + sections.get("[Service]", [])
    return "# Written by release_activation.py. Do not edit.\n" + "".join(
        f"{name}\n" + "".join(f"{line}\n" for line in lines) for name, lines in sections.items()
    )


def supersede(unit, replaced, places):
    """The drop-ins to move away, what survives them, and what blocks the move."""
    moved, sections, names, problems = [], {}, [], []
    for path in drop_ins(unit):
        moves, found, kept_lines, issues = release_plan.superseded(
            path.read_text(), replaced, read_env, places.problem
        )
        if not moves and path.name != DROP_IN:
            continue
        moved.append(path)
        problems += [f"{path.name}: {issue}" for issue in issues]
        names += [name for name in found if name not in names]
        for section, lines in kept_lines.items():
            sections.setdefault(section, []).extend(lines)
    return moved, sections, names, problems


class Plan:
    """Everything that the activation changes, decided before it changes anything."""

    def __init__(self, args, data, source, directory_name):
        self.args, self.data, self.source = args, data, source
        self.unit = args.unit
        self.revision, self.checks = release_plan.release_identity(source)
        root = args.install_root.resolve()
        self.release = root / self.revision
        self.directory = self.release / "activation" / directory_name
        self.binary = self.release / "bin/brewery"
        home = Path.home()
        stable = [
            data,
            config_home() / "model-brewery",
            home / ".local/state/model-brewery-lan",
            home / ".local/lib/model-brewery",
            home / ".local/share/model-brewery",
        ]
        if runtime := os.environ.get("XDG_RUNTIME_DIR"):
            stable.append(runtime)
        for path in args.external:
            require(path.is_absolute(), "--external takes an absolute directory.")
        self.places = release_plan.Places(self.release, root, map(str, stable + args.external))
        sets = pairs(args.set, "--set")
        rebinds = []
        for item in args.rebind:
            old, separator, new = item.partition("=")
            require(separator and old.startswith("/") and new.startswith("/"), "--rebind takes /OLD=/NEW.")
            rebinds.append((old, new))
        self.proc = live_process(self.unit)
        running = process_environment(self.proc)
        require(
            running.get("BREWERY_DATA") == str(data)
            and running.get("BREWERY_LISTEN") == f"127.0.0.1:{args.port}",
            "Unit, port, and data must match the running controller.",
        )
        self.enabled = running.get("BREWERY_RELEASE_ACTIVATION") == "1"
        self.previous = (self.proc / "exe").readlink()
        self.current = unit_environment(self.unit)
        drops = set(args.drop)

        planner = release_plan.Planner(self.places, self.checks, rebinds, sets, source)
        final, self.bound = planner.environment(self.current, drops)
        self.files = {}
        config = sets.get(release_plan.CONFIG)
        if config is None and args.dispatch_config:
            config = str(args.dispatch_config.resolve(strict=True))
        if config is None and "dispatch.json" in self.checks:
            config = str(self.release / "dispatch.json")
        if config is None and release_plan.CONFIG not in drops:
            config = self.current.get(release_plan.CONFIG)
        if config:
            self.bound[release_plan.CONFIG], self.files = planner.dispatch_config(config, str(self.directory))
        final.update(self.bound)

        # ExecStart keeps its form: with the workflow lock, or plain.
        argv = exec_argv(self.unit)
        flock = argv[:3] == ["/usr/bin/flock", "--exclusive", "--no-fork"] and len(argv) == 5
        require(
            (flock or len(argv) == 1) and os.path.realpath(argv[-1]) == str(self.previous),
            "ExecStart must run the live controller: alone, or after "
            "/usr/bin/flock --exclusive --no-fork <lock>.",
        )
        self.command = argv[:-1] + [str(self.binary)]
        require(
            all(re.fullmatch(r"-{0,2}[A-Za-z0-9_./-]+", part) for part in self.command),
            "Use systemd paths without spaces or special characters.",
        )

        replaced = set(release_plan.BINDINGS) | set(release_plan.DIGESTS) | set(self.bound) | drops
        self.moved, sections, names, problems = supersede(self.unit, replaced, self.places)
        service = [
            "ExecStart=",
            "ExecStart=" + " ".join(self.command),
            f"WorkingDirectory={self.release}",
            f"EnvironmentFile={self.directory}/release.env",
            "Environment=BREWERY_RELEASE_ACTIVATION=1",
        ]
        service += [
            f"Environment={release_plan.quote(name, self.current[name])}"
            for name in names
            if name in self.current and name != "BREWERY_RELEASE_ACTIVATION"
        ]
        if drops:
            service.append("UnsetEnvironment=" + " ".join(sorted(drops)))
        self.drop = drop_in_text(sections, service)
        self.drops = drops
        self.final = final
        self.refusals = planner.refusals + problems
        self.bridge = self.bridge_plan() if args.bridge_unit else None

    def bridge_plan(self):
        argv = exec_argv(self.args.bridge_unit)
        require(
            "serve" in argv and "--socket" in argv,
            f"{self.args.bridge_unit} does not run the supervisor bridge.",
        )
        base, index = [], 0
        while index < len(argv):
            if argv[index] in ("--exe", "--data-dir"):
                index += 2
                continue
            base.append(argv[index])
            index += 1
        # The new release and one rollback. Nothing older stays trusted.
        serve = base + ["--data-dir", str(self.data), "--exe", str(self.binary), "--exe", str(self.previous)]
        moved, sections, names, problems = supersede(self.args.bridge_unit, set(), self.places)
        self.refusals += problems
        environment = unit_environment(self.args.bridge_unit)
        service = ["ExecStart=", "ExecStart=" + " ".join(serve)]
        service += [f"Environment={release_plan.quote(name, environment[name])}" for name in names]
        return {"argv": serve, "moved": moved, "drop": drop_in_text(sections, service)}

    def table(self):
        lines = [
            f"Release {self.revision}",
            f"  source    {self.source}",
            f"  installed {self.release}",
            f"  previous  {self.previous}",
            "",
            "Binding table (variable: now -> after):",
        ]
        for name in sorted(set(self.current) | set(self.final) | self.drops):
            if not name.startswith("BREWERY_"):
                continue
            old, new = self.current.get(name), self.final.get(name)
            if old != new:
                lines.append(f"  {name}: {old or '(unset)'} -> {new or '(unset)'}")
            elif str(new).startswith("/"):
                lines.append(f"  {name}: {new} (kept)")
        lines.append(f"ExecStart: {' '.join(self.command)}")
        for path, config in self.files.items():
            lines.append(f"Writes {path}")
            for host, entry in config.get("hosts", {}).items():
                if entry.get("local") is True:
                    lines.append(f"  {host}: worker={entry.get('worker')} config={entry.get('config')}")
        lines.append(
            f"Moves {len(self.moved)} drop-ins of {self.unit} to the backup: "
            + " ".join(path.name for path in self.moved)
        )
        if self.bridge:
            lines.append("Bridge: " + " ".join(self.bridge["argv"]))
            lines.append("Moves bridge drop-ins: " + " ".join(path.name for path in self.bridge["moved"]))
        if not self.enabled:
            lines.append("NOTE: the running controller has no BREWERY_RELEASE_ACTIVATION=1.")
        if self.refusals:
            lines += ["", "Refused:"] + [f"  {line}" for line in dict.fromkeys(self.refusals)]
            lines.append(
                "For each path: put the file in the release, or pass --rebind OLD=NEW, "
                "--set NAME=PATH, --drop NAME or --external DIRECTORY (see OPERATOR.md)."
            )
        return "\n".join(lines)


def status_of_bridge(plan):
    """Ask the supervisor, with the bridge's own arguments, which controller it trusts."""
    argv = list(plan.bridge["argv"])
    index = argv.index("--socket")
    del argv[index : index + 2]
    argv[argv.index("serve")] = "status"
    env = {**os.environ, **unit_environment(plan.args.bridge_unit)}
    result = subprocess.run(argv, capture_output=True, text=True, timeout=15, env=env)
    return result.stdout.strip() if result.returncode == 0 else None


def front_status(args):
    context = (
        ssl.create_default_context(cafile=args.front_ca) if args.front_url.startswith("https:") else None
    )
    handlers = [urllib.request.ProxyHandler({})]
    if context:
        handlers.append(urllib.request.HTTPSHandler(context=context))
    with urllib.request.build_opener(*handlers).open(args.front_url, timeout=10) as response:
        require(
            response.status == 200 and "event_cursor" in json.load(response),
            "The front does not return the controller state.",
        )


def check_front(plan, timeout):
    """The path that the operator uses: bridge trust, then the gateway."""
    if not plan.bridge:
        return
    limit = time.monotonic() + timeout
    error = None
    while time.monotonic() < limit:
        try:
            require(
                status_of_bridge(plan) == f"127.0.0.1:{plan.args.port}",
                "The bridge does not trust the running controller.",
            )
            front_status(plan.args)
            return
        except (
            OSError,
            ValueError,
            RuntimeError,
            http.client.HTTPException,
            subprocess.SubprocessError,
        ) as exc:
            error = exc
        time.sleep(0.2)
    raise RuntimeError(f"LAN front check failed: {error}")


def move_aside(paths, backup_dir):
    """Copy every file first. The backup directory exists only when it is complete."""
    backup_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=backup_dir.parent))
    for path in paths:
        atomic_write(stage / path.name, lambda f: f.write(path.read_bytes()))
    stage.rename(backup_dir)
    sync_dir(backup_dir.parent)
    for path in paths:
        path.unlink()


def restore_drop_ins(unit, backup_dir):
    """Put back the drop-ins of before. Safe to run when nothing was moved."""
    own = config_home() / "systemd/user" / f"{unit}.d"
    if not backup_dir.is_dir():
        return
    saved = list(backup_dir.iterdir())
    (own / DROP_IN).unlink(missing_ok=True)
    for path in saved:
        atomic_write(own / path.name, lambda f: f.write(path.read_bytes()))
    sync_dir(own)


def write_drop_in(unit, text):
    own = config_home() / "systemd/user" / f"{unit}.d"
    own.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_write(own / DROP_IN, lambda f: f.write(text.encode()))


def switch_bridge(plan):
    unit = plan.args.bridge_unit
    move_aside(plan.bridge["moved"], plan.directory / "dropins" / unit)
    write_drop_in(unit, plan.bridge["drop"])
    systemctl("daemon-reload")
    # A drop-in that sorts later would hide the new trust list.
    require(exec_argv(unit) == plan.bridge["argv"], f"Another drop-in of {unit} sets ExecStart.")
    systemctl("restart", unit)


def restore_bridge(plan):
    unit = plan.args.bridge_unit
    restore_drop_ins(unit, plan.directory / "dropins" / unit)
    systemctl("daemon-reload")
    systemctl("restart", unit)


def activate(args, data, source, receipt):
    id_ = str(uuid.uuid4())
    plan = Plan(args, data, source, id_)
    say(plan.table())
    require(not plan.refusals, "The release cannot take over every path. See 'Refused' above.")
    require(plan.enabled, "Set BREWERY_RELEASE_ACTIVATION=1 on the controller first.")
    unit, port, binary, previous = plan.unit, args.port, plan.binary, plan.previous
    proc, directory = plan.proc, plan.directory
    phase = request(port, STATUS)["state"]
    require(
        phase in ("idle", "succeeded", "rolled_back", "aborted", "ready", "draining"),
        f"Cannot register an activation in state {phase}.",
    )
    require(binary != previous, "This release is already active.")
    release_plan.install(source, plan.release, plan.checks, verified_source=True)
    directory.mkdir(mode=0o700, parents=True)
    for path, config in plan.files.items():
        save(Path(path), config)
    atomic_write(
        directory / "release.env",
        lambda f: f.write("".join(f"{name}={value}\n" for name, value in plan.bound.items()).encode()),
    )
    atomic_write(directory / "standby.next.conf", lambda f: f.write(plan.drop.encode()))
    atomic_write(directory / "bindings.txt", lambda f: f.write(plan.table().encode()))

    def record(state, message):
        status = {"id": id_, "release": plan.revision, "state": state, "message": message}
        # The receipt decides what the controller does: save it before anything can fail.
        save(receipt, status)
        save(directory / "status.json", status)
        say(f"{id_} {state}: {message}")

    registered = False
    bridge_changed = False
    cutover = False
    candidate_may_have_written = False
    backup_dir = directory / "dropins" / unit
    try:
        # Verify without giving the candidate access to the live data or port.
        with tempfile.TemporaryDirectory(dir=directory) as isolated:
            probe = subprocess.run(
                [binary, "--release-activation-protocol"],
                timeout=15,
                check=True,
                capture_output=True,
                text=True,
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": isolated,
                    "BREWERY_DATA": isolated,
                    "BREWERY_LISTEN": "127.0.0.1:0",
                    "TOKIO_WORKER_THREADS": "2",
                },
            )
        require(probe.stdout.strip() == PROTOCOL, "Candidate does not support queued activation.")
        # A front that is broken now must not cause a rollback after the drain.
        if plan.bridge:
            front_status(args)
            bridge_changed = True
            switch_bridge(plan)
            check_front(plan, args.startup_timeout)
        registered = True
        record("draining", "Waiting for admitted work to finish.")
        ready(port, id_, args.drain_timeout)
        record("activating", "The controller is idle. Saving state and switching releases.")
        snapshot(port, directory, "before")
        require(
            live_process(unit) == proc and (proc / "exe").readlink() == previous,
            "The controller process changed during the drain.",
        )
        cutover = True
        systemctl("stop", unit)
        backup(data, directory)
        # The drain can last a day: check the files again just before they run.
        require(
            release_plan.release_identity(plan.release)[1] == plan.checks,
            "The installed release changed during the drain.",
        )
        move_aside(plan.moved, backup_dir)
        write_drop_in(unit, plan.drop)
        systemctl("daemon-reload")
        require(exec_argv(unit) == plan.command, f"Another drop-in of {unit} sets ExecStart.")
        candidate_may_have_written = True
        systemctl("start", unit)
        ready(port, id_, args.startup_timeout, exe=binary, unit=unit)
        active = process_environment(live_process(unit))
        require(
            all(active.get(name) == value for name, value in plan.bound.items()),
            "The running controller differs from the release.",
        )
        for name, value in active.items():
            if name.startswith("BREWERY_") and value.startswith("/"):
                require(not (reason := plan.places.problem(value)), f"{name}: {value}: {reason}.")
        check_front(plan, args.startup_timeout)
        snapshot(port, directory, "after")
        verify(directory, "after")
        settings_kept(directory / "admin.before.db", data / "admin.db")
        record("succeeded", "Release is active. State, settings, MCP and front checks passed.")
    except (Exception, KeyboardInterrupt) as exc:
        say(f"Activation error: {exc}. Evidence: {directory}", error=True)
        if registered and receipt.exists():
            published = json.loads(receipt.read_text())
            if published["id"] == id_ and published["state"] == "succeeded":
                # Once writes reopen, restoring an old DB would lose new work.
                raise
        if not cutover:
            if bridge_changed:
                restore_bridge(plan)
            if registered:
                record("aborted", "Activation stopped before the release changed.")
        else:
            try:
                systemctl("stop", unit)
                if candidate_may_have_written:
                    restore(data, directory)
                restore_drop_ins(unit, backup_dir)
                systemctl("daemon-reload")
                systemctl("reset-failed", unit)
                systemctl("start", unit)
                ready(port, id_, args.startup_timeout, exe=previous, unit=unit)
                if bridge_changed:
                    restore_bridge(plan)
                snapshot(port, directory, "rollback")
                verify(directory, "rollback")
                record("rolled_back", "Checks failed. The previous release and records are active.")
            except (Exception, KeyboardInterrupt) as rollback:
                say(f"Rollback error: {rollback}. Evidence: {directory}", error=True)
                record("rollback_failed", "Rollback needs operator repair. New work is blocked.")
        raise
    # A convenience for the INSTALL.md layout. No unit reads it after activation.
    link = args.install_root.resolve().parent / "current"
    if link.is_symlink():
        temporary = link.with_name(f".current-{id_}")
        temporary.symlink_to(plan.release)
        temporary.replace(link)


def main():
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True, help="User systemd controller unit")
    parser.add_argument("--data", required=True, type=Path, help="Running controller data directory")
    parser.add_argument("--port", required=True, type=int, help="Running controller loopback port")
    front = parser.add_mutually_exclusive_group(required=True)
    front.add_argument("--bridge-unit", help="User unit of the gateway bridge to repoint")
    front.add_argument("--no-bridge", action="store_true", help="This host has no gateway")
    parser.add_argument("--front-url", help="https://HOST:8443/api/state through the gateway")
    parser.add_argument("--front-ca", help="CA certificate of the gateway")
    parser.add_argument(
        "--install-root",
        type=Path,
        default=data_home / "model-brewery/releases",
        help="Releases are installed to <root>/<revision>",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Use this path for a variable that the release does not contain",
    )
    parser.add_argument(
        "--drop",
        action="append",
        default=[],
        metavar="NAME",
        help="Remove this variable: turn its feature off",
    )
    parser.add_argument(
        "--rebind",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Replace a path prefix in the environment and worker files",
    )
    parser.add_argument(
        "--external",
        action="append",
        default=[],
        type=Path,
        metavar="DIRECTORY",
        help="A stable directory outside releases, for models or staged workers",
    )
    parser.add_argument(
        "--dispatch-config", type=Path, help="Host list to use. Default: the release, else the running one"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and change nothing")
    parser.add_argument("--drain-timeout", type=int, default=86400, help="Drain time limit in seconds")
    parser.add_argument("--startup-timeout", type=int, default=90, help="Startup time limit in seconds")
    parser.add_argument("release", type=Path, help="Built release with REVISION and SHA256SUMS")
    args = parser.parse_args()
    units = [args.unit] + ([args.bridge_unit] if args.bridge_unit else [])
    if (
        not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.service", unit) for unit in units)
        or not 1 <= args.port <= 65535
        or min(args.drain_timeout, args.startup_timeout) < 1
    ):
        parser.error("Use a service unit name, a valid port and positive time limits.")
    if bool(args.bridge_unit) != bool(args.front_url):
        parser.error("Give --front-url with --bridge-unit, and not without it.")
    os.umask(0o077)

    stop_signals = [signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT]

    def interrupted(_signum, _frame):
        # Recovery must finish: a second signal does not stop it.
        for number in stop_signals:
            signal.signal(number, signal.SIG_IGN)
        raise KeyboardInterrupt("activation interrupted")

    for number in stop_signals:
        # nohup asked to ignore the hang-up: keep running then.
        if signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, interrupted)
    try:
        data = args.data.resolve(strict=True)
        require(
            data.is_dir()
            and data.stat().st_uid == os.getuid()
            and stat.S_IMODE(data.stat().st_mode) == 0o700,
            "Set the controller data directory owner to this user and mode to 0700.",
        )
        release = args.release.resolve(strict=True)
        if args.dry_run:
            plan = Plan(args, data, release, "dry-run")
            say(plan.table())
            say("Dry run: nothing changed.")
            return 1 if plan.refusals else 0
        with lock(data / "release-activation.lock"):
            activate(args, data, release, data / "release-activation.json")
    except (Exception, KeyboardInterrupt) as exc:
        say(f"Cannot complete release activation: {exc}", error=True)
        return 1
    return 0


if __name__ == "__main__":
    status = main()
    # Python flushes again at exit. A closed pipe must not change the exit code.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())
    sys.exit(status)
