"""Register and activate a built Brewery release from the controller host."""

import argparse
from contextlib import closing, contextmanager
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import uuid


DROP_IN = "99-brewery-release-activation.conf"
STATUS = "/api/releases/activation"
PROTOCOL = "brewery-release-activation-v1"
DBS = ("controller.db", "admin.db")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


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
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def systemctl(*args):
    return subprocess.run(["systemctl", "--user", *args], timeout=90, check=True,
                          text=True, stdout=subprocess.PIPE).stdout.strip()


def live_process(unit):
    pid = int(systemctl("show", "-p", "MainPID", "--value", unit))
    require(pid > 0, "Controller service is not running.")
    return Path(f"/proc/{pid}")


def request(port, path, payload=None):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as conn:
        headers = {"Accept": "application/json, text/event-stream",
                   "Content-Type": "application/json"}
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
        except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException,
                subprocess.SubprocessError) as exc:
            error = exc
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {wanted}.") from error


def release_identity(release, *, workbench=False):
    revision = (release / "REVISION").read_text().strip()
    require(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision),
            "REVISION must be a Git commit SHA.")
    checks = {}
    for line in (release / "SHA256SUMS").read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *]([A-Za-z0-9_./-]+)", line)
        require(match, "Invalid SHA256SUMS line.")
        digest, name = match.groups()
        path = release / name
        require(not Path(name).is_absolute() and path.resolve(strict=True) == path
                and path.is_relative_to(release) and path.is_file() and name not in checks,
                "SHA256SUMS entries must name distinct regular files inside the release.")
        with path.open("rb") as file:
            require(hashlib.file_digest(file, "sha256").hexdigest() == digest,
                    f"Checksum does not match: {name}")
        checks[name] = digest
    binary = release / "bin/brewery"
    require("bin/brewery" in checks and os.access(binary, os.X_OK)
            and binary.stat().st_uid == os.getuid() and not binary.stat().st_mode & 0o022,
            "Use a known executable with a checksum and no group or other write permission.")
    bindings = ""
    if workbench:
        require({"bin/brewery-dispatch", "web/dist/index.html", "dispatch.json"} <= checks.keys(),
                "Workbench activation requires checked web, dispatcher and host configuration.")
        require(os.access(release / "bin/brewery-dispatch", os.X_OK),
                "The dispatcher is not executable.")
        bindings = (f"BREWERY_WEB_DIST={release}/web/dist\n"
                    f"BREWERY_DISPATCH={release}/bin/brewery-dispatch\n"
                    f"BREWERY_DISPATCH_CONFIG={release}/dispatch.json\n")
    return revision, binary, bindings


def snapshot(port, directory, label):
    for path, name in (("/api/state", "state"), ("/api/settings", "settings"),
                       ("/api/conversions", "conversions")):
        save(directory / f"{name}.{label}.json", request(port, path))
    tools = request(port, "/mcp", b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}')
    names = {tool["name"] for tool in tools["result"]["tools"]}
    require({"get_state", "get_release_activation", "create_job", "create_conversion"} <= names,
            "The required MCP tools are missing.")
    save(directory / f"mcp.{label}.json", sorted(names))
    state = request(port, "/mcp",
                    b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":'
                    b'{"name":"get_state","arguments":{"capabilities_only":true}}}')["result"]
    require(not state["isError"] and isinstance(state["structuredContent"]["capabilities"], dict),
            "MCP get_state did not return capabilities.")
    save(directory / f"mcp-state.{label}.json", state["structuredContent"])


def verify(directory, label):
    def before_after(name):
        return [json.loads((directory / f"{name}.{tag}.json").read_text())
                for tag in ("before", label)]

    old, new = before_after("state")
    for kind, fields in (("jobs", ("state", "kind")), ("models", ("kind", "host", "path", "sha256")),
                         ("prompts", ("name", "text"))):
        def records(state):
            return {row["id"]: tuple(row.get(field) for field in fields) for row in state[kind]}

        require(records(old) == records(new), f"State check did not preserve {kind}.")
    require(isinstance(new["event_cursor"], int) and new["event_cursor"] >= old["event_cursor"],
            "The event cursor moved backwards.")
    require(isinstance(new["capabilities"], dict) and isinstance(new["hosts"], list),
            "The state response has no host capabilities.")
    old, new = before_after("settings")
    fields = ("revision", "benchmark_targets", "enabled_suites", "baseline_endpoints",
              "evaluation_enabled", "saved_profile")
    new_hosts = {row["id"]: row for row in new["hosts"]}
    require(old["trace"] == new["trace"], "Trace settings changed.")
    for row in old["hosts"]:
        host = row["id"]
        require(host in new_hosts and all(row.get(k) == new_hosts[host].get(k) for k in fields),
                f"Worker settings changed: {host}.")
    old, new = before_after("conversions")
    require(old == new, "Conversion records changed.")
    old, new = before_after("mcp")
    require(set(old) <= set(new), "The MCP list lost existing tools.")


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


def activate(args, data, release, receipt):
    unit = args.unit
    port = args.port
    proc = live_process(unit)
    env = dict(row.split(b"=", 1) for row in (proc / "environ").read_bytes().split(b"\0")
               if b"=" in row)
    require(env.get(b"BREWERY_RELEASE_ACTIVATION") == b"1"
            and env.get(b"BREWERY_LISTEN") == f"127.0.0.1:{port}".encode()
            and env.get(b"BREWERY_DATA") == os.fsencode(data),
            "Unit, port, and data must match the running activation-enabled controller.")
    previous = (proc / "exe").readlink()
    phase = request(port, STATUS)["state"]
    require(phase in ("idle", "succeeded", "rolled_back", "aborted", "ready", "draining"),
            f"Cannot register an activation in state {phase}.")
    revision, binary, bindings = release_identity(release, workbench=args.workbench)
    require(binary != previous, "This release is already active.")
    config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    dropdir = config / "systemd/user" / f"{unit}.d"
    drop = dropdir / DROP_IN
    workflow = args.workflow_lock.resolve(strict=True)
    require(all(re.fullmatch(r"/[A-Za-z0-9_./-]+", str(path)) for path in (binary, workflow)),
            "Use systemd paths without spaces or special characters.")
    command = "/usr/bin/flock --exclusive --no-fork"
    start = systemctl("show", "-p", "ExecStart", "--value", unit)
    require(f"argv[]={command} {workflow} {previous} ;" in start,
            "Running unit must use the given workflow lock and flock --no-fork.")
    dropdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    old_drop = drop.read_bytes() if drop.exists() else None
    id_ = str(uuid.uuid4())
    directory = release / "activation" / id_
    directory.mkdir(mode=0o700, parents=True)
    if old_drop is not None:
        atomic_write(directory / "standby.before.conf", lambda f: f.write(old_drop))
    # EnvironmentFile takes precedence over Environment lines in other drop-ins.
    # Keep the old files untouched so restoring the old managed drop-in rolls back all paths.
    extra = ""
    if bindings:
        env_file = directory / "workbench.env"
        atomic_write(env_file, lambda f: f.write(bindings.encode()))
        extra = f"EnvironmentFile={env_file}\n"
    next_drop = ("[Service]\nExecStart=\n"
                 f"ExecStart={command} {workflow} {binary}\n"
                 f"Environment=BREWERY_RELEASE_ACTIVATION=1\n{extra}").encode()
    atomic_write(directory / "standby.next.conf", lambda f: f.write(next_drop))

    def record(state, message):
        status = {"id": id_, "release": revision, "state": state, "message": message}
        save(directory / "status.json", status)
        print(f"{id_} {state}: {message}", flush=True)
        save(receipt, status)

    cutover = False
    candidate_may_have_written = False
    try:
        # Verify without giving the candidate access to the live data or port.
        with tempfile.TemporaryDirectory(dir=directory) as isolated:
            probe = subprocess.run([binary, "--release-activation-protocol"], timeout=15,
                                   check=True, capture_output=True, text=True,
                                   env={"PATH": "/usr/bin:/bin", "HOME": isolated,
                                        "BREWERY_DATA": isolated, "BREWERY_LISTEN": "127.0.0.1:0",
                                        "TOKIO_WORKER_THREADS": "2"})
        require(probe.stdout.strip() == PROTOCOL, "Candidate does not support queued activation.")
        record("draining", "Waiting for admitted work to finish.")
        ready(port, id_, args.drain_timeout)
        record("activating", "The controller is idle. Saving state and switching releases.")
        snapshot(port, directory, "before")
        require(live_process(unit) == proc and (proc / "exe").readlink() == previous,
                "The controller process changed during the drain.")
        cutover = True
        systemctl("stop", unit)
        backup(data, directory)
        atomic_write(drop, lambda f: f.write(next_drop))
        systemctl("daemon-reload")
        candidate_may_have_written = True
        systemctl("start", unit)
        ready(port, id_, args.startup_timeout, exe=binary, unit=unit)
        if bindings:
            active = (live_process(unit) / "environ").read_bytes().split(b"\0")
            require(all(line.encode() in active for line in bindings.splitlines()),
                    "The running web, dispatcher or host configuration differs from the release.")
        snapshot(port, directory, "after")
        verify(directory, "after")
        record("succeeded", "Release is active. State, settings and MCP checks passed.")
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Activation error: {exc}. Evidence: {directory}", file=sys.stderr, flush=True)
        if receipt.exists():
            published = json.loads(receipt.read_text())
            if published["id"] == id_ and published["state"] == "succeeded":
                # Once writes reopen, restoring an old DB would lose new work.
                raise
        if not cutover:
            record("aborted", "Activation stopped before the release changed.")
        else:
            try:
                systemctl("stop", unit)
                if candidate_may_have_written:
                    restore(data, directory)
                if old_drop is not None:
                    atomic_write(drop, lambda f: f.write(old_drop))
                else:
                    drop.unlink(missing_ok=True)
                    sync_dir(dropdir)
                systemctl("daemon-reload")
                systemctl("reset-failed", unit)
                systemctl("start", unit)
                ready(port, id_, args.startup_timeout, exe=previous, unit=unit)
                snapshot(port, directory, "rollback")
                verify(directory, "rollback")
                record("rolled_back", "Checks failed. The previous release and records are active.")
            except (Exception, KeyboardInterrupt) as rollback:
                print(f"Rollback error: {rollback}. Evidence: {directory}", file=sys.stderr, flush=True)
                record("rollback_failed", "Rollback needs operator repair. New work is blocked.")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True, help="User systemd controller unit")
    parser.add_argument("--workbench", action="store_true",
                        help="Also switch to the checked web/dist, bin/brewery-dispatch and dispatch.json")
    parser.add_argument("--data", required=True, type=Path, help="Running controller data directory")
    parser.add_argument("--port", required=True, type=int, help="Running controller loopback port")
    parser.add_argument("--workflow-lock", required=True, type=Path, help="Existing standby flock file")
    parser.add_argument("--drain-timeout", type=int, default=86400, help="Drain time limit in seconds")
    parser.add_argument("--startup-timeout", type=int, default=90, help="Startup time limit in seconds")
    parser.add_argument("release", type=Path, help="Built release with REVISION, SHA256SUMS, bin/brewery")
    args = parser.parse_args()
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.service", args.unit)
            or not 1 <= args.port <= 65535 or min(args.drain_timeout, args.startup_timeout) < 1):
        parser.error("Use a service unit name, a valid port and positive time limits.")
    os.umask(0o077)

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("activation interrupted")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        data = args.data.resolve(strict=True)
        require(data.is_dir() and data.stat().st_uid == os.getuid()
                and stat.S_IMODE(data.stat().st_mode) == 0o700,
                "Set the controller data directory owner to this user and mode to 0700.")
        release = args.release.resolve(strict=True)
        with lock(data / "release-activation.lock"):
            activate(args, data, release, data / "release-activation.json")
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Cannot complete release activation: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
