"""Release planning tests, and an opt-in real user systemd and controller test.

The opt-in test uses throw-away units and data. No live paths or workers.
"""

from contextlib import closing
import fcntl
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import uuid

import release_activation
import release_plan

SCRIPT = Path(__file__).with_name("release_activation.py")
SUPERVISE = Path(__file__).with_name("supervise.py")
CONTROLLER = os.environ.get("BREWERY_TEST_CONTROLLER")
HTTP = build_opener(ProxyHandler({}))
OLD = "1" * 40
NEW = "2" * 40


def put(path, text="x", mode=0o600):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


def checksums(release, names=None):
    names = names or sorted(
        str(p.relative_to(release))
        for p in release.rglob("*")
        if p.is_file() and p.name not in ("REVISION", "SHA256SUMS")
    )
    (release / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256((release / name).read_bytes()).hexdigest()}  {name}\n" for name in names)
    )


def make_release(release, revision, extra=()):
    for name in ("bin/brewery", "bin/brewery-dispatch", "bin/brewery-worker", "bin/brewery-engine"):
        put(release / name, name, 0o700)
    for name in ("web/dist/index.html", *extra):
        put(release / name, name)
    put(release / "REVISION", revision)
    checksums(release)
    return release


class Releases(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = make_release(self.root / "staging", NEW, ("tools/a.py", "bundle/manifest.json"))
        self.old = make_release(self.root / "scratch" / OLD, OLD)
        self.installed = self.root / "releases" / NEW

    def planner(self, checks=None, rebinds=(), sets=None, stable=()):
        places = release_plan.Places(self.installed, self.root / "releases", map(str, stable))
        if checks is None:
            checks = release_plan.release_identity(self.source)[1]
        return release_plan.Planner(places, checks, rebinds, sets or {})

    def test_files_that_no_checksum_covers_are_refused(self):
        release_plan.release_identity(self.source)
        for name in ("web/dist/extra.js", "bin/extra", "tools/extra.py"):
            with self.subTest(name=name):
                put(self.source / name)
                with self.assertRaisesRegex(RuntimeError, "not listed"):
                    release_plan.release_identity(self.source)
                (self.source / name).unlink()
        (self.source / "bin/brewery").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "Checksum"):
            release_plan.release_identity(self.source)

    def test_a_release_is_copied_once_and_never_overwritten(self):
        checks = release_plan.release_identity(self.source)[1]
        release_plan.install(self.source, self.installed, checks)
        self.assertEqual(release_plan.release_identity(self.installed)[1], checks)
        self.assertEqual((self.installed / "bin/brewery").stat().st_mode & 0o222, 0)
        release_plan.install(self.source, self.installed, checks)
        put(self.source / "web/dist/index.html", "other")
        checksums(self.source)
        with self.assertRaisesRegex(RuntimeError, "Do not change an installed release"):
            release_plan.install(self.source, self.installed, release_plan.release_identity(self.source)[1])
        self.assertEqual((self.installed / "web/dist/index.html").read_text(), "web/dist/index.html")

    def test_every_release_variable_moves_to_the_release(self):
        current = {
            "BREWERY_HF_WORKER": f"{self.old}/bin/brewery-worker",
            "BREWERY_LOCAL_EDIT_ENGINE": "/home/nobody/stale/brewery-engine",
            "BREWERY_PROVISION_BUNDLE": f"{self.old}/bundle",
            "BREWERY_PROVISION_MANIFEST_SHA256": "0" * 64,
            "BREWERY_DATA": str(self.root / "data"),
        }
        planner = self.planner(stable=[self.root / "data"])
        final, bound = planner.environment(current, set())
        self.assertEqual(planner.refusals, [])
        self.assertEqual(final["BREWERY_HF_WORKER"], f"{self.installed}/bin/brewery-worker")
        self.assertEqual(final["BREWERY_LOCAL_EDIT_ENGINE"], f"{self.installed}/bin/brewery-engine")
        self.assertEqual(
            final["BREWERY_PROVISION_MANIFEST_SHA256"], hashlib.sha256(b"bundle/manifest.json").hexdigest()
        )
        self.assertFalse([v for v in bound.values() if v.startswith(str(self.old))])

    def test_a_missing_item_is_refused_until_the_operator_decides(self):
        script = f"{self.old}/tools/compiled_program.py"
        current = {
            "BREWERY_COMPILED_PROGRAM_SCRIPT": script,
            "BREWERY_ADMIN_RUNTIME_HELPER": "/var/tmp/scratch/helper",
        }
        planner = self.planner()
        planner.environment(current, set())
        self.assertEqual(len(planner.refusals), 2, planner.refusals)
        self.assertIn("BREWERY_COMPILED_PROGRAM_SCRIPT: the release has no", planner.refusals[0])

        # A path of the old release is refused also when the operator names it.
        planner = self.planner(sets={"BREWERY_COMPILED_PROGRAM_SCRIPT": script})
        planner.environment({}, {"BREWERY_ADMIN_RUNTIME_HELPER"})
        self.assertTrue(planner.refusals)

        stable = put(self.root / "stable/script.py")
        planner = self.planner(
            sets={"BREWERY_COMPILED_PROGRAM_SCRIPT": str(stable)}, stable=[self.root / "stable"]
        )
        final, _ = planner.environment(current, {"BREWERY_ADMIN_RUNTIME_HELPER"})
        self.assertEqual(planner.refusals, [])
        self.assertNotIn("BREWERY_ADMIN_RUNTIME_HELPER", final)

        # A link in a stable place does not make an old release stable.
        (self.root / "stable/link").symlink_to(self.old / "bin/brewery")
        planner = self.planner(stable=[self.root / "stable"])
        planner.environment({"BREWERY_GGUF_PYTHON": str(self.root / "stable/link")}, set())
        self.assertIn("another release", planner.refusals[0])

    def test_static_workers_of_old_releases_are_rebound(self):
        stable = self.root / "stable"
        config = put(
            self.old / "activation/cpu.json",
            json.dumps(
                {
                    "root": str(self.root / "stable/state"),
                    "engine": f"{self.old}/bin/brewery-engine",
                    "engine_env": {"BREWERY_INSPECT_TOOL": f"{self.old}/tools/a.py"},
                }
            ),
        )
        make_release(self.old, OLD, ("tools/a.py",))
        hosts = put(
            stable / "dispatch.json",
            json.dumps(
                {
                    "hosts": {
                        "cpu": {
                            "local": True,
                            "worker": f"{self.old}/bin/brewery-worker",
                            "config": str(config),
                        },
                        "far": {"ssh": "far", "remote_worker": "/arbitrary/worker"},
                    }
                }
            ),
        )
        planner = self.planner(stable=[stable])
        path, files = planner.dispatch_config(str(hosts), "/out")
        self.assertEqual(planner.refusals, [])
        self.assertEqual(path, "/out/dispatch.json")
        self.assertEqual(
            files["/out/dispatch.json"]["hosts"]["cpu"],
            {
                "local": True,
                "worker": f"{self.installed}/bin/brewery-worker",
                "config": "/out/worker-cpu.json",
            },
        )
        worker = files["/out/worker-cpu.json"]
        self.assertEqual(worker["engine"], f"{self.installed}/bin/brewery-engine")
        self.assertEqual(worker["engine_env"]["BREWERY_INSPECT_TOOL"], f"{self.installed}/tools/a.py")
        self.assertEqual(files["/out/dispatch.json"]["hosts"]["far"]["remote_worker"], "/arbitrary/worker")

        # State in scratch space cannot move by itself.
        config.write_text(json.dumps({"root": f"{self.old}/state"}))
        planner = self.planner(stable=[stable])
        planner.dispatch_config(str(hosts), "/out")
        self.assertIn("host cpu config root", planner.refusals[0])
        planner = self.planner(stable=[stable], rebinds=[(f"{self.old}/state", str(stable))])
        _, files = planner.dispatch_config(str(hosts), "/out")
        self.assertEqual(planner.refusals, [])
        self.assertEqual(files["/out/worker-cpu.json"]["root"], str(stable))

    def test_a_superseded_drop_in_keeps_its_other_settings(self):
        text = (
            "[Unit]\nAfter=other.service\n[Service]\n"
            'Environment="BREWERY_DISPATCH=/old" BREWERY_INDEXED=abc\n'
            "ExecStart=\nExecStart=/old/bin/brewery\nLimitNOFILE=9\n"
            "EnvironmentFile=/etc/release.env\n"
        )
        moves, names, kept, problems = release_plan.superseded(
            text, {"BREWERY_DISPATCH"}, lambda _: {"BREWERY_DISPATCH": "/old"}, lambda _: None
        )
        self.assertTrue(moves)
        self.assertEqual(names, ["BREWERY_INDEXED"])
        self.assertEqual(kept, {"[Unit]": ["After=other.service"], "[Service]": ["LimitNOFILE=9"]})
        self.assertEqual(problems, [])
        self.assertFalse(
            release_plan.superseded(
                "[Service]\nEnvironment=BREWERY_ADMIN_CATALOG=/x\n",
                {"BREWERY_DISPATCH"},
                lambda _: {},
                lambda _: None,
            )[0]
        )

    def test_a_new_field_in_a_record_is_not_a_change(self):
        old = [{"id": "a", "state": "succeeded", "stages": [{"n": 1}]}]
        self.assertTrue(
            release_activation.kept(
                old, [{"id": "a", "state": "succeeded", "stages": [{"n": 1, "new": None}], "new": 2}]
            )
        )
        self.assertFalse(release_activation.kept(old, [dict(old[0], state="failed")]))
        self.assertFalse(release_activation.kept(old, []))


class EditorPackage(unittest.TestCase):
    """editor.tar delivers the worker of an update, so it must be this release's."""

    def release(self, worker, listed=True):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        make_release(root, NEW)
        with tarfile.open(root / "editor.tar", "w:") as tar:
            for name, data in (("brewery-worker", worker), ("brewery-engine", b"bin/brewery-engine")):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        if listed:
            checksums(root)
        return root

    def test_the_package_is_bound_from_the_release(self):
        root = self.release(b"bin/brewery-worker")
        _, checks = release_plan.release_identity(root)
        self.assertIn("editor.tar", checks)

    def test_a_package_that_is_unlisted_or_stale_is_refused(self):
        for root, reason in (
            (self.release(b"bin/brewery-worker", listed=False), "not listed"),
            (self.release(b"an older worker"), "other brewery-worker"),
        ):
            with self.assertRaisesRegex(RuntimeError, reason):
                release_plan.release_identity(root)


class SavedSettings(unittest.TestCase):
    def test_an_activation_that_loses_worker_settings_fails(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

        def database(path, body):
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS infra_host_policy(worker TEXT PRIMARY KEY, body TEXT)")
                db.execute("INSERT OR REPLACE INTO infra_host_policy VALUES('gpu', ?)", (json.dumps(body),))

        saved = {"lanes": {"editor": {"revision": 2, "overrides": {"cpu_threads": 8}}}}
        database(directory / "admin.before.db", saved)
        database(directory / "admin.db", dict(saved, revision=3))
        release_activation.settings_kept(directory / "admin.before.db", directory / "admin.db")
        database(directory / "admin.db", {"revision": 3})
        with self.assertRaisesRegex(RuntimeError, "gpu"):
            release_activation.settings_kept(directory / "admin.before.db", directory / "admin.db")


class Snapshots(unittest.TestCase):
    def test_a_snapshot_reads_the_whole_history_of_a_paged_release(self):
        replies = {
            "/api/state": {"ended_jobs_total": 2, "jobs": [{"id": "b"}]},
            "/api/settings": {},
            "/api/jobs?limit=200": {"jobs": [{"id": "b"}], "next_cursor": "7"},
            "/api/jobs?limit=200&cursor=7": {"jobs": [{"id": "a"}], "next_cursor": None},
            "/api/conversions/history?limit=200": {"conversions": [{"id": "c"}], "next_cursor": None},
        }

        def request(_port, path, payload=None):
            if path != "/mcp":
                return replies[path]
            names = ["get_state", "get_release_activation", "create_job", "create_conversion"]
            return {
                "result": {
                    "tools": [{"name": name} for name in names],
                    "isError": False,
                    "structuredContent": {"capabilities": {}},
                }
            }

        with (
            mock.patch.object(release_activation, "request", request),
            tempfile.TemporaryDirectory() as directory,
        ):
            release_activation.snapshot(1, Path(directory), "before")
            saved = {
                name: json.loads((Path(directory) / f"{name}.before.json").read_text())
                for name in ("state", "conversions")
            }
        self.assertEqual(saved["state"]["jobs"], [{"id": "b"}, {"id": "a"}])
        self.assertEqual(saved["conversions"], [{"id": "c"}])


class Front(http.server.BaseHTTPRequestHandler):
    """A gateway stand-in: it reaches the controller only through the bridge."""

    def do_GET(self):
        upstream = self.server.upstream
        try:
            port = upstream.with_name(upstream.name + ".port").read_text()
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(5)
                sock.connect(str(upstream))
                sock.sendall(
                    f"GET {self.path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                    "Connection: close\r\n\r\n".encode()
                )
                reply = b"".join(iter(lambda: sock.recv(65536), b""))
        except OSError:
            reply = b""
        self.wfile.write(reply or b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\n\r\n")

    def log_message(self, *args):
        pass


@unittest.skipUnless(CONTROLLER, "set BREWERY_TEST_CONTROLLER to a built controller")
class ReleaseActivationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="activation-proof-")))
        self.data = self.root / "data"
        self.data.mkdir(mode=0o700)
        tag = uuid.uuid4().hex
        self.unit = f"brewery-activation-test-{tag}.service"
        self.bridge = f"brewery-activation-bridge-{tag}.service"
        self.config = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "systemd/user"
        self.lock = self.root / "workflow.lock"
        self.addCleanup(self.remove)
        fixture = Path(__file__).resolve().parents[2] / "crates/controller/tests/support/dispatch.py"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]

        # The running release, and a helper of an even older one.
        self.old = self.root / "scratch-old"
        for name, source in (("bin/brewery", CONTROLLER), ("bin/brewery-dispatch", fixture)):
            (self.old / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, self.old / name)
            (self.old / name).chmod(0o500)
        put(self.old / "REVISION", OLD)
        self.previous = self.old / "bin/brewery"
        self.host_config = json.dumps(
            {"hosts": {"alpha": {"local": True, "capabilities": {"gguf_output": True}}}}
        )
        put(self.old / "dispatch.json", self.host_config)

    def remove(self):
        for unit in (self.unit, self.bridge):
            subprocess.run(
                ["systemctl", "--user", "disable", "--now", unit], check=False, capture_output=True
            )
            subprocess.run(["systemctl", "--user", "reset-failed", unit], check=False, capture_output=True)
            shutil.rmtree(self.config / f"{unit}.d", ignore_errors=True)
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)

    def systemctl(self, *args):
        return subprocess.run(
            ["systemctl", "--user", *args], check=True, text=True, stdout=subprocess.PIPE
        ).stdout.strip()

    def start_units(self, prefix):
        put(
            self.root / self.unit,
            "[Service]\n"
            "Environment=TOKIO_WORKER_THREADS=2\n"
            f"Environment=BREWERY_LISTEN=127.0.0.1:{self.port}\n"
            f"Environment=BREWERY_DATA={self.data}\n"
            f"Environment=BREWERY_DISPATCH={self.old}/bin/brewery-dispatch\n"
            f"Environment=BREWERY_DISPATCH_CONFIG={self.old}/dispatch.json\n"
            f"ExecStart={prefix}{self.previous}\n"
            "Environment=BREWERY_POLL_MS=25\nUMask=0077\nKillMode=process\n",
        )
        dropins = self.config / f"{self.unit}.d"
        dropins.mkdir(mode=0o700)
        self.kept = put(dropins / "10-host.conf", "[Service]\nEnvironment=BREWERY_RELEASE_ACTIVATION=1\n")
        self.stale = put(
            dropins / "82-old.conf",
            "[Service]\n"
            f"Environment=BREWERY_HF_WORKER={self.old}/bin/brewery-worker\n"
            "Environment=BREWERY_INDEXED_SCRATCH_GGUF_EDITORS=keep-me\n",
        )
        put(self.old / "bin/brewery-worker", "old", 0o500)
        put(
            self.root / self.bridge,
            "[Service]\n"
            f"RuntimeDirectory={self.bridge[:-8]}\nRuntimeDirectoryMode=0700\n"
            f"Environment=BREWERY_DATA={self.data}\n"
            f"ExecStart=/usr/bin/python3 -B {SUPERVISE} serve --socket %t/{self.bridge[:-8]}/upstream.sock"
            f" --exe {self.previous} --exe {self.root}/long-gone/brewery\nNoNewPrivileges=true\n",
        )
        for unit in (self.unit, self.bridge):
            self.systemctl("link", str(self.root / unit))
            self.systemctl("start", unit)
        upstream = Path(os.environ["XDG_RUNTIME_DIR"]) / self.bridge[:-8] / "upstream.sock"
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Front)
        server.upstream = upstream
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.front = f"http://127.0.0.1:{server.server_port}/api/state"
        self.wait(lambda: HTTP.open(self.front, timeout=2).status == 200)

    def request(self, path, body=None):
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
        )
        try:
            response = HTTP.open(req, timeout=2)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.load(response)

    def wait(self, check, seconds=40):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                result = check()
                if result:
                    return result
            except (URLError, TimeoutError, ConnectionError, FileNotFoundError):
                pass
            time.sleep(0.05)
        self.fail("timed out while waiting for isolated controller")

    def status(self):
        return self.request("/api/releases/activation")[1]

    def mcp(self, name, arguments):
        return self.request(
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
        )[1]

    def stage(self, revision, unhealthy=False):
        release = self.root / "staging" / revision
        binary = release / "bin/brewery"
        binary.parent.mkdir(parents=True)
        if unhealthy:
            binary.write_text(
                f"#!{sys.executable}\n"
                "import sqlite3, sys\n"
                "if len(sys.argv) == 2:\n"
                "    print('brewery-release-activation-v1')\n"
                "else:\n"
                f"    with sqlite3.connect({str(self.data / 'controller.db')!r}) as db:\n"
                "        db.execute('DELETE FROM models')\n"
                "    sys.exit(42)\n"
            )
        else:
            shutil.copyfile(CONTROLLER, binary)
        binary.chmod(0o500)
        shutil.copyfile(self.old / "bin/brewery-dispatch", release / "bin/brewery-dispatch")
        (release / "bin/brewery-dispatch").chmod(0o500)
        put(release / "bin/brewery-worker", "new", 0o500)
        put(release / "web/dist/index.html", revision)
        put(release / "dispatch.json", self.host_config)
        put(release / "REVISION", f"{revision}\n")
        checksums(release)
        return release, self.root / "releases" / revision / "bin/brewery"

    def command(self, release, *extra, bridge=True):
        front = ["--bridge-unit", self.bridge, "--front-url", self.front] if bridge else ["--no-bridge"]
        return [
            sys.executable,
            "-B",
            str(SCRIPT),
            "--unit",
            self.unit,
            "--data",
            str(self.data),
            "--port",
            str(self.port),
            *front,
            "--install-root",
            str(self.root / "releases"),
            "--startup-timeout",
            "15",
            *extra,
            str(release),
        ]

    def activate(self, release, **options):
        options.setdefault("stdout", subprocess.PIPE)
        return subprocess.Popen(self.command(release), stderr=subprocess.STDOUT, text=True, **options)

    def exe(self):
        return Path(f"/proc/{self.systemctl('show', '-p', 'MainPID', '--value', self.unit)}/exe").readlink()

    def trusted(self):
        argv = self.systemctl("show", "-p", "ExecStart", "--value", self.bridge).split()
        return [argv[i + 1] for i, part in enumerate(argv) if part == "--exe"]

    def locked(self):
        with open(self.data / "release-activation.lock", "rb") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    def held_job(self):
        model = self.request("/api/models", {"host": "alpha", "kind": "gguf", "path": "/fixture/base.gguf"})
        self.assertEqual(model[0], 201, model)
        (self.old / "bin/conversion-fixture").touch()
        (self.old / "bin/hold").touch()
        job = {"kind": "inspect", "input_ids": [model[1]["id"]]}
        queued = self.request("/api/jobs", job)
        self.assertEqual(queued[0], 201, queued)
        # The dispatcher can take the job before the first read.
        wait_state = lambda: self.request(f"/api/jobs/{queued[1]['id']}")[1]["state"] in ("queued", "running")
        self.wait(wait_state)
        return model[1], job, queued[1]

    def release_hold(self, queued):
        self.assertEqual(self.request(f"/api/jobs/{queued['id']}/cancel", {})[0], 200)
        (self.old / "bin/hold").unlink()

    def draining(self, activation):
        def check():
            if activation.poll() is not None:
                self.fail(activation.communicate()[0])
            return self.status().get("state") == "draining"

        self.wait(check)

    def test_drains_and_activates_or_restores_the_previous_release(self):
        # The fixture dispatcher holds jobs with files beside itself.
        (self.old / "bin").chmod(0o700)
        self.start_units(f"/usr/bin/flock --exclusive --no-fork {self.lock} ")
        good, binary = self.stage("a" * 40)
        self.assertEqual(self.status(), {"state": "idle"})
        model, job, queued = self.held_job()
        conversion = {"format": "gguf", "input_ids": [model["id"]]}
        flow = self.request("/api/conversions", conversion)
        self.assertEqual(flow[0], 201, flow)
        stale = self.stale.read_text()
        bridge_before = self.trusted()

        dry = subprocess.run(self.command(good, "--dry-run"), capture_output=True, text=True)
        self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
        self.assertIn("BREWERY_HF_WORKER", dry.stdout)
        self.assertFalse((self.root / "releases").exists())
        self.assertEqual(self.stale.read_text(), stale)

        # A closed terminal ends the activation cleanly.
        with self.activate(good) as activation:
            try:
                self.draining(activation)
                self.assertTrue(self.locked(), "the activator must hold its lock while it runs")
                activation.send_signal(signal.SIGHUP)
                log, _ = activation.communicate(timeout=30)
            finally:
                activation.kill()
        self.assertEqual(activation.returncode, 1, log)
        self.assertEqual(self.status()["state"], "aborted", log)
        self.assertFalse(self.locked())
        self.assertEqual(self.trusted(), bridge_before)

        # Nobody reads the output: the activation still completes.
        read, write = os.pipe()
        os.close(read)
        with self.activate(good, stdout=write) as activation:
            os.close(write)
            try:
                self.draining(activation)
                self.assertEqual(self.exe(), self.previous)
                self.assertTrue(self.status()["busy"])
                self.assertEqual(self.request("/api/jobs", job)[0], 503)
                denied = self.mcp("create_conversion", {**conversion, "idempotency_key": "drain-test"})
                rejection = denied["result"]["structuredContent"]
                self.assertEqual(rejection["status"], 503, denied)
                self.assertIn("draining", rejection["details"]["error"])
                self.release_hold(queued)
                self.assertEqual(activation.wait(timeout=45), 0, self.status())
            finally:
                activation.kill()
        self.assertEqual(self.status()["state"], "succeeded")
        self.assertEqual(self.exe(), binary)
        self.assertEqual(self.request(f"/api/conversions/{flow[1]['id']}")[1]["state"], "succeeded")
        self.assertEqual(self.mcp("get_release_activation", {})["result"]["structuredContent"], self.status())
        self.wait(lambda: HTTP.open(self.front, timeout=2).status == 200)
        installed = binary.parents[1]
        environment = release_activation.process_environment(
            Path(f"/proc/{self.systemctl('show', '-p', 'MainPID', '--value', self.unit)}")
        )
        self.assertEqual(environment["BREWERY_HF_WORKER"], f"{installed}/bin/brewery-worker")
        self.assertEqual(environment["BREWERY_DISPATCH_CONFIG"], f"{installed}/dispatch.json")
        self.assertEqual(environment["BREWERY_INDEXED_SCRATCH_GGUF_EDITORS"], "keep-me")
        self.assertFalse([v for v in environment.values() if str(self.old) in v])
        self.assertFalse(self.stale.exists())
        self.assertTrue(self.kept.exists())
        self.assertEqual(self.trusted(), [str(binary), str(self.previous)])
        self.assertTrue(list((installed / "activation").glob("*/controller.before.db")))

        # A bad release: the previous release, drop-ins and trust list come back.
        drop_ins = {p.name: p.read_text() for p in (self.config / f"{self.unit}.d").iterdir()}
        trust = self.trusted()
        bad, _ = self.stage("b" * 40, unhealthy=True)
        with self.activate(bad) as activation:
            log, _ = activation.communicate(timeout=60)
        self.assertNotEqual(activation.returncode, 0, log)
        self.assertEqual(self.status()["state"], "rolled_back", log)
        self.assertEqual(self.exe(), binary)
        self.assertEqual(
            {p.name: p.read_text() for p in (self.config / f"{self.unit}.d").iterdir()}, drop_ins
        )
        self.assertEqual(self.trusted(), trust)
        self.assertIn(model["id"], [m["id"] for m in self.request("/api/models")[1]])
        self.assertEqual(self.request("/api/jobs", job)[0], 201)

        # The third release keeps one rollback in the trust list, not two.
        third, newest = self.stage("c" * 40)
        with self.activate(third) as activation:
            log, _ = activation.communicate(timeout=60)
        self.assertEqual(activation.returncode, 0, log)
        self.assertEqual(self.trusted(), [str(newest), str(binary)])

    def test_a_plain_exec_start_through_a_link_can_be_activated(self):
        link = self.root / "current"
        link.symlink_to(self.old)
        real = self.previous
        self.previous = link / "bin/brewery"
        (self.old / "bin").chmod(0o700)
        put(
            self.root / self.unit,
            "[Service]\n"
            f"Environment=BREWERY_LISTEN=127.0.0.1:{self.port}\n"
            f"Environment=BREWERY_DATA={self.data}\n"
            f"Environment=BREWERY_WEB_DIST={link}/web/dist\n"
            f"Environment=BREWERY_DISPATCH={link}/bin/brewery-dispatch\n"
            "Environment=BREWERY_RELEASE_ACTIVATION=1\n"
            f"WorkingDirectory={link}\nExecStart={self.previous}\nUMask=0077\n",
        )
        self.systemctl("link", str(self.root / self.unit))
        self.systemctl("start", self.unit)
        self.wait(lambda: self.request("/api/state")[0] == 200)
        release, binary = self.stage("d" * 40)
        result = subprocess.run(
            self.command(release, bridge=False), capture_output=True, text=True, timeout=90
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.exe(), binary)
        self.assertNotEqual(self.exe(), real)


if __name__ == "__main__":
    unittest.main()
