"""Opt-in real user systemd and controller test (no live paths or workers)."""

import hashlib
import json
import os
import runpy
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import uuid

SCRIPT = Path(__file__).with_name("release_activation.py")
CONTROLLER = os.environ.get("BREWERY_TEST_CONTROLLER")
HTTP = build_opener(ProxyHandler({}))


class ReleaseBindings(unittest.TestCase):
    def test_release_bindings_require_checked_files_and_select_the_new_web_and_dispatcher(self):
        module = runpy.run_path(str(SCRIPT))
        with tempfile.TemporaryDirectory(dir="/arboretum") as temp:
            root = Path(temp)
            (root / "REVISION").write_text("a" * 40)
            entries = []
            for name in ("bin/brewery", "bin/brewery-dispatch", "web/dist/index.html", "dispatch.json"):
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"{}")
                file.chmod(0o700)
                entries.append(f"{hashlib.sha256(b'{}').hexdigest()}  {name}\n")
            (root / "SHA256SUMS").write_text("".join(entries[:-1]))
            with self.assertRaises(RuntimeError):
                module["release_identity"](root, workbench=True)
            (root / "SHA256SUMS").write_text("".join(entries))
            _, _, bindings = module["release_identity"](root, workbench=True)
            self.assertIn(f"BREWERY_WEB_DIST={root}/web/dist\n", bindings)
            self.assertIn(f"BREWERY_DISPATCH={root}/bin/brewery-dispatch\n", bindings)
            self.assertIn(f"BREWERY_DISPATCH_CONFIG={root}/dispatch.json\n", bindings)


@unittest.skipUnless(CONTROLLER, "set BREWERY_TEST_CONTROLLER to a built controller")
class ReleaseActivationTest(unittest.TestCase):
    def test_drains_and_activates_or_restores_the_previous_release(self):
        with tempfile.TemporaryDirectory(prefix="activation-proof-", dir="/arboretum") as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir(mode=0o700)
            unit = f"brewery-activation-test-{uuid.uuid4().hex}.service"
            config = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "systemd/user"
            dropins = config / f"{unit}.d"
            fixture = Path(__file__).resolve().parents[2] / "crates/controller/tests/support/dispatch.py"
            dispatch = root / "dispatch"
            shutil.copyfile(fixture, dispatch)
            dispatch.chmod(0o700)
            (root / "dispatch.json").write_text(json.dumps({
                "hosts": {"alpha": {"local": True, "capabilities": {"gguf_output": True}}}
            }))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            previous = root / "previous"
            shutil.copyfile(CONTROLLER, previous)
            previous.chmod(0o500)
            unit_file = root / unit
            lock = root / "workflow.lock"
            unit_file.write_text(
                "[Service]\n"
                "Environment=TOKIO_WORKER_THREADS=2\n"
                f"Environment=BREWERY_LISTEN=127.0.0.1:{port}\n"
                f"Environment=BREWERY_DATA={data}\n"
                f"Environment=BREWERY_DISPATCH={dispatch}\n"
                f"Environment=BREWERY_DISPATCH_CONFIG={root / 'dispatch.json'}\n"
                f"ExecStart=/usr/bin/flock --exclusive --no-fork {lock} {previous}\n"
                "Environment=BREWERY_POLL_MS=25\nUMask=0077\n"
            )

            def systemctl(*args):
                return subprocess.run(["systemctl", "--user", *args], check=True,
                                      text=True, stdout=subprocess.PIPE).stdout.strip()

            def request(path, body=None):
                req = Request(f"http://127.0.0.1:{port}{path}",
                              data=None if body is None else json.dumps(body).encode(),
                              headers={"Content-Type": "application/json",
                                       "Accept": "application/json, text/event-stream"})
                try:
                    response = HTTP.open(req, timeout=2)
                except HTTPError as error:
                    response = error
                with response:
                    return response.status, json.load(response)

            def wait(check, seconds=40):
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    try:
                        result = check()
                        if result:
                            return result
                    except (URLError, TimeoutError, FileNotFoundError):
                        pass
                    time.sleep(0.05)
                self.fail("timed out while waiting for isolated controller")

            def status():
                return request("/api/releases/activation")[1]

            def mcp(name, arguments):
                return request("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": name, "arguments": arguments}})[1]

            def stage(revision, unhealthy=False):
                release = root / revision
                binary = release / "bin/brewery"
                binary.parent.mkdir(parents=True)
                if unhealthy:
                    binary.write_text(f"#!{sys.executable}\n"
                                      "import sqlite3, sys\n"
                                      "if len(sys.argv) == 2:\n"
                                      "    print('brewery-release-activation-v1')\n"
                                      "else:\n"
                                      f"    with sqlite3.connect({str(data / 'controller.db')!r}) as db:\n"
                                      "        db.execute('DELETE FROM models')\n"
                                      "    sys.exit(42)\n")
                else:
                    shutil.copyfile(CONTROLLER, binary)
                binary.chmod(0o500)
                (release / "REVISION").write_text(f"{revision}\n")
                with binary.open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
                (release / "SHA256SUMS").write_text(f"{digest}  bin/brewery\n")
                (release / "web/dist").mkdir(parents=True)
                (release / "web/dist/index.html").write_text(revision)
                shutil.copy2(dispatch, release / "bin/brewery-dispatch")
                shutil.copy2(root / "dispatch.json", release / "dispatch.json")
                with (release / "SHA256SUMS").open("a") as sums:
                    for name in ("web/dist/index.html", "bin/brewery-dispatch", "dispatch.json"):
                        sums.write(f"{hashlib.sha256((release / name).read_bytes()).hexdigest()}  {name}\n")
                return release, binary

            def activate(release):
                return subprocess.Popen([
                    sys.executable, str(SCRIPT), "--workbench", "--unit", unit, "--data", str(data),
                    "--port", str(port), "--workflow-lock", str(lock), "--startup-timeout", "15",
                    str(release),
                ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

            def exe():
                return Path(f"/proc/{systemctl('show', '-p', 'MainPID', '--value', unit)}/exe").readlink()

            # This drop-in is independent of the activator. Its bytes must not change.
            dropins.mkdir(mode=0o700)
            original = dropins / "82-indexed-hf-scratch.conf"
            original.write_text("[Service]\nEnvironment=BREWERY_RELEASE_ACTIVATION=1\n")
            try:
                systemctl("link", str(unit_file))
                systemctl("start", unit)
                wait(lambda: request("/api/state")[0] == 200)
                good, binary = stage("a" * 40)
                self.assertTrue(SCRIPT.is_file(), "release activation CLI is missing")
                self.assertEqual(status(), {"state": "idle"})
                model = request("/api/models", {"host": "alpha", "kind": "gguf",
                                                "path": "/fixture/base.gguf"})
                self.assertEqual(model[0], 201, model)
                (root / "conversion-fixture").touch()
                (root / "hold").touch()
                conversion = {"format": "gguf", "input_ids": [model[1]["id"]]}
                flow = request("/api/conversions", conversion)
                self.assertEqual(flow[0], 201, flow)
                job = {"kind": "inspect", "input_ids": [model[1]["id"]]}
                queued = request("/api/jobs", job)
                self.assertEqual(queued[0], 201, queued)
                wait(lambda: request(f"/api/jobs/{queued[1]['id']}")[1]["state"] == "queued")
                with activate(good) as activation:
                    try:
                        def draining():
                            if activation.poll() is not None:
                                self.fail(activation.communicate()[0])
                            return status().get("state") == "draining"

                        wait(draining)
                        self.assertEqual(exe(), previous)
                        self.assertTrue(status()["busy"])
                        self.assertEqual(request("/api/jobs", job)[0], 503)
                        denied = mcp("create_conversion", {**conversion, "idempotency_key": "drain-test"})
                        self.assertIn("result", denied)
                        rejection = denied["result"]["structuredContent"]
                        self.assertEqual(rejection["status"], 503, denied)
                        self.assertIn("draining", rejection["details"]["error"])
                        self.assertEqual(request(f"/api/jobs/{queued[1]['id']}/cancel", {})[0], 200)
                        (root / "hold").unlink()
                        log, _ = activation.communicate(timeout=45)
                        self.assertEqual(activation.returncode, 0, log)
                    finally:
                        if activation.poll() is None:
                            activation.terminate()
                self.assertEqual(status()["state"], "succeeded")
                self.assertEqual(exe(), binary)
                self.assertEqual(request(f"/api/conversions/{flow[1]['id']}")[1]["state"], "succeeded")
                self.assertEqual(mcp("get_release_activation", {})["result"]["structuredContent"], status())
                self.assertTrue(list((good / "activation").glob("*/controller.before.db")))
                self.assertEqual(original.read_text(), "[Service]\nEnvironment=BREWERY_RELEASE_ACTIVATION=1\n")

                bad, _ = stage("b" * 40, unhealthy=True)
                with activate(bad) as activation:
                    log, _ = activation.communicate(timeout=45)
                self.assertNotEqual(activation.returncode, 0, log)
                self.assertEqual(status()["state"], "rolled_back", log)
                self.assertEqual(exe(), binary)
                self.assertIn(model[1]["id"], [m["id"] for m in request("/api/models")[1]])
                self.assertEqual(request("/api/jobs", job)[0], 201)
                print(f"Isolated loopback port {port}: drained; activated; rollback restored the library.")
            finally:
                subprocess.run(["systemctl", "--user", "disable", "--now", unit], check=False)
                shutil.rmtree(dropins, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
