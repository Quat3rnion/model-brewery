"""The unit files under a real user systemd, with throw-away unit names.

Opt-in: set BREWERY_TEST_SYSTEMD=1. The restart test also needs
BREWERY_TEST_CONTROLLER. No live unit, path or worker is used.
"""

import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
from urllib.request import ProxyHandler, Request, build_opener
import uuid

UNITS = Path(os.environ.get("BREWERY_UNIT_DIR") or Path(__file__).parent)
CONTROLLER = os.environ.get("BREWERY_TEST_CONTROLLER")
HTTP = build_opener(ProxyHandler({}))


def systemctl(*args, check=True):
    return subprocess.run(
        ["systemctl", "--user", *args], check=check, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ).stdout.strip()


def show(unit, name):
    return systemctl("show", "-p", name, "--value", unit)


def seconds(text):
    return float(text.removesuffix("s"))


def setting(unit_text, name, default=None):
    found = re.findall(rf"(?m)^{name}=(.*)$", unit_text)
    return found[-1] if found else default


class StartLimits(unittest.TestCase):
    """systemd stops a unit only when the burst fits inside the interval."""

    def test_every_service_can_reach_its_start_limit_and_reports_it(self):
        for name in ("lan", "lan-bridge", "lan-standby", "tailnet"):
            with self.subTest(unit=name):
                text = (UNITS / f"model-brewery-{name}.service").read_text()
                burst = int(setting(text, "StartLimitBurst", 5))
                interval = seconds(setting(text, "StartLimitIntervalSec", "10"))
                delay = seconds(setting(text, "RestartMaxDelaySec") or setting(text, "RestartSec", "0.1"))
                wait = float(setting(text, "Environment=BREWERY_WAIT_SECS", "0"))
                self.assertLess(burst * (delay + wait), interval)
                self.assertEqual(setting(text, "OnFailure"), "model-brewery-failure@%N.service")


@unittest.skipUnless(os.environ.get("BREWERY_TEST_SYSTEMD"), "set BREWERY_TEST_SYSTEMD=1")
class UnitBehaviour(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="brewery-units-")))
        self.units = []
        self.addCleanup(self.remove)

    def remove(self):
        config = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "systemd/user"
        for unit in self.units:
            systemctl("disable", "--now", unit, check=False)
            systemctl("kill", "--kill-whom=all", "--signal=KILL", unit, check=False)
            systemctl("reset-failed", unit.replace("@", "@test"), check=False)
            shutil.rmtree(config / f"{unit}.d", ignore_errors=True)
        systemctl("daemon-reload")

    def link(self, name, edit):
        """Install a copy of a tree unit under a unique name."""
        unit = f"brewery-unit-test-{uuid.uuid4().hex}.service"
        text = edit((UNITS / name).read_text())
        text = re.sub(r"(?m)^(Requires|After|OnFailure|WantedBy)=.*\n", "", text)
        (self.root / unit).write_text(text)
        systemctl("link", str(self.root / unit))
        self.units.append(unit)
        return unit

    def wait(self, check, limit=20):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            try:
                if result := check():
                    return result
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        self.fail("timed out")

    def standby(self, data, command, extra=""):
        def edit(text):
            for name, value in (
                ("BREWERY_DATA", data),
                ("BREWERY_DISPATCH_CONFIG", self.root / "dispatch.json"),
            ):
                text = re.sub(rf"(?m)^Environment={name}=.*$", f"Environment={name}={value}", text)
            text = re.sub(r"(?m)^WorkingDirectory=.*$", f"WorkingDirectory={self.root}", text)
            text = re.sub(r"(?m)^ConditionPath.*\n", "", text) if extra == "drop-conditions" else text
            return re.sub(
                r"(?m)^ExecStart=.*$",
                f"ExecStart=/usr/bin/flock --exclusive --no-fork {self.root}/lock {command}",
                text,
            )

        return self.link("model-brewery-lan-standby.service", edit)

    def test_standby_waits_for_a_data_directory_that_appears_after_boot(self):
        (self.root / "dispatch.json").write_text('{"hosts": {}}')
        data = self.root / "mounted-late"
        unit = self.standby(data, "/usr/bin/sleep 60")
        systemctl("start", "--no-block", unit)
        time.sleep(2)
        self.assertNotEqual(show(unit, "ActiveState"), "active", "started without its data")
        data.mkdir(mode=0o700)
        self.wait(lambda: show(unit, "ActiveState") == "active")

    def test_a_unit_that_cannot_start_stops_at_its_limit_and_runs_the_failure_unit(self):
        marker = self.root / "notified"
        template = f"brewery-unit-fail-{uuid.uuid4().hex}@.service"
        text = (UNITS / "model-brewery-failure@.service").read_text()
        text = re.sub(r"(?m)^ExecStart=.*\n", "", text)
        (self.root / template).write_text(text + f"ExecStart=/bin/sh -c 'echo %i >> {marker}'\n")
        systemctl("link", str(self.root / template))
        self.units.append(template)
        (self.root / "dispatch.json").write_text('{"hosts": {}}')

        def edit(text):
            text = text.replace("OnFailure=model-brewery-failure@", f"X-Failure={template[:-8]}")
            text = re.sub(r"(?m)^RestartSec=.*$", "RestartSec=100ms", text)
            text = re.sub(r"(?m)^Environment=BREWERY_WAIT_SECS=.*$", "Environment=BREWERY_WAIT_SECS=0", text)
            return re.sub(
                r"(?m)^Environment=BREWERY_DATA=.*$", f"Environment=BREWERY_DATA={self.root}/never", text
            )

        unit = self.link("model-brewery-lan-standby.service", edit)
        dropin = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "systemd/user"
        (dropin / f"{unit}.d").mkdir()
        (dropin / f"{unit}.d/failure.conf").write_text(
            f"[Unit]\nOnFailure={template.replace('@', '@test')}\n"
        )
        systemctl("daemon-reload")
        systemctl("start", "--no-block", unit)
        self.wait(lambda: show(unit, "ActiveState") == "failed", 40)
        self.wait(marker.exists)
        time.sleep(1)
        # One notice when the unit gives up, not one for each restart.
        self.assertEqual(marker.read_text(), "test\n")
        self.assertEqual(show(unit, "NRestarts"), "5")

    def test_tailnet_does_not_start_until_its_address_is_on_an_interface(self):
        def gateway(address):
            def edit(text):
                text = re.sub(r"(?m)^(EnvironmentFile|Environment)=.*\n", "", text)
                text = re.sub(
                    r"(?m)^WorkingDirectory=.*$",
                    f"WorkingDirectory={self.root}\nEnvironment=BREWERY_BIND={address}",
                    text,
                )
                return re.sub(r"(?m)^ExecStart=.*$", "ExecStart=/usr/bin/sleep 60", text)

            unit = self.link("model-brewery-tailnet.service", edit)
            systemctl("start", unit, check=False)
            return unit

        missing = gateway('"127.0.0.1 192.0.2.77"')
        self.assertNotEqual(show(missing, "ActiveState"), "active")
        self.assertEqual(show(gateway('"127.0.0.1 ::1"'), "ActiveState"), "active")

    @unittest.skipUnless(CONTROLLER, "set BREWERY_TEST_CONTROLLER to a built controller")
    def test_a_controller_restart_keeps_the_detached_worker_and_takes_the_lock_again(self):
        data = self.root / "data"
        data.mkdir(mode=0o700)
        (self.root / "dispatch.json").write_text(
            json.dumps({"hosts": {"alpha": {"local": True, "capabilities": {"inspect": True}}}})
        )
        fixture = Path(__file__).resolve().parents[2] / "crates/controller/tests/support/dispatch.py"
        shutil.copyfile(fixture, self.root / "fixture.py")
        pidfile = self.root / "worker.pid"
        dispatch = self.root / "dispatch"
        # As the real local worker does: a new session that outlives the request.
        dispatch.write_text(
            "#!/bin/sh\n"
            f"if [ ! -e {pidfile} ]; then\n"
            f"  setsid sleep 120 </dev/null >/dev/null 2>&1 &\n  echo $! > {pidfile}\nfi\n"
            f'exec /usr/bin/python3 {self.root}/fixture.py "$@"\n'
        )
        dispatch.chmod(0o700)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        unit = self.standby(data, CONTROLLER)
        config = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "systemd/user"
        (config / f"{unit}.d").mkdir()
        (config / f"{unit}.d/test.conf").write_text(
            "[Service]\n"
            f"Environment=BREWERY_LISTEN=127.0.0.1:{port}\n"
            f"Environment=BREWERY_DISPATCH={dispatch}\n"
            "Environment=BREWERY_POLL_MS=25\nEnvironment=TOKIO_WORKER_THREADS=2\n"
        )
        systemctl("daemon-reload")

        def request(path, body=None):
            req = Request(
                f"http://127.0.0.1:{port}{path}",
                data=None if body is None else json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with HTTP.open(req, timeout=2) as response:
                return json.load(response)

        systemctl("start", unit)
        self.wait(lambda: request("/api/state"))
        model = request("/api/models", {"host": "alpha", "kind": "gguf", "path": "/fixture/a.gguf"})
        request("/api/jobs", {"kind": "inspect", "input_ids": [model["id"]]})
        worker = int(self.wait(lambda: pidfile.read_text().strip()))
        self.addCleanup(subprocess.run, ["kill", "-KILL", str(worker)], stderr=subprocess.DEVNULL)
        before = show(unit, "MainPID")
        systemctl("restart", unit)
        self.assertTrue(Path(f"/proc/{worker}").exists(), "the restart killed the worker")
        # The worker must not hold the workflow lock, or the new controller waits for it.
        self.wait(lambda: request("/api/state"))
        self.assertNotEqual(show(unit, "MainPID"), before)


if __name__ == "__main__":
    unittest.main()
