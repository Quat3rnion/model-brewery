"""The installer and its drift check, in a throw-away home directory."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from install import bridge_problems

SCRIPT = Path(__file__).with_name("install.py")


class Install(unittest.TestCase):
    def test_check_reports_drift_and_install_keeps_what_it_replaces(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = {k: v for k, v in os.environ.items() if k != "XDG_CONFIG_HOME"} | {"HOME": str(home)}

        def run(*args):
            return subprocess.run(
                [sys.executable, "-B", str(SCRIPT), *args],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )

        self.assertIn("MISSING", run("check").stdout)
        self.assertEqual(run("install").returncode, 0)
        caddy = home / ".local/lib/model-brewery/caddy"
        caddy.write_text("stub")
        caddy.chmod(0o700)
        tls = home / ".local/state/model-brewery-lan/tls"
        tls.mkdir(parents=True)
        for name in ("server.crt", "server.key"):
            (tls / name).write_text("stub")
            (tls / name).chmod(0o600)
        result = run("check")
        self.assertEqual(result.returncode, 0, result.stdout)

        gateway = home / ".local/state/model-brewery-lan/Caddyfile"
        gateway.write_text("local change")
        result = run("check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"DIFFERS  {gateway}", result.stdout)
        self.assertEqual(run("install").returncode, 1)
        self.assertEqual(gateway.read_text(), "local change")
        self.assertEqual(run("install", "--force").returncode, 0)
        self.assertEqual(run("check").returncode, 0)
        self.assertEqual([p.read_text() for p in gateway.parent.glob("Caddyfile.before-*")], ["local change"])

    def test_check_names_a_bridge_that_will_refuse_the_controller(self):
        def unit(argv, environment=""):
            return {
                "Environment": environment,
                "ExecStart": f"{{ path=/x ; argv[]={argv} ; ignore_errors=no ; pid=1 }}",
            }

        controller = unit("/usr/bin/flock --no-fork /l /r/new/bin/brewery", "A=1 BREWERY_DATA=/data")
        good = unit(
            "/usr/bin/python3 s.py serve --exe /r/new/bin/brewery --exe /r/old/bin/brewery --data-dir /data",
            "BREWERY_DATA=/default",
        )
        self.assertEqual(list(bridge_problems(good, controller)), [])
        bare = unit("/usr/bin/python3 s.py serve --exe /r/old/bin/brewery", "BREWERY_DATA=/default")
        self.assertEqual(len(list(bridge_problems(bare, controller))), 2)


if __name__ == "__main__":
    unittest.main()
