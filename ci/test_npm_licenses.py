"""Tests for ci/npm_licenses.py."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import npm_licenses


class NpmLicenseCheck(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()

    def run_check(self, packages, allow=None, dev_allow=None):
        allow = ["Apache-2.0", "MIT", "BSD-3-Clause"] if allow is None else allow
        dev_allow = ["MPL-2.0"] if dev_allow is None else dev_allow
        (self.root / "deny.toml").write_text(f"[licenses]\nallow = {json.dumps(allow)}\n")
        (self.root / "policy.json").write_text(
            json.dumps(
                {
                    "allow": ["OFL-1.1"],
                    "dev_allow": {lic: "dev tool" for lic in dev_allow},
                }
            )
        )
        lock = {"lockfileVersion": 3, "packages": {"": {"version": "0.1.0"}, **packages}}
        (self.root / "package-lock.json").write_text(json.dumps(lock))
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = npm_licenses.main(
                [
                    "--lockfile",
                    str(self.root / "package-lock.json"),
                    "--deny",
                    str(self.root / "deny.toml"),
                    "--policy",
                    str(self.root / "policy.json"),
                ]
            )
        return status, output.getvalue()

    def test_allowed_and_compound_spdx_expressions_pass(self):
        status, output = self.run_check(
            {
                "node_modules/a": {"version": "1.0.0", "license": "MIT"},
                "node_modules/b": {"version": "1.0.0", "license": "(MIT OR GPL-3.0-only)"},
                "node_modules/c": {"version": "1.0.0", "license": "(MIT AND BSD-3-Clause)"},
                "node_modules/d": {"version": "1.0.0", "license": "OFL-1.1"},
                "node_modules/e": {"version": "1.0.0", "license": "MPL-2.0", "dev": True},
            }
        )
        self.assertEqual(status, 0, output)
        self.assertIn("5 npm packages", output)

    def test_disallowed_license_fails(self):
        status, output = self.run_check(
            {
                "node_modules/gpl": {"version": "1.0.0", "license": "GPL-3.0-only"},
            }
        )
        self.assertEqual(status, 1)
        self.assertIn("node_modules/gpl", output)
        self.assertIn("GPL-3.0-only", output)

    def test_dev_only_license_rejected_for_non_dev_package(self):
        status, output = self.run_check(
            {
                "node_modules/prod-mpl": {"version": "1.0.0", "license": "MPL-2.0"},
            }
        )
        self.assertEqual(status, 1)
        self.assertIn("node_modules/prod-mpl", output)

    def test_and_expression_requires_every_branch(self):
        status, output = self.run_check(
            {
                "node_modules/mixed": {"version": "1.0.0", "license": "(MIT AND GPL-3.0-only)"},
            }
        )
        self.assertEqual(status, 1)
        self.assertIn("node_modules/mixed", output)

    def test_missing_license_fails(self):
        status, output = self.run_check(
            {
                "node_modules/unlicensed": {"version": "1.0.0"},
            }
        )
        self.assertEqual(status, 1)
        self.assertIn("missing license", output)

    def test_missing_lockfile_fails(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = npm_licenses.main(
                [
                    "--lockfile",
                    str(self.root / "missing.json"),
                    "--deny",
                    str(self.root / "deny.toml"),
                    "--policy",
                    str(self.root / "policy.json"),
                ]
            )
        self.assertEqual(status, 1)
        self.assertIn("npm license check failed", output.getvalue())


if __name__ == "__main__":
    unittest.main()
