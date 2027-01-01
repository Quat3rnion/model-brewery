import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import coverage


class CoverageCheck(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()

    def run_check(self, rust=(8, 10), web=((5, 10), (3, 10)), floors=None, files=None):
        floors = floors or {"rust/engine": {"lines": 80}, "web": {"lines": 50, "branches": 30}}
        files = files or [("crates/engine/src/a.rs", rust)]
        (self.root / "policy.json").write_text(
            json.dumps({"goal": {"lines": 90, "branches": 80}, "floors": floors})
        )
        (self.root / "rust.json").write_text(
            json.dumps(
                {
                    "data": [
                        {
                            "files": [
                                {
                                    "filename": str(self.root / name),
                                    "summary": {"lines": {"covered": covered, "count": count}},
                                }
                                for name, (covered, count) in files
                            ]
                        }
                    ]
                }
            )
        )
        if web:
            (self.root / "web.json").write_text(
                json.dumps(
                    {
                        "total": {
                            metric: {"covered": covered, "total": total}
                            for metric, (covered, total) in zip(("lines", "branches"), web)
                        }
                    }
                )
            )
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = coverage.main(
                [
                    "--policy",
                    str(self.root / "policy.json"),
                    "--rust",
                    str(self.root / "rust.json"),
                    "--web",
                    str(self.root / "web.json"),
                ]
            )
        return status, output.getvalue()

    def test_values_at_the_floor_pass(self):
        status, output = self.run_check()
        self.assertEqual(status, 0, output)
        self.assertIn("goal: 90% lines, 80% branches", output)

    def test_a_value_below_its_floor_fails(self):
        for change in ({"rust": (799, 1000)}, {"web": ((5, 10), (2, 10))}):
            status, output = self.run_check(**change)
            self.assertEqual(status, 1)
            self.assertIn("below the floor", output)

    def test_files_of_one_crate_add_up_and_unexecuted_files_count(self):
        status, _ = self.run_check(
            files=[("crates/engine/src/a.rs", (8, 8)), ("crates/engine/src/b.rs", (0, 3))]
        )
        self.assertEqual(status, 1)

    def test_a_missing_report_fails(self):
        status, output = self.run_check(web=None)
        self.assertEqual(status, 1)
        self.assertIn("web.json", output)

    def test_an_empty_denominator_fails(self):
        for change in ({"rust": (0, 0)}, {"web": ((5, 10), (0, 0))}):
            status, output = self.run_check(**change)
            self.assertEqual(status, 1)
            self.assertIn("the report has no", output)

    def test_a_crate_without_a_floor_fails(self):
        status, output = self.run_check(
            files=[("crates/engine/src/a.rs", (8, 10)), ("crates/new/src/a.rs", (8, 10))]
        )
        self.assertEqual(status, 1)
        self.assertIn("rust/new: no floor", output)

    def test_a_workspace_crate_missing_from_instrumentation_fails(self):
        (self.root / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/*"]\n')
        (self.root / "crates/engine/src").mkdir(parents=True)
        (self.root / "crates/engine/Cargo.toml").write_text('[package]\nname = "engine"\n')
        (self.root / "crates/untested/src").mkdir(parents=True)
        (self.root / "crates/untested/Cargo.toml").write_text('[package]\nname = "untested"\n')
        status, output = self.run_check(files=[("crates/engine/src/a.rs", (8, 10))])
        self.assertEqual(status, 1)
        self.assertIn("rust/untested: workspace crate missing from coverage report", output)


if __name__ == "__main__":
    unittest.main()
