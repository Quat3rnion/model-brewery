"""Version and release note checks of ci/release.py."""

from pathlib import Path
import tempfile
import unittest

import release

CHANGELOG = """# Changelog

## [Unreleased]

### Added

- Not yet released.

## [0.2.0] - 2027-01-02

### Fixed

- A fix.

## [0.1.0] - 2026-12-25

- The first release.

[Unreleased]: https://example.invalid/compare
[0.2.0]: https://example.invalid/0.2.0
"""


class Release(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.put("Cargo.toml", '[workspace]\n[workspace.package]\nversion = "0.2.0"\n')
        self.put("crates/a/Cargo.toml", '[package]\nname = "a"\nversion.workspace = true\n')
        self.put("web/package.json", '{"version": "0.2.0"}')
        self.put("web/package-lock.json", '{"version": "0.2.0", "packages": {"": {"version": "0.2.0"}}}')
        self.put("INSTALL.md", "version=0.2.0\n")
        self.put("CHANGELOG.md", CHANGELOG)

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_the_version_comes_from_the_workspace(self):
        self.assertEqual(release.version(self.root), "0.2.0")
        self.assertEqual(release.version(self.root, tag="v0.2.0"), "0.2.0")

    def test_a_tag_that_differs_is_refused(self):
        for tag in ("v0.2.1", "0.2.0", "v0.2.0-rc1"):
            with self.assertRaisesRegex(SystemExit, "tag"):
                release.version(self.root, tag=tag)

    def test_a_copy_that_differs_is_refused(self):
        copies = {
            "crates/a/Cargo.toml": '[package]\nname = "a"\nversion = "0.2.0"\n',
            "web/package.json": '{"version": "0.1.9"}',
            "web/package-lock.json": '{"version": "0.2.0", "packages": {"": {"version": "0.1.9"}}}',
            "INSTALL.md": "version=0.1.9\n",
        }
        for name, text in copies.items():
            before = (self.root / name).read_text()
            self.put(name, text)
            with self.assertRaisesRegex(SystemExit, name.split("/")[-1]):
                release.version(self.root)
            self.put(name, before)

    def test_the_repository_has_one_version(self):
        release.version()

    def test_notes_are_the_section_of_the_version(self):
        notes = release.notes(self.root, "0.2.0")
        self.assertIn("- A fix.", notes)
        self.assertNotIn("first release", notes)
        self.assertNotIn("Not yet released", notes)
        self.assertIn("not release-qualified", notes)
        last = release.notes(self.root, "0.1.0")
        self.assertIn("first release", last)
        self.assertNotIn("example.invalid", last)

    def test_a_version_without_notes_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "CHANGELOG"):
            release.notes(self.root, "0.3.0")


if __name__ == "__main__":
    unittest.main()
