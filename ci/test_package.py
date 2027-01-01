"""Checks of deploy/package.py: what a release refuses, and its fixed form."""

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))
import package  # noqa: E402


class Package(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def put(self, name, data=b"x", mode=0o644):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)
        return path

    def test_a_dirty_tree_is_refused(self):
        def git(*args):
            subprocess.run(
                ["git", "-C", self.root, "-c", "user.name=a", "-c", "user.email=a@b", *args],
                check=True,
                capture_output=True,
            )

        git("init", "-q")
        self.put("file")
        git("add", "file")
        git("commit", "-qm", "one")
        revision, epoch = package.source_identity(self.root)
        self.assertRegex(revision, r"^[0-9a-f]{40}$")
        self.assertGreater(epoch, 0)
        self.put("untracked")
        with self.assertRaisesRegex(SystemExit, "changes"):
            package.source_identity(self.root)

    def test_a_binary_of_another_revision_is_refused(self):
        self.put("brewery", b"#!/bin/sh\necho 'brewery 0.1.0 (abc)'\n", 0o755)
        package.check_binary(self.root / "brewery", "brewery 0.1.0 (abc)")
        with self.assertRaisesRegex(SystemExit, "brewery"):
            package.check_binary(self.root / "brewery", "brewery 0.1.0 (def)")

    def test_a_local_path_in_any_file_is_refused(self):
        self.put("bin/a", b"\0panic at /home/somebody/src/lib.rs\0")
        package.check_no_local_names(self.root, ["/home/other"])
        with self.assertRaisesRegex(SystemExit, "bin/a"):
            package.check_no_local_names(self.root, ["/home/somebody"])

    def test_a_system_directory_is_not_a_local_name(self):
        names = package.local_names(Path("/srv/checkout"), Path("/target"), Path("/root/.cargo"))
        self.assertLessEqual({"/srv/checkout", "/root/.cargo"}, set(names))
        # "/proc/root" and "release/target" are in every binary and name nobody.
        self.assertFalse({"/root", "/target"} & set(names))

    def test_checksums_cover_every_file_and_detect_a_change(self):
        self.put("REVISION")
        self.put("bin/a")
        self.put("b")
        package.write_checksums(self.root)
        self.assertEqual(
            [line.split("  ")[1] for line in (self.root / "SHA256SUMS").read_text().splitlines()],
            ["b", "bin/a"],
        )
        package.verify_checksums(self.root)
        self.put("extra")
        with self.assertRaisesRegex(SystemExit, "extra"):
            package.verify_checksums(self.root)
        (self.root / "extra").unlink()
        self.put("b", b"changed")
        with self.assertRaisesRegex(SystemExit, "b"):
            package.verify_checksums(self.root)

    def test_the_tarball_is_the_same_for_the_same_files(self):
        self.put("tree/z", b"z")
        self.put("tree/a/run", b"#!/bin/sh\n", 0o500)
        package.write_tarball(self.root / "tree", self.root / "one.tar.gz", "top", 1700000000)
        os.utime(self.root / "tree/z", (1, 1))
        (self.root / "tree/z").chmod(0o400)
        package.write_tarball(self.root / "tree", self.root / "two.tar.gz", "top", 1700000000)
        data = (self.root / "one.tar.gz").read_bytes()
        self.assertEqual(data, (self.root / "two.tar.gz").read_bytes())
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            members = tar.getmembers()
        self.assertEqual([m.name for m in members], ["top", "top/a", "top/a/run", "top/z"])
        self.assertEqual(
            {(m.uid, m.gid, m.uname, m.gname, m.mtime) for m in members}, {(0, 0, "", "", 1700000000)}
        )
        self.assertEqual([m.mode for m in members], [0o755, 0o755, 0o755, 0o644])

    def test_a_bundled_npm_package_needs_its_license_text(self):
        self.put(
            "node_modules/@a/b/package.json", json.dumps({"version": "1.0.0", "license": "MIT"}).encode()
        )
        with self.assertRaisesRegex(SystemExit, "@a/b"):
            package.npm_packages(self.root / "node_modules", ["@a/b"])
        self.put("node_modules/@a/b/license", b"MIT text")
        self.assertEqual(
            package.npm_packages(self.root / "node_modules", ["@a/b"]), [("@a/b", "1.0.0", "MIT", "MIT text")]
        )

    def test_resolve_target_supports_x86_64_and_aarch64(self):
        self.assertEqual(
            package.resolve_target(None, host_machine="x86_64"),
            ("x86_64", "x86_64-unknown-linux-gnu", 62, False),
        )
        self.assertEqual(
            package.resolve_target(None, host_machine="aarch64"),
            ("aarch64", "aarch64-unknown-linux-gnu", 183, False),
        )
        self.assertEqual(
            package.resolve_target("aarch64-unknown-linux-gnu", host_machine="x86_64"),
            ("aarch64", "aarch64-unknown-linux-gnu", 183, True),
        )
        with self.assertRaisesRegex(SystemExit, "unsupported"):
            package.resolve_target("riscv64gc-unknown-linux-gnu", host_machine="x86_64")

    def test_check_elf_arch_verifies_machine_header(self):
        header_x64 = b"\x7fELF\x02\x01\x01" + b"\x00" * 11 + (62).to_bytes(2, "little")
        header_arm = b"\x7fELF\x02\x01\x01" + b"\x00" * 11 + (183).to_bytes(2, "little")
        bin_x64 = self.put("bin/x64", header_x64, 0o755)
        bin_arm = self.put("bin/arm", header_arm, 0o755)
        package.check_elf_arch(bin_x64, 62)
        package.check_elf_arch(bin_arm, 183)
        with self.assertRaisesRegex(SystemExit, "ELF machine"):
            package.check_elf_arch(bin_x64, 183)


if __name__ == "__main__":
    unittest.main()
