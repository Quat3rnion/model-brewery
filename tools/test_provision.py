"""The programs that the provisioning helpers run on a worker, run here in a test home."""

import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest

TOOLS = Path(__file__).parent
# The remote programs take the home directory from the password database.
WRAPPER = ("import pwd, sys, types\n"
           "home = sys.argv.pop(1)\n"
           "pwd.getpwuid = lambda uid: types.SimpleNamespace(pw_dir=home)\n"
           "exec(compile(sys.argv.pop(1), 'remote', 'exec'), {'__name__': '__main__'})\n")


def remote(tool, home, frame):
    program = runpy.run_path(str(TOOLS / tool))["REMOTE"]
    return subprocess.run([sys.executable, "-I", "-B", "-c", WRAPPER, str(home), program],
                          input=frame, capture_output=True, timeout=60)


def elf():
    machine = {"x86_64": 62, "aarch64": 183}[os.uname().machine]
    return b"\x7fELF\x02\x01".ljust(18, b"\0") + struct.pack("<H", machine) + b"body"


class WorkerInstall(unittest.TestCase):
    def test_a_damaged_published_bundle_is_replaced_and_kept(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        data = {name: name.encode() * 100 for name in ("brewery-worker", "brewery-engine")}
        files = {name: {"size": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
                 for name, blob in data.items()}
        frame = json.dumps({"op": "install", "id": "w1", "home": str(home), "arch": os.uname().machine,
                            "bundle_id": "a" * 64, "files": files}).encode() + b"\n"
        frame += b"".join(data.values())
        parent = home / ".local/share/model-brewery/workers/w1"
        bundle = parent / ("a" * 64)
        self.assertEqual(remote("brewery-provision", home, frame).returncode, 0)

        for damage in (lambda: (bundle / "brewery-engine").write_bytes(b"truncated"),
                       lambda: (bundle / "worker.json").unlink()):
            damage()
            result = remote("brewery-provision", home, frame)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(json.loads(result.stdout), {"installed": "a" * 64})
            self.assertEqual((bundle / "brewery-engine").read_bytes(), data["brewery-engine"])
            self.assertTrue((bundle / "worker.json").is_file())
        self.assertEqual(len(list(parent.glob(".damaged-*"))), 2, "the old files are kept")

        # A bundle that someone else can change is still refused.
        bundle.chmod(0o770)
        self.assertNotEqual(remote("brewery-provision", home, frame).returncode, 0)


class EditorInstall(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # The private scratch directory is made only for a model on another file system.
        other = "/dev/shm" if os.stat("/dev/shm").st_dev != self.home.stat().st_dev else None
        if other is None:
            self.skipTest("no second file system")
        self.disk = Path(self.enterContext(tempfile.TemporaryDirectory(dir=other)))
        (self.disk / "model").mkdir()

    def frame(self, helper, **extra):
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:") as tar:
            for name, blob in (("brewery-worker", elf()), ("brewery-engine", elf()),
                               ("brewery-weight-edit", helper), ("brewery-weight-tune", helper)):
                member = tarfile.TarInfo(name)
                member.size, member.mode = len(blob), 0o700
                tar.addfile(member, io.BytesIO(blob))
        data = archive.getvalue()
        header = {"worker": "w1", "model_directory": str(self.disk / "model"),
                  "generation": "0" * 8 + "-0000-0000-0000-" + "0" * 12, "size": len(data),
                  "sha256": hashlib.sha256(data).hexdigest(), **extra}
        return json.dumps(header).encode() + b"\n" + data

    def helper(self, before=""):
        answer = {"schema": "brewery.weight-runtime.v1", "formats": ["gguf", "hgn", "safetensors", "hf"],
                  "visual": True, "packed": True, "proof_source_fds": True}
        return (f"#!{sys.executable}\nimport json, sys, time\n{before}\n"
                "jobs = (['weight_tune'] if 'tune' in sys.argv[0] else\n"
                "        ['weight_inspect', 'weight_propose', 'weight_apply'])\n"
                f"print(json.dumps(dict({answer!r}, jobs=jobs)))\n").encode()

    def leftovers(self):
        parent = self.home / ".local/share/model-brewery/editors/w1"
        scratch = self.disk / "brewery-private-hf-scratch"
        return [p for root in (parent, scratch) if root.is_dir() for p in root.iterdir()]

    def test_install_publishes_the_editor_and_its_scratch_directory(self):
        result = remote("brewery-editor-provision", self.home, self.frame(self.helper()))
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(len(self.leftovers()), 2)

    def test_a_failed_publication_leaves_no_scratch_directory(self):
        parent = self.home / ".local/share/model-brewery/editors/w1"
        # The second probe creates the destination, so the final rename is refused.
        collide = (f"import os\nif 'tune' in sys.argv[0]:\n"
                   f"    os.makedirs({str(parent)!r} + '/' + '0'*8 + '-0000-0000-0000-' + '0'*12)")
        result = remote("brewery-editor-provision", self.home, self.frame(self.helper(collide)))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list((self.disk / "brewery-private-hf-scratch").iterdir()), [])

    def test_nothing_is_published_after_the_caller_gave_up(self):
        result = remote("brewery-editor-provision", self.home,
                        self.frame(self.helper("time.sleep(2)"), deadline=1))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.leftovers(), [])


if __name__ == "__main__":
    unittest.main()
