import json
from pathlib import Path
import tempfile
import unittest

from artifact_directory import new_directory


class NewDirectory(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "artifact"

    def test_a_failed_write_leaves_nothing_and_a_rerun_succeeds(self):
        with self.assertRaises(ValueError):
            with new_directory(self.output) as stage:
                (stage / "weights").write_bytes(b"w")
                (stage / "metadata.json").write_text(json.dumps({"loss": float("nan")}, allow_nan=False))
        self.assertEqual(list(self.root.iterdir()), [])
        with new_directory(self.output) as stage:
            self.assertFalse(self.output.exists())
            (stage / "weights").write_bytes(b"w")
        self.assertEqual([p.name for p in self.root.iterdir()], ["artifact"])
        self.assertEqual((self.output / "weights").read_bytes(), b"w")

    def test_an_existing_output_is_kept(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            with new_directory(self.output):
                pass
        self.assertEqual([p.name for p in self.root.iterdir()], ["artifact"])


if __name__ == "__main__":
    unittest.main()
