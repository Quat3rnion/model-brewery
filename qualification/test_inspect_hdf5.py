"""Contract tests for the bounded HDF5/Keras weight inspector."""

import io
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

try:
    import h5py
    import numpy as np
except ImportError:  # h5py is an optional dependency of the inspector
    h5py = None
    np = None

import inspect_hdf5
from inspect_hdf5 import inspect_weights


@unittest.skipUnless(h5py, "h5py not installed; run inside /arboretum/h5inspect-venv")
class InspectHDF5(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, build, name="weights.h5"):
        path = self.root / name
        with h5py.File(path, "w") as handle:
            build(handle)
        return path

    def rows_for(self, path, **kwargs):
        return {row["name"]: row for row in inspect_weights(path, **kwargs)}

    def test_inventory_lists_sorted_dataset_metadata(self):
        def build(f):
            f.create_dataset("model/dense/kernel",
                             data=np.arange(24, dtype=np.float32).reshape(2, 3, 4))
            f.create_dataset("model/bias", data=np.arange(3, dtype=np.float64))
            f.create_dataset("flags", data=np.array([True, False]))
            f.create_dataset("names", data=np.array([b"alpha", b"beta"], dtype=object))
            f.create_dataset("step", data=np.float64(7.0))

        rows = inspect_weights(self.write(build))
        self.assertEqual([row["name"] for row in rows],
                         ["flags", "model/bias", "model/dense/kernel", "names", "step"])
        by_name = {row["name"]: row for row in rows}
        self.assertEqual(by_name["model/dense/kernel"]["dtype"], "float32")
        self.assertEqual(by_name["model/dense/kernel"]["shape"], [2, 3, 4])
        self.assertEqual(by_name["model/dense/kernel"]["bytes"], 96)
        self.assertEqual(by_name["names"]["dtype"], "object")
        self.assertEqual(by_name["step"]["shape"], [])
        for row in rows:
            self.assertNotIn("values", row)

    def test_values_are_flat_row_major_slices(self):
        data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)

        def build(f):
            f.create_dataset("t", data=data, chunks=(1, 1, 2))

        path = self.write(build)
        partial = self.rows_for(path, tensor="t", start=5, count=7)["t"]
        self.assertEqual(partial["values"], data.reshape(-1)[5:12].tolist())
        full = self.rows_for(path, tensor="t", start=0, count=24)["t"]
        self.assertEqual(full["values"], data.reshape(-1).tolist())

    def test_scalar_and_empty_and_overlong_slices(self):
        def build(f):
            f.create_dataset("s", data=np.float32(1.5))
            f.create_dataset("e", data=np.zeros(0, dtype=np.float32))

        path = self.write(build)
        self.assertEqual(self.rows_for(path, tensor="s", start=0, count=1)["s"]["values"],
                         [1.5])
        self.assertEqual(self.rows_for(path, tensor="e", start=0, count=0)["e"]["values"], [])
        for start, count in ((1, 1), (0, 2)):
            with self.subTest(start=start, count=count):
                with self.assertRaises(ValueError) as caught:
                    inspect_weights(path, tensor="s", start=start, count=count)
                self.assertIn("slice exceeds tensor", str(caught.exception))

    def test_hard_links_are_deduplicated(self):
        def build(f):
            dataset = f.create_dataset("a/t", data=np.arange(4, dtype=np.float32))
            f["alias"] = dataset

        rows = inspect_weights(self.write(build))
        self.assertEqual(len(rows), 1)
        self.assertIn(rows[0]["name"], ("a/t", "alias"))

    def test_soft_link_is_rejected(self):
        def build(f):
            f.create_dataset("t", data=np.arange(4, dtype=np.float32))
            f["soft"] = h5py.SoftLink("t")

        with self.assertRaises(ValueError) as caught:
            inspect_weights(self.write(build))
        self.assertIn("only hard links", str(caught.exception))

    def test_external_link_is_rejected(self):
        other = self.write(
            lambda f: f.create_dataset("d", data=np.arange(4, dtype=np.float32)),
            "other.h5")

        def build(f):
            f.create_dataset("t", data=np.arange(4, dtype=np.float32))
            f["ext"] = h5py.ExternalLink(other.name, "/d")

        with self.assertRaises(ValueError) as caught:
            inspect_weights(self.write(build))
        self.assertIn("only hard links", str(caught.exception))

    def test_virtual_dataset_is_rejected(self):
        def build(f):
            src = f.create_dataset("src", data=np.arange(8, dtype=np.float32).reshape(2, 4))
            h5py.h5ds.set_label(src.id, 0, b"r")
            h5py.h5ds.set_label(src.id, 1, b"c")
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_layout(h5py.h5d.VIRTUAL)
            view = h5py.h5d.create(f.id, b"view", src.id.get_type(), src.id.get_space(), dcpl)
            h5py.h5ds.attach_scale(view, src.id, 0)
            h5py.h5ds.attach_scale(view, src.id, 1)
            view.close()
            dcpl.close()

        with self.assertRaises(ValueError) as caught:
            inspect_weights(self.write(build))
        self.assertIn("virtual dataset", str(caught.exception))

    def test_nonbuiltin_filter_is_rejected(self):
        def build(f):
            src = f.create_dataset("src", data=np.arange(8, dtype=np.float32).reshape(2, 4))
            fpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            fpl.set_chunk((2, 2))
            fpl.set_filter(31415, h5py.h5z.FLAG_OPTIONAL, None)
            plugin = h5py.h5d.create(f.id, b"plugin", src.id.get_type(),
                                     src.id.get_space(), fpl)
            plugin.close()
            fpl.close()

        with self.assertRaises(ValueError) as caught:
            inspect_weights(self.write(build))
        self.assertIn("not a builtin", str(caught.exception))

    def test_builtin_compression_is_accepted(self):
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

        def build(f):
            f.create_dataset("gz", data=data, compression="gzip",
                             compression_opts=4, shuffle=True)

        path = self.write(build)
        row = self.rows_for(path, tensor="gz", start=0, count=24)["gz"]
        self.assertEqual(row["values"], data.reshape(-1).tolist())

    def test_external_storage_is_rejected(self):
        raw = self.root / "raw.bin"
        np.arange(24, dtype=np.float32).tofile(raw)

        def build(f):
            f.create_dataset("store", shape=(2, 3, 4), dtype="f4",
                             external=[(str(raw), 0, raw.stat().st_size)])

        with self.assertRaises(ValueError) as caught:
            inspect_weights(self.write(build))
        self.assertIn("external storage", str(caught.exception))

    def test_flat_slice_reads_only_the_requested_box(self):
        def build(f):
            huge = f.create_dataset("huge", shape=(2**22, 2**22), dtype="f8",
                                    chunks=(64, 64))
            block = np.arange(256, dtype=np.float64).reshape(16, 16)
            huge[0:16, 0:16] = block

        path = self.write(build)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row = self.rows_for(path, tensor="huge", start=5, count=8)["huge"]
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self.assertEqual(row["values"], [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
        self.assertLess(after - before, 16 << 20, "slice read loaded whole rows")

    def test_plugin_preload_is_disabled_before_h5py_import(self):
        code = (
            "import os, sys;"
            f"sys.path.insert(0, {str(TOOLS)!r});"
            "import inspect_hdf5;"
            "inspect_hdf5._load_h5py();"
            "print(os.environ.get('HDF5_PLUGIN_PRELOAD'))"
        )
        result = subprocess.run([sys.executable, "-B", "-c", code],
                                text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "::")

    def test_symlink_is_rejected(self):
        path = self.write(lambda f: f.create_dataset("t", data=np.arange(4)))
        link = self.root / "link.h5"
        link.symlink_to(path)
        with self.assertRaises(ValueError) as caught:
            inspect_weights(link)
        self.assertIn("symlink", str(caught.exception))

    def keras_archive(self, payload=b"x" * 100, name="model.keras"):
        path = self.root / name
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("model.weights.h5", payload)
        return path

    def test_keras_member_cap_is_enforced(self):
        archive = self.keras_archive()
        original = inspect_hdf5.MAX_KERAS_MEMBER_BYTES
        inspect_hdf5.MAX_KERAS_MEMBER_BYTES = 16
        try:
            with self.assertRaises(ValueError) as caught:
                inspect_weights(archive)
            self.assertIn("extraction cap", str(caught.exception))
        finally:
            inspect_hdf5.MAX_KERAS_MEMBER_BYTES = original

    def test_keras_extraction_requires_disk_reserve(self):
        archive = self.keras_archive()
        with mock.patch("shutil.disk_usage",
                        return_value=mock.Mock(free=1024)):
            with self.assertRaises(ValueError) as caught:
                inspect_weights(archive)
        self.assertIn("disk space", str(caught.exception))

    def test_keras_archive_and_raw_keras_are_supported(self):
        buffer = io.BytesIO()
        with h5py.File(buffer, "w") as f:
            f.create_dataset("layer/kernel", data=np.arange(8, dtype=np.float32).reshape(2, 4))
        archive = self.root / "model.keras"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("model.metadata.json", "{}")
            zf.writestr("model.weights.h5", buffer.getvalue())
        self.assertEqual([row["name"] for row in inspect_weights(archive)], ["layer/kernel"])

        raw = self.root / "raw.keras"
        with h5py.File(raw, "w") as f:
            f.create_dataset("layer/kernel", data=np.arange(8, dtype=np.float32).reshape(2, 4))
        self.assertEqual([row["name"] for row in inspect_weights(raw)], ["layer/kernel"])

        empty = self.root / "empty.keras"
        with zipfile.ZipFile(empty, "w") as zf:
            zf.writestr("model.metadata.json", "{}")
        with self.assertRaises(ValueError) as caught:
            inspect_weights(empty)
        self.assertIn("HDF5 member", str(caught.exception))

    def test_values_are_json_safe_python_scalars(self):
        def build(f):
            f.create_dataset("big", data=np.array([2**62 + 123, -(2**62)], dtype=np.int64))
            f.create_dataset("fl", data=np.array([math.nan, math.inf, -0.0]))
            f.create_dataset("strs", data=np.array([b"\xc3\xa9", b"\xff"], dtype=object))

        path = self.write(build)
        big = self.rows_for(path, tensor="big", start=0, count=2)["big"]["values"]
        self.assertEqual(big, [2**62 + 123, -(2**62)])
        self.assertTrue(all(type(v) is int for v in big))
        json.dumps({"values": big})
        fl = self.rows_for(path, tensor="fl", start=0, count=3)["fl"]["values"]
        self.assertTrue(math.isnan(fl[0]))
        self.assertEqual(fl[1], math.inf)
        strs = self.rows_for(path, tensor="strs", start=0, count=2)["strs"]["values"]
        self.assertEqual(strs, ["\u00e9", "\u00ff"])  # UTF-8 first, latin-1 fallback
        json.dumps({"values": strs})

    def test_complex_values_have_no_decoder(self):
        def build(f):
            f.create_dataset("c", data=np.array([1 + 2j], dtype=np.complex64))

        path = self.write(build)
        with self.assertRaises(ValueError) as caught:
            inspect_weights(path, tensor="c", start=0, count=1)
        self.assertIn("no value decoder", str(caught.exception))

    def test_file_without_datasets_is_rejected(self):
        path = self.write(lambda f: f.create_group("only"))
        with self.assertRaises(ValueError) as caught:
            inspect_weights(path)
        self.assertIn("no datasets", str(caught.exception))

    def test_unsupported_suffix_is_rejected(self):
        path = self.write(lambda f: f.create_dataset("t", data=np.arange(2)))
        plain = self.root / "weights.bin"
        plain.write_bytes(path.read_bytes())
        with self.assertRaises(ValueError) as caught:
            inspect_weights(plain)
        self.assertIn(".h5", str(caught.exception))


if __name__ == "__main__":
    unittest.main()