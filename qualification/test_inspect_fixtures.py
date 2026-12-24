"""Inspect files that the formats' own writers produced.

The bytes in fixtures/inspect come from fixtures/inspect/generate.py. The
hand-built fixtures in the sibling tests share the reader's assumptions; these
do not.
"""

import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inspect_graphs
import portable_inspect

FIXTURES = Path(__file__).resolve().parent / "fixtures/inspect"
WEIGHT = [1.5, -2.25, 3.0, 4.5]


def installed(*names):
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    return unittest.skipIf(missing, "needs " + ", ".join(missing))


def values(name, tensor, count):
    page = portable_inspect.inspect(FIXTURES / name,
                                    dict(tensor=tensor, start=0, count=count))
    return page["tensors"][0]["values"]


def rows(name):
    page = portable_inspect.inspect(FIXTURES / name, dict(offset=0, limit=128))
    return {row["name"]: row for row in page["tensors"]}


class OnnxWriter(unittest.TestCase):
    """onnx.helper.make_tensor and onnx.save; stdlib only."""

    def read(self, name, count):
        found = inspect_graphs.inspect_weights(
            FIXTURES / "initializers.onnx", tensor=name, start=0, count=count)
        return next(row["values"] for row in found if row["name"] == name)

    def test_values(self):
        expected = {
            "float": WEIGHT,
            "int32": [-1, -5, 7],                    # sign-extended varints
            "int64": [-1, 2**40, 7],                 # packed int64_data
            "uint64": [1, 2**63],                    # packed uint64_data
            "int8": [-128, -1, 127],                 # int32_data
            "uint8": [0, 255],
            "int16": [-32768, 32767],
            "uint16": [0, 65535],
            "float16": [1.5, -2.0],
        }
        for name, want in expected.items():
            with self.subTest(name):
                self.assertEqual(self.read(name, len(want)), want)

    def test_sub_byte_types_say_why_they_have_no_values(self):
        with self.assertRaisesRegex(ValueError, "no value decoder for INT4"):
            self.read("int4", 3)

    def test_packed_dims_keep_the_shape(self):
        found = inspect_graphs.inspect_weights(FIXTURES / "packed_dims.onnx")
        self.assertEqual((found[0]["shape"], found[0]["bytes"]), ([2, 2], 16))


@installed("numpy")
class TorchWriter(unittest.TestCase):
    def test_state_dict(self):
        self.assertEqual({name: row["shape"] for name, row in rows("state_dict.pt").items()},
                         {"weight": [2, 2], "bias": [2]})
        self.assertEqual(values("state_dict.pt", "weight", 4), WEIGHT)

    def test_long_integers_and_e5m2_infinity(self):
        self.assertEqual(values("special.pt", "e5m2", 3), ["Infinity", "-Infinity", 1.5])


@installed("numpy")
class OtherWriters(unittest.TestCase):
    def check(self, file, tensor, want=WEIGHT):
        self.assertEqual(values(file, tensor, len(want)), want)

    def test_numpy_safetensors_gguf_and_tensorflow(self):
        self.check("arrays.npz", "weight.npy")
        self.check("weight.safetensors", "weight")
        self.check("weight.gguf", "weight")
        # TensorFlow writes the sidecar; only a registered directory may read it.
        found = inspect_graphs.inspect_weights(
            FIXTURES / "bundle.index", tensor="weight", start=0, count=4, allow_external=True)
        self.assertEqual(found[0]["values"], WEIGHT)

    @installed("h5py")
    def test_hdf5_and_keras(self):
        self.check("weight.h5", "layer/weight")
        self.check("model.keras", "layers/dense/vars/0")


if __name__ == "__main__":
    unittest.main()
