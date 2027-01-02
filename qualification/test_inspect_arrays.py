"""Public API regressions for bounded NumPy and torch-ZIP weight inspection.

Fixtures are hand-built with stdlib pickling so the suite needs only stdlib and
numpy; the reader under test must never import torch or execute pickle code.
"""

import io
import pickle
import struct
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import inspect_arrays  # noqa: E402


# --- torch-style pickle fixtures ------------------------------------------------


def _rebuild_tensor_v2(*args, **kwargs):
    raise AssertionError("pickle code was executed")


_rebuild_tensor_v2.__module__ = "torch._utils"


def _rebuild_tensor_v3(*args, **kwargs):
    raise AssertionError("pickle code was executed")


_rebuild_tensor_v3.__module__ = "torch._utils"


def _rebuild_parameter(*args, **kwargs):
    raise AssertionError("pickle code was executed")


_rebuild_parameter.__module__ = "torch._utils"


def _fake_torch_modules():
    torch = types.ModuleType("torch")
    torch.__path__ = []
    utils = types.ModuleType("torch._utils")
    utils.__path__ = []
    torch._utils = utils
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    utils._rebuild_tensor_v3 = _rebuild_tensor_v3
    utils._rebuild_parameter = _rebuild_parameter
    sys.modules["torch"] = torch
    sys.modules["torch._utils"] = utils
    return torch


TORCH = _fake_torch_modules()


def storage_class(name):
    cls = type(name, (), {})
    cls.__module__ = "torch"
    cls.__qualname__ = name
    setattr(TORCH, name, cls)
    return cls


STORAGE_CLASSES = {
    name: storage_class(name)
    for name in (
        "BoolStorage",
        "ByteStorage",
        "CharStorage",
        "ShortStorage",
        "IntStorage",
        "LongStorage",
        "HalfStorage",
        "BFloat16Storage",
        "FloatStorage",
        "DoubleStorage",
        "ComplexFloatStorage",
        "ComplexDoubleStorage",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e8m0fnu",
        "UntypedStorage",
    )
}


class StorageMarker:
    def __init__(self, storage_name, key, numel):
        self.storage_name = storage_name
        self.key = key
        self.numel = numel


class TorchPickler(pickle.Pickler):
    def persistent_id(self, obj):
        if isinstance(obj, StorageMarker):
            return ("storage", STORAGE_CLASSES[obj.storage_name], obj.key, "cpu", obj.numel)
        return None


class TensorProxy:
    """Pickle stand-in mirroring torch._utils._rebuild_tensor_v2 arguments."""

    def __init__(self, marker, offset, shape, strides, rebuild="_rebuild_tensor_v2", metadata=None):
        args = (marker, offset, tuple(shape), tuple(strides), False, None)
        if rebuild == "_rebuild_tensor_v3":
            args += (metadata,)
        self.args = args
        self.rebuild = getattr(TORCH._utils, rebuild)

    def __reduce__(self):
        return (self.rebuild, self.args)


class ParameterProxy:
    """Mirrors torch pickling a Parameter: _rebuild_parameter(tensor, grad, hooks)."""

    def __init__(self, inner, requires_grad=True):
        self.inner, self.requires_grad = inner, requires_grad

    def __reduce__(self):
        return (TORCH._utils._rebuild_parameter, (self.inner, self.requires_grad, None))


def write_pt_raw(path, pkl_bytes, storages, prefix="real/"):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr(prefix + "data.pkl", pkl_bytes)
        zf.writestr(prefix + ".format_version", "1")
        zf.writestr(prefix + ".storage_alignment", "512")
        zf.writestr(prefix + "byteorder", "little")
        for key, raw in storages.items():
            zf.writestr(prefix + f"data/{key}", raw)


def write_pt(path, obj, storages, prefix="real/"):
    """storages: mapping of storage key to raw bytes; members follow torch.save."""
    buf = io.BytesIO()
    TorchPickler(buf, protocol=2).dump(obj)
    write_pt_raw(path, buf.getvalue(), storages, prefix)


def sparse_npy(shape, payload):
    """A v1.0 NPY header declaring a huge array with a truncated payload."""
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}}}"
    pad = (-(12 + len(header))) % 64
    return (
        b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header) + pad) + header.encode() + b" " * pad + payload
    )


def tensor(proxy_marker, offset, shape, strides, rebuild="_rebuild_tensor_v2", metadata=None):
    return TensorProxy(proxy_marker, offset, shape, strides, rebuild, metadata)


def _ghost_rebuild():
    return None


_ghost_rebuild.__module__ = "no_such_module_xyz"


class _Ghost:
    def __reduce__(self):
        return (_ghost_rebuild, ())


class _Plain:
    pass


# --- suite -----------------------------------------------------------------------


class InspectWeights(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="inspect-arrays-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    # NumPy NPY

    def test_npy_inventory_and_flat_slice(self):
        path = self.root / "layer.npy"
        np.save(path, np.array([[1.5, -2.25, 3.0], [4.0, 5.5, -6.125]], dtype=np.float32))
        entries = inspect_arrays.inspect_weights(path)
        self.assertEqual(entries, [{"name": "layer", "dtype": "float32", "shape": [2, 3], "bytes": 24}])
        full = inspect_arrays.inspect_weights(path, tensor="layer")
        self.assertEqual(full[0]["values"], [1.5, -2.25, 3.0, 4.0, 5.5, -6.125])
        sliced = inspect_arrays.inspect_weights(path, tensor="layer", start=2, count=3)
        self.assertEqual(sliced[0]["values"], [3.0, 4.0, 5.5])
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, tensor="missing")
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, start=1)

    def test_npy_rejects_unsupported_dtype(self):
        path = self.root / "wide.npy"
        np.save(path, np.array([1.0], dtype=np.longdouble))
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path)

    def test_npz_inventory_lists_members_sorted(self):
        path = self.root / "stack.npz"
        np.savez(path, b=np.arange(4, dtype=np.int64), a=np.array([1, 2], dtype=np.int32))
        entries = inspect_arrays.inspect_weights(path)
        self.assertEqual([e["name"] for e in entries], ["a.npy", "b.npy"])
        self.assertEqual(entries[0], {"name": "a.npy", "dtype": "int32", "shape": [2], "bytes": 8})
        values = inspect_arrays.inspect_weights(path, tensor="b.npy")
        self.assertEqual(values[1]["values"], [0, 1, 2, 3])

    # torch ZIP state dicts

    def test_pt_state_dict_inventory_values_and_no_pickle_execution(self):
        path = self.root / "model.pth"
        weights = np.array([[1.5, -2.5], [3.0, 4.25]], dtype=np.float32)
        counter = np.array([7, -9], dtype=np.int64)
        storages = {"0": weights.tobytes(), "1": counter.tobytes()}
        obj = {
            "layer.weight": tensor(StorageMarker("FloatStorage", "0", 4), 0, (2, 2), (2, 1)),
            "step": tensor(StorageMarker("LongStorage", "1", 2), 0, (2,), (1,)),
        }
        write_pt(path, obj, storages)
        entries = inspect_arrays.inspect_weights(path)
        self.assertEqual(
            entries,
            [
                {"name": "layer.weight", "dtype": "float32", "shape": [2, 2], "bytes": 16},
                {"name": "step", "dtype": "int64", "shape": [2], "bytes": 16},
            ],
        )
        # The fixture rebuild functions raise when executed; a clean result proves
        # the reader ran no pickle code and imported no torch.
        got = inspect_arrays.inspect_weights(path, tensor="layer.weight")
        self.assertEqual(got[0]["values"], [1.5, -2.5, 3.0, 4.25])
        got = inspect_arrays.inspect_weights(path, tensor="step", start=1)
        self.assertEqual(got[1]["values"], [-9])

    def test_pt_bfloat16_and_float8_values(self):
        path = self.root / "mixed.bin"
        bf16 = struct.pack("<4H", 0x3FC0, 0xC000, 0x4000, 0x3F80)  # 1.5, -2, 2, 1
        f8 = bytes([0x3C, 0xC0, 0x00, 0x7F])  # 1.5, -2, 0, NaN
        storages = {"0": bf16, "1": f8}
        obj = {
            "b": tensor(StorageMarker("BFloat16Storage", "0", 4), 0, (2, 2), (2, 1)),
            "f": tensor(StorageMarker("float8_e4m3fn", "1", 4), 0, (4,), (1,)),
        }
        write_pt(path, obj, storages)
        entries = inspect_arrays.inspect_weights(path)
        self.assertEqual([e["dtype"] for e in entries], ["bfloat16", "float8_e4m3fn"])
        by_name = {e["name"]: e for e in inspect_arrays.inspect_weights(path)}
        got_b = inspect_arrays.inspect_weights(path, tensor="b")[0]["values"]
        self.assertEqual(by_name["b"]["shape"], [2, 2])
        got_f = inspect_arrays.inspect_weights(path, tensor="f")
        got_f = [e for e in got_f if e["name"] == "f"][0]["values"]
        self.assertEqual(got_b, [1.5, -2.0, 2.0, 1.0])
        self.assertEqual(got_f[:3], [1.5, -2.0, 0.0])
        import math

        self.assertTrue(math.isnan(got_f[3]))

    def test_pt_parameter_and_untyped_float8_storage(self):
        # Real torch 2.x wraps Parameters in _rebuild_parameter and persists
        # new dtypes as untyped bytes with the dtype as v3 metadata.
        path = self.root / "params.pt"
        weights = np.array([1.5, -2.0], dtype=np.float32)
        f8 = bytes([0x3C, 0xC0])  # 1.5, -2.0 in float8_e4m3fn
        storages = {"0": weights.tobytes(), "1": f8}
        obj = {
            "head.weight": ParameterProxy(tensor(StorageMarker("FloatStorage", "0", 2), 0, (2,), (1,))),
            "f8": tensor(
                StorageMarker("UntypedStorage", "1", 2),
                0,
                (2,),
                (1,),
                rebuild="_rebuild_tensor_v3",
                metadata=STORAGE_CLASSES["float8_e4m3fn"],
            ),
        }
        write_pt(path, obj, storages)
        entries = inspect_arrays.inspect_weights(path)
        self.assertEqual(
            entries,
            [
                {"name": "f8", "dtype": "float8_e4m3fn", "shape": [2], "bytes": 2},
                {"name": "head.weight", "dtype": "float32", "shape": [2], "bytes": 8},
            ],
        )
        got = [e for e in inspect_arrays.inspect_weights(path, tensor="f8") if e["name"] == "f8"]
        self.assertEqual(got[0]["values"], [1.5, -2.0])

    def test_pt_shared_storage_offsets_resolve_exactly(self):
        # Two tensors over one storage at different offsets (torch view case).
        path = self.root / "shared.pt"
        base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        obj = {
            "first": tensor(StorageMarker("FloatStorage", "0", 4), 0, (2,), (1,)),
            "second": tensor(StorageMarker("FloatStorage", "0", 4), 2, (2,), (1,)),
        }
        write_pt(path, obj, {"0": base.tobytes()})
        first = [e for e in inspect_arrays.inspect_weights(path, tensor="first") if e["name"] == "first"][0][
            "values"
        ]
        second = [e for e in inspect_arrays.inspect_weights(path, tensor="second") if e["name"] == "second"][
            0
        ]["values"]
        self.assertEqual(first, [1.0, 2.0])
        self.assertEqual(second, [3.0, 4.0])

    def test_pt_storage_size_mismatch_and_missing_pickle_are_refused(self):
        # An oversized storage member is impossible and fails inventory; a short
        # member is sparse metadata and fails only when its bytes are read.
        path = self.root / "bad.pt"
        obj = {"w": tensor(StorageMarker("FloatStorage", "0", 4), 0, (2, 2), (2, 1))}
        write_pt(path, obj, {"0": b"\x00" * 32})
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path)
        write_pt(path, obj, {"0": b"\x00" * 8})
        self.assertEqual(inspect_arrays.inspect_weights(path)[0]["bytes"], 16)
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, tensor="w")
        obj = {"w": tensor(StorageMarker("FloatStorage", "0", 4), 0, (2, 2), (2, 1))}
        write_pt(path, obj, {})
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path)

    def test_npy_sparse_inventory_and_bounded_window(self):
        path = self.root / "sparse.npy"
        path.write_bytes(sparse_npy((10_000_000,), struct.pack("<2f", 1.0, 1.0)))
        entries = inspect_arrays.inspect_weights(path)
        self.assertEqual(
            entries, [{"name": "sparse", "dtype": "float32", "shape": [10_000_000], "bytes": 40_000_000}]
        )
        window = inspect_arrays.inspect_weights(path, tensor="sparse", start=0, count=2)
        self.assertEqual(window[0]["values"], [1.0, 1.0])
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, tensor="sparse", start=2, count=2)

    def test_npz_sparse_member_rejects_overrun(self):
        path = self.root / "sparse.npz"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("big.npy", sparse_npy((10_000_000,), struct.pack("<2f", 2.0, 2.0)))
        entries = inspect_arrays.inspect_weights(path)
        self.assertEqual(entries[0]["bytes"], 40_000_000)
        window = inspect_arrays.inspect_weights(path, tensor="big.npy", start=0, count=2)
        self.assertEqual(window[0]["values"], [2.0, 2.0])
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, tensor="big.npy", start=2, count=2)

    def test_torch_sparse_storage_bounded_window(self):
        path = self.root / "sparse.pt"
        obj = {"w": tensor(StorageMarker("FloatStorage", "0", 10_000_000), 0, (10_000_000,), (1,))}
        write_pt(path, obj, {"0": struct.pack("<2f", 3.0, 3.0)})
        entries = inspect_arrays.inspect_weights(path)
        self.assertEqual(entries[0]["bytes"], 40_000_000)
        window = inspect_arrays.inspect_weights(path, tensor="w", start=0, count=2)
        self.assertEqual(window[0]["values"], [3.0, 3.0])
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, tensor="w", start=2, count=2)

    def test_duplicate_zip_member_names_are_rejected(self):
        path = self.root / "dup.pt"
        obj = {"w": tensor(StorageMarker("FloatStorage", "0", 1), 0, (1,), (1,))}
        write_pt(path, obj, {"0": struct.pack("<f", 1.0)})
        with zipfile.ZipFile(path, "a") as zf:
            zf.writestr("real/data/0", struct.pack("<f", 9.0))
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path)
        npz = self.root / "dup.npz"
        np.savez(npz, a=np.arange(2, dtype=np.int64))
        with zipfile.ZipFile(npz, "a") as zf:
            zf.writestr("a.npy", np.zeros(2, dtype=np.int64).tobytes())
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(npz)

    def test_unsafe_pickle_opcodes_are_rejected(self):
        path = self.root / "ext.pt"
        write_pt_raw(path, b"\x80\x02\x83\x00\x00\x00\x00.", {})
        with self.assertRaisesRegex(ValueError, "unsupported pickle opcode"):
            inspect_arrays.inspect_weights(path)
        path = self.root / "newobj.pt"
        write_pt_raw(path, pickle.dumps(_Plain(), protocol=2), {})
        with self.assertRaisesRegex(ValueError, "unsupported pickle opcode"):
            inspect_arrays.inspect_weights(path)

    def test_build_is_refused_outside_a_safe_container(self):
        path = self.root / "build.pt"
        for pickled in (
            b"\x80\x02}}b.",  # BUILD on a plain dict
            b"\x80\x02cos\nsystem\n}b.",  # BUILD on a global
            b"\x80\x02ccollections\nOrderedDict\n)R]b.",  # state is not a dict
        ):
            with self.subTest(pickled):
                write_pt_raw(path, pickled, {})
                with self.assertRaisesRegex(ValueError, "pickle BUILD"):
                    inspect_arrays.inspect_weights(path)

    def test_suffix_is_matched_without_case(self):
        path = self.root / "UPPER.NPY"
        with path.open("wb") as stream:
            np.save(stream, np.zeros(2, dtype=np.float32))
        self.assertEqual(inspect_arrays.inspect_weights(path)[0]["name"], "UPPER")

    def test_pickle_globals_are_never_imported(self):
        mod = types.ModuleType("no_such_module_xyz")
        mod._ghost_rebuild = _ghost_rebuild
        sys.modules["no_such_module_xyz"] = mod
        try:
            buf_ghost = io.BytesIO()
            TorchPickler(buf_ghost, protocol=2).dump({"ghost": _Ghost()})
            buf_both = io.BytesIO()
            TorchPickler(buf_both, protocol=2).dump(
                {"ghost": _Ghost(), "w": tensor(StorageMarker("FloatStorage", "0", 1), 0, (1,), (1,))}
            )
        finally:
            del sys.modules["no_such_module_xyz"]
        path = self.root / "ghost.pt"
        write_pt_raw(path, buf_ghost.getvalue(), {})
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path)  # no tensors: refused, not imported
        # A real tensor plus the unimportable ghost still inventories cleanly.
        write_pt_raw(path, buf_both.getvalue(), {"0": struct.pack("<f", 1.0)})
        self.assertEqual([e["name"] for e in inspect_arrays.inspect_weights(path)], ["w"])

    def test_bad_arguments_are_refused(self):
        path = self.root / "a.npy"
        np.save(path, np.zeros(4, dtype=np.float32))
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, tensor="a", start=-1)
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, tensor="a", count=-2)
        with self.assertRaises(ValueError):
            inspect_arrays.inspect_weights(path, tensor="")


if __name__ == "__main__":
    unittest.main()
