import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/portable_inspect.py"


class PortableInspection(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "model.safetensors"
        self.name = "unknown/模型." + "long" * 30
        header = json.dumps(
            {
                self.name: {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                "scalar": {"dtype": "I64", "shape": [], "data_offsets": [4, 12]},
            }
        ).encode()
        header += b" " * (-len(header) % 8)
        self.path.write_bytes(
            struct.pack("<Q", len(header)) + header + struct.pack("<HHq", 0x3F80, 0xC000, 2**60 + 1)
        )

    def test_complex_nan_values_reach_the_report_as_text(self):
        # float_data holds (re, im) pairs for COMPLEX64.
        data = struct.pack("<2f", float("nan"), 1.0)
        tensor = b"\x08\x01\x10\x0e" + b'"' + bytes([len(data)]) + data + b"B\x01c"
        graph = b"*" + bytes([len(tensor)]) + tensor
        path = self.root / "complex.onnx"
        path.write_bytes(b":" + bytes([len(graph)]) + graph)
        done = self.run_tool(path, tensor="c", start=0, count=1)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)["tensors"][0]["values"], ["(nan+1j)"])

    def run_tool(self, path, **options):
        return subprocess.run(
            [sys.executable, "-I", "-B", TOOL, path, json.dumps(options)],
            text=True,
            capture_output=True,
            timeout=10,
        )

    def test_unknown_architecture_needs_no_config_or_converter(self):
        result = self.run_tool(self.path, offset=0, limit=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        page = json.loads(result.stdout)
        self.assertEqual((page["total"], page["next_offset"]), (2, 1))
        result = self.run_tool(self.path, tensor=self.name, start=1, count=1)
        self.assertEqual(json.loads(result.stdout)["tensors"][0]["values"], [-2.0])

    def test_index_only_grants_access_inside_directory(self):
        index = self.root / "model.safetensors.index.json"
        mapping = {self.name: self.path.name, "scalar": self.path.name}
        index.write_text(json.dumps({"weight_map": mapping}))
        result = self.run_tool(self.root, tensor="scalar", start=0, count=1)
        self.assertEqual(json.loads(result.stdout)["tensors"][0]["values"], [str(2**60 + 1)])
        self.assertNotEqual(self.run_tool(index, offset=0, limit=1).returncode, 0)
        for bad in ("../model.safetensors", "link.safetensors"):
            if bad.startswith("link"):
                (self.root / bad).symlink_to(self.path)
            index.write_text(json.dumps({"weight_map": {self.name: bad}}))
            self.assertNotEqual(self.run_tool(self.root, offset=0, limit=1).returncode, 0)

    def test_nonfinite_values_do_not_break_json(self):
        with self.path.open("r+b") as stream:
            stream.seek(-12, 2)
            stream.write(struct.pack("<HH", 0x7FC0, 0xFF80))
        result = self.run_tool(self.path, tensor=self.name, start=0, count=2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["tensors"][0]["values"], ["NaN", "-Infinity"])

    def test_complex_slice_is_not_lossy(self):
        import numpy as np

        path = self.root / "phasor.npy"
        np.save(path, np.array([1 + 2j], dtype=np.complex64))
        result = self.run_tool(path, tensor="phasor", start=0, count=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["tensors"][0]["values"], ["(1+2j)"])

    def test_unindexed_shards_are_available_without_an_hf_config(self):
        extra = self.root / "second.safetensors"
        extra.write_bytes(
            self.path.read_bytes().replace(b"scalar", b"second").replace(b"unknown", b"another")
        )
        result = self.run_tool(self.root, offset=1, limit=2)
        self.assertEqual(result.returncode, 0, result.stderr)
        page = json.loads(result.stdout)
        self.assertEqual((page["total"], page["next_offset"]), (4, 3))
        self.assertEqual(
            [item["name"] for item in page["tensors"]], ["scalar", self.name.replace("unknown", "another")]
        )

    def test_qwen4_real_headers_without_payload_reads(self):
        evidence = TOOL.parents[1] / "native/strata/evidence"
        index = (evidence / "edited.model.safetensors.index.json").read_bytes()
        (self.root / "model.safetensors.index.json").write_bytes(index)
        mapping = json.loads(index)["weight_map"]
        for member in set(mapping.values()):
            header = (evidence / (member + ".header.json")).read_bytes()
            size = max(t["data_offsets"][1] for n, t in json.loads(header).items() if n != "__metadata__")
            header += b" " * (-len(header) % 8)
            with (self.root / member).open("wb") as stream:
                stream.write(struct.pack("<Q", len(header)) + header)
                stream.truncate(stream.tell() + size)
        result = self.run_tool(self.root, offset=0, limit=16)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["total"], len(mapping))

    def test_native_bundle_disambiguates_components(self):
        native = self.root / "bundle/native"
        native.mkdir(parents=True)
        for i, name in enumerate(("model.hgn", "vision.hgn")):
            payload = struct.pack("<f", 1.0 + i)
            header = struct.pack("<4sI4Q64s", b"HGN1", 2, 1, 104, 320, 324, b"test")
            entry = struct.pack(
                "<96sII4QQQII",
                b"layer.weight",
                1,
                1,
                1,
                0,
                0,
                0,
                320,
                4,
                int.from_bytes(payload, "little"),
                0,
            )
            (native / name).write_bytes((header + entry).ljust(320, b"\0") + payload)
        result = self.run_tool(native.parent, tensor="vision.hgn/layer.weight", start=0, count=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        page = json.loads(result.stdout)
        self.assertEqual(page["total"], 2)
        self.assertEqual(page["tensors"][0]["values"], [2.0])
