"""Streaming GGUF/HGN inventory and bounded value reads (t_03c1ff77).

Fixtures are synthesised with the stdlib so the reader is exercised without a
pinned llama.cpp checkout or gguf-py. Run with TMPDIR under /arboretum.
"""

import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inspect_native
from cross_container.ggml_in_hgn import ENTRY, HEADER, GGML_STORE, METADATA_STORE, SCHEMA, xor32

TMP = Path(os.environ.get("TMPDIR", "/arboretum"))


def build_gguf(specs, alignment=32):
    """specs: list of (name, file_order_dims, ggml_type, payload_bytes)."""
    recs = []
    for name, dims, typ, payload in specs:
        nb = name.encode()
        rec = struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        rec += struct.pack("<" + "Q" * len(dims), *dims)
        rec += struct.pack("<IQ", typ, 0)
        recs.append([rec, payload])
    table_len = sum(len(r[0]) for r in recs)
    head_len = 4 + 4 + 8 + 8
    base = (head_len + table_len + alignment - 1) // alignment * alignment
    offs, cur = [], 0
    for _, payload in recs:
        cur = (cur + alignment - 1) // alignment * alignment
        offs.append(cur)
        cur += len(payload)
    table = b"".join(rec[:-8] + struct.pack("<Q", off) for rec, off in zip((r[0] for r in recs), offs))
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(specs), 0) + table
    head += b"\0" * (base - len(head))
    body, cur = b"", 0
    for (_, payload), off in zip(recs, offs):
        body += b"\0" * (off - cur) + payload
        cur = off + len(payload)
    return head + body


def build_hgn(entries, version, identity=b"", alignment=64):
    """entries: list of (name, store, rank, dims, payload, variant)."""
    count = len(entries)
    table_off = HEADER.size
    table_len = count * ENTRY.size
    base = (table_off + table_len + alignment - 1) // alignment * alignment
    offs, cur = [], base
    for _, _, _, _, payload, _ in entries:
        cur = (cur + alignment - 1) // alignment * alignment
        offs.append(cur)
        cur += len(payload)
    table = b""
    for (name, store, rank, dims, payload, variant), off in zip(entries, offs):
        nb = name.encode()
        dims4 = tuple(list(dims) + [0] * (4 - len(dims)))
        table += ENTRY.pack(nb.ljust(96, b"\0"), store, rank, *dims4,
                            off, len(payload), xor32(payload), variant)
    head = HEADER.pack(b"HGN1", version, count, table_off, base, cur, identity.ljust(64, b"\0"))
    head = (head + table).ljust(base, b"\0")
    body, c = b"", base
    for (_, _, _, _, payload, _), off in zip(entries, offs):
        body += b"\0" * (off - c) + payload
        c = off + len(payload)
    return head + body


class InspectNative(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=TMP))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.root, ignore_errors=True))

    def write(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return path

    # ---- GGUF inventory (metadata only, incl. quantized + unknown) ----
    def test_gguf_inventory_lists_metadata_for_plain_quantized_and_unknown(self):
        f32 = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)  # shape [2,2] file order [2,2]
        q4 = bytes(18)  # one Q4_0 block = 32 elements
        unk = bytes(7)
        specs = [("blk.0.w", [2, 2], 0, f32), ("blk.0.q", [32], 2, q4), ("odd", [7], 250, unk)]
        path = self.write("m.gguf", build_gguf(specs))
        rows = inspect_native.inspect_weights(path)
        self.assertEqual([r["name"] for r in rows], ["blk.0.w", "blk.0.q", "odd"])
        self.assertEqual(rows[0]["dtype"], "F32")
        self.assertEqual(rows[0]["shape"], [2, 2])
        self.assertEqual(rows[0]["bytes"], 16)
        self.assertEqual(rows[1]["dtype"], "Q4_0")
        self.assertEqual(rows[1]["shape"], [32])
        self.assertEqual(rows[1]["bytes"], 18)
        self.assertEqual(rows[2]["dtype"], "ggml-type-250")  # unknown encoding captured
        self.assertGreaterEqual(rows[2]["bytes"], 7)

    def test_gguf_shape_is_logical_row_major(self):
        # GGUF file order is innermost-first; logical shape reverses it.
        data = struct.pack("<6f", *range(6))
        path = self.write("m.gguf", build_gguf([("w", [3, 2], 0, data)]))
        rows = inspect_native.inspect_weights(path)
        self.assertEqual(rows[0]["shape"], [2, 3])  # reversed file dims [3,2]
        self.assertEqual(rows[0]["bytes"], 24)

    # ---- GGUF values ----
    def test_gguf_decodes_f32_slice(self):
        data = struct.pack("<6f", 1.5, -2.0, 0.0, 3.25, 1e3, -1e-3)
        path = self.write("m.gguf", build_gguf([("w", [6], 0, data)]))
        rows = inspect_native.inspect_weights(path, tensor="w", start=2, count=3)
        self.assertEqual(rows[0]["values"], [0.0, 3.25, 1e3])

    def test_gguf_decodes_f16_and_bf16(self):
        f16 = struct.pack("<3e", 1.5, -2.0, 0.0)
        bf16 = struct.pack("<3H", 0x3f80, 0xC000, 0x0000)  # 1.0, -2.0, 0.0
        path = self.write("m.gguf", build_gguf([("h", [3], 1, f16), ("b", [3], 30, bf16)]))
        rows = {row["name"]: row for row in inspect_native.inspect_weights(path)}
        self.assertEqual(inspect_native.inspect_weights(path, tensor="h", start=0, count=3),
                         [dict(rows["h"], values=[1.5, -2.0, 0.0]), dict(rows["b"])])
        self.assertEqual(inspect_native.inspect_weights(path, tensor="b", start=0, count=3),
                         [dict(rows["h"]), dict(rows["b"], values=[1.0, -2.0, 0.0])])

    def test_gguf_decodes_i64(self):
        data = struct.pack("<3q", -(2**62), 7, 0)
        path = self.write("m.gguf", build_gguf([("i", [3], 27, data)]))
        self.assertEqual(inspect_native.inspect_weights(path, tensor="i", start=1, count=2)[0]["values"],
                         [7, 0])

    def test_gguf_rejects_quantized_value_decoding(self):
        path = self.write("m.gguf", build_gguf([("q", [32], 2, bytes(18))]))
        with self.assertRaises(ValueError) as ctx:
            inspect_native.inspect_weights(path, tensor="q", start=0, count=4)
        self.assertIn("no value decoder", str(ctx.exception))

    def test_gguf_slice_bounds_are_enforced(self):
        path = self.write("m.gguf", build_gguf([("w", [4], 0, struct.pack("<4f", 1, 2, 3, 4))]))
        with self.assertRaises(ValueError):
            inspect_native.inspect_weights(path, tensor="w", start=2, count=5)

    def test_gguf_unknown_tensor_is_rejected(self):
        path = self.write("m.gguf", build_gguf([("w", [1], 0, struct.pack("<f", 1.0))]))
        with self.assertRaises(ValueError):
            inspect_native.inspect_weights(path, tensor="nope", start=0, count=1)

    # ---- GGUF streaming: independent of edit-tool element/count limits ----
    def test_gguf_large_tensor_inventory_does_not_hit_edit_limits(self):
        # 9 Mi elements of F32 = 36 MiB, far above MAX_ELEMENTS (8 Mi) and
        # MAX_FILE (32 Mi); inventory must not read or reject the payload.
        n = 9 << 20
        path = self.write("big.gguf", build_gguf([("big", [n], 0, bytes(4 * n))]))
        rows = inspect_native.inspect_weights(path)
        self.assertEqual(rows[0]["shape"], [n])
        self.assertEqual(rows[0]["bytes"], 4 * n)
        self.assertLess(path.stat().st_size, 40 << 20)

    # ---- HGN v3 (cross-container) ----
    def test_hgn_v3_inventory_and_values(self):
        f32 = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        meta = b"schema-placeholder"
        entries = [(SCHEMA, METADATA_STORE, 1, (len(meta),), meta, 0),
                   ("w", GGML_STORE, 2, (2, 2), f32, 0)]
        path = self.write("m.hgn", build_hgn(entries, 3, identity=SCHEMA.encode()))
        rows = inspect_native.inspect_weights(path)
        self.assertEqual([r["name"] for r in rows], ["w"])  # SCHEMA entry skipped
        self.assertEqual(rows[0]["dtype"], "F32")
        self.assertEqual(rows[0]["shape"], [2, 2])
        self.assertEqual(rows[0]["bytes"], 16)
        self.assertEqual(inspect_native.inspect_weights(path, tensor="w", start=0, count=2)[0]["values"],
                         [1.0, 2.0])

    def test_hgn_v3_rejects_quantized_values(self):
        entries = [("q", GGML_STORE, 1, (32,), bytes(18), 2)]  # Q4_0
        path = self.write("m.hgn", build_hgn(entries, 3, identity=SCHEMA.encode()))
        self.assertEqual(inspect_native.inspect_weights(path)[0]["dtype"], "Q4_0")
        with self.assertRaises(ValueError):
            inspect_native.inspect_weights(path, tensor="q", start=0, count=4)

    # ---- HGN v2 (native) ----
    def test_hgn_v2_inventory_and_values(self):
        f32 = struct.pack("<3f", 1.0, 2.0, 3.0)
        i64 = struct.pack("<2q", 5, -6)
        entries = [("w", 1, 1, (3,), f32, 0), ("i", 4, 1, (2,), i64, 0)]  # (1,0)=F32, (4,0)=I64
        path = self.write("m.hgn", build_hgn(entries, 2))
        rows = inspect_native.inspect_weights(path)
        self.assertEqual([(r["name"], r["dtype"]) for r in rows], [("w", "F32"), ("i", "I64")])
        by_name = {row["name"]: row for row in rows}
        self.assertEqual(inspect_native.inspect_weights(path, tensor="w", start=1, count=2),
                         [dict(by_name["w"], values=[2.0, 3.0]), dict(by_name["i"])])
        self.assertEqual(inspect_native.inspect_weights(path, tensor="i", start=0, count=1),
                         [dict(by_name["w"]), dict(by_name["i"], values=[5])])

    def test_hgn_v2_rejects_packed_store_values(self):
        entries = [("q", 7, 1, (64,), bytes(66), 0)]  # (7,0)=Q8G64 packed
        path = self.write("m.hgn", build_hgn(entries, 2))
        self.assertEqual(inspect_native.inspect_weights(path)[0]["dtype"], "Q8G64")
        with self.assertRaises(ValueError):
            inspect_native.inspect_weights(path, tensor="q", start=0, count=4)

    # ---- CLI contract used by portable_inspect ----
    def test_works_as_subprocess_module(self):
        data = struct.pack("<3f", 1.0, 2.0, 3.0)
        path = self.write("m.gguf", build_gguf([("w", [3], 0, data)]))
        code = ("import sys,json;sys.path.insert(0,%r);"
                "import inspect_native;"
                "print(json.dumps(inspect_native.inspect_weights(%r,tensor='w',start=0,count=2)))"
                % (str(Path(__file__).resolve().parents[1] / "tools"), str(path)))
        run = subprocess.run([sys.executable, "-I", "-B", "-c", code],
                             capture_output=True, text=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stderr)
        import json
        self.assertEqual(json.loads(run.stdout)[0]["values"], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()