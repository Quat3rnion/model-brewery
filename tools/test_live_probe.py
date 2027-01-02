"""Unit tests for tools/live_probe.py (pure-stdlib in-container live probe)."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_probe


HGN_HEADER = struct.Struct("<4sIQQQQ64s")
HGN_ENTRY = struct.Struct("<96sII4qQQII")


def _align(offset: int, alignment: int = 64) -> int:
    return (offset + alignment - 1) & -alignment


def _xor32(payload: bytes) -> int:
    end = len(payload) & ~3
    val = int.from_bytes(payload[end:], "little")
    for (word,) in struct.iter_unpack("<I", payload[:end]):
        val ^= word
    return val


def _bf16_bytes(values: list[float]) -> bytes:
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def _f16_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}e", *values)


def _f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _q4_0_block(scale: float, codes: list[int]) -> bytes:
    assert len(codes) == 32
    nibbles = bytearray(16)
    for i in range(16):
        lo = codes[i] + 8
        hi = codes[i + 16] + 8
        assert 0 <= lo <= 15 and 0 <= hi <= 15
        nibbles[i] = lo | (hi << 4)
    return struct.pack("<e", scale) + bytes(nibbles)


def _q8_0_block(scale: float, codes: list[int]) -> bytes:
    assert len(codes) == 32
    return struct.pack("<e32b", scale, *codes)


def _q8g64_payload(rows: int, cols: int, scale: float, bias: float, seed: int = 1) -> bytes:
    assert cols % 64 == 0
    out = bytearray()
    groups = cols // 64
    for r in range(rows):
        codes = bytes(((r * 17 + c * 7 + seed) % 256) for c in range(cols))
        out.extend(codes)
        for _ in range(groups):
            out.extend(struct.pack("<ee", scale, bias))
    return bytes(out)


def _build_hgn_v2(
    path: Path,
    specs: list[tuple[str, tuple[int, ...], int, int, bytes]],
    identity: str = "test-model",
) -> dict[str, tuple[int, bytes]]:
    count = len(specs)
    base = _align(HGN_HEADER.size + count * HGN_ENTRY.size)
    offset = base
    entries = []
    chunks = []
    placed: dict[str, tuple[int, bytes]] = {}
    for name, shape, store, variant, payload in specs:
        dims = shape + (0,) * (4 - len(shape))
        entries.append(
            HGN_ENTRY.pack(
                name.encode("ascii"),
                store,
                len(shape),
                *dims,
                offset,
                len(payload),
                _xor32(payload),
                variant,
            )
        )
        chunks.append((offset, payload))
        placed[name] = (offset, payload)
        offset = _align(offset + len(payload))
    total_size = chunks[-1][0] + len(chunks[-1][1])
    buf = bytearray(total_size)
    header = HGN_HEADER.pack(
        b"HGN1",
        2,
        count,
        HGN_HEADER.size,
        base,
        total_size,
        identity.encode("ascii"),
    )
    buf[: len(header)] = header
    pos = HGN_HEADER.size
    for entry in entries:
        buf[pos : pos + len(entry)] = entry
        pos += len(entry)
    for chunk_off, payload in chunks:
        buf[chunk_off : chunk_off + len(payload)] = payload
    path.write_bytes(buf)
    return placed


def _build_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> dict[str, tuple[int, bytes]]:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    data = bytearray()
    raw_offsets: dict[str, tuple[int, bytes]] = {}
    for name, (dtype, shape, payload) in tensors.items():
        start = len(data)
        data.extend(payload)
        end = len(data)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, end],
        }
        raw_offsets[name] = (start, payload)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    base = 8 + len(header_bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + data)
    return {name: (base + off, payload) for name, (off, payload) in raw_offsets.items()}


class CorruptingBackend(live_probe.MemoryFileBackend):
    """Test double that corrupts 8 bytes at tensor B start on write to tensor A."""

    def __init__(self, target_range: tuple[int, int], victim_addr: int) -> None:
        super().__init__()
        self.target_range = target_range
        self.victim_addr = victim_addr
        self.corrupted_once = False

    def write(self, addr: int, data: bytes) -> None:
        super().write(addr, data)
        t_start, t_end = self.target_range
        if not self.corrupted_once and addr < t_end and addr + len(data) > t_start:
            self.corrupted_once = True
            super().write(self.victim_addr, b"\xde\xad\xbe\xef\xca\xfe\xba\xbe")


class TestLiveProbe(unittest.TestCase):
    def test_slice_4k_ranges_never_crosses_page_boundary(self) -> None:
        self.assertEqual(
            live_probe.slice_4k_ranges(0x1FF0, 48),
            [(0x1FF0, 16), (0x2000, 32)],
        )
        self.assertEqual(
            live_probe.slice_4k_ranges(0x1000, 8192),
            [(0x1000, 4096), (0x2000, 4096)],
        )
        self.assertEqual(live_probe.slice_4k_ranges(0x1234, 0), [])
        for addr, length in ((0x1FF0, 48), (0x1000, 8192), (0x0FFF, 10000), (0x3001, 4095)):
            chunks = live_probe.slice_4k_ranges(addr, length)
            self.assertEqual(sum(n for _, n in chunks), length)
            cursor = addr
            for a, n in chunks:
                self.assertEqual(a, cursor)
                self.assertGreater(n, 0)
                self.assertLessEqual(n, 4096)
                self.assertEqual(a // 4096, (a + n - 1) // 4096)
                cursor += n
        with self.assertRaises(ValueError):
            live_probe.slice_4k_ranges(-1, 16)
        with self.assertRaises(ValueError):
            live_probe.slice_4k_ranges(0x1000, -4)

    def test_hgn_v2_and_loom_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "model.hgn"
            bf16_vals = [float(i + 1) * 0.25 for i in range(64)]
            bf16_raw = _bf16_bytes(bf16_vals)
            q8g64_raw = _q8g64_payload(2, 64, 0.01, -1.0)
            ht4_raw = bytes((i * 13) & 0xFF for i in range((128 * 128 * 4) // 8))
            suh_raw = _f16_bytes([1.0] * 128)
            svh_raw = _f16_bytes([1.0] * 128)

            _build_hgn_v2(
                hgn_path,
                [
                    ("layers.0.norm.weight", (64,), 0, 0, bf16_raw),
                    ("layers.0.proj.weight", (2, 64), 7, 0, q8g64_raw),
                    ("layers.0.ffn.weight", (128, 128), 16, 0x1208, ht4_raw),
                    ("layers.0.ffn.suh", (128,), 2, 0, suh_raw),
                    ("layers.0.ffn.svh", (128,), 2, 0, svh_raw),
                ],
            )
            records = live_probe.parse_hgn_v2(hgn_path)
            by_name = {r.name: r for r in records}
            self.assertTrue(by_name["layers.0.norm.weight"].editable)
            self.assertEqual(by_name["layers.0.norm.weight"].dtype, "BF16")
            self.assertTrue(by_name["layers.0.proj.weight"].editable)
            self.assertEqual(by_name["layers.0.proj.weight"].dtype, "Q8G64")
            self.assertFalse(by_name["layers.0.ffn.weight"].editable)
            self.assertEqual(by_name["layers.0.ffn.weight"].dtype, "HT4")
            self.assertFalse(by_name["layers.0.ffn.suh"].editable)
            self.assertFalse(by_name["layers.0.ffn.svh"].editable)

            # Corrupt xor32 checksum fails validation.
            bad_hgn = root / "bad.hgn"
            data = bytearray(hgn_path.read_bytes())
            data[-1] ^= 0xFF
            bad_hgn.write_bytes(data)
            with self.assertRaises(ValueError):
                live_probe.parse_hgn_v2(bad_hgn)

            # Loom package with BF16, verified Q4_0 U8, unknown U8.
            pkg = root / "loom_pkg"
            pkg.mkdir()
            (pkg / "model.json").write_text(
                json.dumps(
                    {
                        "name": "test-loom",
                        "tensor_dtypes": {"layers.0.q4.weight": {"dtype": "Q4_0", "shape": [2, 32]}},
                    }
                ),
                encoding="utf-8",
            )
            q4_raw = _q4_0_block(0.25, list(range(-8, 8)) * 2) + _q4_0_block(
                0.5, [(i % 15) - 7 for i in range(32)]
            )
            _build_safetensors(
                pkg / "parameter" / "layer0.safetensors",
                {
                    "layers.0.bf16.weight": (
                        "BF16",
                        [2, 4],
                        _bf16_bytes([1.0, -2.0, 3.0, -4.0, 0.5, 1.5, -0.5, 2.5]),
                    ),
                    "layers.0.q4.weight": ("U8", [2, 18], q4_raw),
                    "layers.0.opaque.bin": ("U8", [2, 18], bytes(range(36))),
                },
            )
            loom_records = live_probe.parse_loom_package(pkg, [root])
            lmap = {r.name: r for r in loom_records}
            self.assertTrue(lmap["layers.0.bf16.weight"].editable)
            self.assertEqual(lmap["layers.0.bf16.weight"].dtype, "BF16")
            self.assertTrue(lmap["layers.0.q4.weight"].editable)
            self.assertEqual(lmap["layers.0.q4.weight"].dtype, "Q4_0")
            self.assertEqual(lmap["layers.0.q4.weight"].shape, (2, 32))
            self.assertFalse(lmap["layers.0.opaque.bin"].editable)
            self.assertEqual(lmap["layers.0.opaque.bin"].dtype, "U8")

            # Out-of-root pkg_dir rejected.
            other = root / "other_outside"
            other.mkdir()
            (other / "model.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(live_probe.ProbeError) as ctx:
                live_probe.parse_loom_package(other, [pkg])
            self.assertEqual(ctx.exception.code, "path_traversal")

            # Out-of-root symlink inside parameter/ rejected.
            secret = root / "outside.safetensors"
            _build_safetensors(secret, {"x": ("F32", [1], _f32_bytes([1.0]))})
            (pkg / "parameter" / "escape.safetensors").symlink_to(secret)
            with self.assertRaises(live_probe.ProbeError) as ctx:
                live_probe.parse_loom_package(pkg, [root])
            self.assertEqual(ctx.exception.code, "path_traversal")

    def test_vma_matching_rejects_readonly_and_ambiguous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "match.hgn"
            uniq_raw = _f32_bytes([float(i) * 0.125 + 1.0 for i in range(64)])
            ro_raw = _f32_bytes([float(i) * 0.5 + 100.0 for i in range(64)])
            zero_a = _f32_bytes([0.0] * 64)
            zero_b = _f32_bytes([0.0] * 64)
            repacked_raw = _f32_bytes([float(i) * 0.25 + 50.0 for i in range(64)])

            _build_hgn_v2(
                hgn_path,
                [
                    ("uniq.weight", (4, 16), 1, 0, uniq_raw),
                    ("ro.weight", (4, 16), 1, 0, ro_raw),
                    ("zero_a.weight", (4, 16), 1, 0, zero_a),
                    ("zero_b.weight", (4, 16), 1, 0, zero_b),
                    ("repacked.weight", (4, 16), 1, 0, repacked_raw),
                ],
            )
            backend = live_probe.MemoryFileBackend()
            # Place uniq across a 4KB page boundary to exercise chunked VMA matching.
            rw_buf = bytearray(0x3000)
            uniq_off = 0x0FE0
            rw_buf[uniq_off : uniq_off + len(uniq_raw)] = uniq_raw
            rw_buf[0x1800 : 0x1800 + len(zero_a)] = zero_a
            rw_buf[0x1C00 : 0x1C00 + len(zero_b)] = zero_b
            # Repacked bytes differ from disk.
            rw_buf[0x2000 : 0x2000 + len(repacked_raw)] = _f32_bytes([999.0] * 64)
            backend.add_region(0x100000, rw_buf, perms="rw-p", name="weights_rw")
            backend.add_region(0x200000, ro_raw, perms="r--s", name="weights_ro")

            session = live_probe.LiveProbeSession(
                checkpoint_path=hgn_path,
                checkpoint_format="hgn",
                approved_roots=[root],
                backend=backend,
                pid=42,
                start_ticks=999,
            )
            summary = session.map_tensors()
            self.assertEqual(summary["total_tensors"], 5)
            self.assertEqual(summary["mapped_tensors"], 1)
            self.assertEqual(summary["editable_tensors"], 1)
            self.assertEqual(summary["readonly_tensors"], 4)

            rows = {r["name"]: r for r in session.list_tensors(0, 64, None)["tensors"]}
            self.assertTrue(rows["uniq.weight"]["mapped"])
            self.assertTrue(rows["uniq.weight"]["editable"])
            self.assertFalse(rows["ro.weight"]["mapped"])
            self.assertFalse(rows["zero_a.weight"]["mapped"])
            self.assertFalse(rows["zero_b.weight"]["mapped"])
            self.assertFalse(rows["repacked.weight"]["mapped"])
            self.assertFalse(rows["repacked.weight"]["editable"])
            editable_page = session.list_tensors(0, 64, None, editable_only=True)
            self.assertEqual(editable_page["total"], 1)
            self.assertEqual([r["name"] for r in editable_page["tensors"]], ["uniq.weight"])
            self.assertFalse(backend.crossed_page)
            self.assertLessEqual(backend.max_chunk_seen, 4096)

    def test_codecs_bulk_requant_and_scalar_fixed_scale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "codecs"
            pkg.mkdir()
            f32_vals = [float(i - 4) * 0.5 for i in range(8)]
            f16_vals = [float(i - 4) * 0.25 for i in range(8)]
            bf16_vals = [float(i - 4) * 0.5 for i in range(8)]
            q4_raw = _q4_0_block(0.5, [i % 7 - 3 for i in range(32)])
            q8_raw = _q8_0_block(0.125, [i - 16 for i in range(32)])
            q8g64_raw = _q8g64_payload(2, 64, 0.01, -1.0, seed=3)

            (pkg / "model.json").write_text(
                json.dumps(
                    {
                        "tensor_dtypes": {
                            "t_q4": {"dtype": "Q4_0", "shape": [1, 32]},
                            "t_q8": {"dtype": "Q8_0", "shape": [1, 32]},
                            "t_q8g64": {"dtype": "Q8G64", "shape": [2, 64]},
                        }
                    }
                ),
                encoding="utf-8",
            )
            _build_safetensors(
                pkg / "parameter" / "weights.safetensors",
                {
                    "t_f32": ("F32", [2, 4], _f32_bytes(f32_vals)),
                    "t_f16": ("F16", [2, 4], _f16_bytes(f16_vals)),
                    "t_bf16": ("BF16", [2, 4], _bf16_bytes(bf16_vals)),
                    "t_q4": ("U8", [1, 18], q4_raw),
                    "t_q8": ("U8", [1, 34], q8_raw),
                    "t_q8g64": ("U8", [2, 68], q8g64_raw),
                },
            )
            # Load all payloads into unique writable VMA slots with guard padding.
            records = live_probe.parse_loom_package(pkg, [root])
            backend = live_probe.MemoryFileBackend()
            arena = bytearray(0x4000)
            cursor = 0x200
            for rec in records:
                with open(rec.disk_path, "rb") as f:
                    f.seek(rec.source_offset)
                    raw = f.read(rec.byte_length)
                arena[cursor : cursor + len(raw)] = raw
                cursor = _align(cursor + len(raw) + 128, 256)
            backend.add_region(0x400000, arena, perms="rw-p", name="arena")

            session = live_probe.LiveProbeSession(
                checkpoint_path=pkg,
                checkpoint_format="loom",
                approved_roots=[root],
                backend=backend,
                pid=7,
                start_ticks=123,
            )
            summary = session.map_tensors()
            self.assertEqual(summary["mapped_tensors"], 6)

            # Float round-trips via set_scalar / add_scalar / add_constant / set_constant / noise.
            for name, orig in (("t_f32", f32_vals), ("t_f16", f16_vals), ("t_bf16", bf16_vals)):
                rd = session.read_tensor(name, 0, 0, 4)
                self.assertEqual(rd["memory_values"], orig[:4])
                res = session.apply_edit(
                    {
                        "edit_id": f"e-{name}",
                        "tensor": name,
                        "op": "set_scalar",
                        "params": {"row": 0, "col": 1, "value": 1.25},
                    }
                )
                self.assertTrue(res["spill_check_ok"])
                self.assertEqual(session.read_tensor(name, 0, 1, 1)["memory_values"][0], 1.25)

            session.apply_edit(
                {"edit_id": "e-const", "tensor": "t_f32", "op": "add_constant", "params": {"value": 0.5}}
            )
            session.apply_edit(
                {"edit_id": "e-setc", "tensor": "t_f32", "op": "set_constant", "params": {"value": 2.0}}
            )
            self.assertEqual(session.read_tensor("t_f32", 0, 0, 4)["memory_values"], [2.0, 2.0, 2.0, 2.0])
            session.apply_edit(
                {"edit_id": "e-noise", "tensor": "t_f32", "op": "noise", "params": {"std": 0.1, "seed": 42}}
            )
            self.assertNotEqual(session.read_tensor("t_f32", 0, 0, 4)["memory_values"], [2.0, 2.0, 2.0, 2.0])

            # Bulk scale(2.0) and project_out on Q4_0, Q8_0, Q8G64.
            for name in ("t_q4", "t_q8", "t_q8g64"):
                before = session.read_tensor(name, 0, 0, 8)["memory_values"]
                res = session.apply_edit(
                    {"edit_id": f"scale-{name}", "tensor": name, "op": "scale", "params": {"factor": 2.0}}
                )
                self.assertTrue(res["spill_check_ok"])
                self.assertGreater(res["requested_norm"], 0.0)
                self.assertGreater(res["stored_norm"], 0.0)
                self.assertIn("max_quant_error", res)
                after = session.read_tensor(name, 0, 0, 8)["memory_values"]
                for b, a in zip(before, after):
                    self.assertAlmostEqual(a, b * 2.0, delta=max(0.1, abs(b) * 0.25))

                proj_res = session.apply_edit(
                    {
                        "edit_id": f"proj-{name}",
                        "tensor": name,
                        "op": "project_out",
                        "params": {"vector": "top_svd", "scale": 1.0},
                    }
                )
                self.assertTrue(proj_res["spill_check_ok"])
                self.assertGreaterEqual(proj_res["max_quant_error"], 0.0)

            # Derived add_vector with row_unit on Q8G64.
            vec_res = session.apply_edit(
                {
                    "edit_id": "vec-ru",
                    "tensor": "t_q8g64",
                    "op": "add_vector",
                    "params": {"vector": "row_unit", "scale": 0.1, "row": 0},
                }
            )
            self.assertTrue(vec_res["spill_check_ok"])

            # Restore t_q8g64 and verify fixed-scale scalar edit keeps scale fixed
            # and rejects out-of-range unless requantize_block=True.
            session.restore("t_q8g64")
            orig_group_scale_bytes = backend.read(session._records["t_q8g64"].vaddr + 64, 4)
            in_range = session.apply_edit(
                {
                    "edit_id": "q8g-scalar",
                    "tensor": "t_q8g64",
                    "op": "set_scalar",
                    "params": {"row": 0, "col": 0, "value": 0.0},
                }
            )
            self.assertEqual(in_range["bytes_modified"], 1)
            self.assertEqual(
                backend.read(session._records["t_q8g64"].vaddr + 64, 4),
                orig_group_scale_bytes,
            )
            with self.assertRaises(live_probe.ProbeError) as ctx:
                session.apply_edit(
                    {
                        "edit_id": "q8g-oor",
                        "tensor": "t_q8g64",
                        "op": "set_scalar",
                        "params": {"row": 0, "col": 1, "value": 50.0},
                    }
                )
            self.assertEqual(ctx.exception.code, "out_of_range")
            rq = session.apply_edit(
                {
                    "edit_id": "q8g-rq",
                    "tensor": "t_q8g64",
                    "op": "set_scalar",
                    "params": {"row": 0, "col": 1, "value": 50.0, "requantize_block": True},
                }
            )
            self.assertTrue(rq["spill_check_ok"])
            self.assertNotEqual(
                backend.read(session._records["t_q8g64"].vaddr + 64, 4),
                orig_group_scale_bytes,
            )
            self.assertAlmostEqual(
                session.read_tensor("t_q8g64", 0, 1, 1)["memory_values"][0],
                50.0,
                delta=0.5,
            )

            # Verify max_edit_bytes guard and undo.
            with self.assertRaises(live_probe.ProbeError) as ctx_max:
                session.apply_edit(
                    {
                        "edit_id": "too-big",
                        "tensor": "t_f32",
                        "op": "set_constant",
                        "params": {"value": 9.0},
                        "max_edit_bytes": 4,
                    }
                )
            self.assertEqual(ctx_max.exception.code, "max_edit_bytes_exceeded")
            before_undo = session.read_tensor("t_q8g64", 0, 1, 1)["memory_values"][0]
            undone = session.undo("q8g-rq")
            self.assertEqual(undone["tensor"], "t_q8g64")
            self.assertNotEqual(session.read_tensor("t_q8g64", 0, 1, 1)["memory_values"][0], before_undo)

            # Verify fixed-scale Q4_0 and Q8_0 scalar edits preserve block scale.
            for name in ("t_q4", "t_q8"):
                session.restore(name)
                orig_scale = backend.read(session._records[name].vaddr, 2)
                session.apply_edit(
                    {
                        "edit_id": f"fs-{name}",
                        "tensor": name,
                        "op": "add_scalar",
                        "params": {"row": 0, "col": 0, "delta": 0.5},
                    }
                )
                self.assertEqual(backend.read(session._records[name].vaddr, 2), orig_scale)
                with self.assertRaises(live_probe.ProbeError) as ctx_oor:
                    session.apply_edit(
                        {
                            "edit_id": f"oor-{name}",
                            "tensor": name,
                            "op": "set_scalar",
                            "params": {"row": 0, "col": 0, "value": 999.0},
                        }
                    )
                self.assertEqual(ctx_oor.exception.code, "out_of_range")

    def test_spill_guard_triggers_emergency_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "spill.hgn"
            raw_a = _f32_bytes([float(i + 1) for i in range(32)])
            raw_b = _f32_bytes([float(i + 101) for i in range(32)])
            _build_hgn_v2(
                hgn_path,
                [
                    ("a.weight", (4, 8), 1, 0, raw_a),
                    ("b.weight", (4, 8), 1, 0, raw_b),
                ],
            )
            addr_a = 0x500000
            addr_b = 0x500080
            backend = CorruptingBackend((addr_a, addr_a + len(raw_a)), addr_b)
            arena = bytearray(0x1000)
            arena[: len(raw_a)] = raw_a
            arena[0x80 : 0x80 + len(raw_b)] = raw_b
            backend.add_region(addr_a, arena, perms="rw-p", name="arena")

            session = live_probe.LiveProbeSession(
                checkpoint_path=hgn_path,
                checkpoint_format="hgn",
                approved_roots=[root],
                backend=backend,
                pid=9,
                start_ticks=55,
            )
            session.map_tensors()
            with self.assertRaises(live_probe.ProbeError) as ctx:
                session.apply_edit(
                    {
                        "edit_id": "spill-1",
                        "tensor": "a.weight",
                        "op": "set_scalar",
                        "params": {"row": 0, "col": 0, "value": 999.0},
                    }
                )
            self.assertEqual(ctx.exception.code, "spill_detected")
            self.assertEqual(backend.read(addr_a, len(raw_a)), raw_a)
            self.assertEqual(backend.read(addr_b, len(raw_b)), raw_b)

            # Subsequent edits must be rejected.
            with self.assertRaises(live_probe.ProbeError) as ctx2:
                session.apply_edit(
                    {
                        "edit_id": "spill-2",
                        "tensor": "b.weight",
                        "op": "set_scalar",
                        "params": {"row": 0, "col": 0, "value": 777.0},
                    }
                )
            self.assertIn(ctx2.exception.code, ("spill_detected", "spill_locked"))

    def test_scaled_net_delta_and_restore_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "delta.hgn"
            orig_a = [float(i + 1) for i in range(16)]
            orig_b = [float(i + 20) for i in range(16)]
            raw_a = _f32_bytes(orig_a)
            raw_b = _f32_bytes(orig_b)
            _build_hgn_v2(
                hgn_path,
                [
                    ("a.weight", (4, 4), 1, 0, raw_a),
                    ("b.weight", (4, 4), 1, 0, raw_b),
                ],
            )
            backend = live_probe.MemoryFileBackend()
            arena = bytearray(0x1000)
            arena[: len(raw_a)] = raw_a
            arena[0x100 : 0x100 + len(raw_b)] = raw_b
            backend.add_region(0x600000, arena, perms="rw-p", name="arena")

            session = live_probe.LiveProbeSession(
                checkpoint_path=hgn_path,
                checkpoint_format="hgn",
                approved_roots=[root],
                backend=backend,
                pid=11,
                start_ticks=77,
            )
            session.map_tensors()
            session.apply_edit(
                {"edit_id": "e1", "tensor": "a.weight", "op": "add_constant", "params": {"value": 2.0}}
            )
            session.apply_edit(
                {"edit_id": "e2", "tensor": "b.weight", "op": "add_constant", "params": {"value": -4.0}}
            )
            snap = session.snapshot_net_delta("cand-1")
            self.assertEqual(snap["tensor_count"], 2)

            session.apply_scaled_net_delta(0.9, "cand-1")
            a_09 = session.read_tensor("a.weight", 0, 0, 16)["memory_values"]
            b_09 = session.read_tensor("b.weight", 0, 0, 16)["memory_values"]
            for i in range(16):
                self.assertAlmostEqual(a_09[i], orig_a[i] + 0.9 * 2.0, places=5)
                self.assertAlmostEqual(b_09[i], orig_b[i] + 0.9 * -4.0, places=5)

            session.apply_scaled_net_delta(1.1, "cand-1")
            a_11 = session.read_tensor("a.weight", 0, 0, 16)["memory_values"]
            b_11 = session.read_tensor("b.weight", 0, 0, 16)["memory_values"]
            for i in range(16):
                self.assertAlmostEqual(a_11[i], orig_a[i] + 1.1 * 2.0, places=5)
                self.assertAlmostEqual(b_11[i], orig_b[i] + 1.1 * -4.0, places=5)

            self.assertFalse(session.check_restore()["weights_clean"])
            session.restore(None)
            check = session.check_restore()
            self.assertTrue(check["weights_clean"])
            self.assertEqual(check["modified_tensors"], [])
            self.assertEqual(check["unexpected_changes"], [])

    def test_discover_engine_and_restart_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            proc.mkdir()
            pid_dir = proc / "1234"
            pid_dir.mkdir()
            (pid_dir / "exe").symlink_to("/usr/local/bin/flash_serve-loom")
            (pid_dir / "cmdline").write_bytes(b"/usr/local/bin/flash_serve-loom\x00--port\x008080\x00")
            stat_fields = ["S"] + ["0"] * 18 + ["424242"] + ["0"] * 10
            (pid_dir / "stat").write_text(f"1234 (flash_serve) {' '.join(stat_fields)}\n", encoding="ascii")
            ident = live_probe.discover_engine(proc)
            self.assertEqual(ident.pid, 1234)
            self.assertEqual(ident.start_ticks, 424242)
            self.assertEqual(ident.engine_kind, "flash_serve-loom")

            backend = live_probe.ProcMemBackend(1234, start_ticks=424242, proc_root=proc)
            backend.identity_check()
            # Mutate start_ticks to simulate engine restart.
            stat_fields[19] = "999999"
            (pid_dir / "stat").write_text(f"1234 (flash_serve) {' '.join(stat_fields)}\n", encoding="ascii")
            with self.assertRaises(live_probe.ProbeError) as ctx:
                backend.identity_check()
            self.assertEqual(ctx.exception.code, "engine_restarted")

    def test_proc_mem_backend_maps_filter_and_single_fd_io(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            pid_dir = proc / "4321"
            pid_dir.mkdir(parents=True)
            stat_fields = ["S"] + ["0"] * 18 + ["77777"] + ["0"] * 10
            (pid_dir / "stat").write_text(f"4321 (flash_serve) {' '.join(stat_fields)}\n", encoding="ascii")
            (pid_dir / "maps").write_text(
                "\n".join(
                    [
                        "00001000-00005000 rw-p 00000000 00:00 0 /tmp/weights.hgn",
                        "00006000-00007000 rw-s 00000000 00:00 0 /tmp/shared.bin",
                        "00008000-00009000 r--s 00000000 00:00 0 /tmp/readonly.hgn",
                        "0000a000-0000b000 r--p 00000000 00:00 0 /tmp/ro_priv.bin",
                        "0000c000-0000d000 r-xp 00000000 00:00 0 /usr/local/bin/flash_serve",
                        "0000e000-0000f000 rw-p 00000000 00:00 0 [vdso]",
                        "00010000-00011000 rw-p 00000000 00:00 0 [vvar]",
                        "00012000-00013000 rw-p 00000000 00:00 0 [vsyscall]",
                        "00014000-00015000 rw-p 00000000 00:00 0",
                    ]
                )
                + "\n",
                encoding="ascii",
            )
            mem_path = pid_dir / "mem"
            mem_data = bytearray(0x6000)
            for i in range(len(mem_data)):
                mem_data[i] = i & 0xFF
            mem_path.write_bytes(mem_data)

            backend = live_probe.ProcMemBackend(4321, start_ticks=77777, proc_root=proc)
            self.assertEqual(
                backend.writable_ranges(),
                [
                    (0x1000, 0x5000),
                    (0x6000, 0x7000),
                    (0x14000, 0x15000),
                ],
            )

            real_open = os.open
            real_pread = os.pread
            real_pwrite = os.pwrite
            open_calls = 0
            pread_spans: list[tuple[int, int]] = []
            pwrite_spans: list[tuple[int, int]] = []

            def counting_open(path: object, flags: int, *args: object) -> int:
                nonlocal open_calls
                if str(path) == str(mem_path):
                    open_calls += 1
                return real_open(path, flags, *args)

            def counting_pread(fd: int, n: int, offset: int) -> bytes:
                pread_spans.append((offset, n))
                return real_pread(fd, n, offset)

            def counting_pwrite(fd: int, buf: bytes, offset: int) -> int:
                pwrite_spans.append((offset, len(buf)))
                return real_pwrite(fd, buf, offset)

            with (
                mock.patch("os.open", side_effect=counting_open),
                mock.patch("os.pread", side_effect=counting_pread),
                mock.patch("os.pwrite", side_effect=counting_pwrite),
            ):
                got = live_probe._backend_read(backend, 0x1FF0, 9000)
                self.assertEqual(got, bytes(mem_data[0x1FF0 : 0x1FF0 + 9000]))
                self.assertEqual(open_calls, 1)
                patch_bytes = bytes([(i * 3) & 0xFF for i in range(9000)])
                live_probe._backend_write(backend, 0x1FF0, patch_bytes)
                self.assertEqual(open_calls, 2)

            for off, n in pread_spans + pwrite_spans:
                self.assertGreater(n, 0)
                self.assertLessEqual(n, 4096)
                self.assertEqual(off // 4096, (off + n - 1) // 4096)
            self.assertEqual(mem_path.read_bytes()[0x1FF0 : 0x1FF0 + 9000], patch_bytes)

    def test_map_tensors_nonzero_anchor_skips_zero_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "zero_prefix.hgn"
            raw = bytearray(512)
            raw[300:] = bytes(((i * 19 + 7) & 0xFF) or 1 for i in range(212))
            _build_hgn_v2(hgn_path, [("prefixed.weight", (128,), 1, 0, bytes(raw))])

            class CountingBackend(live_probe.MemoryFileBackend):
                def __init__(self) -> None:
                    super().__init__()
                    self.read_calls = 0

                def read(self, addr: int, length: int) -> bytes:
                    self.read_calls += 1
                    return super().read(addr, length)

            backend = CountingBackend()
            vma = bytearray(0x10000)
            vma[0x8000 : 0x8000 + len(raw)] = raw
            backend.add_region(0x700000, vma, perms="rw-p", name="zero_vma")

            session = live_probe.LiveProbeSession(
                checkpoint_path=hgn_path,
                checkpoint_format="hgn",
                approved_roots=[root],
                backend=backend,
                pid=21,
                start_ticks=33,
            )
            summary = session.map_tensors()
            self.assertEqual(summary["mapped_tensors"], 1)
            # Only the 16 4KB chunks of the VMA plus anchor/verify/guard reads -- nowhere near 0x8000.
            self.assertLess(backend.read_calls, 64)

    def test_scalar_read_and_edit_are_range_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "scoped.hgn"
            raw_f32 = _f32_bytes([float(i + 1) * 0.25 for i in range(4096)])
            raw_q8g = _q8g64_payload(64, 64, 0.01, -1.0, seed=5)
            _build_hgn_v2(
                hgn_path,
                [
                    ("big_f32.weight", (64, 64), 1, 0, raw_f32),
                    ("big_q8g.weight", (64, 64), 7, 0, raw_q8g),
                ],
            )

            class ByteCountingBackend(live_probe.MemoryFileBackend):
                def __init__(self) -> None:
                    super().__init__()
                    self.bytes_read = 0

                def read(self, addr: int, length: int) -> bytes:
                    self.bytes_read += length
                    return super().read(addr, length)

            backend = ByteCountingBackend()
            arena = bytearray(0x8000)
            arena[: len(raw_f32)] = raw_f32
            arena[0x5000 : 0x5000 + len(raw_q8g)] = raw_q8g
            backend.add_region(0x800000, arena, perms="rw-p", name="arena")

            session = live_probe.LiveProbeSession(
                checkpoint_path=hgn_path,
                checkpoint_format="hgn",
                approved_roots=[root],
                backend=backend,
                pid=22,
                start_ticks=44,
            )
            session.map_tensors()

            backend.bytes_read = 0
            rd_f32 = session.read_tensor("big_f32.weight", 1, 2, 4)
            self.assertEqual(len(rd_f32["memory_values"]), 4)
            self.assertEqual(backend.bytes_read, 16)

            backend.bytes_read = 0
            session.apply_edit(
                {
                    "edit_id": "sc-f32",
                    "tensor": "big_f32.weight",
                    "op": "set_scalar",
                    "params": {"row": 1, "col": 2, "value": 9.5},
                }
            )
            # Only the 4-byte element plus boundary/gap guards -- far below 16 KB.
            self.assertLess(backend.bytes_read, 1024)

            backend.bytes_read = 0
            rd_q8g = session.read_tensor("big_q8g.weight", 2, 3, 4)
            self.assertEqual(len(rd_q8g["memory_values"]), 4)
            self.assertEqual(backend.bytes_read, 68)

            backend.bytes_read = 0
            res_q8g = session.apply_edit(
                {
                    "edit_id": "sc-q8g",
                    "tensor": "big_q8g.weight",
                    "op": "set_scalar",
                    "params": {"row": 2, "col": 3, "value": 0.0},
                }
            )
            self.assertEqual(res_q8g["bytes_modified"], 1)
            self.assertLess(backend.bytes_read, 1024)

    def test_emergency_restore_failure_and_self_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "self_guard.hgn"
            raw_a = _f32_bytes([float(i + 1) for i in range(32)])
            raw_b = _f32_bytes([float(i + 101) for i in range(32)])
            _build_hgn_v2(
                hgn_path,
                [
                    ("a.weight", (4, 8), 1, 0, raw_a),
                    ("b.weight", (4, 8), 1, 0, raw_b),
                ],
            )
            addr_a = 0x900000
            addr_b = 0x900100

            class SelfCorruptingBackend(live_probe.MemoryFileBackend):
                def __init__(self) -> None:
                    super().__init__()
                    self.tripped = False

                def write(self, addr: int, data: bytes) -> None:
                    super().write(addr, data)
                    if not self.tripped and addr_a <= addr < addr_a + len(raw_a):
                        self.tripped = True
                        super().write(addr_a + 16, b"\xaa\xbb\xcc\xdd")

            b1 = SelfCorruptingBackend()
            arena1 = bytearray(0x400)
            arena1[: len(raw_a)] = raw_a
            arena1[0x100 : 0x100 + len(raw_b)] = raw_b
            b1.add_region(addr_a, arena1, perms="rw-p", name="arena")
            s1 = live_probe.LiveProbeSession(hgn_path, "hgn", [root], b1, 1, 1)
            s1.map_tensors()
            with self.assertRaises(live_probe.ProbeError) as ctx1:
                s1.apply_edit(
                    {
                        "edit_id": "self-spill",
                        "tensor": "a.weight",
                        "op": "set_scalar",
                        "params": {"row": 0, "col": 0, "value": 999.0},
                    }
                )
            self.assertEqual(ctx1.exception.code, "spill_detected")
            self.assertEqual(b1.read(addr_a, len(raw_a)), raw_a)

            class StickyCorruptBackend(live_probe.MemoryFileBackend):
                def write(self, addr: int, data: bytes) -> None:
                    if addr >= addr_b and addr < addr_b + len(raw_b):
                        # Simulate failed emergency restore on tensor B.
                        return
                    super().write(addr, data)
                    if addr_a <= addr < addr_a + len(raw_a):
                        super().write(addr_b, b"\xde\xad\xbe\xef\x00\x00\x00\x00")

            b2 = StickyCorruptBackend()
            arena2 = bytearray(0x400)
            arena2[: len(raw_a)] = raw_a
            arena2[0x100 : 0x100 + len(raw_b)] = raw_b
            b2.add_region(addr_a, arena2, perms="rw-p", name="arena")
            s2 = live_probe.LiveProbeSession(hgn_path, "hgn", [root], b2, 2, 2)
            s2.map_tensors()
            with self.assertRaises(live_probe.ProbeError) as ctx2:
                s2.apply_edit(
                    {
                        "edit_id": "sticky-spill",
                        "tensor": "a.weight",
                        "op": "set_scalar",
                        "params": {"row": 0, "col": 0, "value": 999.0},
                    }
                )
            self.assertEqual(ctx2.exception.code, "spill_detected")
            self.assertIn("FAILED", ctx2.exception.message)
            self.assertIn("b.weight", s2._modified)
            self.assertIn("b.weight", s2.check_restore()["unexpected_changes"])

    def test_apply_scaled_net_delta_atomic_on_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "atomic.hgn"
            raw_a = _f32_bytes([1.0, 2.0, 3.0, 4.0])
            raw_b = _f16_bytes([1.0, 2.0, 3.0, 4.0])
            _build_hgn_v2(
                hgn_path,
                [
                    ("a.weight", (4,), 1, 0, raw_a),
                    ("b.weight", (4,), 2, 0, raw_b),
                ],
            )
            backend = live_probe.MemoryFileBackend()
            arena = bytearray(0x400)
            arena[: len(raw_a)] = raw_a
            arena[0x100 : 0x100 + len(raw_b)] = raw_b
            backend.add_region(0xA00000, arena, perms="rw-p", name="arena")
            session = live_probe.LiveProbeSession(hgn_path, "hgn", [root], backend, 3, 3)
            session.map_tensors()

            session.apply_edit(
                {"edit_id": "e-a", "tensor": "a.weight", "op": "add_constant", "params": {"value": 10.0}}
            )
            session.apply_edit(
                {"edit_id": "e-b", "tensor": "b.weight", "op": "add_constant", "params": {"value": 40000.0}}
            )
            session.snapshot_net_delta("overflow-snap")
            a_before = session.read_tensor("a.weight", 0, 0, 4)["memory_values"]
            undo_len = len(session._undo_stack)

            with self.assertRaises(live_probe.ProbeError) as ctx:
                session.apply_scaled_net_delta(2.0, "overflow-snap")
            self.assertEqual(ctx.exception.code, "overflow")
            self.assertEqual(session.read_tensor("a.weight", 0, 0, 4)["memory_values"], a_before)
            self.assertEqual(len(session._undo_stack), undo_len)

    def test_stdio_protocol_and_http_relay(self) -> None:
        class EchoHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                reply = json.dumps({"path": self.path, "echo": body.decode("utf-8")}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = HTTPServer(("127.0.0.1", 0), EchoHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            script = str(Path(__file__).resolve().parent / "live_probe.py")
            with subprocess.Popen(
                [sys.executable, "-I", script, "--stdio"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                requests = [
                    {"id": "1", "op": "ping", "params": {}},
                    {
                        "id": "2",
                        "op": "http_relay",
                        "params": {
                            "method": "POST",
                            "path": "/v1/echo",
                            "headers": {"Content-Type": "text/plain"},
                            "body_b64": base64.b64encode(b"hello-live").decode("ascii"),
                            "port": port,
                            "timeout_s": 5.0,
                        },
                    },
                    {"id": "3", "op": "unknown_op", "params": {}},
                ]
                for req in requests:
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                proc.stdin.write("{not-json\n")
                proc.stdin.flush()
                proc.stdin.close()
                lines = [json.loads(line) for line in proc.stdout.read().splitlines()]
                stderr = proc.stderr.read()
                proc.wait(timeout=5)
            self.assertEqual(proc.returncode, 0, stderr)
            self.assertEqual(len(lines), 4)
            self.assertTrue(lines[0]["ok"])
            self.assertEqual(lines[0]["result"], {"status": "ok", "protocol_version": 1})
            self.assertTrue(lines[1]["ok"])
            self.assertEqual(lines[1]["result"]["status"], 200)
            payload = json.loads(base64.b64decode(lines[1]["result"]["body_b64"]).decode("utf-8"))
            self.assertEqual(payload, {"path": "/v1/echo", "echo": "hello-live"})
            self.assertFalse(lines[2]["ok"])
            self.assertEqual(lines[2]["error"]["code"], "unknown_op")
            self.assertFalse(lines[3]["ok"])
            self.assertEqual(lines[3]["error"]["code"], "invalid_json")
        finally:
            server.shutdown()
            server.server_close()

    def test_hgn_ht4_0x1308_and_proc_scan_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "ht4_1308.hgn"
            ht4_raw = bytes(((i * 11 + 3) & 0xFF) for i in range(128 * 128 // 2))
            suh_raw = bytes(((i * 7 + 1) & 0xFF) for i in range(128 * 2))
            svh_raw = bytes(((i * 5 + 1) & 0xFF) for i in range(128 * 2))
            _build_hgn_v2(
                hgn_path,
                [
                    ("layers.0.proj.weight", (128, 128), 16, 0x1308, ht4_raw),
                    ("layers.0.proj.suh", (128,), 2, 0, suh_raw),
                    ("layers.0.proj.svh", (128,), 2, 0, svh_raw),
                ],
            )
            recs = live_probe.parse_hgn_v2(hgn_path)
            by_name = {r.name: r for r in recs}
            self.assertEqual(by_name["layers.0.proj.weight"].dtype, "HT4")
            self.assertFalse(by_name["layers.0.proj.weight"].editable)

            # ProcMemBackend.writable_ranges skips .so data segments and scan_read reads cleanly.
            proc = root / "proc"
            pid_dir = proc / "4322"
            pid_dir.mkdir(parents=True)
            stat_fields = ["S"] + ["0"] * 18 + ["88888"] + ["0"] * 10
            (pid_dir / "stat").write_text(f"4322 (flash_serve) {' '.join(stat_fields)}\n", encoding="ascii")
            (pid_dir / "maps").write_text(
                "\n".join(
                    [
                        "00001000-00003000 rw-s 00000000 00:00 0 /dev/dri/renderD128",
                        "00004000-00006000 rw-p 00000000 00:00 0 /usr/lib/librocroller.so.1",
                    ]
                )
                + "\n",
                encoding="ascii",
            )
            mem_data = bytes((i & 0xFF) for i in range(0x4000))
            (pid_dir / "mem").write_bytes(mem_data)
            backend = live_probe.ProcMemBackend(4322, start_ticks=88888, proc_root=proc)
            self.assertEqual(backend.writable_ranges(), [(0x1000, 0x3000)])
            self.assertEqual(backend.scan_read(0x1000, 0x1000), mem_data[0x1000:0x2000])
            self.assertIsNone(backend.scan_read(0x10000, 0x1000))

    def test_fast_scan_reuses_scan_fd_and_maps_64b_aligned_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "fast_scan.hgn"
            t1_raw = _f32_bytes([float(i) * 0.25 + 1.5 for i in range(64)])
            # Tensor with a 128-byte all-zero prefix followed by non-zero data.
            t2_raw = bytes(128) + _f32_bytes([float(i) * 0.5 + 3.25 for i in range(32)])
            _build_hgn_v2(
                hgn_path,
                [
                    ("layers.0.proj.weight", (4, 16), 1, 0, t1_raw),
                    ("layers.1.proj.weight", (4, 16), 1, 0, t2_raw),
                ],
            )
            proc = root / "proc"
            pid_dir = proc / "4323"
            pid_dir.mkdir(parents=True)
            stat_fields = ["S"] + ["0"] * 18 + ["99999"] + ["0"] * 10
            (pid_dir / "stat").write_text(f"4323 (flash_serve) {' '.join(stat_fields)}\n", encoding="ascii")
            vma_size = 36 << 20
            (pid_dir / "maps").write_text(
                f"{0x1000:08x}-{0x1000 + vma_size:08x} rw-s 00000000 00:00 0 /dev/dri/renderD128\n",
                encoding="ascii",
            )
            # Sparse backing file with tensors placed near and past a 16 MiB chunk boundary.
            mem_path = pid_dir / "mem"
            with mem_path.open("wb") as fh:
                fh.truncate(0x1000 + vma_size)
                t1_addr = 0x1000 + (16 << 20) - 0x40
                t2_addr = 0x1000 + (20 << 20) + 0x180
                fh.seek(t1_addr)
                fh.write(t1_raw)
                fh.seek(t2_addr)
                fh.write(t2_raw)

            backend = live_probe.ProcMemBackend(4323, start_ticks=99999, proc_root=proc)
            self.assertTrue(hasattr(backend, "open_scan"))
            open_calls = 0
            real_open = os.open

            def _counting_open(path: str | bytes | os.PathLike[str], flags: int, *args: int) -> int:
                nonlocal open_calls
                if str(path).endswith("/mem"):
                    open_calls += 1
                return real_open(path, flags, *args)

            session = live_probe.LiveProbeSession(
                checkpoint_path=hgn_path,
                checkpoint_format="hgn",
                approved_roots=[root],
                backend=backend,
                pid=4323,
                start_ticks=99999,
            )
            with mock.patch("tools.live_probe.os.open", side_effect=_counting_open):
                summary = session.map_tensors()

            self.assertEqual(summary["mapped_tensors"], 2)
            self.assertEqual(summary["editable_tensors"], 2)
            # Single scan fd reused across all scan_read calls (plus bounded anchor/guard reads).
            self.assertLessEqual(open_calls, 10)
            self.assertIsNone(backend._scan_fd)

    def test_project_out_supports_output_axis_writer_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hgn_path = root / "writer.hgn"
            # [rows=6, cols=4] writer matrix (rows != cols): project_out with len(vec)==rows removes r (r^T W).
            vals = [float((r + 1) * (c + 2)) for r in range(6) for c in range(4)]
            raw = _f32_bytes(vals)
            _build_hgn_v2(hgn_path, [("layers.5.routed_expert_up_proj.weight", (6, 4), 1, 0, raw)])
            backend = live_probe.MemoryFileBackend()
            backend.add_region(0x100000, bytearray(raw), perms="rw-p", name="w")
            session = live_probe.LiveProbeSession(
                checkpoint_path=hgn_path,
                checkpoint_format="hgn",
                approved_roots=[root],
                backend=backend,
                pid=42,
                start_ticks=999,
            )
            self.assertEqual(session.map_tensors()["editable_tensors"], 1)
            vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            res = session.apply_edit(
                {
                    "tensor": "layers.5.routed_expert_up_proj.weight",
                    "op": "project_out",
                    "params": {"vector": vec, "scale": 1.0},
                    "edit_id": "proj-out-rows",
                }
            )
            self.assertGreater(res["stored_norm"], 0.0)
            after = live_probe.decode_tensor_bytes("F32", [6, 4], backend.read(0x100000, len(raw)))
            # Row 0 should now be zeroed; rows 1..5 unchanged.
            for c in range(4):
                self.assertAlmostEqual(after[c], 0.0, places=5)
            for r in range(1, 6):
                for c in range(4):
                    self.assertAlmostEqual(after[r * 4 + c], vals[r * 4 + c], places=5)

    def test_diff_patches_coalesces_dense_bf16_pages(self) -> None:
        old_raw = bytearray(b"\x80\x3f" * (8 * 4096))
        new_raw = bytearray(old_raw)
        # Flip every other byte (typical BF16 mantissa-only edit) across pages 1..3.
        for i in range(4096 + 10, 3 * 4096 - 6, 2):
            new_raw[i] ^= 0x01
        patches = live_probe._diff_patches(bytes(old_raw), bytes(new_raw))
        self.assertEqual(len(patches), 1)
        start, payload = patches[0]
        self.assertEqual(start, 4096 + 10)
        self.assertEqual(start + len(payload), 3 * 4096 - 7)
        self.assertEqual(payload, bytes(new_raw[start : start + len(payload)]))


if __name__ == "__main__":
    unittest.main()
