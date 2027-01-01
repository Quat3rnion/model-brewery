"""Static inventory and small fixture-byte checks for the Qwen4 vision HGN tool.

No network and no full downloads: the inventory tests read only the tracked
native/strata/evidence headers, and the build tests run on tiny local fixtures.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/qwen4_hgn_vision.py"
sys.path.insert(0, str(ROOT / "tools"))
_spec = importlib.util.spec_from_file_location("qwen4_hgn_vision", TOOL)
hgn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hgn)

ENTRY = struct.Struct("<96sII4qQQII")
HEADER = struct.Struct("<4sIQQQQ64s")
IDENTITY = b"qwen4-35b-a3b-vision"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def align(n):
    return (n + 63) // 64 * 64


def xor32(data):
    """Independent oracle for the HGN v2 per-tensor checksum."""
    end = len(data) & ~3
    value = int.from_bytes(data[end:], "little")
    for (word,) in struct.iter_unpack("<I", data[:end]):
        value ^= word
    return value


def read_hgn(raw, identity=IDENTITY):
    """Independent HGN v2 header/table reader for fixture outputs."""
    magic, version, count, table, base, size, name = HEADER.unpack_from(raw, 0)
    assert (magic, version, table, size) == (b"HGN1", 2, 104, len(raw)), "bad HGN header"
    assert base == align(table + count * ENTRY.size), "bad HGN base"
    assert name.rstrip(b"\0") == identity, "bad identity"
    out, cursor = {}, base
    for i in range(count):
        name, store, rank, *fields = ENTRY.unpack_from(raw, table + i * ENTRY.size)
        name = name.rstrip(b"\0").decode()
        dims, offset, length, checksum, variant = fields[:4], *fields[4:]
        shape = tuple(dims[:rank])
        assert store == 0 and variant == 0 and rank <= 2, "bad entry kind"
        assert offset == cursor and offset + length <= size, "bad extent"
        payload = raw[offset : offset + length]
        assert xor32(payload) == checksum, f"checksum mismatch: {name}"
        out[name] = (shape, payload)
        cursor = align(offset + length)
    assert cursor == size, "trailing bytes"
    return out


def flatten(shape):
    return shape if len(shape) <= 2 else (shape[0], math.prod(shape[1:]))


class Fixture:
    """A tiny indexed BF16 source plus an independently built reference header."""

    TENSORS = {
        # rank-4 Conv3d-style weight: the patch-flatten case, 2*3*2*2 = 24 elements.
        "model.visual.patch_embed.proj.weight": ((2, 3, 2, 2), bytes(range(48))),
        "model.visual.blocks.0.attn.proj.weight": ((4, 4), bytes(range(32))),
        "model.visual.blocks.0.attn.proj.bias": ((4,), bytes(range(8))),
        # Spans several HttpSource chunks: exercises chunk-boundary reads.
        "model.visual.blocks.1.attn.proj.weight": (
            (2, 263168),
            bytes((i * 7 + 13) % 251 for i in range(1052672)),
        ),
    }
    MEMBER = "model-00001-of-00001.safetensors"

    def __init__(self, root):
        self.root = Path(root)
        self.source = self.root / "source"
        self.source.mkdir(parents=True)
        header, payload = {}, bytearray()
        for name, (shape, raw) in self.TENSORS.items():
            header[name] = {
                "dtype": "BF16",
                "shape": list(shape),
                "data_offsets": [len(payload), len(payload) + len(raw)],
            }
            payload.extend(raw)
        blob = json.dumps(header, sort_keys=True).encode()
        (self.source / self.MEMBER).write_bytes(struct.pack("<Q", len(blob)) + blob + payload)
        (self.source / (self.MEMBER + ".header.json")).write_bytes(blob)
        (self.source / hgn.EVIDENCE_INDEX).write_bytes(
            json.dumps(
                {
                    "weight_map": {n: self.MEMBER for n in self.TENSORS},
                    "metadata": {"total_size": len(payload)},
                }
            ).encode()
        )
        (self.source / "edited.hub.json").write_bytes(
            json.dumps({"id": hgn.SOURCE_REPO, "sha": hgn.SOURCE_REV}).encode()
        )
        (self.source / "edited.config.json").write_bytes(
            json.dumps(
                {
                    "model_type": "qwen4_moe",
                    "architectures": ["Qwen4MoeForConditionalGeneration"],
                    "vision_config": {"model_type": "qwen4_moe_vision"},
                }
            ).encode()
        )
        self.reference = self.root / "reference.hgn"
        self.write_reference(self.reference, self.TENSORS)

    def write_reference(self, path, tensors, identity=IDENTITY, count=None):
        """Build the reference HGN header+table bytes independently of the tool."""
        names = sorted(n[len("model.") :] for n in tensors)
        if count is not None:
            names = names[:count]
        by_hgn = {n[len("model.") :]: v for n, v in tensors.items()}
        base = align(HEADER.size + len(names) * ENTRY.size)
        cursor, entries = base, []
        for name in names:
            shape, raw = by_hgn[name]
            flat = flatten(shape)
            entries.append(
                ENTRY.pack(
                    name.encode(),
                    0,
                    len(flat),
                    *flat,
                    *([0] * (4 - len(flat))),
                    cursor,
                    len(raw),
                    xor32(raw),
                    0,
                )
            )
            cursor = align(cursor + len(raw))
        raw = HEADER.pack(
            b"HGN1", 2, len(names), HEADER.size, base, cursor, identity.ljust(64, b"\0")
        ) + b"".join(entries)
        path.write_bytes(raw)
        return raw


class StaticInventoryTests(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(hgn.COUNT, 333)
        self.assertEqual(hgn.IDENTITY, IDENTITY)
        self.assertEqual(hgn.HEADER_RANGE, (0, 53439))
        self.assertEqual(hgn.SOURCE_REPO, "Quat3rnion/Qwen4-35B-A3B-BF16-abliterated")
        self.assertEqual(hgn.SOURCE_REV, "ef7fef290f00f6ee7677fd324508a32acf41d4d1")
        # Recorded SHA-256 of reference bytes 0-53439, fetched once from the pin URL.
        self.assertEqual(
            hgn.REFERENCE_SHA256, "0cb826f8dccdca9d2429ff7c316741211fd9526fee3bb0704f9b6621a774e232"
        )

    def test_tracked_evidence_inventory(self):
        inv = hgn.read_evidence(hgn.EVIDENCE)
        self.assertEqual(inv.origin, {"repo": hgn.SOURCE_REPO, "revision": hgn.SOURCE_REV})
        self.assertEqual(len(inv.tensors), 333)
        names = [t.name for t in inv.tensors]
        self.assertTrue(all(n.startswith("model.visual.") for n in names))
        self.assertEqual(len(set(names)), 333)
        # Independent recount from the tracked headers.
        evidence = Path(hgn.EVIDENCE)
        index = json.loads((evidence / hgn.EVIDENCE_INDEX).read_bytes())
        expected = {k for k in index["weight_map"] if k.startswith("model.visual.")}
        self.assertEqual(set(names), expected)
        total, shards = 0, {}
        for t in inv.tensors:
            header = json.loads((evidence / (t.member + ".header.json")).read_bytes())
            entry = header[t.name]
            self.assertEqual(entry["dtype"], "BF16")
            lo, hi = entry["data_offsets"]
            self.assertEqual(hi - lo, 2 * math.prod(entry["shape"]))
            total += hi - lo
            shards[t.member] = shards.get(t.member, 0) + 1
        self.assertEqual(total, 893142496)
        self.assertEqual(inv.payload_bytes, total)
        self.assertEqual(
            shards,
            {
                "model-00011-of-00033.safetensors": 7,
                "model-00031-of-00033.safetensors": 56,
                "model-00032-of-00033.safetensors": 143,
                "model-00033-of-00033.safetensors": 127,
            },
        )
        patch = next(t for t in inv.tensors if t.name.endswith("patch_embed.proj.weight"))
        self.assertEqual(patch.shape, (1152, 3, 2, 16, 16))
        self.assertEqual(hgn.hgn_shape(patch.shape), (1152, 1536))

    def test_inventory_cli(self):
        out = subprocess.run(
            [sys.executable, str(TOOL), "inventory"], capture_output=True, text=True, timeout=300
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        receipt = json.loads(out.stdout)
        self.assertEqual(receipt["tensors"], 333)
        self.assertEqual(receipt["payload_bytes"], 893142496)


class FixtureBuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.gettempdir()
        self._tmp = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.fixture = Fixture(self.root)

    def test_build_matches_independently_expected_bytes(self):
        inv = hgn.read_evidence(self.fixture.source)
        dest = self.root / "out.hgn"
        receipt = hgn.build(
            inv,
            hgn.LocalSource(self.fixture.source),
            self.fixture.reference.read_bytes(),
            dest,
            count=len(Fixture.TENSORS),
        )
        actual = dest.read_bytes()
        # Expected layout, built independently: sorted names, 64-aligned extents,
        # verbatim row-major BF16 payloads with the patch weight flattened in shape.
        names = sorted(n[len("model.") :] for n in self.fixture.TENSORS)
        base = align(HEADER.size + len(names) * ENTRY.size)
        cursor = base
        for name in names:
            cursor = align(cursor + len(self.fixture.TENSORS["model." + name][1]))
        want = bytearray(
            HEADER.pack(b"HGN1", 2, len(names), HEADER.size, base, cursor, IDENTITY.ljust(64, b"\0"))
        )
        entries = []
        cursor = base
        for name in names:
            shape, raw = self.fixture.TENSORS["model." + name]
            flat = flatten(shape)
            entries.append(
                ENTRY.pack(
                    name.encode(),
                    0,
                    len(flat),
                    *flat,
                    *([0] * (4 - len(flat))),
                    cursor,
                    len(raw),
                    xor32(raw),
                    0,
                )
            )
            cursor = align(cursor + len(raw))
        table = b"".join(entries)
        want += table
        want += b"\0" * (base - len(want))
        cursor = base
        for name in names:
            _, raw = self.fixture.TENSORS["model." + name]
            want += raw
            want += b"\0" * (align(cursor + len(raw)) - cursor - len(raw))
            cursor = align(cursor + len(raw))
        self.assertEqual(bytes(want), actual)
        read = read_hgn(actual)
        self.assertEqual(sorted(read), names)
        for name in names:
            shape, payload = read[name]
            src_shape, src_raw = self.fixture.TENSORS["model." + name]
            self.assertEqual(shape, flatten(src_shape))
            self.assertEqual(payload, src_raw)
        self.assertEqual(receipt["sha256"], sha(actual))
        self.assertEqual(receipt["tensors"], len(names))
        self.assertEqual(receipt["bytes"], len(actual))

    def test_checksum_mismatch_rejected(self):
        inv = hgn.read_evidence(self.fixture.source)
        shard = self.fixture.source / self.fixture.MEMBER
        raw = bytearray(shard.read_bytes())
        payload_at = 8 + struct.unpack("<Q", bytes(raw[:8]))[0]
        raw[payload_at + 5] ^= 0x01
        shard.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            hgn.build(
                inv,
                hgn.LocalSource(self.fixture.source),
                self.fixture.reference.read_bytes(),
                self.root / "bad.hgn",
                count=len(Fixture.TENSORS),
            )

    def test_clobber_rejected(self):
        inv = hgn.read_evidence(self.fixture.source)
        dest = self.root / "twice.hgn"
        hgn.build(
            inv,
            hgn.LocalSource(self.fixture.source),
            self.fixture.reference.read_bytes(),
            dest,
            count=len(Fixture.TENSORS),
        )
        with self.assertRaises(ValueError):
            hgn.build(
                inv,
                hgn.LocalSource(self.fixture.source),
                self.fixture.reference.read_bytes(),
                dest,
                count=len(Fixture.TENSORS),
            )

    def test_unsafe_members_rejected(self):
        for member in (
            "../evil.safetensors",
            "a/b.safetensors",
            "bad\\name.safetensors",
            "./model-00001-of-00001.safetensors",
        ):
            index_path = self.fixture.source / hgn.EVIDENCE_INDEX
            index = json.loads(index_path.read_bytes())
            index["weight_map"] = {k: member for k in index["weight_map"]}
            index_path.write_bytes(json.dumps(index).encode())
            with self.subTest(member=member):
                with self.assertRaises(ValueError):
                    hgn.read_evidence(self.fixture.source)

    def test_reference_pins_rejected(self):
        inv = hgn.read_evidence(self.fixture.source)
        wrong = self.root / "wrong.hgn"
        self.fixture.write_reference(wrong, self.fixture.TENSORS, identity=b"other-vision")
        with self.assertRaises(ValueError):
            hgn.build(
                inv,
                hgn.LocalSource(self.fixture.source),
                wrong.read_bytes(),
                self.root / "a.hgn",
                count=len(Fixture.TENSORS),
            )
        self.fixture.write_reference(wrong, self.fixture.TENSORS, count=2)
        with self.assertRaises(ValueError):
            hgn.build(
                inv,
                hgn.LocalSource(self.fixture.source),
                wrong.read_bytes(),
                self.root / "b.hgn",
                count=len(Fixture.TENSORS),
            )

    def test_unflattened_shape_rejected(self):
        inv = hgn.read_evidence(self.fixture.source)
        raw = self.fixture.write_reference(self.root / "rank4.hgn", self.fixture.TENSORS)
        # Patch the reference entry to claim the unflattened rank-4 shape.
        for at in range(HEADER.size, len(raw), ENTRY.size):
            name, store, rank, *fields = ENTRY.unpack_from(raw, at)
            if name.rstrip(b"\0").decode().endswith("patch_embed.proj.weight"):
                fixed = ENTRY.pack(name, 0, 4, 2, 3, 2, 2, *fields[4:])
                broken = bytearray(raw)
                broken[at : at + ENTRY.size] = fixed
                break
        else:
            self.fail("patch entry not found")
        with self.assertRaises(ValueError):
            hgn.build(
                inv,
                hgn.LocalSource(self.fixture.source),
                bytes(broken),
                self.root / "c.hgn",
                count=len(Fixture.TENSORS),
            )


class ReshardedSourceTests(unittest.TestCase):
    """--source-dir uses the actual local index and live shard headers; resharding is fine."""

    def setUp(self):
        tmp = tempfile.gettempdir()
        self._tmp = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        split = {
            "model-00001-of-00002.safetensors": [
                "model.visual.patch_embed.proj.weight",
                "model.visual.blocks.0.attn.proj.bias",
            ],
            "model-00002-of-00002.safetensors": [
                "model.visual.blocks.0.attn.proj.weight",
                "model.visual.blocks.1.attn.proj.weight",
            ],
        }
        mapping, total = {}, 0
        for member, names in split.items():
            header, payload = {}, bytearray()
            for name in names:
                shape, raw = Fixture.TENSORS[name]
                header[name] = {
                    "dtype": "BF16",
                    "shape": list(shape),
                    "data_offsets": [len(payload), len(payload) + len(raw)],
                }
                payload.extend(raw)
            blob = json.dumps(header, sort_keys=True).encode()
            (self.source / member).write_bytes(struct.pack("<Q", len(blob)) + blob + payload)
            mapping.update({name: member for name in names})
            total += len(payload)
        (self.source / hgn.SOURCE_INDEX).write_bytes(
            json.dumps({"weight_map": mapping, "metadata": {"total_size": total}}).encode()
        )

    def test_local_source_builds_identical_output(self):
        inv = hgn.read_source(self.source)
        self.assertEqual(inv.origin, {"path": str(self.source)})
        self.assertEqual(inv.payload_bytes, 1052760)
        self.assertEqual({t.name for t in inv.tensors}, set(Fixture.TENSORS))
        fixture = Fixture(self.root / "fx")
        single = hgn.read_evidence(fixture.source)
        self.assertEqual(
            [(t.name, t.shape) for t in inv.tensors], [(t.name, t.shape) for t in single.tensors]
        )
        first = hgn.build(
            inv,
            hgn.LocalSource(self.source),
            fixture.reference.read_bytes(),
            self.root / "resharded.hgn",
            count=len(Fixture.TENSORS),
        )
        second = hgn.build(
            single,
            hgn.LocalSource(fixture.source),
            fixture.reference.read_bytes(),
            self.root / "single.hgn",
            count=len(Fixture.TENSORS),
        )
        self.assertEqual((self.root / "resharded.hgn").read_bytes(), (self.root / "single.hgn").read_bytes())
        self.assertEqual(first["sha256"], second["sha256"])

    def test_index_header_disagreement_rejected(self):
        index_path = self.source / hgn.SOURCE_INDEX
        index = json.loads(index_path.read_bytes())
        index["weight_map"]["model.visual.blocks.0.attn.proj.weight"] = "model-00001-of-00002.safetensors"
        index_path.write_bytes(json.dumps(index).encode())
        with self.assertRaises(ValueError):
            hgn.read_source(self.source)

    def test_unsafe_member_rejected(self):
        index_path = self.source / hgn.SOURCE_INDEX
        index = json.loads(index_path.read_bytes())
        index["weight_map"]["model.visual.blocks.0.attn.proj.weight"] = "../evil.safetensors"
        index_path.write_bytes(json.dumps(index).encode())
        with self.assertRaises(ValueError):
            hgn.read_source(self.source)


class HttpSourceChunkingTests(unittest.TestCase):
    """HttpSource must split payloads at chunk boundaries without empty ranges."""

    def test_chunk_boundaries(self):
        payload = bytes((i * 31 + 7) % 251 for i in range(2 * hgn.CHUNK + 4096))
        calls = []

        def fake_urlopen(request, timeout=None):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
            self.assertIsNotNone(match, "missing Range header")
            lo, hi = int(match[1]), int(match[2])
            calls.append((lo, hi))
            body = payload[lo : hi + 1]

            class Response:
                status = 206
                headers = {"Content-Range": f"bytes {lo}-{hi}/{len(payload)}"}

                def read(_self, n=-1):
                    return body

                def __enter__(_self):
                    return _self

                def __exit__(_self, *args):
                    return False

            return Response()

        original = hgn.urllib.request.urlopen
        hgn.urllib.request.urlopen = fake_urlopen
        try:
            got = hgn.HttpSource("https://example.invalid/repo/resolve/rev").read(
                "model-00001-of-00001.safetensors", 0, len(payload)
            )
        finally:
            hgn.urllib.request.urlopen = original
        self.assertEqual(got, payload)
        self.assertEqual(len(calls), 3)  # two full chunks and one tail
        self.assertEqual([hi - lo for lo, hi in calls], [hgn.CHUNK - 1, hgn.CHUNK - 1, 4095])
        self.assertEqual([lo for lo, _ in calls[1:]], [hi + 1 for _, hi in calls[:-1]])
        self.assertEqual(calls[-1][1], len(payload) - 1)


class PlanPin(unittest.TestCase):
    def test_a_fetched_reference_header_must_match_the_pin(self):
        size = hgn.HEADER_RANGE[1] - hgn.HEADER_RANGE[0] + 1
        errors = io.StringIO()
        with (
            mock.patch.object(hgn, "fetch_reference_header", lambda: bytes(size)),
            contextlib.redirect_stderr(errors),
        ):
            self.assertEqual(hgn.main(["plan"]), 1)
        self.assertIn("pinned header", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
