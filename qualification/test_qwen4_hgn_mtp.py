"""Hermetic fixtures for the Qwen4 MTP source-vs-main-HGN parity check.

Fixtures are tiny: a mini evidence geometry, the pinned source config/index,
three synthetic shards carrying only the 31 MTP tensors, and a synthetic HGN
whose quantized payloads are authored with the pinned vendor codec so a
faithful payload must pass and any foreign payload must be rejected.
"""

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools/hgn_trace/wsp/vendor"))
import qwen4_hgn_mtp as mtp  # noqa: E402
import hgnenc  # noqa: E402  pinned bf16-to-hgn codec, fixture authoring only
from cross_container.ggml_in_hgn import ENTRY, HEADER, align, xor32  # noqa: E402

EVIDENCE = REPO / "native/strata/evidence"
INVENTORY = Path("/arboretum/halogen-qwen4-discovery.ItvtTSZa/qwen4-35b-a3b-ht4.hgn.inventory.json")

# Mini geometry per MTP tensor: Q8G64 rows need K % 64 == 0, Q4CP needs K % 32 == 0.
SHAPES = {
    "mtp.fc_embedding.weight": (2, 64),
    "mtp.fc_hidden.weight": (2, 64),
    "mtp.hyper_connection_mixer.hc_norm.weight": (8,),
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (2, 64),
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": (2, 64),
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (2, 64),
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight": (8,),
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (2, 64),
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": (2, 64),
    "mtp.layers.0.mlp.experts.down_proj.weight": (2, 2, 32),
    "mtp.layers.0.mlp.experts.gate_up_proj.weight": (2, 2, 64),
    "mtp.layers.0.mlp.gate.weight": (2, 4),
    "mtp.layers.0.mlp.shared_expert.down_proj.weight": (2, 64),
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight": (2, 64),
    "mtp.layers.0.mlp.shared_expert.up_proj.weight": (2, 64),
    "mtp.layers.0.mlp.shared_expert_gate.weight": (1, 32),
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": (2, 64),
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": (8,),
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": (2, 64),
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": (2, 64),
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": (2, 64),
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight": (8,),
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight": (8,),
    "mtp.layers.0.self_attn.k_norm.weight": (8,),
    "mtp.layers.0.self_attn.k_proj.weight": (2, 64),
    "mtp.layers.0.self_attn.o_proj.weight": (2, 64),
    "mtp.layers.0.self_attn.q_norm.weight": (8,),
    "mtp.layers.0.self_attn.q_proj.weight": (2, 64),
    "mtp.layers.0.self_attn.v_proj.weight": (2, 64),
    "mtp.pre_fc_norm_embedding.weight": (8,),
    "mtp.pre_fc_norm_hidden.weight": (8,),
}
CODEBOOK = np.linspace(-1.0, 1.0, 16).astype(np.float32)


def source_values(name):
    """Deterministic finite BF16-truncated source values for one MTP tensor."""
    shape = SHAPES[name]
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    values = np.random.default_rng(seed).uniform(-1.0, 1.0, size=shape).astype(np.float32)
    if name == "mtp.layers.0.self_attn.k_proj.weight":
        # Deterministic group: row 0 spans [-0.5, 0.5] so element 0 is the group min.
        values[0] = np.linspace(-0.5, 0.5, shape[-1])
    if name == "mtp.layers.0.mlp.experts.down_proj.weight":
        # Deterministic Q4CP group: expert 0 row 0 is constant -0.9 (lowest level).
        values[0, 0] = -0.9
    return bf16_round(values)


def bf16_round(values):
    """Truncate to BF16 grid exactly like the source shards store it."""
    return (values.view(np.uint32) >> 16 << 16).view(np.float32)


def encode_payload(name, values):
    store = mtp.EXPECTED[name]
    if store == mtp.BF16:
        return (values.view(np.uint32) >> 16).astype("<u2").tobytes()
    if store == mtp.Q8G64:
        return hgnenc.q8g64_encode(values)
    return hgnenc.q4c_encode(values, CODEBOOK, mults=(1.0,))


def write_evidence(root):
    # Evidence is keyed by source names; the two experts drop the HGN `.weight` suffix.
    (root / "model.safetensors.header.json").write_bytes(
        json.dumps(
            {
                mtp.source_name(n): dict(dtype="BF16", shape=list(SHAPES[n]), data_offsets=[0, 0])
                for n in SHAPES
            }
        ).encode()
    )


def write_source(root):
    (root / "config.json").write_bytes((EVIDENCE / "edited.config.json").read_bytes())
    index = json.loads((EVIDENCE / "edited.model.safetensors.index.json").read_bytes())
    (root / "model.safetensors.index.json").write_bytes(json.dumps(index).encode())
    members = {}
    for name in SHAPES:
        members.setdefault(index["weight_map"][mtp.source_name(name)], []).append(name)
    for member, names in members.items():
        header, data = {}, b""
        for name in sorted(names):
            # Source shards always hold BF16 bytes; quantization exists only in HGN.
            values = source_values(name)
            raw = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
            header[mtp.source_name(name)] = dict(
                dtype="BF16", shape=list(SHAPES[name]), data_offsets=[len(data), len(data) + len(raw)]
            )
            data += raw
        raw_header = json.dumps(header, separators=(",", ":")).encode()
        raw_header += b" " * (-len(raw_header) % 8)
        (root / member).write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + data)


def write_hgn(payloads, tamper=None, rename=None, store=None, shape=None, break_checksum=False):
    """Synthetic native HGN v2 with one entry per expected MTP tensor."""
    rows, offsets = [], {}
    order = sorted(payloads)
    for name in order:
        entry_name = (rename or {}).get(name, name)
        entry_store = (store or {}).get(name, mtp.EXPECTED[name])
        entry_shape = (shape or {}).get(name, SHAPES[name])
        payload = (tamper or {}).get(name, (lambda p: p))(payloads[name])
        rows.append((entry_name, entry_store, entry_shape, payload))
    count = len(rows)
    table = HEADER.size
    base = align(table + count * ENTRY.size)
    offset, blobs = base, []
    for entry_name, entry_store, entry_shape, payload in rows:
        rows_entry = ENTRY.pack(
            entry_name.encode("ascii"),
            entry_store[0],
            len(entry_shape),
            *entry_shape,
            *([0] * (4 - len(entry_shape))),
            offset,
            len(payload),
            xor32(payload) ^ (0xFFFFFFFF if break_checksum else 0),
            entry_store[1],
        )
        offsets[entry_name] = (offset, len(payload))
        offset = align(offset + len(payload))
        blobs.append(rows_entry)
    end = max((off + size for off, size in offsets.values()), default=base)
    data = bytearray(
        HEADER.pack(b"HGN1", 2, count, table, base, end, mtp.MODEL_ID.encode("ascii").ljust(64, b"\0"))
    )
    data += b"\0" * (table - len(data))
    for entry in blobs:
        data += entry
    data += b"\0" * (base - len(data))
    for entry_name, _, _, payload in rows:
        off = offsets[entry_name][0]
        data += b"\0" * (off - len(data))
        data += payload
    return bytes(data)


def tamper_q8g64_group(payload, k, row):
    """Force every code of one row-wide group to 255 (max level)."""
    stride = k + k // 16
    out = bytearray(payload)
    out[row * stride : row * stride + k] = bytes([255]) * k
    return bytes(out)


def tamper_q4c_codes(payload, codes_per_row, row, code):
    out = bytearray(payload)
    packed = code | (code << 4)
    start = 64 + row * codes_per_row
    out[start : start + codes_per_row] = bytes([packed]) * codes_per_row
    return bytes(out)


class Qwen4HgnMtp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.source = root / "source"
        self.source.mkdir()
        self.evidence = root / "evidence"
        self.evidence.mkdir()
        write_evidence(self.evidence)
        write_source(self.source)
        self.payloads = {n: encode_payload(n, source_values(n)) for n in SHAPES}
        self.hgn = root / "main.hgn"

    def build(self, **kwargs):
        self.hgn.write_bytes(write_hgn(self.payloads, **kwargs))
        return self.hgn

    def test_expected_layout_pins_reference_inventory(self):
        self.assertEqual(len(mtp.EXPECTED), 31)
        self.assertEqual(set(mtp.EXPECTED), set(SHAPES))
        index = json.loads((EVIDENCE / "edited.model.safetensors.index.json").read_bytes())["weight_map"]
        reference = {}
        for path in EVIDENCE.glob("*.safetensors.header.json"):
            for key, item in json.loads(path.read_bytes()).items():
                if key != "__metadata__":
                    reference[key] = (item["dtype"], tuple(item["shape"]))
        for name in mtp.EXPECTED:
            source = mtp.source_name(name)
            self.assertIn(source, index, f"source name absent from pinned index: {source}")
            self.assertEqual(reference[source][0], "BF16")
        if INVENTORY.exists():
            inventory = json.loads(INVENTORY.read_bytes())["tensors"]
            pinned = {k: v for k, v in inventory.items() if k.startswith("mtp.")}
            self.assertEqual(
                {k: (v["store"], v["variant"]) for k, v in pinned.items()},
                {k: tuple(v) for k, v in mtp.EXPECTED.items()},
            )
            for name, record in pinned.items():
                self.assertEqual(
                    reference[mtp.source_name(name)][1],
                    tuple(record["shape"]),
                    f"pinned inventory geometry disagrees with evidence: {name}",
                )

    def test_parity_accepts_faithful_payload(self):
        report = mtp.verify(self.source, self.build(), self.evidence)
        self.assertEqual(report["tensors_checked"], 31)
        self.assertFalse(report["runtime_verified"])
        self.assertFalse(report["release_qualified"])
        self.assertEqual(report["model_id"], mtp.MODEL_ID)
        self.assertEqual(len(report["tensors"]), 31)
        for entry in report["tensors"].values():
            self.assertLessEqual(entry["max_abs_error"], entry["max_abs_bound"])

    def test_bf16_payload_tamper_rejected(self):
        name = "mtp.layers.0.mlp.gate.weight"

        def flip(payload):
            out = bytearray(payload)
            out[0] ^= 0x01
            return bytes(out)

        with self.assertRaisesRegex(ValueError, "parity"):
            mtp.verify(self.source, self.build(tamper={name: flip}), self.evidence)

    def test_q8g64_foreign_codes_rejected(self):
        name = "mtp.layers.0.self_attn.k_proj.weight"
        with self.assertRaisesRegex(ValueError, "parity"):
            mtp.verify(
                self.source, self.build(tamper={name: lambda p: tamper_q8g64_group(p, 64, 0)}), self.evidence
            )

    def test_q4cp_foreign_codes_rejected(self):
        name = "mtp.layers.0.mlp.experts.down_proj.weight"
        with self.assertRaisesRegex(ValueError, "parity"):
            mtp.verify(
                self.source,
                self.build(tamper={name: lambda p: tamper_q4c_codes(p, 16, 0, 15)}),
                self.evidence,
            )

    def test_checksum_tamper_rejected(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            mtp.verify(self.source, self.build(break_checksum=True), self.evidence)

    def test_store_mismatch_rejected(self):
        name = "mtp.fc_embedding.weight"
        with self.assertRaisesRegex(ValueError, "store"):
            mtp.verify(self.source, self.build(store={name: (10, 0)}), self.evidence)

    def test_expert_requires_weight_suffix(self):
        name = "mtp.layers.0.mlp.experts.down_proj.weight"
        with self.assertRaisesRegex(ValueError, "missing"):
            mtp.verify(self.source, self.build(rename={name: mtp.source_name(name)}), self.evidence)

    def test_shape_mismatch_rejected(self):
        name = "mtp.layers.0.self_attn.k_norm.weight"
        with self.assertRaisesRegex(ValueError, "shape"):
            mtp.verify(self.source, self.build(shape={name: (4,)}), self.evidence)


if __name__ == "__main__":
    unittest.main()
