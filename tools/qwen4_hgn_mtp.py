"""Streaming source-vs-main-HGN parity for the 31 embedded Qwen4 MTP tensors.

Proves that the MTP payload embedded in the native Qwen4 MoE HT4 main HGN
corresponds to the indexed BF16 source checkpoint (not a substitute
further-trained drafter): BF16 entries must match byte-exactly, and Q8G64/Q4CP
entries are decoded with the pinned store layout and compared against the BF16
source within explicit grid-derived error bounds. Any violation rejects the
run. No runtime claims.

The native layout is pinned from the reference inventory
qwen4-35b-a3b-ht4.hgn.inventory.json: 18 tensors Q8G64 (store 7/0), 10 tensors
BF16 (store 0/0), 3 tensors Q4CP (store 5/2). The two fused experts carry a
``.weight`` suffix in HGN that the source index does not have; every other
name maps identically. Decode layouts follow jtsylve/hgn-spec 1.0.1 as vendored
in tools/hgn_trace/wsp/vendor/hgnenc.py; the Q8G64 decode arithmetic matches
tools/weight_q8g64.py (exact binary64 product and sum, converted once to F32).
"""

import argparse
import json
import math
import os
from pathlib import Path
import stat
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_hgn
from weight_safetensors import need
from cross_container.ggml_in_hgn import ENTRY, HEADER, align
import weight_hgn

MODEL_ID = "qwen4-35b-a3b-ht4"
EVIDENCE = Path(__file__).resolve().parents[1] / "native/strata/evidence"
BF16, Q8G64, Q4CP = (0, 0), (7, 0), (5, 2)
STORE_LABEL = {BF16: "BF16", Q8G64: "Q8G64", Q4CP: "Q4CP"}

# Pinned native MTP layout: HGN tensor name -> (store, variant).
EXPECTED = {
    "mtp.fc_embedding.weight": Q8G64,
    "mtp.fc_hidden.weight": Q8G64,
    "mtp.hyper_connection_mixer.hc_norm.weight": BF16,
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": Q8G64,
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": Q8G64,
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": Q8G64,
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight": BF16,
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": Q8G64,
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": Q8G64,
    "mtp.layers.0.mlp.experts.down_proj.weight": Q4CP,
    "mtp.layers.0.mlp.experts.gate_up_proj.weight": Q4CP,
    "mtp.layers.0.mlp.gate.weight": BF16,
    "mtp.layers.0.mlp.shared_expert.down_proj.weight": Q8G64,
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight": Q8G64,
    "mtp.layers.0.mlp.shared_expert.up_proj.weight": Q8G64,
    "mtp.layers.0.mlp.shared_expert_gate.weight": Q4CP,
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": Q8G64,
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": BF16,
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": Q8G64,
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": Q8G64,
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": Q8G64,
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight": BF16,
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight": BF16,
    "mtp.layers.0.self_attn.k_norm.weight": BF16,
    "mtp.layers.0.self_attn.k_proj.weight": Q8G64,
    "mtp.layers.0.self_attn.o_proj.weight": Q8G64,
    "mtp.layers.0.self_attn.q_norm.weight": BF16,
    "mtp.layers.0.self_attn.q_proj.weight": Q8G64,
    "mtp.layers.0.self_attn.v_proj.weight": Q8G64,
    "mtp.pre_fc_norm_embedding.weight": BF16,
    "mtp.pre_fc_norm_hidden.weight": BF16,
}
# The only tensors whose HGN name carries a `.weight` suffix the source index lacks.
EXPERTS = ("mtp.layers.0.mlp.experts.down_proj.weight", "mtp.layers.0.mlp.experts.gate_up_proj.weight")

ELEMENTS_PER_BLOCK = 1 << 20
# Q8G64: nearest-grid rounding is at most scale/2; 2**-13 covers the encoder's
# float32 arithmetic on (v - bias)/scale in [0, 255] (relative 2**-23, ~4x
# margin); the last term covers the single float32 rounding of code*scale+bias.
Q8G64_SLACK = 0.5 + 2.0**-13
# Q4CP: nearest-codebook-level rounding is at most scale * gap/2; 2**-10 covers
# the encoder's float32 level search; the last term covers the float32 product.
Q4CP_SLACK = 0.5 * (1.0 + 2.0**-10)
ROUNDING = 2.0**-22


def source_name(name):
    """Map an HGN MTP name to its source index name (experts drop `.weight`)."""
    return name.removesuffix(".weight") if name in EXPERTS else name


def source_plan(source, evidence):
    """Admit the source checkpoint and pin the BF16 geometry of the 31 MTP tensors."""
    config = qwen4_hgn.metadata(source / "config.json")
    mapping = qwen4_hgn.metadata(source / qwen4_hgn.safe.INDEX)["weight_map"]
    qwen4_hgn.component_plan(config, mapping)
    reference = {}
    for header in Path(evidence).glob("*.safetensors.header.json"):
        for key, item in qwen4_hgn.metadata(header).items():
            if key != "__metadata__":
                reference[key] = (item["dtype"], tuple(item["shape"]))
    plan = {}
    for name in sorted(EXPECTED):
        source_key = source_name(name)
        need(source_key in mapping, f"source index lacks {source_key}")
        member = mapping[source_key]
        need(qwen4_hgn.safe.pathsafe(member), "unsafe shard name")
        geometry = reference.get(source_key)
        need(
            geometry is not None and geometry[0] == "BF16",
            f"source geometry is not pinned BF16: {source_key}",
        )
        plan[name] = (member, source_key, geometry[1])
    return plan


class Xor32:
    """Incremental xor32 identical to cross_container.ggml_in_hgn.xor32."""

    def __init__(self):
        self.state = 0
        self.carry = b""

    def update(self, chunk):
        data = self.carry + chunk
        full = len(data) & ~3
        if full:
            words = np.frombuffer(data[:full], "<u4")
            self.state = (self.state ^ int(np.bitwise_xor.reduce(words))) & 0xFFFFFFFF
        self.carry = data[full:]

    def final(self):
        return self.state ^ int.from_bytes(self.carry, "little")


def hgn_entries(path):
    """Parse the HGN header and table only; return (fd, size, {name: entry})."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        meta = os.fstat(fd)
        need(stat.S_ISREG(meta.st_mode), "expected a regular HGN file")
        magic, version, count, table, base, size, identity = HEADER.unpack_from(
            qwen4_hgn.safe.read_at(fd, 0, HEADER.size)
        )
        need(
            (magic, version, table) == (b"HGN1", 2, HEADER.size)
            and size == meta.st_size
            and base == align(table + count * ENTRY.size),
            "invalid HGN header",
        )
        ident = bytes(identity).rstrip(b"\0")
        need(
            ident and ident == MODEL_ID.encode("ascii"),
            f"unexpected HGN identity: {ident.decode('ascii', 'replace')!r}",
        )
        need(0 < count <= 4096, "invalid HGN tensor count")
        raw = qwen4_hgn.safe.read_at(fd, table, count * ENTRY.size)
        entries = {}
        for i in range(count):
            raw_name, store, rank, *fields = ENTRY.unpack_from(raw, i * ENTRY.size)
            name = bytes(raw_name)
            need(
                b"\0" in name and all(32 <= c < 127 for c in name.split(b"\0", 1)[0]),
                "invalid HGN tensor name",
            )
            name = name.split(b"\0", 1)[0].decode("ascii")
            if name not in EXPECTED or name in entries:
                need(name not in entries, f"duplicate HGN tensor: {name}")
                continue
            dims = tuple(fields[:4])
            offset, length, checksum, variant = fields[4:]
            need(
                1 <= rank <= 4 and all(x > 0 for x in dims[:rank]) and not any(dims[rank:]),
                f"invalid HGN tensor shape: {name}",
            )
            need(
                offset >= align(table + count * ENTRY.size) and offset + length <= size,
                f"invalid HGN tensor extent: {name}",
            )
            entries[name] = dict(
                store=store,
                variant=variant,
                shape=dims[:rank],
                offset=offset,
                length=length,
                checksum=checksum,
            )
        missing = sorted(set(EXPECTED) - entries.keys())
        need(not missing, "missing embedded MTP tensor: " + (missing[0] if missing else ""))
        return fd, size, entries
    except BaseException:
        os.close(fd)
        raise


def bf16_f32(raw):
    return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")


def compare_bf16(hgn_fd, offset, length, src_fd, src_offset, name):
    """Byte-exact comparison plus finite-source validation, streamed."""
    checked = 0
    while checked < length:
        n = min(1 << 20, length - checked)
        got = qwen4_hgn.safe.read_at(hgn_fd, offset + checked, n)
        want = qwen4_hgn.safe.read_at(src_fd, src_offset + checked, n)
        need(got == want, f"MTP parity mismatch: {name}: BF16 bytes differ at offset {checked}")
        need(np.isfinite(bf16_f32(want)).all(), f"MTP parity mismatch: {name}: non-finite BF16 source")
        checked += n
    return dict(exact=True, max_abs_error=0.0, max_abs_bound=0.0)


def compare_q8g64(hgn_fd, offset, shape, src_fd, src_offset, name, xor):
    """Decode Q8G64 rows and bound the error against the BF16 source."""
    rows, k = math.prod(shape[:-1]), shape[-1]
    need(k % 64 == 0, f"invalid Q8G64 row width: {name}")
    stride = k + k // 16
    per_block = max(1, ELEMENTS_PER_BLOCK // k)
    max_error = max_bound = 0.0
    done = 0
    while done < rows:
        take = min(per_block, rows - done)
        block = np.frombuffer(
            qwen4_hgn.safe.read_at(hgn_fd, offset + done * stride, take * stride), np.uint8
        ).reshape(take, stride)
        xor.update(block.tobytes())
        codes = block[:, :k].astype(np.float64).reshape(take, k // 64, 64)
        pairs = np.ascontiguousarray(block[:, k:]).view("<f2").astype(np.float64).reshape(take, k // 64, 2)
        scale, bias = pairs[..., 0], pairs[..., 1]
        need(
            np.isfinite(scale).all() and (scale >= 0).all() and np.isfinite(bias).all(),
            f"invalid Q8G64 group parameters: {name}",
        )
        # Exact binary64 product and sum, converted once to F32 (weight_q8g64._decode).
        decoded = (codes * scale[..., None] + bias[..., None]).astype(np.float32).reshape(take, k)
        source = bf16_f32(qwen4_hgn.safe.read_at(src_fd, src_offset + done * k * 2, take * k * 2)).reshape(
            take, k
        )
        bound = np.repeat(scale.astype(np.float32), 64, axis=1) * np.float32(Q8G64_SLACK) + np.float32(
            ROUNDING
        ) * np.maximum(1.0, np.abs(decoded))
        error = np.abs(decoded - source)
        bad = ~(error <= bound)
        if bad.any():
            index = int(bad.argmax())
            row, col = divmod(index, k)
            raise ValueError(
                f"MTP parity mismatch: {name}: element ({done + row}, {col}) "
                f"error {error.flat[index]:g} exceeds bound {bound.flat[index]:g}"
            )
        max_error = max(max_error, float(error.max()))
        max_bound = max(max_bound, float(bound.max()))
        done += take
    return dict(exact=False, max_abs_error=max_error, max_abs_bound=max_bound)


def compare_q4cp(hgn_fd, offset, shape, src_fd, src_offset, name, xor):
    """Decode Q4CP rows and bound the error against the BF16 source."""
    rows, k = math.prod(shape[:-1]), shape[-1]
    need(k % 32 == 0, f"invalid Q4CP row width: {name}")
    codebook = np.frombuffer(qwen4_hgn.safe.read_at(hgn_fd, offset, 64), "<f4")
    need(np.isfinite(codebook).all() and (np.diff(codebook) >= 0).all(), f"invalid Q4CP codebook: {name}")
    gap = float(np.diff(codebook).max()) if k > 32 else float(codebook.max() - codebook.min())
    codes_per_row, scale_stride = k // 2, align(k // 16, 16)
    code_plane = offset + 64
    scale_plane = code_plane + align(rows * codes_per_row)
    padding = qwen4_hgn.safe.read_at(
        hgn_fd, code_plane + rows * codes_per_row, scale_plane - code_plane - rows * codes_per_row
    )
    need(not np.any(padding), f"nonzero Q4CP plane padding: {name}")
    xor.update(qwen4_hgn.safe.read_at(hgn_fd, offset, 64))
    xor.update(padding)
    per_block = max(1, ELEMENTS_PER_BLOCK // (codes_per_row + scale_stride))
    max_error = max_bound = 0.0
    done = 0
    while done < rows:
        take = min(per_block, rows - done)
        packed = np.frombuffer(
            qwen4_hgn.safe.read_at(hgn_fd, code_plane + done * codes_per_row, take * codes_per_row), np.uint8
        )
        scales_raw = qwen4_hgn.safe.read_at(hgn_fd, scale_plane + done * scale_stride, take * scale_stride)
        xor.update(packed.tobytes())
        xor.update(scales_raw)
        scale_rows = np.frombuffer(scales_raw, np.uint8).reshape(take, scale_stride)
        need(not np.any(scale_rows[:, k // 16 :]), f"nonzero Q4CP scale-row padding: {name}")
        scales = np.ascontiguousarray(scale_rows[:, : k // 16]).view("<f2").astype(np.float32)
        need(np.isfinite(scales).all(), f"invalid Q4CP scales: {name}")
        codes = packed.reshape(take, codes_per_row)
        levels = np.stack([codes & 15, codes >> 4], -1).reshape(take, k)
        decoded = codebook[levels] * np.repeat(scales, 32, 1)
        source = bf16_f32(qwen4_hgn.safe.read_at(src_fd, src_offset + done * k * 2, take * k * 2)).reshape(
            take, k
        )
        bound = np.repeat(scales, 32, 1) * np.float32(gap * Q4CP_SLACK) + np.float32(ROUNDING) * np.maximum(
            1.0, np.abs(decoded)
        )
        error = np.abs(decoded - source)
        bad = ~(error <= bound)
        if bad.any():
            index = int(bad.argmax())
            row, col = divmod(index, k)
            raise ValueError(
                f"MTP parity mismatch: {name}: element ({done + row}, {col}) "
                f"error {error.flat[index]:g} exceeds bound {bound.flat[index]:g}"
            )
        max_error = max(max_error, float(error.max()))
        max_bound = max(max_bound, float(bound.max()))
        done += take
    return dict(exact=False, max_abs_error=max_error, max_abs_bound=max_bound)


def expected_size(store, shape, name):
    if store == BF16:
        return math.prod(shape) * 2
    return weight_hgn.packed_size(STORE_LABEL[store], shape, name)


def verify(source, hgn, evidence=EVIDENCE):
    plan = source_plan(source, evidence)
    hgn_fd, size, entries = hgn_entries(hgn)
    shards = {}
    report = {
        "model_id": MODEL_ID,
        "tensors_checked": len(EXPECTED),
        "runtime_verified": False,
        "release_qualified": False,
        "tensors": {},
    }
    try:
        for name in sorted(EXPECTED):
            entry, (member, key, shape) = entries[name], plan[name]
            store = (entry["store"], entry["variant"])
            need(
                store == EXPECTED[name],
                f"unexpected store {entry['store']}/{entry['variant']} for {name}: "
                f"expected {STORE_LABEL[EXPECTED[name]]}",
            )
            need(
                entry["shape"] == shape, f"shape mismatch for {name}: HGN {entry['shape']} vs source {shape}"
            )
            need(entry["length"] == expected_size(store, shape, name), f"size mismatch for {name}")
            if member not in shards:
                fd = os.open(source / member, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                meta = os.fstat(fd)
                need(stat.S_ISREG(meta.st_mode), "invalid source file")
                items, _, _ = qwen4_hgn.safe.parse_header(
                    lambda pos, n: qwen4_hgn.safe.read_at(fd, pos, n),
                    member,
                    meta.st_size,
                    16 << 20,
                    inspection=True,
                )
                shards[member] = (fd, items)
            item = shards[member][1][key]
            need(
                (item.dtype, tuple(item.shape)) == ("BF16", shape), f"source tensor geometry mismatch: {key}"
            )
            xor = Xor32()
            if store == BF16:
                stats = compare_bf16(
                    hgn_fd, entry["offset"], entry["length"], shards[member][0], item.start, name
                )
                xor.update(qwen4_hgn.safe.read_at(hgn_fd, entry["offset"], entry["length"]))
            elif store == Q8G64:
                stats = compare_q8g64(
                    hgn_fd, entry["offset"], shape, shards[member][0], item.start, name, xor
                )
            else:
                stats = compare_q4cp(hgn_fd, entry["offset"], shape, shards[member][0], item.start, name, xor)
            need(xor.final() == entry["checksum"], f"HGN checksum mismatch: {name}")
            report["tensors"][name] = dict(source=key, store=STORE_LABEL[store], shape=list(shape), **stats)
    finally:
        for fd, _ in shards.values():
            os.close(fd)
        os.close(hgn_fd)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="BF16 checkpoint directory (config.json + indexed shards)"
    )
    parser.add_argument("--hgn", type=Path, required=True, help="native main HGN v2 file")
    parser.add_argument(
        "--evidence", type=Path, default=EVIDENCE, help="pinned BF16 geometry evidence directory"
    )
    args = parser.parse_args()
    report = verify(args.source, args.hgn, args.evidence)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError) as error:
        sys.exit(f"Qwen4 MTP parity: {error}")
