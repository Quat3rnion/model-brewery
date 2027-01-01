"""Native Qwen4 MoE HGN component checks. No Flash-Next architecture aliases."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weight_safetensors as safe
from weight_safetensors import need


PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
LOOKUP_SHAPE = (128, 1250028, 128)
EVIDENCE = Path(__file__).resolve().parents[1] / "native/strata/evidence"


def quant_command(halogen, source, models, text, name):
    """Plan the native HT4 stage only. Do not infer GPU admission or run it here."""
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", name), "invalid output name")
    for path in (source, models, text, halogen):
        need(path.is_absolute() and path.resolve(strict=True) == path, "expected canonical path")
    need(
        source.is_dir()
        and models.is_dir()
        and not models.is_relative_to(source)
        and not source.is_relative_to(models),
        "separate the source and models directories",
    )
    need(halogen.is_file() and os.access(halogen, os.X_OK), "expected Halogen executable")
    need(text.is_file() and text.stat().st_size > 0, "empty calibration text")
    for suffix in (".hgn", "-ngram.hgn"):
        need((models / ("qwen4-35b-a3b-ht4" + suffix)).is_file(), "missing calibration baseline")
    need((models / "tokenizer").is_dir(), "missing calibration tokenizer")
    for suffix in (".hgn", "-ngram.hgn", "-vision.hgn"):
        need(not os.path.lexists(models / (name + suffix)), "output already exists")
    return [
        str(halogen),
        "quant",
        str(source),
        "--models",
        str(models),
        "--text",
        str(text),
        "--name",
        name,
        "--yes",
    ]


def component_plan(config, mapping):
    text = config["text_config"]
    need(
        config["architectures"] == ["Qwen4MoeForConditionalGeneration"]
        and config["model_type"] == "qwen4_moe"
        and text["model_type"] == "qwen4_moe_text"
        and text["num_hidden_layers"] == 40
        and text["hidden_size"] == 2048
        and text["mtp_num_hidden_layers"] == 1
        and text["split_ngram_parts"] == 128
        and config["vision_config"]["model_type"] == "qwen4_moe_vision",
        "expected Qwen4-35B-A3B with MTP, PLE and vision",
    )
    # Use the published key set, not checkpoint hashes or shard boundaries.
    expected = json.loads((EVIDENCE / "edited.model.safetensors.index.json").read_bytes())
    need(mapping.keys() == expected["weight_map"].keys(), "unexpected Qwen4 component inventory")
    counts = dict(trunk=0, vision=0, mtp=0, lookup=0)
    for key in mapping:
        role = (
            "lookup"
            if key.startswith(PREFIX)
            else "mtp"
            if key.startswith("mtp.")
            else "vision"
            if key.startswith("model.visual.")
            else "trunk"
        )
        counts[role] += 1
    return counts


def metadata(path):
    with safe.open_path(path, safe.OPEN_FILE) as fd:
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= 8 << 20, "invalid source metadata")
        return safe.parse_json(safe.read_at(fd, 0, st.st_size))


def inspect_source(source):
    config = metadata(source / "config.json")
    mapping = metadata(source / safe.INDEX)["weight_map"]
    counts = component_plan(config, mapping)
    reference = {}
    for header in EVIDENCE.glob("*.safetensors.header.json"):
        reference.update(
            {k: (v["dtype"], tuple(v["shape"])) for k, v in metadata(header).items() if k != "__metadata__"}
        )
    need(
        all(
            isinstance(name, str) and safe.pathsafe(name) and name.endswith(".safetensors")
            for name in mapping.values()
        ),
        "unsafe shard name",
    )
    total = 0
    seen = set()
    for member in sorted(set(mapping.values())):
        with safe.open_path(source / member, safe.OPEN_FILE) as fd:
            st = os.fstat(fd)
            need(stat.S_ISREG(st.st_mode), "invalid source file")
            entries, _, size = safe.parse_header(
                lambda pos, n: safe.read_at(fd, pos, n), member, st.st_size, 16 << 20, inspection=True
            )
            for key, item in entries.items():
                need(
                    mapping.get(key) == member and reference.get(key) == (item.dtype, item.shape),
                    f"unexpected tensor or geometry: {key}",
                )
                seen.add(key)
            total += size
    need(seen == mapping.keys(), "missing indexed tensors")
    return dict(
        architecture="qwen4_moe",
        components=counts,
        payload_bytes=total,
        runtime_verified=False,
        release_qualified=False,
    )


def fp8_levels(scale):
    """E4M3 finite values, with subnormals at multiples of 2^-9."""
    codes = np.arange(128)
    exp, mant = codes >> 3, codes & 7
    levels = np.where(exp == 0, mant / 512, np.ldexp(1 + mant / 8, exp - 7))
    return np.concatenate([levels, -levels]).astype("<f4") * scale


def check_lookup(source, mapping, path, shape=LOOKUP_SHAPE):
    """Check all PLE values, including edits. A matching stock table is not assumed."""
    parts, rows, width = shape
    count = math.prod(shape)
    names = [f"{PREFIX}{i}.weight" for i in range(parts)]
    need(set(names) == {k for k in mapping if k.startswith(PREFIX)}, "invalid PLE partitions")
    with safe.open_path(path, safe.OPEN_FILE) as fd:
        meta = os.fstat(fd)
        need(stat.S_ISREG(meta.st_mode), "expected regular lookup")
        header = safe.read_at(fd, 0, 320)
        magic, version, tensors, table, base, size, _ = struct.unpack_from("<4sI4Q64s", header)
        need(
            (magic, version, tensors, table, base) == (b"HGN1", 2, 1, 104, 320)
            and size == meta.st_size == (base + count + 4 + 63) // 64 * 64,
            "invalid HGN lookup header",
        )
        name, store, rank, p, r, w, pad, start, length, checksum, variant = struct.unpack_from(
            "<96sII4QQQII", header, table
        )
        need(
            name.rstrip(b"\0") == b"layers.1.ple.ngram_embedding.weight"
            and (store, rank, p, r, w, pad, start, length, variant)
            == (10, 3, parts, rows, width, 0, base, count + 4, 0),
            "invalid lookup entry",
        )
        scale_raw = safe.read_at(fd, base + count, 4)
        (scale,) = struct.unpack("<f", scale_raw)
        need(math.isfinite(scale) and scale > 0, "invalid FP8G scale")
        levels = fp8_levels(scale)
        xor = int.from_bytes(scale_raw, "little")
        for part, name in enumerate(names):
            member = mapping[name]
            need(safe.pathsafe(member), "unsafe shard name")
            with safe.open_path(source / member, safe.OPEN_FILE) as shard:
                st = os.fstat(shard)
                need(stat.S_ISREG(st.st_mode), "invalid source shard")
                entries, _, _ = safe.parse_header(
                    lambda pos, n: safe.read_at(shard, pos, n), member, st.st_size, 16 << 20, inspection=True
                )
                item = entries[name]
                need(item.dtype == "BF16" and item.shape == (rows, width), "unexpected PLE geometry")
                for offset in range(0, rows * width, 1 << 20):
                    n = min(1 << 20, rows * width - offset)
                    raw = safe.read_at(shard, item.start + offset * 2, n * 2)
                    values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
                    encoded = safe.read_at(fd, base + part * rows * width + offset, n)
                    codes = np.frombuffer(encoded, "u1")
                    need(
                        np.isfinite(values).all() and ((codes & 127) <= 126).all(),
                        "invalid FP8G or BF16 value",
                    )
                    # A decoded value must be a nearest E4M3 level, not just close in aggregate.
                    k = (codes & 127).astype("i2")
                    diff = np.abs(values - levels[codes])
                    neighbor = np.where(np.abs(values) > levels[k], k + 1, np.maximum(k - 1, 0))
                    gap = np.abs(levels[neighbor] - levels[k])
                    need((diff <= gap * 0.50001).all(), f"lookup mismatch: partition {part}, offset {offset}")
                    if n % 4 == 0:
                        xor ^= int(np.bitwise_xor.reduce(np.frombuffer(encoded, "<u4")))
                    else:
                        xor ^= int.from_bytes(encoded, "little") << (8 * (part * rows * width % 4))
                need(safe.stamp(st) == safe.stamp(os.fstat(shard)), "source changed")
        need(
            xor == checksum and safe.stamp(meta) == safe.stamp(os.fstat(fd)),
            "invalid lookup checksum or changed file",
        )
    return count


def convert(source, models, name, reference, command):
    """Run on an admitted worker in a private models directory, never in production."""
    import qwen4_hgn_mtp as mtp
    import qwen4_hgn_vision as vision

    with safe.open_path(reference, safe.OPEN_FILE) as fd:
        need(os.fstat(fd).st_size == 53440, "invalid Qwen4 vision header size")
        raw = safe.read_at(fd, 0, 53440)
    need(hashlib.sha256(raw).hexdigest() == vision.REFERENCE_SHA256, "invalid Qwen4 vision header")
    inventory = vision.read_source(source)
    vision.cross_check(inventory, vision.parse_reference(raw))
    mapping = metadata(source / safe.INDEX)["weight_map"]
    inputs = [source / item for item in sorted(set(mapping.values()) | {safe.INDEX, "config.json"})]
    stamps = [safe.stamp(p.lstat()) for p in inputs]
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=sys.stderr)
    main = models / f"{name}.hgn"
    lookup = models / f"{name}-ngram.hgn"
    checked = check_lookup(source, mapping, lookup)
    embedded = mtp.verify(source, main)
    need(embedded["tensors_checked"] == 31, "incomplete MTP parity")
    tower = vision.build(
        inventory,
        vision.LocalSource(source),
        raw,
        models / f"{name}-vision.hgn",
        reference_label=str(reference),
    )
    need(tower["checksums_verified"] == 333, "incomplete vision tower")
    need(stamps == [safe.stamp(p.lstat()) for p in inputs], "source changed during conversion")
    return dict(
        checkpoint=str(main),
        lookup=str(lookup),
        lookup_values_checked=checked,
        embedded_mtp=embedded,
        vision=tower,
        runtime_verified=False,
        release_qualified=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "check-lookup", "plan", "convert"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--lookup", type=Path)
    parser.add_argument("--halogen", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--text", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--vision-header", type=Path)
    args = parser.parse_args()
    report = inspect_source(args.source)
    if args.action in ("plan", "convert"):
        need(
            all((args.halogen, args.models, args.text, args.name)),
            "plan requires --halogen, --models, --text and --name",
        )
        report["quant_command"] = quant_command(args.halogen, args.source, args.models, args.text, args.name)
        report["required_checks"] = ["lookup", "embedded_mtp", "vision", "runtime_parity"]
        if args.action == "convert":
            need(args.vision_header is not None, "provide --vision-header")
            report.update(
                convert(args.source, args.models, args.name, args.vision_header, report["quant_command"])
            )
    if args.action == "check-lookup":
        need(args.lookup is not None, "provide --lookup")
        mapping = metadata(args.source / safe.INDEX)["weight_map"]
        report["lookup_values_checked"] = check_lookup(args.source, mapping, args.lookup)
    print(json.dumps(report))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Qwen4 HGN: {error}")
