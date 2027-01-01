#!/usr/bin/env python3
"""Stream-verified native HGN v2 Qwen4 MoE vision tower from indexed BF16.

Geometry comes from the tracked native/strata/evidence headers of the pinned
indexed BF16 source; the target layout is the pinned reference HGN v2 header,
fetched only as HTTPS bytes 0-53439. Payload bytes stream per tensor and every
checksum is verified against the reference before publication. No full
downloads, and no release claim is made.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
import time
import urllib.parse
import urllib.request

from weight_safetensors import CHUNK, WIDTHS, need, parse_json, pathsafe
from cross_container.ggml_in_hgn import ENTRY, HEADER, MAX_TENSORS, align, xor32

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "native/strata/evidence"
IDENTITY = b"qwen4-35b-a3b-vision"
COUNT = 333
PREFIX = "model.visual."
SOURCE_REPO = "Quat3rnion/Qwen4-35B-A3B-BF16-abliterated"
SOURCE_REV = "ef7fef290f00f6ee7677fd324508a32acf41d4d1"
REFERENCE_URL = (
    "https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht4/resolve/"
    "42183c63351a841bbe1f9af08f08c58b576cd7de/qwen4-35b-a3b-vision.hgn"
)
HEADER_RANGE = (0, 53439)
# SHA-256 of exactly those reference bytes (0-53439); a local --reference file
# must match this pin, so no other header can impersonate the reference layout.
REFERENCE_SHA256 = "0cb826f8dccdca9d2429ff7c316741211fd9526fee3bb0704f9b6621a774e232"
MAX_HEADER = 16 << 20
USER_AGENT = "qwen4-hgn-vision"
EVIDENCE_INDEX = "edited.model.safetensors.index.json"  # tracked evidence naming convention
SOURCE_INDEX = "model.safetensors.index.json"  # ordinary indexed HF directory naming


def tracked_json(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        need(
            stat.S_ISREG(before.st_mode) and 0 < before.st_size <= MAX_HEADER,
            f"invalid tracked JSON file: {path}",
        )
        raw = os.pread(fd, before.st_size + 1, 0)
        need(len(raw) == before.st_size, f"tracked JSON changed during read: {path}")
        need(
            (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            == (os.fstat(fd).st_size, os.fstat(fd).st_mtime_ns, os.fstat(fd).st_ctime_ns),
            f"tracked JSON changed during read: {path}",
        )
    finally:
        os.close(fd)
    return parse_json(raw)


def header_entries(header, member):
    """Validate one shard header object; return ({name: (dtype, shape, lo, hi)}, payload bytes)."""
    need(isinstance(header, dict), f"invalid shard header: {member}")
    meta = header.get("__metadata__", {})
    need(
        isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()),
        f"invalid __metadata__: {member}",
    )
    entries = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        need(
            isinstance(entry, dict) and set(entry) == {"dtype", "shape", "data_offsets"},
            f"invalid tensor entry: {member}:{name}",
        )
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        need(
            isinstance(dtype, str)
            and dtype in WIDTHS
            and isinstance(shape, list)
            and shape
            and all(type(d) is int and d > 0 for d in shape)
            and isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(o) is int for o in offsets),
            f"invalid tensor geometry: {member}:{name}",
        )
        lo, hi = offsets
        need(
            0 <= lo <= hi and hi - lo == math.prod(shape) * WIDTHS[dtype],
            f"payload size mismatch: {member}:{name}",
        )
        entries[name] = (dtype, tuple(shape), lo, hi)
    spans = sorted((start, end) for _, _, start, end in entries.values())
    cursor = 0
    for lo, hi in spans:
        need(lo == cursor, f"shard payload gap or overlap: {member}")
        cursor = hi
    return entries, cursor


@dataclass(frozen=True)
class Tensor:
    name: str  # indexed BF16 key, e.g. model.visual.blocks.0.attn.proj.weight
    hgn: str  # HGN name: the key without its model. prefix
    member: str  # indexed shard member
    shape: tuple  # evidence shape, before patch flattening
    start: int  # payload-relative byte offset
    end: int


@dataclass(frozen=True)
class Inventory:
    origin: dict  # {"repo", "revision"} for tracked evidence, {"path"} for a local source
    tensors: tuple  # sorted by HGN name
    payload_bytes: int
    headers: dict  # member -> shard header object (tracked or live)
    sizes: dict  # member -> pinned shard size, empty when unproven


def _inventory(origin, index, mapping, headers, parsed, sizes):
    """Assemble and validate the vision-tensor inventory from index + shard headers."""
    total = sum(used for _, used in parsed.values())
    count = index.get("metadata", {}).get("total_size")
    need(type(count) in (int, float) and count == total, "index total_size differs")
    tensors = []
    for name in sorted(mapping):
        if not name.startswith(PREFIX):
            continue
        member = mapping[name]
        need(name in parsed[member][0], f"vision tensor absent from shard header: {name}")
        dtype, shape, lo, hi = parsed[member][0][name]
        need(dtype == "BF16", f"vision tensor is not BF16: {name}")
        hgn = name[len("model.") :]
        need(
            hgn.startswith("visual.") and hgn.isascii() and hgn.isprintable() and len(hgn) <= 95,
            f"unsafe HGN vision name: {name}",
        )
        tensors.append(Tensor(name, hgn, member, shape, lo, hi))
    tensors.sort(key=lambda t: t.hgn)
    need(len({t.hgn for t in tensors}) == len(tensors), "duplicate HGN vision name")
    return Inventory(origin, tuple(tensors), sum(t.end - t.start for t in tensors), headers, sizes)


def read_evidence(directory):
    """Verify the tracked evidence geometry of the indexed BF16 vision tower."""
    directory = Path(directory)
    index = tracked_json(directory / EVIDENCE_INDEX)
    hub = tracked_json(directory / "edited.hub.json")
    config = tracked_json(directory / "edited.config.json")
    need(hub.get("id") == SOURCE_REPO and hub.get("sha") == SOURCE_REV, "evidence hub pin mismatch")
    need(
        config.get("model_type") == "qwen4_moe"
        and config.get("architectures") == ["Qwen4MoeForConditionalGeneration"]
        and isinstance(config.get("vision_config"), dict)
        and config["vision_config"].get("model_type") == "qwen4_moe_vision",
        "evidence config is not Qwen4 MoE with vision",
    )
    mapping = index.get("weight_map")
    need(isinstance(mapping, dict) and 0 < len(mapping) <= MAX_TENSORS * 32, "invalid indexed weight map")
    headers, parsed = {}, {}
    for member in sorted(set(mapping.values())):
        need(
            pathsafe(member) and member.endswith(".safetensors") and "/" not in member,
            f"unsafe indexed shard: {member}",
        )
        headers[member] = tracked_json(directory / (member + ".header.json"))
        parsed[member] = header_entries(headers[member], member)
    sizes = {}
    for item in hub.get("siblings", []):
        if (
            isinstance(item, dict)
            and isinstance(item.get("rfilename"), str)
            and item["rfilename"].endswith(".safetensors")
        ):
            size = item.get("size")
            need(type(size) is int and size > 0, f"invalid hub shard size: {item['rfilename']}")
            sizes[item["rfilename"]] = size
    return _inventory({"repo": SOURCE_REPO, "revision": SOURCE_REV}, index, mapping, headers, parsed, sizes)


def read_source(directory):
    """Read the ACTUAL local indexed BF16 source: its own index and live shard
    headers define the geometry. Resharded layouts are accepted; no pinned
    offsets and no original repository identity are assumed."""
    directory = Path(directory)
    index = tracked_json(directory / SOURCE_INDEX)
    mapping = index.get("weight_map")
    need(isinstance(mapping, dict) and 0 < len(mapping) <= MAX_TENSORS * 32, "invalid indexed weight map")
    headers, parsed = {}, {}
    for member in sorted(set(mapping.values())):
        need(
            pathsafe(member) and member.endswith(".safetensors") and "/" not in member,
            f"unsafe indexed shard: {member}",
        )
        fd = os.open(directory / member, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            need(stat.S_ISREG(info.st_mode), f"invalid source shard: {member}")
            framed = os.pread(fd, 8, 0)
            need(len(framed) == 8, f"short shard header frame: {member}")
            (length,) = struct.unpack("<Q", framed)
            need(2 <= length <= MAX_HEADER and 8 + length <= info.st_size, f"invalid shard header: {member}")
            headers[member] = parse_json(os.pread(fd, length, 8))
        finally:
            os.close(fd)
        parsed[member] = header_entries(headers[member], member)
        expected = {name for name, shard in mapping.items() if shard == member}
        need(
            set(headers[member]) - {"__metadata__"} == expected, f"index and shard header disagree: {member}"
        )
    return _inventory({"path": str(directory)}, index, mapping, headers, parsed, {})


def hgn_shape(shape):
    """Map an evidence shape to its HGN shape, flattening trailing Conv dimensions."""
    shape = tuple(shape)
    need(shape and all(d > 0 for d in shape), "invalid evidence shape")
    if len(shape) <= 2:
        return shape
    return (shape[0], math.prod(shape[1:]))


def parse_reference(raw, identity=IDENTITY, count=COUNT):
    """Parse the pinned reference HGN v2 header and entry table."""
    need(len(raw) >= HEADER.size, "truncated reference header")
    magic, version, n, table, base, size, name = HEADER.unpack_from(raw)
    need(magic == b"HGN1" and version == 2, "expected native HGN version 2")
    need(0 < n <= MAX_TENSORS and table == HEADER.size, "invalid HGN header")
    need(n == count and name == identity.ljust(64, b"\0"), "reference identity or tensor count pin mismatch")
    need(base == align(table + n * ENTRY.size) and base < size, "invalid HGN data offset")
    if len(raw) >= base:
        need(not any(raw[table + n * ENTRY.size : base]), "nonzero reference table padding")
    rows, cursor, previous = [], base, ""
    for i in range(n):
        raw_name, store, rank, *fields = ENTRY.unpack_from(raw, table + i * ENTRY.size)
        value = raw_name.rstrip(b"\0")
        need(
            value and len(value) < len(raw_name) and all(32 <= c <= 126 for c in value),
            "invalid HGN tensor name",
        )
        name = value.decode("ascii")
        need(name > previous, "reference table is not strictly name-sorted")
        previous = name
        dims = tuple(fields[:4])
        offset, length, checksum, variant = fields[4:]
        need(
            1 <= rank <= 2 and all(d > 0 for d in dims[:rank]) and not any(dims[rank:]),
            f"invalid HGN tensor shape: {name}",
        )
        need(store == 0 and variant == 0, f"reference tensor is not native BF16: {name}")
        need(offset == cursor and 0 < length <= size - offset, f"invalid HGN extent: {name}")
        rows.append(
            {"name": name, "shape": dims[:rank], "offset": offset, "length": length, "checksum": checksum}
        )
        cursor = align(offset + length)
    need(cursor == size, "invalid HGN trailing extent")
    return rows


def cross_check(inventory, rows):
    """Prove the exact mapping, flattened shapes, and offsets of the plan."""
    by_hgn = {t.hgn: t for t in inventory.tensors}
    need(len(by_hgn) == len(inventory.tensors), "duplicate HGN vision name")
    need({r["name"] for r in rows} == set(by_hgn), "reference and evidence tensor sets differ")
    base = align(HEADER.size + len(rows) * ENTRY.size)
    need(rows[0]["offset"] == base, "reference base differs from the computed layout")
    plan, cursor = [], base
    for row in rows:
        tensor = by_hgn[row["name"]]
        shape = hgn_shape(tensor.shape)
        need(row["shape"] == shape, f"shape differs from patch-flattened evidence: {row['name']}")
        need(row["length"] == 2 * math.prod(shape), f"length differs: {row['name']}")
        need(row["offset"] == cursor, f"offset differs: {row['name']}")
        plan.append({**row, "member": tensor.member, "start": tensor.start})
        cursor = align(row["offset"] + row["length"])
    return plan


class LocalSource:
    """Bounded pread access to a local indexed BF16 directory (fixtures, offline)."""

    def __init__(self, root):
        self.root = Path(root)

    def _stat(self, member):
        info = os.lstat(self.root / member)
        need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, f"invalid source shard: {member}")
        return info

    def shard_size(self, member):
        return self._stat(member).st_size

    def read(self, member, start, length):
        info = self._stat(member)
        need(0 <= start <= start + length <= info.st_size, f"read range outside shard: {member}")
        fd = os.open(self.root / member, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            need(
                (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                == (os.fstat(fd).st_size, os.fstat(fd).st_mtime_ns, os.fstat(fd).st_ctime_ns),
                f"source shard changed before read: {member}",
            )
            raw = os.pread(fd, length, start)
            need(len(raw) == length, f"short read: {member}")
            after = os.fstat(fd)
            need(
                (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                == (after.st_size, after.st_mtime_ns, after.st_ctime_ns),
                f"source shard changed during read: {member}",
            )
        finally:
            os.close(fd)
        return raw


class HttpSource:
    """HTTPS byte-range access to the indexed BF16 shards; never downloads whole."""

    def __init__(self, base):
        self.base = base.rstrip("/")
        self.sizes = {}

    def shard_size(self, member):
        need(member in self.sizes, f"shard size not observed yet: {member}")
        return self.sizes[member]

    def read(self, member, start, length):
        data = bytearray()
        while len(data) < length:
            lo = start + len(data)
            hi = min(start + length, lo + CHUNK) - 1
            data += self._range(member, lo, hi)
        return bytes(data)

    def _range(self, member, lo, hi):
        url = f"{self.base}/{urllib.parse.quote(member, safe='/')}"
        delay = 0.5
        for attempt in range(4):
            request = urllib.request.Request(
                url, headers={"Range": f"bytes={lo}-{hi}", "User-Agent": USER_AGENT}
            )
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    need(response.status == 206, f"HTTP range not honored: {member}")
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+|\*)", response.headers.get("Content-Range", "")
                    )
                    need(
                        match is not None and int(match[1]) == lo and int(match[2]) == hi,
                        f"invalid Content-Range: {member}",
                    )
                    if match[3] != "*":
                        total = int(match[3])
                        need(self.sizes.setdefault(member, total) == total, f"shard size changed: {member}")
                    piece = response.read()
                need(len(piece) == hi - lo + 1, f"short HTTP read: {member}")
                return piece
            except (OSError, urllib.error.HTTPError) as error:
                # Range GETs are idempotent; the CDN emits transient 4xx/5xx under bursts.
                status = getattr(error, "code", None)
                retryable = status in (400, 408, 425, 429) or (status or 500) >= 500
                if attempt == 3 or not retryable:
                    detail = getattr(error, "headers", None)
                    extra = (
                        f" ({detail.get('X-Error-Code')})" if detail and detail.get("X-Error-Code") else ""
                    )
                    raise ValueError(
                        f"HTTP range failed: {member} bytes={lo}-{hi}: {error}{extra}"
                    ) from error
                time.sleep(delay)
                delay *= 4


def check_reference(raw):
    need(
        len(raw) == HEADER_RANGE[1] - HEADER_RANGE[0] + 1
        and hashlib.sha256(raw).hexdigest() == REFERENCE_SHA256,
        "reference file must be the pinned header range bytes 0-53439",
    )


def fetch_reference_header():
    """Fetch reference bytes 0-53439 only; the rest of the file stays remote."""
    lo, hi = HEADER_RANGE
    request = urllib.request.Request(
        REFERENCE_URL, headers={"Range": f"bytes={lo}-{hi}", "User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        need(response.status == 206, "reference header range not honored")
        raw = response.read()
    need(len(raw) == hi - lo + 1, "reference header range returned the wrong length")
    return raw


def build(inventory, source, reference, dest, *, identity=IDENTITY, count=COUNT, reference_label=None):
    """Stream every verified payload into a new HGN v2 file; publish without clobber."""
    rows = parse_reference(reference, identity, count)
    plan = cross_check(inventory, rows)
    dest = Path(os.path.abspath(dest))
    need(not os.path.lexists(dest), "destination already exists")
    if isinstance(source, LocalSource):
        need(not dest.is_relative_to(source.root), "destination cannot be inside the source directory")
    bases = {}
    for member in sorted({row["member"] for row in plan}):
        (length,) = struct.unpack("<Q", source.read(member, 0, 8))
        need(2 <= length <= MAX_HEADER, f"invalid shard header length: {member}")
        live = parse_json(source.read(member, 8, length))
        need(live == inventory.headers[member], f"live shard header differs from tracked evidence: {member}")
        if member in inventory.sizes:
            need(
                source.shard_size(member) == inventory.sizes[member],
                f"shard size differs from the hub pin: {member}",
            )
        bases[member] = 8 + length
    size = align(plan[-1]["offset"] + plan[-1]["length"])
    fd, temporary = tempfile.mkstemp(prefix=".qwen4-hgn-vision-", dir=dest.parent)
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out:

            def put(raw):
                out.write(raw)
                digest.update(raw)

            put(
                HEADER.pack(
                    b"HGN1",
                    2,
                    len(plan),
                    HEADER.size,
                    align(HEADER.size + len(plan) * ENTRY.size),
                    size,
                    identity.ljust(64, b"\0"),
                )
            )
            put(
                b"".join(
                    ENTRY.pack(
                        row["name"].encode("ascii"),
                        0,
                        len(row["shape"]),
                        *row["shape"],
                        *([0] * (4 - len(row["shape"]))),
                        row["offset"],
                        row["length"],
                        row["checksum"],
                        0,
                    )
                    for row in plan
                )
            )
            put(b"\0" * (align(HEADER.size + len(plan) * ENTRY.size) - HEADER.size - len(plan) * ENTRY.size))
            for i, row in enumerate(plan):
                if i % 32 == 0:
                    print(f"qwen4-hgn-vision: tensor {i}/{len(plan)} {row['name']}", file=sys.stderr)
                payload = source.read(row["member"], bases[row["member"]] + row["start"], row["length"])
                need(xor32(payload) == row["checksum"], f"HGN checksum mismatch: {row['name']}")
                put(payload)
                put(b"\0" * (align(row["offset"] + row["length"]) - row["offset"] - row["length"]))
            out.flush()
            os.fsync(out.fileno())
            need(out.tell() == size, "output size mismatch")
        os.link(temporary, dest)  # Atomic create; an existing destination fails the link.
    finally:
        os.unlink(temporary)
    return {
        "format": "native_hgn_v2",
        "identity": identity.decode("ascii"),
        "tensors": len(plan),
        "bytes": size,
        "sha256": digest.hexdigest(),
        "reference": reference_label,
        "source": inventory.origin,
        "checksums_verified": len(plan),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory", help="verify the tracked evidence geometry offline")
    plan_cmd = sub.add_parser("plan", help="cross-check the reference header against evidence")
    plan_cmd.add_argument("--reference", type=Path, help="local reference header bytes")
    write_cmd = sub.add_parser("write", help="stream and verify the HGN v2 file from a local source")
    write_cmd.add_argument("out", type=Path)
    write_cmd.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="local indexed BF16 directory (actual index and shard headers)",
    )
    write_cmd.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="local reference header file: exactly bytes 0-53439 of the pin",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            inventory = read_evidence(EVIDENCE)
            need(len(inventory.tensors) == COUNT, "tracked evidence does not hold the pinned 333 tensors")
            shards = {}
            for tensor in inventory.tensors:
                shards[tensor.member] = shards.get(tensor.member, 0) + 1
            receipt = {
                "format": "evidence-inventory",
                **inventory.origin,
                "tensors": len(inventory.tensors),
                "payload_bytes": inventory.payload_bytes,
                "shards": shards,
            }
        elif args.command == "plan":
            inventory = read_evidence(EVIDENCE)
            need(len(inventory.tensors) == COUNT, "tracked evidence does not hold the pinned 333 tensors")
            raw = args.reference.read_bytes() if args.reference else fetch_reference_header()
            check_reference(raw)
            rows = parse_reference(raw)
            cross_check(inventory, rows)
            receipt = {
                "format": "reference-plan",
                "tensors": len(rows),
                "bytes": rows[-1]["offset"] + rows[-1]["length"],
                "reference_sha256": hashlib.sha256(raw).hexdigest(),
            }
        else:
            # No implicit downloads: both the source and the reference are local.
            raw = args.reference.read_bytes()
            check_reference(raw)
            inventory = read_source(args.source_dir)
            receipt = build(
                inventory, LocalSource(args.source_dir), raw, args.out, reference_label=str(args.reference)
            )
    except (OSError, ValueError, KeyError, struct.error) as error:
        print(f"qwen4-hgn-vision: {error}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
