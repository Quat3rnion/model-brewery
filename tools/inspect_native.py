"""Streaming inventory and bounded value reads for GGUF and HGN containers.

Stdlib + numpy only: no whole-file mmap, no gguf-py dependency, and no
offline edit-tool limits (file size, tensor count, rank or element count).
The container preamble and tensor table are streamed with bounded reads;
value slices read only the requested bytes and reject encodings without a
decoder instead of guessing. Inventory entries are {name, dtype, shape,
bytes}; a named tensor request also attaches a flat row-major ``values``
slice.
"""

import math
import os
from pathlib import Path
import stat
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_container.ggml_in_hgn import GGML_STORE, HEADER, ENTRY, KV_WIDTHS, METADATA_STORE, TYPES, align  # noqa: E402
import weight_hgn  # noqa: E402

MAX_STRING = 1 << 20
MAX_COUNT = 1 << 20
MAX_ARRAY = 1 << 24
MAX_VALUES = 1 << 20
BF16 = 30

# ggml type number -> name. Quantized layouts and names are the pinned
# cross_container table (llama.cpp 184f653); the plain scalar integer/float
# types the offline table omits are added with their fixed widths.
NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
}
# ggml type -> (elements per block, bytes per block); block_size == 1 types
# store whole elements.
LAYOUT = {kind: pair[:2] for kind, pair in TYPES.items()}
LAYOUT.update({24: (1, 1), 25: (1, 2), 26: (1, 4), 28: (1, 8)})
# Fixed-width types with an exact numpy decoder. Quantized and other blocked
# encodings have no decoder here and are rejected on value request.
DECODE = {0: "<f4", 1: "<f2", 24: "i1", 25: "<i2", 26: "<i4", 27: "<i8", 28: "<f8"}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


class Stream:
    """Bounded positional reader over a regular file descriptor (pread)."""

    def __init__(self, fd, size):
        self.fd, self.size, self.pos = fd, size, 0

    def read(self, count):
        need(0 <= count <= self.size - self.pos, "truncated container")
        raw = os.pread(self.fd, count, self.pos)
        need(len(raw) == count, "truncated container")
        self.pos += count
        return raw

    def skip(self, count):
        need(0 <= count <= self.size - self.pos, "truncated container")
        self.pos += count

    def string(self):
        (length,) = struct.unpack("<Q", self.read(8))
        need(length <= MAX_STRING, "container string exceeds bound")
        return bytes(self.read(length)).decode("utf-8")


def _gguf(stream, file_size):
    version, count, fields = struct.unpack("<IQQ", stream.read(20))
    need(version == 3, "expected little-endian GGUF v3")
    need(count <= MAX_COUNT and fields <= MAX_COUNT, "invalid GGUF counts")
    alignment = 32
    for _ in range(fields):
        key = stream.string()
        (kind,) = struct.unpack("<I", stream.read(4))
        if key == "general.alignment":
            need(kind == 4, "invalid GGUF alignment type")
            (alignment,) = struct.unpack("<I", stream.read(4))
            need(0 < alignment <= 4096 and not alignment & (alignment - 1), "invalid GGUF alignment")
        elif kind == 8:
            stream.string()
        elif kind == 9:
            subtype, elements = struct.unpack("<IQ", stream.read(12))
            need(elements <= MAX_ARRAY, "GGUF array exceeds bound")
            if subtype == 8:
                for _ in range(elements):
                    stream.string()
            else:
                need(subtype in KV_WIDTHS, "unsupported GGUF array subtype")
                stream.skip(elements * KV_WIDTHS[subtype])
        else:
            need(kind in KV_WIDTHS, "unknown GGUF metadata type")
            stream.skip(KV_WIDTHS[kind])
    records, names = [], set()
    for _ in range(count):
        name = stream.string()
        need(name and name not in names, "empty or duplicate GGUF tensor name")
        names.add(name)
        (rank,) = struct.unpack("<I", stream.read(4))
        need(rank <= 32, "GGUF tensor rank exceeds shape bound")
        dims = struct.unpack("<" + "Q" * rank, stream.read(8 * rank)) if rank else ()
        kind, offset = struct.unpack("<IQ", stream.read(12))
        records.append((name, dims, kind, offset))
    base = align(stream.pos, alignment)
    rows, entries = [], []
    for name, dims, kind, offset in records:
        need(offset % alignment == 0, "unaligned GGUF tensor")
        start = base + offset
        elements = math.prod(dims)
        row = {
            "name": name,
            "dtype": NAMES.get(kind, f"ggml-type-{kind}"),
            "shape": list(reversed(dims)),
            "bytes": None,
        }
        if kind in LAYOUT:
            block, width = LAYOUT[kind]
            need(not dims or dims[0] % block == 0, "invalid GGML block shape")
            need(elements % block == 0, "invalid GGML block shape")
            row["bytes"] = elements // block * width
            need(start + row["bytes"] <= file_size, "GGUF tensor extent exceeds file")
        rows.append(row)
        entries.append((row, kind, start, elements, row["bytes"]))
    # Unknown encodings have no byte layout; bound them by the next tensor.
    order = sorted(entries, key=lambda item: item[2])
    for position, item in enumerate(order):
        row = item[0]
        if row["bytes"] is None:
            end = order[position + 1][2] if position + 1 < len(order) else file_size
            row["bytes"] = max(0, end - item[2])
    return rows, entries


def _hgn(stream, file_size):
    version, count, table, base, size, identity = struct.unpack("<IQQQQ64s", stream.read(100))
    need(
        size == file_size and table == HEADER.size and base == align(table + count * ENTRY.size),
        "invalid HGN header",
    )
    need(0 < count <= MAX_COUNT, "invalid HGN tensor count")
    entries = []
    for index in range(count):
        raw, store, rank, *fields = ENTRY.unpack(stream.read(ENTRY.size))
        name = bytes(raw).rstrip(b"\0").decode("ascii", "replace")
        need(name and all(32 <= ord(c) <= 126 for c in name), "invalid HGN tensor name")
        dims = tuple(fields[:4])
        offset, length = fields[4:6]
        need(
            1 <= rank <= 4 and all(x > 0 for x in dims[:rank]) and not any(dims[rank:]),
            "invalid HGN tensor shape",
        )
        entries.append((name, store, rank, dims[:rank], offset, length, fields[7]))
    # Streaming extent walk: payloads are skipped, only alignment padding is read.
    need(not any(stream.read(base - stream.pos)), "nonzero HGN table padding")
    end = base
    for index, (name, store, rank, dims, offset, length, variant) in enumerate(entries):
        need(offset == end and 0 < length <= file_size - offset, "invalid HGN payload extent")
        stream.skip(length)
        if index + 1 < len(entries):
            following = entries[index + 1][4]
            need(following == align(offset + length), "invalid HGN padding extent")
            need(not any(stream.read(following - stream.pos)), "nonzero HGN alignment padding")
            end = following
        else:
            # The final payload may end at EOF or at its alignment boundary.
            need(file_size in (offset + length, align(offset + length)), "invalid HGN trailing extent")
            need(not any(stream.read(file_size - stream.pos)), "nonzero HGN trailing padding")
    rows, payloads, names = [], [], set()
    if version == 3:
        for name, store, rank, dims, offset, length, variant in entries:
            if store == METADATA_STORE:
                continue  # container metadata tensor, not a model tensor
            need(store == GGML_STORE and name not in names, "unsupported HGN store or name")
            names.add(name)
            rows.append(
                {
                    "name": name,
                    "dtype": NAMES.get(variant, f"ggml-type-{variant}"),
                    "shape": list(dims),
                    "bytes": length,
                }
            )
            payloads.append((rows[-1], variant, offset, math.prod(dims), length))
    elif version == 2:
        for name, store, rank, dims, offset, length, variant in entries:
            key = (store, variant)
            if key in weight_hgn.FLOATS:
                dtype, kind = weight_hgn.FLOATS[key][0], weight_hgn.FLOATS[key][1]
            elif key == (4, 0):
                dtype, kind = "I64", 27
            elif key in weight_hgn.PACKED:
                dtype, kind = weight_hgn.PACKED[key], None
            else:
                dtype, kind = f"hgn-store-{store}-variant-{variant}", None
            need(name not in names, "duplicate HGN tensor")
            names.add(name)
            rows.append({"name": name, "dtype": dtype, "shape": list(dims), "bytes": length})
            payloads.append((rows[-1], kind, offset, math.prod(dims), length))
    else:
        raise ValueError(f"unsupported HGN version {version}")
    return rows, payloads


def _values(fd, start, kind, dtype, elements, length, begin, count):
    need(type(begin) is int and begin >= 0 and type(count) is int and count >= 0, "invalid value slice")
    need(begin + count <= elements, "slice exceeds tensor")
    need(count <= MAX_VALUES, "value slice exceeds bound")
    if count == 0:
        return []
    if kind == BF16:
        width = 2
    else:
        need(kind in DECODE, f"no value decoder for {dtype}")
        width = np.dtype(DECODE[kind]).itemsize
    # A stored extent that disagrees with the shape would read into a
    # neighbouring tensor; refuse instead of crossing the boundary.
    need(length == elements * width, f"{dtype} extent does not match its shape")
    if kind == BF16:
        raw = os.pread(fd, count * 2, start + begin * 2)
        need(len(raw) == count * 2, "truncated tensor payload")
        shifted = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return shifted.view(np.float32).tolist()
    raw = os.pread(fd, count * width, start + begin * width)
    need(len(raw) == count * width, "truncated tensor payload")
    return np.frombuffer(raw, dtype=DECODE[kind]).tolist()


def inspect_weights(path: Path, *, tensor: str | None = None, start: int = 0, count: int = 0) -> list[dict]:
    """Inventory a GGUF or HGN file; optionally attach one tensor's value slice."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        meta = os.fstat(fd)
        need(stat.S_ISREG(meta.st_mode) and meta.st_size > 0, "expected a non-empty regular file")
        stream = Stream(fd, meta.st_size)
        magic = stream.read(4)
        if magic == b"GGUF":
            rows, entries = _gguf(stream, meta.st_size)
        else:
            need(magic == b"HGN1", "unsupported weight container")
            rows, entries = _hgn(stream, meta.st_size)
        if tensor is not None:
            matches = [item for item in entries if item[0]["name"] == tensor]
            need(len(matches) == 1, f"unknown tensor: {tensor}")
            _, kind, offset, elements, length = matches[0]
            for row in rows:
                if row["name"] == tensor:
                    row["values"] = _values(fd, offset, kind, row["dtype"], elements, length, start, count)
        return rows
    finally:
        os.close(fd)
