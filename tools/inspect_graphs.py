"""Inventory ONNX initializers and TensorFlow V2 checkpoint bundles.

Standard library only: the protobuf and LevelDB-table framings are parsed by
hand, so no onnx/tensorflow install and no model code is loaded. Tensor data
is read with bounded pread. External data (ONNX external initializers and TF
sidecar data files) is rejected unless allow_external is set, and when read it
must be a regular file confined under the model directory, reached without
symlinks.
"""

import math
import os
from pathlib import Path
import stat
import struct

try:
    import numpy as np
except ImportError:
    np = None

try:
    from google_crc32c import value as _native_crc32c
except ImportError:
    try:
        from crc32c import crc32c as _native_crc32c
    except ImportError:
        _native_crc32c = None


def need(condition, message):
    if not condition:
        raise ValueError(message)


# --- protobuf subset: chunked varint reading and field walking ----------


class View:
    """Read-only window over a byte range of a file descriptor or buffer."""

    def __init__(self, fd, base, length):
        self.fd = fd
        self.base = base
        self.length = length
        self.pos = 0

    def read(self, count):
        need(0 <= count <= self.length - self.pos, "truncated protobuf")
        data = os.pread(self.fd, count, self.base + self.pos)
        need(len(data) == count, "truncated protobuf")
        self.pos += count
        return data

    def skip(self, count):
        need(0 <= count <= self.length - self.pos, "truncated protobuf")
        self.pos += count

    def subview(self, offset, length):
        """A nested window of the same backing store."""
        return type(self)(self.fd, self.base + offset, length)

    def varint(self):
        start = self.pos
        head = self.read(min(10, self.length - start))
        value = 0
        for index, byte in enumerate(head):
            value |= (byte & 0x7F) << (7 * index)
            if not byte & 0x80:
                self.pos = start + index + 1
                need(value < 1 << 64, "varint overflow")
                return value
        raise ValueError("varint overflow")


def fields(view):
    """Yield (number, wire, payload); payload is int, bytes, or (start, count)."""
    while view.pos < view.length:
        tag = view.varint()
        number, wire = tag >> 3, tag & 7
        need(number > 0 and wire in (0, 1, 2, 5), "bad protobuf tag")
        if wire == 0:
            yield number, wire, view.varint()
        elif wire == 2:
            count = view.varint()
            start = view.pos
            view.skip(count)
            yield number, wire, (start, count)
        elif wire == 1:
            yield number, wire, view.read(8)
        else:
            yield number, wire, view.read(4)


def decode_varints(payload):
    """Decode a sequence of varints from bytes."""
    values, pos = [], 0
    while pos < len(payload):
        value = 0
        for index in range(10):
            need(pos < len(payload), "truncated varint")
            byte = payload[pos]
            pos += 1
            value |= (byte & 0x7F) << (7 * index)
            if not byte & 0x80:
                values.append(value)
                break
        else:
            raise ValueError("varint overflow")
    return values


def decode_varint(data, pos=0):
    """Decode one varint; returns (value, next_pos)."""
    value = 0
    for index in range(10):
        need(pos + index < len(data), "truncated varint")
        byte = data[pos + index]
        value |= (byte & 0x7F) << (7 * index)
        if not byte & 0x80:
            return value, pos + index + 1
    raise ValueError("varint overflow")


_CRC_TABLE = tuple(
    (lambda c: [c := (c >> 1) ^ (0x82F63B78 if c & 1 else 0) for _ in range(8)][-1])(i) for i in range(256)
)


def crc32c(data, crc=0xFFFFFFFF):
    """Raw reflected Castagnoli register extend; invert once at the end.

    TensorFlow's checksums equal the standard CRC-32C convention: the raw
    register chain starting at 0xFFFFFFFF followed by a single final XOR
    with 0xFFFFFFFF. Verified against tensorflow's own old_string_tensors
    fixture checksums.
    """
    if _native_crc32c is not None:
        return (~_native_crc32c(data, crc ^ 0xFFFFFFFF)) & 0xFFFFFFFF
    table = _CRC_TABLE
    for byte in data:
        crc = (crc >> 8) ^ table[(crc ^ byte) & 0xFF]
    return crc


def mask_crc(crc):
    return ((crc >> 15) | ((crc << 17) & 0xFFFFFFFF)) + 0xA282EAD8 & 0xFFFFFFFF


def unmask_crc(masked):
    rot = (masked - 0xA282EAD8) & 0xFFFFFFFF
    return (rot >> 17) | ((rot << 15) & 0xFFFFFFFF)


# --- dtype tables ---------------------------------------------------------

ONNX_NAMES = {
    1: "FLOAT",
    2: "UINT8",
    3: "INT8",
    4: "UINT16",
    5: "INT16",
    6: "INT32",
    7: "INT64",
    8: "STRING",
    9: "BOOL",
    10: "FLOAT16",
    11: "DOUBLE",
    12: "UINT32",
    13: "UINT64",
    14: "COMPLEX64",
    15: "COMPLEX128",
    16: "BFLOAT16",
    17: "FLOAT8E4M3FN",
    18: "FLOAT8E4M3FNUZ",
    19: "FLOAT8E5M2",
    20: "FLOAT8E5M2FNUZ",
    21: "UINT4",
    22: "INT4",
    23: "FLOAT4E2M1",
    24: "FLOAT8E8M0",
    25: "UINT2",
    26: "INT2",
    27: "FLOAT6E2M3",
    28: "FLOAT6E3M2",
}
TF_NAMES = {
    1: "FLOAT",
    2: "DOUBLE",
    3: "INT32",
    4: "UINT8",
    5: "INT16",
    6: "INT8",
    7: "STRING",
    8: "COMPLEX64",
    9: "INT64",
    10: "BOOL",
    11: "QINT8",
    12: "QUINT8",
    13: "QINT32",
    14: "BFLOAT16",
    15: "QINT16",
    16: "QUINT16",
    17: "UINT16",
    18: "COMPLEX128",
    19: "HALF",
    20: "RESOURCE",
    21: "VARIANT",
    22: "UINT32",
    23: "UINT64",
    24: "FLOAT8E5M2",
    25: "FLOAT8E4M3FN",
    26: "FLOAT8E4M3FNUZ",
    27: "FLOAT8E4M3B11FNUZ",
    28: "FLOAT8E5M2FNUZ",
    29: "INT4",
    30: "UINT4",
    31: "INT2",
    32: "UINT2",
    33: "FLOAT4E2M1FN",
    34: "FLOAT8E8M0FNU",
}
BYTES = {
    "FLOAT": 4,
    "DOUBLE": 8,
    "INT32": 4,
    "UINT32": 4,
    "UINT8": 1,
    "INT16": 2,
    "INT8": 1,
    "BOOL": 1,
    "COMPLEX64": 8,
    "INT64": 8,
    "QINT8": 1,
    "QUINT8": 1,
    "QINT32": 4,
    "BFLOAT16": 2,
    "QINT16": 2,
    "QUINT16": 2,
    "UINT16": 2,
    "COMPLEX128": 16,
    "HALF": 2,
    "FLOAT16": 2,
    "UINT64": 8,
    "FLOAT8E4M3FN": 1,
    "FLOAT8E4M3FNUZ": 1,
    "FLOAT8E5M2": 1,
    "FLOAT8E5M2FNUZ": 1,
    "FLOAT8E8M0": 1,
    "FLOAT8E4M3B11FNUZ": 1,
    "FLOAT8E8M0FNU": 1,
}
BITS = {
    "UINT4": 4,
    "INT4": 4,
    "FLOAT4E2M1": 4,
    "FLOAT4E2M1FN": 4,
    "UINT2": 2,
    "INT2": 2,
    "FLOAT6E2M3": 6,
    "FLOAT6E3M2": 6,
}
CODES = {
    "BOOL": "?",
    "INT8": "b",
    "UINT8": "B",
    "INT16": "h",
    "UINT16": "H",
    "INT32": "i",
    "UINT32": "I",
    "INT64": "q",
    "UINT64": "Q",
    "FLOAT16": "e",
    "HALF": "e",
    "FLOAT": "f",
    "DOUBLE": "d",
}
MAX_BYTES = (1 << 63) - 1


def element_bytes(name, count):
    """Storage bytes for count elements of a fixed-layout dtype."""
    if name in BYTES:
        total = count * BYTES[name]
    elif name in BITS:
        total = -(-count * BITS[name] // 8)
    else:
        raise ValueError(f"unsupported dtype {name}")
    need(total <= MAX_BYTES, "tensor size overflow")
    return total


def decode_fixed(name, raw, count):
    """Decode a flat little-endian slice; complex types become {re, im} dicts."""
    if name == "BFLOAT16":
        if np is not None:
            return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4").tolist()
        words = struct.unpack(f"<{count}H", raw)
        return [struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words]
    if name in ("COMPLEX64", "COMPLEX128"):
        code = "f" if name == "COMPLEX64" else "d"
        flat = struct.unpack(f"<{2 * count}{code}", raw)
        return [{"re": flat[2 * i], "im": flat[2 * i + 1]} for i in range(count)]
    need(name in CODES, f"no value decoder for {name}")
    return list(struct.unpack(f"<{count}{CODES[name]}", raw))


# --- bounded file access --------------------------------------------------


def open_regular(path, what):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        need(stat.S_ISREG(os.fstat(fd).st_mode), f"{what}: expected a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


def confined_sidecar(parent, name):
    """Open a regular file under parent via a dir_fd walk without symlinks.

    Every component is opened with O_NOFOLLOW (directories with O_DIRECTORY),
    so a link swapped in between checks cannot redirect the open, and
    O_NONBLOCK keeps FIFOs from hanging the reader.
    """
    parts = name.split("/")
    need(
        all(part and part not in (".", "..") for part in parts),
        "sidecar path must stay inside the model directory",
    )
    opened, fd = [], None
    try:
        opened.append(os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))
        for part in parts[:-1]:
            opened.append(
                os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=opened[-1])
            )
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=opened[-1])
    except OSError as error:
        need(False, f"sidecar open failed: {error}")
    finally:
        for item in opened:
            if item != fd:
                os.close(item)
    need(stat.S_ISREG(os.fstat(fd).st_mode), "sidecar is not a regular file")
    return fd


def memory_view(data):
    """View over an in-memory bytes object (no file descriptor)."""

    class Memory(View):
        def read(self, count):
            need(0 <= count <= self.length - self.pos, "truncated protobuf")
            chunk = data[self.base + self.pos : self.base + self.pos + count]
            need(len(chunk) == count, "truncated protobuf")
            self.pos += count
            return chunk

    return Memory(-1, 0, len(data))


# --- ONNX ---------------------------------------------------------------


def parse_external_entry(view):
    """Parse one StringStringEntryProto from external_data."""
    key = value = None
    for field, _, part in fields(view):
        if isinstance(part, tuple):
            part = view.subview(part[0], part[1]).read(part[1])
        if field == 1:
            key = part.decode("utf-8", "replace")
        elif field == 2:
            value = part.decode("utf-8", "replace")
    need(key, "external data entry without a key")
    return key, value if value is not None else ""


def decimal(text, what):
    need(isinstance(text, str) and text.isdigit() and len(text) <= 19, f"invalid {what}")
    return int(text)


def parse_onnx_tensor(view):
    """Return metadata for one TensorProto; data payloads stay unread."""
    # Repeated scalars arrive packed (one range) or one field per element.
    # Skip non-packed payload bytes directly during inventory so large unpacked
    # tensors never buffer megabytes of float/double/int data in RAM.
    info = {
        "dims": [],
        "dtype": None,
        "name": None,
        "ranges": {},
        "external": None,
        "location": None,
        "repeated": {},
        "loose_bytes": {},
        "string_ranges": [],
        "proto_range": (view.base, view.length),
    }
    while view.pos < view.length:
        tag = view.varint()
        number, wire = tag >> 3, tag & 7
        need(number > 0 and wire in (0, 1, 2, 5), "bad protobuf tag")
        if wire == 0:
            payload = view.varint()
            if number == 1:
                info["dims"].append(payload)
            elif number == 2:
                info["dtype"] = payload
            elif number == 14:
                info["location"] = payload
            elif number in (5, 7, 11):
                info["repeated"][number] = True
        elif wire == 2:
            count = view.varint()
            start = view.pos
            view.skip(count)
            if number == 1:
                info["dims"].extend(decode_varints(view.subview(start, count).read(count)))
                need(len(info["dims"]) <= 1024, "ONNX rank exceeds limit")
            elif number == 8:
                info["name"] = view.subview(start, count).read(count).decode("utf-8", "replace")
            elif number == 13:
                key, value = parse_external_entry(view.subview(start, count))
                need(info["external"] is None or key not in info["external"], "duplicate external data key")
                info["external"] = info["external"] or {}
                info["external"][key] = value
            elif number in (4, 9, 10):
                # raw_data is singular; a split packed field is refused.
                need(number == 9 or number not in info["ranges"], "repeated packed data field")
                info["ranges"][number] = (view.base + start, count)
            elif number == 6:
                info["string_ranges"].append((view.base + start, count))
            elif number in (5, 7, 11):
                info["repeated"][number] = True
        elif wire == 1:
            view.skip(8)
            if number == 10:
                info["loose_bytes"][10] = info["loose_bytes"].get(10, 0) + 8
        else:
            view.skip(4)
            if number == 4:
                info["loose_bytes"][4] = info["loose_bytes"].get(4, 0) + 4
    return info


def _onnx_loose_slice(fd, proto_range, target_number, target_wire, lo_byte, hi_byte):
    """Read only [lo_byte, hi_byte) of a non-packed fixed-width ONNX field."""
    item_size = 4 if target_wire == 5 else 8
    view = View(fd, *proto_range)
    buf = bytearray()
    seen = 0
    while view.pos < view.length and seen < hi_byte:
        tag = view.varint()
        number, wire = tag >> 3, tag & 7
        need(number > 0 and wire in (0, 1, 2, 5), "bad protobuf tag")
        if number == target_number and wire == target_wire:
            if seen >= lo_byte:
                buf.extend(view.read(item_size))
            else:
                view.skip(item_size)
            seen += item_size
        elif wire == 0:
            view.varint()
        elif wire == 2:
            view.skip(view.varint())
        elif wire == 1:
            view.skip(8)
        else:
            view.skip(4)
    return bytes(buf)


def _onnx_repeated_varints(fd, proto_range, target_number):
    """Decode all packed or unpacked varint elements for one ONNX field."""
    view = View(fd, *proto_range)
    values = []
    while view.pos < view.length:
        tag = view.varint()
        number, wire = tag >> 3, tag & 7
        need(number > 0 and wire in (0, 1, 2, 5), "bad protobuf tag")
        if wire == 0:
            payload = view.varint()
            if number == target_number:
                values.append(payload)
        elif wire == 2:
            count = view.varint()
            start = view.pos
            view.skip(count)
            if number == target_number:
                values.extend(decode_varints(view.subview(start, count).read(count)))
        elif wire == 1:
            view.skip(8)
        else:
            view.skip(4)
    return values


def onnx_strings(fd, info):
    need(info["string_ranges"], "STRING initializer without string_data")
    out = []
    for start, length in info["string_ranges"]:
        out.append(View(fd, start, length).read(length).decode("utf-8", "replace"))
    return out


def onnx_values(fd, parent, info, dtype, numel, start, count, allow_external):
    need(dtype == "STRING" or dtype in BYTES, f"no value decoder for {dtype}")
    if info["external"] is not None or info["location"] == 1:
        need(allow_external, "external data not permitted")
        need(dtype != "STRING", "external STRING initializer")
        location = (info["external"] or {}).get("location")
        need(location, "external data without location")
        side_fd = confined_sidecar(parent, location)
        try:
            size = os.fstat(side_fd).st_size
            offset = decimal(info["external"].get("offset", "0"), "offset")
            length = info["external"].get("length")
            if length is not None:
                need(
                    decimal(length, "length") == element_bytes(dtype, numel),
                    "external length disagrees with shape",
                )
            need(offset + element_bytes(dtype, numel) <= size, "external data truncated")
            raw = os.pread(side_fd, count * BYTES[dtype], offset + start * BYTES[dtype])
            need(len(raw) == count * BYTES[dtype], "external data truncated")
        finally:
            os.close(side_fd)
        return decode_fixed(dtype, raw, count)
    width = BYTES[dtype]
    if 9 in info["ranges"]:
        payload = info["ranges"][9]
        need(payload[1] == numel * width, "raw_data length disagrees with shape")
        view = View(fd, payload[0] + start * width, count * width)
        return decode_fixed(dtype, view.read(count * width), count)
    for number, wire, kinds, field in (
        (4, 5, ("FLOAT", "COMPLEX64"), "float_data"),
        (10, 1, ("DOUBLE", "COMPLEX128"), "double_data"),
    ):
        packed, loose_size = info["ranges"].get(number), info["loose_bytes"].get(number)
        if dtype not in kinds or (packed is None and loose_size is None):
            continue
        need(packed is None or loose_size is None, f"mixed {field} encodings")
        size = packed[1] if loose_size is None else loose_size
        need(size == numel * width, f"{field} length disagrees with shape")
        if loose_size is not None:
            raw = _onnx_loose_slice(
                fd, info["proto_range"], number, wire, start * width, (start + count) * width
            )
            return decode_fixed(dtype, raw, count)
        view = View(fd, packed[0] + start * width, count * width)
        return decode_fixed(dtype, view.read(count * width), count)
    for number, kinds, field in (
        (5, ("INT32", "INT16", "INT8", "UINT16", "UINT8", "BOOL", "FLOAT16", "BFLOAT16"), "int32_data"),
        (7, ("INT64",), "int64_data"),
        (11, ("UINT32", "UINT64"), "uint64_data"),
    ):
        if not info["repeated"].get(number):
            continue
        need(dtype in kinds, f"{field} cannot hold {dtype}")
        values = _onnx_repeated_varints(fd, info["proto_range"], number)
        need(len(values) == numel, f"{field} length disagrees with shape")
        window = values[start : start + count]
        if dtype == "BOOL":
            return [bool(value) for value in window]
        if number == 11:
            return window
        # Negative integers are sign-extended to 64 bits, and half floats are
        # bit patterns, so keep the element's own width and reinterpret it.
        mask = (1 << (8 * width)) - 1
        raw = b"".join((value & mask).to_bytes(width, "little") for value in window)
        return decode_fixed(dtype, raw, count)
    raise ValueError(f"initializer carries no data to decode as {dtype}")


def onnx_row(fd, parent, info, tensor, start, count, allow_external):
    dtype = ONNX_NAMES.get(info["dtype"])
    need(dtype is not None, "ONNX initializer has an unknown data_type")
    name = info["name"]
    need(name, "ONNX initializer without a name")
    dims = info["dims"]
    need(all(dim >= 0 for dim in dims), "negative ONNX dimension")
    numel = math.prod(dims)
    if dtype == "STRING":
        size = sum(length for _, length in info["string_ranges"])
        need(size <= MAX_BYTES, "tensor size overflow")
        if tensor is not None and name == tensor:
            need(count >= 1, "count must be at least one")
            strings = onnx_strings(fd, info)
            need(start + count <= len(strings), "slice exceeds tensor")
            return {
                "name": name,
                "dtype": dtype,
                "shape": list(dims),
                "bytes": size,
                "values": strings[start : start + count],
            }
        return {"name": name, "dtype": dtype, "shape": list(dims), "bytes": size}
    size = element_bytes(dtype, numel)
    raw = info["ranges"].get(9)
    need(raw is None or raw[1] == size, "raw_data length disagrees with shape")
    if tensor is not None and name == tensor:
        need(count >= 1, "count must be at least one")
        need(start + count <= numel, "slice exceeds tensor")
        return {
            "name": name,
            "dtype": dtype,
            "shape": list(dims),
            "bytes": size,
            "values": onnx_values(fd, parent, info, dtype, numel, start, count, allow_external),
        }
    return {"name": name, "dtype": dtype, "shape": list(dims), "bytes": size}


def onnx_rows(fd, parent, tensor, start, count, allow_external):
    size = os.fstat(fd).st_size
    model = View(fd, 0, size)
    graphs = [payload for number, wire, payload in fields(model) if number == 7 and wire == 2]
    need(len(graphs) == 1, "expected exactly one graph")
    rows = []
    for graph_range in graphs:
        graph = View(fd, graph_range[0], graph_range[1])
        for number, wire, payload in fields(graph):
            if wire != 2 or number not in (5, 15):
                continue
            if number == 5:
                sources = [graph.subview(payload[0], payload[1])]
            else:
                sparse = graph.subview(payload[0], payload[1])
                values = [
                    part for field, field_wire, part in fields(sparse) if field == 1 and field_wire == 2
                ]
                need(len(values) == 1, "sparse initializer without values")
                sources = [sparse.subview(part[0], part[1]) for part in values]
            for source in sources:
                info = parse_onnx_tensor(source)
                rows.append(onnx_row(fd, parent, info, tensor, start, count, allow_external))
    need(tensor is None or any(row["name"] == tensor for row in rows), "unknown tensor")
    return rows


# --- TensorFlow V2 bundle (LevelDB table of BundleEntryProto) -----------

TABLE_MAGIC = 0xDB4775248B80FB57


def read_block(fd, offset, size):
    raw = os.pread(fd, size + 5, offset)
    need(len(raw) == size + 5, "truncated table block")
    need(raw[size] == 0, "compressed table block unsupported")
    return raw[:size]


def block_pairs(block):
    """Iterate prefix-compressed table entries as (key, value) byte pairs."""
    size = len(block)
    num_restarts = struct.unpack_from("<I", block, size - 4)[0]
    restarts_at = size - 4 - 4 * num_restarts
    pos, last = 0, b""
    while pos < restarts_at:
        lengths = []
        for _ in range(3):
            value, pos = decode_varint(block, pos)
            need(value < 1 << 32, "varint overflow")
            lengths.append(value)
        shared, non_shared, value_length = lengths
        need(shared <= len(last), "block key prefix overflow")
        need(pos + non_shared + value_length <= restarts_at, "truncated block entry")
        key = last[:shared] + bytes(block[pos : pos + non_shared])
        pos += non_shared
        value = bytes(block[pos : pos + value_length])
        pos += value_length
        last = key
        yield key, value


def table_entries(fd):
    """Yield (key, value) bytes of every entry in a LevelDB-style table."""
    size = os.fstat(fd).st_size
    need(size >= 48, "table file too short")
    footer = os.pread(fd, 48, size - 48)
    need(
        int.from_bytes(footer[40:44], "little") == TABLE_MAGIC & 0xFFFFFFFF
        and int.from_bytes(footer[44:48], "little") == TABLE_MAGIC >> 32,
        "not a tensor bundle index (bad magic)",
    )
    pos = 0
    for _ in range(2):  # metaindex handle: not needed for inspection
        _, pos = decode_varint(footer, pos)
    index_offset, pos = decode_varint(footer, pos)
    index_size, pos = decode_varint(footer, pos)
    need(index_offset + index_size + 5 <= size, "index handle past end of file")
    for _, value in block_pairs(read_block(fd, index_offset, index_size)):
        offset, pos = decode_varint(value)
        block_size, pos = decode_varint(value, pos)
        need(offset + block_size + 5 <= size, "data handle past end of file")
        yield from block_pairs(read_block(fd, offset, block_size))


def parse_tf_shape(view):
    dims = []
    for number, wire, payload in fields(view):
        if number == 3 and wire == 0:
            raise ValueError("unknown tensor rank")
        if number == 2 and wire == 2:
            size = None
            for field, _, part in fields(view.subview(payload[0], payload[1])):
                if field == 1 and isinstance(part, int):
                    size = part
            need(size is not None and size >= 0, "invalid tensor dimension")
            dims.append(size)
    return dims


def parse_tf_entry(view):
    info = {"dtype": None, "dims": [], "shard": 0, "offset": 0, "size": 0, "slices": False}
    for number, wire, payload in fields(view):
        if number == 1 and wire == 0:
            info["dtype"] = payload
        elif number == 2 and wire == 2:
            info["dims"] = parse_tf_shape(view.subview(payload[0], payload[1]))
        elif number == 3 and wire == 0:
            info["shard"] = payload
        elif number == 4 and wire == 0:
            info["offset"] = payload
        elif number == 5 and wire == 0:
            info["size"] = payload
        elif number == 7 and wire == 2:
            info["slices"] = True
    return info


def tf_string_values(side_fd, info, numel, start, count):
    """Decode slice of a TensorFlow V2 string tensor.

    On-disk layout (tensor_bundle.cc WriteStringTensor): varint64 lengths,
    a 4-byte masked CRC32C over the lengths (as fixed-width integers), then
    the concatenated string bytes. Nothing is allocated from the untrusted
    entry size before the bounds below pass.
    """
    size, offset = info["size"], info["offset"]
    if numel == 0:
        need(size == 0, "empty string tensor with nonempty entry")
        return []
    need(size >= 4 and numel <= size - 4, "string element count exceeds bundle entry size")
    end = offset + size
    pos, lengths, length_packed = offset, [], bytearray()
    while len(lengths) < numel:
        chunk = os.pread(side_fd, min(10, end - pos), pos)
        value, nxt = decode_varint(chunk)
        pos += nxt
        lengths.append(value)
        widths = "<I" if value <= 0xFFFFFFFF else "<Q"
        length_packed.extend(struct.pack(widths, value))
    crc = crc32c(length_packed)
    length_bytes = pos - offset
    need(
        length_bytes <= size and size - length_bytes >= 4,
        "string lengths and checksum exceed bundle entry size",
    )
    raw = os.pread(side_fd, 4, pos)
    need(len(raw) == 4, "truncated length checksum")
    pos += 4
    need(unmask_crc(struct.unpack("<I", raw)[0]) == (crc ^ 0xFFFFFFFF), "string length checksum mismatch")
    crc = 0xFFFFFFFF  # entry-level checksums are not verified; keep the chain warm
    remaining, starts = end - pos, []
    for value in lengths:
        need(value <= remaining, "string data exceeds remaining bundle entry bytes")
        remaining -= value
        starts.append(pos)
        pos += value
    out = []
    for index in range(start, start + count):
        raw = os.pread(side_fd, lengths[index], starts[index])
        need(len(raw) == lengths[index], "truncated string data")
        out.append(raw.decode("utf-8", "replace"))
    return out


def tf_rows(fd, parent, path, tensor, start, count, allow_external):
    entries = list(table_entries(fd))
    need(entries and entries[0][0] == b"", "bundle index without a header entry")
    num_shards = None
    for number, wire, payload in fields(memory_view(entries[0][1])):
        if number == 1 and wire == 0:
            num_shards = payload
        elif number == 2 and wire == 0:
            need(payload == 0, "big-endian bundle unsupported")
    need(num_shards is not None and num_shards >= 1, "invalid shard count")
    rows = []
    for key, value in entries[1:]:
        info = parse_tf_entry(memory_view(value))
        dtype = TF_NAMES.get(info["dtype"])
        need(dtype is not None and dtype not in ("RESOURCE", "VARIANT"), "unsupported bundle dtype")
        name = key.decode("utf-8", "replace")
        numel = math.prod(info["dims"])
        if info["slices"]:
            need(dtype != "STRING", "partitioned STRING tensor unsupported")
            rows.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": list(info["dims"]),
                    "bytes": element_bytes(dtype, numel),
                }
            )
            if tensor is not None and name == tensor:
                need(count >= 1, "count must be at least one")
                raise ValueError("partitioned tensor values are not supported")
            continue
        if dtype == "STRING":
            size = info["size"]
            need(
                (numel == 0 and size == 0) or (size >= 4 and numel <= size - 4),
                "string entry size invalid for shape",
            )
        else:
            size = element_bytes(dtype, numel)
            need(info["size"] == size, "bundle entry size disagrees with shape")
        row = {"name": name, "dtype": dtype, "shape": list(info["dims"]), "bytes": size}
        rows.append(row)
        if tensor is not None and name == tensor:
            need(count >= 1, "count must be at least one")
            need(allow_external, "tensor bundle sidecar data not permitted")
            need(info["shard"] < num_shards, "shard outside the bundle")
            data_name = f"{path.with_suffix('').name}.data-{info['shard']:05d}-of-{num_shards:05d}"
            side_fd = confined_sidecar(parent, data_name)
            try:
                if dtype == "STRING":
                    need(start + count <= numel, "slice exceeds tensor")
                    row["values"] = tf_string_values(side_fd, info, numel, start, count)
                else:
                    need(start + count <= numel, "slice exceeds tensor")
                    width = BYTES[dtype]
                    need(info["offset"] + info["size"] <= os.fstat(side_fd).st_size, "tensor data truncated")
                    raw = os.pread(side_fd, count * width, info["offset"] + start * width)
                    need(len(raw) == count * width, "tensor data truncated")
                    row["values"] = decode_fixed(dtype, raw, count)
            finally:
                os.close(side_fd)
    need(tensor is None or any(row["name"] == tensor for row in rows), "unknown tensor")
    return rows


def inspect_weights(path, *, tensor=None, start=0, count=0, allow_external=False):
    """Inventory weights in an ONNX model or TensorFlow V2 bundle index."""
    path = Path(path)
    need(
        isinstance(start, int) and start >= 0 and isinstance(count, int) and count >= 0,
        "invalid slice bounds",
    )
    suffix = path.suffix.lower()
    if suffix == ".onnx":
        fd = open_regular(path, "ONNX model")
        try:
            return onnx_rows(fd, path.parent, tensor, start, count, allow_external)
        finally:
            os.close(fd)
    if suffix == ".index":
        fd = open_regular(path, "tensor bundle index")
        try:
            return tf_rows(fd, path.parent, path, tensor, start, count, allow_external)
        finally:
            os.close(fd)
    raise ValueError("unsupported weight container")
