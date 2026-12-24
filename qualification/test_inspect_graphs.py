"""Contract regressions for the ONNX/TensorFlow graph inventory reader.

Fixtures are hand-built protobuf and LevelDB-table bytes, not working models;
they pin the inventory schema, value slices, external-data confinement, and
the allow_external gate without installing onnx or tensorflow.
"""

import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inspect_graphs


def varint(value):
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def tag(number, wire):
    return varint(number << 3 | wire)


def length_delimited(number, payload):
    return tag(number, 2) + varint(len(payload)) + payload


def varint_field(number, value):
    return tag(number, 0) + varint(value)


def onnx_tensor(name, dtype, dims, *, raw=None, strings=None, int64s=None,
                float32s=None, external=None, data_location=None):
    parts = [varint_field(1, dim) for dim in dims]
    parts.append(varint_field(2, dtype))
    if raw is not None:
        parts.append(length_delimited(9, raw))
    if float32s is not None:
        parts.append(length_delimited(4, b"".join(struct.pack("<f", v) for v in float32s)))
    if int64s is not None:
        parts.append(b"".join(varint_field(7, v) for v in int64s))
    if strings is not None:
        parts.append(b"".join(length_delimited(6, s) for s in strings))
    parts.append(length_delimited(8, name.encode()))
    if external is not None:
        location, offset, length = external
        parts.append(length_delimited(13, length_delimited(1, b"location")
                                      + length_delimited(2, location.encode())))
        if offset is not None:
            parts.append(length_delimited(13, length_delimited(1, b"offset")
                                          + length_delimited(2, offset.encode())))
        if length is not None:
            parts.append(length_delimited(13, length_delimited(1, b"length")
                                          + length_delimited(2, str(length).encode())))
    if data_location is not None:
        parts.append(varint_field(14, data_location))
    return b"".join(parts)


def onnx_model(initializers, *, node_junk=True):
    graph = b""
    if node_junk:
        # A node carrying an attribute with a nested tensor-like payload; the
        # reader must skip it without interpreting model code.
        attribute = length_delimited(1, b"act") + length_delimited(5, onnx_tensor(
            "fake", 1, [1], raw=b"\0\0\x80?"))
        graph += length_delimited(1, length_delimited(4, b"Relu") + attribute)
    for initializer in initializers:
        graph += length_delimited(5, initializer)
    model = varint_field(1, 10) + length_delimited(7, graph)
    return model


def table_block(entries, restart_interval=16):
    buf, restarts, last, counter = bytearray(), [0], b"", 0
    for key, value in entries:
        shared = 0
        if counter < restart_interval:
            while shared < min(len(last), len(key)) and last[shared] == key[shared]:
                shared += 1
        else:
            restarts.append(len(buf))
            counter = 0
        delta = key[shared:]
        buf += varint(shared) + varint(len(delta)) + varint(len(value)) + delta + value
        last, counter = key, counter + 1
    for offset in restarts:
        buf += struct.pack("<I", offset)
    buf += struct.pack("<I", len(restarts))
    return bytes(buf)


def write_table(path, entries):
    """Lay entries out as one data block plus index block plus footer."""
    block = table_block(entries)
    index = table_block([(max(key for key, _ in entries), varint(0) + varint(len(block)))])
    index_offset = len(block) + 5
    footer = varint(index_offset) + varint(len(index)) + varint(index_offset) + varint(len(index))
    footer += b"\0" * (40 - len(footer))
    magic = 0xDB4775248B80FB57
    footer += struct.pack("<II", magic & 0xFFFFFFFF, magic >> 32)
    path.write_bytes(block + b"\0" + struct.pack("<I", 0)
                     + index + b"\0" + struct.pack("<I", 0) + footer)


def tf_shape(dims):
    return b"".join(length_delimited(2, varint_field(1, dim)) for dim in dims)


def tf_entry(dtype, dims, shard, offset, size, slices=()):
    parts = [varint_field(1, dtype), length_delimited(2, tf_shape(dims)),
             varint_field(3, shard), varint_field(4, offset), varint_field(5, size),
             tag(6, 5) + struct.pack("<I", 0)]
    for slice_bytes in slices:
        parts.append(length_delimited(7, slice_bytes))
    return b"".join(parts)


def tf_header(num_shards=1):
    return varint_field(1, num_shards) + varint_field(2, 0) + \
        length_delimited(3, varint_field(1, 2))


_CRC_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ (0x82F63B78 if _c & 1 else 0)
    _CRC_TABLE.append(_c)


def tf_crc32c(data, crc=0):
    for byte in data:
        crc = (crc >> 8) ^ _CRC_TABLE[(crc ^ byte) & 0xFF]
    return crc


def tf_mask_crc(crc):
    return ((crc >> 15) | ((crc << 17) & 0xFFFFFFFF)) + 0xA282EAD8 & 0xFFFFFFFF


def tf_string_payload(strings):
    """TensorFlow V2 string encoding: varint lengths, masked length CRC, bytes."""
    lengths = b"".join(varint(len(entry)) for entry in strings)
    crc = 0xFFFFFFFF
    for entry in strings:
        width = "<I" if len(entry) <= 0xFFFFFFFF else "<Q"
        for byte in struct.pack(width, len(entry)):
            crc = (crc >> 8) ^ _CRC_TABLE[(crc ^ byte) & 0xFF]
    length_crc = tf_mask_crc(crc ^ 0xFFFFFFFF)
    return lengths + struct.pack("<I", length_crc) + b"".join(strings)


class GraphInspection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="inspect-graphs-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def inventory(self, path, **kwargs):
        return inspect_graphs.inspect_weights(path, **kwargs)

    # -- ONNX -------------------------------------------------------------

    def test_onnx_inventory_lists_initializers_and_decodes_values(self):
        external = self.root / "weights.ext"
        external.write_bytes(b"\0" * 8 + struct.pack("<fff", 1.5, -2.25, 3.0))
        model = onnx_model([
            onnx_tensor("conv/kernel", 1, [2, 2], raw=struct.pack("<4f", 1, 2, 3, 4)),
            onnx_tensor("scale/half", 10, [3], raw=struct.pack("<3e", 1.0, 0.5, -0.25)),
            onnx_tensor("counters", 7, [2], int64s=[2**62, -7]),
            onnx_tensor("flags", 9, [2], raw=b"\x01\x00"),
            onnx_tensor("labels", 8, [2], strings=[b"ab", b"\xc3\xa9"]),
            onnx_tensor("tail", 1, [3], external=("weights.ext", "8", "12")),
        ])
        path = self.root / "model.onnx"
        path.write_bytes(model)
        rows = self.inventory(path)
        self.assertEqual([row["name"] for row in rows],
                         ["conv/kernel", "scale/half", "counters", "flags", "labels", "tail"])
        self.assertEqual([row["dtype"] for row in rows],
                         ["FLOAT", "FLOAT16", "INT64", "BOOL", "STRING", "FLOAT"])
        self.assertEqual([row["shape"] for row in rows],
                         [[2, 2], [3], [2], [2], [2], [3]])
        self.assertEqual([row["bytes"] for row in rows], [16, 6, 16, 2, 4, 12])
        self.assertNotIn("values", rows[0])
        half = self.inventory(path, tensor="scale/half", start=1, count=2)[1]
        self.assertEqual(half["values"], [0.5, -0.25])
        counters = self.inventory(path, tensor="counters", start=0, count=2)[2]
        self.assertEqual(counters["values"], [2**62, -7])
        flags = self.inventory(path, tensor="flags", start=1, count=1)[3]
        self.assertEqual(flags["values"], [False])
        labels = self.inventory(path, tensor="labels", start=0, count=2)[4]
        self.assertEqual(labels["values"], ["ab", "é"])
        tail = self.inventory(path, tensor="tail", start=1, count=2,
                              allow_external=True)[5]
        self.assertEqual(tail["values"], [-2.25, 3.0])

    def test_onnx_external_data_needs_permission_and_stays_confined(self):
        outside = self.root.parent / (self.root.name + "-outside.ext")
        outside.write_bytes(struct.pack("<f", 9.0))
        self.addCleanup(outside.unlink)
        inside = self.root / "weights.ext"
        inside.write_bytes(struct.pack("<f", 4.0))
        model = onnx_model([onnx_tensor("w", 1, [1], external=("weights.ext", "0", "4"))])
        path = self.root / "model.onnx"
        path.write_bytes(model)
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="w", start=0, count=1)
        self.assertEqual(
            self.inventory(path, tensor="w", start=0, count=1, allow_external=True)[0]["values"],
            [4.0])
        path.write_bytes(onnx_model([onnx_tensor("w", 1, [1],
                                                  external=("../" + outside.name, "0", "4"))]))
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="w", start=0, count=1, allow_external=True)
        link = self.root / "link.ext"
        link.symlink_to(inside)
        path.write_bytes(onnx_model([onnx_tensor("w", 1, [1], external=("link.ext", "0", "4"))]))
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="w", start=0, count=1, allow_external=True)
        path.write_bytes(onnx_model([onnx_tensor("w", 1, [1],
                                                  external=("weights.ext", "0", "99"))]))
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="w", start=0, count=1, allow_external=True)

    def test_onnx_slice_bounds_are_rejected(self):
        path = self.root / "model.onnx"
        path.write_bytes(onnx_model([onnx_tensor("w", 1, [2, 2],
                                                  raw=struct.pack("<4f", 1, 2, 3, 4))]))
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="w", start=3, count=2)
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="w", start=0, count=0)
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="missing", start=0, count=1)

    def test_onnx_unpacked_fixed_data_and_missing_location(self):
        path = self.root / "model.onnx"
        unpacked = b"".join(tag(4, 5) + struct.pack("<f", v) for v in (1.5, -2.0))
        doubles = b"".join(tag(10, 1) + struct.pack("<d", v) for v in (2.5, -4.0))
        path.write_bytes(onnx_model([
            onnx_tensor("f", 1, [2]) + unpacked,
            onnx_tensor("d", 11, [2]) + doubles,
            onnx_tensor("lost", 1, [1], data_location=1),
        ]))
        self.assertEqual(self.inventory(path, tensor="f", start=1, count=1)[0]["values"], [-2.0])
        self.assertEqual(self.inventory(path, tensor="d", start=0, count=2)[1]["values"],
                         [2.5, -4.0])
        with self.assertRaisesRegex(ValueError, "without location"):
            self.inventory(path, tensor="lost", start=0, count=1, allow_external=True)

    def test_onnx_inventory_refuses_raw_data_that_disagrees_with_the_shape(self):
        path = self.root / "model.onnx"
        path.write_bytes(onnx_model([onnx_tensor("w", 1, [4], raw=b"\0" * 4)]))
        with self.assertRaisesRegex(ValueError, "disagrees with shape"):
            self.inventory(path)

    # -- TensorFlow -------------------------------------------------------

    def test_tensorflow_bundle_inventory_and_values(self):
        data = struct.pack("<4f", 1, 2, 3, 4) + struct.pack("<i", -5)
        prefix = self.root / "model.ckpt-1"
        prefix.with_name(prefix.name + ".data-00000-of-00001").write_bytes(data)
        slice_entry = length_delimited(1, varint_field(1, 0) + varint_field(2, 2))
        entries = [(b"", tf_header()),
                   (b"a:0", tf_entry(1, [2, 2], 0, 0, 16)),
                   (b"b:0", tf_entry(3, [1], 0, 16, 4)),
                   (b"p:0", tf_entry(1, [4], 0, 0, 0, slices=[slice_entry]))]
        write_table(Path(str(prefix) + ".index"), entries)
        path = Path(str(prefix) + ".index")
        rows = self.inventory(path, allow_external=True)
        self.assertEqual([row["name"] for row in rows], ["a:0", "b:0", "p:0"])
        self.assertEqual([row["dtype"] for row in rows], ["FLOAT", "INT32", "FLOAT"])
        self.assertEqual([row["shape"] for row in rows], [[2, 2], [1], [4]])
        self.assertEqual([row["bytes"] for row in rows], [16, 4, 16])
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="a:0", start=0, count=4)
        row = self.inventory(path, tensor="a:0", start=2, count=2, allow_external=True)[0]
        self.assertEqual(row["values"], [3.0, 4.0])
        negative = self.inventory(path, tensor="b:0", start=0, count=1, allow_external=True)[1]
        self.assertEqual(negative["values"], [-5])
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="p:0", start=0, count=4, allow_external=True)

    def test_tensorflow_sidecar_confinement_and_magic(self):
        prefix = self.root / "model.ckpt-1"
        data_path = Path(str(prefix) + ".data-00000-of-00001")
        data_path.write_bytes(struct.pack("<f", 1.0))
        entries = [(b"", tf_header()), (b"a:0", tf_entry(1, [1], 0, 0, 4))]
        write_table(Path(str(prefix) + ".index"), entries)
        path = Path(str(prefix) + ".index")
        link = self.root / "link.data-00000-of-00001"
        link.symlink_to(data_path)
        data_path.unlink()
        link.rename(data_path)
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="a:0", start=0, count=1, allow_external=True)
        data_path.unlink()
        data_path.write_bytes(struct.pack("<f", 1.0))
        raw = bytearray(path.read_bytes())
        raw[-5] ^= 0xFF  # break the footer magic
        path.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            self.inventory(path, allow_external=True)


    def test_tensorflow_string_values_use_length_table_encoding(self):
        strings = [b"ab", "café".encode()]
        payload = tf_string_payload(strings)
        prefix = self.root / "model.ckpt-1"
        Path(str(prefix) + ".data-00000-of-00001").write_bytes(payload)
        entries = [(b"", tf_header()),
                   (b"s:0", tf_entry(7, [2], 0, 0, len(payload)))]
        write_table(Path(str(prefix) + ".index"), entries)
        path = Path(str(prefix) + ".index")
        rows = self.inventory(path, allow_external=True)
        self.assertEqual(rows[0]["bytes"], len(payload))
        row = self.inventory(path, tensor="s:0", start=1, count=1,
                             allow_external=True)[0]
        self.assertEqual(row["values"], ["café"])

    def test_tensorflow_string_rejects_oversized_invalid_entries(self):
        strings = [b"ab", b"cd"]
        payload = tf_string_payload(strings)
        prefix = self.root / "model.ckpt-1"
        data_path = Path(str(prefix) + ".data-00000-of-00001")
        data_path.write_bytes(payload)
        path = Path(str(prefix) + ".index")
        write_table(path, [(b"", tf_header()),
                           (b"s:0", tf_entry(7, [2], 0, 0, len(payload)))])
        self.assertEqual(
            self.inventory(path, tensor="s:0", start=0, count=2,
                           allow_external=True)[0]["values"], ["ab", "cd"])
        # Entry size smaller than the shape demands (TF validates size >= 4 + elements).
        write_table(path, [(b"", tf_header()),
                           (b"s:0", tf_entry(7, [2], 0, 0, len(payload) - 8))])
        with self.assertRaises(ValueError):
            self.inventory(path, allow_external=True)
        # A declared length beyond the remaining entry bytes.
        lying = varint(2**40) + tf_string_payload(strings)[1:]
        data_path.write_bytes(lying)
        write_table(path, [(b"", tf_header()),
                           (b"s:0", tf_entry(7, [2], 0, 0, len(lying)))])
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="s:0", start=0, count=2,
                           allow_external=True)
        # Corrupt length checksum.
        data_path.write_bytes(payload[:2] + bytes([payload[2] ^ 0xFF]) + payload[3:])
        write_table(path, [(b"", tf_header()),
                           (b"s:0", tf_entry(7, [2], 0, 0, len(payload)))])
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="s:0", start=0, count=2,
                           allow_external=True)

    def test_numeric_slice_is_limited_to_the_tensor_not_the_file(self):
        prefix = self.root / "model.ckpt-1"
        data = struct.pack("<2f", 1.0, 2.0) + struct.pack("<4f", 9, 9, 9, 9)
        Path(str(prefix) + ".data-00000-of-00001").write_bytes(data)
        entries = [(b"", tf_header()), (b"w:0", tf_entry(1, [2], 0, 0, 8))]
        path = Path(str(prefix) + ".index")
        write_table(path, entries)
        with self.assertRaises(ValueError):
            self.inventory(path, tensor="w:0", start=1, count=2,
                           allow_external=True)

    def test_fifo_sidecar_fails_fast_without_hanging(self):
        prefix = self.root / "model.ckpt-1"
        os.mkfifo(Path(str(prefix) + ".data-00000-of-00001"))
        entries = [(b"", tf_header()), (b"w:0", tf_entry(1, [1], 0, 0, 4))]
        path = Path(str(prefix) + ".index")
        write_table(path, entries)
        outcome = {}

        def call():
            try:
                self.inventory(path, tensor="w:0", start=0, count=1,
                               allow_external=True)
                outcome["kind"] = "no error"
            except ValueError as error:
                outcome["kind"] = "ValueError"
                outcome["message"] = str(error)
            except BaseException as error:  # noqa: BLE001
                outcome["kind"] = repr(error)

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        thread.join(5)
        self.assertFalse(thread.is_alive(), "sidecar open hung on a FIFO")
        self.assertEqual(outcome.get("kind"), "ValueError")


if __name__ == "__main__":
    unittest.main()