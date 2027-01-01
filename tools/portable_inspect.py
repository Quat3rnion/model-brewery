"""Inspect a registered weight file or dedicated model directory without loading model code."""

import json
import math
import os
from pathlib import Path
import resource
import stat
import struct
import sys

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weight_safetensors as safe
from weight_safetensors import need


def bounded_int(value, low, high):
    return type(value) is int and low <= value <= high


def valid_name(name):
    return isinstance(name, str) and 0 < len(name.encode()) <= 4096 and name.isprintable()


def json_scalar(value):
    # Browser JSON numbers cannot represent all I64/U64 values or special floats.
    if isinstance(value, dict):
        # The graph readers give complex values as {re, im}. The report holds
        # scalars only, so use the same text as the array readers.
        value = complex(value["re"], value["im"])
    if isinstance(value, complex):
        return str(value)
    if isinstance(value, int) and abs(value) >= 2**53:
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def safe_values(fd, item, start, count):
    need(start + count <= math.prod(item.shape), "slice exceeds tensor")
    width = safe.WIDTHS[item.dtype]
    raw = safe.read_at(fd, item.start + start * width, count * width)
    if item.dtype == "BF16":
        if np is not None:
            return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4").tolist()
        return [struct.unpack("<f", b"\0\0" + raw[i : i + 2])[0] for i in range(0, len(raw), 2)]
    codes = {
        "BOOL": "?",
        "I8": "b",
        "U8": "B",
        "I16": "h",
        "U16": "H",
        "I32": "i",
        "U32": "I",
        "I64": "q",
        "U64": "Q",
        "F16": "e",
        "F32": "f",
        "F64": "d",
    }
    need(item.dtype in codes, f"no value decoder for {item.dtype}")
    return list(struct.unpack(f"<{count}{codes[item.dtype]}", raw))


def safetensors(path, *, members=None, tensor=None, start=0, count=0, return_total=False):
    budget = 64 << 20
    mapping = None
    single_shard = False
    if path.name.endswith(".index.json"):
        with safe.open_path(path, safe.OPEN_FILE) as fd:
            size = os.fstat(fd).st_size
            need(0 < size <= 16 << 20, "oversized index")
            mapping = safe.parse_json(safe.read_at(fd, 0, size))["weight_map"]
        need(isinstance(mapping, dict) and 0 < len(mapping) <= safe.MAX_TENSORS, "invalid weight map")
        need(
            all(safe.pathsafe(name) and name.endswith(".safetensors") for name in mapping.values()),
            "invalid shard name",
        )
        all_members = sorted(set(mapping.values()))
        need(len(all_members) <= safe.MAX_MEMBERS, "too many shards")
        if tensor is not None:
            target_member = mapping.get(tensor)
            need(target_member is not None, "unknown tensor")
            members = [target_member]
            single_shard = True
        else:
            members = all_members
    elif members is None:
        members = [path.name]
    result = []
    for member in members:
        with safe.open_path(path.parent / member, safe.OPEN_FILE) as fd:
            meta = os.fstat(fd)
            need(stat.S_ISREG(meta.st_mode), "expected regular shard")
            entries, length, _ = safe.parse_header(
                lambda pos, n: safe.read_at(fd, pos, n), member, meta.st_size, budget, inspection=True
            )
            budget -= length
            for name, item in entries.items():
                need(mapping is None or mapping.get(name) == member, "shard does not match index")
                row = dict(
                    name=name,
                    dtype=item.dtype,
                    shape=list(item.shape),
                    bytes=math.prod(item.shape) * safe.WIDTHS[item.dtype],
                )
                if name == tensor:
                    row["values"] = safe_values(fd, item, start, count)
                result.append(row)
            need(len(result) <= safe.MAX_TENSORS, "too many tensors")
            need(safe.stamp(meta) == safe.stamp(os.fstat(fd)), "shard changed during inspection")
    if single_shard:
        total = len(mapping)
    else:
        need(mapping is None or len(result) == len(mapping), "missing indexed tensor")
        total = len(result)
    return (result, total) if return_total else result


def native_bundle(path, *, members, tensor=None, start=0, count=0):
    from inspect_native import inspect_weights

    rows = []
    for member in members:
        file = path.parent / member
        before = file.lstat()
        need(stat.S_ISREG(before.st_mode), "expected regular HGN member")
        prefix = member + "/"
        args = {}
        if tensor and tensor.startswith(prefix):
            args = dict(tensor=tensor[len(prefix) :], start=start, count=count)
        for row in inspect_weights(file, **args):
            rows.append(dict(row, name=prefix + row["name"]))
        need(len(rows) <= 100000, "too many bundle tensors")
        need(safe.stamp(before) == safe.stamp(file.lstat()), "bundle member changed")
    return rows


def inspect(path, options):
    need(path.is_absolute() and path.resolve(strict=True) == path, "expected canonical path")
    directory = path.is_dir()
    members = None
    if directory:
        index = path / safe.INDEX
        if index.exists():
            path = index
        else:
            if (path / "native").is_dir():
                path = path / "native"
                need(path.resolve(strict=True) == path, "noncanonical native directory")
            files = []
            for i, item in enumerate(path.iterdir()):
                need(i < safe.MAX_MEMBERS, "too many directory entries")
                if item.suffix.lower() in {".onnx", ".index", ".safetensors", ".hgn", ".gguf"}:
                    files.append(item)
            if files and (
                all(p.suffix == ".hgn" for p in files) or all(p.suffix == ".safetensors" for p in files)
            ):
                members = sorted(p.name for p in files)
            else:
                need(len(files) == 1, "expected one model or a SafeTensors index")
            path = files[0]
    meta = path.lstat()
    need(stat.S_ISREG(meta.st_mode), "expected regular weight file")
    need(isinstance(options, dict), "expected options object")
    args = {}
    if set(options) == {"tensor", "start", "count"}:
        need(
            valid_name(options["tensor"])
            and bounded_int(options["start"], 0, 2**53 - 1)
            and bounded_int(options["count"], 1, 1024),
            "invalid tensor slice",
        )
        args = options
    else:
        need(
            set(options) == {"offset", "limit"}
            and bounded_int(options["offset"], 0, 100000)
            and bounded_int(options["limit"], 1, 128),
            "invalid inventory page",
        )
    ext = path.suffix.lower()
    if ext == ".safetensors" or (directory and path.name == safe.INDEX):
        fmt, reader = "safetensors", safetensors
        args = dict(args, members=members)
    elif ext == ".hgn" and members:
        fmt, reader = "hgn", native_bundle
        args = dict(args, members=members)
    elif ext in (".gguf", ".hgn"):
        from inspect_native import inspect_weights as reader

        fmt = ext[1:]
    elif ext in (".onnx", ".index"):
        from inspect_graphs import inspect_weights as reader

        fmt = "onnx" if ext == ".onnx" else "tensorflow"
        args = dict(args, allow_external=directory)
    elif ext in (".npy", ".npz", ".pt", ".pth", ".bin"):
        from inspect_arrays import inspect_weights as reader

        fmt = "numpy" if ext in (".npy", ".npz") else "pytorch"
    elif ext in (".h5", ".hdf5", ".keras"):
        from inspect_hdf5 import inspect_weights as reader

        fmt = "keras" if ext == ".keras" else "hdf5"
    else:
        raise ValueError("unsupported weight container")
    if reader is safetensors:
        rows, total = safetensors(path, **args, return_total=True)
    else:
        rows = reader(path, **args)
        total = len(rows)
    need(safe.stamp(meta) == safe.stamp(path.lstat()), "file changed during inspection")
    need(0 < len(rows) <= 100000 and 0 < total <= 100000, "invalid tensor count")
    seen = set()
    for row in rows:
        need(
            valid_name(row["name"])
            and row["name"] not in seen
            and valid_name(row["dtype"])
            and len(row["dtype"]) <= 128
            and bounded_int(row["bytes"], 0, 2**63 - 1)
            and len(row["shape"]) <= 32
            and all(bounded_int(n, 0, 2**63 - 1) for n in row["shape"]),
            "invalid tensor metadata",
        )
        seen.add(row["name"])
    offset = options.get("offset", 0)
    if "tensor" in options:
        page = [row for row in rows if row["name"] == options["tensor"]]
        need(page and len(page[0].get("values", [])) == options["count"], "missing tensor values")
        page[0]["values"] = [json_scalar(v) for v in page[0]["values"]]
        next_offset = None
    else:
        need(offset <= len(rows), "page beyond inventory")
        page = rows[offset : offset + options["limit"]]
        end = offset + len(page)
        next_offset = end if end < len(rows) else None
    return dict(format=fmt, total=total, offset=offset, next_offset=next_offset, tensors=page)


if __name__ == "__main__":
    try:
        for key, cap in [(resource.RLIMIT_AS, 2 << 30), (resource.RLIMIT_CPU, 60)]:
            _, hard = resource.getrlimit(key)
            resource.setrlimit(key, (cap if hard == resource.RLIM_INFINITY else min(hard, cap), hard))
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        report = inspect(Path(sys.argv[1]), safe.parse_json(sys.argv[2].encode()))
        encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        need(len(encoded.encode()) <= 1 << 20, "inspection page too large")
        print(encoded)
    except Exception as error:
        sys.exit(f"weight inspection failed: {str(error)[:512]}")
