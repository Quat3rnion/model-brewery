"""Bounded inventory and value slices for NumPy and torch-ZIP weight files.

inspect_weights() reads NPY/NPZ and PyTorch zipfile checkpoints (.pt/.pth/.bin)
without importing torch and without executing pickle code: the pickle stream is
interpreted opcode-by-opcode through pickletools.genops with a data-only
allowlist. Globals become inert placeholders (never imported or called), only
two stdlib containers are instantiated, and persistent storages resolve to
metadata refs. Inventory reads headers/metadata only; value slices use bounded
seek/skip reads for C-contiguous tensors and O(slice) index gathers otherwise.
"""

import io
import math
import pickletools
import zipfile
from pathlib import Path

import numpy as np

MAX_FILE_BYTES = 64 << 30
MAX_ENTRIES = 100_000
MAX_MEMBERS = 100_000
MAX_RANK = 32
PICKLE_BUDGET = 256 << 20

ITEM_SIZES = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "int32": 4,
    "uint32": 4,
    "int64": 8,
    "uint64": 8,
    "float16": 2,
    "float32": 4,
    "float64": 8,
    "complex64": 8,
    "complex128": 16,
    "bfloat16": 2,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float8_e8m0fnu": 1,
}
NUMPY_ITEM_SIZES = {
    k: v
    for k, v in ITEM_SIZES.items()
    if k not in ("bfloat16", "float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu")
}
STORAGE_DTYPES = {
    "BoolStorage": "bool",
    "ByteStorage": "uint8",
    "CharStorage": "int8",
    "ShortStorage": "int16",
    "IntStorage": "int32",
    "LongStorage": "int64",
    "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16",
    "FloatStorage": "float32",
    "DoubleStorage": "float64",
    "ComplexFloatStorage": "complex64",
    "ComplexDoubleStorage": "complex128",
    "UntypedStorage": "uint8",
    "float8_e4m3fn": "float8_e4m3fn",
    "float8_e5m2": "float8_e5m2",
    "float8_e8m0fnu": "float8_e8m0fnu",
}
# The only pickle globals instantiated as real containers; every other global
# becomes an inert placeholder and no global is ever called.
SAFE_CONTAINERS = {"OrderedDict", "defaultdict"}

# Data-only pickle opcode allowlist. Ext opcodes (out-of-band buffers),
# NEWOBJ(_V2), INST, OBJ, STACK_GLOBAL and deprecated encodings are refused.
# BUILD is accepted only for a safe container, and its state is discarded.
ALLOWED_OPCODES = frozenset(
    """
    PROTO STOP GLOBAL PERSID BINPERSID REDUCE
    EMPTY_TUPLE TUPLE TUPLE1 TUPLE2 TUPLE3
    EMPTY_LIST APPEND APPENDS EMPTY_DICT DICT SETITEM SETITEMS
    NONE NEWTRUE NEWFALSE
    BININT BININT1 BININT2
    BINUNICODE SHORT_BINUNICODE BINUNICODE8 SHORT_BINBYTES BINBYTES BINBYTES8
    BINPUT BINGET MEMOIZE GET
    MARK POP POP_MARK DUP LONG1 BUILD
""".split()
)


def need(test, message):
    if not test:
        raise ValueError(message)


class StorageRef:
    """Metadata-only stand-in for a persisted torch storage."""

    __slots__ = ("dtype", "key", "numel")

    def __init__(self, dtype, key, numel):
        self.dtype, self.key, self.numel = dtype, key, numel


class _StubRecord:
    __slots__ = ("tag", "args")

    def __init__(self, tag, args):
        self.tag, self.args = tag, args


class _Global:
    """Inert placeholder for a pickle GLOBAL; never imported or called."""

    __slots__ = ("tag",)

    def __init__(self, tag):
        self.tag = tag


def _persistent_load(saved_id):
    need(
        isinstance(saved_id, tuple) and len(saved_id) >= 5 and saved_id[0] == "storage",
        "unexpected torch persistent id",
    )
    storage_type = saved_id[1]
    need(isinstance(storage_type, _Global), "invalid torch storage type")
    dtype = STORAGE_DTYPES.get(storage_type.tag[1])
    need(dtype is not None, f"unsupported torch storage type {storage_type.tag[1]}")
    key = saved_id[2]
    need(isinstance(key, str) and key, "invalid torch storage key")
    numel = saved_id[4]
    need(type(numel) is int and 0 <= numel <= MAX_FILE_BYTES, "invalid torch storage size")
    return StorageRef(dtype, key, numel)


def _interpret_pickle(raw):
    """Run a pickle stream through a data-only allowlisted stack machine."""
    stack, marks, memo = [], [], {}
    result, stopped = None, False

    def pop():
        need(bool(stack), "pickle stack underflow")
        return stack.pop()

    def pop_marked():
        need(bool(marks), "pickle mark stack underflow")
        top = marks.pop()
        items = stack[top:]
        del stack[top:]
        return items

    try:
        for op, arg, pos in pickletools.genops(io.BytesIO(raw)):
            name = op.name
            need(not stopped, f"pickle data after STOP at {pos}")
            need(name in ALLOWED_OPCODES, f"unsupported pickle opcode {name} at {pos}")
            if name == "PROTO":
                pass
            elif name == "STOP":
                need(len(stack) == 1, "pickle stack not empty at STOP")
                result, stopped = stack[0], True
            elif name == "GLOBAL":
                module, _, qualname = arg.rpartition(" ")
                need(module and qualname, f"invalid GLOBAL pickle reference at {pos}")
                stack.append(_Global((module, qualname)))
            elif name in ("PERSID", "BINPERSID"):
                stack.append(_persistent_load(pop()))
            elif name == "REDUCE":
                args = pop()
                target = pop()
                need(isinstance(target, _Global), "pickle REDUCE on a non-global")
                if target.tag[1] in SAFE_CONTAINERS and target.tag[0] == "collections":
                    import collections

                    stack.append(
                        collections.OrderedDict()
                        if target.tag[1] == "OrderedDict"
                        else collections.defaultdict()
                    )
                else:
                    need(isinstance(args, tuple), "pickle REDUCE without a tuple argument")
                    stack.append(_StubRecord(target.tag, args))
            elif name == "BUILD":
                # nn.Module.state_dict() sets _metadata this way. Nothing is
                # restored and no __setstate__ runs: the state is dropped.
                state = pop()
                need(
                    bool(stack)
                    and type(stack[-1]).__name__ in SAFE_CONTAINERS
                    and isinstance(stack[-1], dict)
                    and type(state) is dict,
                    f"pickle BUILD outside a safe container at {pos}",
                )
            elif name == "MARK":
                marks.append(len(stack))
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name == "TUPLE":
                stack.append(tuple(pop_marked()))
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
                n = int(name[-1])
                stack.append(tuple(reversed([pop() for _ in range(n)])))
            elif name == "EMPTY_LIST":
                stack.append([])
            elif name == "APPEND":
                need(isinstance(stack[-2], list), "pickle APPEND on a non-list")
                stack[-2].append(pop())
            elif name == "APPENDS":
                items = pop_marked()
                need(isinstance(stack[-1], list), "pickle APPENDS on a non-list")
                stack[-1].extend(items)
            elif name == "EMPTY_DICT":
                stack.append({})
            elif name == "DICT":
                items = pop_marked()
                need(len(items) % 2 == 0, "pickle DICT without key/value pairs")
                stack.append(dict(zip(items[::2], items[1::2])))
            elif name == "SETITEM":
                value, key = pop(), pop()
                need(isinstance(stack[-1], dict), "pickle SETITEM on a non-dict")
                stack[-1][key] = value
            elif name == "SETITEMS":
                items = pop_marked()
                need(len(items) % 2 == 0, "pickle SETITEMS without key/value pairs")
                target = stack[-1]
                need(isinstance(target, dict), "pickle SETITEMS on a non-dict")
                for key, value in zip(items[::2], items[1::2]):
                    target[key] = value
            elif name in ("NONE", "NEWTRUE", "NEWFALSE"):
                stack.append({"NONE": None, "NEWTRUE": True, "NEWFALSE": False}[name])
            elif name in (
                "BININT",
                "BININT1",
                "BININT2",
                "LONG1",
                "BINUNICODE",
                "SHORT_BINUNICODE",
                "BINUNICODE8",
                "SHORT_BINBYTES",
                "BINBYTES",
                "BINBYTES8",
            ):
                stack.append(arg)
            elif name == "BINPUT":
                memo[arg] = stack[-1]
            elif name in ("BINGET", "GET"):
                need(arg in memo, f"pickle memo miss at {pos}")
                stack.append(memo[arg])
            elif name == "MEMOIZE":
                memo[len(memo)] = stack[-1]
            elif name == "POP":
                pop()
            elif name == "POP_MARK":
                del stack[marks.pop() :]
            elif name == "DUP":
                stack.append(stack[-1])
    except ValueError as exc:
        raise ValueError(f"invalid pickle stream: {exc}") from None
    need(stopped, "pickle stream ended without STOP")
    return result


class _Spec:
    """Resolved tensor record: dtype, owning storage, and logical layout."""

    __slots__ = ("dtype", "storage", "offset", "shape", "strides", "storage_is_bytes")

    def __init__(self, dtype, storage, offset, shape, strides, storage_is_bytes):
        self.dtype, self.storage = dtype, storage
        self.offset, self.shape, self.strides = offset, shape, strides
        self.storage_is_bytes = storage_is_bytes


def _tensor_spec(record):
    args = record.args
    if not (
        args
        and isinstance(args[0], StorageRef)
        and len(args) >= 4
        and type(args[1]) is int
        and args[1] >= 0
        and isinstance(args[2], (tuple, list))
        and len(args[2]) <= MAX_RANK
        and isinstance(args[3], (tuple, list))
        and len(args[3]) == len(args[2])
    ):
        return None
    dtype, storage = args[0].dtype, args[0]
    # torch.save persists new dtypes as untyped bytes; the dtype rides along as
    # the trailing _rebuild_tensor_v3 metadata argument.
    storage_is_bytes = False
    if record.tag[1] == "_rebuild_tensor_v3" and len(args) >= 7 and isinstance(args[6], _Global):
        tagged = STORAGE_DTYPES.get(args[6].tag[1])
        if tagged is not None:
            dtype, storage_is_bytes = tagged, True
    return _Spec(dtype, storage, args[1], tuple(args[2]), tuple(args[3]), storage_is_bytes)


def _walk(obj, prefix, out, seen):
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, dict):
        for key, value in obj.items():
            _walk(value, prefix + [str(key)], out, seen)
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            _walk(value, prefix + [str(index)], out, seen)
    elif isinstance(obj, _StubRecord):
        # _rebuild_parameter wraps the tensor record it constructs.
        if obj.tag[1] == "_rebuild_parameter" and obj.args and isinstance(obj.args[0], _StubRecord):
            _walk(obj.args[0], prefix, out, seen)
            return
        spec = _tensor_spec(obj)
        if spec is not None:
            out.append((prefix, spec))


def _shape_bytes(shape, itemsize, member):
    need(all(type(n) is int and 0 <= n <= MAX_FILE_BYTES for n in shape), f"{member}: invalid tensor shape")
    total = math.prod(shape)
    need(total * itemsize <= MAX_FILE_BYTES, f"{member}: tensor exceeds size limit")
    return total


def _extent(spec, storage_elements, member):
    """Element-index bounds a strided view touches inside its storage."""
    shape, strides = spec.shape, spec.strides
    need(all(type(s) is int for s in strides), f"{member}: invalid tensor stride")
    low = high = spec.offset
    for size, stride in zip(shape, strides):
        if size > 0:
            low += min(0, (size - 1) * stride)
            high += max(0, (size - 1) * stride)
    need(low >= 0 and high < storage_elements, f"{member}: tensor view exceeds its storage")


def _base_dtype(dtype):
    if dtype == "bool":
        return np.uint8
    if dtype == "bfloat16":
        return np.uint16
    if dtype.startswith("float8"):
        return np.uint8
    return np.dtype(dtype).newbyteorder("<")


def _decode(values, dtype):
    if dtype == "bool":
        return [bool(v) for v in values]
    if dtype == "bfloat16":
        return (values.astype(np.uint32) << 16).view(np.float32).tolist()
    if dtype == "float8_e4m3fn":
        exponent, mantissa = (values >> 3) & 0xF, (values & 7).astype(np.float32)
        out = np.where(
            exponent == 0,
            mantissa * np.float32(2.0**-9),
            (1.0 + mantissa / 8.0)
            * np.power(np.float32(2.0), (exponent.astype(np.int32) - 7).astype(np.float32)),
        )
        out = np.where((exponent == 15) & (values & 7 == 7), np.float32("nan"), out)
        return np.where((values >> 7) & 1, -out, out).astype(np.float32).tolist()
    if dtype == "float8_e5m2":
        exponent, mantissa = (values >> 2) & 0x1F, (values & 3).astype(np.float32)
        out = np.where(
            exponent == 0,
            mantissa * np.float32(2.0**-16),
            (1.0 + mantissa / 4.0)
            * np.power(np.float32(2.0), (exponent.astype(np.int32) - 15).astype(np.float32)),
        )
        out = np.where(exponent == 31, np.where(mantissa == 0, np.float32("inf"), np.float32("nan")), out)
        return np.where((values >> 7) & 1, -out, out).astype(np.float32).tolist()
    if dtype == "float8_e8m0fnu":
        out = np.power(np.float32(2.0), (values.astype(np.int32) - 127).astype(np.float32))
        return np.where(values == 255, np.float32("nan"), out).astype(np.float32).tolist()
    return values.tolist()


def _entry(name, dtype, shape, itemsize, member):
    total = _shape_bytes(shape, itemsize, member)
    return {"name": name, "dtype": dtype, "shape": list(shape), "bytes": total * itemsize}


def _slice_len(total, start, count):
    """Elements of a flat logical slice: count=0 means everything remaining."""
    if total == 0 or start >= total:
        return 0
    return min(count, total - start) if count else total - start


def _c_contiguous(shape, strides):
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size > 1 and stride != expected:
            return False
        expected *= size
    return True


# --- NumPy NPY / NPZ -------------------------------------------------------------


def _npy_header(stream, member):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in ((2, 0), (3, 0)):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"{member}: unsupported NPY version {version}")
    need(dtype.names is None and dtype.str in _BASE_DTYPES, f"{member}: unsupported NPY dtype {dtype}")
    shape = tuple(shape)
    need(len(shape) <= MAX_RANK, f"{member}: NPY rank exceeds limit")
    return dtype, shape, bool(fortran)


_BASE_DTYPES = {np.dtype(d).newbyteorder("<").str for d in NUMPY_ITEM_SIZES}
_NAME_BY_STR = {np.dtype(d).newbyteorder("<").str: d for d in NUMPY_ITEM_SIZES}


def _npy_values(stream, dtype, shape, fortran, start, count, member):
    """Bounded slice read: a C-order window seek, or a full F-order gather."""
    name = _NAME_BY_STR[dtype.str]
    itemsize = dtype.itemsize
    total = math.prod(shape)
    length = _slice_len(total, start, count)
    if length == 0:
        return []
    if not fortran:
        stream.seek(start * itemsize, io.SEEK_CUR)
        raw = stream.read(length * itemsize)
        need(len(raw) == length * itemsize, f"{member}: truncated NPY payload")
        return _decode(np.frombuffer(raw, dtype=_base_dtype(name)), name)
    raw = stream.read(total * itemsize)
    need(len(raw) == total * itemsize, f"{member}: truncated NPY payload")
    flat = np.ravel(np.frombuffer(raw, dtype=dtype).reshape(shape, order="F"))
    return _decode(flat[start : start + length], name)


def _inspect_npy(path, tensor, start, count):
    size = path.stat().st_size
    need(0 < size <= MAX_FILE_BYTES, "NPY file exceeds size limit")
    name = path.stem
    with path.open("rb") as stream:
        dtype, shape, fortran = _npy_header(stream, path.name)
        entry = _entry(name, str(dtype), shape, dtype.itemsize, path.name)
        if tensor is None:
            return [entry]
        need(tensor == name, f"no tensor named {tensor!r}")
        entry["values"] = _npy_values(stream, dtype, shape, fortran, start, count, name)
    return [entry]


def _inspect_npz(path, tensor, start, count):
    size = path.stat().st_size
    need(0 < size <= MAX_FILE_BYTES, "NPZ file exceeds size limit")
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        need(len(infos) <= MAX_ENTRIES, "NPZ member count exceeds limit")
        names = [i.filename for i in infos]
        need(len(set(names)) == len(names), "duplicate NPZ members")
        need(
            all(
                n
                and "/" not in n
                and "\\" not in n
                and not n.startswith(("/", "\\"))
                and ".." not in n
                and n.isprintable()
                and len(n.encode()) <= 4096
                for n in names
            ),
            "unsafe NPZ member name",
        )
        need(sum(i.file_size for i in infos) <= MAX_FILE_BYTES, "NPZ payload exceeds size limit")
        entries = []
        for info in sorted(infos, key=lambda i: i.filename):
            need(info.file_size <= MAX_FILE_BYTES, "NPZ member exceeds size limit")
            with zf.open(info) as stream:
                dtype, shape, _ = _npy_header(stream, info.filename)
            entries.append(_entry(info.filename, str(dtype), shape, dtype.itemsize, info.filename))
        if tensor is None:
            return entries
        matches = [e for e in entries if e["name"] == tensor]
        need(len(matches) == 1, f"no tensor named {tensor!r}")
        info = next(i for i in infos if i.filename == tensor)
        with zf.open(info) as stream:
            dtype, shape, fortran = _npy_header(stream, tensor)
            matches[0]["values"] = _npy_values(stream, dtype, shape, fortran, start, count, tensor)
        return entries


# --- torch ZIP --------------------------------------------------------------------


def _inspect_torch_zip(path, tensor, start, count):
    size = path.stat().st_size
    need(0 < size <= MAX_FILE_BYTES, "torch checkpoint exceeds size limit")
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        need(len(infos) <= MAX_MEMBERS, "torch zip member count exceeds limit")
        filenames = [i.filename for i in infos]
        need(len(set(filenames)) == len(filenames), "duplicate torch zip members")
        names = set(filenames)
        prefixes = [n[: -len("data.pkl")] for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
        need(len(prefixes) == 1, "missing data.pkl in torch checkpoint")
        prefix = prefixes[0]
        byteorder = prefix + "byteorder"
        if byteorder in names:
            raw = zf.read(byteorder)
            need(raw == b"little", "torch checkpoint is not little-endian")
        info = zf.getinfo(prefix + "data.pkl")
        need(info.file_size <= PICKLE_BUDGET, "torch pickle exceeds size limit")
        obj = _interpret_pickle(zf.read(info.filename))
        records = []
        _walk(obj, [], records, set())
        need(0 < len(records) <= MAX_ENTRIES, "torch checkpoint tensor count out of bounds")
        records.sort(key=lambda r: r[0])
        names_seen = set()
        entries = []
        for parts, spec in records:
            name = ".".join(parts)
            need(name not in names_seen, f"duplicate tensor name {name!r}")
            names_seen.add(name)
            itemsize = ITEM_SIZES[spec.dtype]
            entries.append(_entry(name, spec.dtype, spec.shape, itemsize, name))
            payload = spec.storage.numel * (1 if spec.storage_is_bytes else itemsize)
            member = f"{prefix}data/{spec.storage.key}"
            need(member in names, f"missing storage member for {name!r}")
            stored = zf.getinfo(member).file_size
            need(stored <= payload, f"{name}: storage member exceeds its pickle metadata")
            _extent(spec, payload // itemsize, name)
        if tensor is None:
            return entries
        matches = [e for e in entries if e["name"] == tensor]
        need(len(matches) == 1, f"no tensor named {tensor!r}")
        spec = next(r[1] for r in records if ".".join(r[0]) == tensor)
        member = f"{prefix}data/{spec.storage.key}"
        info = zf.getinfo(member)
        itemsize = ITEM_SIZES[spec.dtype]
        total = math.prod(spec.shape)
        length = _slice_len(total, start, count)
        if length == 0:
            matches[0]["values"] = []
        elif _c_contiguous(spec.shape, spec.strides):
            # Bounded window: only the slice's bytes are read from the member.
            first = spec.offset + start
            with zf.open(info) as stream:
                stream.seek(first * itemsize)
                raw = stream.read(length * itemsize)
            need(len(raw) == length * itemsize, f"{tensor}: storage payload is truncated")
            matches[0]["values"] = _decode(np.frombuffer(raw, dtype=_base_dtype(spec.dtype)), spec.dtype)
        else:
            raw = zf.read(info)
            arr = np.frombuffer(raw, dtype=_base_dtype(spec.dtype))
            # O(slice) mixed-radix gather: storage offsets and arbitrary
            # strides (negative and zero included) resolve exactly.
            positions = np.arange(start, start + length, dtype=np.int64)
            idx = np.full(length, spec.offset, dtype=np.int64)
            for axis in range(len(spec.shape) - 1, -1, -1):
                size = spec.shape[axis]
                if size > 1:
                    idx += (positions % size) * spec.strides[axis]
                    positions //= size
            matches[0]["values"] = _decode(arr[idx], spec.dtype)
        return entries


# --- dispatch ---------------------------------------------------------------------


def inspect_weights(path, *, tensor=None, start=0, count=0):
    """Inventory weight entries; attach a flat logical values slice if asked.

    Each entry is {"name", "dtype", "shape", "bytes"}; with a tensor name the
    matching entry also carries "values": the flat C-order slice
    [start:start+count] (count=0 means all). Names are sorted. Inventory reads
    metadata only; value slices read only the requested byte window.
    """
    path = Path(path)
    need(type(start) is int and start >= 0, "start must be a non-negative integer")
    need(type(count) is int and count >= 0, "count must be a non-negative integer")
    need(tensor is None or (isinstance(tensor, str) and tensor), "tensor must be a non-empty name")
    need(tensor is not None or (start == 0 and count == 0), "start/count require a tensor name")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return _inspect_npy(path, tensor, start, count)
    if suffix == ".npz":
        return _inspect_npz(path, tensor, start, count)
    need(suffix in (".pt", ".pth", ".bin"), "unsupported weight file extension")
    return _inspect_torch_zip(path, tensor, start, count)
