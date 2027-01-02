"""Bounded inventory of HDF5 and Keras weight files, metadata first.

h5py is an optional dependency: install it (with numpy) into a private venv,
for example /arboretum/h5inspect-venv, and run from that interpreter. HDF5
filter plugins are disabled before h5py loads (HDF5_PLUGIN_PRELOAD=::), and
only builtin compression filters are accepted. Only the file's own structure
is read: no model code, no soft/external links, no external raw storage, no
virtual datasets. Dataset values are read only for the explicitly requested
tensor slice via bounded hyperslabs, in logical (row-major) order, as plain
Python scalars. Keras archives extract one HDF5 member under a size cap and a
disk-space reserve.
"""

import math
import os
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile

MAX_DATASETS = 100000
MAX_NAME_BYTES = 4096
MAX_KERAS_MEMBER_BYTES = 8 << 30
DISK_RESERVE_BYTES = 64 << 20
SUFFIXES = {".h5", ".hdf5", ".keras"}
ZIP_MAGIC = b"PK\x03\x04"
DECODED_KINDS = "OSU"  # bytes/str payloads that decode to text for JSON


def need(test, message):
    if not test:
        raise ValueError(message)


def _load_h5py():
    # Never load filter plugins from the environment; set before h5py loads.
    os.environ["HDF5_PLUGIN_PRELOAD"] = "::"
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "inspect_hdf5 requires h5py; install it (with numpy) into a private "
            "venv such as /arboretum/h5inspect-venv and run from there"
        ) from exc
    return h5py


def _decode_name(raw):
    try:
        name = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("HDF5 link name is not valid UTF-8") from None
    need(0 < len(name.encode("utf-8")) <= MAX_NAME_BYTES, "HDF5 link name exceeds the 4096 byte budget")
    return name


def _builtin_filters(h5py):
    return frozenset(
        (
            h5py.h5z.FILTER_DEFLATE,
            h5py.h5z.FILTER_SHUFFLE,
            h5py.h5z.FILTER_FLETCHER32,
            h5py.h5z.FILTER_SZIP,
            h5py.h5z.FILTER_SCALEOFFSET,
        )
    )


def _dataset_row(ds, name, h5py, tensor, start, count):
    dcpl = ds.id.get_create_plist()
    try:
        need(dcpl.get_external_count() == 0, f"{name}: external storage is not allowed")
        layout = dcpl.get_layout()
        need(layout != h5py.h5d.VIRTUAL, f"{name}: virtual datasets are not allowed")
        need(
            layout in (h5py.h5d.COMPACT, h5py.h5d.CONTIGUOUS, h5py.h5d.CHUNKED),
            f"{name}: unsupported storage layout ({layout})",
        )
        builtin = _builtin_filters(h5py)
        for index in range(dcpl.get_nfilters()):
            filter_id = dcpl.get_filter(index)[0]
            need(filter_id in builtin, f"{name}: filter {filter_id} is not a builtin HDF5 filter")
        need(dcpl.all_filters_avail(), f"{name}: compression filter plugin is not available")
    finally:
        dcpl.close()
    dtype = ds.dtype
    shape = [int(dim) for dim in ds.shape]
    row = {"name": name, "dtype": str(dtype), "shape": shape, "bytes": math.prod(shape) * dtype.itemsize}
    if tensor is not None and name == tensor:
        row["values"] = _slice(ds, start, count)
    return row


def _inventory(f, h5py, tensor, start, count):
    rows = []
    seen_datasets = set()
    seen_groups = set()
    stack = [("", f)]
    while stack:
        prefix, group = stack.pop()
        names = []
        group.id.links.iterate(names.append)
        for raw in names:
            need(
                group.id.links.get_info(raw).type == h5py.h5l.TYPE_HARD,
                f"{prefix}{_decode_name(raw)}: only hard links are allowed",
            )
            leaf = _decode_name(raw)
            name = prefix + leaf
            obj = group[leaf]
            if isinstance(obj, h5py.Group):
                objinfo = h5py.h5o.get_info(obj.id)
                key = (objinfo.fileno, objinfo.addr)
                if key not in seen_groups:
                    seen_groups.add(key)
                    stack.append((name + "/", obj))
            elif isinstance(obj, h5py.Dataset):
                need(len(rows) < MAX_DATASETS, "too many datasets")
                objinfo = h5py.h5o.get_info(obj.id)
                key = (objinfo.fileno, objinfo.addr)
                if key not in seen_datasets:
                    seen_datasets.add(key)
                    rows.append(_dataset_row(obj, name, h5py, tensor, start, count))
            else:
                raise ValueError(f"{name}: unsupported HDF5 object")
    rows.sort(key=lambda row: row["name"])
    need(rows, "HDF5 file contains no datasets")
    return rows


def _decode_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.decode("latin-1")
    raise ValueError("no value decoder for object datasets")


def _boxes(shape, start, count):
    """Yield hyperslab slice tuples covering flat range [start, start+count)."""
    if len(shape) == 1:
        yield (slice(start, start + count),)
        return
    stride = math.prod(shape[1:])
    index, offset = divmod(start, stride)
    pos, end = start, start + count
    while pos < end:
        take = min(end - pos, stride - offset)
        for tail in _boxes(shape[1:], offset, take):
            yield (index,) + tail
        pos += take
        index += 1
        offset = 0


def _slice(ds, start, count):
    shape = ds.shape
    total = math.prod(shape) if shape else 1
    need(
        type(start) is int and type(count) is int and start >= 0 and count >= 0,
        "slice bounds must be non-negative integers",
    )
    need(start + count <= total, "slice exceeds tensor")
    if count == 0:
        return []
    kind = ds.dtype.kind
    need(kind not in "cmMmV", f"no value decoder for {ds.dtype}")
    if not shape:
        return [ds[()].item()]
    values = []
    for box in _boxes(shape, start, count):
        values.extend(ds[box].reshape(-1).tolist())
    if kind in DECODED_KINDS:
        values = [_decode_text(value) for value in values]
    return values


def _copy_bounded(source, target, limit):
    written = 0
    while True:
        block = source.read(1 << 20)
        if not block:
            return
        written += len(block)
        need(written <= limit, "keras HDF5 member exceeds the extraction cap")
        target.write(block)


def _keras_source(path, h5py):
    with path.open("rb") as handle:
        magic = handle.read(4)
    if magic != ZIP_MAGIC:
        return h5py.File(path, "r"), None
    fd, temp = tempfile.mkstemp(suffix=".h5")
    os.close(fd)
    try:
        with zipfile.ZipFile(path) as archive:
            members = [
                info for info in archive.infolist() if info.filename.lower().endswith((".h5", ".hdf5"))
            ]
            need(len(members) == 1, "keras archive must contain exactly one HDF5 member")
            size = members[0].file_size
            need(0 <= size <= MAX_KERAS_MEMBER_BYTES, "keras HDF5 member exceeds the extraction cap")
            need(
                shutil.disk_usage(temp).free >= size + DISK_RESERVE_BYTES,
                "not enough disk space for keras extraction",
            )
            with archive.open(members[0]) as source, open(temp, "wb") as target:
                _copy_bounded(source, target, MAX_KERAS_MEMBER_BYTES)
        return h5py.File(temp, "r"), temp
    except BaseException:
        os.unlink(temp)
        raise


def inspect_weights(path, *, tensor=None, start=0, count=0):
    """Inventory .h5/.hdf5/.keras weights; optionally attach one tensor's slice."""
    h5py = _load_h5py()
    path = Path(path)
    need(path.suffix.lower() in SUFFIXES, "expected .h5, .hdf5 or .keras weights")
    meta = path.lstat()
    need(not stat.S_ISLNK(meta.st_mode), "expected a regular file, not a symlink")
    need(stat.S_ISREG(meta.st_mode), "expected a regular weight file")
    need(tensor is None or isinstance(tensor, str), "tensor must be a string or None")
    source, temp = _keras_source(path, h5py)
    try:
        with source:
            return _inventory(source, h5py, tensor, start, count)
    finally:
        if temp is not None:
            os.unlink(temp)
