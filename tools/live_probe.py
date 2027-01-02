#!/usr/bin/env python3
"""Pure-stdlib 4KB-safe in-container live weight probe for Halogen engines.

Designed to be embedded into live-daemon and executed via `python3 -I`.
Uses Python 3.12+ standard library modules only.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Iterator
import contextlib
from dataclasses import dataclass
import http.client
import json
import math
import os
from pathlib import Path
import random
import stat
import struct
import sys
import threading
from typing import Any, Protocol

PAGE_SIZE = 4096
PROTOCOL_VERSION = 1
GUARD_BYTES = 64
SCAN_CHUNK_BYTES = 16 << 20
HGN_MAX_TENSORS = 4096
SAFETENSORS_MAX_HEADER = 16 << 20

HGN_HEADER = struct.Struct("<4sIQQQQ64s")
HGN_ENTRY = struct.Struct("<96sII4qQQII")
HGN_FLOATS = {(0, 0): ("BF16", 2), (1, 0): ("F32", 4), (2, 0): ("F16", 2)}
HGN_PACKED = {
    (5, 2): "Q4CP",
    (7, 0): "Q8G64",
    (24, 64): "Q6G64",
    (10, 0): "FP8G128",
    (16, 0x1208): "HT4",
    (16, 0x1308): "HT4",
    (16, 0x1206): "HT3",
    (16, 0x1306): "HT3",
    (23, 128): "I4R",
}
HGN_ROTATED = {"HT4", "HT3", "I4R"}
EDITABLE_DTYPES = {"F32", "F16", "BF16", "Q4_0", "Q8_0", "Q8G64"}
FLOAT_DTYPES = {"F32", "F16", "BF16"}
GGML_LAYOUTS = {"Q4_0": (18, -8, 7), "Q8_0": (34, -128, 127)}
SAFETENSORS_WIDTHS = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
KNOWN_ENGINES = {
    "flash_serve",
    "flash_serve-dense27",
    "flash_serve-qwen4a3",
    "flash_serve-loom",
}
ALLOWED_HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"}
SPECIAL_MAPPINGS = {"[vvar]", "[vdso]", "[vsyscall]"}
FP16_MIN_SUBNORMAL = math.ldexp(1.0, -24)


class ProbeError(ValueError):
    """Structured probe error carrying a stable snake_case code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def slice_4k_ranges(addr: int, length: int) -> list[tuple[int, int]]:
    """Split [addr, addr + length) into chunks never crossing a 4096-byte page."""
    if type(addr) is not int or type(length) is not int or addr < 0 or length < 0:
        raise ValueError("addr and length must be non-negative integers")
    ranges: list[tuple[int, int]] = []
    remaining = length
    cursor = addr
    while remaining > 0:
        page_rem = PAGE_SIZE - (cursor % PAGE_SIZE)
        chunk = page_rem if remaining > page_rem else remaining
        ranges.append((cursor, chunk))
        cursor += chunk
        remaining -= chunk
    return ranges


def _align(offset: int, alignment: int = 64) -> int:
    return (offset + alignment - 1) & -alignment


def _xor32_bytes(payload: bytes) -> int:
    n = len(payload)
    if n == 0:
        return 0
    rem = n & 3
    if rem:
        payload = payload + b"\x00" * (4 - rem)
        n += 4 - rem
    v = int.from_bytes(payload, "little")
    bits = n * 8
    while bits > 32:
        half_words = ((bits // 32) + 1) // 2
        shift = half_words * 32
        v = (v & ((1 << shift) - 1)) ^ (v >> shift)
        bits = shift
    return v & 0xFFFFFFFF


def _xor32_file(fd: int, offset: int, length: int) -> int:
    acc = 0
    pos = 0
    chunk_size = 1 << 20
    while pos < length:
        take = min(chunk_size, length - pos)
        if pos + take < length:
            take &= ~3
        raw = os.pread(fd, take, offset + pos)
        if len(raw) != take:
            raise ProbeError("invalid_checkpoint", "truncated HGN tensor payload")
        acc ^= _xor32_bytes(raw)
        pos += take
    return acc


def _is_all_zero_file(fd: int, offset: int, length: int) -> bool:
    pos = 0
    chunk_size = 1 << 20
    while pos < length:
        take = min(chunk_size, length - pos)
        raw = os.pread(fd, take, offset + pos)
        if len(raw) != take:
            raise ProbeError("invalid_checkpoint", "truncated tensor payload on disk")
        if raw.strip(b"\x00"):
            return False
        pos += take
    return True


def _read_disk_bytes(path: str, offset: int, length: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        raw = os.pread(fd, length, offset)
    finally:
        os.close(fd)
    if len(raw) != length:
        raise ProbeError("io_error", f"short read from disk at offset {offset}")
    return raw


def _finite_float(value: Any, label: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProbeError("invalid_params", f"{label} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ProbeError("invalid_params", f"{label} must be a finite number") from exc
    if not math.isfinite(out):
        raise ProbeError("invalid_params", f"{label} must be a finite number")
    return out


def _strict_int(value: Any, label: str) -> int:
    if type(value) is not int:
        raise ProbeError("invalid_params", f"{label} must be an integer")
    return value


def _is_within(path: Path, roots: list[Path]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _parse_json_strict(raw: bytes, label: str) -> Any:
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, val in pairs:
            if key in obj:
                raise ProbeError("invalid_checkpoint", f"duplicate JSON key in {label}")
            obj[key] = val
        return obj

    def reject_nonfinite(token: str) -> Any:
        raise ProbeError("invalid_checkpoint", f"non-finite JSON constant {token} in {label}")

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_nonfinite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProbeError("invalid_checkpoint", f"invalid JSON in {label}: {exc}") from exc


def _read_stat_fields(proc_root: Path, pid: int) -> list[str]:
    stat_path = proc_root / str(pid) / "stat"
    try:
        text = stat_path.read_text(encoding="ascii")
    except OSError as exc:
        raise ProbeError("engine_restarted", f"cannot read {stat_path}: {exc}") from exc
    idx = text.rfind(")")
    if idx < 0:
        raise ProbeError("engine_restarted", f"malformed stat file for pid {pid}")
    fields = text[idx + 1 :].split()
    if len(fields) <= 19:
        raise ProbeError("engine_restarted", f"truncated stat file for pid {pid}")
    return fields


class MemoryBackend(Protocol):
    def read(self, addr: int, length: int) -> bytes: ...
    def write(self, addr: int, data: bytes) -> None: ...
    def writable_ranges(self) -> list[tuple[int, int]]: ...
    def identity_check(self) -> None: ...


class ProcMemBackend:
    """Real /proc/<pid>/mem backend with start_ticks verification and 4KB slicing."""

    handles_4k_slicing = True

    def __init__(
        self,
        pid: int,
        start_ticks: int | None = None,
        proc_root: Path = Path("/proc"),
    ) -> None:
        self.pid = _strict_int(pid, "pid")
        self.proc_root = Path(proc_root)
        self._scan_fd: int | None = None
        actual_ticks = int(_read_stat_fields(self.proc_root, self.pid)[19])
        if start_ticks is None:
            self.start_ticks = actual_ticks
        else:
            expected = _strict_int(start_ticks, "start_ticks")
            if actual_ticks != expected:
                raise ProbeError(
                    "engine_restarted",
                    f"pid {self.pid} start_ticks changed ({expected} != {actual_ticks})",
                )
            self.start_ticks = expected

    def identity_check(self) -> None:
        actual = int(_read_stat_fields(self.proc_root, self.pid)[19])
        if actual != self.start_ticks:
            raise ProbeError(
                "engine_restarted",
                f"pid {self.pid} start_ticks changed ({self.start_ticks} != {actual})",
            )

    def writable_ranges(self) -> list[tuple[int, int]]:
        maps_path = self.proc_root / str(self.pid) / "maps"
        ranges: list[tuple[int, int]] = []
        try:
            with maps_path.open("r", encoding="utf-8", errors="surrogateescape") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split(maxsplit=5)
                    if len(parts) < 2:
                        continue
                    addr_span, perms = parts[0], parts[1]
                    name = parts[5] if len(parts) >= 6 else ""
                    if name in SPECIAL_MAPPINGS:
                        continue
                    # Skip shared library / kernel object data segments; they never hold model weights.
                    if name.startswith(("/usr/", "/lib/", "/lib64/")) and (
                        ".so" in name or name.endswith((".co", ".hsaco"))
                    ):
                        continue
                    if len(perms) >= 2 and perms[0] == "r" and perms[1] == "w":
                        start_s, end_s = addr_span.split("-", 1)
                        start, end = int(start_s, 16), int(end_s, 16)
                        if end > start:
                            ranges.append((start, end))
        except OSError as exc:
            raise ProbeError("io_error", f"cannot read {maps_path}: {exc}") from exc
        return ranges

    @contextlib.contextmanager
    def open_scan(self) -> Iterator[None]:
        """Keep a single read-only /proc/<pid>/mem descriptor open across a VMA scan."""
        if self._scan_fd is not None:
            yield
            return
        mem_path = self.proc_root / str(self.pid) / "mem"
        fd: int | None = None
        try:
            fd = os.open(mem_path, os.O_RDONLY)
        except OSError:
            fd = None
        self._scan_fd = fd
        try:
            yield
        finally:
            self._scan_fd = None
            if fd is not None:
                os.close(fd)

    def scan_read(self, addr: int, length: int) -> bytes | None:
        """Fast read-only VMA scan helper; returns None if a device/MMIO VMA is unreadable."""
        if length <= 0:
            return b""
        if self._scan_fd is not None:
            try:
                data = os.pread(self._scan_fd, length, addr)
                if len(data) != length:
                    return None
                return data
            except OSError:
                return None
        mem_path = self.proc_root / str(self.pid) / "mem"
        try:
            fd = os.open(mem_path, os.O_RDONLY)
        except OSError:
            return None
        try:
            data = os.pread(fd, length, addr)
            if len(data) != length:
                return None
            return data
        except OSError:
            return None
        finally:
            os.close(fd)

    def read(self, addr: int, length: int) -> bytes:
        chunks = slice_4k_ranges(addr, length)
        if not chunks:
            return b""
        mem_path = self.proc_root / str(self.pid) / "mem"
        out = bytearray()
        try:
            fd = os.open(mem_path, os.O_RDONLY)
        except OSError as exc:
            raise ProbeError("io_error", f"cannot open {mem_path}: {exc}") from exc
        try:
            for chunk_addr, chunk_len in chunks:
                data = os.pread(fd, chunk_len, chunk_addr)
                if len(data) != chunk_len:
                    raise ProbeError("io_error", f"short mem read at 0x{chunk_addr:x}")
                out.extend(data)
        finally:
            os.close(fd)
        return bytes(out)

    def write(self, addr: int, data: bytes) -> None:
        self.identity_check()
        chunks = slice_4k_ranges(addr, len(data))
        if not chunks:
            return
        mem_path = self.proc_root / str(self.pid) / "mem"
        try:
            fd = os.open(mem_path, os.O_RDWR)
        except OSError as exc:
            raise ProbeError("io_error", f"cannot open {mem_path} rw: {exc}") from exc
        try:
            offset = 0
            for chunk_addr, chunk_len in chunks:
                piece = data[offset : offset + chunk_len]
                written = os.pwrite(fd, piece, chunk_addr)
                if written != chunk_len:
                    raise ProbeError("io_error", f"short mem write at 0x{chunk_addr:x}")
                offset += chunk_len
        finally:
            os.close(fd)


class MemoryFileBackend:
    """In-memory virtual-region backend for unit tests."""

    def __init__(self) -> None:
        self._regions: list[tuple[int, str, bytearray, str]] = []
        self.restarted = False
        self.crossed_page = False
        self.max_chunk_seen = 0

    def add_region(
        self,
        start: int,
        data: bytes | bytearray,
        perms: str = "rw-p",
        name: str = "",
    ) -> None:
        self._regions.append((start, perms, bytearray(data), name))

    def _record_access(self, addr: int, length: int) -> None:
        if length > self.max_chunk_seen:
            self.max_chunk_seen = length
        if length > PAGE_SIZE or (length > 0 and (addr // PAGE_SIZE) != ((addr + length - 1) // PAGE_SIZE)):
            self.crossed_page = True

    def _find_region(self, addr: int, length: int, writable: bool) -> tuple[int, bytearray]:
        end = addr + length
        for start, perms, buf, _ in self._regions:
            reg_end = start + len(buf)
            if start <= addr and end <= reg_end:
                if writable and not (len(perms) >= 2 and perms[0] == "r" and perms[1] == "w"):
                    raise ProbeError("readonly_mapping", f"region at 0x{addr:x} is not writable")
                if not writable and not (len(perms) >= 1 and perms[0] == "r"):
                    raise ProbeError("unreadable_mapping", f"region at 0x{addr:x} is not readable")
                return addr - start, buf
        raise ProbeError("unmapped_address", f"address range [0x{addr:x}, 0x{end:x}) not mapped")

    def identity_check(self) -> None:
        if self.restarted:
            raise ProbeError("engine_restarted", "mock engine restarted")

    def writable_ranges(self) -> list[tuple[int, int]]:
        return [
            (start, start + len(buf))
            for start, perms, buf, _ in self._regions
            if len(perms) >= 2 and perms[0] == "r" and perms[1] == "w"
        ]

    def read(self, addr: int, length: int) -> bytes:
        self._record_access(addr, length)
        chunks = slice_4k_ranges(addr, length)
        out = bytearray()
        for chunk_addr, chunk_len in chunks:
            off, buf = self._find_region(chunk_addr, chunk_len, writable=False)
            out.extend(buf[off : off + chunk_len])
        return bytes(out)

    def write(self, addr: int, data: bytes) -> None:
        self.identity_check()
        self._record_access(addr, len(data))
        chunks = slice_4k_ranges(addr, len(data))
        pos = 0
        for chunk_addr, chunk_len in chunks:
            off, buf = self._find_region(chunk_addr, chunk_len, writable=True)
            buf[off : off + chunk_len] = data[pos : pos + chunk_len]
            pos += chunk_len


def _backend_read(backend: MemoryBackend, addr: int, length: int) -> bytes:
    if length == 0:
        return b""
    if getattr(backend, "handles_4k_slicing", False):
        piece = backend.read(addr, length)
        if len(piece) != length:
            raise ProbeError("io_error", f"short backend read at 0x{addr:x}")
        return piece
    chunks = slice_4k_ranges(addr, length)
    out = bytearray()
    for chunk_addr, chunk_len in chunks:
        piece = backend.read(chunk_addr, chunk_len)
        if len(piece) != chunk_len:
            raise ProbeError("io_error", f"short backend read at 0x{chunk_addr:x}")
        out.extend(piece)
    return bytes(out)


def _backend_write(backend: MemoryBackend, addr: int, data: bytes) -> None:
    if not data:
        return
    if getattr(backend, "handles_4k_slicing", False):
        backend.write(addr, data)
        return
    chunks = slice_4k_ranges(addr, len(data))
    backend.identity_check()
    pos = 0
    for chunk_addr, chunk_len in chunks:
        backend.write(chunk_addr, data[pos : pos + chunk_len])
        pos += chunk_len


@dataclass(frozen=True)
class EngineIdentity:
    pid: int
    start_ticks: int
    exe: str
    cmdline: list[str]
    engine_kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "start_ticks": self.start_ticks,
            "exe": self.exe,
            "cmdline": self.cmdline,
            "engine_kind": self.engine_kind,
        }


def discover_engine(proc_root: Path = Path("/proc")) -> EngineIdentity:
    """Discover a unique running Halogen flash_serve engine under proc_root."""
    root = Path(proc_root)
    matches: list[EngineIdentity] = []
    try:
        entries = os.listdir(root)
    except OSError as exc:
        raise ProbeError("io_error", f"cannot list {root}: {exc}") from exc
    for entry in entries:
        if not entry.isdigit():
            continue
        pid_dir = root / entry
        try:
            exe = os.readlink(pid_dir / "exe")
        except OSError:
            continue
        basename = os.path.basename(exe)
        if basename not in KNOWN_ENGINES:
            continue
        try:
            raw_cmd = (pid_dir / "cmdline").read_bytes()
            cmdline = [p.decode("utf-8", errors="replace") for p in raw_cmd.split(b"\0") if p]
            fields = _read_stat_fields(root, int(entry))
            start_ticks = int(fields[19])
        except (OSError, ProbeError, ValueError):
            continue
        matches.append(
            EngineIdentity(
                pid=int(entry),
                start_ticks=start_ticks,
                exe=exe,
                cmdline=cmdline,
                engine_kind=basename,
            )
        )
    if not matches:
        raise ProbeError("engine_not_found", "no recognized flash_serve process found")
    if len(matches) > 1:
        raise ProbeError("multiple_engines", f"expected one flash_serve process, found {len(matches)}")
    return matches[0]


@dataclass
class TensorRecord:
    name: str
    shape: tuple[int, ...]
    dtype: str
    byte_length: int
    source_file: str
    source_offset: int
    editable: bool
    reason: str | None = None
    mapped: bool = False
    vaddr: int | None = None
    checksum: int | None = None
    disk_path: str | None = None


def _hgn_ascii(raw: bytes) -> str:
    value = raw.rstrip(b"\0")
    if not value or len(value) >= len(raw) or any(not (32 <= c <= 126) for c in value):
        raise ProbeError("invalid_checkpoint", "invalid HGN ASCII field")
    return value.decode("ascii")


def _hgn_auxiliary(name: str) -> bool:
    return name.endswith((".suh", ".svh", ".mlp.experts.su"))


def _hgn_packed_size(label: str, shape: tuple[int, ...], name: str) -> int:
    n = math.prod(shape[:-1]) if len(shape) > 1 else 1
    k = shape[-1]
    if label == "Q4CP":
        if k % 32 != 0:
            raise ProbeError("invalid_checkpoint", f"invalid HGN Q4CP row width for {name}")
        return 64 + _align(n * k // 2) + n * _align(k // 16, 16)
    if label in {"Q8G64", "Q6G64"}:
        if k % 64 != 0:
            raise ProbeError("invalid_checkpoint", f"invalid HGN group row width for {name}")
        return n * (k + k // 16 if label == "Q8G64" else _align(k // 16 * 13, 16))
    if label == "FP8G128":
        if len(shape) != 3 or k != 160:
            raise ProbeError("invalid_checkpoint", f"invalid HGN FP8G128 shape for {name}")
        return _align(n * k) + 4
    if not name.endswith(".weight") or len(shape) not in (2, 3) or shape[-2] % 128 != 0 or k % 128 != 0:
        raise ProbeError("invalid_checkpoint", f"invalid HGN rotated tensor shape for {name}")
    if label == "I4R":
        if len(shape) != 3:
            raise ProbeError("invalid_checkpoint", f"invalid HGN I4R shape for {name}")
        return n * k // 2 + n * k // 64
    return n * k * (4 if label == "HT4" else 3) // 8


def _hgn_check_rotation(records: list[TensorRecord]) -> None:
    by_name = {rec.name: rec for rec in records}
    used: set[str] = set()
    for rec in records:
        if rec.dtype not in HGN_ROTATED:
            continue
        base = rec.name.removesuffix(".weight")
        expert = len(rec.shape) == 3
        if expert and not base.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            raise ProbeError("invalid_checkpoint", f"invalid HGN rotated expert role: {rec.name}")
        gate_up = expert and base.endswith(".gate_up_proj")
        su = base.removesuffix(".gate_up_proj") + ".su" if gate_up else base + ".suh"
        if su not in by_name:
            for suffix in (".shared_expert.gate_proj", ".shared_expert.up_proj"):
                if base.endswith(suffix):
                    su = base.removesuffix(suffix) + ".experts.su"
        ht_experts = rec.shape[0] if expert and rec.dtype != "I4R" else 1
        for companion, size in (
            (su, rec.shape[-1] * (1 if gate_up else ht_experts)),
            (base + ".svh", rec.shape[-2] * ht_experts),
        ):
            vec = by_name.get(companion)
            if (
                vec is None
                or not _hgn_auxiliary(companion)
                or vec.dtype != "F16"
                or math.prod(vec.shape) != size
            ):
                raise ProbeError("invalid_checkpoint", f"invalid HGN rotation companion: {companion}")
            used.add(companion)
    if {rec.name for rec in records if _hgn_auxiliary(rec.name)} != used:
        raise ProbeError("invalid_checkpoint", "unreferenced HGN rotation companion")


def _all_zero_span(fd: int, start: int, end: int) -> bool:
    if end <= start:
        return True
    return _is_all_zero_file(fd, start, end - start)


def parse_hgn_v2(path: Path) -> list[TensorRecord]:
    """Parse and checksum-verify a native HGN v2 checkpoint file."""
    target = Path(path)
    resolved = target.resolve()
    try:
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ProbeError("invalid_checkpoint", f"cannot open HGN file: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < HGN_HEADER.size:
            raise ProbeError("invalid_checkpoint", "invalid or truncated HGN file")
        file_size = st.st_size
        hdr = os.pread(fd, HGN_HEADER.size, 0)
        magic, version, count, table, base, size, identity = HGN_HEADER.unpack(hdr)
        if magic != b"HGN1" or version != 2:
            raise ProbeError("invalid_checkpoint", "expected native HGN version 2")
        _hgn_ascii(identity)
        if not (0 < count <= HGN_MAX_TENSORS) or table != HGN_HEADER.size or size != file_size:
            raise ProbeError("invalid_checkpoint", "invalid HGN header bounds")
        table_end = table + count * HGN_ENTRY.size
        if base != _align(table_end) or base >= size or not _all_zero_span(fd, table_end, base):
            raise ProbeError("invalid_checkpoint", "invalid HGN table extent or padding")
        table_raw = os.pread(fd, count * HGN_ENTRY.size, table)
        if len(table_raw) != count * HGN_ENTRY.size:
            raise ProbeError("invalid_checkpoint", "truncated HGN entry table")

        records: list[TensorRecord] = []
        names: set[str] = set()
        end = table_end
        start = base
        for i in range(count):
            raw_name, store, rank, *fields = HGN_ENTRY.unpack_from(table_raw, i * HGN_ENTRY.size)
            name = _hgn_ascii(raw_name)
            if name in names:
                raise ProbeError("invalid_checkpoint", f"duplicate HGN tensor: {name}")
            names.add(name)
            dims = tuple(fields[:4])
            offset, length, checksum, variant = fields[4:]
            if not (1 <= rank <= 4) or any(d <= 0 for d in dims[:rank]) or any(dims[rank:]):
                raise ProbeError("invalid_checkpoint", f"invalid HGN shape for {name}")
            shape = dims[:rank]
            elements = math.prod(shape)
            if offset != start or length == 0 or length > size - offset:
                raise ProbeError("invalid_checkpoint", f"invalid HGN tensor extent for {name}")
            if not _all_zero_span(fd, end, offset):
                raise ProbeError("invalid_checkpoint", f"nonzero HGN alignment padding before {name}")
            key = (store, variant)
            if key in HGN_FLOATS:
                dtype, width = HGN_FLOATS[key]
                wanted = elements * width
                if _hgn_auxiliary(name):
                    if dtype != "F16":
                        raise ProbeError("invalid_checkpoint", f"HGN companion must be F16: {name}")
                    editable, reason = False, "Rotation companion is read-only"
                elif name.endswith(".weight"):
                    editable, reason = True, None
                else:
                    editable, reason = False, "Non-weight HGN tensor is read-only"
            elif key == (4, 0):
                dtype, wanted = "I64", elements * 8
                editable, reason = False, "Integer metadata is read-only"
            else:
                dtype = HGN_PACKED.get(key)
                if dtype is None:
                    raise ProbeError("invalid_checkpoint", f"unsupported HGN store {store}/{variant}")
                if _hgn_auxiliary(name):
                    raise ProbeError("invalid_checkpoint", f"HGN companion must be F16: {name}")
                wanted = _hgn_packed_size(dtype, shape, name)
                if dtype == "Q8G64" and name.endswith(".weight"):
                    editable, reason = True, None
                else:
                    editable, reason = False, f"Packed HGN store {dtype} is read-only"
            if length != wanted:
                raise ProbeError("invalid_checkpoint", f"HGN size mismatch for {name}")
            end = offset + length
            if _xor32_file(fd, offset, length) != checksum:
                raise ProbeError("invalid_checkpoint", f"HGN checksum mismatch for {name}")
            records.append(
                TensorRecord(
                    name=name,
                    shape=shape,
                    dtype=dtype,
                    byte_length=length,
                    source_file=target.name,
                    source_offset=offset,
                    editable=editable,
                    reason=reason,
                    checksum=checksum,
                    disk_path=str(resolved),
                )
            )
            start = _align(end)
        if size not in (end, start) or not _all_zero_span(fd, end, size):
            raise ProbeError("invalid_checkpoint", "invalid HGN trailing extent or padding")
        _hgn_check_rotation(records)
        return records
    finally:
        os.close(fd)


def _extract_dtype_hints(obj: Any) -> dict[str, dict[str, Any]]:
    hints: dict[str, dict[str, Any]] = {}
    if not isinstance(obj, dict):
        return hints
    for key in ("tensor_dtypes", "quant", "quantization", "dtypes", "brewery.tensor_types"):
        sub = obj.get(key)
        if isinstance(sub, str):
            try:
                sub = _parse_json_strict(sub.encode("utf-8"), key)
            except ProbeError:
                continue
        if isinstance(sub, dict):
            for tname, spec in sub.items():
                if isinstance(spec, str):
                    hints[tname] = {"dtype": spec.upper()}
                elif isinstance(spec, dict) and isinstance(spec.get("dtype"), str):
                    hints[tname] = {
                        "dtype": spec["dtype"].upper(),
                        "shape": spec.get("shape"),
                    }
    return hints


def _verify_u8_packed_dtype(
    name: str,
    raw_shape: tuple[int, ...],
    byte_length: int,
    hint: dict[str, Any] | None,
) -> tuple[str, tuple[int, ...], bool, str | None]:
    if not hint:
        return "U8", raw_shape, False, "Unverified U8 tensor is read-only"
    declared = hint.get("dtype", "").upper()
    if declared not in {"Q4_0", "Q8_0", "Q8G64"}:
        return "U8", raw_shape, False, f"Unsupported packed U8 dtype {declared or 'unknown'}"
    logical_raw = hint.get("shape")
    if logical_raw is not None:
        if (
            not isinstance(logical_raw, list)
            or not logical_raw
            or not all(type(d) is int and d > 0 for d in logical_raw)
        ):
            return "U8", raw_shape, False, "Invalid logical shape metadata for packed U8 tensor"
        logical = tuple(logical_raw)
        cols = logical[-1]
        elements = math.prod(logical)
        if declared in GGML_LAYOUTS:
            block_bytes = GGML_LAYOUTS[declared][0]
            if cols % 32 != 0 or byte_length != (elements // 32) * block_bytes:
                return "U8", raw_shape, False, f"Packed U8 byte length mismatches {declared} shape"
            return declared, logical, True, None
        rows = math.prod(logical[:-1]) if len(logical) > 1 else 1
        if cols % 64 != 0 or byte_length != rows * (cols + cols // 16):
            return "U8", raw_shape, False, "Packed U8 byte length mismatches Q8G64 shape"
        return "Q8G64", logical, True, None
    # Derive logical shape from packed byte row width when explicit shape is absent.
    if declared in GGML_LAYOUTS and raw_shape:
        block_bytes = GGML_LAYOUTS[declared][0]
        if raw_shape[-1] % block_bytes == 0:
            logical = raw_shape[:-1] + ((raw_shape[-1] // block_bytes) * 32,)
            return declared, logical, True, None
    return "U8", raw_shape, False, f"Cannot verify packed U8 layout for {declared}"


def _parse_safetensors_file(
    file_path: Path,
    source_file: str,
    pkg_hints: dict[str, dict[str, Any]],
) -> list[TensorRecord]:
    resolved = file_path.resolve()
    try:
        fd = os.open(file_path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ProbeError("path_traversal", f"cannot open safetensors file without symlink: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < 8:
            raise ProbeError("invalid_checkpoint", f"invalid safetensors file: {source_file}")
        file_size = st.st_size
        (header_len,) = struct.unpack("<Q", os.pread(fd, 8, 0))
        if header_len == 0 or header_len > min(SAFETENSORS_MAX_HEADER, file_size - 8):
            raise ProbeError("invalid_checkpoint", f"invalid safetensors header length: {source_file}")
        header_raw = os.pread(fd, header_len, 8)
        if len(header_raw) != header_len:
            raise ProbeError("invalid_checkpoint", f"truncated safetensors header: {source_file}")
        header = _parse_json_strict(header_raw, source_file)
        if not isinstance(header, dict):
            raise ProbeError("invalid_checkpoint", f"safetensors header must be object: {source_file}")
        meta = header.pop("__metadata__", None)
        hints = dict(pkg_hints)
        if meta is not None:
            if not isinstance(meta, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in meta.items()
            ):
                raise ProbeError("invalid_checkpoint", f"invalid __metadata__ in {source_file}")
            hints.update(_extract_dtype_hints(meta))
            for k, v in meta.items():
                if k.endswith(".dtype"):
                    hints.setdefault(k.removesuffix(".dtype"), {"dtype": v.upper()})

        data_base = 8 + header_len
        data_size = file_size - data_base
        spans: list[tuple[int, int, str]] = []
        records: list[TensorRecord] = []
        for name, entry in header.items():
            if not isinstance(name, str) or not name or not isinstance(entry, dict):
                raise ProbeError("invalid_checkpoint", f"invalid safetensors entry in {source_file}")
            raw_dtype = entry.get("dtype")
            shape_list = entry.get("shape")
            offsets = entry.get("data_offsets")
            if (
                raw_dtype not in SAFETENSORS_WIDTHS
                or not isinstance(shape_list, list)
                or not all(type(d) is int and d >= 0 for d in shape_list)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(type(x) is int for x in offsets)
            ):
                raise ProbeError("invalid_checkpoint", f"invalid tensor descriptor for {name}")
            start, end = offsets
            if not (0 <= start <= end <= data_size):
                raise ProbeError("invalid_checkpoint", f"out-of-bounds tensor offsets for {name}")
            byte_len = end - start
            elements = math.prod(shape_list) if shape_list else 1
            if byte_len != elements * SAFETENSORS_WIDTHS[raw_dtype]:
                raise ProbeError("invalid_checkpoint", f"tensor byte size mismatch for {name}")
            spans.append((start, end, name))
            raw_shape = tuple(shape_list)
            if raw_dtype in FLOAT_DTYPES:
                dtype, shape, editable, reason = raw_dtype, raw_shape, True, None
            elif raw_dtype == "U8":
                dtype, shape, editable, reason = _verify_u8_packed_dtype(
                    name, raw_shape, byte_len, hints.get(name)
                )
            else:
                dtype, shape, editable, reason = (
                    raw_dtype,
                    raw_shape,
                    False,
                    f"Unsupported Loom dtype {raw_dtype} is read-only",
                )
            records.append(
                TensorRecord(
                    name=name,
                    shape=shape,
                    dtype=dtype,
                    byte_length=byte_len,
                    source_file=source_file,
                    source_offset=data_base + start,
                    editable=editable,
                    reason=reason,
                    disk_path=str(resolved),
                )
            )
        spans.sort()
        prev_end = 0
        for start, end, name in spans:
            if start < prev_end:
                raise ProbeError("invalid_checkpoint", f"overlapping safetensors offsets for {name}")
            prev_end = end
        return records
    finally:
        os.close(fd)


def parse_loom_package(pkg_dir: Path, approved_roots: list[Path]) -> list[TensorRecord]:
    """Parse a Loom package directory while rejecting traversal and escaping symlinks."""
    if not approved_roots:
        raise ProbeError("path_traversal", "approved_roots must not be empty")
    raw_pkg = Path(pkg_dir)
    if ".." in raw_pkg.parts:
        raise ProbeError("path_traversal", "parent traversal in Loom package path")
    roots = [Path(r).resolve() for r in approved_roots]
    resolved_pkg = raw_pkg.resolve()
    if not _is_within(resolved_pkg, roots):
        raise ProbeError("path_traversal", f"Loom package {resolved_pkg} is outside approved roots")
    if not resolved_pkg.is_dir():
        raise ProbeError("invalid_checkpoint", f"Loom package directory not found: {resolved_pkg}")

    model_json_path = resolved_pkg / "model.json"
    if model_json_path.is_symlink():
        raise ProbeError("path_traversal", "model.json must not be a symlink")
    try:
        fd = os.open(model_json_path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ProbeError("invalid_checkpoint", f"cannot open model.json: {exc}") from exc
    try:
        with os.fdopen(fd, "rb") as fh:
            model_raw = fh.read()
    except OSError as exc:
        raise ProbeError("invalid_checkpoint", f"cannot read model.json: {exc}") from exc
    model_meta = _parse_json_strict(model_raw, "model.json")
    if not isinstance(model_meta, dict):
        raise ProbeError("invalid_checkpoint", "model.json must contain a JSON object")
    pkg_hints = _extract_dtype_hints(model_meta)

    param_dir = resolved_pkg / "parameter"
    if param_dir.is_symlink():
        raise ProbeError("path_traversal", "parameter directory must not be a symlink")
    if not param_dir.is_dir():
        raise ProbeError("invalid_checkpoint", "Loom package missing parameter/ directory")

    st_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(param_dir, followlinks=False):
        cur_dir = Path(dirpath)
        for dname in sorted(dirnames):
            candidate_dir = cur_dir / dname
            if candidate_dir.is_symlink():
                raise ProbeError("path_traversal", f"symlink directory rejected: {dname}")
            if not _is_within(candidate_dir.resolve(), [resolved_pkg]):
                raise ProbeError("path_traversal", f"directory escapes package root: {dname}")
        for fname in sorted(filenames):
            candidate = cur_dir / fname
            if candidate.is_symlink():
                raise ProbeError("path_traversal", f"symlink rejected in parameter/: {fname}")
            if not _is_within(candidate.resolve(), [resolved_pkg]):
                raise ProbeError("path_traversal", f"file escapes package root: {fname}")
            if candidate.suffix == ".safetensors":
                st_files.append(candidate)

    records: list[TensorRecord] = []
    seen_names: set[str] = set()
    for st_path in sorted(st_files):
        rel = st_path.relative_to(resolved_pkg).as_posix()
        for rec in _parse_safetensors_file(st_path, rel, pkg_hints):
            if rec.name in seen_names:
                raise ProbeError("invalid_checkpoint", f"duplicate Loom tensor name: {rec.name}")
            seen_names.add(rec.name)
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Codecs: F32, F16, BF16, Q4_0, Q8_0, Q8G64
# ---------------------------------------------------------------------------


def _encode_f32(value: float) -> bytes:
    v = _finite_float(value)
    try:
        raw = struct.pack("<f", v)
    except OverflowError as exc:
        raise ProbeError("overflow", "value outside finite F32 range") from exc
    if not math.isfinite(struct.unpack("<f", raw)[0]):
        raise ProbeError("overflow", "value rounded to non-finite F32")
    return raw


def _encode_f16(value: float) -> bytes:
    v = _finite_float(value)
    try:
        raw = struct.pack("<e", v)
    except OverflowError as exc:
        raise ProbeError("overflow", "value outside finite F16 range") from exc
    if not math.isfinite(struct.unpack("<e", raw)[0]):
        raise ProbeError("overflow", "value rounded to non-finite F16")
    return raw


def _encode_bf16(value: float) -> bytes:
    v = _finite_float(value)
    if v == 0.0:
        return struct.pack("<f", v)[2:]
    absolute = abs(v)
    exponent = max(math.frexp(absolute)[1] - 1, -126)
    if exponent > 127:
        raise ProbeError("overflow", "value outside finite BF16 range")
    rounded = math.ldexp(round(math.ldexp(absolute, 7 - exponent)), exponent - 7)
    rounded = math.copysign(rounded, v)
    try:
        raw = struct.pack("<f", rounded)
    except OverflowError as exc:
        raise ProbeError("overflow", "value outside finite BF16 range") from exc
    if not math.isfinite(struct.unpack("<f", raw)[0]):
        raise ProbeError("overflow", "value rounded to non-finite BF16")
    return raw[2:]


def _decode_bf16_raw(raw: bytes) -> float:
    return struct.unpack("<f", b"\0\0" + raw)[0]


def _f16_round(value: float) -> float:
    return struct.unpack("<e", _encode_f16(value))[0]


def _decode_q4_0_block(block: bytes) -> list[float]:
    (scale,) = struct.unpack_from("<e", block, 0)
    if not math.isfinite(scale):
        raise ProbeError("invalid_checkpoint", "non-finite Q4_0 block scale")
    out = [0.0] * 32
    for i in range(16):
        b = block[2 + i]
        out[i] = ((b & 0x0F) - 8) * scale
        out[i + 16] = (((b >> 4) & 0x0F) - 8) * scale
    return out


def _encode_q4_0_block(values: list[float]) -> bytes:
    amax = 0.0
    max_signed = 0.0
    for v in values:
        fv = _finite_float(v)
        av = abs(fv)
        if av > amax:
            amax = av
            max_signed = fv
    if amax == 0.0:
        return struct.pack("<e", 0.0) + bytes([0x88] * 16)
    scale = _f16_round(max_signed / -8.0)
    if scale == 0.0:
        scale = math.copysign(FP16_MIN_SUBNORMAL, max_signed / -8.0)
    nibbles = bytearray(16)
    for i in range(16):
        q0 = max(-8, min(7, round(values[i] / scale))) + 8
        q1 = max(-8, min(7, round(values[i + 16] / scale))) + 8
        nibbles[i] = q0 | (q1 << 4)
    return struct.pack("<e", scale) + bytes(nibbles)


def _decode_q8_0_block(block: bytes) -> list[float]:
    (scale,) = struct.unpack_from("<e", block, 0)
    if not math.isfinite(scale):
        raise ProbeError("invalid_checkpoint", "non-finite Q8_0 block scale")
    codes = struct.unpack_from("32b", block, 2)
    return [c * scale for c in codes]


def _encode_q8_0_block(values: list[float]) -> bytes:
    amax = max(abs(_finite_float(v)) for v in values)
    if amax == 0.0:
        return struct.pack("<e", 0.0) + bytes(32)
    scale = _f16_round(amax / 127.0)
    if scale == 0.0:
        scale = FP16_MIN_SUBNORMAL
    codes = [max(-128, min(127, round(v / scale))) for v in values]
    return struct.pack("<e32b", scale, *codes)


def _q8g64_decode_value(code: int, scale: float, bias: float) -> float:
    return struct.unpack("<f", struct.pack("<f", code * scale + bias))[0]


def _decode_q8g64_group(codes: bytes, scale: float, bias: float) -> list[float]:
    if not math.isfinite(scale) or scale < 0 or not math.isfinite(bias):
        raise ProbeError("invalid_checkpoint", "invalid Q8G64 affine parameters")
    return [_q8g64_decode_value(c, scale, bias) for c in codes]


def _encode_q8g64_group(values: list[float]) -> tuple[bytes, bytes]:
    checked = [_finite_float(v) for v in values]
    vmin = min(checked)
    vmax = max(checked)
    bias = _f16_round(vmin)
    if vmax == vmin:
        return bytes(64), struct.pack("<ee", 0.0, bias)
    span = vmax - bias
    if span <= 0.0:
        scale = FP16_MIN_SUBNORMAL
    else:
        scale = _f16_round(span / 255.0)
        if scale == 0.0:
            scale = FP16_MIN_SUBNORMAL
    codes = bytes(max(0, min(255, round((v - bias) / scale))) for v in checked)
    return codes, struct.pack("<ee", scale, bias)


def _shape_rows_cols(shape: tuple[int, ...]) -> tuple[int, int]:
    if not shape:
        return 1, 1
    if len(shape) == 1:
        return 1, shape[0]
    return math.prod(shape[:-1]), shape[-1]


def decode_tensor_bytes(dtype: str, shape: tuple[int, ...], raw: bytes) -> list[float]:
    """Decode an entire editable tensor payload into row-major Python floats."""
    if dtype == "F32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "BF16":
        return [_decode_bf16_raw(raw[i : i + 2]) for i in range(0, len(raw), 2)]
    if dtype == "Q4_0":
        out: list[float] = []
        for off in range(0, len(raw), 18):
            out.extend(_decode_q4_0_block(raw[off : off + 18]))
        return out
    if dtype == "Q8_0":
        out = []
        for off in range(0, len(raw), 34):
            out.extend(_decode_q8_0_block(raw[off : off + 34]))
        return out
    if dtype == "Q8G64":
        rows, cols = _shape_rows_cols(shape)
        stride = cols + cols // 16
        groups = cols // 64
        out = []
        for r in range(rows):
            row_off = r * stride
            for g in range(groups):
                scale, bias = struct.unpack_from("<ee", raw, row_off + cols + 4 * g)
                out.extend(_decode_q8g64_group(raw[row_off + 64 * g : row_off + 64 * (g + 1)], scale, bias))
        return out
    raise ProbeError("unsupported_dtype", f"cannot decode dtype {dtype}")


def encode_tensor_values(dtype: str, shape: tuple[int, ...], values: list[float]) -> bytes:
    """Encode row-major Python floats into a tensor payload in its native dtype."""
    if dtype == "F32":
        return b"".join(_encode_f32(v) for v in values)
    if dtype == "F16":
        return b"".join(_encode_f16(v) for v in values)
    if dtype == "BF16":
        return b"".join(_encode_bf16(v) for v in values)
    if dtype == "Q4_0":
        out = bytearray()
        for off in range(0, len(values), 32):
            out.extend(_encode_q4_0_block(values[off : off + 32]))
        return bytes(out)
    if dtype == "Q8_0":
        out = bytearray()
        for off in range(0, len(values), 32):
            out.extend(_encode_q8_0_block(values[off : off + 32]))
        return bytes(out)
    if dtype == "Q8G64":
        rows, cols = _shape_rows_cols(shape)
        groups = cols // 64
        out = bytearray()
        for r in range(rows):
            row_vals = values[r * cols : (r + 1) * cols]
            code_buf = bytearray()
            meta_buf = bytearray()
            for g in range(groups):
                codes, meta = _encode_q8g64_group(row_vals[64 * g : 64 * (g + 1)])
                code_buf.extend(codes)
                meta_buf.extend(meta)
            out.extend(code_buf)
            out.extend(meta_buf)
        return bytes(out)
    raise ProbeError("unsupported_dtype", f"cannot encode dtype {dtype}")


def _ggml_fixed_scale_edit(
    block: bytes,
    ggml_type: str,
    index: int,
    op: str,
    value: float,
) -> tuple[bytes, float, float, float]:
    _, minimum, maximum = GGML_LAYOUTS[ggml_type]
    (scale,) = struct.unpack_from("<e", block, 0)
    if not math.isfinite(scale):
        raise ProbeError("invalid_checkpoint", f"non-finite {ggml_type} block scale")
    if ggml_type == "Q4_0":
        byte_index = 2 + (index % 16)
        shift = 4 if index >= 16 else 0
        old_code = ((block[byte_index] >> shift) & 0x0F) - 8
    else:
        byte_index = 2 + index
        shift = 0
        (old_code,) = struct.unpack_from("b", block, byte_index)
    before = old_code * scale
    target = value if op == "set_scalar" else before + value
    if not math.isfinite(target):
        raise ProbeError("invalid_params", "requested scalar value must be finite")
    lo, hi = minimum * scale, maximum * scale
    if not min(lo, hi) <= target <= max(lo, hi):
        raise ProbeError(
            "out_of_range",
            f"target {target} is outside fixed-scale {ggml_type} range [{min(lo, hi)}, {max(lo, hi)}]",
        )
    if target == before:
        return block, before, target, before
    lower = math.floor(target / scale)
    midpoint = (lower + 0.5) * scale
    if target == midpoint:
        new_code = lower + (lower & 1)
    else:
        new_code = lower + ((target > midpoint) if scale > 0 else (target < midpoint))
    new_code = max(minimum, min(maximum, new_code))
    if ggml_type == "Q4_0":
        new_byte = (block[byte_index] & ~(0x0F << shift)) | ((new_code + 8) << shift)
    else:
        new_byte = new_code & 0xFF
    new_block = block[:byte_index] + bytes((new_byte,)) + block[byte_index + 1 :]
    return new_block, before, target, new_code * scale


def _q8g64_fixed_scale_edit(
    code: int,
    scale: float,
    bias: float,
    op: str,
    value: float,
) -> tuple[int, float, float, float]:
    if not math.isfinite(scale) or scale < 0 or not math.isfinite(bias):
        raise ProbeError("invalid_checkpoint", "invalid Q8G64 affine parameters")
    if scale == 0.0:
        raise ProbeError("zero_scale", "Q8G64 fixed-scale editing requires positive scale")
    before = _q8g64_decode_value(code, scale, bias)
    target = value if op == "set_scalar" else before + value
    if not math.isfinite(target):
        raise ProbeError("invalid_params", "requested scalar value must be finite")
    lo = _q8g64_decode_value(0, scale, bias)
    hi = _q8g64_decode_value(255, scale, bias)
    if not lo <= target <= hi:
        raise ProbeError("out_of_range", f"target {target} is outside fixed-scale Q8G64 range [{lo}, {hi}]")
    new_code = min(range(256), key=lambda c: (abs(_q8g64_decode_value(c, scale, bias) - target), c % 2))
    after = _q8g64_decode_value(new_code, scale, bias)
    return new_code, before, target, after


# ---------------------------------------------------------------------------
# Linear algebra helpers (pure stdlib)
# ---------------------------------------------------------------------------


def _l2_norm(vals: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vals))


def _normalize(vals: list[float]) -> list[float]:
    norm = _l2_norm(vals)
    if norm == 0.0 or not math.isfinite(norm):
        raise ProbeError("zero_vector", "cannot normalize a zero vector")
    return [v / norm for v in vals]


def _derive_top_svd(
    values: list[float], rows: int, cols: int, iterations: int = 25
) -> tuple[list[float], float, list[float]]:
    if rows <= 0 or cols <= 0 or len(values) != rows * cols:
        raise ProbeError("shape_mismatch", "invalid matrix dimensions for top_svd")
    # Deterministic non-uniform start vector avoids canceling symmetric rows.
    v = _normalize([math.sin(c + 1.0) + 1.5 for c in range(cols)])
    u = [0.0] * rows
    sigma = 0.0
    for _ in range(iterations):
        u_raw = [0.0] * rows
        for r in range(rows):
            row_off = r * cols
            acc = 0.0
            for c in range(cols):
                acc += values[row_off + c] * v[c]
            u_raw[r] = acc
        sigma = _l2_norm(u_raw)
        if sigma == 0.0:
            raise ProbeError("zero_vector", "cannot compute top_svd of an all-zero tensor")
        u = [x / sigma for x in u_raw]
        v_raw = [0.0] * cols
        for r in range(rows):
            row_off = r * cols
            ur = u[r]
            for c in range(cols):
                v_raw[c] += values[row_off + c] * ur
        v_norm = _l2_norm(v_raw)
        if v_norm == 0.0:
            raise ProbeError("zero_vector", "cannot compute top_svd of an all-zero tensor")
        v = [x / v_norm for x in v_raw]
        sigma = v_norm
    return u, sigma, v


def _diff_patches(old_raw: bytes, new_raw: bytes) -> list[tuple[int, bytes]]:
    if len(old_raw) != len(new_raw):
        raise ProbeError("internal_error", "tensor byte length changed during edit")
    n = len(old_raw)
    if old_raw == new_raw:
        return []
    if n <= PAGE_SIZE:
        patches: list[tuple[int, bytes]] = []
        i = 0
        while i < n:
            if old_raw[i] == new_raw[i]:
                i += 1
                continue
            start = i
            i += 1
            while i < n and old_raw[i] != new_raw[i]:
                i += 1
            patches.append((start, new_raw[start:i]))
        return patches
    # For multi-page tensors, coalesce contiguous dirty 4KB pages so bulk BF16/F16 edits
    # do not explode into millions of 1-byte JSON patches and /proc/<pid>/mem writes.
    patches = []
    pos = 0
    while pos < n:
        end = min(n, pos + PAGE_SIZE)
        if old_raw[pos:end] == new_raw[pos:end]:
            pos = end
            continue
        run_start = pos
        pos = end
        while pos < n:
            blk_end = min(n, pos + PAGE_SIZE)
            if old_raw[pos:blk_end] == new_raw[pos:blk_end]:
                break
            pos = blk_end
        run_end = pos
        # Trim exact leading/trailing unchanged bytes at the run boundaries.
        while run_start < run_end and old_raw[run_start] == new_raw[run_start]:
            run_start += 1
        while run_end > run_start and old_raw[run_end - 1] == new_raw[run_end - 1]:
            run_end -= 1
        patches.append((run_start, new_raw[run_start:run_end]))
    return patches


def _edit_metrics(
    before: list[float], requested: list[float], after: list[float]
) -> tuple[float, float, float]:
    req_sq = 0.0
    sto_sq = 0.0
    max_err = 0.0
    for b, req, a in zip(before, requested, after):
        dr = req - b
        da = a - b
        req_sq += dr * dr
        sto_sq += da * da
        err = abs(a - req)
        if err > max_err:
            max_err = err
    return math.sqrt(req_sq), math.sqrt(sto_sq), max_err


# ---------------------------------------------------------------------------
# LiveProbeSession
# ---------------------------------------------------------------------------


def _find_nonzero_anchor_offset(fd: int, base_offset: int, length: int, alen: int) -> int | None:
    """Return an offset in [0, length - alen] whose alen-byte window is non-zero, or None if all-zero."""
    if alen <= 0 or length <= 0:
        return None
    if length <= alen:
        raw = os.pread(fd, length, base_offset)
        if len(raw) != length:
            raise ProbeError("invalid_checkpoint", "truncated tensor payload on disk")
        return 0 if raw.strip(b"\x00") else None
    first = os.pread(fd, alen, base_offset)
    if len(first) != alen:
        raise ProbeError("invalid_checkpoint", "truncated tensor payload on disk")
    if first.strip(b"\x00"):
        return 0
    pos = alen
    chunk_size = 1 << 20
    while pos < length:
        take = min(chunk_size, length - pos)
        raw = os.pread(fd, take, base_offset + pos)
        if len(raw) != take:
            raise ProbeError("invalid_checkpoint", "truncated tensor payload on disk")
        stripped = raw.lstrip(b"\x00")
        if stripped:
            idx = len(raw) - len(stripped)
            off = min(pos + idx, length - alen)
            # Prefer 64-byte alignment (then 16-byte) when the aligned window covers the non-zero byte.
            aligned64 = off & ~63
            if aligned64 <= pos + idx < aligned64 + alen:
                return aligned64
            aligned16 = off & ~15
            if aligned16 <= pos + idx < aligned16 + alen:
                return aligned16
            return off
        pos += take
    return None


def _subtract_intervals(base: tuple[int, int], cuts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Subtract sorted/unsorted [start, end) intervals from base."""
    segments = [base]
    for c_start, c_end in sorted(cuts):
        next_segs: list[tuple[int, int]] = []
        for s, e in segments:
            if c_end <= s or c_start >= e:
                next_segs.append((s, e))
            else:
                if s < c_start:
                    next_segs.append((s, c_start))
                if c_end < e:
                    next_segs.append((c_end, e))
        segments = next_segs
        if not segments:
            break
    return segments


@dataclass
class _UndoEntry:
    edit_id: str
    tensor_name: str
    old_patches: list[tuple[int, bytes]]
    new_patches: list[tuple[int, bytes]]


class LiveProbeSession:
    """Thread-safe single-writer session managing mapped tensors, edits, and guards."""

    def __init__(
        self,
        checkpoint_path: Path,
        checkpoint_format: str,
        approved_roots: list[Path],
        backend: MemoryBackend,
        pid: int,
        start_ticks: int,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_format = checkpoint_format.lower()
        self.approved_roots = [Path(r) for r in approved_roots]
        self.backend = backend
        self.pid = pid
        self.start_ticks = start_ticks
        self._lock = threading.Lock()
        self._records: dict[str, TensorRecord] = {}
        self._tensor_order: list[str] = []
        self._head_guards: dict[str, bytes] = {}
        self._tail_guards: dict[str, bytes] = {}
        self._modified: set[str] = set()
        self._unexpected_changes: set[str] = set()
        self._undo_stack: list[_UndoEntry] = []
        self._snapshots: dict[str, dict[str, list[float]]] = {}
        self._latest_snapshot_id: str | None = None
        self._spill_locked = False
        self._writable_ranges: list[tuple[int, int]] = []

    def _load_records(self) -> list[TensorRecord]:
        if self.checkpoint_format == "hgn":
            if not self.approved_roots:
                raise ProbeError("path_traversal", "approved_roots must not be empty")
            if ".." in self.checkpoint_path.parts:
                raise ProbeError("path_traversal", "parent traversal in HGN checkpoint path")
            roots = [r.resolve() for r in self.approved_roots]
            if not _is_within(self.checkpoint_path.resolve(), roots):
                raise ProbeError("path_traversal", "HGN checkpoint path is outside approved roots")
            return parse_hgn_v2(self.checkpoint_path)
        if self.checkpoint_format == "loom":
            return parse_loom_package(self.checkpoint_path, self.approved_roots)
        raise ProbeError("invalid_params", f"unsupported checkpoint_format: {self.checkpoint_format}")

    def _disk_bytes(self, rec: TensorRecord) -> bytes:
        assert rec.disk_path is not None
        return _read_disk_bytes(rec.disk_path, rec.source_offset, rec.byte_length)

    def _disk_equals_live(self, rec: TensorRecord) -> bool:
        assert rec.vaddr is not None and rec.disk_path is not None
        fd = os.open(rec.disk_path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            pos = 0
            while pos < rec.byte_length:
                take = min(1 << 20, rec.byte_length - pos)
                disk_chunk = os.pread(fd, take, rec.source_offset + pos)
                live_chunk = _backend_read(self.backend, rec.vaddr + pos, take)
                if disk_chunk != live_chunk:
                    return False
                pos += take
        finally:
            os.close(fd)
        return True

    def _capture_tensor_guards(self, rec: TensorRecord, raw: bytes) -> None:
        g = min(GUARD_BYTES, rec.byte_length)
        self._head_guards[rec.name] = raw[:g]
        self._tail_guards[rec.name] = raw[rec.byte_length - g :]

    def _refresh_guards_for_tensor(self, rec: TensorRecord) -> None:
        assert rec.vaddr is not None
        g = min(GUARD_BYTES, rec.byte_length)
        self._head_guards[rec.name] = _backend_read(self.backend, rec.vaddr, g)
        self._tail_guards[rec.name] = _backend_read(self.backend, rec.vaddr + rec.byte_length - g, g)

    def _tensor_gap_guards(self, target: TensorRecord) -> list[tuple[int, bytes]]:
        assert target.vaddr is not None
        t_start = target.vaddr
        t_end = target.vaddr + target.byte_length
        # Find the writable VMA containing target.
        vma_start = vma_end = None
        for s, e in self._writable_ranges:
            if s <= t_start and t_end <= e:
                vma_start, vma_end = s, e
                break
        if vma_start is None or vma_end is None:
            return []
        others = [
            (r.vaddr, r.vaddr + r.byte_length)
            for r in self._records.values()
            if r.mapped and r.vaddr is not None and r.name != target.name
        ]
        guards: list[tuple[int, bytes]] = []
        # Pre-gap clipped to VMA and other mapped tensors.
        pre_lo = max(vma_start, t_start - GUARD_BYTES)
        for os_, oe in others:
            if oe <= t_start:
                pre_lo = max(pre_lo, oe)
        if pre_lo < t_start:
            guards.append((pre_lo, _backend_read(self.backend, pre_lo, t_start - pre_lo)))
        # Post-gap clipped to VMA and other mapped tensors.
        post_hi = min(vma_end, t_end + GUARD_BYTES)
        for os_, oe in others:
            if os_ >= t_end:
                post_hi = min(post_hi, os_)
        if t_end < post_hi:
            guards.append((t_end, _backend_read(self.backend, t_end, post_hi - t_end)))
        return guards

    def _self_unpatched_guards(
        self,
        rec: TensorRecord,
        diff: list[tuple[int, bytes]],
    ) -> list[tuple[int, bytes]]:
        assert rec.vaddr is not None
        cuts = [(rel, rel + len(chunk)) for rel, chunk in diff]
        g = min(GUARD_BYTES, rec.byte_length)
        windows = [(0, g)]
        if rec.byte_length > g:
            tail_start = max(g, rec.byte_length - g)
            windows.append((tail_start, rec.byte_length))
        segments: list[tuple[int, int]] = []
        for win in windows:
            segments.extend(_subtract_intervals(win, cuts))
        return [
            (rec.vaddr + s, _backend_read(self.backend, rec.vaddr + s, e - s)) for s, e in segments if e > s
        ]

    def _check_guards_and_recover(
        self,
        edited_rec: TensorRecord,
        pre_gaps: list[tuple[int, bytes]],
        self_guards: list[tuple[int, bytes]],
    ) -> None:
        corrupted: list[str] = []
        for name, rec in self._records.items():
            if not rec.mapped or rec.vaddr is None or name == edited_rec.name:
                continue
            g = min(GUARD_BYTES, rec.byte_length)
            head = _backend_read(self.backend, rec.vaddr, g)
            tail = _backend_read(self.backend, rec.vaddr + rec.byte_length - g, g)
            if head != self._head_guards[name] or tail != self._tail_guards[name]:
                corrupted.append(name)
        self_corrupted = False
        for s_addr, s_bytes in self_guards:
            if _backend_read(self.backend, s_addr, len(s_bytes)) != s_bytes:
                self_corrupted = True
                break
        if self_corrupted:
            corrupted.append(edited_rec.name)
        gap_corrupted = False
        for g_addr, g_bytes in pre_gaps:
            if _backend_read(self.backend, g_addr, len(g_bytes)) != g_bytes:
                gap_corrupted = True
                break
        if not corrupted and not gap_corrupted:
            return
        # Emergency restore: restore edited tensor first, then corrupted/modified neighbors.
        restore_names = [edited_rec.name]
        for name in corrupted:
            if name not in restore_names:
                restore_names.append(name)
        for name in list(self._modified):
            if name not in restore_names:
                restore_names.append(name)
        failed_restores: list[str] = []
        for name in restore_names:
            rec = self._records[name]
            if rec.mapped and rec.vaddr is not None:
                disk = self._disk_bytes(rec)
                _backend_write(self.backend, rec.vaddr, disk)
                verify = _backend_read(self.backend, rec.vaddr, rec.byte_length)
                if verify == disk:
                    self._capture_tensor_guards(rec, disk)
                    self._modified.discard(name)
                else:
                    self._modified.add(name)
                    self._unexpected_changes.add(name)
                    failed_restores.append(name)
        self._undo_stack.clear()
        self._unexpected_changes.update(corrupted)
        if gap_corrupted:
            self._unexpected_changes.add(f"{edited_rec.name}:adjacent_gap")
        self._spill_locked = True
        detail = ", ".join(corrupted) if corrupted else f"gap around {edited_rec.name}"
        if failed_restores:
            raise ProbeError(
                "spill_detected",
                f"boundary spill detected ({detail}); emergency restore FAILED for {', '.join(failed_restores)}",
            )
        raise ProbeError("spill_detected", f"boundary spill detected ({detail}); emergency restore completed")

    def map_tensors(self) -> dict[str, Any]:
        """Map checkpoint tensors to unique 3-point matches inside writable VMAs."""
        with self._lock:
            records = self._load_records()
            self._records = {r.name: r for r in records}
            self._tensor_order = [r.name for r in records]
            self._writable_ranges = self.backend.writable_ranges()
            self._head_guards.clear()
            self._tail_guards.clear()
            self._modified.clear()
            self._unexpected_changes.clear()
            self._undo_stack.clear()
            self._spill_locked = False

            # Build 3-point anchors for candidate tensors (non-zero primary anchor).
            candidates: list[tuple[TensorRecord, int, int, int, int, bytes, bytes, bytes]] = []
            sig_counts: dict[tuple[int, int, bytes, int, bytes, int, bytes], int] = {}
            open_fds: dict[str, int] = {}
            try:
                for rec in records:
                    if rec.byte_length == 0:
                        rec.editable = False
                        rec.reason = "Empty tensor cannot be mapped"
                        continue
                    assert rec.disk_path is not None
                    fd = open_fds.get(rec.disk_path)
                    if fd is None:
                        fd = os.open(rec.disk_path, os.O_RDONLY | os.O_NOFOLLOW)
                        open_fds[rec.disk_path] = fd
                    alen = min(GUARD_BYTES, rec.byte_length)
                    o0 = _find_nonzero_anchor_offset(fd, rec.source_offset, rec.byte_length, alen)
                    if o0 is None:
                        rec.editable = False
                        rec.reason = "All-zero tensor is ambiguous"
                        continue
                    o1 = max(0, (rec.byte_length - alen) // 2)
                    o2 = max(0, rec.byte_length - alen)
                    a0 = os.pread(fd, alen, rec.source_offset + o0)
                    a1 = os.pread(fd, alen, rec.source_offset + o1)
                    a2 = os.pread(fd, alen, rec.source_offset + o2)
                    sig = (rec.byte_length, o0, a0, o1, a1, o2, a2)
                    sig_counts[sig] = sig_counts.get(sig, 0) + 1
                    candidates.append((rec, o0, o1, o2, alen, a0, a1, a2))
            finally:
                for fd in open_fds.values():
                    os.close(fd)

            unique_candidates: list[tuple[TensorRecord, int, int, int, int, bytes, bytes, bytes]] = []
            for item in candidates:
                rec, o0, o1, o2, _, a0, a1, a2 = item
                if sig_counts[(rec.byte_length, o0, a0, o1, a1, o2, a2)] > 1:
                    rec.editable = False
                    rec.reason = "Ambiguous tensor signature matches another tensor"
                else:
                    unique_candidates.append(item)

            hits: dict[str, list[int]] = {item[0].name: [] for item in unique_candidates}
            total_vma_bytes = sum(e - s for s, e in self._writable_ranges)
            use_fast_scan = hasattr(self.backend, "scan_read") and total_vma_bytes > (32 << 20)

            def _verify_hit(
                rec: TensorRecord,
                o0: int,
                o1: int,
                o2: int,
                alen: int,
                a1: bytes,
                a2: bytes,
                vma_start: int,
                vma_end: int,
                cand_addr: int,
            ) -> None:
                if cand_addr < vma_start or cand_addr + rec.byte_length > vma_end:
                    return
                if cand_addr in hits[rec.name]:
                    return
                try:
                    if use_fast_scan:
                        if self.backend.scan_read(cand_addr + o1, alen) != a1:  # type: ignore[attr-defined]
                            return
                        if self.backend.scan_read(cand_addr + o2, alen) != a2:  # type: ignore[attr-defined]
                            return
                    else:
                        if _backend_read(self.backend, cand_addr + o1, alen) != a1:
                            return
                        if _backend_read(self.backend, cand_addr + o2, alen) != a2:
                            return
                    if self._matches_disk_full(rec, cand_addr):
                        hits[rec.name].append(cand_addr)
                except ProbeError:
                    return

            # Stream each writable VMA in sliding windows.
            zero_chunk = bytes(SCAN_CHUNK_BYTES) if use_fast_scan else b""
            scan_ctx = (
                self.backend.open_scan() if hasattr(self.backend, "open_scan") else contextlib.nullcontext()
            )
            with scan_ctx:
                for vma_start, vma_end in self._writable_ranges:
                    vma_len = vma_end - vma_start
                    active = [
                        item
                        for item in unique_candidates
                        if item[0].byte_length <= vma_len and len(hits[item[0].name]) < 2
                    ]
                    if not active:
                        continue
                    if use_fast_scan:
                        # On large real GPU processes, only scan >=16-byte editable tensors in the fast
                        # aligned pass so multi-GB read-only blobs and tiny scalars do not stall discovery.
                        aligned64_map: dict[
                            int, list[tuple[TensorRecord, int, int, int, int, bytes, bytes, bytes]]
                        ] = {}
                        aligned16_map: dict[
                            int, list[tuple[TensorRecord, int, int, int, int, bytes, bytes, bytes]]
                        ] = {}
                        fallback_items: list[
                            tuple[TensorRecord, int, int, int, int, bytes, bytes, bytes]
                        ] = []
                        for item in active:
                            rec, o0, _, _, alen, a0, _, _ = item
                            if not rec.editable:
                                continue
                            if rec.byte_length < 16 or alen < 16:
                                rec.editable = False
                                rec.reason = (
                                    "Tensor smaller than 16 bytes is ambiguous in large process memory"
                                )
                                continue
                            key = struct.unpack_from("<Q", a0, 0)[0]
                            if key != 0 and (o0 % 64) == 0:
                                aligned64_map.setdefault(key, []).append(item)
                            elif key != 0 and (o0 % 16) == 0:
                                aligned16_map.setdefault(key, []).append(item)
                            else:
                                fallback_items.append(item)
                        if not aligned64_map and not aligned16_map and not fallback_items:
                            continue
                        needle_keys64 = frozenset(aligned64_map.keys())
                        needle_keys16 = frozenset(aligned16_map.keys())
                    else:
                        aligned64_map = {}
                        aligned16_map = {}
                        needle_keys64 = frozenset()
                        needle_keys16 = frozenset()
                        fallback_items = active
                    max_alen = max(item[4] for item in active)
                    overlap = max(0, max_alen - 1)
                    if use_fast_scan:
                        overlap = (overlap + 63) & ~63
                    cursor = vma_start
                    while cursor < vma_end:
                        take = min(SCAN_CHUNK_BYTES, vma_end - cursor)
                        if use_fast_scan:
                            buf = self.backend.scan_read(cursor, take)  # type: ignore[attr-defined]
                            if buf is None:
                                break
                            if len(buf) == SCAN_CHUNK_BYTES and buf == zero_chunk:
                                if cursor + take >= vma_end:
                                    break
                                cursor += max(64, take - overlap)
                                continue
                        else:
                            try:
                                buf = _backend_read(self.backend, cursor, take)
                            except ProbeError:
                                break
                        if use_fast_scan and (needle_keys64 or needle_keys16) and len(buf) >= 16:
                            if needle_keys64 and len(buf) >= 64:
                                aligned_len64 = (len(buf) // 64) * 64
                                mv64 = memoryview(buf)[:aligned_len64].cast("Q")
                                for key in needle_keys64.intersection(mv64[::8]):
                                    for rec, o0, o1, o2, alen, a0, a1, a2 in aligned64_map[key]:
                                        if len(hits[rec.name]) >= 2:
                                            continue
                                        search_from = 0
                                        while True:
                                            idx = buf.find(a0, search_from)
                                            if idx < 0:
                                                break
                                            search_from = idx + 1
                                            _verify_hit(
                                                rec,
                                                o0,
                                                o1,
                                                o2,
                                                alen,
                                                a1,
                                                a2,
                                                vma_start,
                                                vma_end,
                                                cursor + idx - o0,
                                            )
                                            if len(hits[rec.name]) >= 2:
                                                break
                            if needle_keys16:
                                aligned_len16 = (len(buf) // 16) * 16
                                mv16 = memoryview(buf)[:aligned_len16].cast("Q")
                                for key in needle_keys16.intersection(mv16[::2]):
                                    for rec, o0, o1, o2, alen, a0, a1, a2 in aligned16_map[key]:
                                        if len(hits[rec.name]) >= 2:
                                            continue
                                        search_from = 0
                                        while True:
                                            idx = buf.find(a0, search_from)
                                            if idx < 0:
                                                break
                                            search_from = idx + 1
                                            _verify_hit(
                                                rec,
                                                o0,
                                                o1,
                                                o2,
                                                alen,
                                                a1,
                                                a2,
                                                vma_start,
                                                vma_end,
                                                cursor + idx - o0,
                                            )
                                            if len(hits[rec.name]) >= 2:
                                                break
                        for rec, o0, o1, o2, alen, a0, a1, a2 in fallback_items:
                            if len(hits[rec.name]) >= 2:
                                continue
                            search_from = 0
                            while True:
                                idx = buf.find(a0, search_from)
                                if idx < 0:
                                    break
                                search_from = idx + 1
                                _verify_hit(
                                    rec, o0, o1, o2, alen, a1, a2, vma_start, vma_end, cursor + idx - o0
                                )
                                if len(hits[rec.name]) >= 2:
                                    break
                        if cursor + take >= vma_end:
                            break
                        cursor += max(64 if use_fast_scan else 1, take - overlap)

            mapped_count = 0
            editable_count = 0
            for rec, *_ in unique_candidates:
                matched = hits[rec.name]
                if len(matched) == 1:
                    rec.mapped = True
                    rec.vaddr = matched[0]
                    mapped_count += 1
                    self._capture_tensor_guards(rec, self._disk_bytes(rec))
                    if rec.editable:
                        editable_count += 1
                elif len(matched) > 1:
                    rec.mapped = False
                    rec.editable = False
                    rec.reason = "Ambiguous match across writable VMAs"
                else:
                    rec.mapped = False
                    rec.editable = False
                    rec.reason = "No unique match in writable VMAs (read-only, repacked, or device-local)"

            return {
                "total_tensors": len(records),
                "mapped_tensors": mapped_count,
                "editable_tensors": editable_count,
                "readonly_tensors": len(records) - editable_count,
                "checkpoint_format": self.checkpoint_format,
                "pid": self.pid,
                "start_ticks": self.start_ticks,
            }

    def _matches_disk_full(self, rec: TensorRecord, addr: int) -> bool:
        assert rec.disk_path is not None
        use_fast = hasattr(self.backend, "scan_read")
        fd = os.open(rec.disk_path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            pos = 0
            while pos < rec.byte_length:
                take = min(1 << 20, rec.byte_length - pos)
                disk = os.pread(fd, take, rec.source_offset + pos)
                if use_fast:
                    mem = self.backend.scan_read(addr + pos, take)  # type: ignore[attr-defined]
                    if mem is None:
                        return False
                else:
                    mem = _backend_read(self.backend, addr + pos, take)
                if disk != mem:
                    return False
                pos += take
        finally:
            os.close(fd)
        return True

    def list_tensors(
        self,
        offset: int = 0,
        limit: int = 128,
        query: str | None = None,
        editable_only: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if offset < 0 or not (1 <= limit <= 4096):
                raise ProbeError("invalid_params", "offset must be >= 0 and limit in [1, 4096]")
            q = query.lower() if query else None
            filtered: list[TensorRecord] = []
            for name in self._tensor_order:
                rec = self._records[name]
                if editable_only and not rec.editable:
                    continue
                if q is not None and q not in name.lower():
                    continue
                filtered.append(rec)
            page = filtered[offset : offset + limit]
            rows = [
                {
                    "name": rec.name,
                    "shape": list(rec.shape),
                    "dtype": rec.dtype,
                    "byte_length": rec.byte_length,
                    "mapped": rec.mapped,
                    "editable": rec.editable,
                    "modified": rec.name in self._modified,
                    "reason": rec.reason,
                    "source_file": rec.source_file,
                    "source_offset": rec.source_offset,
                }
                for rec in page
            ]
            return {
                "total": len(filtered),
                "offset": offset,
                "limit": limit,
                "tensors": rows,
            }

    def _require_tensor(self, name: str) -> TensorRecord:
        rec = self._records.get(name)
        if rec is None:
            raise ProbeError("tensor_not_found", f"unknown tensor: {name}")
        return rec

    def _require_editable(self, name: str) -> TensorRecord:
        if self._spill_locked:
            raise ProbeError("spill_locked", "session locked after prior boundary spill detection")
        rec = self._require_tensor(name)
        if not rec.mapped or rec.vaddr is None:
            raise ProbeError("tensor_unmapped", f"tensor is not mapped in writable memory: {name}")
        if not rec.editable or rec.dtype not in EDITABLE_DTYPES:
            raise ProbeError("tensor_readonly", rec.reason or f"tensor is read-only: {name}")
        return rec

    def _read_range(self, rec: TensorRecord, source: str, rel_offset: int, length: int) -> bytes:
        if source == "disk":
            assert rec.disk_path is not None
            return _read_disk_bytes(rec.disk_path, rec.source_offset + rel_offset, length)
        assert rec.vaddr is not None
        return _backend_read(self.backend, rec.vaddr + rel_offset, length)

    def _read_slice_values(
        self,
        rec: TensorRecord,
        source: str,
        start: int,
        end: int,
    ) -> list[float]:
        if rec.dtype in FLOAT_DTYPES:
            width = 4 if rec.dtype == "F32" else 2
            raw = self._read_range(rec, source, start * width, (end - start) * width)
            return decode_tensor_bytes(rec.dtype, (end - start,), raw)
        if rec.dtype in GGML_LAYOUTS:
            block_bytes = GGML_LAYOUTS[rec.dtype][0]
            first_block = start // 32
            last_block = (end - 1) // 32
            rel_off = first_block * block_bytes
            byte_len = (last_block - first_block + 1) * block_bytes
            raw = self._read_range(rec, source, rel_off, byte_len)
            decoder = _decode_q4_0_block if rec.dtype == "Q4_0" else _decode_q8_0_block
            decoded: list[float] = []
            for off in range(0, len(raw), block_bytes):
                decoded.extend(decoder(raw[off : off + block_bytes]))
            skip = start - first_block * 32
            return decoded[skip : skip + (end - start)]
        if rec.dtype == "Q8G64":
            _, cols = _shape_rows_cols(rec.shape)
            stride = cols + cols // 16
            r0 = start // cols
            r1 = (end - 1) // cols
            out: list[float] = []
            for r in range(r0, r1 + 1):
                c_lo = start - r * cols if r == r0 else 0
                c_hi = end - r * cols if r == r1 else cols
                g0 = c_lo // 64
                g1 = (c_hi - 1) // 64
                row_off = r * stride
                codes = self._read_range(rec, source, row_off + g0 * 64, (g1 - g0 + 1) * 64)
                metas = self._read_range(rec, source, row_off + cols + g0 * 4, (g1 - g0 + 1) * 4)
                row_vals: list[float] = []
                for gi in range(g1 - g0 + 1):
                    scale, bias = struct.unpack_from("<ee", metas, gi * 4)
                    row_vals.extend(_decode_q8g64_group(codes[gi * 64 : (gi + 1) * 64], scale, bias))
                skip = c_lo - g0 * 64
                out.extend(row_vals[skip : skip + (c_hi - c_lo)])
            return out
        raise ProbeError("unsupported_dtype", f"cannot read dtype {rec.dtype} as floats")

    def read_tensor(self, name: str, row: int = 0, col: int = 0, count: int = 16) -> dict[str, Any]:
        with self._lock:
            rec = self._require_tensor(name)
            if rec.dtype not in EDITABLE_DTYPES:
                raise ProbeError("unsupported_dtype", f"cannot read dtype {rec.dtype} as floats")
            if row < 0 or col < 0 or count < 1:
                raise ProbeError("invalid_params", "row/col must be >= 0 and count >= 1")
            rows, cols = _shape_rows_cols(rec.shape)
            total = rows * cols
            start = row * cols + col
            if start >= total:
                raise ProbeError("out_of_range", f"coordinate ({row}, {col}) outside shape {rec.shape}")
            end = min(total, start + count)
            disk_vals = self._read_slice_values(rec, "disk", start, end)
            if rec.mapped and rec.vaddr is not None:
                mem_vals = self._read_slice_values(rec, "live", start, end)
            else:
                mem_vals = None
            stats_vals = mem_vals if mem_vals is not None else disk_vals
            return {
                "tensor": rec.name,
                "dtype": rec.dtype,
                "shape": list(rec.shape),
                "row": row,
                "col": col,
                "count": len(disk_vals),
                "memory_values": mem_vals,
                "disk_values": disk_vals,
                "min": min(stats_vals),
                "max": max(stats_vals),
                "mean": sum(stats_vals) / len(stats_vals),
                "l2_norm": _l2_norm(stats_vals),
            }

    def _apply_scalar_edit(
        self,
        rec: TensorRecord,
        op: str,
        params: dict[str, Any],
    ) -> tuple[list[tuple[int, bytes, bytes]], list[float], list[float], list[float]]:
        assert rec.vaddr is not None
        rows, cols = _shape_rows_cols(rec.shape)
        if "index" in params and len(rec.shape) == 1:
            row, col = 0, _strict_int(params["index"], "index")
        else:
            row = _strict_int(params.get("row", 0), "row")
            col = _strict_int(params.get("col", 0), "col")
        if not (0 <= row < rows and 0 <= col < cols):
            raise ProbeError("out_of_range", f"coordinate ({row}, {col}) outside shape {rec.shape}")
        val_key = "delta" if op == "add_scalar" and "delta" in params else "value"
        value = _finite_float(params.get(val_key), val_key)
        requant = bool(params.get("requantize_block", False))

        if rec.dtype in FLOAT_DTYPES:
            width = 4 if rec.dtype == "F32" else 2
            elem_off = (row * cols + col) * width
            old_cell = _backend_read(self.backend, rec.vaddr + elem_off, width)
            if rec.dtype == "F32":
                before = struct.unpack("<f", old_cell)[0]
                target = value if op == "set_scalar" else before + value
                new_cell = _encode_f32(target)
                after = struct.unpack("<f", new_cell)[0]
            elif rec.dtype == "F16":
                before = struct.unpack("<e", old_cell)[0]
                target = value if op == "set_scalar" else before + value
                new_cell = _encode_f16(target)
                after = struct.unpack("<e", new_cell)[0]
            else:
                before = _decode_bf16_raw(old_cell)
                target = value if op == "set_scalar" else before + value
                new_cell = _encode_bf16(target)
                after = _decode_bf16_raw(new_cell)
            return [(elem_off, old_cell, new_cell)], [before], [target], [after]

        if rec.dtype in GGML_LAYOUTS:
            block_bytes = GGML_LAYOUTS[rec.dtype][0]
            flat_idx = row * cols + col
            block_idx = flat_idx // 32
            cell_idx = flat_idx % 32
            b_off = block_idx * block_bytes
            block = _backend_read(self.backend, rec.vaddr + b_off, block_bytes)
            if not requant:
                new_block, before, target, after = _ggml_fixed_scale_edit(
                    block, rec.dtype, cell_idx, op, value
                )
                return [(b_off, block, new_block)], [before], [target], [after]
            decoder = _decode_q4_0_block if rec.dtype == "Q4_0" else _decode_q8_0_block
            encoder = _encode_q4_0_block if rec.dtype == "Q4_0" else _encode_q8_0_block
            before_vals = decoder(block)
            req_vals = list(before_vals)
            req_vals[cell_idx] = value if op == "set_scalar" else before_vals[cell_idx] + value
            new_block = encoder(req_vals)
            after_vals = decoder(new_block)
            return [(b_off, block, new_block)], before_vals, req_vals, after_vals

        if rec.dtype == "Q8G64":
            stride = cols + cols // 16
            row_off = row * stride
            group = col // 64
            cell_idx = col % 64
            meta_off = row_off + cols + 4 * group
            meta_raw = _backend_read(self.backend, rec.vaddr + meta_off, 4)
            scale, bias = struct.unpack("<ee", meta_raw)
            if not requant:
                code_off = row_off + col
                old_code_raw = _backend_read(self.backend, rec.vaddr + code_off, 1)
                new_code, before, target, after = _q8g64_fixed_scale_edit(
                    old_code_raw[0], scale, bias, op, value
                )
                return [(code_off, old_code_raw, bytes((new_code,)))], [before], [target], [after]
            codes_off = row_off + 64 * group
            old_codes = _backend_read(self.backend, rec.vaddr + codes_off, 64)
            before_vals = _decode_q8g64_group(old_codes, scale, bias)
            req_vals = list(before_vals)
            req_vals[cell_idx] = value if op == "set_scalar" else before_vals[cell_idx] + value
            new_codes, new_meta = _encode_q8g64_group(req_vals)
            n_scale, n_bias = struct.unpack("<ee", new_meta)
            after_vals = _decode_q8g64_group(new_codes, n_scale, n_bias)
            return (
                [(codes_off, old_codes, new_codes), (meta_off, meta_raw, new_meta)],
                before_vals,
                req_vals,
                after_vals,
            )

        raise ProbeError("unsupported_dtype", f"unsupported scalar edit dtype: {rec.dtype}")

    def _apply_bulk_edit(
        self,
        rec: TensorRecord,
        op: str,
        params: dict[str, Any],
    ) -> tuple[bytes, bytes, list[float], list[float], list[float]]:
        assert rec.vaddr is not None
        rows, cols = _shape_rows_cols(rec.shape)
        old_raw = _backend_read(self.backend, rec.vaddr, rec.byte_length)
        before_vals = decode_tensor_bytes(rec.dtype, rec.shape, old_raw)
        req_vals = list(before_vals)
        target_row_opt = params.get("row")
        if target_row_opt is not None:
            target_row = _strict_int(target_row_opt, "row")
            if not (0 <= target_row < rows):
                raise ProbeError("out_of_range", f"row {target_row} outside [0, {rows})")
            row_indices = [target_row]
        else:
            row_indices = list(range(rows))

        if op == "scale":
            factor = _finite_float(params.get("factor", params.get("scale")), "factor")
            for r in row_indices:
                off = r * cols
                for c in range(cols):
                    req_vals[off + c] = before_vals[off + c] * factor
        elif op == "add_constant":
            value = _finite_float(params.get("value"), "value")
            for r in row_indices:
                off = r * cols
                for c in range(cols):
                    req_vals[off + c] = before_vals[off + c] + value
        elif op == "set_constant":
            value = _finite_float(params.get("value"), "value")
            for r in row_indices:
                off = r * cols
                for c in range(cols):
                    req_vals[off + c] = value
        elif op == "noise":
            std = _finite_float(params.get("std", params.get("sigma", params.get("scale"))), "std")
            if std < 0.0:
                raise ProbeError("invalid_params", "noise std must be >= 0")
            seed = _strict_int(params.get("seed", 0), "seed")
            rng = random.Random(seed)
            for r in row_indices:
                off = r * cols
                for c in range(cols):
                    req_vals[off + c] = before_vals[off + c] + rng.gauss(0.0, std)
        elif op in {"add_vector", "project_out"}:
            spec_vec = params.get("vector", params.get("direction"))
            coeff = _finite_float(
                params.get("scale", params.get("alpha", params.get("strength", 1.0))), "scale"
            )
            if spec_vec == "top_svd":
                u, _, v = _derive_top_svd(before_vals, rows, cols)
                if op == "add_vector":
                    if target_row_opt is not None:
                        off = row_indices[0] * cols
                        for c in range(cols):
                            req_vals[off + c] += coeff * v[c]
                    else:
                        for r in range(rows):
                            off = r * cols
                            ur = coeff * u[r]
                            for c in range(cols):
                                req_vals[off + c] += ur * v[c]
                else:
                    for r in row_indices:
                        off = r * cols
                        dot = sum(before_vals[off + c] * v[c] for c in range(cols))
                        for c in range(cols):
                            req_vals[off + c] -= coeff * dot * v[c]
            elif spec_vec == "row_unit":
                ref_row = row_indices[0]
                ref_off = ref_row * cols
                unit_d = _normalize(before_vals[ref_off : ref_off + cols])
                for r in row_indices:
                    off = r * cols
                    if op == "add_vector":
                        for c in range(cols):
                            req_vals[off + c] += coeff * unit_d[c]
                    else:
                        dot = sum(before_vals[off + c] * unit_d[c] for c in range(cols))
                        for c in range(cols):
                            req_vals[off + c] -= coeff * dot * unit_d[c]
            elif isinstance(spec_vec, list):
                vec = [_finite_float(x, "vector element") for x in spec_vec]
                if len(vec) == len(before_vals) and target_row_opt is None:
                    if op == "add_vector":
                        req_vals = [b + coeff * x for b, x in zip(before_vals, vec)]
                    else:
                        unit_d = _normalize(vec)
                        dot = sum(b * x for b, x in zip(before_vals, unit_d))
                        req_vals = [b - coeff * dot * x for b, x in zip(before_vals, unit_d)]
                elif len(vec) == cols:
                    unit_d = _normalize(vec) if op == "project_out" else vec
                    for r in row_indices:
                        off = r * cols
                        if op == "add_vector":
                            for c in range(cols):
                                req_vals[off + c] += coeff * unit_d[c]
                        else:
                            dot = sum(before_vals[off + c] * unit_d[c] for c in range(cols))
                            for c in range(cols):
                                req_vals[off + c] -= coeff * dot * unit_d[c]
                elif len(vec) == rows and rows != cols and target_row_opt is None:
                    if op == "add_vector":
                        for r in range(rows):
                            off = r * cols
                            vr = coeff * vec[r]
                            for c in range(cols):
                                req_vals[off + c] += vr
                    else:
                        unit_d = _normalize(vec)
                        for c in range(cols):
                            dot = sum(before_vals[r * cols + c] * unit_d[r] for r in range(rows))
                            scale_dot = coeff * dot
                            for r in range(rows):
                                req_vals[r * cols + c] -= scale_dot * unit_d[r]
                else:
                    raise ProbeError(
                        "shape_mismatch",
                        f"vector length {len(vec)} incompatible with tensor shape {rec.shape}",
                    )
            else:
                raise ProbeError("invalid_params", "vector must be list[float], 'top_svd', or 'row_unit'")
        else:
            raise ProbeError("unknown_op", f"unsupported edit operation: {op}")

        new_raw = encode_tensor_values(rec.dtype, rec.shape, req_vals)
        after_vals = decode_tensor_bytes(rec.dtype, rec.shape, new_raw)
        return old_raw, new_raw, before_vals, req_vals, after_vals

    def _commit_diff_update(
        self,
        rec: TensorRecord,
        edit_id: str,
        diff: list[tuple[int, bytes]],
        old_patches: list[tuple[int, bytes]],
        max_edit_bytes: int | None,
    ) -> tuple[list[tuple[int, bytes]], list[dict[str, Any]], int]:
        assert rec.vaddr is not None
        bytes_modified = sum(len(chunk) for _, chunk in diff)
        if max_edit_bytes is not None and bytes_modified > max_edit_bytes:
            raise ProbeError(
                "max_edit_bytes_exceeded",
                f"edit modifies {bytes_modified} bytes, exceeding limit {max_edit_bytes}",
            )
        if not diff:
            return [], [], 0
        pre_gaps = self._tensor_gap_guards(rec)
        self_guards = self._self_unpatched_guards(rec, diff)
        for rel, chunk in diff:
            _backend_write(self.backend, rec.vaddr + rel, chunk)
        self._check_guards_and_recover(rec, pre_gaps, self_guards)
        self._refresh_guards_for_tensor(rec)
        if rec.name in self._modified and self._disk_equals_live(rec):
            self._modified.discard(rec.name)
        else:
            self._modified.add(rec.name)
        self._undo_stack.append(_UndoEntry(edit_id, rec.name, old_patches, diff))
        encoded_patches = [
            {
                "source_file": rec.source_file,
                "source_offset": rec.source_offset + rel,
                "bytes_b64": base64.b64encode(chunk).decode("ascii"),
            }
            for rel, chunk in diff
        ]
        return diff, encoded_patches, bytes_modified

    def _commit_range_patches(
        self,
        rec: TensorRecord,
        edit_id: str,
        ranges: list[tuple[int, bytes, bytes]],
        max_edit_bytes: int | None,
    ) -> tuple[list[tuple[int, bytes]], list[dict[str, Any]], int]:
        diff: list[tuple[int, bytes]] = []
        old_patches: list[tuple[int, bytes]] = []
        for rel_off, old_seg, new_seg in ranges:
            for sub_off, chunk in _diff_patches(old_seg, new_seg):
                abs_rel = rel_off + sub_off
                diff.append((abs_rel, chunk))
                old_patches.append((abs_rel, old_seg[sub_off : sub_off + len(chunk)]))
        return self._commit_diff_update(rec, edit_id, diff, old_patches, max_edit_bytes)

    def apply_edit(self, spec: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            edit_id = str(spec.get("edit_id", ""))
            tensor_name = spec.get("tensor")
            op = spec.get("op")
            params = spec.get("params") or {}
            max_edit_bytes = spec.get("max_edit_bytes")
            if max_edit_bytes is not None:
                max_edit_bytes = _strict_int(max_edit_bytes, "max_edit_bytes")
                if max_edit_bytes < 0:
                    raise ProbeError("invalid_params", "max_edit_bytes must be >= 0")
            if not isinstance(tensor_name, str) or not isinstance(op, str) or not isinstance(params, dict):
                raise ProbeError("invalid_params", "edit requires tensor (str), op (str), and params (dict)")
            rec = self._require_editable(tensor_name)
            if op in {"set_scalar", "add_scalar"}:
                ranges, before_vals, req_vals, after_vals = self._apply_scalar_edit(rec, op, params)
                _, patches, bytes_modified = self._commit_range_patches(rec, edit_id, ranges, max_edit_bytes)
            else:
                old_raw, new_raw, before_vals, req_vals, after_vals = self._apply_bulk_edit(rec, op, params)
                diff = _diff_patches(old_raw, new_raw)
                old_patches = [(rel, old_raw[rel : rel + len(chunk)]) for rel, chunk in diff]
                _, patches, bytes_modified = self._commit_diff_update(
                    rec, edit_id, diff, old_patches, max_edit_bytes
                )
            requested_norm, stored_norm, max_quant_error = _edit_metrics(before_vals, req_vals, after_vals)
            return {
                "edit_id": edit_id,
                "tensor": rec.name,
                "bytes_modified": bytes_modified,
                "requested_norm": requested_norm,
                "stored_norm": stored_norm,
                "max_quant_error": max_quant_error,
                "spill_check_ok": True,
                "patches": patches,
            }

    def snapshot_net_delta(self, snapshot_id: str) -> dict[str, Any]:
        with self._lock:
            if not isinstance(snapshot_id, str) or not snapshot_id:
                raise ProbeError("invalid_params", "snapshot_id must be a non-empty string")
            deltas: dict[str, list[float]] = {}
            for name in sorted(self._modified):
                rec = self._records[name]
                if not rec.mapped or rec.vaddr is None:
                    continue
                disk_vals = decode_tensor_bytes(rec.dtype, rec.shape, self._disk_bytes(rec))
                live_raw = _backend_read(self.backend, rec.vaddr, rec.byte_length)
                live_vals = decode_tensor_bytes(rec.dtype, rec.shape, live_raw)
                deltas[name] = [lv - dv for lv, dv in zip(live_vals, disk_vals)]
            self._snapshots[snapshot_id] = deltas
            self._latest_snapshot_id = snapshot_id
            return {
                "snapshot_id": snapshot_id,
                "tensor_count": len(deltas),
                "tensors": sorted(deltas),
            }

    def apply_scaled_net_delta(
        self,
        scale: float,
        base_snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._spill_locked:
                raise ProbeError("spill_locked", "session locked after prior boundary spill detection")
            s = _finite_float(scale, "scale")
            snap_id = base_snapshot_id if base_snapshot_id is not None else self._latest_snapshot_id
            if snap_id is None or snap_id not in self._snapshots:
                raise ProbeError("snapshot_not_found", f"unknown snapshot_id: {snap_id}")
            deltas = self._snapshots[snap_id]
            # Phase 1: validate, decode, encode, and diff all snapshot tensors before writing any.
            prepared: list[
                tuple[
                    TensorRecord,
                    list[tuple[int, bytes]],
                    list[tuple[int, bytes]],
                    list[float],
                    list[float],
                    list[float],
                ]
            ] = []
            for name in sorted(deltas):
                rec = self._require_editable(name)
                assert rec.vaddr is not None
                disk_vals = decode_tensor_bytes(rec.dtype, rec.shape, self._disk_bytes(rec))
                delta = deltas[name]
                req_vals = [orig + s * dw for orig, dw in zip(disk_vals, delta)]
                new_raw = encode_tensor_values(rec.dtype, rec.shape, req_vals)
                after_vals = decode_tensor_bytes(rec.dtype, rec.shape, new_raw)
                old_raw = _backend_read(self.backend, rec.vaddr, rec.byte_length)
                diff = _diff_patches(old_raw, new_raw)
                old_patches = [(rel, old_raw[rel : rel + len(chunk)]) for rel, chunk in diff]
                prepared.append((rec, diff, old_patches, disk_vals, req_vals, after_vals))

            # Phase 2: commit all prepared tensors.
            total_bytes = 0
            tensor_results: list[dict[str, Any]] = []
            for rec, diff, old_patches, disk_vals, req_vals, after_vals in prepared:
                _, _, modified_bytes = self._commit_diff_update(
                    rec, f"scaled:{snap_id}:{s}", diff, old_patches, None
                )
                req_norm, sto_norm, max_err = _edit_metrics(disk_vals, req_vals, after_vals)
                total_bytes += modified_bytes
                tensor_results.append(
                    {
                        "tensor": rec.name,
                        "bytes_modified": modified_bytes,
                        "requested_norm": req_norm,
                        "stored_norm": sto_norm,
                        "max_quant_error": max_err,
                    }
                )
            return {
                "snapshot_id": snap_id,
                "scale": s,
                "tensors": tensor_results,
                "bytes_modified": total_bytes,
                "spill_check_ok": True,
            }

    def undo(self, edit_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if not self._undo_stack:
                raise ProbeError("nothing_to_undo", "undo stack is empty")
            top = self._undo_stack[-1]
            if edit_id is not None and top.edit_id != edit_id:
                raise ProbeError(
                    "undo_mismatch",
                    f"top edit is {top.edit_id!r}, requested {edit_id!r}",
                )
            rec = self._require_tensor(top.tensor_name)
            assert rec.vaddr is not None
            pre_gaps = self._tensor_gap_guards(rec)
            self_guards = self._self_unpatched_guards(rec, top.old_patches)
            restored = 0
            for rel, raw in top.old_patches:
                _backend_write(self.backend, rec.vaddr + rel, raw)
                restored += len(raw)
            self._undo_stack.pop()
            self._check_guards_and_recover(rec, pre_gaps, self_guards)
            self._refresh_guards_for_tensor(rec)
            if self._disk_equals_live(rec):
                self._modified.discard(rec.name)
            else:
                self._modified.add(rec.name)
            return {
                "edit_id": top.edit_id,
                "tensor": rec.name,
                "bytes_restored": restored,
            }

    def restore(self, tensor: str | None = None) -> dict[str, Any]:
        with self._lock:
            if tensor is None:
                targets = [
                    self._records[name]
                    for name in self._tensor_order
                    if self._records[name].mapped
                    and (name in self._modified or not self._disk_equals_live(self._records[name]))
                ]
            else:
                rec = self._require_tensor(tensor)
                if not rec.mapped or rec.vaddr is None:
                    raise ProbeError("tensor_unmapped", f"tensor is not mapped: {tensor}")
                targets = [rec]
            restored_names: list[str] = []
            bytes_restored = 0
            for rec in targets:
                assert rec.vaddr is not None
                disk = self._disk_bytes(rec)
                _backend_write(self.backend, rec.vaddr, disk)
                if _backend_read(self.backend, rec.vaddr, rec.byte_length) != disk:
                    raise ProbeError(
                        "restore_failed", f"live memory differs from disk after restore: {rec.name}"
                    )
                self._capture_tensor_guards(rec, disk)
                self._modified.discard(rec.name)
                restored_names.append(rec.name)
                bytes_restored += rec.byte_length
            restored_set = set(restored_names)
            if tensor is None:
                self._undo_stack.clear()
            else:
                self._undo_stack = [e for e in self._undo_stack if e.tensor_name not in restored_set]
            return {
                "restored_tensors": restored_names,
                "bytes_restored": bytes_restored,
            }

    def check_restore(self) -> dict[str, Any]:
        with self._lock:
            modified: list[str] = []
            unexpected: set[str] = set(self._unexpected_changes)
            for name in self._tensor_order:
                rec = self._records[name]
                if not rec.mapped or rec.vaddr is None:
                    continue
                if not self._disk_equals_live(rec):
                    modified.append(name)
                    if name not in self._modified:
                        unexpected.add(name)
            unexpected_list = sorted(unexpected)
            return {
                "weights_clean": not modified and not unexpected_list,
                "modified_tensors": modified,
                "unexpected_changes": unexpected_list,
            }

    @staticmethod
    def http_relay(
        method: str,
        path: str,
        headers: dict[str, str] | None,
        body_b64: str | None,
        port: int,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        return http_relay(method, path, headers or {}, body_b64 or "", port, timeout_s)


def http_relay(
    method: str,
    path: str,
    headers: dict[str, str],
    body_b64: str,
    port: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Forward one HTTP request strictly to 127.0.0.1:<port>."""
    verb = method.upper() if isinstance(method, str) else ""
    if verb not in ALLOWED_HTTP_METHODS:
        raise ProbeError("invalid_params", f"unsupported HTTP method: {method!r}")
    if not isinstance(path, str) or not path.startswith("/"):
        raise ProbeError("invalid_params", "http_relay path must start with '/'")
    port_i = _strict_int(port, "port")
    if not (1 <= port_i <= 65535):
        raise ProbeError("invalid_params", "port must be in [1, 65535]")
    timeout = _finite_float(timeout_s, "timeout_s")
    if timeout <= 0.0:
        raise ProbeError("invalid_params", "timeout_s must be > 0")
    try:
        body = base64.b64decode(body_b64.encode("ascii"), validate=True) if body_b64 else b""
    except (ValueError, UnicodeEncodeError) as exc:
        raise ProbeError("invalid_params", f"invalid body_b64: {exc}") from exc
    if not isinstance(headers, dict):
        raise ProbeError("invalid_params", "headers must be an object")
    clean_headers = {str(k): str(v) for k, v in headers.items()}
    conn = http.client.HTTPConnection("127.0.0.1", port_i, timeout=timeout)
    try:
        conn.request(verb, path, body=body if body else None, headers=clean_headers)
        resp = conn.getresponse()
        resp_body = resp.read()
        resp_headers = {k: v for k, v in resp.getheaders()}
        return {
            "status": resp.status,
            "headers": resp_headers,
            "body_b64": base64.b64encode(resp_body).decode("ascii"),
        }
    except OSError as exc:
        raise ProbeError("relay_error", f"loopback HTTP relay failed: {exc}") from exc
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# JSON-lines stdio server
# ---------------------------------------------------------------------------


class StdioServer:
    """Dispatches JSON-lines RPC calls to a LiveProbeSession."""

    def __init__(self, session: LiveProbeSession | None = None) -> None:
        self.session = session

    def _require_session(self) -> LiveProbeSession:
        if self.session is None:
            raise ProbeError("not_mapped", "call 'map' before operating on tensors")
        return self.session

    def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = str(request.get("id", ""))
        op = request.get("op")
        params = request.get("params")
        if not isinstance(op, str):
            raise ProbeError("invalid_params", "request 'op' must be a string")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ProbeError("invalid_params", "request 'params' must be an object")

        if op == "ping":
            return {
                "id": req_id,
                "ok": True,
                "result": {"status": "ok", "protocol_version": PROTOCOL_VERSION},
            }
        if op == "discover":
            proc_root = Path(params.get("proc_root", "/proc"))
            return {"id": req_id, "ok": True, "result": discover_engine(proc_root).to_dict()}
        if op == "map":
            checkpoint_path = params.get("checkpoint_path")
            checkpoint_format = params.get("checkpoint_format")
            approved_roots = params.get("approved_roots")
            pid = params.get("pid")
            start_ticks = params.get("start_ticks")
            proc_root = Path(params.get("proc_root", "/proc"))
            if (
                not isinstance(checkpoint_path, str)
                or not isinstance(checkpoint_format, str)
                or not isinstance(approved_roots, list)
                or not all(isinstance(r, str) for r in approved_roots)
            ):
                raise ProbeError(
                    "invalid_params", "map requires checkpoint_path, checkpoint_format, and approved_roots"
                )
            backend = ProcMemBackend(pid, start_ticks, proc_root=proc_root)
            self.session = LiveProbeSession(
                checkpoint_path=Path(checkpoint_path),
                checkpoint_format=checkpoint_format,
                approved_roots=[Path(r) for r in approved_roots],
                backend=backend,
                pid=backend.pid,
                start_ticks=backend.start_ticks,
            )
            return {"id": req_id, "ok": True, "result": self.session.map_tensors()}
        if op == "list_tensors":
            sess = self._require_session()
            res = sess.list_tensors(
                offset=_strict_int(params.get("offset", 0), "offset"),
                limit=_strict_int(params.get("limit", 128), "limit"),
                query=params.get("query"),
                editable_only=bool(params.get("editable_only", False)),
            )
            return {"id": req_id, "ok": True, "result": res}
        if op == "read":
            sess = self._require_session()
            tensor = params.get("tensor")
            if not isinstance(tensor, str):
                raise ProbeError("invalid_params", "read requires tensor (str)")
            res = sess.read_tensor(
                name=tensor,
                row=_strict_int(params.get("row", 0), "row"),
                col=_strict_int(params.get("col", 0), "col"),
                count=_strict_int(params.get("count", 16), "count"),
            )
            return {"id": req_id, "ok": True, "result": res}
        if op == "edit":
            sess = self._require_session()
            return {"id": req_id, "ok": True, "result": sess.apply_edit(params)}
        if op == "snapshot_net_delta":
            sess = self._require_session()
            return {
                "id": req_id,
                "ok": True,
                "result": sess.snapshot_net_delta(params.get("snapshot_id", "")),
            }
        if op == "apply_scaled_net_delta":
            sess = self._require_session()
            snap_id = params.get("snapshot_id", params.get("base_snapshot_id"))
            return {
                "id": req_id,
                "ok": True,
                "result": sess.apply_scaled_net_delta(params.get("scale"), snap_id),
            }
        if op == "undo":
            sess = self._require_session()
            return {"id": req_id, "ok": True, "result": sess.undo(params.get("edit_id"))}
        if op == "restore":
            sess = self._require_session()
            return {"id": req_id, "ok": True, "result": sess.restore(params.get("tensor"))}
        if op == "check_restore":
            sess = self._require_session()
            return {"id": req_id, "ok": True, "result": sess.check_restore()}
        if op == "http_relay":
            res = http_relay(
                method=params.get("method", "GET"),
                path=params.get("path", "/"),
                headers=params.get("headers") or {},
                body_b64=params.get("body_b64") or "",
                port=params.get("port"),
                timeout_s=params.get("timeout_s", 30.0),
            )
            return {"id": req_id, "ok": True, "result": res}
        raise ProbeError("unknown_op", f"unsupported op: {op}")

    def run_stdio(self) -> int:
        for line in sys.stdin:
            stripped = line.strip()
            if not stripped:
                continue
            req_id = ""
            try:
                payload = json.loads(stripped)
                if not isinstance(payload, dict):
                    raise ProbeError("invalid_json", "request line must be a JSON object")
                req_id = str(payload.get("id", ""))
                response = self.dispatch(payload)
            except json.JSONDecodeError as exc:
                response = {
                    "id": req_id,
                    "ok": False,
                    "error": {"code": "invalid_json", "message": str(exc)},
                }
            except ProbeError as exc:
                response = {
                    "id": req_id,
                    "ok": False,
                    "error": {"code": exc.code, "message": exc.message},
                }
            except Exception as exc:
                response = {
                    "id": req_id,
                    "ok": False,
                    "error": {"code": "internal_error", "message": str(exc)},
                }
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdio", action="store_true", help="Run JSON-lines RPC loop on stdio")
    args = parser.parse_args(argv)
    if args.stdio:
        return StdioServer().run_stdio()
    parser.error("--stdio is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
