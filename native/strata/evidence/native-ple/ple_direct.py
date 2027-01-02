"""Bounded direct I/O for the pinned native PLE CLI."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes as c
import errno
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import time

import direct_hash as d
import ple as p


RATE = 256 << 20
BLOCK = d.CHUNK
FINAL = "Qwen4-35B-A3B-owned-PLE-Q4.gguf"
RECEIPT = "ple-receipt.json"
RECEIPT_LIMIT = 1 << 20


@contextmanager
def buffer(align, stack):
    target = stack.enter_context(
        mmap.mmap(-1, BLOCK + align - 1, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    )
    address = c.addressof(c.c_char.from_buffer(target))
    gap = -address % align
    c.memset(address + gap, 0, BLOCK)
    yield memoryview(target)[gap : gap + BLOCK]


def pace(start, n):
    time.sleep(max(0.0, n / RATE - (time.monotonic() - start)))


class Reader:
    """Bounded read/seek adapter for pinned parser and witness/scan logic."""

    def __init__(self, path, stack, *, fd=None):
        self.path = path
        if path is not None:
            initial = os.stat(path, follow_symlinks=False)
            p.check(stat.S_ISREG(initial.st_mode), "direct input must be a regular file")
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECT | os.O_CLOEXEC | os.O_NONBLOCK)
            stack.callback(os.close, fd)
        self.fd = fd
        before = checked_fd(fd, direct=True)
        self.stamp = d.stamp(before)
        p.check(
            (path is None or self.stamp == d.stamp(initial)) and before.st_uid == os.geteuid(),
            "direct input identity changed or residency cannot be observed",
        )
        self.size = before.st_size
        self.mem, self.off = d.alignment(self.fd)
        flags = d.extent_flags(self.fd, self.size)
        p.check(not flags & d.FIEMAP_UNSAFE, f"unsupported direct input extent flags 0x{flags:x}")
        self.cache = stack.enter_context(d.CachedFile(self.fd, self.size))
        self.buf = stack.enter_context(buffer(max(self.mem, d.PAGE), stack))
        stack.callback(self.buf.release)
        self.pos, self.chunk = 0, -1

    def fileno(self):
        return self.fd

    def seek(self, pos):
        p.check(0 <= pos <= self.size, "read seek outside input")
        self.pos = pos

    def read(self, size):
        p.check(0 <= size <= 16 << 20, "unbounded direct read")
        end = min(self.pos + size, self.size)
        result = bytearray()
        while self.pos < end:
            at = self.pos // BLOCK * BLOCK
            n = min(BLOCK, self.size - at)
            if at != self.chunk:
                start = time.monotonic()
                old = self.cache.resident(at, n)
                with self.buf[: ((n + self.off - 1) // self.off * self.off)] as buf:
                    p.check(os.preadv(self.fd, (buf,), at) == n, "short direct PLE read")
                new = self.cache.resident(at, n)
                p.check(
                    not any(b and not a for a, b in zip(old, new)),
                    f"direct PLE read populated page cache at offset {at}",
                )
                self.chunk = at
                pace(start, n)
            take = min(end - self.pos, at + n - self.pos)
            result.extend(self.buf[self.pos - at : self.pos - at + take])
            self.pos += take
        return bytes(result)

    def unchanged(self):
        p.check(
            self.stamp == d.stamp(os.fstat(self.fd))
            and (self.path is None or self.stamp == d.stamp(os.stat(self.path, follow_symlinks=False))),
            f"direct input identity or extent changed: {self.path}",
        )


def checked_fd(fd, *, direct=False):
    p.check(type(fd) is int and fd >= 3, "invalid inherited descriptor")
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    p.check(flags & os.O_ACCMODE == os.O_RDONLY and not flags & os.O_PATH, "expected read-only descriptor")
    p.check(not direct or flags & os.O_DIRECT, "input descriptor requires O_DIRECT")
    st = os.fstat(fd)
    p.check(stat.S_ISREG(st.st_mode), "expected regular descriptor")
    p.check(st.st_nlink > 0, "descriptor refers to an unlinked file")
    return st


def exact_direct_sha256_fd(fd, size, header_size):
    """Explicit writer-side SHA and header digest on its own held descriptor."""
    with ExitStack() as stack:
        src = Reader(None, stack, fd=fd)
        p.check(src.size == size and 0 < header_size <= min(size, BLOCK), "opened PLE size changed")
        header = src.read(header_size)
        p.check(len(header) == header_size, "short companion header")
        src.seek(0)
        digest = stream_digest(src)
        src.unchanged()
        return digest, hashlib.sha256(header).hexdigest()


def stream_digest(r):
    h = hashlib.sha256()
    while b := r.read(BLOCK):
        h.update(b)
    return h.hexdigest()


def publication(st):
    # Exclude ctime/nlink: unlinking the owned private staging name changes
    # both after publishing. Verification still checks the full change stamp.
    return {"dev": st.st_dev, "ino": st.st_ino, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def native_spec():
    spec = p.get_spec(None)
    p.check(
        hashlib.sha256(p.make_header(spec)).hexdigest()
        == "7867ed34a78155ebbe85126dcc4024ddf204c5d86e2f26846e1180b6de3659fe",
        "native PLE canonical header pin mismatch",
    )
    return spec


def bound_receipt(fd):
    st = checked_fd(fd)
    p.check(0 < st.st_size <= RECEIPT_LIMIT, "invalid PLE receipt size")
    raw = os.pread(fd, st.st_size + 1, 0)
    p.check(
        len(raw) == st.st_size and d.stamp(os.fstat(fd)) == d.stamp(st), "PLE receipt changed while reading"
    )
    return json.loads(raw), d.stamp(st)


def distinct_inodes(*fds):
    p.check(
        len({d.stamp(os.fstat(fd))[:2] for fd in fds}) == len(fds), "PLE inputs must have distinct inodes"
    )


def only_inherited(fds):
    p.check(
        len(set(fds)) == len(fds) and all(fd >= 3 for fd in fds), "expected distinct inherited descriptors"
    )
    actual = set()
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        if fd < 3:
            continue
        try:
            fcntl.fcntl(fd, fcntl.F_GETFD)
        except OSError as e:
            if e.errno != errno.EBADF:
                raise
        else:
            actual.add(fd)
    p.check(actual == set(fds), "missing or unexpected inherited descriptor")


class Output:
    def __init__(self, fd, stack):
        self.fd = fd
        mem, self.off = d.alignment(fd)
        self.buf = stack.enter_context(buffer(max(mem, d.PAGE), stack))
        stack.callback(self.buf.release)
        self.used = self.at = 0

    def _write(self, length):
        start = time.monotonic()
        with self.buf[:length] as chunk:
            p.check(os.pwritev(self.fd, (chunk,), self.at) == length, "short direct PLE write")
        # The private output has no readers. Test each piece for kernel
        # buffered-write fallback without reading or evicting file data.
        with d.CachedFile(self.fd, self.at + length) as cache:
            p.check(not any(cache.resident(self.at, length)), "direct PLE write populated page cache")
        self.at += length
        pace(start, length)

    def write(self, data):
        view = memoryview(data)
        while view:
            n = min(BLOCK - self.used, len(view))
            self.buf[self.used : self.used + n] = view[:n]
            self.used += n
            view = view[n:]
            if self.used == BLOCK:
                self._write(BLOCK)
                self.used = 0

    def finish(self, length):
        p.check(self.at + self.used == length, "companion coverage mismatch")
        if self.used:
            padded = (self.used + self.off - 1) // self.off * self.off
            self.buf[self.used : padded] = bytes(padded - self.used)
            self._write(padded)
        os.ftruncate(self.fd, length)
        os.fsync(self.fd)
        with d.CachedFile(self.fd, length) as cache:
            for at in range(0, length, BLOCK):
                p.check(
                    not any(cache.resident(at, min(BLOCK, length - at))),
                    "companion fsync or truncate populated page cache",
                )
        p.check(os.fstat(self.fd).st_size == length, "wrong final companion size")


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def extract(args, spec):
    if not args.fixture:
        p.check(
            args.output.name == FINAL and args.receipt.name == RECEIPT,
            "use canonical native output and receipt names",
        )
    p.check(
        not os.path.lexists(args.output)
        and not os.path.lexists(args.receipt)
        and args.output.resolve() != args.receipt.resolve(),
        "output or receipt already exists or collides",
    )
    hdr = p.make_header(spec)
    with ExitStack() as stack:
        donor = Reader(args.donor, stack)
        p.check(donor.size == spec["donor"]["size_bytes"], "donor length mismatch")
        start = p.check_donor(donor, spec)
        with (
            tempfile.TemporaryDirectory(dir=args.output.parent) as tmp,
            tempfile.NamedTemporaryFile(dir=args.receipt.parent) as rec,
        ):
            part = Path(tmp) / "companion"
            fd = os.open(part, os.O_RDWR | os.O_DIRECT | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
            try:
                with ExitStack() as buffers:
                    out = Output(fd, buffers)
                    digest = p.scan_donor(donor, spec, start, hdr, out)
                    receipt = p.make_receipt(spec, args.fixture, digest)
                    out.finish(receipt["output"]["size_bytes"])
                if not args.fixture:
                    receipt["publication"] = publication(os.fstat(fd))
                rec.write((json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
                rec.flush()
                os.fsync(rec.fileno())
                donor.unchanged()
                p.check(d.stamp(os.fstat(fd)) == d.stamp(part.stat()), "private output identity changed")
                # Link only complete files. A receipt is the completion marker;
                # these are two no-overwrite atomic links, not one transaction.
                os.link(part, args.output)
                receipt_linked = False
                try:
                    sync_dir(args.output.parent)
                    os.link(rec.name, args.receipt)
                    receipt_linked = True
                    sync_dir(args.receipt.parent)
                except OSError:
                    if receipt_linked:
                        args.receipt.unlink()
                    args.output.unlink()
                    sync_dir(args.output.parent)
                    if receipt_linked:
                        sync_dir(args.receipt.parent)
                    raise
            finally:
                os.close(fd)


def verify_inputs(out, donor, receipt, spec, fixture, *, require_local_publication=False):
    p.check(
        isinstance(receipt, dict) and receipt.get("mode") == ("fixture" if fixture else "native"),
        "expected a native PLE receipt" if not fixture else "wrong receipt mode",
    )
    p.check(donor.size == spec["donor"]["size_bytes"], "donor length mismatch")
    if not fixture:
        record = receipt.get("publication")
        p.check(
            isinstance(record, dict)
            and set(record) == {"dev", "ino", "bytes", "mtime_ns"}
            and all(type(x) is int and x >= 0 for x in record.values())
            and record["bytes"] == p.ALIGN + spec["coverage"]["emitted_rows"] * p.ROW_BYTES,
            "invalid native PLE publication record",
        )
        if require_local_publication:
            p.check(
                record == publication(os.fstat(out.fileno())),
                "PLE publication identity does not match the held companion",
            )
    hdr = p.make_header(spec)
    rows = spec["coverage"]["emitted_rows"]
    meta, table, start = p.read_header(out, p.ALIGN)
    p.check(
        meta.get("general.architecture") == "strata-ple"
        and start == p.ALIGN
        and table == {p.TENSOR: ([128, rows], 20, 0)},
        "not an exact v3 native IQ4_NL companion",
    )
    p.check(out.size == p.ALIGN + rows * p.ROW_BYTES, "companion coverage mismatch (truncated or padded)")
    p.check(out.read(p.ALIGN) == hdr, "companion header differs from pinned metadata")
    p.check_witnesses(out, start, spec)
    digest = stream_digest(out)
    want = p.make_receipt(spec, fixture, digest)
    if not fixture:
        want["publication"] = record
    p.check(
        json.dumps(receipt, sort_keys=True) == json.dumps(want, sort_keys=True),
        "receipt binding or output digest mismatch",
    )
    start = p.check_donor(donor, spec)
    p.check(p.scan_donor(donor, spec, start, hdr) == digest, "companion differs from exact donor prefix")
    out.unchanged()
    donor.unchanged()
    return digest


def verify(args, spec):
    # Portable verification checks bytes and the pinned donor, not a Frame
    # basename, device or inode. Only the writer's verify-fd binds publication.
    with ExitStack() as stack:
        rec = os.open(args.receipt, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        stack.callback(os.close, rec)
        receipt, before = bound_receipt(rec)
        out, donor = Reader(args.output, stack), Reader(args.donor, stack)
        distinct_inodes(out.fileno(), donor.fileno(), rec)
        digest = verify_inputs(out, donor, receipt, spec, bool(args.fixture))
        p.check(
            d.stamp(os.fstat(rec)) == before == d.stamp(os.stat(args.receipt, follow_symlinks=False)),
            "PLE receipt identity changed",
        )
    print(digest)


def verify_fds(args, spec):
    fds = [args.donor_fd, args.output_fd, args.receipt_fd]
    if args.spec_fd >= 0:
        fds.append(args.spec_fd)
    only_inherited(fds)
    for fd in fds[:2]:
        checked_fd(fd, direct=True)
    checked_fd(fds[2])
    if args.spec_fd >= 0:
        checked_fd(args.spec_fd)
    distinct_inodes(*fds[:3])
    receipt, before = bound_receipt(fds[2])
    p.check(isinstance(receipt, dict) and receipt.get("mode") == "native", "expected a native PLE receipt")
    p.check(os.fstat(fds[0]).st_size == spec["donor"]["size_bytes"], "donor length mismatch")
    p.check(
        receipt.get("publication") == publication(os.fstat(fds[1])),
        "PLE publication identity does not match the held companion",
    )
    with ExitStack() as stack:
        donor, out = (Reader(None, stack, fd=fd) for fd in fds[:2])
        digest = verify_inputs(out, donor, receipt, spec, False, require_local_publication=True)
        p.check(d.stamp(os.fstat(fds[2])) == before, "PLE receipt identity changed")
    print(digest)


def spec_from_fd(fd):
    """Bounded strict read of an operator-supplied per-source PLE spec."""
    st = checked_fd(fd)
    p.check(0 < st.st_size <= 4 << 20, "invalid per-source PLE spec size")
    raw = os.pread(fd, st.st_size + 1, 0)
    p.check(len(raw) == st.st_size, "PLE spec changed while reading")
    with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as tmp:
        tmp.write(raw)
    try:
        spec = p.get_spec(Path(tmp.name))
    finally:
        os.unlink(tmp.name)
    p.check(d.stamp(os.fstat(fd)) == d.stamp(st), "PLE spec identity changed")
    return spec


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("extract", "verify"):
        pa = sub.add_parser(name, allow_abbrev=False)
        for flag in ("donor", "output", "receipt"):
            pa.add_argument("--" + flag, type=Path, required=True)
        pa.add_argument("--fixture", type=Path)
    pa = sub.add_parser("verify-fd", allow_abbrev=False)
    for flag in ("donor-fd", "output-fd", "receipt-fd"):
        pa.add_argument("--" + flag, type=int, required=True)
    pa.add_argument(
        "--spec-fd",
        type=int,
        default=-1,
        help="descriptor of an operator per-source PLE spec; default is the pinned native spec",
    )
    a = cli.parse_args()
    try:
        fixture = getattr(a, "fixture", None)
        if a.command == "verify-fd" and a.spec_fd >= 0:
            spec = spec_from_fd(a.spec_fd)
        else:
            spec = p.get_spec(fixture) if fixture else native_spec()
        {"extract": extract, "verify": verify, "verify-fd": verify_fds}[a.command](a, spec)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, struct.error) as e:
        sys.exit(f"PLE {a.command}: {e}")


if __name__ == "__main__":
    main()
