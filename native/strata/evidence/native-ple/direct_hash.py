"""Exact Linux O_DIRECT SHA-256, with no buffered read fallback."""

import ctypes as c
import fcntl
import hashlib
import mmap
import os
import stat
import struct
import time


CHUNK = 2 << 20
PAGE = mmap.PAGESIZE
LIBC = c.CDLL(None, use_errno=True)
LIBC.statx.argtypes = (c.c_int, c.c_char_p, c.c_int, c.c_uint, c.c_void_p)
LIBC.mmap.argtypes = (c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int, c.c_int64)
LIBC.mmap.restype = c.c_void_p
LIBC.mincore.argtypes = (c.c_void_p, c.c_size_t, c.c_void_p)
LIBC.munmap.argtypes = (c.c_void_p, c.c_size_t)
BTRFS_IOC_FS_INFO = 0x8400941F
FS_IOC_FIEMAP = 0xC020660B
FIEMAP_UNSAFE = 0xF8E  # UNKNOWN, DELALLOC, ENCODED, ENCRYPTED, UNALIGNED, INLINE, TAIL, UNWRITTEN


class DirectHashError(RuntimeError):
    pass


def need(condition, message):
    if not condition:
        raise DirectHashError(message)


def ctypes_check(status, name):
    if status != 0:
        code = c.get_errno()
        raise OSError(code, f"{name}: {os.strerror(code)}")


def alignment(fd):
    # Linux statx, AT_EMPTY_PATH: query the opened file, not its pathname.
    dio, dio_read = 0x2000, 0x20000
    buf = c.create_string_buffer(256)
    ctypes_check(LIBC.statx(fd, b"", 0x1000, dio | dio_read, buf), "statx")
    (mask,) = struct.unpack_from("=I", buf)
    mem, off = struct.unpack_from("=II", buf, 0x98)
    (off_read,) = struct.unpack_from("=I", buf, 0xB4)
    if mask & dio_read and off_read:
        off = off_read
    if not mask & dio:
        # This kernel's Btrfs doesn't advertise STATX_DIOALIGN. Its direct
        # read checks iov_iter_alignment and offset against fs_info->sectorsize
        # (fs/btrfs/direct-io.c); linux/btrfs.h exposes it on the same fd.
        fs = bytearray(1024)
        try:
            fcntl.ioctl(fd, BTRFS_IOC_FS_INFO, fs, True)
        except OSError as e:
            raise DirectHashError("filesystem did not report supported direct-read alignment") from e
        mem = off = struct.unpack_from("=I", fs, 36)[0]
    need(
        mem > 0 and off > 0 and mem & (mem - 1) == 0 and CHUNK % off == 0,
        "filesystem did not report supported direct-read alignment",
    )
    return mem, off


def extent_flags(fd, size):
    """Bounded FIEMAP iteration without flags that cause sync or read payload."""
    start, combined = 0, 0
    count = 64
    while start < size:
        buf = bytearray(32 + 56 * count)
        struct.pack_into("=QQIIII", buf, 0, start, size - start, 0, 0, count, 0)
        fcntl.ioctl(fd, FS_IOC_FIEMAP, buf, True)
        (n,) = struct.unpack_from("=I", buf, 20)
        need(0 <= n <= count, "invalid FIEMAP response")
        if not n:
            break
        for i in range(n):
            at = 32 + 56 * i
            logical, _, length = struct.unpack_from("=QQQ", buf, at)
            (flags,) = struct.unpack_from("=I", buf, at + 40)
            need(length > 0 and logical + length > start, "FIEMAP did not advance")
            start = logical + length
            combined |= flags
        if flags & 1:  # FIEMAP_EXTENT_LAST
            break
    return combined


class CachedFile:
    """Map without reading pages, then inspect page-cache residency via mincore."""

    def __init__(self, fd, size):
        self.size = size
        self.addr = None
        if size:
            addr = LIBC.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr == c.c_void_p(-1).value:
                ctypes_check(-1, "mmap")
            self.addr = addr

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.addr is not None:
            ctypes_check(LIBC.munmap(self.addr, self.size), "munmap")

    def resident(self, at, length):
        need(at >= 0 and 0 <= length <= self.size - at, "cache observation beyond file")
        if not length:
            return b""
        start = at // PAGE * PAGE
        n = at - start + length
        vec = (c.c_ubyte * ((n + PAGE - 1) // PAGE))()
        ctypes_check(LIBC.mincore(self.addr + start, n, vec), "mincore")
        return bytes(x & 1 for x in vec)


def stamp(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def exact_direct_sha256(path, size, rate):
    need(type(size) is int and size >= 0 and type(rate) is int and rate > 0, "invalid size or rate")
    initial = os.stat(path, follow_symlinks=False)
    need(stat.S_ISREG(initial.st_mode), "expected a regular file, not a symlink")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECT | os.O_CLOEXEC | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        before = stamp(st)
        need(stat.S_ISREG(st.st_mode), "expected a regular file")
        need(stamp(initial) == before, "input identity or extent changed before direct read")
        # Linux can report all pages as resident when the caller does not own
        # the file. Require ownership so mincore supports meaningful checks.
        need(st.st_uid == os.geteuid(), "owner required to observe real page-cache residency")
        need(st.st_size == size, "input does not match pinned size")
        need(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT, "O_DIRECT not active")
        mem, offset = alignment(fd)
        flags = extent_flags(fd, size)
        need(not flags & FIEMAP_UNSAFE, f"FIEMAP flags 0x{flags:x} do not support guarded direct reads")
        effective_align = max(mem, PAGE)
        h = hashlib.sha256()
        with (
            CachedFile(fd, size) as cache,
            mmap.mmap(
                -1, CHUNK + effective_align - 1, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            ) as backing,
        ):
            base = c.addressof(c.c_char.from_buffer(backing))
            gap = -base % effective_align
            with memoryview(backing)[gap : gap + CHUNK] as aligned:
                # Fault and COW each anonymous page before entering Btrfs's
                # no-fault DIO code. No file pages are touched by this write.
                c.memset(base + gap, 0, CHUNK)
                for at in range(0, size, CHUNK):
                    started = time.monotonic()
                    n = min(CHUNK, size - at)
                    old = cache.resident(at, n)
                    with aligned[: ((n + offset - 1) // offset * offset)] as buf:
                        # An aligned request can legitimately return an unaligned
                        # byte count only at the exact pinned EOF.
                        got = os.preadv(fd, (buf,), at)
                        need(got == n, f"short direct read at {at}: {got} != {n}")
                        h.update(buf[:got])
                    new = cache.resident(at, n)
                    need(
                        not any(b and not a for a, b in zip(old, new)),
                        f"O_DIRECT added new page-cache residency at {at}; refusing possible buffered fallback",
                    )
                    time.sleep(max(0.0, n / rate - (time.monotonic() - started)))
        need(
            stamp(os.fstat(fd)) == before == stamp(os.stat(path, follow_symlinks=False)),
            "input identity or extent changed during direct read",
        )
        return h.hexdigest()
    finally:
        os.close(fd)
