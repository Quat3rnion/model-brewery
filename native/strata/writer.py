"""Write a derived, text-only Qwen4 Balanced STRATA v1.2 prototype."""

import argparse
from collections import namedtuple
from contextlib import ExitStack
import ctypes as c
import fcntl
import hashlib
from itertools import combinations
import json
import math
import mmap
import os
from pathlib import Path
import re
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
import zstandard as zstd

import direct_hash as d


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
PAGE, CHUNK, ROWS = 16384, 1 << 20, 64
DIRECT_RATE = 256 << 20
SB = {3: 102, 4: 134, 5: 166, 6: 198, 8: 262}
ENTRY = struct.Struct("<QQ32sIIQ")
EXPERT = struct.Struct("<HBBHHQIIII")
FIRST = b"STRATA\0\x01" + struct.pack("<IHHH", 1, 0, 6, 1) + bytes(14)
ORDER = (1, 2, 4, 3, 5, 0)
SOURCE = "Quat3rnion/Qwen4-35B-A3B-BF16-abliterated"
REV = "ef7fef290f00f6ee7677fd324508a32acf41d4d1"
TREE = "d02e63a69d42b253084fb6691af029607cb6e7ad4fb3c86ddb2afddc25187645"
BASE = "Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb"
TEMPLATE = "strata-engine/Qwen4-35B-A3B-Strata@e41f3637798568c4e0f7844bf14c217bbbe0f69e"
RUNTIME = "Niko1221/Strata@209be8e612f987e3f1ccb76f74e2dd16368106eb"
ROOT = "model.language_model.layers."
# The Balanced text geometry. The tests run the same path on a smaller one.
Geometry = namedtuple("Geometry", "hidden ffn layers experts lookup trunk")
BALANCED = Geometry(2048, 512, 40, 256, 891, 894)
PLE_VERIFIER = EVIDENCE / "native-ple"
PLE_PROFILE_SCRIPT_SHA256 = "29453c15bf571a93d83bd35c83d40b5441921a96ececebc8f0407bd8ab69c634"
PLE_SCRIPT_SHA256 = "e3b8eab58e9f5bf1e12644761718dfa1387cb230f7113691dbc3d8e6f37c7536"
PLE_DIRECT_IO_SHA256 = "a34a4055adf6ba7677c7e4ca68148e67e073ba71f24a03dc914fc74d09d0dcaa"
PLE_SPEC_SHA256 = "11f2bb7726654b29bbf84b561358a41688fd2598f0d9ab5a2900f7229ba8fd15"
PLE_BOOTSTRAP = """
import builtins, json, sys, types

def load_ple_bundle(bundle, directory):
    modules = {}
    def pinned_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in modules:
            return modules[name]
        return builtins.__import__(name, globals, locals, fromlist, level)
    for name in ("direct_hash", "ple", "ple_direct"):
        p = directory + "/" + name + ".py"
        module = modules[name] = types.ModuleType(name)
        module.__file__ = p
        module.__dict__["__builtins__"] = vars(builtins) | {"__import__": pinned_import}
        exec(compile(bundle[name], p, "exec"), module.__dict__)
    return modules["ple_direct"]

if __name__ == "__main__":
    d = sys.argv.pop(1)
    load_ple_bundle(json.load(sys.stdin), d).main()
"""
PIN = {
    "index": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "config": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "edit_record": "b556e60255185c51b2191027221659c29354aa9eda37313adf82e6c6bd41c8c5",
    "shards": "32afe2f321c11715a770d3575251f9723656507b79938619598f634b24ad4b3b",
    "header": "71c501e456e3a8495dba0c5a7685e0937a1e53675ba2eb0759c19c4b28578ec4",
    "s0": "7bd3afe15bb34dd6caf7a586d622920f65267885c683034e9ba27708e1a56df0",
    "s3": "a2d6b1f9a4315e7256c05f1c58c2b37581a0f08169897cc4b437a2a50f8cde72",
    "s5": "1ee7c7f320be9da689ab6d57ff09b44542e02cabd944c5b4b240976f99407092",
}
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
SHARD = re.compile(r"model-[0-9]{5}-of-00033\.safetensors")
MANIFEST_METADATA = ("model.safetensors.index.json", "config.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def align(n, block=PAGE):
    return (n + block - 1) // block * block


def pinned(path, size, digest):
    with path.open("rb") as f:
        b = f.read(size + 1)
    require(len(b) <= size and hashlib.sha256(b).hexdigest() == digest, f"metadata pin mismatch: {path}")
    return b


def read_source_manifest(path):
    """Load an opt-in per-source manifest; return it with the manifest's own SHA-256."""
    with path.open("rb") as f:
        raw = f.read(CHUNK + 1)
    require(len(raw) <= CHUNK, "source manifest exceeds the bounded read")
    man = strict_json(raw)
    require(
        isinstance(man, dict)
        and type(man.get("schema_version")) is int
        and man["schema_version"] == 1
        and set(man) == {"schema_version", "source", "files", "ple"},
        "source manifest must be schema version 1 with source, files and ple",
    )
    source = man["source"]
    require(
        isinstance(source, dict)
        and set(source) == {"repo", "revision", "tree_sha256"}
        and isinstance(source["repo"], str)
        and source["repo"]
        and isinstance(source["revision"], str)
        and HEX40.fullmatch(source["revision"])
        and isinstance(source["tree_sha256"], str)
        and HEX64.fullmatch(source["tree_sha256"]),
        "invalid source manifest source identity",
    )
    files = man["files"]
    require(
        isinstance(files, dict) and set(MANIFEST_METADATA) <= set(files),
        "source manifest must pin the index and config",
    )
    shards = {name for name in files if name.endswith(".safetensors")}
    require(
        len(shards) == 33 and all(SHARD.fullmatch(name) for name in shards),
        "source manifest must pin exactly 33 Qwen4 shards",
    )
    require(set(files) == set(MANIFEST_METADATA) | shards, "unexpected source manifest file entry")
    for name, entry in files.items():
        require(
            isinstance(entry, dict)
            and set(entry) == {"size", "sha256"}
            and type(entry["size"]) is int
            and entry["size"] > 0
            and isinstance(entry["sha256"], str)
            and HEX64.fullmatch(entry["sha256"]),
            f"invalid source manifest pin: {name}",
        )
    ple = man["ple"]
    require(
        isinstance(ple, dict)
        and {"source", "donor", "coverage", "hash_arrays", "witnesses"} <= set(ple)
        and set(ple) <= {"source", "donor", "coverage", "hash_arrays", "witnesses", "evidence"},
        "source manifest must carry inline per-source PLE evidence",
    )
    require(ple["source"] == man["source"], "source manifest PLE evidence does not bind the manifest source")
    donor = ple["donor"]
    require(
        isinstance(donor, dict)
        and isinstance(donor.get("sha256"), str)
        and HEX64.fullmatch(donor["sha256"])
        and type(donor.get("size_bytes")) is int
        and donor["size_bytes"] > 0,
        "invalid source manifest PLE donor pin",
    )
    coverage = ple["coverage"]
    require(
        isinstance(coverage, dict)
        and type(coverage.get("emitted_rows")) is int
        and coverage["emitted_rows"] > 0,
        "invalid source manifest PLE coverage",
    )
    require(
        isinstance(ple["hash_arrays"], dict) and isinstance(ple["witnesses"], dict) and ple["witnesses"],
        "invalid source manifest PLE hash arrays or witnesses",
    )
    if "evidence" in ple:
        require(isinstance(ple["evidence"], dict), "invalid source manifest PLE evidence record")
    return man, hashlib.sha256(raw).hexdigest()


def manifest_file(path, entry):
    require(entry["size"] <= CHUNK, "oversized source metadata")
    with path.open("rb") as f:
        b = f.read(entry["size"] + 1)
    require(
        len(b) == entry["size"] and hashlib.sha256(b).hexdigest() == entry["sha256"],
        f"source manifest pin mismatch: {path}",
    )
    return b


def strict_json(b):
    def pairs(items):
        obj = dict(items)
        require(len(obj) == len(items), "duplicate JSON key")
        return obj

    return json.loads(b, object_pairs_hook=pairs)


def readat(f, offset, length):
    b = os.pread(f.fileno(), length, offset)
    require(len(b) == length, f"short read: {f.name} at {offset}")
    return b


def stat_stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def stamp(f):
    return stat_stamp(os.fstat(f.fileno()))


def open_input(stack, path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    f = stack.enter_context(os.fdopen(fd, "rb"))
    info = os.fstat(fd)
    require(stat.S_ISREG(info.st_mode), f"not a regular file: {path}")
    return f, stat_stamp(info)


def direct_buffer(stack):
    # All supported power-of-two memory alignments up to this block size
    # can use one buffer across the shard descriptors.
    block = d.CHUNK
    backing = stack.enter_context(mmap.mmap(-1, 2 * block - 1, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS))
    base = c.addressof(c.c_char.from_buffer(backing))
    gap = -base % block
    c.memset(base + gap, 0, block)  # Fault Btrfs's no-fault DIO buffer first.
    return stack.enter_context(memoryview(backing)[gap : gap + block])


def pace(started, length):
    time.sleep(max(0.0, length / DIRECT_RATE - (time.monotonic() - started)))


class DirectReader:
    def __init__(self, stack, fd, path, buffer):
        self.fd, self.path, self.buffer = fd, path, buffer
        st = os.fstat(fd)
        self.before = stat_stamp(st)
        require(
            stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid(),
            f"direct input needs an owned regular file: {path}",
        )
        require(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT, f"O_DIRECT not active: {path}")
        mem, self.off = d.alignment(fd)
        require(mem <= d.CHUNK, f"unsupported direct memory alignment: {path}")
        self.size = st.st_size
        flags = d.extent_flags(fd, self.size)
        require(not flags & d.FIEMAP_UNSAFE, f"unsupported direct extents 0x{flags:x}: {path}")
        self.cache = stack.enter_context(d.CachedFile(fd, self.size))

    def unchanged(self):
        return stat_stamp(os.fstat(self.fd)) == self.before == stat_stamp(self.path.stat())

    def read_at(self, offset, length, *, cold=False):
        require(
            0 <= length <= d.CHUNK and 0 <= offset <= self.size - length,
            f"short or unbounded read: {self.path} at {offset}",
        )
        end = offset + length
        at = offset // self.off * self.off
        result = bytearray()
        while length and at < end:
            request = min(d.CHUNK, align(end - at, self.off))
            n = min(request, self.size - at)
            started = time.monotonic()
            old = self.cache.resident(at, n)
            require(not cold or not any(old), f"output pages resident before readback at {at}")
            with self.buffer[:request] as buf:
                got = os.preadv(self.fd, (buf,), at)
                require(got == n, f"short direct read: {self.path} at {at}")
                result.extend(buf[max(0, offset - at) : min(got, end - at)])
            new = self.cache.resident(at, n)
            require(
                not any(b and not a for a, b in zip(old, new)),
                f"direct read populated page cache: {self.path} at {at}",
            )
            pace(started, request)
            at += request
        return bytes(result)


def open_shard(stack, path, length, digest, buffer=None):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_DIRECT)
    stack.callback(os.close, fd)
    before = stat_stamp(os.fstat(fd))
    require(before[2] == length, f"file does not match the pinned size: {path}")
    f = DirectReader(stack, fd, path, buffer if buffer is not None else direct_buffer(stack))
    h = hashlib.sha256()
    for at in range(0, length, d.CHUNK):
        h.update(f.read_at(at, min(d.CHUNK, length - at)))
    require(
        h.hexdigest() == digest and f.before == before and f.unchanged(),
        f"file does not match the pinned digest: {path}",
    )
    return f, before


def ple_bundle(directory):
    return {
        name: pinned(directory / (name + ".py"), CHUNK, digest)
        for name, digest in (
            ("ple_direct", PLE_SCRIPT_SHA256),
            ("ple", PLE_PROFILE_SCRIPT_SHA256),
            ("direct_hash", PLE_DIRECT_IO_SHA256),
        )
    }


def production_ple_spec(directory):
    source = {"repo": SOURCE, "revision": REV, "tree_sha256": TREE}
    spec = strict_json(pinned(directory / "native-spec.json", CHUNK, PLE_SPEC_SHA256))
    require(spec["source"] == source, "native PLE verifier source differs from the writer source")
    return spec


def verify_ple(stack, paths, manifest=None):
    ple_path, donor_path, receipt_path = paths
    require(
        ple_path.name == "Qwen4-35B-A3B-owned-PLE-Q4.gguf" and receipt_path.name == "ple-receipt.json",
        "use canonical Frame-local PLE publication names",
    )

    def held(path, flags=0):
        f = stack.enter_context(
            os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC | flags), "rb")
        )
        st = os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode), f"not a regular file: {path}")
        return f, stat_stamp(st)

    recf, recstamp = held(receipt_path)
    raw = recf.read(CHUNK + 1)
    require(0 < len(raw) == recstamp[2] <= CHUNK, "invalid PLE receipt size")
    rec = strict_json(raw)
    require(
        isinstance(rec, dict)
        and type(rec.get("schema_version")) is int
        and rec["schema_version"] == 1
        and rec.get("mode") == "native",
        "a version 1 native PLE receipt is required; fixture and engineering modes are forbidden",
    )
    if manifest is None:
        spec = production_ple_spec(PLE_VERIFIER)
        require(
            rec.get("source") == spec["source"],
            "native PLE receipt source does not match the edited BF16 pin",
        )
    else:
        # Per-source mode verifies against the manifest's inline PLE evidence,
        # never the fixed pinned donor.
        spec = manifest["ple"]
        require(
            rec.get("source") == spec["source"],
            "native PLE receipt source does not match the manifest PLE evidence",
        )

    bundle = ple_bundle(PLE_VERIFIER)
    rows = spec["coverage"]["emitted_rows"]
    native = {
        "gguf_version": 3,
        "tensor_name": "per_layer_token_embd.weight",
        "shape": [128, rows],
        "ggml_type": 20,
        "tensor_offset": 0,
        "data_start": 4096,
        "row_bytes": 72,
    }
    length = 4096 + rows * 72
    output = rec.get("output")
    digest = output.get("sha256") if isinstance(output, dict) else None
    require(
        isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
        "invalid native PLE receipt output SHA-256",
    )
    ple, plestamp = held(ple_path, os.O_DIRECT)
    donor, donorstamp = held(donor_path, os.O_DIRECT)
    publication = dict(zip(("dev", "ino", "bytes", "mtime_ns"), plestamp[:4]))
    record = rec.get("publication")
    if record != publication:
        stale = sorted(
            key
            for key, value in publication.items()
            if not isinstance(record, dict) or record.get(key) != value
        )
        require(
            False,
            "native PLE receipt publication record does not match the held companion "
            f"(differs: {', '.join(stale) or 'extra fields'}). Btrfs can change the device "
            "number at a mount; publish the companion receipt again",
        )
    want = {
        "schema_version": 1,
        "mode": "native",
        "source": spec["source"],
        "donor": spec["donor"],
        "coverage": spec["coverage"],
        "format": native,
        "evidence": spec.get("evidence", {}),
        "publication": publication,
        "output": {"sha256": digest, "size_bytes": length},
    }
    require(
        json.dumps(rec, sort_keys=True) == json.dumps(want, sort_keys=True),
        "native PLE receipt donor, native GGUF layout, coverage or evidence does not match the pin",
    )

    require(plestamp[2] == length, "native PLE file does not match the pinned size")
    require(donorstamp[2] == spec["donor"]["size_bytes"], "PLE donor does not match the pinned size")
    inputs = ((ple, plestamp, ple_path), (donor, donorstamp, donor_path), (recf, recstamp, receipt_path))
    require(len({before[:2] for _, before, _ in inputs}) == 3, "PLE input files must be distinct")

    def unchanged():
        for f, before, path in inputs:
            require(
                stamp(f) == before and stat_stamp(path.stat(follow_symlinks=False)) == before,
                f"PLE input changed during verification or conversion: {path}",
            )

    # Only exact module bytes go to isolated Python; no source is subsequently
    # reopened, and no /proc/self/fd path alias the child might resolve.
    unchanged()
    argv = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        "-c",
        PLE_BOOTSTRAP,
        str(PLE_VERIFIER),
        "verify-fd",
        "--output-fd",
        str(ple.fileno()),
        "--donor-fd",
        str(donor.fileno()),
        "--receipt-fd",
        str(recf.fileno()),
    ]
    fds = [f.fileno() for f, _, _ in inputs]
    if manifest is not None:
        spec_dir = stack.enter_context(tempfile.TemporaryDirectory())
        spec_path = Path(spec_dir) / "ple-spec.json"
        spec_path.write_bytes(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode())
        spec_fd = os.open(spec_path, os.O_RDONLY | os.O_CLOEXEC)
        stack.callback(os.close, spec_fd)
        argv += ["--spec-fd", str(spec_fd)]
        fds.append(spec_fd)
    result = subprocess.run(
        argv,
        input=json.dumps({name: code.decode("utf-8") for name, code in bundle.items()}).encode(),
        capture_output=True,
        pass_fds=tuple(fds),
    )
    require(
        result.returncode == 0,
        f"independent native PLE verification failed: {result.stderr.decode(errors='replace').strip()}",
    )
    require(result.stdout == (digest + "\n").encode("ascii"), "independent PLE verifier SHA-256 mismatch")
    unchanged()
    namespace = {"__name__": "writer_ple_bootstrap"}
    exec(PLE_BOOTSTRAP, namespace)
    direct = namespace["load_ple_bundle"](bundle, str(PLE_VERIFIER))
    try:
        actual, header_digest = direct.exact_direct_sha256_fd(ple.fileno(), length, native["data_start"])
    except RuntimeError as e:
        raise ValueError(str(e)) from e
    require(actual == digest, "opened PLE SHA-256 mismatch")
    unchanged()
    return {
        **want,
        "receipt_sha256": hashlib.sha256(raw).hexdigest(),
        "hash_arrays": spec["hash_arrays"],
        "header_sha256": header_digest,
        "verifier": {
            "script_sha256": PLE_SCRIPT_SHA256,
            "profile_script_sha256": PLE_PROFILE_SCRIPT_SHA256,
            "direct_io_sha256": PLE_DIRECT_IO_SHA256,
            "native_spec_sha256": PLE_SPEC_SHA256,
        },
    }, unchanged


class Safetensors:
    """Only exact pinned shard files and explicit C-order BF16 shapes are accepted.

    With ``manifest`` the pinned hub and edit-record are replaced by the opt-in
    per-source manifest pins; layout and shape checks are unchanged.
    """

    def __init__(self, directory, stack, manifest=None):
        if manifest is None:
            index = pinned(directory / "model.safetensors.index.json", CHUNK, PIN["index"])
            config = pinned(directory / "config.json", CHUNK, PIN["config"])
            pinned(directory / "edit-record.json", CHUNK, PIN["edit_record"])
            hub = strict_json(pinned(EVIDENCE / "edited.hub.json", CHUNK, PIN["shards"]))
            require(hub["id"] == SOURCE and hub["sha"] == REV, "wrong HF repository or revision")
            shards = [
                (item["rfilename"], item["size"], item["lfs"]["sha256"])
                for item in hub["siblings"]
                if item["rfilename"].endswith(".safetensors")
            ]
        else:
            files = manifest["files"]
            index = manifest_file(
                directory / "model.safetensors.index.json", files["model.safetensors.index.json"]
            )
            config = manifest_file(directory / "config.json", files["config.json"])
            shards = [
                (name, entry["size"], entry["sha256"])
                for name, entry in sorted(files.items())
                if name.endswith(".safetensors")
            ]
        self.index = strict_json(index)["weight_map"]
        self.config = strict_json(config)
        self.files = {}
        buffer = direct_buffer(stack)
        for name, size, digest in shards:
            f, before = open_shard(stack, directory / name, size, digest, buffer)
            (size,) = struct.unpack("<Q", f.read_at(0, 8))
            require(0 < size <= CHUNK, f"unexpected safetensors header size: {name}")
            header = strict_json(f.read_at(8, size))
            expected = {key for key, shard in self.index.items() if shard == name}
            require(header.keys() - {"__metadata__"} == expected, f"inconsistent index: {name}")
            self.files[name] = (f, before, 8 + size, header)
        require(
            len(self.files) == 33 and set(self.files) == set(self.index.values()),
            "wrong number of source shards",
        )

    def tensor(self, name, shape):
        f, before, base, header = self.files[self.index[name]]
        info = header[name]
        lo, hi = info["data_offsets"]
        require(
            info["dtype"] == "BF16"
            and info["shape"] == list(shape)
            and 0 <= lo <= hi <= before[2] - base
            and hi - lo == 2 * math.prod(shape),
            f"ambiguous dtype, orientation or extent: {name}",
        )
        return f, base + lo, tuple(shape)

    def unchanged(self):
        require(
            all(f.unchanged() for f, _, _, _ in self.files.values()), "source shard changed during conversion"
        )


def check_ple_constants(source, spec):
    require(
        spec["coverage"] == production_ple_spec(PLE_VERIFIER)["coverage"], "unsupported Balanced PLE geometry"
    )
    for key, suffix, count in (
        ("layer_multipliers", "layer_multipliers", 3),
        ("head_offsets", "ngram_heads_offsets", 16),
        ("head_vocab_sizes", "ngram_heads_vocab_sizes", 16),
    ):
        name = ROOT + "1.ple.ple_embedding." + suffix
        f, before, base, header = source.files[source.index[name]]
        info = header[name]
        lo, hi = info["data_offsets"]
        require(
            info["dtype"] == "I64"
            and info["shape"] == [count]
            and 0 <= lo <= hi <= before[2] - base
            and hi - lo == 8 * count,
            f"invalid source PLE constants: {name}",
        )
        values = struct.unpack(f"<{count}q", f.read_at(base + lo, hi - lo))
        require(
            list(values) == spec["hash_arrays"][key], f"source PLE constants differ from the donor: {name}"
        )


def bf16(bits):
    a = (bits.astype("<u4") << 16).view("<f4")
    require(np.isfinite(a).all(), "source tensor contains non-finite weights")
    return a


def fwht128(x):
    y = np.array(x, dtype="<f4", order="C", copy=True)
    require(y.ndim == 2 and y.shape[-1] % 128 == 0, "unaligned FWHT input axis")
    for stride in (1, 2, 4, 8, 16, 32, 64):
        view = y.reshape(-1, 2, stride)
        a, b = view[:, 0].copy(), view[:, 1].copy()
        view[:, 0], view[:, 1] = a + b, a - b
    return y * np.float32(0.08838834764831845)


def pack_sk(x, code):
    require(code in SB and x.ndim == 2 and x.shape[-1] % 256 == 0, "unsupported S_K input")
    g = x.reshape(-1, 4, 64)
    half = np.float32(127 if code == 8 else ((1 << code) - 1) / 2)
    ideal = np.max(np.abs(g), axis=2) / half
    with np.errstate(over="ignore"):
        D = ideal.max(axis=1).astype("<f2")
    require(np.isfinite(D).all(), "weight exceeds finite S_K scale")
    d = D.astype("<f4")[:, None]
    u = np.clip(np.rint(np.divide(ideal, d, out=np.zeros_like(ideal), where=d != 0) * 255), 0, 255).astype(
        "u1"
    )
    eff = (d * (u.astype("<f4") / np.float32(255)))[:, :, None]
    q = np.divide(g, eff, out=np.zeros_like(g), where=eff != 0)
    if code == 8:
        payload = np.clip(np.rint(q), -127, 127).astype("i1").view("u1").reshape(-1, 256)
    else:
        q = np.clip(np.rint(q + half), 0, (1 << code) - 1).astype("u1").reshape(-1, 256)

        def plane(bits, shift):
            n = 8 // bits
            return np.bitwise_or.reduce(
                (
                    ((q >> shift) & ((1 << bits) - 1)).reshape(-1, 256 // n, n)
                    << (np.arange(n, dtype="u1") * bits)
                ),
                axis=2,
            )

        lo = 2 if code == 3 else 4
        payload = plane(lo, 0)
        if code != lo:
            payload = np.concatenate((payload, plane(code - lo, lo)), axis=1)
    return np.concatenate((D.view("u1").reshape(-1, 2), u, payload), axis=1).tobytes()


def pack_rows(rows, fmt, scales=None):
    # Dense BF16/F32 are in natural coordinates. Only S_K reads FWHT activations.
    x = bf16(rows)
    if fmt == "BF16":
        return rows.tobytes()
    if fmt == "F32":
        return x.tobytes()
    require(fmt in {f"S{c}_K" for c in SB}, f"unsupported source storage: {fmt}")
    if scales is not None:
        x *= scales.astype("<f4")
    return pack_sk(fwht128(x), int(fmt[1]))


def slab(gu, dn, codes, scales):
    # x' = H x; a' = H(SwiGLU / s). Hence W'_dn = (W_dn * s) H.
    require(np.isfinite(scales).all() and (scales > 0).all(), "invalid expert scales")
    yield scales.astype("<f2").tobytes()
    for matrix, code, s in ((gu, codes[0], None), (dn, codes[1], scales)):
        for rows in matrix:
            yield pack_rows(rows, f"S{code}_K", s)


def bfrows(desc, expert=None):
    f, offset, shape = desc
    if expert is not None:
        require(len(shape) == 3 and 0 <= expert < shape[0], "wrong expert tensor or index")
        shape = shape[1:]
        offset += expert * math.prod(shape) * 2
    rows = shape[0]
    cols = math.prod(shape[1:])
    for i in range(0, rows, ROWS):
        n = min(ROWS, rows - i)
        yield np.frombuffer(f.read_at(offset + i * cols * 2, n * cols * 2), "<u2").reshape(n, cols)


def e8p():
    # Fixed public Q4 codebook; unused by Balanced's selected codecs.
    result = bytearray(8)
    for value, size, background in (
        (2, 2, 0),
        (0, 0, 1),
        (4, 1, 0),
        (2, 4, 0),
        (3, 1, 1),
        (2, 6, 0),
        (3, 2, 1),
    ):
        for chosen in combinations(range(8), size):
            result.extend(value if j in chosen else background for j in range(8))
    for four in range(8):
        for a, b in combinations((j for j in range(8) if j != four), 2):
            if (four + a + b) % 2 == 0:
                result.extend(4 if j == four else 2 if j in (a, b) else 0 for j in range(8))
    require(len(result) == 2048, "invalid fixed E8P codebook")
    return bytes(result)


def expert_layout(directory, hidden, ffn, layers, experts, length):
    require(len(directory) == layers * experts * EXPERT.size, "wrong expert directory length")
    items = list(EXPERT.iter_unpack(directory))
    pairs = {(4, 5), (3, 4), (6, 6), (5, 6), (6, 8)}
    for i, (eid, gu, dn, cluster, flags, off, size, down, a, b) in enumerate(items):
        require(
            eid == i % experts and (gu, dn) in pairs and flags == 1 and cluster <= 2 and a == b == 0,
            f"invalid Balanced directory entry {i}",
        )
        want = 2 * ffn + (2 * ffn * hidden // 256) * SB[gu]
        require(
            down == want and size == align(want + (hidden * ffn // 256) * SB[dn]),
            f"wrong down offset or slab size for entry {i}",
        )
    physical = sorted(enumerate(items), key=lambda item: item[1][5])
    at = 0
    for _, ent in physical:
        require(ent[5] == at, "gap or overlap in expert slabs")
        at += ent[6]
    require(at == length, "wrong total expert size")
    return items, physical


def auxiliary(items, layers, experts):
    # Uncalibrated equal prior; runtime stable-sorts per-byte score for residency.
    p = 1.0 / experts
    profile = b"STRP" + struct.pack("<I", len(items))
    profile += b"".join(
        struct.pack("<HHffI", i // experts, i % experts, p, p / row[6], row[6]) for i, row in enumerate(items)
    )
    rank = np.tile(np.arange(experts, dtype="<i2"), layers).tobytes()
    return dict(zip(("sq.e8p_tables", "sq.expert_profile_strp", "sq.rank_map"), (e8p(), profile, rank)))


def provenance(mock, manifest=None):
    common = {
        "approach": "derived text weights; deterministic max-abs S_K v1",
        "numpy": np.__version__,
        "zstandard": zstd.__version__,
        "runtime_reference": RUNTIME,
        "mock": mock,
        "release_qualified": False,
        "official_equivalence": False,
    }
    if not mock:
        common.update(
            {
                "published_source_tree_sha256": TREE,
                "source_binding": "all 33 LFS files plus index/config/edit-record verified by SHA-256",
                "layout_assignment": TEMPLATE,
                "official_calibration_reused": False,
                "runtime_qualified": False,
                "generation_and_release_gated": True,
                "text_trunk_tensors_reencoded": 891,
                "fused_routed_tensors_reencoded": 80,
                "expert_slabs_reencoded": 10240,
                "wsp": "generated unit FP16 scales; no calibrated scales reused",
                "expert_profile": "generated uniform prior; identity rank fallback",
                "runtime_scope": "ONLY pinned strata-q4-lite CUDA/HIP --ids/--jobs, non-draft text; "
                "Section 2 consumers are unsupported; native model inference unverified",
                "section2": "zero placeholders for Brewery-mandated extents; no S2 data carried",
                "section5": {"role": "reused standalone codec/FWHT golden vectors only", "sha256": PIN["s5"]},
            }
        )
        if manifest is None:
            # A manifest source has no edit record to support these two claims.
            common.update({"base": BASE, "edited_source_tensors_covered": 120, "source": f"{SOURCE}@{REV}"})
        else:
            source = manifest["source"]
            common.update(
                {
                    "source": f"{source['repo']}@{source['revision']}",
                    "published_source_tree_sha256": source["tree_sha256"],
                    "source_manifest_sha256": manifest["sha256"],
                    "source_binding": "all 33 shards plus index/config verified by SHA-256 against the "
                    "operator source manifest; no edit-record",
                }
            )
    return common


def manifest_bytes(man):
    frame = zstd.ZstdCompressor(level=9).compress(
        json.dumps(man, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )
    padding = align(len(frame)) - len(frame)
    if 0 < padding < 8:
        padding += PAGE
    return frame + (struct.pack("<II", 0x184D2A50, padding - 8) + bytes(padding - 8) if padding else b"")


class DirectOutput:
    def __init__(self, fd, buffer):
        self.fd, self.buffer = fd, buffer
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_DIRECT)
        require(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT, "O_DIRECT not active on output")
        mem, read_off = d.alignment(fd)
        require(mem <= d.CHUNK and PAGE % read_off == 0, "unsupported direct STRATA alignment")
        # Offsets and lengths for writes are always STRATA-page-aligned.
        # pwritev and the residency check below reject unsupported writes.
        self.at = self.used = 0

    def tell(self):
        return self.at + self.used

    def write_block(self, at, length):
        started = time.monotonic()
        with self.buffer[:length] as window:
            require(os.pwritev(self.fd, (window,), at) == length, f"short direct write at {at}")
        with d.CachedFile(self.fd, at + length) as cache:
            require(not any(cache.resident(at, length)), f"direct write populated page cache at {at}")
        pace(started, length)

    def write(self, data):
        view = memoryview(data)
        while view:
            n = min(d.CHUNK - self.used, len(view))
            self.buffer[self.used : self.used + n] = view[:n]
            self.used += n
            view = view[n:]
            if self.used == d.CHUNK:
                self.write_block(self.at, self.used)
                self.at += self.used
                self.used = 0

    def finish(self, header):
        # Every section has a PAGE-aligned length. Write the final short
        # transfer exactly, without block padding or a filesystem truncate.
        require(self.used % PAGE == 0, "unaligned STRATA tail")
        if self.used:
            self.write_block(self.at, self.used)
        self.buffer[:PAGE] = header
        self.write_block(0, PAGE)
        os.fsync(self.fd)


class Section:
    def __init__(self, f):
        self.f, self.start = f, f.tell()
        self.hash = hashlib.sha256()

    @property
    def size(self):
        return self.f.tell() - self.start

    def add(self, b):
        self.f.write(b)
        self.hash.update(b)

    def pad_to(self, n):
        require(n >= self.size, "writer overflowed a declared extent")
        while self.size < n:
            self.add(bytes(min(n - self.size, CHUNK)))


def probe_output(directory):
    """Write one page first: an unusable output file system fails before hours of work."""
    fd, tmp = tempfile.mkstemp(prefix=".probe.", dir=directory)
    try:
        with ExitStack() as stack:
            stack.callback(os.close, fd)
            buffer = direct_buffer(stack)
            DirectOutput(fd, buffer).finish(bytes(PAGE))
            # Requires ownership, direct I/O, FIEMAP and plain extents.
            DirectReader(stack, fd, Path(tmp), buffer).read_at(0, PAGE, cold=True)
    finally:
        os.unlink(tmp)


def emit(path, parts, pro, check=lambda: None):
    """Emit the six page-aligned sections, then audit actual bytes before publishing."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with ExitStack() as stack:
            stack.callback(os.close, fd)
            buffer = direct_buffer(stack)
            f = DirectOutput(fd, buffer)
            f.write(bytes(PAGE))
            table = {}
            for sid in ORDER:
                out = Section(f)
                parts[sid](out)
                require(out.size > 0 and out.size % PAGE == 0, f"unaligned section {sid}")
                table[sid] = (out.start, out.size, out.hash.digest())
            end = f.tell()
            header = FIRST + b"".join(
                ENTRY.pack(*table[sid], sid, int(sid in (1, 2, 4)), 0) for sid in range(6)
            )
            header = header.ljust(PAGE, b"\0")
            f.finish(header)
            reader = DirectReader(stack, fd, Path(tmp), buffer)
            require(reader.size == end, "wrong output file length")
            require(reader.read_at(0, PAGE, cold=True) == header, "failed header readback")
            whole = hashlib.sha256(header)
            for sid in ORDER:
                off, size, expected = table[sid]
                actual = hashlib.sha256()
                for i in range(0, size, CHUNK):
                    b = reader.read_at(off + i, min(CHUNK, size - i), cold=True)
                    whole.update(b)
                    actual.update(b)
                require(actual.digest() == expected, f"section {sid} readback digest mismatch")
            check()
            require(reader.unchanged(), "output changed during readback")
            os.link(tmp, path)  # Atomic create; do not overwrite a prior result.
        dfd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        return {
            **pro,
            "bytes": end,
            "sha256": whole.hexdigest(),
            "sections": {
                str(sid): [off, size, digest.hex()] for sid, (off, size, digest) in sorted(table.items())
            },
        }
    finally:
        os.unlink(tmp)


def layout(path, source):
    header = pinned(path / "Balanced.header", PAGE, PIN["header"])
    s0 = pinned(path / "Balanced.s0", PAGE, PIN["s0"])
    s3 = pinned(path / "Balanced.s3", 20 * PAGE, PIN["s3"])
    require(header[:32] == FIRST, "not the pinned native text layout")
    entries = [ENTRY.unpack_from(header, 32 + 64 * sid) for sid in range(6)]
    require(
        all(entries[sid][2].hex() == PIN[f"s{sid}"] for sid in (0, 3, 5)), "template section pins conflict"
    )
    size = [entry[1] for entry in entries]
    d = strict_json(zstd.ZstdDecompressor().decompressobj().decompress(s0))

    def architectural_config(config):
        return {k: v for k, v in config.items() if k != "transformers_version"}

    require(
        d["format"] == "strata_v1.2"
        and d["tier"] == "balanced"
        and d["fwht_block"] == 128
        and d["geometry"] == "q4_lite"
        and architectural_config(d["config"]) == architectural_config(source.config),
        "template/config mismatch beyond transformers_version",
    )
    # Preserve section geometry only. Model identity and optimization claims are replaced.
    d = {
        key: d[key]
        for key in (
            "format",
            "tier",
            "geometry",
            "fwht_block",
            "page_align_bytes",
            "config",
            "trunk_tensors",
            "section2_preknowing",
        )
    }
    d["config"] = source.config
    s5 = pinned(EVIDENCE / "official.Balanced.s5", size[5], PIN["s5"])
    return d, s3, s5, size


def prepare(source, layout_dir, companion=None, manifest_record=None, geometry=BALANCED):
    g = geometry
    if manifest_record is not None:
        check_ple_constants(source, companion)
    man, directory, selfcheck, sizes = layout(layout_dir, source)
    items, physical = expert_layout(directory, g.hidden, g.ffn, g.layers, g.experts, sizes[4])
    aux = auxiliary(items, g.layers, g.experts)
    trunk = sorted(man["trunk_tensors"], key=lambda t: t["offset"])
    lookup = {t["name"]: source.tensor(t["name"], t["shape"]) for t in trunk if t["name"] not in aux}
    experts = [
        (
            source.tensor(f"{ROOT}{l}.mlp.experts.gate_up_proj", (g.experts, 2 * g.ffn, g.hidden)),
            source.tensor(f"{ROOT}{l}.mlp.experts.down_proj", (g.experts, g.hidden, g.ffn)),
        )
        for l in range(g.layers)
    ]
    touched = [
        f"{ROOT}{i}.{suffix}"
        for i in range(g.layers)
        for suffix in (
            "self_attn.o_proj.weight" if (i + 1) % 4 == 0 else "linear_attn.out_proj.weight",
            "mlp.shared_expert.down_proj.weight",
        )
    ]
    require(
        len(lookup) == g.lookup and len(trunk) == g.trunk and all(name in lookup for name in touched),
        "missing text or edited tensors",
    )
    require(
        all(lookup[name][2] == (g.hidden, 2 * g.hidden) for name in touched[::2])
        and all(lookup[name][2] == (g.hidden, g.ffn) for name in touched[1::2]),
        "unexpected orientation for edited projections",
    )
    scales = np.ones(g.ffn, dtype="<f2")
    pro = provenance(False, manifest=manifest_record)
    if companion is not None:
        pro["native_ple"] = companion
    man.update(
        {
            "model_name": "Qwen4-35B-A3B-Balanced-derived-prototype",
            "source_model": SOURCE if manifest_record is None else manifest_record["source"]["repo"],
            "expert_ordering": "inherited slab layout; logical expert IDs",
            "qwen4_balanced_writer": pro,
        }
    )
    # The predicted pack size is exact only when the manifest fills section 0.
    require(len(manifest_bytes(man)) == sizes[0], "manifest section differs from the template extent")

    def write_trunk(out):
        for t in trunk:
            out.pad_to(t["offset"])
            name = t["name"]
            if name in aux:
                out.add(aux[name])
            else:
                for rows in bfrows(lookup[name]):
                    out.add(pack_rows(rows, t["format"]))
            require(out.size == t["offset"] + t["bytes"], f"tensor byte mismatch: {name}")
        out.pad_to(sizes[1])

    def write_experts(out):
        for logical, ent in physical:
            eid, gu, dn, _, _, off, length, down, _, _ = ent
            gu_desc, dn_desc = experts[logical // g.experts]
            require(out.size == off, "expert write offset mismatch")
            for b in slab(bfrows(gu_desc, eid), bfrows(dn_desc, eid), (gu, dn), scales):
                out.add(b)
            require(out.size == off + down + (g.hidden * g.ffn // 256) * SB[dn], "wrong slab write size")
            out.pad_to(off + length)

    return {
        0: lambda out: out.add(manifest_bytes(man)),
        1: write_trunk,
        2: lambda out: out.pad_to(sizes[2]),
        3: lambda out: out.add(directory),
        4: write_experts,
        5: lambda out: out.add(selfcheck),
    }, pro


def example():
    def bits(x):
        return (x.view("<u4") >> 16).astype("<u2")

    pro = provenance(True)
    x = np.zeros((3, 256), dtype="<f4")
    x[0, 7], x[1, 189], x[2, 53] = 1.25, -2, 3.5
    trunk, raw = [], bytearray()
    for fmt in [f"S{code}_K" for code in SB] + ["BF16", "F32"]:
        weights = x if fmt.startswith("S") else np.array([[1.25, -2, 3.5]], "<f4")
        b = pack_rows(bits(weights), fmt)
        trunk.append(dict(name=fmt, format=fmt, shape=list(weights.shape), offset=len(raw), bytes=len(b)))
        raw.extend(b)
    man = dict(
        format="strata_v1.2",
        tier="balanced",
        qwen4_balanced_writer=pro,
        trunk_tensors=trunk,
        num_physical_layers=1,
        num_experts_per_layer=2,
    )
    down = 512 + (512 * 256 // 256) * SB[3]
    length = align(down + (256 * 256 // 256) * SB[8])
    directory = b"".join(
        EXPERT.pack(eid, 3, 8, 0, 1, (1 - eid) * length, length, down, 0, 0) for eid in (0, 1)
    )

    def mock_experts(out):
        for eid in (1, 0):
            gu, dn = np.zeros((512, 256), "<f4"), np.zeros((256, 256), "<f4")
            scale = np.ones(256, "<f2")
            gu[5 + eid, 11 + eid], gu[261 + eid, 11 + eid] = 1.5 + eid, -0.5 - eid
            dn[0, 5 + eid], scale[5 + eid] = 0.75 + eid, 2
            for b in slab([bits(gu)], [bits(dn)], (3, 8), scale):
                out.add(b)
            out.pad_to((2 - eid) * length)

    def padded(b):
        return lambda out: (out.add(b), out.pad_to(align(len(b))))

    return {
        0: padded(manifest_bytes(man)),
        1: padded(raw),
        2: padded(bytes(PAGE)),
        3: padded(directory),
        4: mock_experts,
        5: padded(bytes(PAGE)),
    }, pro


def plan(layout_dir):
    """Verify the pinned Balanced layout files and report the tier plan."""
    header = pinned(layout_dir / "Balanced.header", PAGE, PIN["header"])
    require(header[:32] == FIRST, "not the pinned native text layout")
    entries = [ENTRY.unpack_from(header, 32 + 64 * sid) for sid in range(6)]
    require(
        all(entries[sid][2].hex() == PIN[f"s{sid}"] for sid in (0, 3, 5)), "template section pins conflict"
    )
    sizes = [entry[1] for entry in entries]
    d = strict_json(
        zstd.ZstdDecompressor()
        .decompressobj()
        .decompress(pinned(layout_dir / "Balanced.s0", PAGE, PIN["s0"]))
    )
    require(
        d["format"] == "strata_v1.2"
        and d["tier"] == "balanced"
        and d["fwht_block"] == 128
        and d["geometry"] == "q4_lite"
        and d["page_align_bytes"] == PAGE,
        "unsupported template manifest",
    )
    pinned(layout_dir / "Balanced.s3", 20 * PAGE, PIN["s3"])
    return {
        "command": "plan",
        "format": d["format"],
        "tier": d["tier"],
        "geometry": d["geometry"],
        "fwht_block": d["fwht_block"],
        "page_align_bytes": d["page_align_bytes"],
        "sections": [{"id": sid, "bytes": sizes[sid]} for sid in range(6)],
        "predicted_bytes": PAGE + sum(sizes),
        "trunk_tensors": len(d["trunk_tensors"]),
        "section2_preknowing": len(d["section2_preknowing"]),
        "layout_pins_verified": ["Balanced.header", "Balanced.s0", "Balanced.s3"],
    }


def bind_manifest_receipt(receipt, manifest_record):
    """Record the manifest identity at the top level of a writer receipt."""
    receipt["source_manifest"] = {"sha256": manifest_record["sha256"], "source": manifest_record["source"]}
    return receipt


def check_inputs(source_dir, layout_dir, ple, ple_receipt, ple_donor, manifest=None, manifest_sha=None):
    """Verify every writer input without writing a pack."""
    manifest_record = None if manifest is None else {"sha256": manifest_sha, "source": manifest["source"]}
    with ExitStack() as stack:
        companion, unchanged = verify_ple(stack, (ple, ple_donor, ple_receipt), manifest)
        source = Safetensors(source_dir, stack, manifest)
        prepare(source, layout_dir, companion, manifest_record)
        unchanged()
    receipt = {
        "command": "check",
        "format": "strata_v1.2",
        "tier": "balanced",
        "source": {"repo": SOURCE, "revision": REV, "tree_sha256": TREE, "shards": 33},
        "metadata_pins_verified": ["model.safetensors.index.json", "config.json", "edit-record.json"],
        "layout_pins_verified": ["Balanced.header", "Balanced.s0", "Balanced.s3"],
        "selfcheck_verified": PIN["s5"],
        "ple": {
            "companion_sha256": companion["output"]["sha256"],
            "receipt_sha256": companion["receipt_sha256"],
            "header_sha256": companion["header_sha256"],
            "donor": companion["donor"],
            "verifier": companion["verifier"],
        },
    }
    if manifest is not None:
        receipt["source"] = dict(manifest["source"], shards=33)
        receipt["metadata_pins_verified"] = ["model.safetensors.index.json", "config.json"]
        bind_manifest_receipt(receipt, manifest_record)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    fixture = sub.add_parser("fixture", help="write a tiny, non-model engineering example")
    fixture.add_argument("out", type=Path)
    write = sub.add_parser(
        "write", help="write from pinned BF16 and independently verified native PLE", allow_abbrev=False
    )
    write.add_argument("out", type=Path)
    write.add_argument("--source-dir", type=Path, required=True)
    write.add_argument("--layout-dir", type=Path, required=True)
    write.add_argument("--ple", type=Path, required=True)
    write.add_argument("--ple-receipt", type=Path, required=True)
    write.add_argument("--ple-donor", type=Path, required=True)
    write.add_argument(
        "--accept-native-nondraft-only",
        action="store_true",
        required=True,
        help="acknowledge zero S2 placeholders and scope to pinned Q4 native text",
    )
    write.add_argument(
        "--source-manifest",
        type=Path,
        default=None,
        help="opt-in per-source manifest pinning one compatible edited source and its PLE evidence",
    )
    plan_cmd = sub.add_parser(
        "plan", help="verify the pinned Balanced layout and report its plan", allow_abbrev=False
    )
    plan_cmd.add_argument("--layout-dir", type=Path, required=True)
    check = sub.add_parser(
        "check", help="verify every writer input without writing a pack", allow_abbrev=False
    )
    check.add_argument("--source-dir", type=Path, required=True)
    check.add_argument("--layout-dir", type=Path, required=True)
    check.add_argument("--ple", type=Path, required=True)
    check.add_argument("--ple-receipt", type=Path, required=True)
    check.add_argument("--ple-donor", type=Path, required=True)
    check.add_argument(
        "--source-manifest",
        type=Path,
        default=None,
        help="opt-in per-source manifest pinning one compatible edited source and its PLE evidence",
    )
    a = p.parse_args()

    def terminate(number, _):
        # A cancel must run the cleanup that removes the partial pack.
        raise SystemExit(128 + number)

    signal.signal(signal.SIGTERM, terminate)
    try:
        require(sys.byteorder == "little", "writer needs a little-endian host")
        manifest = manifest_sha = None
        if getattr(a, "source_manifest", None) is not None:
            manifest, manifest_sha = read_source_manifest(a.source_manifest)
        manifest_record = None if manifest is None else {"sha256": manifest_sha, "source": manifest["source"]}
        if a.command == "plan":
            receipt = plan(a.layout_dir)
        elif a.command == "check":
            receipt = check_inputs(
                a.source_dir, a.layout_dir, a.ple, a.ple_receipt, a.ple_donor, manifest, manifest_sha
            )
        else:
            require(a.out.suffix == ".strata", "output must have a .strata suffix")
            require(not os.path.lexists(a.out), "output already exists")
            if a.command == "fixture":
                receipt = emit(a.out, *example())
            else:
                probe_output(a.out.parent)
                with ExitStack() as stack:
                    companion, check_ple = verify_ple(stack, (a.ple, a.ple_donor, a.ple_receipt), manifest)
                    src = Safetensors(a.source_dir, stack, manifest)
                    parts, pro = prepare(src, a.layout_dir, companion, manifest_record)

                    def check():
                        src.unchanged()
                        check_ple()

                    check()
                    receipt = emit(a.out, parts, pro, check)
                    if manifest_record is not None:
                        bind_manifest_receipt(receipt, manifest_record)
        print(json.dumps(receipt, sort_keys=True))
    except (OSError, ValueError, KeyError, struct.error, zstd.ZstdError, d.DirectHashError) as err:
        p.exit(1, f"writer: {err}\n")


if __name__ == "__main__":
    main()
