"""Extract and verify the native Qwen4 IQ4_NL PLE companion offline."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

TENSOR = "per_layer_token_embd.weight"
ROW_BYTES = 72
ALIGN = 4096
CHUNK = 4 << 20
HERE = Path(__file__).resolve().parent
NATIVE_SPEC_SHA256 = "11f2bb7726654b29bbf84b561358a41688fd2598f0d9ab5a2900f7229ba8fd15"
ARRAYS = ("layer_multipliers", "head_offsets", "head_vocab_sizes")
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
LEVELS = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def text(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def make_header(spec):
    source, rows = spec["source"], spec["coverage"]["emitted_rows"]
    strings = {
        "general.architecture": "strata-ple",
        "brewery.source_repo": source["repo"],
        "brewery.source_revision": source["revision"],
        "brewery.source_tree_sha256": source["tree_sha256"],
    }
    entries = [text(k) + struct.pack("<I", 8) + text(v) for k, v in strings.items()]
    entries.append(text("general.alignment") + struct.pack("<II", 4, ALIGN))
    for k in ARRAYS:
        v = spec["hash_arrays"][k]
        entries.append(text("qwen4exp.ple." + k) + struct.pack(f"<IIQ{len(v)}Q", 9, 10, len(v), *v))
    h = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, len(entries))
        + b"".join(entries)
        + text(TENSOR)
        + struct.pack("<IQQIQ", 2, 128, rows, 20, 0)
    )
    check(len(h) <= ALIGN, "companion header exceeds one page")
    return h.ljust(ALIGN, b"\0")


def read_header(f, limit):
    data = f.read(limit)
    f.seek(0)
    b = io.BytesIO(data)

    def take(fmt):
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, b.read(size))

    def number(fmt):
        return take(fmt)[0]

    def skip(n):
        check(n <= len(data) - b.tell(), "metadata past bounded header")
        b.seek(n, io.SEEK_CUR)

    def string(keep):
        n = number("Q")
        if keep:
            check(n <= 4096, "unexpected metadata string length")
            return b.read(n).decode()
        skip(n)

    def value(ty, keep):
        if ty == 8:
            return string(keep)
        if ty == 4 and keep:
            return number("I")
        if ty == 9:
            et, n = take("IQ")
            if keep:
                check(et == 10 and n <= 16, "unexpected hash metadata type")
                return list(take(f"{n}Q"))
            if et == 8:
                check(n <= len(data) // 8, "unexpected array length")
                for _ in range(n):
                    string(False)
            else:
                skip(n * SIZES[et])
        else:
            check(not keep, "unexpected metadata type")
            skip(SIZES[ty])

    sig, ver, nt, nk = take("4sIQQ")
    check((sig, ver) == (b"GGUF", 3) and 0 < nt <= 2048 and nk <= 256, "invalid GGUF v3 header")
    meta, seen = {}, set()
    wanted = {
        "general.alignment",
        "general.architecture",
        "brewery.source_tree_sha256",
        "brewery.source_repo",
        "brewery.source_revision",
        "brewery.llama_cpp_revision",
        *("qwen4exp.ple." + k for k in ARRAYS),
    }
    for _ in range(nk):
        k, ty = string(True), number("I")
        check(k not in seen, f"duplicate metadata {k}")
        seen.add(k)
        v = value(ty, k in wanted)
        if k in wanted:
            meta[k] = v
    table = {}
    for _ in range(nt):
        name, ndim = string(True), number("I")
        check(name not in table and 1 <= ndim <= 4, "invalid tensor directory")
        shape = list(take(f"{ndim}Q"))
        ty, offs = take("IQ")
        table[name] = (shape, ty, offs)
    alignment = meta.get("general.alignment", 32)
    check(0 < alignment <= ALIGN and alignment & (alignment - 1) == 0, "invalid GGUF alignment")
    end = b.tell()
    start = (end + alignment - 1) // alignment * alignment
    check(start <= len(data) and not any(data[end:start]), "GGUF padding missing or nonzero")
    return meta, table, start


def get_spec(fixture):
    p = fixture or HERE / "native-spec.json"
    raw = p.read_bytes()
    if not fixture:
        check(hashlib.sha256(raw).hexdigest() == NATIVE_SPEC_SHA256, "native spec SHA-256 mismatch")
    spec = json.loads(raw)
    c, h, d = (spec[k] for k in ("coverage", "hash_arrays", "donor"))
    full, emitted, pad, align, per, count = (
        c[k]
        for k in (
            "source_rows",
            "emitted_rows",
            "padding_rows",
            "alignment_rows",
            "shard_rows",
            "shard_count",
        )
    )
    check(
        0 < emitted <= full == per * count
        and align > 0
        and full - emitted == pad
        and full == (emitted + align - 1) // align * align
        and d["shape"] == [128, full],
        "invalid terminal padding or shard coverage",
    )
    vocab, offsets = h["head_vocab_sizes"], h["head_offsets"]
    check(
        all(v > 0 for v in vocab)
        and sum(vocab) == emitted
        and offsets == [sum(vocab[:i]) for i in range(len(vocab))],
        "invalid head offsets or row coverage",
    )
    rows = spec["witnesses"]
    check(
        all(
            str(int(i)) == i and 0 <= int(i) < emitted and re.fullmatch(r"[0-9a-f]{64}", sha)
            for i, sha in rows.items()
        ),
        "invalid row witness",
    )
    boundaries = [0, emitted, *offsets, *(i * per for i in range(1, count))]
    required = {str(r) for b in boundaries for r in (b - 1, b) if 0 <= r < emitted}
    check(required <= rows.keys(), "missing required row witnesses")
    return spec


def check_witnesses(f, start, spec):
    for key, expected in spec["witnesses"].items():
        f.seek(start + int(key) * ROW_BYTES)
        raw = f.read(ROW_BYTES)
        check(
            len(raw) == ROW_BYTES and hashlib.sha256(raw).hexdigest() == expected,
            f"IQ4_NL row witness mismatch at {key}",
        )
        for i in range(0, ROW_BYTES, 18):
            scale = struct.unpack_from("<e", raw, i)[0]
            for pair in raw[i + 2 : i + 18]:
                check(
                    all(
                        math.isfinite(scale * LEVELS[v]) and abs(scale * LEVELS[v]) <= 1e5
                        for v in (pair & 15, pair >> 4)
                    ),
                    f"invalid decoded IQ4_NL row at {key}",
                )
    f.seek(0)


def check_donor(f, spec):
    d = spec["donor"]
    meta, table, start = read_header(f, 16 << 20)
    check(os.fstat(f.fileno()).st_size == d["size_bytes"], "donor length mismatch")
    check(meta.get("general.architecture") == "qwen4exp", "wrong donor architecture")
    check(
        meta.get("brewery.source_tree_sha256") == spec["source"]["tree_sha256"], "donor source tree mismatch"
    )
    if "llama_cpp_revision" in d:
        check(meta.get("brewery.llama_cpp_revision") == d["llama_cpp_revision"], "donor converter mismatch")
    check(
        all(meta.get("qwen4exp.ple." + k) == spec["hash_arrays"][k] for k in ARRAYS),
        "donor PLE hash constants mismatch",
    )
    off = d["tensor_offset"]
    check(
        start == d["data_start"] and table.get(TENSOR) == (d["shape"], 20, off),
        "wrong donor PLE tensor shape, type, offset or data start",
    )
    stop = off + d["shape"][1] * ROW_BYTES
    check(
        stop + start <= d["size_bytes"]
        and all(not off <= t[2] < stop for name, t in table.items() if name != TENSOR),
        "truncated or overlapping donor PLE payload",
    )
    check_witnesses(f, start + off, spec)
    return start + off


def scan_donor(f, spec, start, header, out=None):
    # Hash the whole donor while copying its exact reachable prefix from the same
    # byte stream. Publish nothing until this whole-file hash passes.
    end = start + spec["coverage"]["emitted_rows"] * ROW_BYTES
    whole, companion = hashlib.sha256(), hashlib.sha256(header)
    at = 0
    if out is not None:
        out.write(header)
    while buf := f.read(CHUNK):
        whole.update(buf)
        lo, hi = max(start - at, 0), min(end - at, len(buf))
        if lo < hi:
            part = memoryview(buf)[lo:hi]
            companion.update(part)
            if out is not None:
                out.write(part)
        at += len(buf)
    check(
        at == spec["donor"]["size_bytes"] and whole.hexdigest() == spec["donor"]["sha256"],
        "whole donor SHA-256 or size mismatch",
    )
    return companion.hexdigest()


def make_receipt(spec, fixture, digest):
    rows = spec["coverage"]["emitted_rows"]
    return {
        "schema_version": 1,
        "mode": "fixture" if fixture else "native",
        "source": spec["source"],
        "donor": spec["donor"],
        "coverage": spec["coverage"],
        "format": {
            "gguf_version": 3,
            "tensor_name": TENSOR,
            "shape": [128, rows],
            "ggml_type": 20,
            "tensor_offset": 0,
            "data_start": ALIGN,
            "row_bytes": ROW_BYTES,
        },
        "evidence": spec.get("evidence", {}),
        "output": {"sha256": digest, "size_bytes": ALIGN + rows * ROW_BYTES},
    }


def extract(args, spec):
    check(
        not args.output.exists()
        and not args.receipt.exists()
        and args.output.resolve() != args.receipt.resolve(),
        "output or receipt already exists or collides",
    )
    hdr = make_header(spec)
    with args.donor.open("rb") as donor:
        start = check_donor(donor, spec)
        with (
            tempfile.NamedTemporaryFile(dir=args.output.parent) as out,
            tempfile.NamedTemporaryFile(dir=args.receipt.parent) as rec,
        ):
            digest = scan_donor(donor, spec, start, hdr, out)
            receipt = make_receipt(spec, args.fixture, digest)
            check(out.tell() == receipt["output"]["size_bytes"], "companion coverage mismatch")
            rec.write((json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
            for f in (out, rec):
                f.flush()
                os.fsync(f.fileno())
            os.link(out.name, args.output)
            try:
                os.link(rec.name, args.receipt)
            except OSError:
                args.output.unlink()
                raise


def verify(args, spec):
    rec = json.loads(args.receipt.read_bytes())
    check(rec.get("mode") == ("fixture" if args.fixture else "native"), "wrong receipt mode")
    hdr = make_header(spec)
    size = ALIGN + spec["coverage"]["emitted_rows"] * ROW_BYTES
    with args.output.open("rb") as out:
        meta, table, start = read_header(out, ALIGN)
        check(
            meta.get("general.architecture") == "strata-ple"
            and start == ALIGN
            and table == {TENSOR: ([128, spec["coverage"]["emitted_rows"]], 20, 0)},
            "not an exact v3 native IQ4_NL companion",
        )
        check(os.fstat(out.fileno()).st_size == size, "companion coverage mismatch (truncated or padded)")
        check(out.read(ALIGN) == hdr, "companion header differs from pinned metadata")
        check_witnesses(out, start, spec)
        digest = hashlib.file_digest(out, "sha256").hexdigest()
    check(rec == make_receipt(spec, args.fixture, digest), "receipt binding or output digest mismatch")
    with args.donor.open("rb") as donor:
        start = check_donor(donor, spec)
        check(scan_donor(donor, spec, start, hdr) == digest, "companion differs from exact donor prefix")
    print(digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("extract", "verify"):
        p = sub.add_parser(cmd)
        p.add_argument("--donor", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--receipt", type=Path, required=True)
        p.add_argument("--fixture", type=Path, help="Explicit synthetic fixture specification")
    args = parser.parse_args()
    try:
        (extract if args.command == "extract" else verify)(args, get_spec(args.fixture))
    except (KeyError, OSError, TypeError, ValueError, struct.error) as e:
        sys.exit(f"PLE {args.command}: {e}")


if __name__ == "__main__":
    main()
