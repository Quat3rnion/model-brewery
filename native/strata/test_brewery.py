"""Feed writer-planned metadata to Brewery with sparse, all-zero mock payloads.

This exercises Brewery's full SHA-256 path, not real model weights or inference.
The sparse test takes about 22.64 GB of reads per hash pass, but <1 MB of disk.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import writer as w


HERE = Path(__file__).resolve().parent
ROOT = HERE / "layout"
ENGINE = (
    Path(os.environ["BREWERY_ENGINE"])
    if os.environ.get("BREWERY_ENGINE")
    else HERE.parent.parent / "target/release/brewery-engine"
)


class Headers:
    def __init__(self):
        self.config = json.loads((w.EVIDENCE / "edited.config.json").read_bytes())
        self.index = json.loads((w.EVIDENCE / "edited.model.safetensors.index.json").read_bytes())[
            "weight_map"
        ]

    @lru_cache
    def header(self, shard):
        return json.loads((w.EVIDENCE / (shard + ".header.json")).read_bytes())

    def tensor(self, name, shape):
        info = self.header(self.index[name])[name]
        assert info["shape"] == list(shape) and info["dtype"] == "BF16", name
        return None, 0, tuple(shape)


@dataclass
class Buffer:
    data: bytes = b""

    def add(self, data):
        self.data += data


def run():
    parts, _ = w.prepare(Headers(), ROOT)
    metadata = {}
    for sid in (0, 3, 5):
        buf = Buffer()
        parts[sid](buf)
        metadata[sid] = buf.data
    # Distinguish mock fixture from real output even in its own manifest.
    manifest0 = w.zstd.ZstdDecompressor().decompressobj().decompress(metadata[0])
    man = json.loads(manifest0)
    man["model_name"] = "STRUCTURAL-SPARSE-MOCK-NOT-A-MODEL"
    man["qwen4_balanced_writer"] = w.provenance(True)
    metadata[0] = w.manifest_bytes(man)
    original = (ROOT / "Balanced.header").read_bytes()
    sizes = [w.ENTRY.unpack_from(original, 32 + sid * 64)[1] for sid in range(6)]
    zeros = bytes(8 << 20)
    with tempfile.TemporaryDirectory(dir=w.HERE) as d:
        root = Path(d)
        path = root / "sparse-structural-mock.strata"
        table = {}
        at = w.PAGE
        for sid in w.ORDER:
            h = hashlib.sha256()
            data = metadata.get(sid)
            size = len(data) if data is not None else sizes[sid]
            if data is not None:
                h.update(data)
            else:
                for i in range(0, size, len(zeros)):
                    h.update(zeros[: min(size - i, len(zeros))])
            table[sid] = w.ENTRY.pack(at, size, h.digest(), sid, int(sid in (1, 2, 4)), 0)
            at += size
        with path.open("wb") as f:
            f.write((w.FIRST + b"".join(table[i] for i in range(6))).ljust(w.PAGE, b"\0"))
            f.truncate(at)
            for sid, data in metadata.items():
                f.seek(w.ENTRY.unpack(table[sid])[0])
                f.write(data)
        assert path.stat().st_blocks * 512 < 1 << 20, "fixture must remain sparse"

        def engine(kind, options):
            st = path.stat()
            source = {
                "kind": "strata",
                "host": "fixture",
                "path": str(path),
                "strata_source_stamp": {
                    "dev": st.st_dev,
                    "ino": st.st_ino,
                    "bytes": st.st_size,
                    "mtime": divmod(st.st_mtime_ns, 10**9),
                    "ctime": divmod(st.st_ctime_ns, 10**9),
                },
            }
            request = dict(kind=kind, inputs=[source], options=options)
            return subprocess.run(
                [ENGINE], cwd=root, input=json.dumps(request), text=True, capture_output=True, timeout=150
            )

        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        checked = engine("strata_verify", {"expected_sha256": digest})
        assert checked.returncode == 0, checked.stderr
        result = json.loads(checked.stdout)
        assert result["coverage"] == "structural_only" and result["verified_sections"] == list(range(6)), (
            result
        )
        assert result["expected_sha256_matched"] and result["sha256"] == digest, result
        assert not result["release_qualified"] and result["runtime_status"] == "unmeasured", result
        print(json.dumps(result, sort_keys=True), flush=True)

        # A change under the stored Section 0 digest must not be accepted.
        with path.open("r+b") as f:
            f.seek(w.ENTRY.unpack(table[0])[0] + 12)
            b = f.read(1)
            f.seek(-1, os.SEEK_CUR)
            f.write(bytes([b[0] ^ 1]))
        bad = engine("strata_inspect", {})
        assert bad.returncode != 0 and "section digest mismatch" in bad.stderr, bad.stderr
        print("tampered manifest rejected before parsing", flush=True)


class Engine(unittest.TestCase):
    @unittest.skipUnless(ENGINE.is_file(), "set BREWERY_ENGINE to a brewery-engine built from this tree")
    def test_structural_reader_accepts_the_writer_plan(self):
        run()


if __name__ == "__main__":
    unittest.main()
