import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent
LAYOUT = HERE / "layout"
SPEC = importlib.util.spec_from_file_location("public_reader", HERE / "qwen4_strata_reader.py")
PUBLIC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PUBLIC)
PLE = HERE / "evidence" / "native-ple"
# The production verifier binds the canonical Frame-local publication names.
PLE_NAME = "Qwen4-35B-A3B-owned-PLE-Q4.gguf"
RECEIPT_NAME = "ple-receipt.json"
PLE_PIN = "29453c15bf571a93d83bd35c83d40b5441921a96ececebc8f0407bd8ab69c634"
PLE_DIRECT_SCRIPT_PIN = "866228bfdedd53cab0d8cdd34d230a9609535f176ced68b7e9a75fa5fda31357"
PLE_DIRECT_IO_PIN = "a34a4055adf6ba7677c7e4ca68148e67e073ba71f24a03dc914fc74d09d0dcaa"
PLE_SPEC_PIN = "11f2bb7726654b29bbf84b561358a41688fd2598f0d9ab5a2900f7229ba8fd15"


def cli(*args):
    return subprocess.run([sys.executable, str(HERE / "writer.py"), *map(str, args)],
                          capture_output=True, text=True, timeout=20)


def native_receipt(ple_path):
    """The production receipt shape, including the held-companion publication."""
    spec = json.loads((PLE / "native-spec.json").read_bytes())
    st = os.stat(ple_path)
    return {"schema_version": 1, "mode": "native", "source": spec["source"], "donor": spec["donor"],
            "coverage": spec["coverage"], "evidence": spec["evidence"],
            "publication": {"dev": st.st_dev, "ino": st.st_ino,
                            "bytes": st.st_size, "mtime_ns": st.st_mtime_ns},
            "output": {"sha256": "a" * 64, "size_bytes": 11520226288},
            "format": {"gguf_version": 3, "tensor_name": "per_layer_token_embd.weight",
                       "shape": [128, 160003086], "ggml_type": 20, "tensor_offset": 0,
                       "data_start": 4096, "row_bytes": 72}}


class Writer(unittest.TestCase):
    def test_cli_to_public_decoder(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            out = Path(directory) / "mock.strata"
            result = cli("fixture", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads(result.stdout)
            raw = out.read_bytes()
            self.assertTrue(receipt["mock"])
            self.assertFalse(receipt["release_qualified"])
            self.assertEqual(receipt["sha256"], hashlib.sha256(raw).hexdigest())
            for sid in range(6):
                off, length, digest = struct.unpack_from("<QQ32s", raw, 32 + 64 * sid)
                self.assertEqual(hashlib.sha256(raw[off:off+length]).digest(), digest)
            s = PUBLIC.Strata(str(out))
            try:
                for fmt in ("S3_K", "S4_K", "S5_K", "S6_K", "S8_K"):
                    values = PUBLIC.fwht128_cols(s.get(fmt))
                    want = np.zeros((3, 256), dtype=np.float32)
                    want[0, 7], want[1, 189], want[2, 53] = 1.25, -2.0, 3.5
                    np.testing.assert_allclose(values, want, atol=0.002)
                np.testing.assert_array_equal(s.get("BF16"), [[1.25, -2, 3.5]])
                np.testing.assert_array_equal(s.get("F32"), [[1.25, -2, 3.5]])
                # Directory ID is logical; physical slab order is deliberately reversed.
                for eid in (0, 1):
                    ent = s.dir[eid]
                    self.assertEqual(ent[0], eid)
                    self.assertEqual(ent[5], (1 - eid) * ent[6])
                    off = s.sec[4][0] + ent[5]
                    scale = np.frombuffer(raw[off:off+512], dtype="<f2")
                    self.assertEqual(scale[5 + eid], 2)
                    gu = PUBLIC.decode_sk(raw[off + 512:off + ent[7]], "S3_K").reshape(512, 256)
                    gu = PUBLIC.fwht128_cols(gu)
                    self.assertAlmostEqual(gu[5 + eid, 11 + eid], 1.5 + eid, places=2)
                    self.assertAlmostEqual(gu[256 + 5 + eid, 11 + eid], -0.5 - eid, places=2)
                    down = PUBLIC.decode_sk(raw[off + ent[7]:off + ent[7] + 262], "S8_K")
                    down = PUBLIC.fwht128_cols(down) / scale
                    self.assertAlmostEqual(down[5 + eid], 0.75 + eid, places=2)
                    self.assertEqual(np.count_nonzero(np.abs(down) > .002), 1)
            finally:
                s.mm.close()
                s.f.close()
            self.assertNotEqual(cli("fixture", out).returncode, 0)
            self.assertEqual(out.read_bytes(), raw)
            again = Path(directory) / "again.strata"
            self.assertEqual(cli("fixture", again).returncode, 0)
            self.assertEqual(raw, again.read_bytes())

    def test_production_cli_requires_a_native_receipt_and_donor(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            out = directory / "derived.strata"
            ple = directory / "fake.gguf"
            ple.write_bytes(b"GGUF")
            argv = ["write", out, "--source-dir", directory, "--layout-dir", LAYOUT, "--ple", ple]
            unconfirmed = cli(*argv)
            self.assertNotEqual(unconfirmed.returncode, 0)
            self.assertIn("--accept-native-nondraft-only", unconfirmed.stderr)
            rejected = cli(*argv, "--accept-native-nondraft-only")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("--ple-receipt", rejected.stderr)
            self.assertIn("--ple-donor", rejected.stderr)
            self.assertEqual(list(directory.iterdir()), [ple])

    def test_production_cli_rejects_non_native_receipts(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            out, ple, donor, rec = [directory / n for n in
                                   ("derived.strata", PLE_NAME, "donor.gguf", RECEIPT_NAME)]
            ple.write_bytes(b"GGUF")
            donor.write_bytes(b"GGUF")
            argv = ["write", out, "--source-dir", directory, "--layout-dir", LAYOUT, "--ple", ple,
                    "--ple-receipt", rec, "--ple-donor", donor, "--accept-native-nondraft-only"]
            for mode in ("fixture", "engineering", None):
                rec.write_text(json.dumps({"schema_version": 1, "mode": mode}))
                rejected = cli(*argv)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn("native PLE receipt", rejected.stderr)
                self.assertFalse(out.exists())
            for flag in ("--fixture", "--ple-verifier", "--skip-ple-verify"):
                rejected = cli(*argv, flag, rec)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn("unrecognized arguments", rejected.stderr)

    def test_production_uses_the_pinned_verifier_on_opened_files(self):
        for name, pin in (("ple.py", PLE_PIN), ("native-spec.json", PLE_SPEC_PIN),
                          ("ple_direct.py", PLE_DIRECT_SCRIPT_PIN), ("direct_hash.py", PLE_DIRECT_IO_PIN)):
            self.assertEqual(hashlib.sha256((PLE / name).read_bytes()).hexdigest(), pin)
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            out, ple, donor, rec = [directory / n for n in
                                   ("derived.strata", PLE_NAME, "donor.gguf", RECEIPT_NAME)]
            spec = json.loads((PLE / "native-spec.json").read_bytes())
            # No model bytes: use the exact native header with sparse empty
            # payload. The real verifier rejects it at bounded row witnesses.
            mod = runpy.run_path(str(PLE / "ple.py"))
            header = mod["make_header"](spec)
            with ple.open("wb") as f:
                f.write(header)
                f.truncate(4096 + spec["coverage"]["emitted_rows"] * 72)
                # Publication requires real extents: flush the delalloc header
                # before the verifier's guarded direct reads inspect it.
                os.fsync(f.fileno())
            with donor.open("wb") as f:
                f.truncate(spec["donor"]["size_bytes"])
            want = native_receipt(ple)
            argv = ["write", out, "--source-dir", directory, "--layout-dir", LAYOUT, "--ple", ple,
                    "--ple-receipt", rec, "--ple-donor", donor, "--accept-native-nondraft-only"]
            for field, key, bad, diagnostic in [
                ("source", "revision", "0" * 40, "source does not match"),
                ("donor", "sha256", "0" * 64, "native GGUF layout"),
                ("format", "ggml_type", 8, "native GGUF layout"),
                ("coverage", "padding_rows", 0, "native GGUF layout"),
                ("output", "size_bytes", 4096, "native GGUF layout"),
                ("output", "sha256", "A" * 64, "invalid native PLE receipt output SHA-256"),
            ]:
                wrong = want | {field: want[field] | {key: bad}}
                rec.write_text(json.dumps(wrong))
                result = cli(*argv)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)
            rec.write_text(json.dumps(want))
            result = cli(*argv)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("independent native PLE verification failed: PLE verify-fd: IQ4_NL row witness mismatch",
                          result.stderr)
            self.assertFalse(out.exists())
            self.assertEqual(set(directory.iterdir()), {ple, donor, rec})

    def test_production_rejects_a_changed_verifier_or_spec(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            evidence = directory / "evidence" / "native-ple"
            shutil.copytree(PLE, evidence)
            # The runner imports its sibling direct_hash module by name.
            shutil.copy2(HERE / "direct_hash.py", directory / "direct_hash.py")
            runner = shutil.copy2(HERE / "writer.py", directory / "writer.py")
            out, ple, donor, rec = [directory / n for n in
                                   ("derived.strata", PLE_NAME, "donor.gguf", RECEIPT_NAME)]
            spec = json.loads((PLE / "native-spec.json").read_bytes())
            mod = runpy.run_path(str(PLE / "ple.py"))
            with ple.open("wb") as f:
                f.write(mod["make_header"](spec))
                f.truncate(4096 + spec["coverage"]["emitted_rows"] * 72)
                os.fsync(f.fileno())
            with donor.open("wb") as f:
                f.truncate(spec["donor"]["size_bytes"])
            rec.write_text(json.dumps(native_receipt(ple)))
            argv = ["write", out, "--source-dir", directory, "--layout-dir", LAYOUT, "--ple", ple,
                    "--ple-receipt", rec, "--ple-donor", donor, "--accept-native-nondraft-only"]
            for name in ("ple.py", "native-spec.json"):
                target = evidence / name
                raw = target.read_bytes()
                target.write_bytes(raw + b"\n")
                result = subprocess.run([sys.executable, runner, *map(str, argv)], capture_output=True,
                                        text=True, timeout=20)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"metadata pin mismatch: {target}", result.stderr)
                self.assertFalse(out.exists())
                target.write_bytes(raw)

    def test_bounded_official_s5_vectors_are_standalone(self):
        sec = (HERE / "evidence" / "official.Balanced.s5").read_bytes()
        self.assertEqual(hashlib.sha256(sec).hexdigest(),
                         "1ee7c7f320be9da689ab6d57ff09b44542e02cabd944c5b4b240976f99407092")
        length, = struct.unpack_from("<I", sec)
        hdr = json.loads(sec[4:4+length])
        self.assertEqual(hdr["seed"], 20261128)
        b = sec[4+length:]
        for r in hdr["records"]:
            n, off, size = r["n_elems"], r["enc_offset"], r["enc_bytes"]
            got = PUBLIC.decode_sk(b[off:off+size], r["code"])
            expected = np.frombuffer(b, "<f2", n, r["dec_f16_offset"])
            rounded = got.astype("<f2")
            self.assertTrue(np.all(np.abs(rounded.astype("f4") - expected.astype("f4"))
                                   <= np.abs(np.spacing(expected)).astype("f4")))
            x = np.frombuffer(b, "<f4", n, hdr["x_offset"])
            self.assertAlmostEqual(np.dot(got.astype("f8"), x), r["dot_f32"], places=5)
            self.assertAlmostEqual(np.dot(got.astype("f8"), PUBLIC.fwht128_cols(x)),
                                   r["dot_fwht128"], places=5)


if __name__ == "__main__":
    unittest.main()
