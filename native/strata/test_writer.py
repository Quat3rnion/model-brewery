from contextlib import ExitStack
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
from unittest import mock

import numpy as np

import writer as W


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
PLE_DIRECT_SCRIPT_PIN = "e3b8eab58e9f5bf1e12644761718dfa1387cb230f7113691dbc3d8e6f37c7536"
PLE_DIRECT_IO_PIN = "a34a4055adf6ba7677c7e4ca68148e67e073ba71f24a03dc914fc74d09d0dcaa"
PLE_SPEC_PIN = "11f2bb7726654b29bbf84b561358a41688fd2598f0d9ab5a2900f7229ba8fd15"


def cli(*args):
    return subprocess.run(
        [sys.executable, str(HERE / "writer.py"), *map(str, args)], capture_output=True, text=True, timeout=20
    )


def write_direct(path, raw):
    """Write a file the guarded direct reader accepts: no delalloc extents survive."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT | os.O_CLOEXEC, 0o644)
    try:
        os.pwrite(fd, raw + bytes((-len(raw)) % 512), 0)
        os.fsync(fd)
        os.ftruncate(fd, len(raw))
    finally:
        os.close(fd)


def native_receipt(ple_path):
    """The production receipt shape, including the held-companion publication."""
    spec = json.loads((PLE / "native-spec.json").read_bytes())
    st = os.stat(ple_path)
    return {
        "schema_version": 1,
        "mode": "native",
        "source": spec["source"],
        "donor": spec["donor"],
        "coverage": spec["coverage"],
        "evidence": spec["evidence"],
        "publication": {"dev": st.st_dev, "ino": st.st_ino, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns},
        "output": {"sha256": "a" * 64, "size_bytes": 11520226288},
        "format": {
            "gguf_version": 3,
            "tensor_name": "per_layer_token_embd.weight",
            "shape": [128, 160003086],
            "ggml_type": 20,
            "tensor_offset": 0,
            "data_start": 4096,
            "row_bytes": 72,
        },
    }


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
                self.assertEqual(hashlib.sha256(raw[off : off + length]).digest(), digest)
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
                    scale = np.frombuffer(raw[off : off + 512], dtype="<f2")
                    self.assertEqual(scale[5 + eid], 2)
                    gu = PUBLIC.decode_sk(raw[off + 512 : off + ent[7]], "S3_K").reshape(512, 256)
                    gu = PUBLIC.fwht128_cols(gu)
                    self.assertAlmostEqual(gu[5 + eid, 11 + eid], 1.5 + eid, places=2)
                    self.assertAlmostEqual(gu[256 + 5 + eid, 11 + eid], -0.5 - eid, places=2)
                    down = PUBLIC.decode_sk(raw[off + ent[7] : off + ent[7] + 262], "S8_K")
                    down = PUBLIC.fwht128_cols(down) / scale
                    self.assertAlmostEqual(down[5 + eid], 0.75 + eid, places=2)
                    self.assertEqual(np.count_nonzero(np.abs(down) > 0.002), 1)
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
            out, ple, donor, rec = [
                directory / n for n in ("derived.strata", PLE_NAME, "donor.gguf", RECEIPT_NAME)
            ]
            ple.write_bytes(b"GGUF")
            donor.write_bytes(b"GGUF")
            argv = [
                "write",
                out,
                "--source-dir",
                directory,
                "--layout-dir",
                LAYOUT,
                "--ple",
                ple,
                "--ple-receipt",
                rec,
                "--ple-donor",
                donor,
                "--accept-native-nondraft-only",
            ]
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
        for name, pin in (
            ("ple.py", PLE_PIN),
            ("native-spec.json", PLE_SPEC_PIN),
            ("ple_direct.py", PLE_DIRECT_SCRIPT_PIN),
            ("direct_hash.py", PLE_DIRECT_IO_PIN),
        ):
            self.assertEqual(hashlib.sha256((PLE / name).read_bytes()).hexdigest(), pin)
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            out, ple, donor, rec = [
                directory / n for n in ("derived.strata", PLE_NAME, "donor.gguf", RECEIPT_NAME)
            ]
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
            argv = [
                "write",
                out,
                "--source-dir",
                directory,
                "--layout-dir",
                LAYOUT,
                "--ple",
                ple,
                "--ple-receipt",
                rec,
                "--ple-donor",
                donor,
                "--accept-native-nondraft-only",
            ]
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
            self.assertIn(
                "independent native PLE verification failed: PLE verify-fd: IQ4_NL row witness mismatch",
                result.stderr,
            )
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
            out, ple, donor, rec = [
                directory / n for n in ("derived.strata", PLE_NAME, "donor.gguf", RECEIPT_NAME)
            ]
            spec = json.loads((PLE / "native-spec.json").read_bytes())
            mod = runpy.run_path(str(PLE / "ple.py"))
            with ple.open("wb") as f:
                f.write(mod["make_header"](spec))
                f.truncate(4096 + spec["coverage"]["emitted_rows"] * 72)
                os.fsync(f.fileno())
            with donor.open("wb") as f:
                f.truncate(spec["donor"]["size_bytes"])
            rec.write_text(json.dumps(native_receipt(ple)))
            argv = [
                "write",
                out,
                "--source-dir",
                directory,
                "--layout-dir",
                LAYOUT,
                "--ple",
                ple,
                "--ple-receipt",
                rec,
                "--ple-donor",
                donor,
                "--accept-native-nondraft-only",
            ]
            for name in ("ple.py", "native-spec.json"):
                target = evidence / name
                raw = target.read_bytes()
                target.write_bytes(raw + b"\n")
                result = subprocess.run(
                    [sys.executable, runner, *map(str, argv)], capture_output=True, text=True, timeout=20
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"metadata pin mismatch: {target}", result.stderr)
                self.assertFalse(out.exists())
                target.write_bytes(raw)

    def test_bounded_official_s5_vectors_are_standalone(self):
        sec = (HERE / "evidence" / "official.Balanced.s5").read_bytes()
        self.assertEqual(
            hashlib.sha256(sec).hexdigest(),
            "1ee7c7f320be9da689ab6d57ff09b44542e02cabd944c5b4b240976f99407092",
        )
        (length,) = struct.unpack_from("<I", sec)
        hdr = json.loads(sec[4 : 4 + length])
        self.assertEqual(hdr["seed"], 20261128)
        b = sec[4 + length :]
        for r in hdr["records"]:
            n, off, size = r["n_elems"], r["enc_offset"], r["enc_bytes"]
            got = PUBLIC.decode_sk(b[off : off + size], r["code"])
            expected = np.frombuffer(b, "<f2", n, r["dec_f16_offset"])
            rounded = got.astype("<f2")
            self.assertTrue(
                np.all(
                    np.abs(rounded.astype("f4") - expected.astype("f4"))
                    <= np.abs(np.spacing(expected)).astype("f4")
                )
            )
            x = np.frombuffer(b, "<f4", n, hdr["x_offset"])
            self.assertAlmostEqual(np.dot(got.astype("f8"), x), r["dot_f32"], places=5)
            self.assertAlmostEqual(
                np.dot(got.astype("f8"), PUBLIC.fwht128_cols(x)), r["dot_fwht128"], places=5
            )


def quantiser_bound(y, code):
    """Half a quantiser step per 64-group, computed from the input alone."""
    g = y.reshape(-1, 4, 64).astype("f8")
    half = 127 if code == 8 else ((1 << code) - 1) / 2
    ideal = np.abs(g).max(axis=2) / half
    row = ideal.max(axis=1).astype("f2").astype("f8")[:, None]
    # The stored sub-scale is off by at most row/510, which can also clip.
    bound = (ideal + row / 510) / 2 + half * row / 510
    return (bound * 1.001 + 1e-6)[:, :, None] * np.ones((1, 1, 64))


class Quantiser(unittest.TestCase):
    def test_random_magnitudes_decode_within_half_a_step(self):
        rng = np.random.default_rng(20261224)
        for code in W.SB:
            with self.subTest(code=code):
                scale = np.repeat(2.0 ** rng.integers(-4, 5, (32, 4)), 64, axis=1)
                y = (rng.uniform(-1, 1, (32, 256)) * scale).astype("<f4")
                got = PUBLIC.decode_sk(W.pack_sk(y, code), f"S{code}_K").reshape(-1, 4, 64)
                error = np.abs(got - y.reshape(-1, 4, 64))
                self.assertTrue(np.all(error <= quantiser_bound(y, code)), float(error.max()))


class Memory:
    """A source tensor held in memory, read like a verified shard."""

    def __init__(self, raw):
        self.raw = raw

    def read_at(self, offset, length):
        return self.raw[offset : offset + length]


class Miniature(unittest.TestCase):
    """The production prepare and emit path on a small synthetic layout."""

    GEOMETRY = dict(hidden=256, ffn=256, layers=4, experts=128, lookup=8, trunk=11)
    CODES = (4, 5)

    def layout(self):
        g = W.Geometry(**self.GEOMETRY)
        rng = np.random.default_rng(7)

        def tensor(shape):
            values = (rng.uniform(-1, 1, shape) * 2.0 ** rng.integers(-3, 4, (*shape[:-1], 1))).astype("<f4")
            return (values.view("<u4") >> 16).astype("<u2")

        shapes = {}
        for i in range(g.layers):
            attention = "self_attn.o_proj.weight" if (i + 1) % 4 == 0 else "linear_attn.out_proj.weight"
            shapes[f"{W.ROOT}{i}.{attention}"] = (g.hidden, 2 * g.hidden)
            shapes[f"{W.ROOT}{i}.mlp.shared_expert.down_proj.weight"] = (g.hidden, g.ffn)
        data = {name: tensor(shape) for name, shape in shapes.items()}
        gate_up = tensor((g.experts, 2 * g.ffn, g.hidden))
        down = tensor((g.experts, g.hidden, g.ffn))
        for i in range(g.layers):
            data[f"{W.ROOT}{i}.mlp.experts.gate_up_proj"] = gate_up
            data[f"{W.ROOT}{i}.mlp.experts.down_proj"] = down

        class Source:
            config = {}

            def tensor(self, name, shape):
                assert data[name].shape == tuple(shape), name
                return Memory(data[name].tobytes()), 0, tuple(shape)

        gu, dn = self.CODES
        offset = 2 * g.ffn + (2 * g.ffn * g.hidden // 256) * W.SB[gu]
        length = W.align(offset + (g.hidden * g.ffn // 256) * W.SB[dn])
        directory = b"".join(
            W.EXPERT.pack(e, gu, dn, 0, 1, (layer * g.experts + e) * length, length, offset, 0, 0)
            for layer in range(g.layers)
            for e in range(g.experts)
        )
        aux = {
            "sq.e8p_tables": 2048,
            "sq.expert_profile_strp": 8 + 16 * g.layers * g.experts,
            "sq.rank_map": 2 * g.layers * g.experts,
        }
        trunk, at = [], 0
        for name, size in aux.items():
            trunk.append(dict(name=name, format="BF16", offset=at, bytes=size))
            at += size
        for name, shape in shapes.items():
            size = shape[0] * shape[1] // 256 * W.SB[6]
            trunk.append(dict(name=name, format="S6_K", shape=list(shape), offset=at, bytes=size))
            at += size
        man = {"format": "strata_v1.2", "tier": "balanced", "trunk_tensors": trunk}
        sizes = [W.PAGE, W.align(at), W.PAGE, len(directory), length * g.layers * g.experts, W.PAGE]
        return g, Source(), (man, directory, bytes(W.PAGE), sizes), data

    def test_prepare_and_write(self):
        g, source, layout, data = self.layout()
        with (
            tempfile.TemporaryDirectory(dir=HERE) as directory,
            mock.patch.object(W, "layout", lambda *_: layout),
        ):
            out = Path(directory) / "mini.strata"
            parts, pro = W.prepare(source, LAYOUT, geometry=g)
            receipt = W.emit(out, parts, pro)
            raw = out.read_bytes()
            self.assertEqual(receipt["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(receipt["bytes"], W.PAGE + sum(layout[3]))

            def decoded(at, code, shape):
                size = shape[0] * shape[1] // 256 * W.SB[code]
                return PUBLIC.decode_sk(raw[at : at + size], f"S{code}_K").reshape(shape)

            def check(got, bits, code):
                y = W.fwht128(W.bf16(bits))
                error = np.abs(got.reshape(-1, 4, 64) - y.reshape(-1, 4, 64))
                self.assertTrue(np.all(error <= quantiser_bound(y, code)), float(error.max()))

            trunk_at = receipt["sections"]["1"][0]
            for t in layout[0]["trunk_tensors"][3:]:
                check(decoded(trunk_at + t["offset"], 6, data[t["name"]].shape), data[t["name"]], 6)
            expert = 5
            entry = W.EXPERT.unpack_from(layout[1], (g.experts + expert) * W.EXPERT.size)
            at = receipt["sections"]["4"][0] + entry[5] + 2 * g.ffn
            bits = data[f"{W.ROOT}1.mlp.experts.gate_up_proj"][expert]
            check(decoded(at, self.CODES[0], bits.shape), bits, self.CODES[0])
            bits = data[f"{W.ROOT}1.mlp.experts.down_proj"][expert]
            check(
                decoded(receipt["sections"]["4"][0] + entry[5] + entry[7], self.CODES[1], bits.shape),
                bits,
                self.CODES[1],
            )

    def test_manifest_must_fill_the_template_section(self):
        g, source, layout, _ = self.layout()
        layout[3][0] = 2 * W.PAGE
        with (
            mock.patch.object(W, "layout", lambda *_: layout),
            self.assertRaisesRegex(ValueError, "manifest section"),
        ):
            W.prepare(source, LAYOUT, geometry=g)


class Publication(unittest.TestCase):
    def test_sigterm_removes_the_partial_pack(self):
        stall = (
            "import sys, time, writer as W\n"
            "real = W.example\n"
            "def example():\n"
            "    parts, pro = real()\n"
            "    parts[1] = lambda out: (print('ready', flush=True), time.sleep(60))\n"
            "    return parts, pro\n"
            "W.example = example\n"
            "sys.argv = ['writer.py', 'fixture', sys.argv[1]]\n"
            "W.main()\n"
        )
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            env = dict(os.environ, PYTHONPATH=str(HERE), PYTHONDONTWRITEBYTECODE="1")
            with subprocess.Popen(
                [sys.executable, "-c", stall, str(Path(directory) / "p.strata")],
                stdout=subprocess.PIPE,
                text=True,
                env=env,
            ) as child:
                self.assertEqual(child.stdout.readline(), "ready\n")
                self.assertEqual(len(os.listdir(directory)), 1)
                child.terminate()
                child.wait(timeout=20)
            self.assertNotEqual(child.returncode, 0)
            self.assertEqual(os.listdir(directory), [])

    def test_output_directory_is_probed_with_one_page(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            W.probe_output(Path(directory))
            with (
                mock.patch.object(W.d, "extent_flags", return_value=0x8),
                self.assertRaisesRegex(ValueError, "extents"),
            ):
                W.probe_output(Path(directory))
            self.assertEqual(os.listdir(directory), [])

    def test_readme_names_the_vendored_writer(self):
        readme = (HERE / "README.md").read_text(encoding="utf-8")
        for name in ("writer.py", "direct_hash.py"):
            self.assertIn(hashlib.sha256((HERE / name).read_bytes()).hexdigest(), readme)


def mini_ple_spec(source):
    """A tiny native-spec-shaped per-source PLE evidence record."""
    return {
        "source": source,
        "donor": {
            "repo": "example/donor-gguf",
            "revision": "c" * 40,
            "path": "d.gguf",
            "llama_cpp_revision": "e" * 40,
            "sha256": "d" * 64,
            "shape": [128, 512],
            "size_bytes": 8192,
            "data_start": 4096,
            "tensor_offset": 0,
        },
        "coverage": {
            "alignment_rows": 512,
            "emitted_rows": 512,
            "padding_rows": 0,
            "shard_count": 1,
            "shard_rows": 512,
            "source_rows": 512,
        },
        "hash_arrays": {"layer_multipliers": [1, 2, 3], "head_offsets": [0], "head_vocab_sizes": [512]},
        "witnesses": {"0": "d" * 64, "511": "d" * 64},
        "evidence": {},
    }


def mini_receipt(ple_path, spec):
    """The production receipt shape for the mini spec, bound to the held file."""
    st = os.stat(ple_path)
    rows = spec["coverage"]["emitted_rows"]
    return {
        "schema_version": 1,
        "mode": "native",
        "source": spec["source"],
        "donor": spec["donor"],
        "coverage": spec["coverage"],
        "evidence": spec.get("evidence", {}),
        "publication": {"dev": st.st_dev, "ino": st.st_ino, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns},
        "output": {
            "sha256": hashlib.sha256(ple_path.read_bytes()).hexdigest(),
            "size_bytes": 4096 + rows * 72,
        },
        "format": {
            "gguf_version": 3,
            "tensor_name": "per_layer_token_embd.weight",
            "shape": [128, rows],
            "ggml_type": 20,
            "tensor_offset": 0,
            "data_start": 4096,
            "row_bytes": 72,
        },
    }


class SourceManifest(unittest.TestCase):
    """Opt-in per-source manifests bind an exact edited source and PLE evidence."""

    def test_hash_arrays_must_match_source_integer_bytes(self):
        spec = W.production_ple_spec(PLE)

        class File:
            def read_at(self, offset, length):
                return self.raw[offset : offset + length]

        class Source:
            index = {}
            files = {}

        source = Source()
        for key, suffix in (
            ("layer_multipliers", "layer_multipliers"),
            ("head_offsets", "ngram_heads_offsets"),
            ("head_vocab_sizes", "ngram_heads_vocab_sizes"),
        ):
            name = W.ROOT + "1.ple.ple_embedding." + suffix
            source.index[name] = key
            values = spec["hash_arrays"][key]
            f = File()
            f.raw = struct.pack(f"<{len(values)}q", *values)
            source.files[key] = (
                f,
                (0, 0, len(f.raw)),
                0,
                {name: {"dtype": "I64", "shape": [len(values)], "data_offsets": [0, len(f.raw)]}},
            )
        W.check_ple_constants(source, spec)
        f = source.files["layer_multipliers"][0]
        f.raw = bytes([f.raw[0] ^ 1]) + f.raw[1:]
        with self.assertRaisesRegex(ValueError, "source PLE constants"):
            W.check_ple_constants(source, spec)

    @staticmethod
    def fake_source(directory, config):
        """A minimal valid 33-shard source plus per-file pins for the manifest."""
        shards = [f"model-{i:05d}-of-00033.safetensors" for i in range(1, 34)]
        weight_map = {f"t.{i}": name for i, name in enumerate(shards)}
        index = json.dumps({"metadata": {"total_size": 66}, "weight_map": weight_map}).encode()
        (directory / "model.safetensors.index.json").write_bytes(index)
        (directory / "config.json").write_bytes(config)
        files = {
            "model.safetensors.index.json": {"size": len(index), "sha256": hashlib.sha256(index).hexdigest()},
            "config.json": {"size": len(config), "sha256": hashlib.sha256(config).hexdigest()},
        }
        for i, name in enumerate(shards):
            header = json.dumps(
                {f"t.{i}": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}}
            ).encode()
            raw = struct.pack("<Q", len(header)) + header + b"\0\0"
            write_direct(directory / name, raw)
            files[name] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        return files

    def manifest(self, files, **overrides):
        source = overrides.pop(
            "source", {"repo": "example/Qwen4-35B-A3B-edit", "revision": "a" * 40, "tree_sha256": "b" * 64}
        )
        man = {
            "schema_version": 1,
            "source": source,
            "files": files,
            "ple": overrides.pop("ple", mini_ple_spec(source)),
        }
        man.update(overrides)
        return man

    def write_manifest(self, directory, man):
        path = directory / "source-manifest.json"
        path.write_text(json.dumps(man, sort_keys=True))
        return path

    def test_loads_valid_manifest_and_verifies_source_without_edit_record(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            config = (HERE / "evidence" / "edited.config.json").read_bytes()
            files = self.fake_source(directory, config)
            path = self.write_manifest(directory, self.manifest(files))
            man, sha = W.read_source_manifest(path)
            self.assertEqual(len(sha), 64)
            with ExitStack() as stack:
                source = W.Safetensors(directory, stack, manifest=man)
                self.assertEqual(len(source.files), 33)
                source.unchanged()
            self.assertFalse((directory / "edit-record.json").exists())

    def test_rejects_source_bytes_that_miss_the_manifest_pin(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            config = (HERE / "evidence" / "edited.config.json").read_bytes()
            files = self.fake_source(directory, config)
            path = self.write_manifest(directory, self.manifest(files))
            man, _ = W.read_source_manifest(path)
            shard = directory / "model-00007-of-00033.safetensors"
            raw = bytearray(shard.read_bytes())
            raw[-1] ^= 0xFF  # Same size, wrong bytes: the digest pin must catch it.
            write_direct(shard, bytes(raw))
            with ExitStack() as stack:
                with self.assertRaises(ValueError) as caught:
                    W.Safetensors(directory, stack, manifest=man)
            self.assertIn("pinned digest", str(caught.exception))
            files = self.fake_source(directory, config)  # rebuild clean shards
            index = directory / "model.safetensors.index.json"
            index.write_bytes(index.read_bytes() + b" ")
            with ExitStack() as stack:
                with self.assertRaises(ValueError) as caught:
                    W.Safetensors(directory, stack, manifest=man)
            self.assertIn("source manifest pin mismatch", str(caught.exception))

    def test_rejects_malformed_manifests(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            config = (HERE / "evidence" / "edited.config.json").read_bytes()
            files = self.fake_source(directory, config)
            good = self.manifest(files)
            variants = {
                "schema_version": self.manifest(files, schema_version=2),
                "missing ple": self.manifest(files) | {"ple": None},
                "uppercase donor": self.manifest(
                    files,
                    ple=mini_ple_spec(good["source"])
                    | {"donor": mini_ple_spec(good["source"])["donor"] | {"sha256": "D" * 64}},
                ),
                "no witnesses": self.manifest(files, ple=mini_ple_spec(good["source"]) | {"witnesses": {}}),
                "thirty-two shards": {
                    **good,
                    "files": {k: v for k, v in files.items() if k != "model-00033-of-00033.safetensors"},
                },
                "extra entry": {
                    **good,
                    "files": files | {"edit-record.json": {"size": 1, "sha256": "d" * 64}},
                },
                "non-hex size": {**good, "files": files | {"config.json": {"size": "x", "sha256": "c" * 64}}},
            }
            for label, man in variants.items():
                path = self.write_manifest(directory, man)
                with self.subTest(label), self.assertRaises(ValueError):
                    W.read_source_manifest(path)
            duplicates = self.write_manifest(directory, good)
            text = duplicates.read_text()
            duplicates.write_text(
                text.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1', 1)
            )
            with self.assertRaises(ValueError):
                W.read_source_manifest(duplicates)

    def test_rejects_unrelated_pinned_ple_reuse(self):
        # The production pinned PLE evidence belongs to the pinned source; a
        # manifest for a different source may not reuse it as its PLE binding.
        pinned = json.loads((PLE / "native-spec.json").read_bytes())
        dummy = {f"model-{i:05d}-of-00033.safetensors": {"size": 1, "sha256": "e" * 64} for i in range(1, 34)}
        dummy["model.safetensors.index.json"] = dummy["config.json"] = {"size": 1, "sha256": "e" * 64}
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            path = self.write_manifest(directory, self.manifest(dummy, ple=pinned))
            with self.assertRaises(ValueError) as caught:
                W.read_source_manifest(path)
            self.assertIn("does not bind the manifest source", str(caught.exception))
            # With the pinned source declared, the same evidence is accepted.
            man, _ = W.read_source_manifest(
                self.write_manifest(directory, self.manifest(dummy, source=pinned["source"], ple=pinned))
            )
            self.assertEqual(man["ple"]["source"], pinned["source"])

    def test_receipt_carries_top_level_manifest_sha(self):
        receipt = {"command": "check"}
        W.bind_manifest_receipt(receipt, {"sha256": "d" * 64, "source": {"repo": "r"}})
        self.assertEqual(receipt["source_manifest"]["sha256"], "d" * 64)

    def test_manifest_provenance_binds_source_and_claims_no_mtp(self):
        source = {"repo": "example/Qwen4-35B-A3B-edit", "revision": "a" * 40, "tree_sha256": "b" * 64}
        pro = W.provenance(False, manifest={"sha256": "d" * 64, "source": source})
        self.assertEqual(pro["source"], "example/Qwen4-35B-A3B-edit@" + "a" * 40)
        self.assertEqual(pro["published_source_tree_sha256"], "b" * 64)
        self.assertEqual(pro["source_manifest_sha256"], "d" * 64)
        self.assertIn("source manifest", pro["source_binding"])
        self.assertNotIn("mtp", json.dumps(pro).lower())
        # The base and the edit coverage describe the one pinned edit only.
        self.assertNotIn("base", pro)
        self.assertNotIn("edited_source_tensors_covered", pro)

    def test_cli_verifies_the_per_source_ple_evidence_not_the_pinned_donor(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            directory = Path(directory)
            config = (HERE / "evidence" / "edited.config.json").read_bytes()
            files = self.fake_source(directory, config)
            spec = mini_ple_spec(
                {"repo": "example/Qwen4-35B-A3B-edit", "revision": "a" * 40, "tree_sha256": "b" * 64}
            )
            ple, donor, rec = directory / PLE_NAME, directory / "donor.gguf", directory / RECEIPT_NAME
            mod = runpy.run_path(str(PLE / "ple.py"))
            # A companion exactly matching the per-source spec: wrong row width
            # for the pinned 11.5 GB spec, right for this one.
            write_direct(ple, mod["make_header"](spec) + bytes(512 * 72))
            with donor.open("wb") as f:
                f.truncate(spec["donor"]["size_bytes"])
            rec.write_text(json.dumps(mini_receipt(ple, spec)))
            mpath = self.write_manifest(directory, self.manifest(files, ple=spec))
            argv = [
                "check",
                "--source-dir",
                directory,
                "--layout-dir",
                LAYOUT,
                "--ple",
                ple,
                "--ple-receipt",
                rec,
                "--ple-donor",
                donor,
                "--source-manifest",
                mpath,
            ]
            result = cli(*argv)
            # The pinned spec would demand an 11.5 GB companion here; the
            # per-source spec must instead fail inside the pinned verifier.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("row witness mismatch", result.stderr)
            self.assertFalse(ple.with_suffix(".strata").exists())
            moved = mini_receipt(ple, spec)
            moved["publication"]["dev"] += 1
            rec.write_text(json.dumps(moved))
            stale = cli(*argv)
            self.assertNotEqual(stale.returncode, 0)
            self.assertIn("publication record", stale.stderr)
            self.assertIn("dev", stale.stderr)
            unknown = cli(*argv, "--source-manifestx", mpath)
            self.assertNotEqual(unknown.returncode, 0)
            self.assertIn("unrecognized arguments", unknown.stderr)


if __name__ == "__main__":
    unittest.main()
