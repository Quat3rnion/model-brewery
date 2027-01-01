"""Contract tests for tools/prepare_qwen4_tokenizer.py.

Structural tests use a synthetic mini vocabulary and run on a plain interpreter.
The real-fixture parity tests need tiktoken + tokenizers (the pinned runtime
libraries) and the reviewed Qwen4 tokenizer fixture; they skip otherwise.
"""

import base64
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools/prepare_qwen4_tokenizer.py"
FIXTURE = Path(
    os.environ.get("BREWERY_QWEN4_REVIEWED_TOKENIZER", "/arboretum/qwen4-35b-a3b/runtime/reviewed-tokenizer")
)
ALLOWED_CLASSES = ("Qwen2Tokenizer", "Qwen2TokenizerFast", "PreTrainedTokenizerFast", "TokenizersBackend")
MAX_HEADER = 16 * (1 << 20)
HAS_PARITY_DEPS = all(importlib.util.find_spec(m) for m in ("tiktoken", "tokenizers"))


def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, cs)), bs


B2U, BS_ORDER = bytes_to_unicode()


def esc(raw):
    return "".join(chr(B2U[b]) for b in raw)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_tool(source, output, *extra):
    return subprocess.run(
        [sys.executable, str(TOOL), str(source), str(output), *extra],
        capture_output=True,
        text=True,
        timeout=600,
    )


def mini_fixture(root):
    """A tiny byte-level BPE source in the native Qwen4 shape: 256 byte tokens in
    bytes_to_unicode order, two space merges, two special tokens."""
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    for rank in range(256):
        lines.append(f"{base64.b64encode(bytes([BS_ORDER[rank]])).decode()} {rank}")
    # rank 256 = two spaces (byte 32 + byte 32); rank 257 = three spaces (256 + 32)
    lines.append(f"{base64.b64encode(b'  ').decode()} 256")
    lines.append(f"{base64.b64encode(b'   ').decode()} 257")
    (root / "tiktoken.model").write_bytes(("\r\n".join(lines) + "\r\n").encode())
    config = {
        "add_prefix_space": False,
        "added_tokens_decoder": {
            "258": {
                "content": "<|endoftext|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            },
            "259": {
                "content": "<|im_end|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            },
        },
        "additional_special_tokens": ["<|endoftext|>", "<|im_end|>"],
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "errors": "replace",
        "model_max_length": 1048576,
        "pad_token": "<|endoftext|>",
        "split_special_tokens": False,
        "tokenizer_class": "Qwen4Tokenizer",
        "unk_token": None,
        "pretokenize_regex": (
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|"
            r"\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        ),
        "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
    }
    (root / "tokenizer_config.json").write_text(json.dumps(config, indent=2))
    return root


class PrepareStructural(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def build(self, name="out", fixture=None, *extra):
        source = mini_fixture(self.tmp / "src") if fixture is None else fixture
        return run_tool(source, self.tmp / name, *extra)

    def assert_tool_fails(self, run, source=None):
        self.assertNotEqual(run.returncode, 0, run.stdout)
        self.assertTrue(run.stderr.strip(), "expected a diagnostic on stderr")

    def test_happy_path_mini(self):
        run = self.build()
        self.assertEqual(run.returncode, 0, run.stderr)
        receipt = json.loads(run.stdout)
        out = self.tmp / "out"
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["tokenizer.json", "tokenizer_config.json"])
        doc = json.loads((out / "tokenizer.json").read_text())
        self.assertEqual(doc["model"]["type"], "BPE")
        self.assertEqual(
            doc["model"]["vocab"],
            {esc(bytes([BS_ORDER[r]])): r for r in range(256)} | {esc(b"  "): 256, esc(b"   "): 257},
        )
        self.assertEqual(
            doc["model"]["merges"],
            [f"{esc(b' ')} {esc(b' ')}", f"{esc(b' ')} {esc(b'  ')}", f"{esc(b'  ')} {esc(b' ')}"],
        )
        self.assertEqual([t["id"] for t in doc["added_tokens"]], [258, 259])
        self.assertEqual([t["content"] for t in doc["added_tokens"]], ["<|endoftext|>", "<|im_end|>"])
        cfg = json.loads((out / "tokenizer_config.json").read_text())
        self.assertIn(cfg["tokenizer_class"], ALLOWED_CLASSES)
        self.assertNotIn("auto_map", cfg)
        self.assertEqual(cfg["eos_token"], "<|im_end|>")
        self.assertEqual(cfg["pad_token"], "<|endoftext|>")
        # receipt digests match the published bytes
        self.assertEqual(receipt["output"]["tokenizer.json"]["sha256"], sha256(out / "tokenizer.json"))
        self.assertEqual(
            receipt["output"]["tokenizer_config.json"]["sha256"], sha256(out / "tokenizer_config.json")
        )
        self.assertEqual(receipt["counts"]["vocab"], 258)
        self.assertEqual(receipt["counts"]["merges"], 3)
        self.assertIn(receipt["parity"]["status"], ("passed", "skipped"))
        if receipt["parity"]["status"] == "skipped":
            self.assertTrue(receipt["parity"]["reason"])

    def test_deterministic_and_preserves_originals(self):
        source = mini_fixture(self.tmp / "src")
        before = {p.name: sha256(p) for p in source.iterdir()}
        self.assertEqual(run_tool(source, self.tmp / "a").returncode, 0)
        self.assertEqual(run_tool(source, self.tmp / "b").returncode, 0)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            self.assertEqual(
                sha256(self.tmp / "a" / name), sha256(self.tmp / "b" / name), f"{name} is not deterministic"
            )
        self.assertEqual(
            {p.name: sha256(p) for p in source.iterdir()}, before, "the source directory was modified"
        )

    def test_refuses_to_clobber_existing_output(self):
        self.assertEqual(self.build("dup").returncode, 0)
        marker = self.tmp / "dup" / "tokenizer.json"
        marker.write_text("keep me")
        run = self.build("dup")
        self.assert_tool_fails(run)
        self.assertEqual(marker.read_text(), "keep me")

    def test_fail_closed_unsupported_variants(self):
        cases = {}
        mini_fixture(self.tmp / "base")
        cases["missing model"] = lambda r: (r / "tiktoken.model").unlink()
        cases["missing config"] = lambda r: (r / "tokenizer_config.json").unlink()
        cases["non-contiguous ranks"] = lambda r: (r / "tiktoken.model").write_bytes(
            (r / "tiktoken.model").read_bytes().replace(b" 256\r\n", b" 999\r\n")
        )
        cases["duplicate rank"] = lambda r: (r / "tiktoken.model").write_bytes(
            (r / "tiktoken.model").read_bytes() + b"IQ== 300\r\n"
        )
        cases["bad base64"] = lambda r: (r / "tiktoken.model").write_bytes(
            (r / "tiktoken.model").read_bytes().replace(b"IQ== 0", b"!!! 0", 1)
        )
        cases["byte prefix out of order"] = lambda r: (r / "tiktoken.model").write_bytes(
            (r / "tiktoken.model").read_bytes().replace(b"IQ== 0\r\nIg== 1", b"Ig== 0\r\nIQ== 1", 1)
        )
        cases["foreign tokenizer class"] = lambda r: (r / "tokenizer_config.json").write_text(
            json.dumps(
                json.loads((r / "tokenizer_config.json").read_text()) | {"tokenizer_class": "LlamaTokenizer"}
            )
        )
        cases["special ids not contiguous"] = lambda r: (r / "tokenizer_config.json").write_text(
            json.dumps(
                json.loads((r / "tokenizer_config.json").read_text())
                | {
                    "added_tokens_decoder": {
                        "258": {
                            "content": "<|a|>",
                            "lstrip": False,
                            "normalized": False,
                            "rstrip": False,
                            "single_word": False,
                            "special": True,
                        },
                        "260": {
                            "content": "<|b|>",
                            "lstrip": False,
                            "normalized": False,
                            "rstrip": False,
                            "single_word": False,
                            "special": True,
                        },
                    }
                }
            )
        )
        cases["empty added tokens"] = lambda r: (r / "tokenizer_config.json").write_text(
            json.dumps(json.loads((r / "tokenizer_config.json").read_text()) | {"added_tokens_decoder": {}})
        )
        cases["missing pretokenize regex"] = lambda r: (r / "tokenizer_config.json").write_text(
            json.dumps(json.loads((r / "tokenizer_config.json").read_text()) | {"pretokenize_regex": ""})
        )
        cases["unknown eos reference"] = lambda r: (r / "tokenizer_config.json").write_text(
            json.dumps(json.loads((r / "tokenizer_config.json").read_text()) | {"eos_token": "<|nope|>"})
        )
        for i, (name, mutate) in enumerate(cases.items()):
            with self.subTest(name):
                root = mini_fixture(self.tmp / f"bad{i}")
                mutate(root)
                run = run_tool(root, self.tmp / f"badout{i}")
                self.assert_tool_fails(run)
                self.assertFalse(
                    (self.tmp / f"badout{i}").exists(), "a failed run must not publish an output directory"
                )

    def test_parity_passed_when_dependencies_available(self):
        if not HAS_PARITY_DEPS:
            self.skipTest("tiktoken/tokenizers unavailable")
        run = self.build()
        self.assertEqual(run.returncode, 0, run.stderr)
        receipt = json.loads(run.stdout)
        self.assertEqual(receipt["parity"]["status"], "passed", receipt["parity"])
        self.assertGreaterEqual(receipt["parity"]["cases"], 20)

    def test_skip_parity_flag(self):
        run = run_tool(mini_fixture(self.tmp / "src"), self.tmp / "skipped", "--skip-parity")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["parity"]["status"], "skipped")


@unittest.skipUnless(
    HAS_PARITY_DEPS and FIXTURE.is_dir(),
    "requires tiktoken/tokenizers and the reviewed Qwen4 tokenizer fixture",
)
class PrepareReviewedFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.out = cls.tmp / "tokenizer-compat"
        cls.before = {p.name: sha256(p) for p in FIXTURE.iterdir() if p.is_file()}
        cls.proc = run_tool(FIXTURE, cls.out)
        assert cls.proc.returncode == 0, cls.proc.stderr
        cls.receipt = json.loads(cls.proc.stdout)
        cls.doc = json.loads((cls.out / "tokenizer.json").read_text())
        cls.cfg = json.loads((cls.out / "tokenizer_config.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def test_receipt_and_structure(self):
        self.assertEqual(self.receipt["parity"]["status"], "passed", self.receipt["parity"])
        self.assertEqual(self.receipt["counts"]["vocab"], 248044)
        self.assertEqual(self.receipt["counts"]["merges"], 421346)
        self.assertEqual(self.receipt["counts"]["added_tokens"], 33)
        self.assertEqual(
            self.receipt["output"]["tokenizer.json"]["sha256"], sha256(self.out / "tokenizer.json")
        )
        self.assertLessEqual((self.out / "tokenizer.json").stat().st_size, MAX_HEADER)
        self.assertEqual(
            {p.name: sha256(p) for p in FIXTURE.iterdir() if p.is_file()},
            self.before,
            "the fixture was modified",
        )

    def test_consumer_contract(self):
        # mirrors tools/gguf-export-hf inventory checks for tokenizer-compat
        self.assertIn(self.cfg["tokenizer_class"], ALLOWED_CLASSES)
        self.assertNotIn("auto_map", self.cfg)
        model = self.doc["model"]
        self.assertEqual(model["type"], "BPE")
        self.assertIsInstance(model["vocab"], dict)
        self.assertTrue(model["vocab"])
        self.assertEqual(len(model["vocab"]), 248044)
        self.assertEqual(sorted(model["vocab"].values()), list(range(248044)))

    def test_special_ids_preserved(self):
        native = json.loads((FIXTURE / "tokenizer_config.json").read_text())["added_tokens_decoder"]
        got = {t["id"]: t for t in self.doc["added_tokens"]}
        self.assertEqual(sorted(got), sorted(int(k) for k in native))
        for key, entry in native.items():
            token = got[int(key)]
            self.assertEqual(token["content"], entry["content"])
            for flag in ("lstrip", "rstrip", "normalized", "single_word", "special"):
                self.assertEqual(token[flag], entry[flag], f"flag {flag} of {key}")
        self.assertEqual(self.cfg["eos_token"], native and "<|im_end|>")
        self.assertEqual(self.cfg["pad_token"], "<|endoftext|>")

    def test_independent_parity_and_roundtrip(self):
        import tiktoken
        from tokenizers import Tokenizer

        native_cfg = json.loads((FIXTURE / "tokenizer_config.json").read_text())
        ranks = {}
        for line in (FIXTURE / "tiktoken.model").read_bytes().split(b"\n"):
            if line.strip():
                tok, rank = line.split()
                ranks[base64.b64decode(tok)] = int(rank)
        special = {int(k): v["content"] for k, v in native_cfg["added_tokens_decoder"].items()}
        ref = tiktoken.Encoding(
            name="independent-reference",
            pat_str=native_cfg["pretokenize_regex"],
            mergeable_ranks=ranks,
            special_tokens={c: i for i, c in special.items()},
        )
        tok = Tokenizer.from_file(str(self.out / "tokenizer.json"))
        cases = [
            "",
            " ",
            "the",
            "Hello, world!",
            "def f(x):\n    return x + 1\n",
            "中文测试。",
            "emoji 🎉🚀",
            "tab\there",
            "<|im_start|>user\nhi<|im_end|>",
            "<think>x</think>",
            "<|fim_prefix|>code<|fim_suffix|>",
            "a" * 500,
            "  " * 100,
            "the the the",
            "\x00\x1f\x7f",
            "0123456789" * 30,
            "Ā-ÿ ½¾",
            "line\r\nline\n\nline",
            "'s 't 're contractions don't",
        ]
        for i, text in enumerate(cases):
            with self.subTest(case=i):
                self.assertEqual(
                    ref.encode(text, allowed_special="all"), tok.encode(text, add_special_tokens=False).ids
                )
                self.assertEqual(
                    tok.decode(tok.encode(text, add_special_tokens=False).ids, skip_special_tokens=False),
                    text,
                )


if __name__ == "__main__":
    unittest.main()
