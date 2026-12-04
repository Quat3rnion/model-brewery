"""Regression tests for the offline inference helper."""

from contextlib import chdir, nullcontext, redirect_stdout
import base64
import builtins
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "brewery_runtime_eval", Path(__file__).with_name("brewery-runtime-eval.py")
)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


FAKE_LLAMA = r"""
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
from socketserver import UnixStreamServer
import sys

if "-f" in sys.argv:
    # Model the console output, not the CLI's file command behavior.
    print("> " + Path(sys.argv[sys.argv.index("-f") + 1]).read_text())
    print("console reply\n[ Prompt: 1 token ]")
    sys.exit()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        assert self.path == "/health"
        self.reply({"status": "ok"})

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Path("received.json").write_text(json.dumps(request["messages"]))
        self.reply({"choices": [{"message": {"content": "structured reply"}}],
                    "debug": {"prompt": request["messages"][0]["content"]}})

with UnixStreamServer(sys.argv[sys.argv.index("--host") + 1], Handler) as server:
    server.serve_forever()
"""


class GgufTests(unittest.TestCase):
    def generate(self, prompt):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        tool = root / "fake-llama"
        tool.write_text(f"#!{sys.executable}\n{FAKE_LLAMA}")
        tool.chmod(0o700)
        request = {
            "kind": "generate", "format": "gguf", "model": str(root / "model.gguf"),
            "threads": 2, "cli": str(tool), "server": str(tool), "prompt": prompt, "max_tokens": 16,
        }
        with chdir(root), redirect_stdout(io.StringIO()) as stdout:
            Path("request.json").write_text(json.dumps(request))
            runtime.main()
        return root, json.loads(stdout.getvalue())["text"]

    def test_cli_directive_is_only_chat_data(self):
        prompt = "/read <not-a-file>"
        root, answer = self.generate(prompt)
        self.assertFalse((root / "prompt.txt").exists(), "interactive CLI path was used")
        self.assertEqual(json.loads((root / "received.json").read_bytes()),
                         [{"role": "user", "content": prompt}])
        self.assertEqual(answer, "structured reply")

    def test_multiline_prompt_is_not_in_reply(self):
        _, answer = self.generate("first line of input\nsecond line of input")
        self.assertEqual(answer, "structured reply")


class InstalledRuntimeTests(unittest.TestCase):
    def test_modified_installed_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            venv = root / ".venv"
            site = venv / "lib/python3.12/site-packages"
            info = site / "transformers-5.27.0.dev0.dist-info"
            info.mkdir(parents=True)
            package = site / "transformers"
            package.mkdir()
            archive = root / f"transformers-{runtime.TRANSFORMERS}.tar.gz"
            archive.write_bytes(b"fixture archive")
            origin = json.dumps({"url": archive.as_uri()}).encode()
            metadata = b"Name: transformers\nVersion: 5.27.0.dev0\n"
            entries = {
                package / "__init__.py": b"fixture = True\n",
                info / "METADATA": metadata,
                info / "direct_url.json": origin,
            }
            record = info / "RECORD"
            with record.open("w") as out:
                for path, data in entries.items():
                    path.write_bytes(data)
                    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
                    out.write(f"{path.relative_to(site)},sha256={digest.decode()},{len(data)}\n")
                out.write(f"{record.relative_to(site)},,\n")
            sha = hashlib.sha256(record.read_bytes()).hexdigest()
            manifest = json.dumps({info.name: sha}, separators=(",", ":")).encode()
            entry = package / "__init__.py"
            entry.write_bytes(b"fixture = None\n")
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text(json.dumps({
                "model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
            }))
            (model / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"weight": "fixture.safetensors"},
            }))
            (model / "fixture.safetensors").touch()
            request = {"kind": "generate", "format": "hf", "model": str(model),
                       "threads": 1, "tokenizer": str(root / "tokenizer"),
                       "runtime_records_sha256": hashlib.sha256(manifest).hexdigest(),
                       "prompt": "fixture", "max_tokens": 16}
            real_import = builtins.__import__

            def guard_import(name, *args, **kwargs):
                if name == "torch":
                    self.fail("tampered installation reached third-party imports")
                return real_import(name, *args, **kwargs)

            with (chdir(root), patch.object(sys, "version_info", (3, 12, 13)),
                  patch.object(sys, "executable", str(venv / "bin/python")),
                  patch.object(sys, "prefix", str(venv)), patch.object(sys, "path", [*sys.path, str(site)]),
                  patch.object(runtime, "TOKENIZER", {}),
                  patch.object(builtins, "__import__", guard_import),
                  patch.object(runtime, "ARCHIVE_SHA", hashlib.sha256(archive.read_bytes()).hexdigest()),
                  self.assertRaisesRegex(ValueError, "installed HF runtime RECORD SHA-256 mismatch")):
                Path("request.json").write_text(json.dumps(request))
                runtime.main()
            entry.write_bytes(entries[entry])
            pin = request["runtime_records_sha256"]
            self.assertEqual(runtime.installed_runtime(site, pin), pin)


class HfGenerationTests(unittest.TestCase):
    def test_checkpoint_beams_and_logits_rules_do_not_override_greedy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "model"
            snapshot.mkdir()
            for name, value in {
                "config.json": {"model_type": "qwen4_moe",
                                "architectures": ["Qwen4MoeForConditionalGeneration"]},
                "model.safetensors.index.json": {"weight_map": {"weight": "model-1.safetensors"}},
                "generation_config.json": {"num_beams": 4, "repetition_penalty": 1.6,
                                           "bad_words_ids": [[70]], "eos_token_id": 70},
            }.items():
                (snapshot / name).write_text(json.dumps(value))
            (snapshot / "model-1.safetensors").touch()

            class Model:
                @classmethod
                def from_pretrained(cls, path, generation_config=None, **kwargs):
                    model = cls()
                    checkpoint = json.loads((path / "generation_config.json").read_text())
                    model.defaults = (vars(generation_config) if generation_config is not None
                                      else checkpoint)
                    return model, {}

                def eval(self):
                    pass

                def generate(self, *, generation_config=None, **kwargs):
                    settings = self.defaults | {
                        name: value for name, value in vars(generation_config or SimpleNamespace()).items()
                        if value is not None
                    } | kwargs
                    compliant = (settings.get("num_beams") == 1 and settings.get("do_sample") is False
                                 and settings.get("bad_words_ids") is None
                                 and settings.get("repetition_penalty") == 1.0
                                 and settings.get("eos_token_id") == [248044, 248046]
                                 and settings.get("max_new_tokens") == 7)
                    return Output([0, 7 if compliant else 4])

            class Output(list):
                def __getitem__(self, index):
                    return super().__getitem__(index[1])

            tokenizer = SimpleNamespace(
                apply_chat_template=lambda *args, **kwargs: {"input_ids": SimpleNamespace(shape=[1, 1])},
                decode=lambda ids, **kwargs: "greedy" if ids == [7] else "checkpoint settings",
            )
            tokenizer_module = ModuleType("_reviewed_qwen4.tokenization_qwen4")
            tokenizer_module.Qwen4Tokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
            torch = ModuleType("torch")
            torch.__version__, torch.bfloat16 = "2.14.1+cpu", object()
            torch.set_num_threads, torch.inference_mode = lambda n: None, nullcontext
            transformers = ModuleType("transformers")
            transformers.Qwen4MoeForConditionalGeneration = Model
            transformers.GenerationConfig = SimpleNamespace
            transformers.tokenization_python = object()
            distribution = SimpleNamespace(version="5.27.0.dev0", read_text=lambda name: json.dumps({
                "url": (root / f"transformers-{runtime.TRANSFORMERS}.tar.gz").as_uri()
            }))
            request = {"format": "hf", "kind": "generate", "model": str(snapshot), "threads": 1,
                       "tokenizer": str(root), "runtime_records_sha256": "a" * 64,
                       "max_tokens": 7, "prompt": "hello"}
            with (chdir(root), redirect_stdout(io.StringIO()) as stdout,
                  patch.object(sys, "version_info", (3, 12, 13)),
                  patch.object(sys, "executable", str(root / ".venv/bin/python")),
                  patch.object(sys, "prefix", str(root / ".venv")),
                  patch.object(sys, "path", sys.path.copy()),
                  patch.object(sys, "pycache_prefix", None),
                  patch.dict(sys.modules, {"torch": torch, "transformers": transformers,
                                           tokenizer_module.__name__: tokenizer_module}),
                  patch.object(runtime, "verify"),
                  patch.object(runtime, "installed_runtime", create=True),
                  patch.object(importlib.metadata, "distribution", return_value=distribution),
                  patch.object(importlib.metadata, "version", return_value="0.14.0")):
                Path("request.json").write_text(json.dumps(request))
                runtime.main()
            receipt = json.loads(stdout.getvalue())
            self.assertEqual(receipt["text"], "greedy")
            self.assertEqual(receipt["generation_config"], {
                "do_sample": False, "num_beams": 1, "max_new_tokens": 7,
                "eos_token_id": [248044, 248046], "pad_token_id": 248044,
                "repetition_penalty": 1.0, "bad_words_ids": None,
            })


if __name__ == "__main__":
    unittest.main()
