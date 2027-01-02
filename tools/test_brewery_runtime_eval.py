"""Regression tests for the offline inference helper."""

from contextlib import chdir, nullcontext, redirect_stdout
import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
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
            "kind": "generate",
            "format": "gguf",
            "model": str(root / "model.gguf"),
            "threads": 2,
            "cli": str(tool),
            "server": str(tool),
            "prompt": prompt,
            "max_tokens": 16,
        }
        with chdir(root), redirect_stdout(io.StringIO()) as stdout:
            Path("request.json").write_text(json.dumps(request))
            runtime.main()
        return root, json.loads(stdout.getvalue())["text"]

    def test_cli_directive_is_only_chat_data(self):
        prompt = "/read <not-a-file>"
        root, answer = self.generate(prompt)
        self.assertFalse((root / "prompt.txt").exists(), "interactive CLI path was used")
        self.assertEqual(
            json.loads((root / "received.json").read_bytes()), [{"role": "user", "content": prompt}]
        )
        self.assertEqual(answer, "structured reply")

    def test_multiline_prompt_is_not_in_reply(self):
        _, answer = self.generate("first line of input\nsecond line of input")
        self.assertEqual(answer, "structured reply")


FAKE_SERVER = r"""
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
import sys

if "--device" in sys.argv:
    print("0.01 I llama_prepare_model_devices: using device ROCm0 (Test GPU) - 9 MiB free", file=sys.stderr)
    offloaded = "0" if Path(sys.argv[sys.argv.index("-m") + 1]).name == "cpu.gguf" else "29"
    print(f"0.02 I load_tensors: offloaded {offloaded}/29 layers to GPU", file=sys.stderr)
    print("0.03 I load_tensors:   CPU_Mapped model buffer size = 21267.73 MiB", file=sys.stderr)
    print("0.03 I load_tensors:        ROCm0 model buffer size = 35935.50 MiB", file=sys.stderr, flush=True)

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
        self.reply({"status": "ok"})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open("calls.jsonl", "a") as log:
            log.write(json.dumps({"path": self.path, "body": request, "argv": sys.argv[1:]}) + "\n")
        if self.path == "/apply-template":
            user = request["messages"][-1]["content"]
            self.reply({"prompt": f"<s>{user}<think>\n"})
        elif self.path == "/tokenize":
            self.reply({"tokens": [1, 1] + list(request["content"].encode())})
        elif self.path == "/completion":
            text = bytes(request["prompt"][1:]).decode()
            stop = "limit" if "long" in text else "eos"
            self.reply({"content": "plan</think>answer<|im_end|>", "tokens": [7, 8, 9], "stop_type": stop})
        else:
            self.reply({"choices": [{"message": {"content": "judge reply"}}]})

with ThreadingUnixStreamServer(sys.argv[sys.argv.index("--host") + 1], Handler) as server:
    server.serve_forever()
"""


class AnswerTests(unittest.TestCase):
    def run_helper(self, request):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        tool = root / "fake-llama"
        tool.write_text(f"#!{sys.executable}\n{FAKE_SERVER}")
        tool.chmod(0o700)
        request = {
            "format": "gguf",
            "model": str(root / "model.gguf"),
            "threads": 2,
            "server": str(tool),
            **request,
        }
        with chdir(root), redirect_stdout(io.StringIO()) as stdout:
            Path("request.json").write_text(json.dumps(request))
            runtime.main()
        self.assertEqual(json.loads(stdout.getvalue()), {"ok": True})
        calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
        receipt = root / "receipt.json"
        self.receipt = json.loads(receipt.read_bytes()) if receipt.exists() else None
        counts = root / "counts.json"
        self.counts = json.loads(counts.read_bytes()) if counts.exists() else None
        return json.loads((root / "result.json").read_bytes()), calls

    def test_answers_keep_exact_token_ids_and_greedy_settings(self):
        rows, calls = self.run_helper(
            {
                "kind": "answers",
                "slots": 2,
                "cap": 64,
                "prompts": [{"system": "be terse", "user": "one"}, {"system": "", "user": "long two"}],
            }
        )
        self.assertEqual([r["finish"] for r in rows], ["stop", "length"])
        self.assertEqual(rows[0]["prompt_ids"], [1] + list("<s>one<think>\n".encode()))
        self.assertEqual(rows[0]["completion_ids"], [7, 8, 9])
        self.assertEqual(rows[0]["text"], "plan</think>answer")
        self.assertEqual(rows[0]["prompt"], "<s>one<think>\n")
        templates = [c["body"] for c in calls if c["path"] == "/apply-template"]
        self.assertIn(
            [{"role": "system", "content": "be terse"}, {"role": "user", "content": "one"}],
            [t["messages"] for t in templates],
        )
        self.assertTrue(all(t["chat_template_kwargs"] == {"enable_thinking": True} for t in templates))
        sent = next(c["body"] for c in calls if c["path"] == "/completion")
        self.assertEqual(
            (
                sent["temperature"],
                sent["seed"],
                sent["repeat_penalty"],
                sent["repeat_last_n"],
                sent["n_predict"],
                sent["cache_prompt"],
                sent["return_tokens"],
            ),
            # The pinned server refuses -1: the window is the whole slot context.
            (0, 17, 1.1, 64 + 4096, 64, False, True),
        )
        argv = calls[0]["argv"]
        self.assertEqual(argv[argv.index("--parallel") + 1], "2")
        self.assertEqual(argv[argv.index("-c") + 1], str(2 * (64 + 4096)))
        self.assertEqual(self.counts, {"done": 2})

    def test_the_device_sets_the_layers_of_each_server(self):
        answer = {"kind": "answers", "slots": 1, "cap": 64, "prompts": [{"system": "", "user": "one"}]}
        judge = {"kind": "chat", "requests": [[{"role": "user", "content": "data"}]], "max_tokens": 8}
        for request in (answer, judge):
            argv = self.run_helper(dict(request, device="ROCm0"))[1][0]["argv"]
            for flag, value in (
                ("-ngl", "999"),
                ("-fa", "on"),
                ("--device", "ROCm0"),
                ("--fit", "off"),
                ("-lv", "4"),
            ):
                self.assertEqual(argv[argv.index(flag) + 1], value, flag)
            self.assertNotIn("--log-disable", argv)
            # What the server itself reported, not what was asked for.
            self.assertEqual(
                self.receipt,
                {
                    "protocol": 3,
                    "device": "ROCm0",
                    "layers": [29, 29],
                    "buffers": [["CPU_Mapped", 21267.73], ["ROCm0", 35935.5]],
                },
            )
            argv = self.run_helper(dict(request, device=None))[1][0]["argv"]
            self.assertEqual(argv[argv.index("-ngl") + 1], "0")
            self.assertNotIn("--device", argv)
            self.assertNotIn("-fa", argv)
            self.assertIn("--log-disable", argv)
            self.assertEqual(self.receipt, {"protocol": 3, "device": None, "layers": None, "buffers": []})
        self.run_helper(dict(answer, device="ROCm0", model="/nowhere/cpu.gguf"))
        self.assertEqual(self.receipt["layers"], [0, 29])

    def test_judge_chat_has_no_tools_and_returns_only_content(self):
        messages = [{"role": "system", "content": "rubric"}, {"role": "user", "content": "data"}]
        rows, calls = self.run_helper({"kind": "chat", "requests": [messages], "max_tokens": 128})
        self.assertEqual(rows, ["judge reply"])
        self.assertEqual(calls[0]["body"]["messages"], messages)
        self.assertNotIn("tools", calls[0]["body"])

    def test_judge_slots_share_the_rubric_cache_and_count_the_replies(self):
        chats = [
            [{"role": "system", "content": "rubric"}, {"role": "user", "content": str(i)}] for i in range(3)
        ]
        rows, calls = self.run_helper({"kind": "chat", "slots": 2, "requests": chats, "max_tokens": 128})
        self.assertEqual(rows, ["judge reply"] * 3)
        self.assertEqual(self.counts, {"done": 3})
        self.assertTrue(
            all(
                c["body"]["cache_prompt"] is True
                and c["body"]["max_tokens"] == 128
                and c["body"]["temperature"] == 0
                for c in calls
            )
        )
        argv = calls[0]["argv"]
        # Each slot keeps the whole judge context, and no prompt is copied to more RAM.
        for flag, value in (("-c", "65536"), ("--parallel", "2"), ("--cache-ram", "0")):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_a_failure_does_not_print_the_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "request.json").write_text(
                json.dumps(
                    {
                        "kind": "chat",
                        "format": "gguf",
                        "model": "m",
                        "threads": 1,
                        "server": "/secret-text-that-must-not-print",
                        "requests": [],
                        "max_tokens": 1,
                    }
                )
            )
            done = subprocess.run(
                [sys.executable, "-I", "-B", "-S", runtime.__file__],
                cwd=root,
                capture_output=True,
                env={"BREWERY_OFFLINE_PYTHON_STDLIB": sysconfig.get_path("stdlib")},
                text=True,
            )
        self.assertNotEqual(done.returncode, 0)
        self.assertNotIn("secret-text", done.stdout + done.stderr)


class InstalledRuntimeTests(unittest.TestCase):
    def test_modified_installed_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            venv = root / ".venv"
            site = venv / "lib/python3.12/site-packages"
            info = site / "transformers-5.27.0.dev0.dist-info"
            info.mkdir(parents=True)
            (venv / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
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
            manifest = json.dumps(
                {
                    info.name: sha,
                    "pyvenv.cfg": hashlib.sha256((venv / "pyvenv.cfg").read_bytes()).hexdigest(),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            entry = package / "__init__.py"
            entry.write_bytes(b"fixture = None\n")
            pin = hashlib.sha256(manifest).hexdigest()
            with self.assertRaisesRegex(ValueError, "installed HF runtime RECORD SHA-256 mismatch"):
                runtime.installed_runtime(site, pin)
            entry.write_bytes(entries[entry])
            self.assertEqual(runtime.installed_runtime(site, pin), pin)


class HfGenerationTests(unittest.TestCase):
    def test_checkpoint_beams_and_logits_rules_do_not_override_greedy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "model"
            snapshot.mkdir()
            for name, value in {
                "config.json": {
                    "model_type": "qwen4_moe",
                    "architectures": ["Qwen4MoeForConditionalGeneration"],
                },
                "model.safetensors.index.json": {"weight_map": {"weight": "model-1.safetensors"}},
                "generation_config.json": {
                    "num_beams": 4,
                    "repetition_penalty": 1.6,
                    "bad_words_ids": [[70]],
                    "eos_token_id": 70,
                },
            }.items():
                (snapshot / name).write_text(json.dumps(value))
            (snapshot / "model-1.safetensors").touch()

            class Model:
                @classmethod
                def from_pretrained(cls, path, generation_config=None, **kwargs):
                    model = cls()
                    checkpoint = json.loads((path / "generation_config.json").read_text())
                    model.defaults = vars(generation_config) if generation_config is not None else checkpoint
                    return model, {}

                def eval(self):
                    pass

                def generate(self, *, generation_config=None, **kwargs):
                    settings = (
                        self.defaults
                        | {
                            name: value
                            for name, value in vars(generation_config or SimpleNamespace()).items()
                            if value is not None
                        }
                        | kwargs
                    )
                    compliant = (
                        settings.get("num_beams") == 1
                        and settings.get("do_sample") is False
                        and settings.get("bad_words_ids") is None
                        and settings.get("repetition_penalty") == 1.0
                        and settings.get("eos_token_id") == [248044, 248046]
                        and settings.get("max_new_tokens") == 7
                    )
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
            distribution = SimpleNamespace(
                version="5.27.0.dev0",
                read_text=lambda name: json.dumps(
                    {"url": (root / f"transformers-{runtime.TRANSFORMERS}.tar.gz").as_uri()}
                ),
            )
            request = {
                "format": "hf",
                "kind": "generate",
                "model": str(snapshot),
                "threads": 1,
                "tokenizer": str(root),
                "runtime_records_sha256": "a" * 64,
                "max_tokens": 7,
                "prompt": "hello",
            }
            with (
                chdir(root),
                redirect_stdout(io.StringIO()) as stdout,
                patch.object(sys, "version_info", (3, 12, 13)),
                patch.object(sys, "executable", str(root / ".venv/bin/python")),
                patch.object(sys, "prefix", str(root / ".venv")),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys, "pycache_prefix", None),
                patch.dict(
                    os.environ,
                    {
                        "BREWERY_OFFLINE_PYTHON_STDLIB": str(Path(os.__file__).parent),
                        "BREWERY_VERIFIED_HF_PACKAGES": str(root / "packages"),
                        "BREWERY_VERIFIED_HF_ARCHIVE": str(
                            root / f"transformers-{runtime.TRANSFORMERS}.tar.gz"
                        ),
                    },
                ),
                patch.dict(
                    sys.modules,
                    {
                        "torch": torch,
                        "transformers": transformers,
                        tokenizer_module.__name__: tokenizer_module,
                    },
                ),
                patch.object(runtime, "verify"),
                patch.object(importlib.metadata, "distribution", return_value=distribution),
                patch.object(importlib.metadata, "version", return_value="0.14.0"),
            ):
                Path("request.json").write_text(json.dumps(request))
                runtime.main()
            receipt = json.loads(stdout.getvalue())
            self.assertEqual(receipt["text"], "greedy")
            self.assertEqual(
                receipt["generation_config"],
                {
                    "do_sample": False,
                    "num_beams": 1,
                    "max_new_tokens": 7,
                    "eos_token_id": [248044, 248046],
                    "pad_token_id": 248044,
                    "repetition_penalty": 1.0,
                    "bad_words_ids": None,
                },
            )


if __name__ == "__main__":
    unittest.main()
