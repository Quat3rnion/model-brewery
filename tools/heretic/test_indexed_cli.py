"""Exercise indexed Heretic inputs through the offline CPU smoke command."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import struct
import tempfile
import time
import unittest
from urllib.request import ProxyHandler, Request, build_opener


RUNTIME = os.environ.get("BREWERY_TEST_HERETIC_RUNTIME")
CONTROLLER_BIN = os.environ.get("BREWERY_TEST_HERETIC_BINS")
RUNNER = Path(__file__).with_name("run.py")
INDEX = "model.safetensors.index.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_pin(path):
    description = "".join(
        f"{item.name}\0{item.stat().st_size}\0{digest(item)}\n" for item in sorted(path.iterdir())
    )
    return hashlib.sha256(description.encode()).hexdigest()


@unittest.skipUnless(RUNTIME, "set BREWERY_TEST_HERETIC_RUNTIME to a private installed runtime")
class IndexedRunnerTest(unittest.TestCase):
    def setUp(self):
        self.runtime = Path(RUNTIME)
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.runtime / "tmp")))
        self.source = self.work / "source"
        self.source.mkdir()
        self.output = self.work / "output"
        self.output.mkdir()

    def pinned_prompts(self, text):
        content = (text + "\n").encode()
        pin = hashlib.sha256(content).hexdigest()
        path = self.runtime / "prompts" / f"{pin}.txt"
        if not path.exists():
            path.write_bytes(content)
            self.addCleanup(path.unlink, missing_ok=True)
        return {"dataset": "fixture", "brewery_sha256": pin}

    def invoke(self, pin, profile="indexed-fixture"):
        request = self.work / "request.json"
        request.write_text(
            json.dumps(
                {
                    "kind": "heretic",
                    "base_sha256": pin,
                    "base_hf_commit": None,
                    "manifest": None,
                    "invocation": {"profile": profile, "seed": 0, "trial_index": 0, "trials": 1},
                }
            )
        )
        return subprocess.run(
            [
                self.runtime / "venv/bin/python",
                "-IB",
                RUNNER,
                "cpu-smoke",
                self.runtime,
                self.output,
                self.source,
                request,
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )

    def test_wrong_tree_pin_fails_before_execution(self):
        index = {"weight_map": {}}
        for number in [1, 2]:
            name = f"test.weight.{number}"
            shard = f"model-{number:05d}-of-00002.safetensors"
            header = json.dumps({name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            (self.source / shard).write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
            index["weight_map"][name] = shard
        (self.source / INDEX).write_text(json.dumps(index))
        actual = subprocess.check_output(
            [self.runtime / "venv/bin/python", "-IB", RUNNER, "tree-pin", self.source],
            text=True,
        ).strip()
        self.assertEqual(actual, tree_pin(self.source))
        process = self.invoke("0" * 64)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("HF tree SHA-256 mismatch", process.stderr)
        self.assertFalse((self.output / "heretic.log").exists())

    def test_unreviewed_qwen4_tokenizer_fails_even_with_a_matching_tree_pin(self):
        from safetensors.torch import save_file
        import tomli_w
        import torch

        shard = self.source / "model-00001-of-00001.safetensors"
        save_file({"test.weight": torch.ones(1)}, shard)
        (self.source / INDEX).write_text(json.dumps({"weight_map": {"test.weight": shard.name}}))
        (self.source / "config.json").write_text('{"model_type":"qwen4_moe"}')
        (self.source / "encoding_qwen4.py").write_text("raise RuntimeError('not reviewed')\n")
        profile = f"indexed-{self.work.name}"
        config = self.runtime / "configs" / f"{profile}.toml"
        self.addCleanup(config.unlink, missing_ok=True)
        config.write_text(tomli_w.dumps({"batch_size": 1}))
        process = self.invoke(tree_pin(self.source), profile)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("unreviewed Qwen4 tokenizer file: encoding_qwen4.py", process.stderr)
        self.assertFalse((self.output / "heretic.log").exists())

    def make_qwen4(self):
        from safetensors.torch import save_file
        from tokenizers import Tokenizer, models, pre_tokenizers
        import torch
        from transformers import PreTrainedTokenizerFast, Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

        torch.manual_seed(42)
        config = Qwen4MoeConfig(
            text_config=dict(
                vocab_size=64,
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                max_position_embeddings=64,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                moe_intermediate_size=16,
                shared_expert_intermediate_size=16,
                num_experts_per_tok=2,
                num_experts=4,
                layer_types=["linear_attention", "indexed_attention"],
                hc_count=2,
                hc_lowrank=8,
                indexer_n_heads=2,
                indexer_head_dim=16,
                indexer_budget=8,
                indexer_compress_ratio=2,
                ple_layer_ids=[1],
                eos_token_id=1,
                ngram_vocab_size_base=32,
                heads_per_ngram=2,
                split_ngram_parts=1,
                make_ngram_vocab_size_divisible_by=4,
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=2,
                out_hidden_size=32,
                num_position_embeddings=16,
            ),
        )
        model = Qwen4MoeForConditionalGeneration(config).bfloat16()
        model.config.save_pretrained(self.source)
        model.generation_config.save_pretrained(self.source)
        source = {name: t.contiguous() for name, t in model.state_dict().items()}
        source["mtp.layers.0.fixture.weight"] = torch.ones(1, 1, dtype=torch.bfloat16)
        weight_map = {}
        for number in [1, 2]:
            shard = f"model-{number:05d}-of-00002.safetensors"
            weights = dict(list(source.items())[number - 1 :: 2])
            save_file(weights, self.source / shard, metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(weights, shard))
        total = sum(t.numel() * t.element_size() for t in source.values())
        (self.source / INDEX).write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
        )
        vocabulary = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "red": 3, "blue": 4, "green": 5}
        backend = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="<unk>",
            eos_token="<eos>",
            pad_token="<pad>",
        )
        tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        tokenizer.save_pretrained(self.source)
        import tomli_w

        self.profile = f"indexed-{self.work.name}"
        profile = self.runtime / f"configs/{self.profile}.toml"
        self.addCleanup(profile.unlink, missing_ok=True)
        profile.write_text(
            tomli_w.dumps(
                {
                    "batch_size": 1,
                    "system_prompt": "",
                    "max_response_length": 2,
                    "modifiers": [{"plugin": "heretic.modifiers.abliteration.Abliteration"}],
                    "scorers": [
                        {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"}
                    ],
                    "modifier": {
                        "Abliteration": {
                            "row_normalization": "none",
                            "orthogonalize_direction": False,
                            "good_prompts": self.pinned_prompts("red red"),
                            "bad_prompts": self.pinned_prompts("blue blue"),
                        }
                    },
                    "scorer": {"KLDivergence": {"prompts": self.pinned_prompts("green red")}},
                }
            )
        )
        return source

    def test_two_shard_qwen4_modifies_every_routed_and_shared_expert(self):
        from safetensors.torch import load_file
        import torch

        source = self.make_qwen4()
        pin = tree_pin(self.source)
        process = self.invoke(pin, self.profile)
        log = self.output / "heretic.log"
        self.assertEqual(process.returncode, 0, process.stderr + (log.read_text() if log.exists() else ""))
        journal = json.loads((self.output / "journal.json").read_bytes())
        export = self.output / "export"
        self.assertEqual(journal["base_sha256"], pin)
        self.assertEqual(journal["export_sha256"], tree_pin(export))
        self.assertEqual(tree_pin(self.source), pin)
        child = {}
        for shard in export.glob("*.safetensors"):
            child.update(load_file(shard))
        writers = [
            name
            for name in source
            if name.endswith(("mlp.experts.down_proj", "mlp.shared_expert.down_proj.weight"))
        ]
        self.assertEqual(len(writers), 4)
        for name in writers:
            changed = child[name].ne(source[name])
            self.assertTrue(changed.flatten(-2).any(dim=-1).all(), name)
        for name in source:
            if name.endswith(("mlp.experts.gate_up_proj", "mlp.gate.weight")):
                self.assertTrue(torch.equal(source[name], child[name]), name)

    @unittest.skipUnless(CONTROLLER_BIN, "set BREWERY_TEST_HERETIC_BINS to isolated build output")
    def test_isolated_controller_imports_indexed_child(self):
        self.make_qwen4()
        bin_dir = Path(CONTROLLER_BIN).resolve()
        sockets = self.work / "controller.log"
        # Exercise controller dispatch, worker checks and real Heretic on CPU.
        # This fixture adapter substitutes the engine's GPU launch only.
        adapter = self.work / "cpu-heretic-engine"
        adapter.write_text(
            f"#!{self.runtime / 'venv/bin/python'}\n"
            "import json, os, secrets, subprocess, sys\n"
            "from pathlib import Path\n"
            "job = json.load(sys.stdin)\n"
            "base = job['inputs'][0]\n"
            "request = Path.cwd() / 'test-request.json'\n"
            "request.write_text(json.dumps(job['options']))\n"
            "runtime = Path(os.environ['BREWERY_HERETIC_RUNTIME'])\n"
            "root = runtime/'runs'/('brewery-' + secrets.token_hex(3))\n"
            "root.mkdir(mode=0o700)\n"
            "subprocess.run([sys.executable, '-IB', runtime/'run.py', 'cpu-smoke', runtime, root,\n"
            "                base['path'], request], stdout=sys.stderr, check=True)\n"
            "journal = json.loads((root/'journal.json').read_bytes())\n"
            "print(json.dumps(dict(kind=job['kind'], run_directory=str(root),\n"
            "                     export_sha256=journal['export_sha256'], journal=journal)))\n"
        )
        helper = self.work / "helper"
        helper.write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' "
            + shlex.quote(
                json.dumps(
                    {
                        "schema": "brewery.weight-runtime.v1",
                        "jobs": ["weight_inspect", "weight_propose", "weight_apply"],
                        "formats": ["gguf", "hf", "safetensors"],
                        "visual": False,
                        "packed": False,
                    }
                )
            )
            + "\n"
        )
        admission = self.work / "fixture-admission"
        admission.write_text('#!/bin/sh\n[ "$1" = --wait ] && [ "$2" = -- ] || exit 1\nshift 2\nexec "$@"\n')
        for path in (adapter, helper, admission):
            path.chmod(0o700)
        config = self.work / "worker.json"
        config.write_text(
            json.dumps(
                {
                    "root": str(self.work / "worker"),
                    "engine": str(adapter),
                    "source_roots": [str(self.source)],
                    "admission": str(admission),
                    "disk_reserve_bytes": 0,
                    "engine_env": {
                        "BREWERY_HERETIC_RUNTIME": str(self.runtime),
                        "BREWERY_ALLOW_GPU_LOAD": "1",
                    },
                }
            )
        )
        dispatch = self.work / "dispatch.json"
        dispatch.write_text(
            json.dumps(
                {
                    "hosts": {
                        "fixture": {
                            "local": True,
                            "worker": str(bin_dir / "brewery-worker"),
                            "config": str(config),
                        }
                    }
                }
            )
        )
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.work),
            "TMPDIR": str(self.work),
            "BREWERY_LISTEN": "127.0.0.1:0",
            "BREWERY_DATA": str(self.work / "state"),
            "BREWERY_DISPATCH": str(bin_dir / "brewery-dispatch"),
            "BREWERY_DISPATCH_CONFIG": str(dispatch),
            "BREWERY_POLL_MS": "50",
            "BREWERY_LOCAL_EDIT_DISPATCH": str(bin_dir / "brewery-dispatch"),
            "BREWERY_LOCAL_EDIT_WORKER": str(bin_dir / "brewery-worker"),
            "BREWERY_LOCAL_EDIT_ENGINE": str(adapter),
            "BREWERY_LOCAL_EDIT_HELPER": str(helper),
        }
        with sockets.open("wb") as log:
            server = subprocess.Popen([bin_dir / "brewery"], env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 10
            while not (match := re.search(r"listening on (http://127\.0\.0\.1:(\d+))", sockets.read_text())):
                self.assertTrue(server.poll() is None and time.monotonic() < deadline, sockets.read_text())
                time.sleep(0.05)
            self.assertNotIn(int(match[2]), [3000, 4095, 4141])
            http = build_opener(ProxyHandler({}))

            session = {}

            def post(path, body=None, *, status=200):
                payload = json.dumps(body).encode() if body is not None else None
                headers = {
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                }
                if path == "/mcp":
                    headers.update(session)
                with http.open(Request(match[1] + path, payload, headers), timeout=15) as result:
                    self.assertEqual(result.status, status)
                    if session_id := result.headers.get("Mcp-Session-Id"):
                        session["Mcp-Session-Id"] = session_id
                    if status == 202:
                        return None
                    return json.load(result)

            post(
                "/api/admin/actions",
                {"action": "set_weight_editor", "worker": "fixture", "revision": 0, "enabled": True},
            )
            parent = post(
                "/api/models", {"host": "fixture", "kind": "hf", "path": str(self.source)}, status=201
            )
            initialization = post(
                "/mcp",
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "indexed-heretic-fixture", "version": "1"},
                    },
                },
            )
            self.assertIn("result", initialization)
            pin = tree_pin(self.source)
            for number in range(2):
                response = post(
                    "/mcp",
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "run_heretic",
                            "arguments": {
                                "parent_id": parent["id"],
                                "base_sha256": pin,
                                "profile": self.profile,
                                "trials": 1,
                                "trial_index": 0,
                                "seed": 0,
                                "idempotency_key": f"indexed-heretic-{number}",
                            },
                        },
                    },
                )
                self.assertIn("result", response)
                rpc = response["result"]
                self.assertFalse(rpc.get("isError"), rpc)
                job_id = rpc["structuredContent"]["id"]
                deadline = time.monotonic() + 300
                while (job := post(f"/api/jobs/{job_id}"))["state"] in ("queued", "running"):
                    self.assertLess(time.monotonic(), deadline, job)
                    time.sleep(0.25)
                self.assertEqual(job["state"], "succeeded", job)
                child = post(f"/api/scratch/{job['result']['scratch_id']}")
                self.assertEqual(child["provenance"]["parent_id"], parent["id"])
                self.assertEqual(child["provenance"]["parent_sha256"], pin)
                self.assertGreaterEqual(child["delta"]["changed_tensors"], 4)
                self.assertEqual(child["state"], "scratch")
                from safetensors.torch import load_file

                tree = self.work / "state/scratch" / child["id"] / "brewery-private-hf-scratch"
                index = json.loads((tree / INDEX).read_bytes())["weight_map"]
                name = "mtp.layers.0.fixture.weight"
                self.assertEqual(load_file(tree / index[name])[name].item(), 1.0)
                parent, pin = child, child["sha256"]
                print(f"isolated {match[1]} job {job_id}: {pin}", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
