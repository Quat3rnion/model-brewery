"""Offline adapter contract tests; the tiny fixtures use real safetensors bytes."""

import json
import math
import os
from pathlib import Path
import runpy
import struct
import subprocess
import tempfile
import time
import unittest


CLI = Path(__file__).resolve().parents[1] / "tools/gguf-export-hf"


def shard(path, tensors):
    header = {}
    offset = 0
    for name, shape, size, *dtype in tensors:
        header[name] = {
            "dtype": dtype[0] if dtype else "BF16",
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(raw)) + raw)
        start = file.tell()
        file.truncate(start + offset)
        constants = {
            "layer_multipliers": (13, 17, 19),
            "ngram_heads_offsets": (0, 2, 4, 6),
            "ngram_heads_vocab_sizes": (2, 2, 2, 2),
        }
        for name, entry in header.items():
            if entry["dtype"] == "I64" and (values := constants.get(name.rsplit(".", 1)[-1])):
                file.seek(start + entry["data_offsets"][0])
                n = entry["shape"][0]
                file.write(struct.pack(f"<{n}q", *values[:n]))


def fixture(root, arch, tensors, *, sharded=False, **config):
    (root / "config.json").write_text(json.dumps({"architectures": [arch], **config}))
    if not sharded:
        shard(root / "model.safetensors", tensors)
        return
    parts = {
        "model-00001-of-00002.safetensors": tensors[::2],
        "model-00002-of-00002.safetensors": tensors[1::2],
    }
    for name, entries in parts.items():
        shard(root / name, entries)
    index = {entry[0]: name for name, entries in parts.items() for entry in entries}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def flash_next(*, quantizable=False):
    text = dict(
        model_type="qwen4_exp_text",
        hidden_size=8,
        vocab_size=16,
        hc_count=2,
        hc_lowrank=3,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        layer_types=["linear_attention", "full_attention"],
        num_experts=3,
        moe_intermediate_size=4,
        shared_expert_intermediate_size=5,
        indexer_n_heads=2,
        indexer_head_dim=2,
        indexer_kv_heads=1,
        indexer_budget=4,
        indexer_compress_ratio=2,
        num_experts_per_tok=2,
        linear_num_key_heads=2,
        linear_key_head_dim=2,
        linear_num_value_heads=4,
        linear_value_head_dim=2,
        linear_conv_kernel_dim=3,
        mtp_num_hidden_layers=1,
        mtp={"num_hidden_layers": 1, "layer_types": ["full_attention"]},
        eos_token_id=1,
        ple_layer_ids=[1],
        ngram_size=3,
        heads_per_ngram=2,
        ple_embed_dim=8,
        ple_conv_kernel_size=3,
        split_ngram_parts=2,
    )
    vision = dict(
        depth=1,
        hidden_size=4,
        num_heads=2,
        out_hidden_size=8,
        intermediate_size=6,
        patch_size=2,
        temporal_patch_size=2,
        in_channels=3,
        spatial_merge_size=2,
        num_position_embeddings=4,
        deepstack_visual_indexes=[],
    )
    if quantizable:
        text.update(
            hidden_size=256,
            hc_lowrank=256,
            head_dim=128,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=256,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            ple_embed_dim=256,
            heads_per_ngram=1,
            indexer_head_dim=64,
        )
        vision["out_hidden_size"] = 256
    h = text["hidden_size"]
    rank, head, ffn, shared = (
        text[k]
        for k in ("hc_lowrank", "head_dim", "moe_intermediate_size", "shared_expert_intermediate_size")
    )
    kd, vd, ple_width = (text[k] for k in ("linear_key_head_dim", "linear_value_head_dim", "ple_embed_dim"))
    indexer_dim = text["indexer_head_dim"]
    qkv = 4 * kd + 4 * vd
    lm = "model.language_model."
    mixer = "hyper_connection_mixer."
    mix = {
        "hc_norm.weight": [2 * h],
        "input_mix_weight_down.weight": [rank, 2 * h],
        "input_mix_weight_up.weight": [2 * h, rank],
    }
    shapes = {
        lm + "embed_tokens.weight": [16, h],
        "lm_head.weight": [16, h],
        "mtp.fc_embedding.weight": [h, h],
        "mtp.fc_hidden.weight": [h, h],
        "mtp.pre_fc_norm_embedding.weight": [h],
        "mtp.pre_fc_norm_hidden.weight": [2 * h],
    }
    for prefix in (lm, "mtp."):
        shapes.update({prefix + mixer + k: v for k, v in mix.items()})
    for layer in (lm + "layers.0.", lm + "layers.1.", "mtp.layers.0."):
        for hc in ("attn_hyper_connection.", "mlp_hyper_connection."):
            shapes.update({layer + hc + k: v for k, v in mix.items()})
            shapes[layer + hc + "block_inject_weight.weight"] = [2, 2 * h]
        for key, dims in {
            "experts.gate_up_proj": [3, 2 * ffn, h],
            "experts.down_proj": [3, h, ffn],
            "gate.weight": [3, h],
            "shared_expert_gate.weight": [1, h],
            "shared_expert.gate_proj.weight": [shared, h],
            "shared_expert.up_proj.weight": [shared, h],
            "shared_expert.down_proj.weight": [h, shared],
        }.items():
            shapes[layer + "mlp." + key] = dims
        if layer == lm + "layers.0.":
            prefix = layer + "linear_attn."
            attn = {
                "A_log": [4],
                "dt_bias": [4],
                "conv1d.weight": [qkv, 1, 3],
                "in_proj_a.weight": [4, h],
                "in_proj_b.weight": [4, h],
                "in_proj_z.weight": [4 * vd, h],
                "in_proj_qkv.weight": [qkv, h],
                "norm.weight": [vd],
                "out_proj.weight": [h, 4 * vd],
            }
        else:
            prefix = layer + "self_attn."
            attn = {
                "q_proj.weight": [4 * head, h],
                "k_proj.weight": [head, h],
                "v_proj.weight": [head, h],
                "o_proj.weight": [h, 2 * head],
                "q_norm.weight": [head],
                "k_norm.weight": [head],
                "indexer.index_qk_proj.weight": [3 * indexer_dim, h],
                "indexer.q_layernorm.weight": [indexer_dim],
                "indexer.k_layernorm.weight": [indexer_dim],
            }
        shapes.update({prefix + k: v for k, v in attn.items()})
    ple = lm + "layers.0.ple."
    for key, dims in {
        "key_proj.weight": [2 * h, ple_width],
        "value_proj.weight": [h, ple_width],
        "norm_key.weight": [2 * h],
        "norm_query.weight": [2 * h],
        "norm_conv.weight": [2 * h],
        "conv1d.weight": [2 * h, 1, 3],
        "ple_embedding.ngram_embedding.shard_1.weight": [3, ple_width // (2 * text["heads_per_ngram"])],
        "ple_embedding.ngram_embedding.shard_0.weight": [5, ple_width // (2 * text["heads_per_ngram"])],
    }.items():
        shapes[ple + key] = dims
    vis = "model.visual."
    shapes[vis + "pos_embed.weight"] = [4, 4]
    shapes[vis + "patch_embed.proj.weight"] = [4, 3, 2, 2, 2]
    shapes[vis + "patch_embed.proj.bias"] = [4]
    for key, dims in {
        "blocks.0.norm1": [4],
        "blocks.0.norm2": [4],
        "blocks.0.attn.proj": [4, 4],
        "blocks.0.attn.qkv": [12, 4],
        "blocks.0.mlp.linear_fc1": [6, 4],
        "blocks.0.mlp.linear_fc2": [4, 6],
        "merger.norm": [4],
        "merger.linear_fc1": [16, 16],
        "merger.linear_fc2": [h, 16],
    }.items():
        shapes[vis + key + ".weight"] = dims
        shapes[vis + key + ".bias"] = dims[:1]
    tensors = [(k, v, 2 * math.prod(v)) for k, v in shapes.items()]
    tensors += [
        (ple + "ple_embedding." + k, [n], 8 * n, "I64")
        for k, n in (
            ("layer_multipliers", 3),
            ("ngram_heads_offsets", 2 * text["heads_per_ngram"]),
            ("ngram_heads_vocab_sizes", 2 * text["heads_per_ngram"]),
        )
    ]
    return tensors, dict(model_type="qwen4_exp", text_config=text, vision_config=vision, image_token_id=2)


class HfGguf(unittest.TestCase):
    def test_standalone_config_must_be_regular_before_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "other"
            outside.write_bytes(b"not JSON")
            config = root / "config.json"
            config.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "regular file"):
                runpy.run_path(str(CLI))["inventory"](root, {"config.json": config})

    @unittest.skipUnless(
        os.getenv("BREWERY_QWEN4_FIXTURE_TOKENIZER") and os.getenv("BREWERY_QWEN4_TEST_BINS"),
        "requires the Qwen4 compatibility tokenizer and pinned CPU tools",
    )
    def test_qwen4_two_shard_exports_real_text_and_projector(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "snapshot"
            source.mkdir()
            tensors, config = flash_next(quantizable=True)
            config.update(model_type="qwen4_moe", image_token_id=248056)
            config["text_config"].update(
                model_type="qwen4_moe_text",
                vocab_size=248320,
                max_position_embeddings=2048,
                rms_norm_eps=1e-6,
                rope_parameters={
                    "rope_theta": 10000,
                    "mrope_interleaved": True,
                    "mrope_section": [6, 5, 5],
                    "rope_type": "default",
                    "partial_rotary_factor": 0.25,
                },
            )
            tensors = [
                (name, [248320, 256], 248320 * 512)
                if name.endswith("embed_tokens.weight") or name == "lm_head.weight"
                else entry
                for entry in tensors
                for name in entry[:1]
            ]
            fixture(source, "Qwen4MoeForConditionalGeneration", tensors, sharded=True, **config)
            (source / "preprocessor_config.json").write_text(
                '{"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}'
            )
            shutil.copytree(os.environ["BREWERY_QWEN4_FIXTURE_TOKENIZER"], source / "tokenizer-compat")
            for role, arch, tensor in (
                ("text", "qwen4exp", "blk.2.nextn.eh_proj.weight"),
                ("mmproj", "clip", "mm.2.weight"),
            ):
                dest = root / role
                result = subprocess.run(
                    [
                        CLI,
                        "export",
                        "--source",
                        source,
                        "--output",
                        dest,
                        "--gguf-component",
                        role,
                        "--source-tree-sha256",
                        "1" * 64,
                    ],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode()[-4000:])
                receipt = json.loads(result.stdout)
                self.assertEqual(receipt["gguf_architecture"], arch)
                self.assertIn(tensor, receipt["gguf_inventory"])
                with (dest / "model.gguf").open("rb") as file:
                    raw = file.read(32 << 20)
                self.assertEqual(raw[:4], b"GGUF")
                self.assertIn(b"brewery.source_tree_sha256", raw)
                self.assertIn(b"1" * 64, raw)

            from local_sm120 import controller, request, save

            bins = Path(os.environ["BREWERY_QWEN4_TEST_BINS"])
            (root / "bin").symlink_to(bins)
            (root / "worker").mkdir(mode=0o700)
            env = {
                k: v
                for k, v in os.environ.items()
                if k
                in (
                    "BREWERY_QWEN4_LLAMA_CPP",
                    "BREWERY_QWEN4_PYTHON",
                    "BREWERY_QWEN4_PYTHON_BASE",
                    "BREWERY_QWEN4_PYTHON_SHA256",
                    "BREWERY_QWEN4_QUANTIZER",
                    "BREWERY_QWEN4_QUANTIZER_SHA256",
                )
            }
            env.update(
                BREWERY_GGUF_HF_EXPORTER=str(CLI),
                BREWERY_CPU_THREADS="2",
                BREWERY_GGUF_QUANTIZER=env["BREWERY_QWEN4_QUANTIZER"],
            )
            matrix_tool = os.getenv("BREWERY_QWEN4_IMATRIX")
            quality_keys = ("BREWERY_GGUF_PERPLEXITY", "BREWERY_GGUF_PERPLEXITY_SHA256")
            runtime_gate = all(os.getenv(key) for key in quality_keys)
            if runtime_gate:
                import hashlib
                from test_gguf_quality_runtime import system_libraries

                env.update({key: os.environ[key] for key in quality_keys})
                corpus = root / "short-corpus.txt"
                corpus.write_bytes(b"This corpus is too short for the runtime sample.\n")
                env.update(
                    BREWERY_GGUF_QUALITY_CORPUS=str(corpus),
                    BREWERY_GGUF_QUALITY_CORPUS_SHA256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
                    BREWERY_OFFLINE_SYSTEM_LIBRARIES=system_libraries(env["BREWERY_GGUF_PERPLEXITY"]),
                )
            if matrix_tool:
                env.update(
                    BREWERY_QWEN4_IMATRIX=matrix_tool,
                    BREWERY_QWEN4_IMATRIX_SHA256=os.environ["BREWERY_QWEN4_IMATRIX_SHA256"],
                )
            save(
                root / "worker.json",
                {
                    "root": str(root / "worker"),
                    "source_roots": [str(source), str(root / "text")],
                    "engine": str(bins / "brewery-engine"),
                    "engine_env": env,
                },
            )
            save(
                root / "dispatch.json",
                {
                    "hosts": {
                        "fixture": {
                            "local": True,
                            "worker": str(bins / "brewery-worker"),
                            "config": str(root / "worker.json"),
                            "capabilities": {
                                "inspect": True,
                                "plan": True,
                                "convert": True,
                                "verify": True,
                                "gguf_output": True,
                                "gguf_hf_output": True,
                                "imatrix": bool(matrix_tool),
                                "gguf_quality": runtime_gate,
                            },
                        }
                    }
                },
            )
            with controller(root, 0) as url:
                model, _ = request(url, "models", {"kind": "hf", "host": "fixture", "path": str(source)})
                presets = ("BF16",) if runtime_gate else ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")
                for component, preset in [("text", p) for p in presets] + [("mmproj", "BF16")]:
                    flow, _ = request(
                        url,
                        "conversions",
                        {
                            "format": "gguf",
                            "input_ids": [model["id"]],
                            "options": {"preset": preset, "component": component},
                        },
                    )
                    until = time.monotonic() + 150
                    while flow["state"] == "running" and time.monotonic() < until:
                        time.sleep(0.25)
                        flow, _ = request(url, "conversions/" + flow["id"])
                    log = root / "worker/jobs" / flow["job_ids"][flow["stage"]] / "engine-stderr.log"
                    steps = {"inspect", "plan", "convert", "verify"}
                    if runtime_gate and component == "text":
                        # A structure pass cannot publish an output when the
                        # runtime cannot measure the required sample.
                        steps.add("runtime")
                        self.assertEqual(flow["state"], "failed", flow)
                        self.assertEqual(flow["quality_status"], "failed")
                        self.assertNotIn("artifact_model_id", flow)
                    else:
                        self.assertEqual(
                            flow["state"], "succeeded", (flow, log.read_text() if log.is_file() else None)
                        )
                        self.assertEqual(flow["quality_status"], "not_checked")
                    self.assertEqual(set(flow["job_ids"]), steps)
                    detail, _ = request(url, "jobs/" + flow["job_ids"]["verify"])
                    self.assertEqual(
                        detail["result"]["report"]["architecture"],
                        "qwen4exp" if component == "text" else "clip",
                    )
                    self.assertEqual(detail["result"]["file_verification"]["status"], "passed")
                    types = {
                        row["name"]: row["current_type"] for row in detail["result"]["report"]["gguf_tensors"]
                    }
                    if component == "text":
                        self.assertEqual(
                            types["per_layer_token_embd.weight"], "BF16" if preset == "BF16" else "Q8_0"
                        )
                        self.assertIn(preset.removesuffix("_M"), types.values())
                    else:
                        self.assertEqual(types["v.patch_embd.weight"], "F32")
                if matrix_tool and not runtime_gate:
                    import hashlib

                    with (root / "text/model.gguf").open("rb") as file:
                        fp_sha = hashlib.file_digest(file, "sha256").hexdigest()
                    (root / "text/calibration.txt").write_text(
                        "A small calibration fixture repeats these words. " * 80
                    )
                    txt_sha = hashlib.sha256((root / "text/calibration.txt").read_bytes()).hexdigest()
                    model, _ = request(
                        url,
                        "models",
                        {"kind": "gguf", "host": "fixture", "path": str(root / "text/model.gguf")},
                    )
                    corpus, _ = request(
                        url,
                        "models",
                        {
                            "kind": "imatrix-calibration",
                            "host": "fixture",
                            "path": str(root / "text/calibration.txt"),
                        },
                    )
                    created, _ = request(
                        url,
                        "jobs",
                        {
                            "kind": "imatrix",
                            "input_ids": [model["id"], corpus["id"]],
                            "options": {
                                "source_sha256": fp_sha,
                                "calibration_sha256": txt_sha,
                                "ctx": 64,
                                "chunks": 2,
                                "threads": 2,
                            },
                        },
                    )
                    until = time.monotonic() + 150
                    while created["state"] in ("queued", "running") and time.monotonic() < until:
                        time.sleep(0.25)
                        created, _ = request(url, "jobs/" + created["id"])
                    log = root / "worker/jobs" / created["id"] / "engine-stderr.log"
                    self.assertEqual(
                        created["state"], "succeeded", (created, log.read_text() if log.is_file() else None)
                    )
                    prov = created["result"]["provenance"]
                    self.assertEqual(
                        (prov["source_sha256"], prov["calibration_sha256"], prov["ctx"], prov["chunks"]),
                        (fp_sha, txt_sha, 64, 2),
                    )
                    for preset in ("IQ3_XXS", "Q2_0", "Q5_1"):
                        with self.subTest(preset=preset):
                            flow, _ = request(
                                url,
                                "conversions",
                                {
                                    "format": "gguf",
                                    "input_ids": [model["id"], created["result"]["library_model_id"]],
                                    "options": {"preset": preset},
                                },
                            )
                            until = time.monotonic() + 150
                            while flow["state"] == "running" and time.monotonic() < until:
                                time.sleep(0.25)
                                flow, _ = request(url, "conversions/" + flow["id"])
                            job_id = flow["job_ids"][flow["stage"]]
                            log = root / "worker/jobs" / job_id / "engine-stderr.log"
                            self.assertEqual(
                                flow["state"], "succeeded", (flow, log.read_text() if log.is_file() else None)
                            )
                            verified, _ = request(url, "jobs/" + job_id)
                            types = {
                                row["name"]: row["current_type"]
                                for row in verified["result"]["report"]["gguf_tensors"]
                            }
                            if preset == "IQ3_XXS":
                                self.assertEqual(types["output_hc_down.weight"], "BF16")
                                self.assertEqual(types["output_hc_up.weight"], "BF16")
                                self.assertEqual(types["blk.2.nextn.eh_proj.weight"], "BF16")
                                self.assertEqual(types["blk.2.nextn.hc_head_down.weight"], "BF16")
                                self.assertEqual(types["blk.2.nextn.hc_head_up.weight"], "BF16")
                                self.assertIn("IQ3_XXS", types.values())
                            if preset == "Q2_0":
                                self.assertEqual(types["per_layer_token_embd.weight"], "Q8_0")
                                self.assertIn("Q2_0", types.values())

            # Exercise the editor worker's public CLI. It may open the private
            # revision only from its producer and matching tree SHA-256.
            import hashlib

            worker = root / "editor"
            worker.mkdir(mode=0o700)
            config_path = root / "editor.json"
            save(
                config_path,
                {
                    "root": str(worker),
                    "source_roots": [str(source)],
                    "engine": str(bins / "brewery-engine"),
                    "engine_env": env,
                    "weight_editor_host": "fixture",
                },
            )
            dispatch = root / "editor-dispatch.json"
            save(
                dispatch,
                {
                    "hosts": {
                        "fixture": {
                            "local": True,
                            "worker": str(bins / "brewery-worker"),
                            "config": str(config_path),
                        }
                    }
                },
            )

            def dispatch_cli(action, ident, payload=None):
                out = subprocess.run(
                    [bins / "brewery-dispatch", action, "fixture", ident],
                    input=json.dumps(payload) if payload else None,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "BREWERY_DISPATCH_CONFIG": str(dispatch)},
                )
                self.assertEqual(out.returncode, 0, out.stderr)
                return json.loads(out.stdout)

            def job(ident, options, inputs, kind):
                result = dispatch_cli("start", ident, {"kind": kind, "options": options, "inputs": inputs})
                until = time.monotonic() + 150
                while result["state"] in ("queued", "running") and time.monotonic() < until:
                    time.sleep(0.2)
                    result = dispatch_cli("status", ident)
                log = worker / "jobs" / ident / "engine-stderr.log"
                self.assertEqual(
                    result["state"], "succeeded", (result, log.read_text() if log.is_file() else None)
                )
                return result["result"]

            digest = hashlib.sha256()
            for p in sorted(p for p in source.rglob("*") if p.is_file()):
                with p.open("rb") as file:
                    sha = hashlib.file_digest(file, "sha256").hexdigest()
                digest.update(f"{p.relative_to(source)}\0{p.stat().st_size}\0{sha}\n".encode())
            pin = digest.hexdigest()
            original = {"kind": "hf", "host": "fixture", "path": str(source), "id": "library-input"}
            child = job("fixture-child", {"parent_sha256": pin}, [original], "scratch_indexed_hf")
            self.assertEqual(child["report"]["revision_sha256"], pin)
            scratch = {**original, "id": "fixture-child", "indexed_scratch_gguf_source": pin}
            opts = {"output_format": "gguf", "gguf_type": "BF16", "component": "mmproj"}
            exported = job("fixture-convert", opts, [scratch], "convert")
            output = {
                "kind": "gguf",
                "host": "fixture",
                "path": exported["artifact"]["path"],
                "id": "projector",
            }
            verified = job("fixture-verify", opts, [scratch, output], "verify")
            self.assertEqual(verified["inputs"][0]["id"], "fixture-child")
            self.assertEqual(verified["inputs"][0]["sha256"], pin)
            self.assertEqual(verified["file_verification"]["status"], "passed")
            self.assertEqual(verified["report"]["architecture"], "clip")

    def test_indexed_qwen4_moe_plans_text_and_mmproj_without_loading_source_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            tensors, config = flash_next()
            config["model_type"] = "qwen4_moe"
            config["text_config"]["model_type"] = "qwen4_moe_text"
            fixture(source, "Qwen4MoeForConditionalGeneration", tensors, sharded=True, **config)
            compat = source / "tokenizer-compat"
            compat.mkdir()
            (compat / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"x":0}}}')
            (compat / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}')
            (source / "tokenizer_config.json").write_text(
                '{"auto_map":{"AutoTokenizer":"untrusted.Tokenizer"}}'
            )
            (source / "untrusted.py").write_text('raise RuntimeError("must not execute")')
            run = subprocess.run([CLI, "inspect", "--source", source], capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr.decode())
            report = json.loads(run.stdout)
            self.assertTrue(report["export_supported"])
            self.assertFalse(report["tensor_payloads_read"])
            self.assertEqual(report["llama_cpp_commit"], "72a780e6a6b5e64aee96379f67765760003d7948")
            text = report["expected_gguf_tensors"]
            self.assertEqual(text["per_layer_token_embd.weight"], [2, 8])
            self.assertEqual(text["blk.2.nextn.eh_proj.weight"], [16, 8])
            self.assertEqual(text["blk.0.attn_qkv_gate.weight"], [8, 24])
            self.assertEqual(report["expected_mmproj_tensors"]["mm.2.weight"], [16, 8])

    def test_indexed_qwen4_root_tokenizer_fallback_without_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            tensors, config = flash_next()
            config["model_type"] = "qwen4_moe"
            config["text_config"]["model_type"] = "qwen4_moe_text"
            fixture(source, "Qwen4MoeForConditionalGeneration", tensors, sharded=True, **config)
            (source / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"x":0}}}')
            (source / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2TokenizerFast"}')
            run = subprocess.run([CLI, "inspect", "--source", source], capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr.decode())
            report = json.loads(run.stdout)
            self.assertTrue(report["export_supported"])
            self.assertFalse(report["tensor_payloads_read"])

    def test_tokenizer_compat_takes_priority_over_root_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            tensors, config = flash_next()
            config["model_type"] = "qwen4_moe"
            config["text_config"]["model_type"] = "qwen4_moe_text"
            fixture(source, "Qwen4MoeForConditionalGeneration", tensors, sharded=True, **config)
            compat = source / "tokenizer-compat"
            compat.mkdir()
            (compat / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"x":0}}}')
            (compat / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}')
            # Root files that would fail validation if they were ever staged.
            (source / "tokenizer.json").write_text('{"model":{"type":"WordPiece","vocab":{}}}')
            (source / "tokenizer_config.json").write_text('{"auto_map":{"AutoTokenizer":"x.Y"}}')
            run = subprocess.run([CLI, "inspect", "--source", source], capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr.decode())
            self.assertTrue(json.loads(run.stdout)["export_supported"])

    def test_root_tokenizer_fallback_rejects_unsupported_tokenizers(self):
        tensors, config = flash_next()
        config["model_type"] = "qwen4_moe"
        config["text_config"]["model_type"] = "qwen4_moe_text"
        good = '{"model":{"type":"BPE","vocab":{"x":0}}}'
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            fixture(source, "Qwen4MoeForConditionalGeneration", tensors, sharded=True, **config)
            argv = [CLI, "inspect", "--source", source]
            cases = [
                # tiktoken/auto_map native tokenizers (no tokenizer.json) need the
                # separate native preparation path; the built-in fallback must say so.
                (
                    {
                        "tokenizer_config.json": '{"tokenizer_class":"Qwen4Tokenizer","auto_map":{"AutoTokenizer":"tokenization_qwen4.Qwen4Tokenizer"}}'
                    },
                    "tiktoken",
                ),
                (
                    {"tokenizer.json": good, "tokenizer_config.json": '{"tokenizer_class":"LlamaTokenizer"}'},
                    "built-in tokenizer",
                ),
                (
                    {
                        "tokenizer.json": '{"model":{"type":"WordPiece","vocab":{"x":0}}}',
                        "tokenizer_config.json": '{"tokenizer_class":"Qwen2TokenizerFast"}',
                    },
                    "BPE vocabulary",
                ),
                (
                    {
                        "tokenizer.json": '{"model":{"type":"BPE","vocab":{}}}',
                        "tokenizer_config.json": '{"tokenizer_class":"Qwen2TokenizerFast"}',
                    },
                    "BPE vocabulary",
                ),
                (
                    {
                        "tokenizer.json": good,
                        "tokenizer_config.json": '{"tokenizer_class":"Qwen2TokenizerFast","auto_map":{"AutoTokenizer":"x.Y"}}',
                    },
                    "remote code metadata",
                ),
            ]
            for files, diagnostic in cases:
                with self.subTest(diagnostic=diagnostic):
                    for stale in ("tokenizer.json", "tokenizer_config.json"):
                        path = source / stale
                        if path.exists():
                            path.unlink()
                    for name, content in files.items():
                        (source / name).write_text(content)
                    result = subprocess.run(argv, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(diagnostic.encode(), result.stderr)
                    self.assertFalse(result.stdout)

    def test_qwen4exp_inventory_never_silently_drops_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "model"
            source.mkdir()
            tensors, config = flash_next()
            fixture(source, "Qwen4ExpForConditionalGeneration", tensors, sharded=True, **config)
            run = subprocess.run([CLI, "inspect", "--source", source], capture_output=True, check=True)
            report = json.loads(run.stdout)
            self.assertEqual(report["required_roles"], ["engram", "mtp", "projector", "text"])
            self.assertEqual(report["source_tensors"], len(tensors))
            self.assertIs(report["tensor_payloads_read"], False)
            plan = report["source_coverage_plan"]
            self.assertEqual(set(plan["sources"]), {item[0] for item in tensors})
            text = plan["artifacts"]["model"]["tensors"]
            mmproj = plan["artifacts"]["mmproj"]
            self.assertEqual(mmproj["vision_projector_type"], "qwen3vl_merger")
            vision = mmproj["tensors"]
            self.assertEqual(
                text["blk.2.nextn.eh_proj.weight"],
                {
                    "role": "mtp",
                    "gguf_dimensions": [16, 8],
                    "sources": ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"],
                    "operations": [{"op": "concat", "axis": 1}],
                },
            )
            self.assertEqual(text["blk.1.indexer.k_proj.weight"]["gguf_dimensions"], [8, 2])
            self.assertEqual(text["blk.0.ssm_conv1d.weight"]["gguf_dimensions"], [3, 16])
            self.assertEqual(
                vision["v.patch_embd.weight.1"]["operations"], [{"op": "select", "axis": 2, "index": 1}]
            )
            self.assertEqual(vision["mm.2.weight"]["gguf_dimensions"], [16, 8])
            table = text["per_layer_token_embd.weight"]
            self.assertEqual(table["gguf_dimensions"], [2, 8])
            self.assertEqual([name.rsplit(".", 2)[-2] for name in table["sources"]], ["shard_0", "shard_1"])
            self.assertEqual(
                [plan["sources"][name]["file"] for name in table["sources"]],
                ["model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"],
            )
            metadata = plan["artifacts"]["model"]["metadata"]["qwen4exp.ple.layer_multipliers"]
            self.assertEqual(metadata["gguf_type"], "ARRAY<UINT64>")
            self.assertEqual(metadata["element_count"], 3)
            self.assertIs(metadata["values_checked"], False)
            self.assertEqual(plan["sources"][metadata["sources"][0]]["dtype"], "I64")
            self.assertIs(report["export_supported"], False)
            out = root / "export"
            run = subprocess.run([CLI, "export", "--source", source, "--output", out], capture_output=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"sidecar coverage", run.stderr)
            self.assertFalse(out.exists())

    def test_qwen4exp_rejects_incomplete_or_ambiguous_coverage(self):
        tensors, cfg = flash_next()
        arch = "Qwen4ExpForConditionalGeneration"
        source = "model.language_model.layers.0.ple.ple_embedding."
        first = source + "ngram_embedding.shard_0.weight"
        last = source + "ngram_embedding.shard_1.weight"
        multiplier = source + "layer_multipliers"
        index = "model.safetensors.index.json"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = [CLI, "inspect", "--source", root]
            for name, replace, diagnostic in [
                ("mtp.fc_hidden.weight", [], "missing Qwen4Exp mtp tensor: mtp.fc_hidden.weight"),
                ("model.visual.merger.linear_fc2.weight", [], "missing Qwen4Exp projector tensor"),
                (first, [], "missing shard_0.weight"),
                (last, [(last.replace("shard_1", "shard_2"), [3, 2], 12)], "unexpected shard_2.weight"),
                (last, [(last, [3, 4], 24)], "expected rank 2 and row width 2"),
                (multiplier, [(multiplier, [3], 12, "F32")], "expected I64, got F32"),
                (multiplier, [(multiplier, [1, 3], 24, "I64")], "expected shape [3], got [1, 3]"),
                ("", [("model.language_model.layers.0.unmapped.weight", [1], 2)], "unknown Qwen4Exp source"),
            ]:
                with self.subTest(name=name, diagnostic=diagnostic):
                    fixture(root, arch, [e for e in tensors if e[0] != name] + replace, **cfg)
                    result = subprocess.run(argv, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(diagnostic.encode(), result.stderr)
                    self.assertFalse(result.stdout)

            (root / "model.safetensors").unlink()
            fixture(root, arch, tensors, sharded=True, **cfg)
            declared = json.loads((root / index).read_text())
            declared["weight_map"][first], declared["weight_map"][last] = (
                declared["weight_map"][last],
                declared["weight_map"][first],
            )
            (root / index).write_text(json.dumps(declared))
            result = subprocess.run(argv, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"index/header tensor inventory mismatch", result.stderr)

            fixture(root, arch, tensors, sharded=True, **cfg)
            shard(root / "model-00002-of-00002.safetensors", tensors[1::2] + [tensors[0]])
            result = subprocess.run(argv, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"duplicate tensor across shards", result.stderr)

    def test_qwen2_metadata_checks_every_tensor_and_rejects_remote_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            model = [
                ("model.embed_tokens.weight", [16, 8]),
                ("model.norm.weight", [8]),
                ("lm_head.weight", [16, 8]),
            ]
            for suffix, dims in [
                ("input_layernorm.weight", [8]),
                ("post_attention_layernorm.weight", [8]),
                ("self_attn.o_proj.weight", [8, 8]),
                ("mlp.gate_proj.weight", [12, 8]),
                ("mlp.up_proj.weight", [12, 8]),
                ("mlp.down_proj.weight", [8, 12]),
            ]:
                model.append((f"model.layers.0.{suffix}", dims))
            for proj, width in (("q", 8), ("k", 4), ("v", 4)):
                model += [
                    (f"model.layers.0.self_attn.{proj}_proj.weight", [width, 8]),
                    (f"model.layers.0.self_attn.{proj}_proj.bias", [width]),
                ]
            tensors = [(name, dims, 2 * math.prod(dims)) for name, dims in model]
            cfg = dict(
                model_type="qwen2",
                num_hidden_layers=1,
                hidden_size=8,
                num_attention_heads=2,
                num_key_value_heads=1,
                intermediate_size=12,
                vocab_size=16,
            )
            fixture(source, "Qwen2ForCausalLM", tensors, **cfg)
            (source / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"x":0}}}')
            tokenizer = source / "tokenizer_config.json"
            tokenizer.write_text('{"tokenizer_class":"Qwen2Tokenizer"}')
            argv = [CLI, "inspect", "--source", source]
            report = json.loads(subprocess.run(argv, capture_output=True, check=True).stdout)
            self.assertEqual(report["source_tensors"], 15)
            self.assertFalse(report["export_runtime_checked"])
            self.assertEqual(report["expected_gguf_tensors"]["blk.0.attn_k.weight"], [8, 4])
            self.assertEqual(report["expected_gguf_tensors"]["blk.0.ffn_down.weight"], [12, 8])
            tokenizer.write_text(
                '{"tokenizer_class":"Qwen2Tokenizer","auto_map":{"AutoTokenizer":"evil.Tokenizer"}}'
            )
            rejected = subprocess.run(argv, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(b"remote code metadata", rejected.stderr)
            tokenizer.write_text('{"tokenizer_class":"Qwen2Tokenizer"}')
            fixture(source, "Qwen2ForCausalLM", tensors[:-1], **cfg)
            rejected = subprocess.run(argv, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(b"missing or additional tensors", rejected.stderr)

            (source / "model.safetensors").unlink()
            source_types = {"model.norm.weight": "F32", "model.layers.0.self_attn.k_proj.weight": "F16"}
            mixed = []
            for name, dims in model:
                dtype = source_types.get(name, "BF16")
                size = (4 if dtype == "F32" else 2) * math.prod(dims)
                mixed.append((name, dims, size, dtype))
            fixture(source, "Qwen2ForCausalLM", mixed, sharded=True, **cfg)
            indexed = json.loads(subprocess.run(argv, capture_output=True, check=True).stdout)
            self.assertFalse(indexed["tensor_payloads_read"])
            self.assertEqual(indexed["expected_gguf_tensors"], report["expected_gguf_tensors"])
            dtypes = indexed["source_dtypes"]
            self.assertEqual(dtypes.keys(), indexed["expected_gguf_tensors"].keys())
            self.assertEqual(dtypes["output_norm.weight"], "F32")
            self.assertEqual(dtypes["blk.0.attn_k.weight"], "F16")
            self.assertEqual(dtypes["blk.0.attn_k.bias"], "BF16")

    def test_output_validator_rejects_inventory_loss_and_payload_truncation(self):
        read = runpy.run_path(str(CLI))["gguf_inventory"]
        u32 = lambda n: struct.pack("<I", n)
        u64 = lambda n: struct.pack("<Q", n)

        def string(s):
            return u64(len(s)) + s.encode()

        with tempfile.TemporaryDirectory() as tmp:
            part = b"GGUF" + u32(3) + u64(1) + u64(4)
            part += string("general.architecture") + u32(8) + string("qwen2")
            part += string("general.file_type") + u32(4) + u32(32)
            part += string("tokenizer.ggml.model") + u32(8) + string("gpt2")
            part += string("tokenizer.ggml.tokens") + u32(9) + u32(8) + u64(1) + string("x")
            part += string("token_embd.weight") + u32(2) + u64(4) + u64(2) + u32(30) + u64(0)
            full = part + bytes(-len(part) % 32 + 16)
            gguf = Path(tmp) / "model.gguf"
            gguf.write_bytes(full)
            expected = {"token_embd.weight": [4, 2]}
            self.assertEqual(read(gguf, "bf16", expected)["token_embd.weight"]["ggml_type"], 30)
            with self.assertRaisesRegex(ValueError, "tensor or metadata count"):
                read(gguf, "bf16", {**expected, "output_norm.weight": [4]})
            gguf.write_bytes(full[:-1])
            with self.assertRaisesRegex(ValueError, "payload size"):
                read(gguf, "bf16", expected)
