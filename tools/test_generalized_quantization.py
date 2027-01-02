#!/usr/bin/env python3
"""Tests for generalized multi-family, any-layer, any-quantization pipelines."""

import hashlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import layer_recipe_hgn as hgn  # noqa: E402
from weight_safetensors import Tensor  # noqa: E402


def load_gguf_exporter():
    loader = importlib.machinery.SourceFileLoader("gguf_export_hf", str(ROOT / "gguf-export-hf"))
    spec = importlib.util.spec_from_loader("gguf_export_hf", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


gguf_exp = load_gguf_exporter()


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]):
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8}
    header = {}
    offset = 0
    payload = bytearray()
    for name, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        size = n * dtype_bytes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        payload.extend(b"\x00" * size)
        offset += size
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + bytes(payload))


def make_hf_dir(root: Path, config: dict, tensors: dict[str, tuple[str, list[int]]]):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8"
    )
    (root / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}, "added_tokens": []}),
        encoding="utf-8",
    )
    write_safetensors(root / "model.safetensors", tensors)
    index = {"weight_map": {name: "model.safetensors" for name in tensors}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return root


class GeneralizedGgufExporterTests(unittest.TestCase):
    def test_multi_family_inspect_and_any_layer_any_quant_recipe(self):
        families = [
            ("LlamaForCausalLM", "llama", "llama", "model.layers"),
            ("MistralForCausalLM", "mistral", "llama", "model.layers"),
            ("Qwen3ForCausalLM", "qwen3", "qwen3", "model.layers"),
            ("Qwen3MoeForCausalLM", "qwen3_moe", "qwen3moe", "model.layers"),
            ("Gemma3ForCausalLM", "gemma3_text", "gemma3", "model.layers"),
            ("DeepseekV3ForCausalLM", "deepseek_v3", "deepseek2", "model.layers"),
            ("Phi3ForCausalLM", "phi3", "phi3", "model.layers"),
            ("GPTNeoXForCausalLM", "gpt_neox", "gptneox", "gpt_neox.layers"),
        ]
        for arch, model_type, expected_gguf_arch, prefix in families:
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as tmp:
                snap = Path(tmp) / "model"
                tensors = {
                    "model.embed_tokens.weight": ("BF16", [256, 256]),
                    "model.norm.weight": ("F32", [256]),
                    "lm_head.weight": ("BF16", [256, 256]),
                    f"{prefix}.0.self_attn.q_proj.weight": ("BF16", [256, 256]),
                    f"{prefix}.0.mlp.down_proj.weight": ("BF16", [256, 256]),
                    f"{prefix}.0.input_layernorm.weight": ("F32", [256]),
                    f"{prefix}.1.self_attn.q_proj.weight": ("BF16", [256, 256]),
                    f"{prefix}.1.mlp.down_proj.weight": ("BF16", [256, 256]),
                    f"{prefix}.1.input_layernorm.weight": ("F32", [256]),
                }
                config = {"architectures": [arch], "model_type": model_type, "vocab_size": 256}
                make_hf_dir(snap, config, tensors)
                paths = gguf_exp.selected_paths(snap, None)
                report, files = gguf_exp.inspect(snap, "bf16", paths)
                self.assertTrue(report["export_supported"], report)
                self.assertEqual(report["gguf_architecture"], expected_gguf_arch)

                ident = gguf_exp.source_identity(files, paths, None)
                report.update(ident)
                recipe = {
                    "schema": "brewery.layer-quant.v1",
                    "source_sha256": ident["source_sha256"],
                    "default_type": "Q6_K",
                    "layers": {"0": "Q4_K", "1": "MXFP4"},
                    "tensors": {"blk.0.ffn_down.weight": "Q8_0"},
                }
                compiled = gguf_exp.compile_layer_recipe(report, recipe)
                types = compiled["expected_ggml_types"]
                self.assertEqual(types["token_embd.weight"], 14)  # Q6_K
                self.assertEqual(types["blk.0.attn_q.weight"], 12)  # Q4_K
                self.assertEqual(types["blk.0.ffn_down.weight"], 8)  # Q8_0 tensor override
                self.assertEqual(types["blk.1.attn_q.weight"], 39)  # MXFP4
                self.assertEqual(types["blk.0.attn_norm.weight"], 0)  # 1D stays F32

    def test_rocmfpx_and_block_size_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "model"
            tensors = {
                "model.embed_tokens.weight": ("BF16", [256, 256]),
                "model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 128]),
            }
            make_hf_dir(snap, {"architectures": ["MistralForCausalLM"], "model_type": "mistral"}, tensors)
            paths = gguf_exp.selected_paths(snap, None)
            report, files = gguf_exp.inspect(snap, "bf16", paths)
            ident = gguf_exp.source_identity(files, paths, None)
            report.update(ident)
            # Row width 128 is divisible by 32 (ROCmFPX) and 64 (NVFP4), not 256 (Q4_K).
            ok_recipe = {
                "schema": "brewery.layer-quant.v1",
                "source_sha256": ident["source_sha256"],
                "default_type": "Q4_0_ROCMFP4",
                "layers": {"0": "NVFP4"},
            }
            compiled = gguf_exp.compile_layer_recipe(report, ok_recipe)
            self.assertEqual(compiled["expected_ggml_types"]["blk.0.attn_q.weight"], 40)
            self.assertEqual(compiled["expected_ggml_types"]["token_embd.weight"], 100)

            bad_recipe = {
                "schema": "brewery.layer-quant.v1",
                "source_sha256": ident["source_sha256"],
                "default_type": "BF16",
                "layers": {"0": "Q4_K"},
            }
            with self.assertRaisesRegex(ValueError, "divisible by 256"):
                gguf_exp.compile_layer_recipe(report, bad_recipe)

    def test_rejects_remote_code_and_prequantized(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "model"
            make_hf_dir(
                snap,
                {
                    "architectures": ["MistralForCausalLM"],
                    "model_type": "mistral",
                    "auto_map": {"AutoModel": "x.Y"},
                },
                {"model.embed_tokens.weight": ("BF16", [256, 256])},
            )
            with self.assertRaisesRegex(ValueError, "remote code"):
                gguf_exp.inspect(snap, "bf16")


class GeneralizedHgnRecipeTests(unittest.TestCase):
    def test_multi_family_hgn_tensor_plan_with_layer_and_tensor_overrides(self):
        cases = [
            ("MistralForCausalLM", "mistral", "model.layers"),
            ("Qwen3MoeForCausalLM", "qwen3_moe", "model.layers"),
            ("Gemma3ForConditionalGeneration", "gemma3", "language_model.model.layers"),
            ("GPTNeoXForCausalLM", "gpt_neox", "gpt_neox.layers"),
            ("GPT2LMHeadModel", "gpt2", "transformer.h"),
        ]
        for arch, model_type, prefix in cases:
            with self.subTest(arch=arch):
                tensors = {
                    "model.embed_tokens.weight": Tensor(
                        "model.embed_tokens.weight", "m.safetensors", "BF16", (256, 256), 0
                    ),
                    f"{prefix}.0.self_attn.q_proj.weight": Tensor(
                        f"{prefix}.0.self_attn.q_proj.weight", "m.safetensors", "BF16", (256, 256), 0
                    ),
                    f"{prefix}.0.mlp.down_proj.weight": Tensor(
                        f"{prefix}.0.mlp.down_proj.weight", "m.safetensors", "BF16", (256, 256), 0
                    ),
                    f"{prefix}.0.input_layernorm.weight": Tensor(
                        f"{prefix}.0.input_layernorm.weight", "m.safetensors", "F32", (256,), 0
                    ),
                    f"{prefix}.1.self_attn.q_proj.weight": Tensor(
                        f"{prefix}.1.self_attn.q_proj.weight", "m.safetensors", "BF16", (256, 256), 0
                    ),
                    f"{prefix}.1.ple.table": Tensor(
                        f"{prefix}.1.ple.table", "m.safetensors", "I64", (16,), 0
                    ),
                }
                recipe = {
                    "schema": "brewery.layer-quant.v1",
                    "source_sha256": hashlib.sha256(b"src").hexdigest(),
                    "default_type": "BF16",
                    "layers": {"0": "HT4", "1": "Q8G64"},
                    "tensors": {f"{prefix}.0.mlp.down_proj.weight": "HT3"},
                }
                config = {"architectures": [arch], "model_type": model_type, "vocab_size": 256}
                plan = hgn.tensor_plan(tensors, recipe, config)
                by_name = {row["name"]: row["target"] for row in plan}
                self.assertEqual(by_name["model.embed_tokens.weight"], "BF16")
                self.assertEqual(by_name[f"{prefix}.0.self_attn.q_proj.weight"], "HT4")
                self.assertEqual(by_name[f"{prefix}.0.mlp.down_proj.weight"], "HT3")
                self.assertEqual(by_name[f"{prefix}.0.input_layernorm.weight"], "F32")
                self.assertEqual(by_name[f"{prefix}.1.self_attn.q_proj.weight"], "Q8G64")
                self.assertEqual(by_name[f"{prefix}.1.ple.table"], "I64")

    def test_hgn_rejects_bad_geometry_and_unknown_overrides(self):
        tensors = {
            "model.layers.0.self_attn.q_proj.weight": Tensor(
                "model.layers.0.self_attn.q_proj.weight", "m.safetensors", "BF16", (64, 64), 0
            ),
        }
        config = {"architectures": ["MistralForCausalLM"], "model_type": "mistral"}
        recipe = {
            "schema": "brewery.layer-quant.v1",
            "source_sha256": "a" * 64,
            "default_type": "BF16",
            "layers": {"0": "HT4"},
        }
        with self.assertRaisesRegex(ValueError, "divisible by 128"):
            hgn.tensor_plan(tensors, recipe, config)


if __name__ == "__main__":
    unittest.main()
