# SPDX-License-Identifier: AGPL-3.0-or-later
"""Text-only Qwen4 integration for the pinned Heretic and PEFT releases."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch
from heretic import model
from heretic.main import main
from heretic.modifiers.abliteration import Abliteration
from peft.tuners.lora.layer import ParamWrapper
from transformers import Qwen4MoeForConditionalGeneration, tokenization_python
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts


def tokenizer(path, **kwargs):
    # run.py checks all four tokenizer hashes before the private tree is
    # mounted read-only. Execute only these files, not an auto_map or cache.
    source = Path(path)
    if not (source / "tokenization_qwen4.py").is_file():
        return original_tokenizer(path, local_files_only=True, trust_remote_code=False, **kwargs)
    sys.modules.setdefault("transformers.tokenization_utils", tokenization_python)
    package = ModuleType("_brewery_reviewed_qwen4")
    package.__path__ = []
    sys.modules[package.__name__] = package
    for name in ("encoding_qwen4", "tokenization_qwen4"):
        spec = importlib.util.spec_from_file_location(f"{package.__name__}.{name}", source / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module.Qwen4Tokenizer.from_pretrained(source, local_files_only=True, **kwargs)


def attach_fused(base, config, *args, **kwargs):
    config.target_parameters = [
        f"{name}.down_proj" for name, layer in base.named_modules()
        if isinstance(layer, Qwen4MoeTextExperts)
    ]
    if not config.target_parameters:
        raise ValueError("Qwen4 MoE has no fused expert projections")
    return original_attach(base, config, *args, **kwargs)


def load_model(path, **kwargs):
    kwargs.pop("trust_remote_code", None)
    return Qwen4MoeForConditionalGeneration.from_pretrained(
        path, local_files_only=True, use_safetensors=True, **kwargs,
    )


class FactorSlice:
    """Let Heretic copy a factor into one expert slice of a PEFT adapter."""

    def __init__(self, tensor):
        self.tensor = tensor
        self.dtype = tensor.dtype

    @property
    def data(self):
        return self.tensor

    @data.setter
    def data(self, value):
        self.tensor.data.copy_(value)


def fused_views(layer):
    if not isinstance(layer, ParamWrapper) or layer.parameter_name != "down_proj":
        raise ValueError("Qwen4 routed expert adapter is missing")
    weights = layer.get_param()
    count, out_features, in_features = weights.shape
    if count < 2:
        raise ValueError("Qwen4 fused LoRA requires at least two experts")
    # PEFT stores A in expert-major order and B in rank-major order.
    a = layer.lora_A["default"].weight.view(count, -1, in_features)
    b = layer.lora_B["default"].weight.view(out_features, -1, count)
    for index, weight in enumerate(weights.detach()):
        yield SimpleNamespace(
            base_layer=SimpleNamespace(weight=weight),
            weight=weight,
            lora_A={"default": SimpleNamespace(weight=FactorSlice(a[index]))},
            lora_B={"default": SimpleNamespace(weight=FactorSlice(b[:, :, index]))},
        )


def modify(self, ctx, parameters):
    adapter = ctx.get_model()
    modules = adapter.get_layer_modules

    def for_layer(index):
        result = modules(index)
        experts = adapter.get_layers()[index].mlp.experts
        result["mlp.down_proj"].extend(fused_views(experts))
        return result

    # Use the same direction, layer weights and normalization as the shared
    # expert. These views are only for the Abliteration modifier, not hooks.
    adapter.get_layer_modules = for_layer
    try:
        with torch.no_grad():
            return original_modify(self, ctx, parameters)
    finally:
        del adapter.get_layer_modules


if __name__ == "__main__":
    original_tokenizer = model.AutoTokenizer.from_pretrained
    original_attach = model.get_peft_model
    original_modify = Abliteration.modify_model
    model.AutoTokenizer = SimpleNamespace(from_pretrained=tokenizer)
    # Heretic only needs the text tokenizer; no AutoProcessor is loaded.
    model.get_model_class = lambda _: SimpleNamespace(from_pretrained=load_model)
    model.get_peft_model = attach_fused
    Abliteration.modify_model = modify
    main()
