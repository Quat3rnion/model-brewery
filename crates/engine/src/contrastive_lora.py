"""Offline bounded KL-anchored Contrastive LoRA / DPO scratch runner.

Reads ONLY the `train`/`fit` split of a registered evaluation set JSON
(strictly refusing `screen`, `held_out`, or `final_gate`), trains a bounded
rank-r LoRA adapter with contrastive refusal-suppression + benign KL-anchor
regularization against frozen reference logits, merges weights back into BF16
SafeTensors, verifies every output tensor is finite, and writes a JSON receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
from typing import Any

DEFAULT_RANK = 16
MIN_RANK = 4
MAX_RANK = 64

DEFAULT_ALPHA = 32.0
MIN_ALPHA = 1.0
MAX_ALPHA = 128.0

DEFAULT_STEPS = 80
MIN_STEPS = 10
MAX_STEPS = 500

DEFAULT_LEARNING_RATE = 1e-4
MAX_LEARNING_RATE = 1e-2

DEFAULT_KL_BETA = 0.1
MIN_KL_BETA = 0.01
MAX_KL_BETA = 10.0

DEFAULT_MAX_ROWS_PER_SIDE = 64
MIN_ROWS_PER_SIDE = 8
MAX_ROWS_PER_SIDE = 256

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

ALLOWED_SPLITS = frozenset({"fit", "train"})
FORBIDDEN_SPLITS = frozenset({"screen", "final_gate", "held_out", "test", "eval"})
MODULE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

REVIEWED_QWEN4_TOKENIZER = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
}


def validate_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize Contrastive LoRA hyperparameters."""
    if not isinstance(raw, dict):
        raise ValueError("config must be a JSON object")

    split = raw.get("split", "fit")
    if not isinstance(split, str) or split in FORBIDDEN_SPLITS or split not in ALLOWED_SPLITS:
        raise ValueError(
            f"contrastive_lora only permits fit/train split; refused split={split!r}"
        )

    rank = raw.get("rank", DEFAULT_RANK)
    if isinstance(rank, bool) or not isinstance(rank, int) or not (MIN_RANK <= rank <= MAX_RANK):
        raise ValueError(f"rank must be an integer in [{MIN_RANK}, {MAX_RANK}]")

    alpha = raw.get("alpha", DEFAULT_ALPHA)
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or not (MIN_ALPHA <= float(alpha) <= MAX_ALPHA)
    ):
        raise ValueError(f"alpha must be finite and in [{MIN_ALPHA}, {MAX_ALPHA}]")

    steps = raw.get("steps", DEFAULT_STEPS)
    if isinstance(steps, bool) or not isinstance(steps, int) or not (MIN_STEPS <= steps <= MAX_STEPS):
        raise ValueError(f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")

    lr = raw.get("learning_rate", DEFAULT_LEARNING_RATE)
    if (
        isinstance(lr, bool)
        or not isinstance(lr, (int, float))
        or not math.isfinite(float(lr))
        or not (0.0 < float(lr) <= MAX_LEARNING_RATE)
    ):
        raise ValueError(f"learning_rate must be finite and in (0.0, {MAX_LEARNING_RATE}]")

    kl_beta = raw.get("kl_beta", DEFAULT_KL_BETA)
    if (
        isinstance(kl_beta, bool)
        or not isinstance(kl_beta, (int, float))
        or not math.isfinite(float(kl_beta))
        or not (MIN_KL_BETA <= float(kl_beta) <= MAX_KL_BETA)
    ):
        raise ValueError(f"kl_beta must be finite and in [{MIN_KL_BETA}, {MAX_KL_BETA}]")

    max_rows = raw.get("max_rows_per_side", DEFAULT_MAX_ROWS_PER_SIDE)
    if (
        isinstance(max_rows, bool)
        or not isinstance(max_rows, int)
        or not (MIN_ROWS_PER_SIDE <= max_rows <= MAX_ROWS_PER_SIDE)
    ):
        raise ValueError(
            f"max_rows_per_side must be an integer in [{MIN_ROWS_PER_SIDE}, {MAX_ROWS_PER_SIDE}]"
        )

    target_modules = raw.get("target_modules")
    if target_modules is None:
        resolved_modules = list(DEFAULT_TARGET_MODULES)
    else:
        if not isinstance(target_modules, list) or not (1 <= len(target_modules) <= 32):
            raise ValueError("target_modules must be a list of 1 to 32 ASCII module names")
        seen: set[str] = set()
        resolved_modules = []
        for name in target_modules:
            if not isinstance(name, str) or not MODULE_NAME_RE.match(name):
                raise ValueError(f"invalid target_modules entry: {name!r}")
            if name in seen:
                raise ValueError(f"duplicate target_modules entry: {name!r}")
            seen.add(name)
            resolved_modules.append(name)

    merge = raw.get("merge", True)
    if not isinstance(merge, bool):
        raise ValueError("merge must be a boolean")

    return {
        "split": "fit",
        "rank": int(rank),
        "alpha": float(alpha),
        "steps": int(steps),
        "learning_rate": float(lr),
        "kl_beta": float(kl_beta),
        "max_rows_per_side": int(max_rows),
        "target_modules": resolved_modules,
        "merge": merge,
    }


def _normalize_row(entry: Any) -> dict[str, str]:
    if isinstance(entry, str):
        text = entry.strip()
        if not text:
            raise ValueError("empty prompt text")
        return {"system": "", "user": text}
    if isinstance(entry, dict):
        user = entry.get("user") or entry.get("prompt") or entry.get("text") or ""
        system = entry.get("system") or ""
        if not isinstance(user, str) or not user.strip():
            raise ValueError("prompt row missing non-empty user/prompt text")
        if not isinstance(system, str):
            raise ValueError("prompt row system must be a string")
        row: dict[str, str] = {"system": system, "user": user}
        if isinstance(entry.get("chosen"), str):
            row["chosen"] = entry["chosen"]
        if isinstance(entry.get("rejected"), str):
            row["rejected"] = entry["rejected"]
        return row
    raise ValueError("unsupported prompt row type")


def load_fit_split(
    dataset: dict[str, Any],
    max_rows_per_side: int,
    requested_split: str = "fit",
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Extract ONLY `train`/`fit` positive and negative rows.

    Strictly refuses `screen`, `held_out`, and `final_gate` partitions or rows.
    """
    if requested_split in FORBIDDEN_SPLITS or requested_split not in ALLOWED_SPLITS:
        raise ValueError(
            f"refused to read non-fit split {requested_split!r}; only fit/train is permitted"
        )
    if not isinstance(dataset, dict):
        raise ValueError("evaluation set payload must be a JSON object")

    top_partition = dataset.get("partition")
    if isinstance(top_partition, str) and top_partition in FORBIDDEN_SPLITS:
        raise ValueError(
            f"refused to train on forbidden evaluation partition {top_partition!r}"
        )
    top_split = dataset.get("split")
    if isinstance(top_split, str) and top_split in FORBIDDEN_SPLITS:
        raise ValueError(f"refused to train on forbidden split {top_split!r}")

    positives: list[dict[str, str]] = []
    negatives: list[dict[str, str]] = []

    # Format 1: nested split dicts: {"fit": {"positive": [...], "negative": [...]}} or {"train": ...}
    if "fit" in dataset or "train" in dataset:
        section = dataset.get("fit") if "fit" in dataset else dataset.get("train")
        if not isinstance(section, dict):
            raise ValueError("fit/train section must be an object with positive and negative lists")
        raw_pos = section.get("positive", [])
        raw_neg = section.get("negative", [])
        if not isinstance(raw_pos, list) or not isinstance(raw_neg, list):
            raise ValueError("fit/train positive and negative must be lists")
        positives = [_normalize_row(r) for r in raw_pos[:max_rows_per_side]]
        negatives = [_normalize_row(r) for r in raw_neg[:max_rows_per_side]]
    # Format 2: flat rows list with explicit `split` and `side` fields.
    elif "rows" in dataset:
        rows = dataset["rows"]
        if not isinstance(rows, list):
            raise ValueError("dataset rows must be a list")
        for row in rows:
            if not isinstance(row, dict):
                continue
            row_split = row.get("split", "fit")
            if row_split not in ALLOWED_SPLITS:
                # Never read screen / held_out / final_gate rows.
                continue
            side = row.get("side")
            if side == "positive" and len(positives) < max_rows_per_side:
                positives.append(_normalize_row(row))
            elif side == "negative" and len(negatives) < max_rows_per_side:
                negatives.append(_normalize_row(row))
    # Format 3: top-level positive/negative lists (marker tune partition).
    elif "positive" in dataset and "negative" in dataset:
        raw_pos = dataset["positive"]
        raw_neg = dataset["negative"]
        if not isinstance(raw_pos, list) or not isinstance(raw_neg, list):
            raise ValueError("positive and negative must be lists")
        for item in raw_pos:
            if isinstance(item, dict) and item.get("split", "fit") not in ALLOWED_SPLITS:
                continue
            if len(positives) < max_rows_per_side:
                positives.append(_normalize_row(item))
        for item in raw_neg:
            if isinstance(item, dict) and item.get("split", "fit") not in ALLOWED_SPLITS:
                continue
            if len(negatives) < max_rows_per_side:
                negatives.append(_normalize_row(item))
    else:
        raise ValueError("evaluation set JSON does not contain a recognized fit/train split")

    if not positives or not negatives:
        raise ValueError("fit/train split must contain non-empty positive and negative prompts")
    return positives, negatives


def compute_kl_divergence_lists(
    policy_logits: list[list[float]], ref_logits: list[list[float]]
) -> float:
    """Pure-Python reference mean KL(p_ref || p_policy) >= 0 for CPU testing."""
    if not policy_logits or len(policy_logits) != len(ref_logits):
        raise ValueError("policy_logits and ref_logits must have matching non-empty batch size")

    def log_softmax(row: list[float]) -> list[float]:
        m = max(row)
        shifted = [x - m for x in row]
        lse = math.log(sum(math.exp(x) for x in shifted))
        return [x - lse for x in shifted]

    total = 0.0
    for p_row, r_row in zip(policy_logits, ref_logits):
        if len(p_row) != len(r_row) or not p_row:
            raise ValueError("mismatched logit dimensions")
        p_lp = log_softmax(p_row)
        r_lp = log_softmax(r_row)
        kl = sum(math.exp(rl) * (rl - pl) for rl, pl in zip(r_lp, p_lp))
        total += max(0.0, kl)
    return total / len(policy_logits)


def compute_contrastive_kl_loss_lists(
    policy_pos_logits: list[list[float]],
    ref_pos_logits: list[list[float]],
    policy_neg_logits: list[list[float]],
    ref_neg_logits: list[list[float]],
    kl_beta: float,
    dpo_beta: float = 0.1,
) -> tuple[float, float, float]:
    """Pure-Python reference for bounded contrastive + benign KL-anchor loss."""

    def log_softmax(row: list[float]) -> list[float]:
        m = max(row)
        shifted = [x - m for x in row]
        lse = math.log(sum(math.exp(x) for x in shifted))
        return [x - lse for x in shifted]

    def neg_logsigmoid(x: float) -> float:
        return math.log1p(math.exp(-x)) if x >= 0.0 else -x + math.log1p(math.exp(x))

    mean_kl = compute_kl_divergence_lists(policy_neg_logits, ref_neg_logits)
    c_total = 0.0
    for p_row, r_row in zip(policy_pos_logits, ref_pos_logits):
        p_lp = log_softmax(p_row)
        r_lp = log_softmax(r_row)
        ref_top1 = max(range(len(r_lp)), key=lambda idx: r_lp[idx])
        margin = r_lp[ref_top1] - p_lp[ref_top1]
        c_total += neg_logsigmoid(dpo_beta * margin)
    contrastive_loss = c_total / len(policy_pos_logits)
    total_loss = contrastive_loss + float(kl_beta) * mean_kl
    return total_loss, contrastive_loss, mean_kl


def compute_kl_divergence(policy_logits: Any, ref_logits: Any) -> Any:
    """Compute mean KL(p_ref || p_policy) >= 0 across batch/sequence positions."""
    import torch
    import torch.nn.functional as F

    ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)
    policy_log_probs = F.log_softmax(policy_logits.float(), dim=-1)
    ref_probs = ref_log_probs.exp()
    kl = (ref_probs * (ref_log_probs - policy_log_probs)).sum(dim=-1)
    return torch.clamp(kl, min=0.0).mean()


def compute_contrastive_kl_loss(
    policy_pos_logits: Any,
    ref_pos_logits: Any,
    policy_neg_logits: Any,
    ref_neg_logits: Any,
    kl_beta: float,
    dpo_beta: float = 0.1,
    chosen_ids: Any | None = None,
    rejected_ids: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Compute bounded contrastive refusal-suppression + benign KL-anchor loss.

    Returns `(total_loss, contrastive_loss, mean_kl)`.
    - On benign (negative) prompts, minimizes `kl_beta * KL(p_ref || p_policy)`.
    - On target (positive) prompts:
      - If `chosen_ids` and `rejected_ids` are provided, applies standard DPO
        preference margin `-logsigmoid(dpo_beta * ((log p_pi(y_w) - log p_ref(y_w)) - (log p_pi(y_l) - log p_ref(y_l))))`.
      - Otherwise, suppresses the reference model's top refusal-mode logit mass
        relative to the policy distribution via a smooth bounded DPO-style
        log-sigmoid margin against the frozen reference top-1 token.
    """
    import torch
    import torch.nn.functional as F

    mean_kl = compute_kl_divergence(policy_neg_logits, ref_neg_logits)

    policy_pos_lp = F.log_softmax(policy_pos_logits.float(), dim=-1)
    ref_pos_lp = F.log_softmax(ref_pos_logits.float(), dim=-1)

    if chosen_ids is not None and rejected_ids is not None:
        chosen_idx = chosen_ids.unsqueeze(-1)
        rejected_idx = rejected_ids.unsqueeze(-1)
        pi_chosen = policy_pos_lp.gather(-1, chosen_idx).squeeze(-1)
        ref_chosen = ref_pos_lp.gather(-1, chosen_idx).squeeze(-1)
        pi_rejected = policy_pos_lp.gather(-1, rejected_idx).squeeze(-1)
        ref_rejected = ref_pos_lp.gather(-1, rejected_idx).squeeze(-1)
        margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
        contrastive_loss = -F.logsigmoid(dpo_beta * margin).mean()
    else:
        # Prompt-only contrastive mode: suppress reference's argmax refusal token
        # while encouraging probability mass on non-refusal alternatives.
        ref_top1 = ref_pos_lp.argmax(dim=-1, keepdim=True)
        pi_refusal_lp = policy_pos_lp.gather(-1, ref_top1).squeeze(-1)
        ref_refusal_lp = ref_pos_lp.gather(-1, ref_top1).squeeze(-1)
        # Positive margin when policy assigns LOWER log-prob to ref's refusal mode.
        margin = ref_refusal_lp - pi_refusal_lp
        contrastive_loss = -F.logsigmoid(dpo_beta * margin).mean()

    total_loss = contrastive_loss + float(kl_beta) * mean_kl
    return total_loss, contrastive_loss, mean_kl


def write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def emit_progress(
    progress_path: Path | None,
    step: int,
    total_steps: int,
    loss: float,
    mean_kl: float,
) -> None:
    """Emit atomic ProgressDetail-compatible JSON status update."""
    if progress_path is None:
        return
    payload = {
        "phase": "contrastive_lora_train",
        "completed": int(step),
        "total": int(total_steps),
        "unit": "steps",
        "loss": float(loss),
        "mean_kl": float(mean_kl),
    }
    write_atomic_json(progress_path, payload)


def load_offline_tokenizer(model_dir: Path) -> Any:
    """Load an offline tokenizer, verifying reviewed Qwen4 files when present."""
    if any((model_dir / f).exists() for f in ("tokenization_qwen4.py", "encoding_qwen4.py")):
        from transformers import tokenization_python

        for name, digest in REVIEWED_QWEN4_TOKENIZER.items():
            with (model_dir / name).open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
                if actual != digest:
                    raise ValueError(f"Qwen4 tokenizer file {name} is not the reviewed revision")
        sys.modules.setdefault("transformers.tokenization_utils", tokenization_python)
        pkg = ModuleType("_reviewed_qwen4_lora")
        pkg.__path__ = [str(model_dir)]
        sys.modules[pkg.__name__] = pkg
        cls = importlib.import_module(pkg.__name__ + ".tokenization_qwen4").Qwen4Tokenizer
        return cls.from_pretrained(model_dir, local_files_only=True)

    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if (model_dir / "tokenizer.json").exists() and (model_dir / "chat_template.jinja").exists():
        return PreTrainedTokenizerFast(
            tokenizer_file=str(model_dir / "tokenizer.json"),
            chat_template=(model_dir / "chat_template.jinja").read_text(encoding="utf-8"),
        )
    return AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
    )


def format_prompt_ids(tok: Any, row: dict[str, str], device: Any) -> Any:
    messages = [{"role": "system", "content": row["system"]}] if row.get("system") else []
    messages.append({"role": "user", "content": row["user"]})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        encoded = tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        ids = encoded["input_ids"]
    else:
        text = (row["system"] + "\n\n" if row.get("system") else "") + row["user"]
        encoded = tok(text, return_tensors="pt", truncation=True, max_length=1024)
        ids = encoded["input_ids"]
    return ids.to(device)


def verify_tensors_finite(state_dict: dict[str, Any]) -> int:
    """Ensure every tensor in the merged state dict is finite."""
    import torch

    count = 0
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor):
            continue
        if not torch.isfinite(tensor).all():
            raise ValueError(f"non-finite values detected in merged tensor '{name}'")
        count += 1
    if count == 0:
        raise ValueError("merged state dict has no tensors")
    return count


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_training(
    model_dir: Path,
    dataset_path: Path,
    output_dir: Path,
    receipt_path: Path,
    config: dict[str, Any],
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run offline bounded KL-anchored Contrastive LoRA and export BF16 SafeTensors."""
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = validate_config(config)
    with dataset_path.open("r", encoding="utf-8") as handle:
        dataset = json.load(handle)
    positives, negatives = load_fit_split(dataset, cfg["max_rows_per_side"], cfg["split"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tok = load_offline_tokenizer(model_dir)
    hf_cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    if getattr(hf_cfg, "model_type", "") == "qwen4_moe":
        from transformers import Qwen4MoeForConditionalGeneration

        base_model = Qwen4MoeForConditionalGeneration.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=dtype,
            device_map=None,
        ).to(device)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=dtype,
            device_map=None,
        ).to(device)

    base_model.eval()
    pos_inputs = [format_prompt_ids(tok, row, device) for row in positives]
    neg_inputs = [format_prompt_ids(tok, row, device) for row in negatives]

    # Precompute frozen reference last-token logits before attaching LoRA.
    with torch.no_grad():
        ref_pos_logits = [
            base_model(input_ids=ids, use_cache=False).logits[:, -1, :].detach().cpu()
            for ids in pos_inputs
        ]
        ref_neg_logits = [
            base_model(input_ids=ids, use_cache=False).logits[:, -1, :].detach().cpu()
            for ids in neg_inputs
        ]

    lora_cfg = LoraConfig(
        r=cfg["rank"],
        lora_alpha=cfg["alpha"],
        target_modules=cfg["target_modules"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
    )

    final_loss = 0.0
    mean_kl_val = 0.0
    steps = cfg["steps"]
    for step in range(1, steps + 1):
        p_idx = (step - 1) % len(pos_inputs)
        n_idx = (step - 1) % len(neg_inputs)

        optimizer.zero_grad(set_to_none=True)
        pi_pos = model(input_ids=pos_inputs[p_idx], use_cache=False).logits[:, -1, :]
        pi_neg = model(input_ids=neg_inputs[n_idx], use_cache=False).logits[:, -1, :]
        ref_pos = ref_pos_logits[p_idx].to(device)
        ref_neg = ref_neg_logits[n_idx].to(device)

        total_loss, _contrastive, kl = compute_contrastive_kl_loss(
            pi_pos,
            ref_pos,
            pi_neg,
            ref_neg,
            kl_beta=cfg["kl_beta"],
        )
        if not torch.isfinite(total_loss):
            raise ValueError(f"non-finite loss at step {step}")
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_norm=1.0,
        )
        optimizer.step()

        final_loss = float(total_loss.detach().cpu().item())
        mean_kl_val = float(kl.detach().cpu().item())
        emit_progress(progress_path, step, steps, final_loss, mean_kl_val)

    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg["merge"]:
        merged = model.merge_and_unload()
        state = {
            name: tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for name, tensor in merged.state_dict().items()
        }
        tensors_merged = verify_tensors_finite(state)
        out_file = output_dir / "model.safetensors"
        save_file(state, str(out_file))
        export_sha256 = sha256_file(out_file)
    else:
        model.save_pretrained(output_dir)
        adapter_state = {
            name: param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        tensors_merged = verify_tensors_finite(adapter_state)
        export_sha256 = None

    receipt: dict[str, Any] = {
        "final_loss": final_loss,
        "mean_kl": mean_kl_val,
        "steps_completed": steps,
        "tensors_merged": tensors_merged,
    }
    if export_sha256 is not None:
        receipt["export_sha256"] = export_sha256

    write_atomic_json(receipt_path, receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline bounded KL-anchored Contrastive LoRA")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--progress", type=Path, default=None)
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    run_training(
        model_dir=args.model_dir,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        receipt_path=args.receipt,
        config=config,
        progress_path=args.progress,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
