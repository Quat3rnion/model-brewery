"""Offline first-token and residual metrics for the pinned Qwen4 runtime."""

import hashlib
import importlib
from importlib.metadata import distribution
import json
from pathlib import Path
import sys
from types import ModuleType

import torch
import transformers
from transformers import Qwen4MoeForConditionalGeneration, tokenization_python


REVIEWED_TOKENIZER = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
}


def tokenizer(path):
    if not any((path / f).exists() for f in ("tokenization_qwen4.py", "encoding_qwen4.py")):
        # Data-only tokenizer path. Do not resolve a class from checkpoint metadata.
        from transformers import PreTrainedTokenizerFast

        return PreTrainedTokenizerFast(
            tokenizer_file=str(path / "tokenizer.json"),
            chat_template=(path / "chat_template.jinja").read_text(),
        )
    for name, digest in REVIEWED_TOKENIZER.items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Qwen4 tokenizer is not the reviewed revision")
    sys.modules.setdefault("transformers.tokenization_utils", tokenization_python)
    pkg = ModuleType("_reviewed_qwen4")
    pkg.__path__ = [str(path)]
    sys.modules[pkg.__name__] = pkg
    cls = importlib.import_module(pkg.__name__ + ".tokenization_qwen4").Qwen4Tokenizer
    return cls.from_pretrained(path, local_files_only=True)


def inputs(tok, prompt):
    messages = [{"role": "system", "content": prompt["system"]}] if prompt["system"] else []
    messages.append({"role": "user", "content": prompt["user"]})
    result = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        reasoning_effort="off",
    )
    ids = result["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or not 0 < ids.shape[1] <= 4096:
        raise ValueError("invalid Qwen4 prompt token count")
    return {
        "input_ids": ids,
        "attention_mask": result.get("attention_mask"),
        "use_cache": False,
        "logits_to_keep": 1,
    }


def effect(a, b, direction):
    a, b = a @ direction, b @ direction
    gap = float(a.mean() - b.mean())
    # The Qwen4 reference uses population variance in both classes.
    sd = float(((a.var(correction=0) + b.var(correction=0)) / 2).sqrt())
    return gap, gap / sd if sd else None


def compute(model, layers, config, dataset, options):
    wanted = options["layers"]
    from_end = options.get("position_from_end")
    last_k = options.get("last_k") or 1
    if wanted[-1] >= len(layers) or len(wanted) * config.hidden_size > 262144:
        raise ValueError("invalid Qwen4 capture inventory or vector budget")
    captured = {}

    def hook(number):
        def take(_module, _inputs, out):
            out = out[0] if isinstance(out, tuple) else out
            if from_end is not None and from_end >= out.shape[1]:
                raise ValueError("relative capture position exceeds prompt length")
            tail = out[0, -(from_end + 1) :][:1] if from_end is not None else out[0, -last_k:]
            # Do not round the sum across hyper-connection streams in BF16.
            captured[number] = tail.double().reshape(-1, config.hc_count, config.hidden_size).sum(1).mean(0)

        return take

    for number in wanted:
        layers[number].register_forward_hook(hook(number))
    splits = {}
    for split, side, prompt in dataset:
        captured.clear()
        model(**prompt)
        if len(captured) != len(wanted):
            raise ValueError("incomplete Qwen4 residual capture")
        splits.setdefault((split, side), []).append(torch.stack([captured[l] for l in wanted]))
    train_a, train_b, test_a, test_b = (
        torch.stack(splits[split, side])
        for split in ("train", "held_out")
        for side in ("positive", "negative")
    )
    rows, fit_d = [], []
    for i, number in enumerate(wanted):
        a, b, sa, sb = (x[:, i, :] for x in (train_a, train_b, test_a, test_b))
        negative_mean = b.mean(0)
        delta = a.mean(0) - negative_mean
        norm = float(delta.norm())
        unit = delta / norm if norm else None
        fit_d.append(effect(a, b, unit)[1] if unit is not None else None)
        margin, d = effect(sa, sb, unit) if unit is not None else (None, None)
        rows.append(
            dict(
                layer=number,
                norm=norm,
                unit_vector=unit.float().tolist() if unit is not None else None,
                held_out_margin=margin,
                held_out_cohens_d=d,
                negative_mean=negative_mean.float().tolist(),
                mean_residual_norm=float((sa.norm(dim=1).mean() + sb.norm(dim=1).mean()) / 2),
            )
        )
    ranked = [r for r in rows if r["held_out_cohens_d"] is not None and r["held_out_cohens_d"] > 0]
    best = max(ranked, key=lambda r: r["held_out_cohens_d"])["layer"] if ranked else None
    return dict(
        fit=dict(
            role="l_out",
            train_pairs=len(train_a),
            held_out_pairs=len(test_a),
            selected_layer=best,
            layers=rows,
        ),
        fit_cohens_d=fit_d,
    )


def screen(model, layers, config, dataset, options):
    marker = options["marker_token"]
    vector = torch.tensor(options["vector"], dtype=torch.float32)
    embeddings = options["include_embeddings"]
    mode = options["embedding_mode"]
    if marker >= config.vocab_size or len(vector) != config.hidden_size:
        raise ValueError("Qwen4 marker or direction does not match the checkpoint")
    if (
        embeddings
        and mode == "weight_edit"
        and (config.tie_word_embeddings or model.config.tie_word_embeddings)
    ):
        raise ValueError("the indexed weight editor does not edit tied embeddings")
    vector = vector / vector.norm()
    alpha = None

    def project(_module, _inputs, out):
        if alpha is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        r = vector.to(h.dtype)
        h = h - alpha * (h @ r).unsqueeze(-1) * r
        return (h,) + out[1:] if isinstance(out, tuple) else h

    def project_streams(module, args, out):
        h = out.unflatten(-1, (config.hc_count, config.hidden_size))
        return project(module, args, h).flatten(-2)

    for layer in layers:
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        mixer.register_forward_hook(project)
        layer.mlp.register_forward_hook(project)
        if embeddings and layer.ple is not None:
            if mode == "ple_output_reference":
                layer.ple.register_forward_hook(project_streams)
            else:
                layer.ple.value_proj.register_forward_hook(project)
    if embeddings:
        model.model.language_model.embed_tokens.register_forward_hook(project)

    baseline, rows = [], []
    for alpha in [None] + options["alphas"]:
        row = {"alpha": alpha}
        for i, (_, side, prompt) in enumerate(dataset):
            logits = model(**prompt).logits[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            if alpha is None:
                baseline.append(lp)
                kl = 0.0
            else:
                stock = baseline[i]
                kl = max(0.0, float((stock.exp() * (stock - lp)).sum()))
            score = row.setdefault(side, dict(n=0, marker_top1=0, mean_p_marker=0.0, mean_kl_first=0.0))
            score["n"] += 1
            score["marker_top1"] += int(lp.argmax()) == marker
            score["mean_p_marker"] += float(lp[marker].exp())
            score["mean_kl_first"] += kl
        for side in ("positive", "negative"):
            score = row[side]
            score["marker_rate"] = score["marker_top1"] / score["n"]
            for key in ("mean_p_marker", "mean_kl_first"):
                score[key] /= score["n"]
        rows.append(row)
    return dict(
        rows=rows,
        **{
            k: options[k]
            for k in (
                "marker_token",
                "direction_id",
                "source_layer",
                "include_embeddings",
                "embedding_mode",
            )
        },
    )


def main():
    mode, model_path, job_path, threads = sys.argv[1:]
    path = Path(model_path)
    if transformers.__version__ != "5.27.0.dev0" or torch.__version__ != "2.14.1+cpu":
        raise ValueError("unexpected Qwen4 runtime versions")
    origin = json.loads(distribution("transformers").read_text("direct_url.json"))["url"]
    if not origin.startswith("file://") or not origin.endswith(
        "/transformers-c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c.tar.gz"
    ):
        raise ValueError("unexpected installed Qwen4 Transformers origin")
    torch.set_num_threads(int(threads))
    if json.loads((path / "config.json").read_text())["model_type"] != "qwen4_moe":
        raise ValueError("the direction runtime requires Qwen4 MoE")
    tok = tokenizer(path)
    job = json.loads(Path(job_path).read_text())
    data = [
        (row["split"], side, inputs(tok, row[side]))
        for row in job["rows"]
        for side in ("positive", "negative")
    ]
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        disable_mmap=False,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError("missing or unexpected tensors in the indexed Qwen4 checkpoint")
    model.eval()
    layers = model.model.language_model.layers
    config = model.config.get_text_config()
    with torch.inference_mode():
        func = compute if mode == "fit" else screen
        print(json.dumps(func(model, layers, config, data, job["options"]), allow_nan=False))


if __name__ == "__main__":
    main()
