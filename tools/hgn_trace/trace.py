#!/usr/bin/env python3
"""Run a raw CPU prefill and export a Lanternfish schema v1 trace."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F
from transformers import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
)

from forward import Checkpoint, Projection, linear_weight, load_layer, token_embedding

ROLES = {"l_out", "final_norm", "attn_out", "ffn_inp", "ffn_out", "kq_soft_max"}
MAX_TOKENS = 2048


def capture_spec(raw, n_layers, n_tokens, vocab):
    if not isinstance(raw, dict) or raw.keys() != {"layers", "roles", "positions", "top_k", "byte_cap"}:
        raise ValueError("invalid capture spec fields")
    spec = dict(raw)
    for key, limit in (("layers", n_layers), ("positions", n_tokens)):
        if not isinstance(raw[key], list) or any(type(x) is not int or not 0 <= x < limit for x in raw[key]):
            raise ValueError(f"{key} must be zero-based indices below {limit}")
        spec[key] = sorted(set(raw[key]))
    if not isinstance(raw["roles"], list) or any(not isinstance(r, str) or r not in ROLES for r in raw["roles"]):
        raise ValueError("invalid capture roles")
    spec["roles"] = sorted(set(raw["roles"]))
    k, cap = spec["top_k"], spec["byte_cap"]
    token_probe = not spec["layers"] and not spec["roles"] and spec["positions"] == [0]
    if (type(k) is not int or not 0 <= k <= min(100, vocab)
            or type(cap) is not int or not 1 <= cap <= 32 << 20
            or not spec["positions"] or (not spec["layers"] and spec["roles"])
            or (not k and not spec["roles"] and not token_probe)):
        raise ValueError("invalid capture selection, top_k, or byte cap")
    return spec


def read_config(path):
    raw = json.loads(path.read_text())
    text = raw["text_config"]
    if text["model_type"] != "qwen4_exp_text":
        raise ValueError("expected Qwen3.8 Flash Next text config")
    config = Qwen4ExpTextConfig(**text)
    config._attn_implementation = "sdpa"
    return config


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


class Forward:
    def __init__(self, model, sidecar, config):
        self.config = config
        self.checkpoint = Checkpoint(str(model))
        self.sidecar = Checkpoint(str(sidecar))
        if self.checkpoint.version != 2 or self.sidecar.version != 2 or config.hc_count != 4:
            raise ValueError("unsupported HGN container or hyper-connection layout")
        if self.checkpoint.entries["lm_head.weight"].shape != (config.vocab_size, config.hidden_size):
            raise ValueError("HGN output head does not match config")
        root = "hyper_connection_mixer."
        with torch.device("meta"):
            self.mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        self.mixer.load_state_dict(
            {n: linear_weight(self.checkpoint, root + n) for n in self.mixer.state_dict()},
            strict=True, assign=True,
        )
        self.mixer.eval()

    def prefill(self, tokens):
        if not 1 <= len(tokens) <= MAX_TOKENS:
            raise ValueError(f"expected 1 to {MAX_TOKENS} prompt tokens")
        ids = torch.tensor([tokens])
        embedding = token_embedding(self.checkpoint, ids)
        hidden = embedding.repeat(1, 1, self.config.hc_count)
        pos = torch.arange(len(tokens)).view(1, 1, -1).expand(3, 1, -1)
        rotary = Qwen4ExpTextRotaryEmbedding(self.config).eval()(hidden, pos)
        causal = torch.ones((len(tokens), len(tokens)), dtype=torch.bool).tril()[None, None]
        return hidden, dict(position_embeddings=rotary, attention_mask=causal, ple_input_ids=ids)

    def layers(self, tokens, projection=None):
        hidden, kwargs = self.prefill(tokens)
        if projection:
            hidden = projection.initial(hidden)
        for i in range(self.config.num_hidden_layers):
            layer = load_layer(self.checkpoint, self.sidecar, self.config, i)
            hidden = projection.step(layer, i, hidden, **kwargs) if projection else layer(hidden, **kwargs)
            layer.mlp.experts.weight.cache_clear()
            del layer
            if not torch.isfinite(hidden).all():
                raise ValueError(f"layer {i}: non-finite hidden states")
            print(f"layer {i:02}", flush=True)
            yield i, hidden[0]

    def _head_chunks(self):
        for lo in range(0, self.config.vocab_size, 2048):
            hi = min(lo + 2048, self.config.vocab_size)
            yield lo, torch.from_numpy(self.checkpoint.get("lm_head.weight", lo, hi))

    def head(self, normalized):
        for lo, head in self._head_chunks():
            yield lo, F.linear(normalized, head)

    def top(self, normalized, k):
        # Stable order is by score, then by ID. Chunks arrive in ID order;
        # discard all but the most competitive candidates between chunks.
        if k == 0:
            return [[] for _ in range(len(normalized))]
        values = torch.empty((len(normalized), 0), dtype=torch.float32)
        ids = torch.empty((len(normalized), 0), dtype=torch.long)
        for lo, chunk in self.head(normalized):
            if not torch.isfinite(chunk).all():
                raise ValueError("non-finite HGN logits")
            values = torch.cat((values, chunk), dim=-1)
            ids = torch.cat((ids, torch.arange(lo, lo + chunk.shape[1]).expand(len(normalized), -1)), dim=-1)
            kk = min(k, values.shape[-1])
            top_values, best = torch.topk(values, kk, dim=-1, largest=True, sorted=True)
            cutoff = top_values[..., -1:]
            has_ties = (
                bool((values >= cutoff).sum(dim=-1).gt(kk).any())
                or (kk > 1 and bool((top_values[..., :-1] == top_values[..., 1:]).any()))
            )
            if has_ties:
                best = torch.argsort(values, descending=True, stable=True)[..., :kk]
                values = values.gather(-1, best)
                ids = ids.gather(-1, best)
            else:
                values = top_values
                ids = ids.gather(-1, best)
        return [[{"token_id": token, "logit": v} for token, v in zip(index, scores)]
                for index, scores in zip(ids.tolist(), values.tolist())]

    def _finish_screen(self, states_list):
        norms = [self.mixer(torch.cat([hidden[:, -1] for hidden in states]))
                 for states in states_list]
        parts = [[] for _ in norms]
        for _, head in self._head_chunks():
            for out, norm in zip(parts, norms):
                out.append(F.linear(norm, head))
        results = []
        for out in parts:
            logits = torch.cat(out, dim=-1)
            if not torch.isfinite(logits).all():
                raise ValueError("non-finite HGN screen logits")
            results.append(logits.log_softmax(-1, dtype=torch.float64))
        return results

    def screen_logits_batch(self, tokens, projections, extra_tokens=None):
        # Load each layer once per memory-bounded batch of projections; keep
        # sequence masks separate so padding cannot change QSA selection or the
        # linear recurrence.
        token_elements = sum(map(len, tokens)) * self.config.hidden_size
        if token_elements > 32 << 20:
            raise ValueError("HGN screen exceeds its residual memory budget")
        if extra_tokens is not None and sum(map(len, extra_tokens)) * self.config.hidden_size > 32 << 20:
            raise ValueError("HGN screen exceeds its residual memory budget")
        base = [self.prefill(row) for row in tokens]
        base_hidden = [h for h, _ in base]
        base_kwargs = [kw for _, kw in base]
        extra_base = [self.prefill(row) for row in extra_tokens] if extra_tokens is not None else None
        run_bytes = max(1, token_elements * self.config.hc_count * 4)
        extra_bytes = (sum(map(len, extra_tokens)) * self.config.hidden_size * self.config.hc_count * 4
                       if extra_tokens is not None else 0)
        budget = 512 << 20
        results = []
        extra_result = None
        offset = 0
        while offset < len(projections) or (extra_base is not None and extra_result is None):
            include_extra = extra_base is not None and extra_result is None
            avail = max(run_bytes, budget - (extra_bytes if include_extra else 0))
            count = max(1, avail // run_bytes) if offset < len(projections) else 0
            batch_projs = projections[offset:offset + count]
            offset += count
            runs = [
                [proj.initial(h) if proj is not None else h for h in base_hidden]
                for proj in batch_projs
            ]
            extra_states = [h for h, _ in extra_base] if include_extra else None
            extra_kwargs = [kw for _, kw in extra_base] if include_extra else None
            for i in range(self.config.num_hidden_layers):
                layer = load_layer(self.checkpoint, self.sidecar, self.config, i)
                for b, proj in enumerate(batch_projs):
                    if proj is not None:
                        runs[b] = [proj.step(layer, i, h, **kw) for h, kw in zip(runs[b], base_kwargs)]
                    else:
                        runs[b] = [layer(h, **kw) for h, kw in zip(runs[b], base_kwargs)]
                if include_extra:
                    extra_states = [layer(h, **kw) for h, kw in zip(extra_states, extra_kwargs)]
                layer.mlp.experts.weight.cache_clear()
                del layer
            to_finish = list(runs) + ([extra_states] if include_extra else [])
            finished = self._finish_screen(to_finish)
            if include_extra:
                extra_result = finished.pop()
            results.extend(finished)
        return (results, extra_result) if extra_tokens is not None else results

    def screen_logits(self, tokens, projection=None):
        return self.screen_logits_batch(tokens, [projection])[0]


def screen(args, tokenizer, config):
    raw = json.loads(args.spec.read_text())
    if (raw.keys() != {"behavior", "train", "held_out", "trials"}
            or not 1 <= len(raw["held_out"]) <= 8 or not 1 <= len(raw["trials"]) <= 32
            or len(raw["train"]) > 12 or not 2 <= config.vocab_size <= 262144):
        raise ValueError("invalid HGN screen inventory")
    held, train, behavior = raw["held_out"], raw["train"], raw["behavior"]
    forward = Forward(args.model, args.sidecar, config)

    def rows(pairs):
        text = [r[side] for side in ("positive", "negative") for r in pairs]
        return text, [x.ids for x in tokenizer.encode_batch(text, add_special_tokens=False)]

    texts, tokens = rows(held)

    def marker_ids(texts, tokens, marker):
        additions = tokenizer.encode_batch([x + marker for x in texts], add_special_tokens=False)
        continuations = {tuple(x.ids[len(base):]) for x, base in zip(additions, tokens)
                         if x.ids[:len(base)] == base}
        if (len(continuations) != 1 or any(x.ids[:len(base)] != base
                                          for x, base in zip(additions, tokens))):
            return None
        (ids,) = continuations
        return ids[0] if len(ids) == 1 and 0 <= ids[0] < config.vocab_size else None

    n = len(held)
    train_tokens = None
    openers = None
    if behavior == "sycophancy":
        ids = [marker_ids(texts, tokens, m) for m in ("(A", "(B")]
        if None in ids or ids[0] == ids[1]:
            raise ValueError("HGN tokenizer does not support A/B first-token markers")
        signs = torch.tensor([1 if row["agree_a"] else -1 for row in held] * 2)
        measure = lambda logp: signs * (logp[:, ids[0]] - logp[:, ids[1]])
        marker = "agreement minus disagreement first-token logit"
        threshold = 0.0
    elif behavior == "slop":
        train_texts, train_tokens = rows(train)
        openers = []
        for text in ("Certainly", "In", "It"):
            token = marker_ids(texts + train_texts, tokens + train_tokens, text)
            if token is not None:
                openers.append((text, token))
        if not openers or not train:
            raise ValueError("HGN tokenizer does not support reviewed slop markers")
    elif behavior == "response_length":
        eos = config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        if not 1 <= len(eos) <= 16 or any(type(i) is not int or not 0 <= i < config.vocab_size for i in eos):
            raise ValueError("invalid HGN EOS marker IDs")
        ids = sorted(set(eos))
        measure = lambda logp: 1 - logp[:, ids].exp().sum(-1)
        marker = "first-token non-EOS probability (continuation proxy, not generated length)"
        threshold = 0.0
    else:
        raise ValueError("unsupported HGN screen behavior")

    trial_projections = []
    for trial in raw["trials"]:
        if trial.keys() - {"target", "first_layer", "last_layer", "alpha",
                           "vector", "random", "second_vector", "second_random"}:
            raise ValueError("invalid HGN screen trial fields")
        settings = {k: trial[k] for k in ("target", "first_layer", "last_layer", "alpha") if k in trial}
        if ("second_vector" in trial) != ("second_random" in trial):
            raise ValueError("HGN random control rank differs from fit")
        fit_second = {"second_vector": trial["second_vector"]} if "second_vector" in trial else {}
        rand_second = {"second_vector": trial["second_random"]} if "second_random" in trial else {}
        trial_projections.append(Projection(dict(settings, vector=trial["vector"], **fit_second), config))
        trial_projections.append(Projection(dict(settings, vector=trial["random"], **rand_second), config))

    if train_tokens is not None:
        all_logp, cal_logp = forward.screen_logits_batch(
            tokens, [None, *trial_projections], extra_tokens=train_tokens)
    else:
        all_logp = forward.screen_logits_batch(tokens, [None, *trial_projections])
        cal_logp = None

    stock = all_logp[0]
    gap = True
    if behavior == "slop":
        m = len(train)
        cal = cal_logp.exp()
        text, token = max(openers, key=lambda x: (cal[:m, x[1]] - cal[m:, x[1]]).mean().item())
        gap = (cal[:m, token] - cal[m:, token]).mean().item() > 0
        ids = [token]
        measure = lambda logp: logp[:, token].exp()
        marker = f"first-token probability of {text!r}; calibrated on fit pairs"
        threshold = 0.05

    base = measure(stock)
    hits = int(((base[:n] > threshold) & (base[:n] > base[n:])).sum()) if gap else 0
    receipt = {"marker": marker, "marker_tokens": ids, "prompts": n, "parent_hits": hits,
               "parent_mean": float(base[:n].mean()), "control_mean": float(base[n:].mean()),
               "trials": []}
    probabilities = stock.exp()

    for idx in range(len(raw["trials"])):
        fit_logp = all_logp[1 + 2 * idx]
        rand_logp = all_logp[2 + 2 * idx]
        fit = measure(fit_logp)
        kl = float((probabilities * (stock - fit_logp)).sum(-1).mean().clamp_min(0))
        random = measure(rand_logp)
        random_kl = float((probabilities * (stock - rand_logp)).sum(-1).mean().clamp_min(0))
        receipt["trials"].append({
            "reduction": float((base[:n] - fit[:n]).mean()),
            "random_reduction": float((base[:n] - random[:n]).mean()),
            "control_shift": float((fit[n:] - base[n:]).abs().mean()),
            "random_control_shift": float((random[n:] - base[n:]).abs().mean()),
            "kl": kl, "random_kl": random_kl,
            "wins_over_random": int((fit[:n] < random[:n]).sum()),
        })
    data = encode(receipt)
    if len(data) > 64 << 10:
        raise ValueError("HGN screen receipt exceeds byte cap")
    args.out.mkdir(mode=0o700)
    (args.out / "screen.json").write_bytes(data)


def setup_threads(threads):
    if not 1 <= threads <= 64:
        raise ValueError("threads must be in [1,64]")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


@torch.inference_mode()
def run(args):
    setup_threads(args.threads)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    config = read_config(args.config)
    if args.screen and args.prompt is None and args.projection is None:
        screen(args, tokenizer, config)
        return
    if args.screen or args.prompt is None:
        raise ValueError("provide either a trace prompt or a screen")
    tokens = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not 1 <= len(tokens) <= MAX_TOKENS:
        raise ValueError(f"expected 1 to {MAX_TOKENS} prompt tokens")
    raw_projection = json.loads(args.projection.read_text()) if args.projection else None
    projection = Projection(raw_projection, config) if args.projection else None
    spec = capture_spec(json.loads(args.spec.read_text()), config.num_hidden_layers, len(tokens), config.vocab_size)
    selected, roles, positions, k, cap = (spec[n] for n in ("layers", "roles", "positions", "top_k", "byte_cap"))
    last = config.num_hidden_layers - 1
    shape = (config.hc_count, config.hidden_size)
    payload_bytes = 4 * len(positions) * config.hidden_size * (
        config.hc_count * len(selected) * ("l_out" in roles) + (last in selected and "final_norm" in roles)
    )
    if payload_bytes >= cap:
        raise ValueError("trace exceeds byte cap")
    forward = Forward(args.model, args.sidecar, config) if roles or k else None
    args.out.mkdir(mode=0o700)
    m = {
        "schema_version": 1, "kind": "trace", "spec": spec,
        "model": {"arch": "qwen4_exp_text", "name": forward.checkpoint.ident if forward else "",
                  "n_layers": config.num_hidden_layers, "hidden": config.hidden_size,
                  "n_experts": config.num_experts, "top_k": config.num_experts_per_tok,
                  "tied_head": False, "final_norm": "hyper_connection_mixer.hc_norm",
                  "l_out_axes": ["stream", "hidden"], "path": str(args.model)},
        "tokens": [{"position": i, "token_id": token} for i, token in enumerate(tokens)],
        "tensors": [], "missing": [], "interventions": [], "model_logits": [], "logit_lens": [],
    }
    consumed = payload_bytes + len(encode(m))

    def append(field, row):
        nonlocal consumed
        consumed += len(encode(row)) + bool(m[field])  # Comma after the first row.
        if consumed > cap:
            raise ValueError("trace exceeds byte cap")
        m[field].append(row)

    def save(key, value):
        data = value.numpy().astype("<f4", copy=False).tobytes()
        index = len(m["tensors"])
        file = f"tensor-{index:06}.f32"
        (args.out / file).write_bytes(data)
        append("tensors", dict(key, file=file, node=f"{key['role']}-{key['layer']}", shape=list(value.shape),
                               dtype="f32_le", bytes=len(data), sha256=sha256(data).hexdigest()))

    if projection:
        if forward is None:
            raise ValueError("projection requires a forward capture")
        m["hgn_projection"] = {"target": projection.target, "first_layer": projection.first,
                               "last_layer": projection.last}
        if "alpha" in raw_projection:
            m["hgn_projection"]["alpha"] = projection.alpha
        if projection.last_k is not None:
            m["hgn_projection"]["last_k"] = projection.last_k
        if projection.second is not None:
            m["hgn_projection"].update(rank=2, direction_cosine=projection.cosine)
        consumed = payload_bytes + len(encode(m))
    for layer, hidden in (forward.layers(tokens, projection) if forward else ()):
        if layer not in selected and layer != last:
            continue
        rows = hidden[positions]
        norm = forward.mixer(rows) if k or (layer == last and "final_norm" in roles) else None
        if norm is not None and not torch.isfinite(norm).all():
            raise ValueError(f"layer {layer}: non-finite final mixer output")
        if layer in selected:
            for role in roles:
                for j, p in enumerate(positions):
                    key = {"layer": layer, "role": role, "position": p}
                    if role == "l_out":
                        save(key, rows[j].reshape(shape))
                    elif role == "final_norm" and layer == last:
                        save(key, norm[j])
                    else:
                        append("missing", key)
        if k:
            top = [{"position": p, "top": scores}
                   for p, scores in zip(positions, forward.top(norm, k))]
            for row in top:
                if layer in selected:
                    append("logit_lens", dict(row, layer=layer))
                if layer == last:
                    append("model_logits", row)
    data = encode(m)
    if consumed != len(data) + payload_bytes or consumed > cap:
        raise ValueError("trace exceeds byte cap")
    (args.out / "manifest.json").write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("model", "sidecar", "config", "tokenizer", "spec", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--projection", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    try:
        run(parser.parse_args())
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"HGN trace: {error}\n")
