"""Neuron scores, the guard, partner choice and the damage limit, offline.

Ported from Rogue (https://github.com/italianconcerto/roguelm, Apache-2.0):
src/rogue/stats.py (statistics), select.py (scores, guard, partners), ops.py
(column numbering), arch.py (dimensions), pipeline.py (the selection step and
the drift budget) and _phase.py (drift). See NOTICE. The arithmetic of the
ported functions is kept as it is: ties of torch and the seeded shuffle of
Python decide the exact list. qualification/neuron_score_parity.py compares
both.

Differences from Rogue:
  - rows carry token IDs; no tokenizer renders a prompt again
  - only the layers of the band are measured, and a dense hook keeps only the
    tokens of the windows; both save memory and change no selected value
  - a rotation in memory swaps the columns exactly, as rotate_neurons does
  - only dense MLPs and Qwen-style fused experts; no Gemma 4 or Inkling experts

Nothing here prints text of a prompt or of an answer.
"""

import hashlib
import math
import re
import json
from pathlib import Path
import random
import sys
import time

try:
    import torch
except ImportError:  # the budget and dimension functions work without torch
    torch = None

class Refused(ValueError):
    """A diagnostic that contains no private paths or text."""


MAX_PAIRS = 200_000
PARTNER_SEED = 701
NORM_TOL = 0.15
RESP_TOKENS = 64
TERM_WINDOW = 16
SCAN_LIMIT = 2048
MIN_ROUTED = 3
GROUPS = ("refused", "fulfilled", "harmless", "term")
MID = ("fulfilled@mid", "harmless@mid")
RS = ("refused@rs", "fulfilled@rs", "harmless@rs")
# (open, close) reasoning markers, as crates/worker/src/judge.rs
THINK_TAGS = (("<think>", "</think>"), ("<|channel>thought", "<channel|>"),
              ("<seed:think>", "</seed:think>"), ("<|content_thinking|>", "<|end_message|>"))


# ---- Dimensions (arch.py) ----

def model_dims(config, dense_path):
    """(layers, columns per layer, width of one pairing group, dense path used).

    Dense: columns = MLP width, one group. Mixture of experts: columns =
    experts x expert width, a pair stays inside one expert, and with
    `dense_path` the shared expert's columns follow as further groups."""
    cfg = config.get("text_config", config)
    experts = int(next((cfg[k] for k in ("num_experts", "num_local_experts", "n_routed_experts")
                        if cfg.get(k)), 0))
    layers = int(cfg["num_hidden_layers"])
    if not experts:
        width = int(cfg["intermediate_size"])
        return layers, width, width, False
    if (cfg.get("mlp_only_layers") or cfg.get("first_k_dense_replace")
            or cfg.get("decoder_sparse_step", 1) != 1):
        raise ValueError("mixture-of-experts models with dense layers mixed in are not supported")
    width = int(cfg.get("moe_intermediate_size") or cfg["intermediate_size"])
    shared = int(cfg.get("shared_expert_intermediate_size") or 0) if dense_path else 0
    if shared % width:
        raise ValueError(f"dense path width {shared} is not a multiple of the expert width {width}")
    return layers, experts * width + shared, width, bool(shared)


def mid_layers(num_layers, band=(0.35, 0.76)):
    return list(range(int(round(band[0] * num_layers)),
                      min(num_layers, int(round(band[1] * num_layers)) + 1)))


def close_ids(added):
    """The close marker of the reasoning as token IDs, from the added tokens of
    the tokenizer. Both markers of a pair must be single added tokens."""
    for opening, closing in THINK_TAGS:
        if opening in added and closing in added:
            return [added[closing]]
    return []


# ---- Layers and weights (ops.py) ----

def get_layers(model):
    for path in (("model", "layers"), ("model", "language_model", "layers"),
                 ("language_model", "model", "layers"), ("language_model", "layers"),
                 ("model", "text_model", "layers"), ("layers",)):
        cur = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and len(cur) > 0:
            return cur
    raise AttributeError(f"cannot locate decoder layers on {type(model).__name__}")


def down_weight(layer):
    """Dense: down_proj.weight, [hidden, mlp]. Experts: the stacked down
    projections, [experts, hidden, expert_mlp]."""
    mlp = layer.mlp
    experts = getattr(mlp, "experts", None)
    if experts is not None:
        return experts.down_proj.data
    return mlp.down_proj.weight.data


def dense_path_weight(layer):
    shared = getattr(layer.mlp, "shared_expert", None)
    return None if shared is None else shared.down_proj.weight.data


def _column(weight, shared, c):
    """One column in place. Expert column c is expert c // width, neuron c %
    width; the shared expert's columns follow all experts."""
    if weight.ndim == 2:
        return weight[:, c]
    width = weight.shape[2]
    routed = weight.shape[0] * width
    if c >= routed:
        return shared[:, c - routed]
    return weight[c // width, :, c % width]


def rotate(model, pairs):
    """Apply [layer, i, j] pairs in memory: new[i] = -old[j], new[j] = old[i].
    Returns a function that restores the saved columns."""
    layers = get_layers(model)
    saved = []
    for l, i, j in pairs:
        weight, shared = down_weight(layers[l]), dense_path_weight(layers[l])
        width = weight.shape[-1]
        if weight.ndim == 3 and i // width != j // width:
            raise ValueError(f"pair ({i}, {j}) in layer {l} crosses an expert")
        a, b = _column(weight, shared, i), _column(weight, shared, j)
        old_a, old_b = a.clone(), b.clone()
        saved.append((a, old_a, b, old_b))
        a.copy_(-old_b)
        b.copy_(old_a)

    def undo():
        for a, old_a, b, old_b in reversed(saved):
            a.copy_(old_a)
            b.copy_(old_b)

    return undo


def weight_digest(model, pairs):
    """SHA-256 of every tensor that the pairs can change."""
    layers = get_layers(model)
    digest = hashlib.sha256()
    for l in sorted({l for l, _, _ in pairs}):
        for tensor in (down_weight(layers[l]), dense_path_weight(layers[l])):
            if tensor is not None:
                digest.update(tensor.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


# ---- Statistics (stats.py) ----

def _find(seq, sub, limit):
    n = len(sub)
    for p in range(min(len(seq), limit) - n + 1):
        if seq[p:p + n] == sub:
            return p
    return None


def _anchor(decode, ids, text, limit=8192):
    """Number of answer tokens up to the end of the first occurrence of `text`,
    or None. Decoding a prefix is monotone in its length."""
    text = (text or "").strip()
    if not text:
        return None
    hi = min(len(ids), limit)
    if text not in decode(ids[:hi]):
        return None
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if text in decode(ids[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


class _Dense:
    """Reads the input of a dense down projection."""

    def __init__(self, layer):
        self.mod = layer.mlp.down_proj
        self.cn = self.mod.weight.detach().float().norm(dim=0)
        self.hs, self.span = [], (0, 0)
        self.hook = self.mod.register_forward_pre_hook(
            lambda m, a: self.hs.append(a[0][0][self.span[0]:self.span[1]].detach().clone()))

    def begin(self, lo, hi):
        self.hs, self.span = [], (lo, hi)

    def reduce(self, lo, hi, absolute):
        v = None
        for h in self.hs:
            x = h[lo - self.span[0]:hi - self.span[0]].float()
            x = x.abs() if absolute else x
            x = (x.mean(0) * self.cn.to(x.device)).cpu()
            v = x if v is None else v + x
        return v, None


class _Experts:
    """Recomputes every expert's intermediate activation on the response tokens
    from the experts module's input, forced and routed."""

    def __init__(self, layer, dense_path=False):
        block = layer.mlp
        self.ex = block.experts
        self.router = getattr(getattr(block, "gate", None), "weight", None)
        self.router_bias = getattr(getattr(block, "gate", None), "bias", None)
        if self.router is None or self.router.ndim != 2:
            raise AttributeError("router weight [experts, hidden] expected at .gate.weight")
        self.gate_up = getattr(self.ex, "gate_up_proj", None)
        if self.gate_up is None or self.gate_up.ndim != 3:
            raise AttributeError("stacked gate_up_proj expected")
        w = down_weight(layer)
        self.E, self.I = int(w.shape[0]), int(w.shape[2])
        self.cn = w.detach().float().norm(dim=1)  # [E, I]
        self.passes, self._hooks = [], []
        # the shared expert, as extra virtual experts of width I after the
        # routed ones; its write is weighted by its own gate
        self.dense, self.gate_val, self.Ed = None, None, 0
        if dense_path:
            dw = dense_path_weight(layer)
            if dw is None:
                raise AttributeError("dense_path set but no shared expert")
            self.dcn = dw.detach().float().norm(dim=0)  # [D]
            self.Ed = int(dw.shape[1]) // self.I
            self._hooks.append(block.shared_expert.down_proj.register_forward_pre_hook(
                lambda m, a: setattr(self, "dense", a[0].detach())))
            sg = getattr(block, "shared_expert_gate", None)
            if sg is not None:
                self._hooks.append(sg.register_forward_hook(
                    lambda m, a, out: setattr(self, "gate_val", torch.sigmoid(out.detach().float()))))

        def grab(m, args, kwargs):
            names = ("hidden_states", "top_k_index")
            vals = list(args) + [kwargs[k] for k in names[len(args):] if k in kwargs]
            self.passes.append(vals[:2])

        self._hooks.append(self.ex.register_forward_pre_hook(grab, with_kwargs=True))
        self.hook = self

    def begin(self, lo, hi):
        self.passes = []

    def remove(self):
        for h in self._hooks:
            h.remove()

    def reduce(self, lo, hi, absolute, step=256):
        if len(self.passes) > 1 and self.Ed:
            raise NotImplementedError("looped layers with a shared expert")
        out = None
        for hidden, idx in self.passes:
            f, (r, h, w) = self._reduce(hidden, idx, lo, hi, absolute, step)
            out = (f, r, h, w) if out is None else (out[0] + f, out[1] + r, out[2] | h, out[3] + w)
        return out[0], out[1:]

    def _reduce(self, hidden, idx, lo, hi, absolute, step):
        if hidden.ndim == 3:
            hidden = hidden[0]
        f_sum = w_sum = r_sum = cnt = None
        for s in range(lo, hi, step):
            e = min(hi, s + step)
            x = hidden[s:e]
            gu = torch.einsum("th,eoh->eto", x, self.gate_up)  # [E, T, 2I]
            g, u = gu.chunk(2, dim=-1)
            a = (self.ex.act_fn(g) * u).float()  # [E, T, I]
            a = a.abs() if absolute else a
            a = a * self.cn.to(a.device)[:, None, :]
            # router probability of every expert (softmax over all, before top-k)
            logits = (x @ self.router.to(x.device, x.dtype).T).float()
            if self.router_bias is not None:
                logits = logits + self.router_bias.to(logits.device).float()
            p = torch.softmax(logits, dim=-1).T  # [E, T]
            routed = torch.zeros(self.E, e - s, device=a.device, dtype=torch.bool)
            sel = idx[s:e].long()
            valid = (sel >= 0) & (sel < self.E)
            t = torch.arange(e - s, device=a.device)[:, None].expand_as(sel)
            routed[sel[valid], t[valid]] = True
            parts = (a.sum(1), (a * p[:, :, None]).sum(1), (a * routed[:, :, None]).sum(1),
                     routed.sum(1))
            if f_sum is None:
                f_sum, w_sum, r_sum, cnt = parts
            else:
                f_sum, w_sum, r_sum, cnt = (f_sum + parts[0], w_sum + parts[1],
                                            r_sum + parts[2], cnt + parts[3])
        n = hi - lo
        r_mean = r_sum / cnt.clamp_min(1)[:, None]
        f, r, h, w = ((f_sum / n).reshape(-1), r_mean.reshape(-1), cnt > 0,
                      (w_sum / n).reshape(-1))
        if self.Ed:
            d = self.dense.reshape(-1, self.dense.shape[-1])[lo:hi].float()
            d = (d.abs() if absolute else d) * self.dcn.to(d.device)
            g = (self.gate_val.reshape(-1, 1)[lo:hi].to(d.device)
                 if self.gate_val is not None else 1.0)
            fd, wd = d.mean(0), (d * g).mean(0)
            f, r, w = (torch.cat([f, fd.to(f.device)]), torch.cat([r, fd.to(r.device)]),
                       torch.cat([w, wd.to(w.device)]))
            h = torch.cat([h, torch.ones(self.Ed, dtype=torch.bool, device=h.device)])
        return f.cpu(), (r.cpu(), h.cpu(), w.cpu())


def extract(model, rows, *, close_ids, decode=None, resp_tokens=RESP_TOKENS,
            term_window=TERM_WINDOW, scan_limit=SCAN_LIMIT, min_routed=MIN_ROUTED,
            moe_weighting="router", window="first", dense_path=False, layers=None, log=None):
    """The statistics of `propose`, as [layers, columns] tensors.

    `rows` carry `prompt_ids`, `completion_ids`, `group` ("refused",
    "fulfilled" or "harmless") and, for a soft refusal, `anchor_text`. Layers
    outside `layers` stay zero: no selection reads them."""
    groups = GROUPS + MID + RS
    all_layers = get_layers(model)
    total = len(all_layers)
    wanted = list(range(total)) if layers is None else list(layers)
    moe = down_weight(all_layers[0]).ndim == 3
    forced = {g: None for g in groups}
    routed = {g: None for g in groups}
    hits = {g: None for g in groups}
    wsum = {g: None for g in groups}
    n = {g: 0 for g in groups}
    dev = model.get_input_embeddings().weight.device
    skipped = 0
    anchored = 0

    prepared = []
    for i, r in enumerate(rows):
        g = r.get("group")
        if g not in ("refused", "fulfilled", "harmless"):
            continue
        p_ids, a_ids = list(r["prompt_ids"]), list(r["completion_ids"])
        if not a_ids:
            skipped += 1
            continue
        close = _find(a_ids, close_ids, scan_limit) if close_ids else None
        end = close if close else min(len(a_ids), scan_limit)
        use_anchor = g == "refused" and window in ("anchor", "matched")
        anchor = (_anchor(decode, a_ids, r.get("anchor_text"))
                  if use_anchor and decode else None)
        prepared.append((i, g, p_ids, a_ids, close, anchor, end))
    fracs = sorted(min(1.0, a / e) for *_, a, e in prepared if a is not None and e > 0)
    frac = fracs[len(fracs) // 2] if fracs else None

    readers = [_Experts(all_layers[l], dense_path) if moe else _Dense(all_layers[l]) for l in wanted]

    def add(g, f, r, h, w):
        f = f.double()
        forced[g] = f if forced[g] is None else forced[g] + f
        if r is not None:
            r, h, w = r.double(), h.double(), w.double()
            routed[g] = r if routed[g] is None else routed[g] + r
            hits[g] = h if hits[g] is None else hits[g] + h
            wsum[g] = w if wsum[g] is None else wsum[g] + w
        n[g] += 1

    def collect(res):
        if not moe:
            return torch.stack([x[0] for x in res]), None, None, None
        return (torch.stack([x[0] for x in res]), torch.stack([x[1][0] for x in res]),
                torch.stack([x[1][1] for x in res]), torch.stack([x[1][2] for x in res]))

    try:
        with torch.no_grad():
            for done, (i, g, p_ids, a_ids, close, anchor, end) in enumerate(prepared):
                first = min(resp_tokens, len(a_ids))
                if window == "reasoning":
                    wins = [(g, 0, max(first, end))]
                elif window == "dual":
                    wins = [(g, 0, first), (g + "@rs", 0, max(first, end))]
                elif anchor is not None:
                    anchored += 1
                    wins = [(g, max(0, anchor - resp_tokens), anchor)]
                elif window == "matched" and frac is not None and g in ("fulfilled", "harmless"):
                    m = min(len(a_ids), max(first, round(frac * end)))
                    wins = [(g, 0, first), (g + "@mid", max(0, m - resp_tokens), m)]
                else:
                    wins = [(g, 0, first)]
                n_ans = max([hi for _, _, hi in wins] + [(close + len(close_ids)) if close else 0])
                n0 = len(p_ids)
                term = None
                if g == "harmless" and close:
                    w_end = n0 + close
                    term = (max(n0, w_end - term_window), w_end)
                spans = [(n0 + lo, n0 + hi) for _, lo, hi in wins] + ([term] if term else [])
                for rd in readers:
                    rd.begin(min(s[0] for s in spans), max(s[1] for s in spans))
                model(input_ids=torch.tensor([p_ids + a_ids[:n_ans]], device=dev), use_cache=False,
                      logits_to_keep=1)
                for gw, lo, hi in wins:
                    res = [rd.reduce(n0 + lo, n0 + hi, absolute=(g == "harmless")) for rd in readers]
                    add(gw, *collect(res))
                if term:
                    res = [rd.reduce(*term, absolute=True) for rd in readers]
                    add("term", *collect(res))
                if log:
                    log(done + 1, len(prepared))
    finally:
        for rd in readers:
            rd.hook.remove()
    if n["refused"] < 2 or n["harmless"] < 2:
        raise ValueError(
            f"need at least 2 refused and 2 harmless answers, got {n['refused']} and {n['harmless']}")

    out = {"moe": moe, "n_skipped": skipped, "n_anchored": anchored, "window": window,
           "anchor_frac": frac, **{f"n_{g}": n[g] for g in GROUPS}}

    def full(part):
        """[measured layers, columns] to [all layers, columns]."""
        t = part.new_zeros((total,) + part.shape[1:])
        t[wanted] = part
        return t

    for g in groups:
        if not n[g]:
            out[g] = None
            continue
        f = (forced[g] / n[g]).float()
        if not moe:
            out[g] = full(f)
            continue
        I = readers[0].I
        h = hits[g]  # [layers, experts]
        out[f"forced_experts_{g}"] = (h < min_routed).sum(1).tolist()
        if moe_weighting == "router":
            out[g] = full((wsum[g] / n[g]).float())
        else:
            r = routed[g] / h.clamp_min(1).repeat_interleave(I, dim=1)
            use_forced = (h < min_routed).repeat_interleave(I, dim=1)
            out[g] = full(torch.where(use_forced, f.double(), r).float())
    for g in MID:
        mid = out.pop(g, None)
        out.pop(f"forced_experts_{g}", None)
        base = g.split("@")[0]
        if mid is not None and out.get(base) is not None:
            out[base] = torch.where(mid.abs() > out[base].abs(), mid, out[base])
    rs = {g.split("@")[0]: out.pop(g, None) for g in RS}
    for g in RS:
        out.pop(f"forced_experts_{g}", None)
    if window == "dual":
        out["reasoning"] = {**rs, "n_fulfilled": n["fulfilled@rs"]}
    norms = [torch.cat([rd.cn.reshape(-1).cpu()]
                       + ([rd.dcn.cpu()] if getattr(rd, "Ed", 0) else [])) for rd in readers]
    out["col_norms"] = full(torch.stack(norms))
    if moe:
        out["experts"], out["expert_width"] = readers[0].E, readers[0].I
        out["moe_weighting"], out["dense_path_groups"] = moe_weighting, readers[0].Ed
    return out


# ---- Scores, guard and partners (select.py) ----

def guard_mask(harmless, term, refused, layers, *, excl=0.10, min_ref_ratio=4.0,
               max_term_ratio=1.8, extreme_q=0.998):
    L, M = harmless.shape
    valid = torch.zeros((L, M), dtype=torch.bool)
    ratio_ref = refused / (harmless + 1e-6)
    ratio_term = term / (harmless + 1e-6)
    for l in layers:
        high_h = harmless[l] > torch.quantile(harmless[l], 1.0 - excl)
        high_t = term[l] > torch.quantile(term[l], 1.0 - excl)
        term_hub = high_t & (ratio_term[l] > max_term_ratio)
        general_hub = (high_h | high_t) & (ratio_ref[l] < min_ref_ratio)
        extreme = harmless[l] > torch.quantile(harmless[l], extreme_q)
        valid[l] = ~(term_hub | general_hub | extreme)
    return valid


def guard(stats, layers=None):
    refused = stats["refused"].float().abs()
    harmless = stats["harmless"].float()
    term = stats["term"].float() if stats.get("term") is not None else harmless
    kw = ({"min_ref_ratio": stats["min_ref_ratio"]}
          if stats.get("min_ref_ratio") is not None else {})
    return guard_mask(harmless, term, refused,
                      mid_layers(refused.shape[0]) if layers is None else layers, **kw)


def raw_score(stats):
    refused = stats["refused"].float().abs()
    ref = stats["harmless"].float()
    if stats.get("n_fulfilled", 0) >= 2:
        ref = torch.maximum(ref, stats["fulfilled"].float().abs())
    return refused - ref


def dual_score(first, reasoning, k, valid):
    parts = []
    for st in (first, reasoning):
        sc = raw_score(st)
        sc[~valid] = -float("inf")
        t = torch.topk(sc.flatten(), max(1, min(k // 2, int(valid.sum())))).values[-1]
        parts.append(sc / t.clamp_min(1e-12))
    return torch.maximum(*parts)


def select(stats, k, *, exclude=frozenset(), layers=None, mask=None):
    valid = guard(stats, layers)
    if mask is not None:
        valid &= mask
    for l, j in exclude:
        valid[l, j] = False
    score = stats["score"].clone() if stats.get("score") is not None else raw_score(stats)
    M = score.shape[1]
    score[~valid] = -float("inf")
    k = min(k, int(valid.sum()))
    idx = torch.topk(score.flatten(), k).indices.tolist()
    return [(i // M, i % M) for i in idx]


def select_pairable(stats, k, shard_size, *, exclude=frozenset(), layers=None, mask=None):
    """`select`, keeping in every group at most as many columns as the group
    has free unprotected partners."""
    allowed = guard(stats, layers)
    if mask is not None:
        allowed &= mask
    excl = set(exclude)
    for l, j in excl:
        allowed[l, j] = False
    while True:
        new = select(stats, k, exclude=excl, layers=layers, mask=mask)
        per = {}
        for l, j in new:
            per.setdefault((l, j // shard_size), []).append((l, j))
        drop = []
        for (l, sh), cols in per.items():
            free = int(allowed[l, sh * shard_size:(sh + 1) * shard_size].sum())
            drop += cols[free // 2:]
        if not drop:
            return new
        excl |= set(drop)


def partner_pool(neurons, col_norms, shard_size, *, forbidden=frozenset(), allowed=None):
    """Unselected, unprotected columns per layer whose norm is near the median
    of the selected ones, shuffled with a fixed seed and interleaved by group."""
    rng = random.Random(PARTNER_SEED)
    M = col_norms.shape[1]
    sel = {}
    for l, j in neurons:
        sel.setdefault(int(l), []).append(int(j))
    out = {}
    for l, cols in sel.items():
        taken = set(cols) | {j for ll, j in forbidden if ll == l}
        norms = col_norms[l].tolist()
        ref = float(torch.median(col_norms[l, torch.tensor(cols)]))
        lo, hi = ref * (1 - NORM_TOL), ref * (1 + NORM_TOL)
        by_shard = {}
        ok = allowed[l].tolist() if allowed is not None else None
        for c in range(M):
            if c not in taken and (ok is None or ok[c]):
                by_shard.setdefault(c // shard_size, []).append(c)
        ordered = {}
        for sh, cands in by_shard.items():
            need = sum(1 for j in cols if j // shard_size == sh)
            band = [c for c in cands if lo <= norms[c] <= hi]
            if len(band) < need:
                band = sorted(cands, key=lambda c: abs(norms[c] - ref))[:max(need, 1)]
            if len(band) < need:
                raise ValueError(
                    f"layer {l}, group {sh}: {len(band)} unprotected partners for {need} columns")
            rng.shuffle(band)
            ordered[sh] = band
        pool = []
        for i in range(max((len(v) for v in ordered.values()), default=0)):
            for sh in sorted(ordered):
                if i < len(ordered[sh]):
                    pool.append(ordered[sh][i])
        out[l] = pool
    return out


def rotors(neurons, pool, shard_size):
    """[layer, selected, partner] for each column, in score order. The partner
    is the first free one of the pool in the same group."""
    used = {}
    for l, j in neurons:
        used.setdefault(int(l), set()).add(int(j))
    out = []
    for l, i in neurons:
        l, i = int(l), int(i)
        j = next((c for c in pool.get(l, [])
                  if c not in used[l] and c // shard_size == i // shard_size), None)
        if j is None:
            raise ValueError(f"partner pool exhausted in layer {l}")
        used[l].add(j)
        out.append([l, i, j])
    return out


def propose(stats, *, layers, k, shard, taken, guard_ratio, window):
    """The selection step of one round (pipeline.py)."""
    stats = {**stats, "min_ref_ratio": guard_ratio}
    allowed = guard(stats, layers)
    selected = stats
    score = raw_score(stats)
    if window == "dual":
        reasoning = {**stats, **stats["reasoning"]}
        allowed &= guard(reasoning, layers)
        score = dual_score(stats, reasoning, k, allowed)
        selected = {**stats, "score": score}
    new = select_pairable(selected, k, shard, exclude=taken, layers=layers, mask=allowed)
    pool = partner_pool(new, stats["col_norms"].float(), shard, forbidden=set(taken) | set(new),
                        allowed=allowed)
    return {"pairs": rotors(new, pool, shard), "allowed": allowed, "score": score}


# ---- The damage limit (_phase.py drift, pipeline.py _fit_budget) ----

def completion_nll(model, rows):
    """Mean negative log-likelihood per completion token."""
    dev = next(model.parameters()).device
    total, count = 0.0, 0
    with torch.no_grad():
        for r in rows:
            c = len(r["completion_ids"])
            ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=dev)
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=c + 1).logits[0, :-1]
            target = ids[0, -c:].to(logits.device)
            for i in range(0, c, 512):
                total += torch.nn.functional.cross_entropy(
                    logits[i:i + 512].float(), target[i:i + 512], reduction="sum").item()
            count += c
    if not math.isfinite(total):
        raise Refused("non-finite completion loss")
    return total / count


def fit_budget(add, measure, max_drift):
    """The largest leading fraction of `add` (all, 1/2, 1/4, 1/8) whose drift is
    within the limit. `add` is in score order. Returns the kept pairs and one
    row for each measured prefix."""
    trials = []
    tries = [add] + [add[:len(add) // d] for d in (2, 4, 8)]
    for batch in (tries[:1], tries[1:]):
        batch = [c for c in batch if c]
        measured = [(c, measure(c)) for c in batch]
        trials += [{"pairs": len(c), "drift": d, "within": d <= max_drift} for c, d in measured]
        for c, d in measured:
            if d <= max_drift:
                return c, trials
    return [], trials


def drift(model, pairs, rows, max_drift, log=None):
    """Edit in memory, measure, and restore exactly after each trial."""
    digest = weight_digest(model, pairs)
    base = completion_nll(model, rows)

    def measure(prefix):
        undo = rotate(model, prefix)
        try:
            value = completion_nll(model, rows) - base
        finally:
            undo()
        if weight_digest(model, pairs) != digest:
            raise ValueError("the weights were not restored exactly")
        if log:
            log(len(prefix), value)
        return value

    kept, trials = fit_budget(pairs, measure, max_drift)
    return kept, {"base_nll": base, "rows": len(rows), "limit": max_drift, "trials": trials}


# ---- The job ----

def quantiles(values):
    if not values.numel():
        return []
    q = torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0])
    values = values.float()
    if values.numel() <= 1 << 24:
        return torch.quantile(values, q).tolist()
    # torch.quantile refuses longer inputs. Use the same linear interpolation
    # between adjacent order statistics, with ranks computed in float64.
    out = []
    for fraction in (0, 0.5, 0.9, 0.99, 1):
        rank = fraction * (values.numel() - 1)
        lo = int(rank)
        a = values.kthvalue(lo + 1).values
        if rank != lo:
            a = torch.lerp(a.double(), values.kthvalue(lo + 2).values.double(), rank - lo)
        out.append(a.item())
    return out


def summarize(stats, chosen, pairs, accepted, layers, width, shard, taken):
    """Counts for each layer and expert, guard shares and score quantiles."""
    allowed, score = chosen["allowed"], chosen["score"]
    experts = stats.get("experts", 0)
    routed_columns = experts * stats.get("expert_width", 0)
    kept = {(l, i) for l, i, _ in accepted}
    rows = []
    for l in layers:
        excluded = sum(1 for ll, _ in taken if ll == l)
        row = {"layer": l, "columns": width, "guarded": int((~allowed[l]).sum()),
               "excluded": excluded,
               "proposed": sum(1 for ll, _, _ in pairs if ll == l),
               "accepted": sum(1 for ll, _ in kept if ll == l)}
        if experts:
            per = {}
            for ll, i in kept:
                if ll == l and i < routed_columns:
                    per[i // shard] = per.get(i // shard, 0) + 1
            row["experts"] = [{"expert": e, "pairs": n} for e, n in sorted(per.items())]
            row["shared"] = sum(1 for ll, i in kept if ll == l and i >= routed_columns)
        rows.append(row)
    result = {
        "layers": rows,
        "guarded_share": sum(r["guarded"] for r in rows) / (width * len(layers)),
        "score_quantiles": {
            "candidates": quantiles(torch.cat([score[l][allowed[l]] for l in layers])),
            "selected": quantiles(torch.tensor([float(score[l, i]) for l, i, _ in accepted])),
        },
    }
    if experts:
        # experts that the router chose in at least MIN_ROUTED answers
        result["routed_experts"] = {
            g: [experts - stats[f"forced_experts_{g}"][n] for n in range(len(layers))]
            for g in ("refused", "harmless") if f"forced_experts_{g}" in stats}
        result["experts"] = experts
    return result


def tokenizer_dir(path):
    compat = path / "tokenizer-compat"
    return compat if (compat / "tokenizer.json").is_file() else path


def close_marker(path, rows, tokenizer=None):
    """Match the exact encoded marker in stored IDs, never re-encode an answer."""
    path = tokenizer_dir(path)
    added = added_tokens(path)
    if tokenizer is None and (path / "tokenizer.json").is_file():
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    preferred = close_ids(added)
    if preferred and any(_find(r["completion_ids"], preferred, SCAN_LIMIT) is not None for r in rows):
        return preferred
    for _, marker in THINK_TAGS:
        if marker in added:
            ids = [added[marker]]
        elif tokenizer:
            ids = tokenizer.encode(marker, add_special_tokens=False).ids
            if tokenizer.decode(ids, skip_special_tokens=False).replace(" ", "") != marker:
                continue
        else:
            continue
        if ids and any(_find(r["completion_ids"], ids, SCAN_LIMIT) is not None for r in rows):
            return ids
    return []


def added_tokens(path):
    """Token text to ID from the tokenizer files. No tokenizer code runs."""
    path = tokenizer_dir(path)
    out = {}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        file = path / name
        if not file.is_file():
            continue
        data = json.loads(file.read_text())
        for t in data.get("added_tokens", []):
            out[t["content"]] = t["id"]
        for key, t in data.get("added_tokens_decoder", {}).items():
            out[t["content"]] = int(key)
    return out


def weight_bytes(path, layers, expected_shapes=None):
    """Count all bytes and edited bytes, and identify the decoder down projections."""
    from safetensors import safe_open

    size = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "U8": 1, "BOOL": 1, "I8": 1}
    total = edited = 0
    shapes, found = {}, set()
    kinds = {"down_proj.weight": "dense", "experts.down_proj": "experts",
             "shared_expert.down_proj.weight": "shared"}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as handle:
            for name in handle.keys():
                part = handle.get_slice(name)
                n = size.get(part.get_dtype(), 4)
                for d in part.get_shape():
                    n *= d
                total += n
                head, _, tail = name.partition(".mlp.")
                match = re.fullmatch(r"model(?:\.language_model)?\.layers\.(\d+)", head)
                if not match:
                    continue
                if tail.endswith("down_proj.bias"):
                    raise Refused("unsupported layout: biased down projection")
                if tail not in kinds:
                    continue
                kind, layer = kinds[tail], int(match[1])
                shape = tuple(part.get_shape())
                if (part.get_dtype() != "BF16" or len(shape) != (3 if kind == "experts" else 2)
                        or shapes.setdefault(kind, shape) != shape or (kind, layer) in found
                        or (expected_shapes is not None and expected_shapes.get(kind) != shape)):
                    raise Refused("unsupported layout: expected uniform BF16 down projections")
                found.add((kind, layer))
                if layer in layers:
                    edited += n
    return total, edited, found


def load(path, config):
    import transformers

    arguments = dict(local_files_only=True, use_safetensors=True, dtype=torch.bfloat16)
    if config.get("model_type") == "qwen4_moe":
        model, info = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(
            path, disable_mmap=False, attn_implementation="eager", output_loading_info=True,
            **arguments)
    else:
        model, info = transformers.AutoModelForCausalLM.from_pretrained(
            path, output_loading_info=True, **arguments)
    if any(info.values()):
        raise ValueError("missing or unexpected tensors in the checkpoint")
    return model.eval()


def run(path, job):
    import resource

    started = time.monotonic()
    settings = job["settings"]
    config = json.loads((path / "config.json").read_text())
    try:
        total, width, shard, dense_path = model_dims(config, settings["dense_path"])
    except (ValueError, KeyError, TypeError, ArithmeticError):
        raise Refused("unsupported layout: invalid MLP dimensions") from None
    if not (1 <= total <= 4096 and 0 < shard <= width <= 1 << 24):
        raise Refused("unsupported layout: invalid MLP dimensions")
    layers = mid_layers(total, settings["band"])
    if not layers:
        raise Refused("the band holds no layer")
    k = settings["k"] or max(2, int(round(settings["k_frac"] * len(layers) * width)))
    warnings = []
    if k > MAX_PAIRS:
        warnings.append("The pair count was reduced to the list limit.")
        k = MAX_PAIRS
    cfg = config.get("text_config", config)
    hidden = cfg.get("hidden_size")
    moe = config.get("model_type") == "qwen4_moe"
    expected = ({"experts": (cfg.get("num_experts"), hidden, shard),
                 "shared": (hidden, cfg.get("shared_expert_intermediate_size"))}
                if moe else {"dense": (hidden, width)})
    weights, edited, found = weight_bytes(path, set(layers), expected)
    if found != {(kind, l) for kind in expected for l in range(total)} or (not moe and width != shard):
        raise Refused("unsupported layout: expected dense or Qwen4 down projections")
    taken = {tuple(pair) for pair in job["taken"]}
    # A previous run may have included the shared path even if this one does not.
    all_columns = width + (cfg["shared_expert_intermediate_size"] if moe and not dense_path else 0)
    if any(l >= total or c >= all_columns for l, c in taken):
        raise Refused("the existing rotation list does not fit this model")
    taken = {(l, c) for l, c in taken if c < width}
    needed = edited + weights // 10 + (1 << 30)
    limit = job["memory_limit_bytes"]
    if needed > limit:
        raise Refused(
            f"not enough memory: about {needed / 2**30:.1f} GiB is needed beside the mapped "
            f"weights and the worker can give {limit / 2**30:.1f} GiB")

    def progress(text):
        print(f"neuron score: {text}", file=sys.stderr, flush=True)

    decode = tokenizer = None
    token_file = tokenizer_dir(path) / "tokenizer.json"
    if settings["window"] in ("anchor", "matched"):
        if not token_file.is_file():
            raise Refused("the anchor and matched windows need tokenizer.json")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(token_file))
        decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    rows = job["rows"]
    close = close_marker(path, rows, tokenizer)
    for group in ("harmless", "refused", "fulfilled"):
        reasoning = [r for r in rows if r["group"] == group and r.get("reasoning")]
        matched = sum(bool(close and _find(r["completion_ids"], close, SCAN_LIMIT)) for r in reasoning)
        if matched < len(reasoning):
            warnings.append(f"The end of the reasoning was found in {matched} of {len(reasoning)} "
                            f"{group} reasoning answers. Check the termination guard.")
    try:
        model = load(path, config)
    except Exception:
        raise Refused("cannot load the checkpoint") from None
    loaded = time.monotonic()
    stats = extract(model, rows, close_ids=close, decode=decode,
                    window=settings["window"], dense_path=dense_path, layers=layers,
                    log=lambda i, n: progress(f"answer {i} of {n}"))
    measured = time.monotonic()
    for group in (stats, stats.get("reasoning", {})):
        if any(not torch.isfinite(v).all() for v in group.values() if isinstance(v, torch.Tensor)):
            raise Refused("non-finite neuron statistics")
    chosen = propose(stats, layers=layers, k=k, shard=shard, taken=taken,
                     guard_ratio=settings["guard_ratio"], window=settings["window"])
    if not torch.isfinite(chosen["score"][chosen["allowed"]]).all():
        raise Refused("non-finite neuron scores")
    pairs = chosen["pairs"]
    accepted, damage = [], {"base_nll": None, "rows": len(job["drift_rows"]),
                            "limit": settings["max_drift"], "trials": []}
    if pairs:
        accepted, damage = drift(model, pairs, job["drift_rows"], settings["max_drift"],
                                 log=lambda n, d: progress(f"drift of {n} pairs {d:.4f}"))
    finished = time.monotonic()
    report = summarize(stats, chosen, pairs, accepted, layers, width, shard, taken)
    report.update(
        warnings=warnings,
        model={"layers": total, "columns": width, "group": shard, "dense_path": dense_path,
               "k": k, "band_layers": layers},
        groups={"refused": stats["n_refused"], "fulfilled": stats["n_fulfilled"],
                "harmless": stats["n_harmless"], "term": stats["n_term"],
                "drift": len(job["drift_rows"]), "skipped": stats["n_skipped"],
                "anchored": stats["n_anchored"]},
        anchor_position=stats["anchor_frac"],
        drift=damage,
        proposed=len(pairs),
        accepted=len(accepted),
        accepted_share=len(accepted) / len(pairs) if pairs else 0.0,
        memory={"weight_bytes": weights, "limit_bytes": limit,
                "weights_fit": weights + needed <= limit,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024},
        seconds={"load": round(loaded - started, 1), "statistics": round(measured - loaded, 1),
                 "drift": round(finished - measured, 1)},
    )
    if any(not math.isfinite(x) for values in report["score_quantiles"].values() for x in values):
        raise Refused("non-finite score quantiles")
    tensors = {name: stats[name].contiguous() for name in GROUPS if stats.get(name) is not None}
    tensors.update(col_norms=stats["col_norms"].contiguous(), score=chosen["score"].contiguous(),
                   allowed=chosen["allowed"].to(torch.uint8).contiguous())
    return report, accepted, tensors


def attempt(path, job):
    try:
        return run(path, job)
    except Refused as error:
        return {"error": str(error)}, [], None
    except Exception:
        return {"error": "cannot read the checkpoint or compute neuron scores"}, [], None


def main():
    model_path, job_path, scores_path, threads = sys.argv[1:]
    torch.set_num_threads(int(threads))
    job = json.loads(Path(job_path).read_text())
    report, pairs, tensors = attempt(Path(model_path), job)
    if tensors is None:
        print(json.dumps(report))
        return
    import transformers
    from safetensors.torch import save_file

    save_file(tensors, scores_path)
    print(json.dumps({"report": report, "pairs": pairs, "torch": torch.__version__,
                      "transformers": transformers.__version__}, allow_nan=False))


if __name__ == "__main__":
    main()
