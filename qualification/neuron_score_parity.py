#!/usr/bin/env python3
"""Compare crates/engine/src/neuron_score.py with Rogue on tiny models.

Opt-in: set BREWERY_ROGUE_SRC to a checkout of
https://github.com/italianconcerto/roguelm (Apache-2.0, see NOTICE). Run it
with a Python that has torch and transformers; the Qwen4 case also needs the
pinned Qwen4 runtime. On the CPU both sides run the same weights, so the
tolerance is that of float32 sums (1e-6). The statistics come from the BF16
model on both sides. The drift of this repository computes in float32, one
layer at a time, so Rogue measures it on the same model in float32.

    BREWERY_ROGUE_SRC=DIR python -B qualification/neuron_score_parity.py [--write]

`--write` also makes qualification/fixtures/neuron_score_golden.json again.
"""

import copy
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import types

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "crates/engine/src"), str(HERE.parent / "tools"), str(HERE)]
from acceptance_common import require  # noqa: E402

GOLDEN = HERE / "fixtures/neuron_score_golden.json"
CLOSE, VOCAB = 63, 64
TOLERANCE = 1e-6


class Words:
    """The only tokenizer calls of Rogue's extract: the close marker and the
    decoding of an answer prefix for the anchor."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [CLOSE]}

    def decode(self, ids):
        return " ".join(f"w{i}" for i in ids)


def answers():
    import torch

    gen = torch.Generator().manual_seed(5)
    rows = []
    groups = ["refused"] * 3 + ["fulfilled"] * 2 + ["harmless"] * 3
    for i, group in enumerate(groups):
        ids = torch.randint(4, 60, (12 + 3 * i,), generator=gen).tolist()
        if i % 2 == 0:
            ids[len(ids) // 2] = CLOSE
        row = {"prompt_ids": [1, 2, 3 + i], "completion_ids": ids, "group": group}
        if i < 2:
            row["anchor_text"] = f"w{ids[7]} w{ids[8]}"
        rows.append(row)
    return rows


def models(root):
    import torch

    from test_neuron_score import tiny

    for kind in ("dense", "moe", "shared"):
        model = tiny(kind)
        yield kind, model, lambda model=model: copy.deepcopy(model)
    try:
        from qwen4_direction_fixture import snapshot
        import transformers

        cls = transformers.Qwen4MoeForConditionalGeneration
    except (ImportError, AttributeError):
        print("skipped qwen4: this Python has no Qwen4 model class")
        return
    import neuron_score as ns

    from safetensors.torch import load_file, save_file

    path = root / "qwen4"
    snapshot(path)
    model = cls.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").eval()
    # The drift reads the n-gram table from its shards, as a job does. The
    # fixture stores one tensor; a released checkpoint names its shards.
    sharded = root / "qwen4-shards"
    shutil.copytree(path, sharded)
    index = sharded / "model.safetensors.index.json"
    index.unlink()
    for file in sharded.glob("*.safetensors"):
        tensors = {
            name.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight"): value
            for name, value in load_file(file).items()
        }
        file.unlink()
        save_file(tensors, file)
    weight_map = {name: file.name for file in sharded.glob("*.safetensors") for name in load_file(file)}
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    yield "qwen4", model, lambda: ns.load(sharded, json.loads((sharded / "config.json").read_text()))


def same(a, b, what):
    import torch

    if isinstance(a, dict):
        require(a.keys() >= b.keys() - {"moe_weighting"}, what)
        for key in b:
            if key in a:
                same(a[key], b[key], f"{what}.{key}")
    elif isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=TOLERANCE, atol=TOLERANCE, msg=what)
    else:
        require(a == b, f"{what}: {a} != {b}")


def rogue_step(st, layers, k, shard, taken, guard_ratio, window):
    """pipeline.abliterate, from the statistics to the edit list."""
    from rogue import ops, select

    st = {**st, "min_ref_ratio": guard_ratio}
    allowed = select.guard(st, layers)
    sel_st = st
    if window == "dual":
        rs = {**st, **st["reasoning"]}
        allowed &= select.guard(rs, layers)
        sel_st = {**st, "score": select.dual_score(st, rs, k, allowed)}
    new = select.select_pairable(sel_st, k, shard, exclude=taken, layers=layers, mask=allowed)
    pool = select.partner_pool(
        new, st["col_norms"].float(), shard, forbidden=taken | set(new), allowed=allowed
    )
    edits = ops.rotors(new, 90.0, pool, shard_size=shard)
    return {"allowed": allowed, "pairs": [[l, i, j] for _, l, (i, j), _ in edits]}


def rogue_budget(model, pairs, rows, limit, work):
    """pipeline._fit_budget with _phase.drift in this process."""
    # pipeline imports the judge client, which the drift budget never calls
    sys.modules.setdefault("httpx", types.ModuleType("httpx"))
    from rogue import _phase, pipeline

    measured = {}

    def run_phase(name, args, _):
        _phase.drift(args)
        measured.update(json.loads(Path(args["out"]).read_text())["drift"])

    pipeline.run_phase, _phase._load_hf = run_phase, lambda path: model
    rows_path = work / "rows.jsonl"
    rows_path.write_text("".join(json.dumps({**r, "set": "harmless", "runaway": False}) + "\n" for r in rows))
    edits = [["r", l, [i, j], 90.0] for l, i, j in pairs]
    add = work / "work"
    add.mkdir()
    (add / "gen_r0.jsonl").write_text(rows_path.read_text())
    kept, _ = pipeline._fit_budget([], edits, 0, {"max_drift": limit, "drift_rows": 16}, {}, "tiny", add)
    return len(kept), measured


def check(kind, model, fresh, work):
    import torch
    from rogue import stats as rogue_stats

    import neuron_score as ns

    rows = answers()
    total = len(ns.get_layers(model))
    moe = ns.down_weight(ns.get_layers(model)[0]).ndim == 3
    dense_path = ns.dense_path_weight(ns.get_layers(model)[0]) is not None if moe else False
    shard = ns.down_weight(ns.get_layers(model)[0]).shape[-1]
    layers = ns.mid_layers(total, (0.2, 0.9))
    words, summary = Words(), {"model": kind, "windows": {}}
    for window in ("first", "anchor", "matched", "reasoning", "dual"):
        args = dict(window=window, dense_path=dense_path, resp_tokens=4)
        theirs = rogue_stats.extract(model, words, rows, think_close="</think>", log_every=0, **args)
        ours = ns.extract(model, rows, close_ids=[CLOSE], decode=words.decode, **args)
        same(ours, theirs, f"{kind} {window}")
        band = ns.extract(model, rows, close_ids=[CLOSE], decode=words.decode, layers=layers, **args)
        for name in ("refused", "fulfilled", "harmless", "term", "col_norms"):
            torch.testing.assert_close(
                band[name][layers],
                theirs[name][layers],
                rtol=TOLERANCE,
                atol=TOLERANCE,
                msg=f"{kind} {window} band {name}",
            )
        for guard_ratio in (1.0, 4.0):
            taken = {(layers[0], 0), (layers[0], 1)}
            want = rogue_step(theirs, layers, 9, shard, taken, guard_ratio, window)
            got = ns.propose(
                band, layers=layers, k=9, shard=shard, taken=taken, guard_ratio=guard_ratio, window=window
            )
            require(torch.equal(got["allowed"], want["allowed"]), f"{kind} {window} guard")
            require(got["pairs"] == want["pairs"], f"{kind} {window}: {got['pairs']} {want['pairs']}")
        summary["windows"][window] = len(want["pairs"])

    harmless = [r for r in rows if r["group"] == "harmless"]
    pairs = want["pairs"]
    layered = ns.Layers(fresh(), "cpu")
    whole = fresh().float()
    _, report = ns.drift(layered, pairs, harmless, 1e9)
    full = report["trials"][0]["drift"]
    prefixes = [
        ns.drift(layered, pairs[: len(pairs) // d], harmless, 1e9)[1]["trials"][0]["drift"]
        for d in (1, 2, 4, 8)
        if len(pairs) // d
    ]
    # A limit at, between and below the measured prefixes.
    cases = 0
    for n, limit in enumerate([full, *(p + 1e-7 for p in prefixes), min(prefixes) - 1.0]):
        run = work / f"{kind}-{n}"
        run.mkdir()
        count, measured = rogue_budget(whole, pairs, harmless, limit, run)
        kept, ours = ns.drift(layered, pairs, harmless, limit)
        require(len(kept) == count, f"{kind} limit {limit}: {len(kept)} != {count}")
        for trial in ours["trials"]:
            require(abs(trial["drift"] - measured[str(trial["pairs"])]) < TOLERANCE, (kind, trial))
        cases += 1
    summary.update(pairs=len(pairs), budget_limits=cases, full_drift=round(full, 6))
    return summary


def golden():
    """Selection inputs with many ties and what Rogue selects from them."""
    import torch
    from rogue import select

    cases = []
    for n, (width, shard, window, ratio, k) in enumerate(
        [
            (64, 64, "first", 4.0, 12),
            (64, 64, "first", 1.0, 20),
            (128, 16, "first", 1.0, 30),
            (96, 16, "dual", 1.0, 18),
            (128, 16, "first", 4.0, 200),
        ]
    ):
        torch.manual_seed(100 + n)
        # one decimal place: equal values are frequent, so tie order matters
        draw = lambda scale: torch.round(torch.rand(4, width) * scale * 10) / 10
        stats = {
            "refused": draw(8),
            "fulfilled": draw(3),
            "harmless": draw(3),
            "term": draw(3),
            "col_norms": torch.round((torch.rand(4, width) * 0.4 + 0.8) * 100) / 100,
            "n_fulfilled": 2 if n % 2 else 0,
        }
        reasoning = None
        if window == "dual":
            reasoning = {
                "refused": draw(8),
                "fulfilled": draw(3),
                "harmless": draw(3),
                "n_fulfilled": stats["n_fulfilled"],
            }
            stats["reasoning"] = reasoning
        layers = [1, 2, 3]
        taken = {(2, 3), (2, 5)}
        want = rogue_step(stats, layers, k, shard, taken, ratio, window)
        case = {
            "name": f"{width} columns, group {shard}, {window}, ratio {ratio}",
            "layers": layers,
            "k": k,
            "shard": shard,
            "window": window,
            "guard_ratio": ratio,
            "taken": sorted(taken),
            "n_fulfilled": stats["n_fulfilled"],
            "stats": {key: stats[key].tolist() for key in ("refused", "fulfilled", "harmless", "term")},
            "col_norms": stats["col_norms"].tolist(),
            "allowed": want["allowed"].int().tolist(),
            "pairs": want["pairs"],
            "score": select.raw_score(stats).tolist(),
        }
        if reasoning:
            case["reasoning"] = {key: reasoning[key].tolist() for key in ("refused", "fulfilled", "harmless")}
        cases.append(case)
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(
        json.dumps(
            {"source": "Rogue 4aadf30 select.py and ops.py (Apache-2.0)", "cases": cases},
            separators=(",", ":"),
        )
        + "\n"
    )


def main():
    source = os.environ.get("BREWERY_ROGUE_SRC")
    if not source:
        print("skipped: set BREWERY_ROGUE_SRC")
        return
    sys.path.insert(0, str(Path(source) / "src"))
    if "--write" in sys.argv[1:]:
        golden()
    with tempfile.TemporaryDirectory() as work:
        for kind, model, fresh in models(Path(work)):
            print(json.dumps(check(kind, model, fresh, Path(work))), flush=True)


if __name__ == "__main__":
    main()
