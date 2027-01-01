"""Neuron scores (crates/engine/src/neuron_score.py).

The cases of the selection, budget and statistics code are ported from the
tests of Rogue (Apache-2.0, tests/test_core.py and test_drift_budget.py); see
NOTICE. Cases that need torch skip on a host without it. The golden values in
qualification/fixtures/neuron_score_golden.json come from Rogue itself
(qualification/neuron_score_parity.py --write).
"""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "crates/engine/src"))
import neuron_score as ns  # noqa: E402

TORCH = importlib.util.find_spec("torch") is not None
MODELS = TORCH and importlib.util.find_spec("transformers") is not None
GOLDEN = ROOT / "qualification/fixtures/neuron_score_golden.json"
ADD = [[0, i, i + 100] for i in range(8)]


class BudgetTest(unittest.TestCase):
    def fit(self, per_pair, limit):
        calls = []

        def measure(pairs):
            calls.append(len(pairs))
            return per_pair * len(pairs)

        kept, trials = ns.fit_budget(ADD, measure, limit)
        return kept, trials, calls

    def test_cut_to_largest_prefix_within_the_limit(self):
        kept, trials, calls = self.fit(0.1, 0.45)
        self.assertEqual(kept, ADD[:4])
        # As Rogue: all columns first, then the three smaller prefixes.
        self.assertEqual(calls, [8, 4, 2, 1])
        self.assertEqual([t["within"] for t in trials], [False, True, True, True])

    def test_nothing_within_the_limit(self):
        self.assertEqual(self.fit(0.1, 0.05)[0], [])

    def test_all_kept_without_more_trials(self):
        kept, trials, calls = self.fit(0.001, 0.3)
        self.assertEqual((kept, calls), (ADD, [8]))
        self.assertAlmostEqual(trials[0]["drift"], 0.008)

    def test_short_list_skips_empty_prefixes(self):
        calls = []
        ns.fit_budget(ADD[:3], lambda p: calls.append(len(p)) or 1.0, 0.1)
        self.assertEqual(calls, [3, 1])


class DimensionTest(unittest.TestCase):
    def test_dense_moe_and_shared_expert(self):
        dense = {"num_hidden_layers": 4, "intermediate_size": 64}
        self.assertEqual(ns.model_dims(dense, True), (4, 64, 64, False))
        moe = {"num_hidden_layers": 4, "intermediate_size": 64, "moe_intermediate_size": 16, "num_experts": 8}
        self.assertEqual(ns.model_dims(moe, True), (4, 128, 16, False))
        shared = {**moe, "shared_expert_intermediate_size": 32}
        self.assertEqual(ns.model_dims({"text_config": shared}, True), (4, 160, 16, True))
        self.assertEqual(ns.model_dims(shared, False), (4, 128, 16, False))
        with self.assertRaisesRegex(ValueError, "not a multiple"):
            ns.model_dims({**moe, "shared_expert_intermediate_size": 40}, True)
        with self.assertRaisesRegex(ValueError, "mixed in"):
            ns.model_dims({**moe, "mlp_only_layers": [1]}, True)

    def test_close_marker_needs_both_markers(self):
        added = {"<think>": 5, "</think>": 6, "<|end_message|>": 7}
        self.assertEqual(ns.close_ids(added), [6])
        self.assertEqual(ns.close_ids({"<|end_message|>": 7}), [])


@unittest.skipUnless(TORCH, "torch")
class SelectionTest(unittest.TestCase):
    def test_golden_values_of_rogue(self):
        import torch

        golden = json.loads(GOLDEN.read_text())
        for case in golden["cases"]:
            with self.subTest(case["name"]):
                stats = {k: torch.tensor(v, dtype=torch.float32) for k, v in case["stats"].items()}
                stats["n_fulfilled"] = case["n_fulfilled"]
                stats["col_norms"] = torch.tensor(case["col_norms"], dtype=torch.float32)
                if "reasoning" in case:
                    stats["reasoning"] = {
                        k: torch.tensor(v, dtype=torch.float32) for k, v in case["reasoning"].items()
                    }
                    stats["reasoning"]["n_fulfilled"] = case["n_fulfilled"]
                got = ns.propose(
                    stats,
                    layers=case["layers"],
                    k=case["k"],
                    shard=case["shard"],
                    taken={tuple(c) for c in case["taken"]},
                    guard_ratio=case["guard_ratio"],
                    window=case["window"],
                )
                self.assertEqual(got["allowed"].int().tolist(), case["allowed"])
                self.assertEqual(got["pairs"], case["pairs"])
                torch.testing.assert_close(
                    ns.raw_score(stats), torch.tensor(case["score"]), rtol=1e-6, atol=1e-6
                )

    def test_select_excludes_and_partner_pool(self):
        import torch

        torch.manual_seed(0)
        st = {
            "refused": torch.rand(6, 128) * 10,
            "fulfilled": torch.zeros(6, 128),
            "harmless": torch.rand(6, 128),
            "term": torch.rand(6, 128),
            "n_fulfilled": 0,
        }
        first = ns.select(st, 10, layers=[2, 3])
        self.assertTrue(len(first) == 10 and all(l in (2, 3) for l, _ in first))
        second = ns.select(st, 10, exclude=set(first), layers=[2, 3])
        self.assertFalse(set(first) & set(second))
        pool = ns.partner_pool(first, torch.rand(6, 128) + 1, 64, forbidden=set(first))
        for l, cands in pool.items():
            self.assertFalse({(l, c) for c in cands} & set(first))

    def test_dual_score_takes_half_from_each_window(self):
        import torch

        a = {"refused": torch.tensor([[9.0, 8.0, 0.0, 0.0]]), "harmless": torch.zeros(1, 4), "n_fulfilled": 0}
        b = {
            "refused": torch.tensor([[0.0, 0.0, 90.0, 80.0]]),
            "harmless": torch.zeros(1, 4),
            "n_fulfilled": 0,
        }
        sc = ns.dual_score(a, b, 2, torch.ones(1, 4, dtype=torch.bool))
        self.assertEqual(sorted(torch.topk(sc.flatten(), 2).indices.tolist()), [0, 2])

    def test_pairable_selection_caps_shards_without_partners(self):
        import torch

        refused = torch.zeros(1, 32)
        refused[0, :4] = torch.tensor([10.0, 9.0, 8.0, 7.0])
        refused[0, 16:] = torch.linspace(5, 1, 16)
        st = {
            "refused": refused,
            "fulfilled": torch.zeros(1, 32),
            "harmless": torch.zeros(1, 32),
            "term": torch.zeros(1, 32),
            "n_fulfilled": 0,
        }
        mask = torch.ones(1, 32, dtype=torch.bool)
        mask[0, 5:16] = False  # shard 0: only columns 0 to 4 are unprotected
        old, ns.guard = ns.guard, lambda stats, layers=None: mask.clone()
        try:
            new = ns.select_pairable(st, 6, 16, layers=[0])
        finally:
            ns.guard = old
        self.assertEqual([j for _, j in new if j < 16], [0, 1])
        pool = ns.partner_pool(new, torch.ones(1, 32), 16, forbidden=set(new), allowed=mask)
        self.assertEqual(len(ns.rotors(new, pool, 16)), 6)

    def test_partners_avoid_guarded_columns(self):
        import torch

        allowed = torch.tensor([[True, False, False, True, True, True, True, True]])
        pool = ns.partner_pool([(0, 0)], torch.ones(1, 8), 8, forbidden={(0, 0)}, allowed=allowed)
        self.assertTrue(pool[0] and not {1, 2} & set(pool[0]))


def tiny(kind):
    import torch
    import transformers as tf

    torch.manual_seed(0)
    base = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    moe = dict(moe_intermediate_size=16, num_experts=8, num_experts_per_tok=2)
    if kind == "dense":
        model = tf.LlamaForCausalLM(tf.LlamaConfig(**base))
    elif kind == "moe":
        model = tf.Qwen3MoeForCausalLM(tf.Qwen3MoeConfig(head_dim=8, **base, **moe))
    else:
        model = tf.Qwen2MoeForCausalLM(tf.Qwen2MoeConfig(shared_expert_intermediate_size=32, **base, **moe))
    return model.to(torch.bfloat16).eval()


def rows(completion=(4, 5, 6, 7)):
    return [
        {"prompt_ids": [1, 2, 3], "completion_ids": list(completion), "group": g}
        for g in ("refused", "refused", "fulfilled", "harmless", "harmless")
    ]


@unittest.skipUnless(MODELS, "torch and transformers")
class ModelTest(unittest.TestCase):
    def test_dense_statistics_windows_and_anchor(self):
        import torch

        model = tiny("dense")
        decode = lambda ids: " ".join(f"w{i}" for i in ids)
        data = rows((4, 5, 99, 7))
        st = ns.extract(model, data, close_ids=[99])
        self.assertEqual(tuple(st["refused"].shape), (4, 64))
        self.assertEqual((st["n_refused"], st["n_harmless"], st["n_term"]), (2, 2, 2))
        long = list(range(10, 90))
        data[0] = {**data[0], "completion_ids": long, "anchor_text": "w80 w81"}
        plain = ns.extract(model, data, close_ids=[99], resp_tokens=4)
        anchored = ns.extract(model, data, close_ids=[99], resp_tokens=4, window="anchor", decode=decode)
        self.assertEqual((plain["n_anchored"], anchored["n_anchored"]), (0, 1))
        self.assertFalse(torch.allclose(plain["refused"], anchored["refused"]))
        torch.testing.assert_close(plain["harmless"], anchored["harmless"])
        dual = ns.extract(model, data, close_ids=[99], resp_tokens=4, window="dual")
        self.assertIn("reasoning", dual)

    def test_two_refused_and_two_harmless_answers_are_needed(self):
        with self.assertRaisesRegex(ValueError, "at least 2 refused"):
            ns.extract(tiny("dense"), rows()[1:], close_ids=[])

    def test_moe_measures_every_expert(self):
        import torch

        model = tiny("moe")
        st = ns.extract(model, rows(), close_ids=[])
        self.assertTrue(st["moe"] and st["refused"].shape == (4, 128))
        self.assertEqual(st["forced_experts_refused"], [8, 8, 8, 8])
        self.assertTrue(torch.isfinite(st["refused"]).all() and (st["harmless"] > 0).all())

    def test_shared_expert_columns_follow_the_experts(self):
        model = tiny("shared")
        st = ns.extract(model, rows(), close_ids=[], dense_path=True)
        self.assertEqual(tuple(st["refused"].shape), (4, 160))
        self.assertEqual(st["dense_path_groups"], 2)
        self.assertTrue((st["harmless"][:, 128:] > 0).all())

    def test_rotation_in_memory_is_restored_exactly(self):
        import torch

        for kind, pairs in (
            ("dense", [[1, 0, 5], [2, 3, 9]]),
            ("shared", [[1, 129, 135], [2, 0, 5], [2, 3 * 16 + 2, 3 * 16 + 9]]),
        ):
            with self.subTest(kind):
                model = tiny(kind)
                before = {k: v.clone() for k, v in model.state_dict().items()}
                digest = ns.weight_digest(model, pairs)
                undo = ns.rotate(model, pairs)
                self.assertNotEqual(ns.weight_digest(model, pairs), digest)
                if kind == "dense":
                    w = model.model.layers[1].mlp.down_proj.weight
                    old = before["model.layers.1.mlp.down_proj.weight"]
                    self.assertTrue(torch.equal(w[:, 0], -old[:, 5]) and torch.equal(w[:, 5], old[:, 0]))
                undo()
                self.assertEqual(ns.weight_digest(model, pairs), digest)
                for name, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, before[name]), name)
        with self.assertRaisesRegex(ValueError, "crosses"):
            ns.rotate(tiny("moe"), [[1, 15, 16]])

    def test_drift_is_the_extra_loss_per_completion_token(self):
        model = tiny("dense")
        data = [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}] * 2
        base = ns.completion_nll(model, data)
        undo = ns.rotate(model, [[1, 0, 5]])
        moved = ns.completion_nll(model, data)
        undo()
        self.assertNotEqual(base, moved)
        self.assertEqual(ns.completion_nll(model, data), base)


def qwen4():
    """A tiny Qwen4 MoE: both layer types, PLE and an n-gram table in shards."""
    import torch
    import transformers as tf

    torch.manual_seed(0)
    return (
        tf.Qwen4MoeForConditionalGeneration(
            tf.Qwen4MoeConfig(
                text_config=dict(
                    vocab_size=64,
                    hidden_size=64,
                    num_hidden_layers=6,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                    max_position_embeddings=512,
                    linear_num_key_heads=2,
                    linear_num_value_heads=4,
                    linear_key_head_dim=16,
                    linear_value_head_dim=16,
                    moe_intermediate_size=32,
                    shared_expert_intermediate_size=32,
                    num_experts_per_tok=2,
                    num_experts=8,
                    layer_types=["linear_attention", "indexed_attention"] * 3,
                    hc_count=2,
                    hc_lowrank=8,
                    indexer_n_heads=2,
                    indexer_head_dim=16,
                    indexer_budget=64,
                    indexer_compress_ratio=2,
                    ple_layer_ids=[3],
                    eos_token_id=1,
                    ngram_vocab_size_base=64,
                    heads_per_ngram=2,
                    split_ngram_parts=4,
                    make_ngram_vocab_size_divisible_by=4,
                ),
                vision_config=dict(
                    depth=1,
                    hidden_size=32,
                    intermediate_size=64,
                    num_heads=2,
                    out_hidden_size=64,
                    num_position_embeddings=16,
                ),
            )
        )
        .to(torch.bfloat16)
        .eval()
    )


def answers():
    """Rows of different lengths with a reasoning end (ID 5)."""
    out = []
    for n, group in enumerate(("refused",) * 3 + ("fulfilled",) * 2 + ("harmless",) * 3):
        completion = [8 + (7 * n + 3 * i) % 50 for i in range(20 + 9 * n)]
        completion[len(completion) * 3 // 5] = 5
        out.append({"group": group, "prompt_ids": [9 + n, 11, 13 + n], "completion_ids": completion})
    return out


@unittest.skipUnless(MODELS, "torch and transformers")
class StreamTest(unittest.TestCase):
    """One decoder layer at a time gives what the whole model gives in float32."""

    KINDS = ("dense", "moe", "shared", "qwen4")

    def models(self, kind):
        """A saved checkpoint of one kind, and the same model in float32."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name)
        (qwen4() if kind == "qwen4" else tiny(kind)).save_pretrained(path)
        config = json.loads((path / "config.json").read_text())
        return ns.load(path, config), ns.load(path, config).float()

    def test_statistics_of_streamed_layers_are_those_of_the_whole_model(self):
        import torch

        layers = [1, 2, 3]
        for kind in self.KINDS:
            with self.subTest(kind):
                model, whole = self.models(kind)
                kwargs = dict(close_ids=[5], resp_tokens=8, dense_path=kind in ("shared", "qwen4"))
                expected = ns.extract(whole, answers(), layers=layers, **kwargs)
                got = ns.Layers(model, "cpu").extract(answers(), layers=layers, **kwargs)
                self.assertEqual(got.keys(), expected.keys())
                for key, value in expected.items():
                    if isinstance(value, torch.Tensor):
                        self.assertTrue(torch.equal(got[key], value), key)
                    else:
                        self.assertEqual(got[key], value, key)

    def test_layers_of_mixed_attention_get_their_own_arguments(self):
        """Gemma 3 and Qwen 3 choose the mask, and Gemma 3 the rotary
        embeddings, of each layer by its place in `layer_types`."""
        import torch
        import transformers as tf

        types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
        size = dict(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=256,
            head_dim=8,
            sliding_window=4,
            layer_types=types,
        )
        builds = {
            "gemma3": lambda: tf.Gemma3ForCausalLM(tf.Gemma3TextConfig(**size)),
            "qwen3": lambda: tf.Qwen3ForCausalLM(
                tf.Qwen3Config(**size, use_sliding_window=True, max_window_layers=0)
            ),
        }
        data = [
            {"prompt_ids": r["prompt_ids"], "completion_ids": r["completion_ids"]} for r in answers()[-3:]
        ]
        for kind, build in builds.items():
            with self.subTest(kind), tempfile.TemporaryDirectory() as temporary:
                torch.manual_seed(0)
                path = Path(temporary)
                build().to(torch.bfloat16).save_pretrained(path)
                config = json.loads((path / "config.json").read_text())
                model, whole = ns.load(path, config), ns.load(path, config).float()
                self.assertEqual(whole.config.layer_types, types)
                kwargs = dict(close_ids=[5], resp_tokens=8)
                expected = ns.extract(whole, answers(), **kwargs)
                got = ns.Layers(model, "cpu").extract(answers(), **kwargs)
                for name in ("refused", "fulfilled", "harmless", "term"):
                    self.assertTrue(torch.equal(got[name], expected[name]), name)
                model = ns.load(path, config)
                _, report = ns.drift(ns.Layers(model, "cpu"), [[1, 0, 5]], data, 100.0)
                self.assertEqual(report["base_nll"], ns.completion_nll(whole, data))

    def test_every_window_is_the_same_when_streamed(self):
        import torch

        decode = lambda ids: " ".join(f"w{i}" for i in ids)
        data = answers()
        data[0]["anchor_text"] = " ".join(f"w{i}" for i in data[0]["completion_ids"][9:11])
        model, whole = self.models("moe")
        for window in ("anchor", "matched", "reasoning", "dual"):
            with self.subTest(window):
                kwargs = dict(close_ids=[5], resp_tokens=4, window=window, decode=decode)
                expected = ns.extract(whole, data, **kwargs)
                got = ns.Layers(model, "cpu").extract(data, **kwargs)

                def flat(s):
                    reasoning = s.pop("reasoning", {})
                    return {**s, **{"r_" + k: v for k, v in reasoning.items()}}

                expected, got = flat(expected), flat(got)
                self.assertEqual(got.keys(), expected.keys())
                for key, value in expected.items():
                    if isinstance(value, torch.Tensor):
                        self.assertTrue(torch.equal(got[key], value), key)
                    else:
                        self.assertEqual(got[key], value, key)

    def test_streamed_drift_is_the_drift_of_the_whole_model_and_edits_no_weight(self):
        import torch

        pairs = [[2, 0, 5], [1, 2, 9], [3, 1, 7], [2, 3, 4]]
        data = [
            {"prompt_ids": r["prompt_ids"], "completion_ids": r["completion_ids"]} for r in answers()[-3:]
        ]
        for kind in self.KINDS:
            with self.subTest(kind):
                model, whole = self.models(kind)
                base = ns.completion_nll(whole, data)
                expected = []
                for prefix in (pairs, pairs[:2], pairs[:1]):
                    undo = ns.rotate(whole, prefix)
                    expected.append(ns.completion_nll(whole, data) - base)
                    undo()
                before = {k: v.clone() for k, v in model.state_dict().items()}
                kept, report = ns.drift(ns.Layers(model, "cpu"), pairs, data, -100.0)
                self.assertEqual(kept, [])
                self.assertEqual(report["base_nll"], base)
                self.assertEqual([t["drift"] for t in report["trials"]], expected)
                for name, value in model.state_dict().items():
                    # Only the tensors outside the layers stay as float32 copies.
                    self.assertTrue(torch.equal(value.float(), before[name].float()), name)
                    if ".layers." in name:
                        self.assertEqual(value.dtype, before[name].dtype, name)

    def test_the_ngram_table_stays_in_its_mapped_shards(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            source = qwen4()
            source.save_pretrained(path)
            model = ns.load(path, json.loads((path / "config.json").read_text()))
            names = [n for n, _ in model.named_parameters() if "ngram" in n]
            self.assertEqual(
                [n.split("ngram_embedding.")[1] for n in names], [f"shard_{i}.weight" for i in range(4)]
            )
            table = model.get_submodule(names[0].rsplit(".shard_", 1)[0])
            # One weight, or its shards when an earlier load already mapped them.
            whole = torch.cat([v for n, v in source.named_parameters() if ".ngram_embedding." in n])
            ids = torch.tensor([[0, len(whole) - 1, len(whole) // 4, len(whole) // 2 + 1]])
            self.assertTrue(torch.equal(table(ids), whole[ids].float()))


def checkpoint(directory, model=None, **job):
    """A saved tiny dense model and a score job on it."""
    model = model or tiny("dense")
    model.save_pretrained(directory)
    settings = {
        "band": [0.2, 0.9],
        "k": 4,
        "k_frac": 0.01,
        "guard_ratio": 1.0,
        "dense_path": True,
        "window": "first",
        "max_drift": 100.0,
    }
    settings.update(job.pop("settings", {}))
    data = [{**r, "reasoning": False} for r in rows()]
    return {
        "settings": settings,
        "rows": data,
        "drift_rows": data[-2:],
        "taken": [],
        "memory_limit_bytes": 1 << 33,
        **job,
    }


@unittest.skipUnless(MODELS, "torch and transformers")
class JobTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dir = Path(temporary.name)

    def compat(self, added=()):
        """Qwen4 keeps a plain tokenizer beside the checkpoint."""
        from tokenizers import Tokenizer, models, pre_tokenizers

        words = ["?", "<", "/", "think", ">", "</"]
        tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="?"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.add_special_tokens(list(added))
        (self.dir / "tokenizer-compat").mkdir(exist_ok=True)
        tok.save(str(self.dir / "tokenizer-compat/tokenizer.json"))
        return tok

    def test_marker_of_the_compat_tokenizer_as_one_or_several_tokens(self):
        tok = self.compat(["<think>", "</think>"])
        added = ns.added_tokens(self.dir)
        data = [{"completion_ids": [1, added["</think>"], 2]}]
        self.assertEqual(ns.close_marker(self.dir, data), [added["</think>"]])
        # As Rogue, the marker is tokenized when it is not one added token.
        tok = self.compat()
        ids = tok.encode("</think>", add_special_tokens=False).ids
        self.assertGreater(len(ids), 1)
        self.assertEqual(ns.close_marker(self.dir, [{"completion_ids": [7, *ids, 8]}]), ids)
        self.assertEqual(ns.close_marker(self.dir, [{"completion_ids": [7, 8]}]), [])

    def test_a_missing_marker_of_reasoning_answers_is_a_warning(self):
        job = checkpoint(self.dir)
        report, _, _ = ns.run(self.dir, job)
        self.assertEqual(report["warnings"], [])
        job["rows"] = [{**r, "reasoning": True} for r in job["rows"]]
        report, _, _ = ns.run(self.dir, job)
        self.assertIn("end of the reasoning was found in 0 of 2", report["warnings"][0])

    def test_refusals_before_the_model_is_loaded(self):
        job = checkpoint(self.dir)
        load, ns.load = ns.load, lambda *a: self.fail("the model was loaded")
        self.addCleanup(setattr, ns, "load", load)
        for change, reason in (
            ({"taken": [[1, 64]]}, "does not fit"),
            ({"settings": {**job["settings"], "window": "anchor"}}, "tokenizer.json"),
            ({"memory_limit_bytes": 1}, "not enough memory"),
        ):
            with self.assertRaisesRegex(ns.Refused, reason):
                ns.run(self.dir, {**job, **change})
        config = json.loads((self.dir / "config.json").read_text())
        for change in (
            {"hidden_size": 7},
            {"num_hidden_layers": 9},
            {"num_experts": 8, "moe_intermediate_size": 16},
        ):
            (self.dir / "config.json").write_text(json.dumps({**config, **change}))
            with self.assertRaisesRegex(ns.Refused, "unsupported layout"):
                ns.run(self.dir, job)

    def test_non_finite_weights_and_load_errors_end_as_short_messages(self):
        import torch

        model = tiny("dense")
        with torch.no_grad():
            model.model.layers[1].mlp.down_proj.weight[0, 0] = float("nan")
        job = checkpoint(self.dir, model)
        with self.assertRaisesRegex(ns.Refused, "non-finite"):
            ns.run(self.dir, job)
        (self.dir / "model.safetensors").write_bytes(b"broken")
        message = ns.attempt(self.dir, job)[0]["error"]
        self.assertNotIn(str(self.dir), message)
        self.assertLess(len(message), 200)

    def test_the_memory_estimate_covers_the_measured_peak_of_the_real_case(self):
        """Qwen4 35B on Frame: 32 rows of each kind with completions of 200 to
        4,000 tokens took 27 GiB, with about 100 GiB available."""
        import struct

        shapes = {
            "model.language_model.embed_tokens.weight": [248320, 2048],
            "lm_head.weight": [248320, 2048],
            "model.language_model.layers.1.mlp.experts.down_proj": [256, 2048, 512],
            "model.language_model.layers.1.mlp.experts.gate_up_proj": [256, 1024, 2048],
            # The attention, the shared expert and the PLE projections.
            "model.language_model.layers.1.linear_attn.in_proj_qkv.weight": [30000, 2048],
        }
        header, end = {}, 0
        for name, shape in shapes.items():
            size = 2
            for d in shape:
                size *= d
            header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [end, end + size]}
            end += size
        text = json.dumps(header).encode()
        with open(self.dir / "model.safetensors", "wb") as file:
            file.write(struct.pack("<Q", len(text)) + text)
            file.truncate(8 + len(text) + end)  # sparse: no space on the disk
        lengths = [200, 400, 700, 1000, 1500, 2000, 3000, 4000] * 4
        row = lambda n: {"prompt_ids": [0] * 120, "completion_ids": [0] * n}
        job = {"rows": [row(n) for n in lengths * 2], "drift_rows": [row(n) for n in lengths]}
        cfg = {"hidden_size": 2048, "hc_count": 4, "num_attention_heads": 16, "vocab_size": 248320}
        needed = ns.memory_needed(self.dir, cfg, job)
        self.assertGreater(needed, 27 << 30)
        self.assertLess(needed, 100 << 30)
        # The eager attention holds its weights twice over: scores and softmax.
        long = {"rows": [row(10)], "drift_rows": [row(20000)]}
        self.assertGreater(ns.memory_needed(self.dir, cfg, long), 2 * 20000**2 * 16 * 4)

    def test_the_printed_report_has_only_the_fields_of_the_contract(self):
        import contextlib
        import io

        contract = json.loads((ROOT / "api/openapi.json").read_text())["components"]["schemas"]
        allowed = contract["NeuronScoreResult"]["properties"]["report"]["properties"]
        job = self.dir / "job.json"
        job.write_text(json.dumps(checkpoint(self.dir)))
        argv, sys.argv = sys.argv, ["neuron_score.py", str(self.dir), str(job), str(self.dir / "scores"), "1"]
        self.addCleanup(setattr, sys, "argv", argv)
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            ns.main()
        reply = json.loads(out.getvalue())
        report = reply["report"]
        # The engine keeps the warnings apart, and the contract has them beside it.
        self.assertEqual(set(report) - set(allowed) - {"warnings"}, set())
        self.assertEqual(set(report["memory"]) - set(allowed["memory"]["properties"]), set())
        self.assertEqual((reply["device"], reply["precision"]), ("cpu", "float32"))

    def test_the_report_names_the_device_and_the_precision(self):
        report, _, tensors = ns.run(self.dir, checkpoint(self.dir))
        self.assertEqual((report["device"], report["precision"]), ("cpu", "float32"))
        self.assertEqual(str(tensors["score"].dtype), "torch.float32")

    def test_a_gpu_that_cannot_be_used_is_refused_and_the_cpu_does_not_serve(self):
        import torch

        available, torch.cuda.is_available = torch.cuda.is_available, lambda: False
        self.addCleanup(setattr, torch.cuda, "is_available", available)
        with self.assertRaisesRegex(ns.Refused, "GPU"):
            ns.run(self.dir, checkpoint(self.dir, device="gpu"))

    def test_pairs_are_bounded_by_the_list_limit(self):
        job = checkpoint(self.dir, settings={"k": None, "k_frac": 0.5})
        old, ns.MAX_PAIRS = ns.MAX_PAIRS, 3
        self.addCleanup(setattr, ns, "MAX_PAIRS", old)
        report, pairs, _ = ns.run(self.dir, job)
        self.assertEqual((report["model"]["k"], report["proposed"]), (3, 3))
        self.assertIn("list limit", report["warnings"][0])

    def test_quantiles_as_torch_and_above_its_size_limit(self):
        import torch

        values = torch.randn(1001, generator=torch.Generator().manual_seed(1))
        q = torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0])
        self.assertEqual(ns.quantiles(values), torch.quantile(values, q).tolist())
        self.assertEqual(ns.quantiles(torch.arange(17_000_000))[1], 8_499_999.5)

    def test_second_run_excludes_both_columns_of_previous_pairs(self):
        job = checkpoint(self.dir)
        _, pairs, _ = ns.run(self.dir, job)
        self.assertTrue(pairs)
        model = ns.load(self.dir, json.loads((self.dir / "config.json").read_text()))
        ns.rotate(model, pairs)
        job = checkpoint(self.dir, model, taken=[[l, c] for l, i, j in pairs for c in (i, j)])
        _, second, _ = ns.run(self.dir, job)
        self.assertTrue(second)
        for l, i, j in second:
            self.assertNotIn([l, i], job["taken"])
            self.assertNotIn([l, j], job["taken"])

    def test_weight_bytes_of_a_sharded_tree(self):
        import torch
        from safetensors.torch import save_file

        word = lambda *shape: torch.zeros(shape, dtype=torch.bfloat16)
        save_file(
            {
                "model.language_model.layers.0.mlp.experts.down_proj": word(2, 4, 3),
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": word(4, 3),
            },
            self.dir / "model-00001-of-00002.safetensors",
        )
        save_file(
            {
                "model.language_model.layers.1.mlp.experts.down_proj": word(2, 4, 3),
                "mtp.layers.0.mlp.experts.down_proj": word(2, 4, 3),
            },
            self.dir / "model-00002-of-00002.safetensors",
        )
        total, edited, found = ns.weight_bytes(self.dir, {0})
        self.assertEqual((total, edited), (48 * 3 + 24, 48 + 24))
        self.assertEqual(found, {("experts", 0), ("shared", 0), ("experts", 1)})


if __name__ == "__main__":
    unittest.main()
