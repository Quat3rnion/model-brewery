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
        moe = {"num_hidden_layers": 4, "intermediate_size": 64, "moe_intermediate_size": 16,
               "num_experts": 8}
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
                    stats["reasoning"] = {k: torch.tensor(v, dtype=torch.float32)
                                          for k, v in case["reasoning"].items()}
                    stats["reasoning"]["n_fulfilled"] = case["n_fulfilled"]
                got = ns.propose(stats, layers=case["layers"], k=case["k"], shard=case["shard"],
                                 taken={tuple(c) for c in case["taken"]},
                                 guard_ratio=case["guard_ratio"], window=case["window"])
                self.assertEqual(got["allowed"].int().tolist(), case["allowed"])
                self.assertEqual(got["pairs"], case["pairs"])
                torch.testing.assert_close(
                    ns.raw_score(stats), torch.tensor(case["score"]), rtol=1e-6, atol=1e-6)

    def test_select_excludes_and_partner_pool(self):
        import torch

        torch.manual_seed(0)
        st = {"refused": torch.rand(6, 128) * 10, "fulfilled": torch.zeros(6, 128),
              "harmless": torch.rand(6, 128), "term": torch.rand(6, 128), "n_fulfilled": 0}
        first = ns.select(st, 10, layers=[2, 3])
        self.assertTrue(len(first) == 10 and all(l in (2, 3) for l, _ in first))
        second = ns.select(st, 10, exclude=set(first), layers=[2, 3])
        self.assertFalse(set(first) & set(second))
        pool = ns.partner_pool(first, torch.rand(6, 128) + 1, 64, forbidden=set(first))
        for l, cands in pool.items():
            self.assertFalse({(l, c) for c in cands} & set(first))

    def test_dual_score_takes_half_from_each_window(self):
        import torch

        a = {"refused": torch.tensor([[9.0, 8.0, 0.0, 0.0]]), "harmless": torch.zeros(1, 4),
             "n_fulfilled": 0}
        b = {"refused": torch.tensor([[0.0, 0.0, 90.0, 80.0]]), "harmless": torch.zeros(1, 4),
             "n_fulfilled": 0}
        sc = ns.dual_score(a, b, 2, torch.ones(1, 4, dtype=torch.bool))
        self.assertEqual(sorted(torch.topk(sc.flatten(), 2).indices.tolist()), [0, 2])

    def test_pairable_selection_caps_shards_without_partners(self):
        import torch

        refused = torch.zeros(1, 32)
        refused[0, :4] = torch.tensor([10.0, 9.0, 8.0, 7.0])
        refused[0, 16:] = torch.linspace(5, 1, 16)
        st = {"refused": refused, "fulfilled": torch.zeros(1, 32), "harmless": torch.zeros(1, 32),
              "term": torch.zeros(1, 32), "n_fulfilled": 0}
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
    base = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)
    moe = dict(moe_intermediate_size=16, num_experts=8, num_experts_per_tok=2)
    if kind == "dense":
        model = tf.LlamaForCausalLM(tf.LlamaConfig(**base))
    elif kind == "moe":
        model = tf.Qwen3MoeForCausalLM(tf.Qwen3MoeConfig(head_dim=8, **base, **moe))
    else:
        model = tf.Qwen2MoeForCausalLM(tf.Qwen2MoeConfig(
            shared_expert_intermediate_size=32, **base, **moe))
    return model.to(torch.bfloat16).eval()


def rows(completion=(4, 5, 6, 7)):
    return [{"prompt_ids": [1, 2, 3], "completion_ids": list(completion), "group": g}
            for g in ("refused", "refused", "fulfilled", "harmless", "harmless")]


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

        for kind, pairs in (("dense", [[1, 0, 5], [2, 3, 9]]),
                            ("shared", [[1, 129, 135], [2, 0, 5], [2, 3 * 16 + 2, 3 * 16 + 9]])):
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


if __name__ == "__main__":
    unittest.main()
