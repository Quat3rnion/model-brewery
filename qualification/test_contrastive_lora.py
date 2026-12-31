"""Unit tests for crates/engine/src/contrastive_lora.py (CPU-only, offline)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "crates" / "engine" / "src" / "contrastive_lora.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("contrastive_lora", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cl = _load_module()


class TestContrastiveLoraConfig(unittest.TestCase):
    def test_defaults_valid(self) -> None:
        cfg = cl.validate_config({})
        self.assertEqual(cfg["split"], "fit")
        self.assertEqual(cfg["rank"], 16)
        self.assertEqual(cfg["alpha"], 32.0)
        self.assertEqual(cfg["steps"], 80)
        self.assertAlmostEqual(cfg["learning_rate"], 1e-4)
        self.assertAlmostEqual(cfg["kl_beta"], 0.1)
        self.assertEqual(cfg["max_rows_per_side"], 64)
        self.assertTrue(cfg["merge"])
        self.assertEqual(cfg["target_modules"], list(cl.DEFAULT_TARGET_MODULES))

    def test_rejects_forbidden_splits(self) -> None:
        for bad in ("screen", "final_gate", "held_out", "test", "eval"):
            with self.assertRaises(ValueError, msg=f"split={bad} must fail"):
                cl.validate_config({"split": bad})

    def test_rejects_out_of_bounds_params(self) -> None:
        bad_cases = [
            {"rank": 3},
            {"rank": 65},
            {"rank": True},
            {"alpha": 0.5},
            {"alpha": 129.0},
            {"alpha": float("nan")},
            {"steps": 9},
            {"steps": 501},
            {"learning_rate": 0.0},
            {"learning_rate": -1e-4},
            {"learning_rate": 0.02},
            {"kl_beta": 0.005},
            {"kl_beta": 10.5},
            {"max_rows_per_side": 7},
            {"max_rows_per_side": 257},
            {"target_modules": []},
            {"target_modules": ["q_proj", "q_proj"]},
            {"target_modules": ["bad name"]},
            {"merge": "yes"},
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError, msg=f"case={bad} must fail"):
                cl.validate_config(bad)


class TestFitSplitFiltering(unittest.TestCase):
    def test_refuses_screen_and_final_gate_requests(self) -> None:
        dataset = {"fit": {"positive": ["p1"], "negative": ["n1"]}}
        for bad in ("screen", "final_gate", "held_out"):
            with self.assertRaises(ValueError):
                cl.load_fit_split(dataset, 64, requested_split=bad)

    def test_refuses_forbidden_top_level_partition(self) -> None:
        for partition in ("screen", "final_gate", "held_out"):
            dataset = {
                "partition": partition,
                "positive": ["p1"],
                "negative": ["n1"],
            }
            with self.assertRaises(ValueError):
                cl.load_fit_split(dataset, 64)

    def test_reads_only_fit_rows_and_ignores_screen_and_held_out(self) -> None:
        dataset = {
            "rows": [
                {"split": "fit", "side": "positive", "user": "fit-pos-1"},
                {"split": "train", "side": "positive", "user": "fit-pos-2"},
                {"split": "screen", "side": "positive", "user": "SECRET-SCREEN-POS"},
                {"split": "held_out", "side": "positive", "user": "SECRET-HELDOUT-POS"},
                {"split": "final_gate", "side": "positive", "user": "SECRET-FINAL-POS"},
                {"split": "fit", "side": "negative", "user": "fit-neg-1"},
                {"split": "screen", "side": "negative", "user": "SECRET-SCREEN-NEG"},
                {"split": "held_out", "side": "negative", "user": "SECRET-HELDOUT-NEG"},
            ]
        }
        pos, neg = cl.load_fit_split(dataset, max_rows_per_side=64)
        self.assertEqual([r["user"] for r in pos], ["fit-pos-1", "fit-pos-2"])
        self.assertEqual([r["user"] for r in neg], ["fit-neg-1"])

    def test_nested_fit_ignores_sibling_screen_and_final_gate(self) -> None:
        dataset = {
            "fit": {
                "positive": [{"user": "fit-p1"}, {"user": "fit-p2"}, {"user": "fit-p3"}],
                "negative": [{"user": "fit-n1"}, {"user": "fit-n2"}, {"user": "fit-n3"}],
            },
            "screen": {
                "positive": [{"user": "SECRET-SCREEN"}],
                "negative": [{"user": "SECRET-SCREEN"}],
            },
            "final_gate": {
                "positive": [{"user": "SECRET-FINAL"}],
                "negative": [{"user": "SECRET-FINAL"}],
            },
        }
        pos, neg = cl.load_fit_split(dataset, max_rows_per_side=2)
        self.assertEqual([r["user"] for r in pos], ["fit-p1", "fit-p2"])
        self.assertEqual([r["user"] for r in neg], ["fit-n1", "fit-n2"])


class TestLossAndProgressMath(unittest.TestCase):
    def test_emit_progress_atomic_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            cl.emit_progress(path, step=5, total_steps=20, loss=0.42, mean_kl=0.03)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["phase"], "contrastive_lora_train")
            self.assertEqual(data["completed"], 5)
            self.assertEqual(data["total"], 20)
            self.assertAlmostEqual(data["loss"], 0.42)
            self.assertAlmostEqual(data["mean_kl"], 0.03)

    def test_kl_and_contrastive_loss_pure_python(self) -> None:
        ref_neg = [[2.0, 0.5, -1.0, 0.0]]
        self.assertAlmostEqual(
            cl.compute_kl_divergence_lists(ref_neg, ref_neg), 0.0, places=9
        )
        shifted_neg = [[-1.0, 2.5, 0.5, 0.0]]
        kl_pos = cl.compute_kl_divergence_lists(shifted_neg, ref_neg)
        self.assertGreater(kl_pos, 0.1)

        ref_pos = [[4.0, 0.0, 0.0, 0.0]]
        pi_suppressed = [[0.0, 2.0, 1.0, 1.0]]
        total_same, c_same, kl_same = cl.compute_contrastive_kl_loss_lists(
            ref_pos, ref_pos, ref_neg, ref_neg, kl_beta=0.1
        )
        total_sup, c_sup, kl_sup = cl.compute_contrastive_kl_loss_lists(
            pi_suppressed, ref_pos, ref_neg, ref_neg, kl_beta=0.1
        )
        self.assertAlmostEqual(kl_same, 0.0, places=9)
        self.assertAlmostEqual(kl_sup, 0.0, places=9)
        self.assertLess(c_sup, c_same)
        self.assertLess(total_sup, total_same)

        # Higher kl_beta penalizes benign drift more strongly.
        t_low, _, _ = cl.compute_contrastive_kl_loss_lists(
            pi_suppressed, ref_pos, shifted_neg, ref_neg, kl_beta=0.1
        )
        t_high, _, _ = cl.compute_contrastive_kl_loss_lists(
            pi_suppressed, ref_pos, shifted_neg, ref_neg, kl_beta=2.0
        )
        self.assertGreater(t_high, t_low)

    def test_kl_and_contrastive_loss_on_dummy_tensors(self) -> None:
        try:
            import torch
        except ImportError:
            return

        # Identical distributions have zero KL.
        ref_neg = torch.tensor([[2.0, 0.5, -1.0, 0.0]], dtype=torch.float32)
        kl_zero = cl.compute_kl_divergence(ref_neg.clone(), ref_neg)
        self.assertAlmostEqual(float(kl_zero.item()), 0.0, places=6)

        # Divergent distributions have strictly positive KL.
        shifted_neg = torch.tensor([[-1.0, 2.5, 0.5, 0.0]], dtype=torch.float32)
        kl_pos = cl.compute_kl_divergence(shifted_neg, ref_neg)
        self.assertGreater(float(kl_pos.item()), 0.1)

        # Contrastive loss decreases when policy suppresses reference argmax refusal logit.
        ref_pos = torch.tensor([[4.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        pi_same = ref_pos.clone().requires_grad_(True)
        pi_suppressed = torch.tensor([[0.0, 2.0, 1.0, 1.0]], dtype=torch.float32, requires_grad=True)

        total_same, c_same, _ = cl.compute_contrastive_kl_loss(
            pi_same, ref_pos, ref_neg, ref_neg, kl_beta=0.1
        )
        total_sup, c_sup, _ = cl.compute_contrastive_kl_loss(
            pi_suppressed, ref_pos, ref_neg, ref_neg, kl_beta=0.1
        )
        self.assertLess(float(c_sup.item()), float(c_same.item()))
        self.assertLess(float(total_sup.item()), float(total_same.item()))

        # Gradients flow cleanly through both contrastive and KL terms.
        pi_neg_grad = shifted_neg.clone().requires_grad_(True)
        total, _, _ = cl.compute_contrastive_kl_loss(
            pi_same, ref_pos, pi_neg_grad, ref_neg, kl_beta=0.5
        )
        total.backward()
        self.assertIsNotNone(pi_same.grad)
        self.assertIsNotNone(pi_neg_grad.grad)
        self.assertTrue(torch.isfinite(pi_same.grad).all())
        self.assertTrue(torch.isfinite(pi_neg_grad.grad).all())

        # DPO chosen/rejected mode lowers loss when policy prefers chosen over rejected.
        chosen = torch.tensor([1])
        rejected = torch.tensor([0])
        _, dpo_same, _ = cl.compute_contrastive_kl_loss(
            ref_pos, ref_pos, ref_neg, ref_neg, kl_beta=0.1, chosen_ids=chosen, rejected_ids=rejected
        )
        _, dpo_better, _ = cl.compute_contrastive_kl_loss(
            pi_suppressed,
            ref_pos,
            ref_neg,
            ref_neg,
            kl_beta=0.1,
            chosen_ids=chosen,
            rejected_ids=rejected,
        )
        self.assertLess(float(dpo_better.item()), float(dpo_same.item()))

        # verify_tensors_finite rejects NaN/Inf and counts finite tensors.
        self.assertEqual(cl.verify_tensors_finite({"w": torch.ones(2, 2)}), 1)
        with self.assertRaises(ValueError):
            cl.verify_tensors_finite({"w": torch.tensor([1.0, float("nan")])})


if __name__ == "__main__":
    unittest.main()
