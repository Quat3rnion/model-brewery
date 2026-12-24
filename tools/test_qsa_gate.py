"""The held-out gate of the QSA trainer. It needs no torch."""

import unittest

from qsa_train import require_heldout_improvement


class HeldoutGateTest(unittest.TestCase):
    def test_only_a_lower_held_out_loss_passes(self):
        require_heldout_improvement({"kl": 1.0}, {"kl": 0.5})
        for after in (1.0, 1.5, float("nan")):
            with self.subTest(after=after), self.assertRaisesRegex(RuntimeError, "held-out"):
                require_heldout_improvement({"kl": 1.0}, {"kl": after})


if __name__ == "__main__":
    unittest.main()
