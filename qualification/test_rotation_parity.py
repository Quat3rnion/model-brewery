"""The rotation parity script against small repositories held in memory."""
import json
import struct
import unittest

import rotation_parity as parity

FUSED = "model.language_model.layers.1.mlp.experts.down_proj"
SHARED = "model.language_model.layers.1.mlp.shared_expert.down_proj.weight"
EDITS = [["r", 1, [2, 3], 90.0], ["r", 1, [4, 6], 90.0]]


def repo(files):
    def get(name, revision, path, start=None, end=None):
        data = files[path]
        return data if start is None else data[start : end + 1]

    return parity.Repo("fixture", "main", get)


def checkpoint(fused, shared):
    # Two experts of two columns, then a shared expert of three columns.
    header = json.dumps(
        {
            FUSED: {"dtype": "BF16", "shape": [2, 2, 2], "data_offsets": [0, 16]},
            SHARED: {"dtype": "BF16", "shape": [2, 3], "data_offsets": [16, 28]},
        }
    ).encode()
    return repo(
        {
            "config.json": json.dumps({"text_config": {"num_experts": 2}}).encode(),
            "model.safetensors.index.json": json.dumps(
                {"weight_map": {FUSED: "m", SHARED: "m"}}
            ).encode(),
            "m": struct.pack("<Q", len(header)) + header + struct.pack("<14H", *fused, *shared),
        }
    )


class RotationParity(unittest.TestCase):
    def test_signed_permutation_matches_and_a_changed_word_does_not(self):
        base = checkpoint([1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14])
        fused = [1, 2, 3, 4, 0x8006, 5, 0x8008, 7]
        shared = [0x800B, 10, 9, 0x800E, 13, 12]
        rows = parity.check(base, checkpoint(fused, shared), EDITS, 4)
        self.assertEqual([row["mismatch"] for row in rows], [0, 0])
        self.assertEqual({row["expert"] for row in rows}, {1, "shared"})
        fused[5] = 99
        rows = parity.check(base, checkpoint(fused, shared), EDITS, 4)
        self.assertEqual(sorted(row["mismatch"] for row in rows), [0, 1])

    def test_refuses_pairs_that_the_editor_refuses(self):
        for edits in (
            [["n", 1, [0, 1], 90]],
            [["r", 1, [0, 1], 45]],
            [["r", 1, [1, 2], 90]],
            [["r", 1, [0, 1], 90], ["r", 1, [1, 0], 90]],
        ):
            with self.assertRaises(ValueError):
                parity.pairs_by_matrix(edits, 2, 2)


if __name__ == "__main__":
    unittest.main()
