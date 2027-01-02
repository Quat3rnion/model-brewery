"""The acceptance gates must fail on a wrong or missing effect (stub worker, CPU)."""

import ast
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

QUALIFICATION = Path(__file__).resolve().parent
sys.path.insert(0, str(QUALIFICATION))
import acceptance_common as common
import acceptance_effects as effects
import numpy as np
import weight_space_merge_acceptance as merge_script
import weight_space_pruning_acceptance as pruning_script


def write(path, matrices):
    """matrices: name -> float array, stored as BF16."""
    header, payload = {}, b""
    for name, values in matrices.items():
        values = np.asarray(values, np.float32)
        raw = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(values.shape),
            "data_offsets": [len(payload), len(payload) + len(raw)],
        }
        payload += raw
    encoded = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class Scratch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


PARENT = np.arange(1, 41, dtype=np.float32).reshape(4, 10) / 64


def smallest(values, count):
    """The correct unstructured mask."""
    result = values.copy().ravel()
    result[np.argsort(np.abs(result), kind="stable")[:count]] = 0
    return result.reshape(values.shape)


def largest(values, count):
    return np.where(values >= np.sort(values, axis=None)[-count], 0, values)


class StubPruner:
    """Answers the pruning script's tool calls and writes the chosen child."""

    def __init__(self, evidence, mask):
        self.evidence, self.mask, self.plans = evidence, mask, {}
        self.run = evidence / "run"

    def child(self, name, matrices):
        write(self.run / "state" / "scratch" / name / "model.safetensors", matrices)

    def names(self):
        return pruning_script.PERCENTAGES["magnitude-10"]["tensors"]

    def call(self, tool, **args):
        if tool == "list_models":
            return {"models": []}
        if tool == "read_trace":
            return {"rows": [None] * len(pruning_script.POSITIONS), "missing_positions": []}
        if tool == "diff_tensors":
            return {"tensors": [{"name": name} for name in self.names()]}
        raise AssertionError(f"the gate should have stopped before {tool}")

    def write(self, tool, label, **args):
        if tool == "register_model":
            return {"id": label}
        if tool == "create_scratch":
            self.child("parent", {name: PARENT for name in self.names()})
            return {"id": "parent", "sha256": "p"}
        if tool == "prune_model":
            self.child(
                label,
                {
                    name: self.mask(PARENT, args["pruning"]["basis_points"] * 40 // 10000)
                    for name in self.names()
                },
            )
            return {
                "id": label,
                "state": "scratch",
                "qualification": "not release-qualified",
                "provenance": {"pruning": args["pruning"]},
            }
        raise AssertionError(f"the gate should have stopped before {tool}")

    def convert(self, row, assets, label):
        return {"sha256": "g"}

    def trace(self, row, gguf, label):
        return "trace"


class Pruning(Scratch):
    def dense(self, mask):
        pruning_script.dense(StubPruner(self.root, mask), self.root / "run")

    def test_stub_worker_with_the_wrong_mask_fails(self):
        with self.assertRaisesRegex(RuntimeError, "did not remove the smallest"):
            self.dense(largest)

    def test_stub_worker_with_no_effect_fails(self):
        with self.assertRaisesRegex(RuntimeError, "changed tensors differ"):
            self.dense(lambda values, count: values)

    def test_correct_masks_pass_and_wrong_ones_do_not(self):
        parent, child = self.root / "parent", self.root / "child"
        down = "model.layers.3.mlp.down_proj.weight"
        out = "model.layers.3.self_attn.o_proj.weight"
        write(parent, {"w": PARENT, down: PARENT, out: PARENT})
        plan = dict(mode="unstructured", basis_points=1000, tensors=["w"])
        write(child, {"w": smallest(PARENT, 4), down: PARENT, out: PARENT})
        self.assertEqual(effects.check_pruning(parent, child, plan), {"w": 4})
        for wrong in (smallest(PARENT, 3), smallest(PARENT, 4) * 2):
            write(child, {"w": wrong, down: PARENT, out: PARENT})
            with self.assertRaises(RuntimeError):
                effects.check_pruning(parent, child, plan)
        for mode, name, extra in (("mlp_neurons", down, {}), ("attention_heads", out, {"heads": 5})):
            plan = dict(mode=mode, basis_points=4000, layer=3, **extra)
            count = 4  # 4 columns, or 2 heads of 2 columns
            good = PARENT.copy()
            good[:, :count] = 0
            write(child, {"w": PARENT, down: PARENT, out: PARENT} | {name: good})
            self.assertEqual(effects.check_pruning(parent, child, plan), {name: 16})
            bad = PARENT.copy()
            bad[:, -count:] = 0
            write(child, {"w": PARENT, down: PARENT, out: PARENT} | {name: bad})
            with self.assertRaisesRegex(RuntimeError, "weakest groups"):
                effects.check_pruning(parent, child, plan)


class StubMerger:
    """An HTTP stub for the merge script's controller. `effect` edits the child."""

    def __init__(self, run, effect):
        self.run, self.effect = run, effect
        self.base = np.arange(896, dtype=np.float32) / 1024

    def child(self, name, values):
        write(self.run / "state" / "scratch" / name / "model.safetensors", {merge_script.w8.TENSOR: values})

    def open(self, request, timeout):
        body = json.loads(request.data)
        if not request.full_url.endswith("/mcp"):
            return io.BytesIO(b"{}")
        params = body["params"]
        if body["method"] == "initialize":
            result = {}
        elif body["method"] == "tools/list":
            result = {"tools": [{"name": "merge_models"}]}
        else:
            result = {"isError": False, "structuredContent": self.tool(params["name"], params["arguments"])}
        return io.BytesIO(json.dumps({"result": result}).encode())

    def tool(self, name, args):
        label = args.get("idempotency_key", "")
        if name == "list_models":
            return {"models": []}
        if name == "register_model":
            return {"id": label}
        if name == "create_scratch":
            self.child("base", self.base)
            return {"id": "base", "sha256": "b"}
        if name == "convert_scratch_gguf":
            return {"id": "job-" + args["id"], "revision": args["sha256"]}
        if name == "get_job":
            return {"state": "succeeded", "result": {"gguf": {"revision_sha256": "b", "sha256": "g"}}}
        if name == "apply_edit":
            return {"id": label, "sha256": "i" + label[-1]}
        if name == "merge_models":
            self.child("merged", self.effect(self.base))
            return {
                "id": "merged",
                "state": "scratch",
                "qualification": merge_script.w8.QUALIFICATION,
                "provenance": {"parent_id": "base", "merge": {"inputs": args["inputs"]}},
            }
        if name == "discard_scratch":
            return {}
        if name == "diff_tensors":
            return {"tensors": [{"name": merge_script.w8.TENSOR, "l2": 1.0, "changed_elements": 1}]}
        raise AssertionError(f"the gate should have stopped before {name}")


class Merge(Scratch):
    def exercise(self, effect):
        stub = StubMerger(self.root / "run", effect)
        evidence = self.root / "evidence"
        evidence.mkdir()
        with mock.patch.object(merge_script, "build_opener", lambda *_: stub):
            merge_script.exercise("http://stub", types.SimpleNamespace(evidence=evidence), stub.run)

    def test_stub_worker_with_a_wrong_merge_fails(self):
        with self.assertRaisesRegex(RuntimeError, "differ from the client-side merge"):
            self.exercise(lambda base: base + np.where(np.arange(896) < 640, 1 / 64, 0))

    def test_stub_worker_with_no_effect_fails(self):
        with self.assertRaisesRegex(RuntimeError, "changed tensors differ"):
            self.exercise(lambda base: base)

    def test_client_merge_matches_the_pinned_mergekit_reference(self):
        reference = json.loads(
            (
                QUALIFICATION.parent / "crates/worker/src/weight_source/scratch" / "merge/reference.json"
            ).read_text()
        )
        base, *inputs = reference["inputs"]
        for name, algorithm in (
            ("task_arithmetic", {"method": "task_arithmetic"}),
            ("ties", {"method": "ties", "density": 0.4}),
            ("dare_linear", {"method": "dare_linear", "drop_rate": 0.0, "seed": 2026}),
            ("dare_ties", {"method": "dare_ties", "drop_rate": 0.0, "seed": 2026}),
        ):
            with self.subTest(name):
                merged = effects.merge_values(base, inputs, [0.5, 2.0], algorithm)
                np.testing.assert_array_equal(
                    merged, np.asarray(reference["outputs"][name]["values"], np.float32)
                )


class MergeArithmetic(Scratch):
    def test_a_correct_task_arithmetic_child_passes(self):
        parent, child = self.root / "parent", self.root / "child"
        write(parent, {"w": [1.0, 2.0, 3.0]})
        # Inputs add (+2, +2) at 0 and (+4, +4) at 1; weights 0.5 and 0.75.
        write(child, {"w": [2.0, 6.0, 6.0]})
        edits = [(0, [2.0, 2.0]), (1, [4.0, 4.0])]
        algorithm = {"method": "task_arithmetic"}
        self.assertEqual(effects.check_merge(parent, child, "w", edits, [0.5, 0.75], algorithm), 3)


class Gates(Scratch):
    def test_an_edit_that_lowers_the_target_probability_fails(self):
        score = lambda after: {"counterfact_target_probability": {"before": 0.2, "after": after}}
        effects.require_efficacy("rome", score(0.3))
        for after in (0.2, 0.1):
            with self.assertRaisesRegex(RuntimeError, "did not rise"):
                effects.require_efficacy("rome", score(after))

    def test_a_changed_library_and_manifest_line_fail_the_pin(self):
        library = self.root / "libx.so"
        manifest = self.root / "SHA256SUMS"
        library.write_bytes(b"reviewed")
        manifest.write_text(f"{common.sha(library)}  libx.so\n")
        pin = common.sha(manifest)
        common.check_manifest(manifest, pin)
        library.write_bytes(b"swapped")
        with self.assertRaises(subprocess.CalledProcessError):
            common.check_manifest(manifest, pin)
        manifest.write_text(f"{common.sha(library)}  libx.so\n")
        with self.assertRaisesRegex(RuntimeError, "pin mismatch"):
            common.check_manifest(manifest, pin)

    def test_a_rerun_cannot_reuse_the_old_report(self):
        (self.root / "report.json").write_text('{"status": "passed"}')
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                QUALIFICATION / "circuit_acceptance.py",
                "--bins",
                self.root,
                "--evidence",
                self.root,
                "--pin",
                self.root,
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("use a new evidence directory", done.stderr)

    def test_gates_survive_python_optimize_mode(self):
        # `python -O` removes assert statements, so no script may gate on one.
        offenders = [
            path.name
            for path in QUALIFICATION.glob("*.py")
            if not path.name.startswith("test_")
            and not path.name.endswith("_test.py")
            and any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(path.read_text())))
        ]
        self.assertEqual(offenders, [])

    def test_cleanup_kills_a_child_that_ignores_sigterm(self):
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
                "print(flush=True);time.sleep(60)",
            ],
            stdout=subprocess.PIPE,
        )
        self.addCleanup(child.stdout.close)
        child.stdout.readline()
        common.stop(child, 0.2)
        self.assertIsNotNone(child.returncode)

    def test_test_stacks_do_not_inherit_brewery_settings(self):
        with mock.patch.dict("os.environ", {"BREWERY_DATA": "/live"}):
            env = common.clean_env(self.root, BREWERY_POLL_MS=50)
        self.assertNotIn("BREWERY_DATA", env)
        self.assertEqual(env["BREWERY_POLL_MS"], "50")

    def test_bf16_rounds_ties_to_even_like_the_worker(self):
        self.assertEqual(common.bf16(1.0), 0x3F80)
        self.assertEqual(common.bf16(-2.0), 0xC000)
        self.assertEqual(common.bf16(1 + 1 / 256), 0x3F80)
        self.assertEqual(common.bf16(1 + 3 / 256), 0x3F82)


if __name__ == "__main__":
    unittest.main()
