"""Quality regressions through an isolated controller and the real dispatcher.

Set BREWERY_QUALITY_TEST_BINS, BREWERY_QUALITY_TEST_FIXTURES and
BREWERY_QUALITY_TEST_LLAMA to directories with the worker binaries,
tiny-qwen2-f32.gguf / tiny-gpt2.gguf / wikitext-2-raw-test.txt, and the
pinned llama-quantize / patched llama-perplexity builds.
Set BREWERY_QUALITY_TEST_SERVER to enable the tiny-evaluation.gguf test.
For the indexed HF test, set BREWERY_QUALITY_TEST_HF_RUNTIME to a reviewed
runtime directory with .venv, the pinned archive and a tiny two-shard
fixture/ snapshot, and BREWERY_QUALITY_TEST_TOKENIZER to the reviewed assets.
The tests require bubblewrap and permission to create namespaces.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from local_sm120 import controller, request, save


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tree_sha(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(f"{path.relative_to(root)}\0{path.stat().st_size}\0{sha(path)}\n".encode())
    return digest.hexdigest()


def system_libraries(*programs):
    libraries = set()
    for program in programs:
        output = subprocess.run(["ldd", str(program)], capture_output=True, text=True).stdout
        for line in output.splitlines():
            libraries.update(re.findall(r"(?<!\S)/\S+", line))
    return ":".join(sorted(libraries))


def terminal(url, path, body):
    row, _ = request(url, path, body)
    for _ in range(240):
        row, _ = request(url, f"{path}/{row['id']}")
        if row["state"] not in {"queued", "running"}:
            return row
        time.sleep(0.25)
    raise AssertionError(f"{path} did not finish: {row}")


def set_policy(url, limits):
    request(
        url,
        "admin/actions",
        {
            "action": "set_host_resources",
            "worker": "tiny",
            "revision": 0,
            "resources": limits,
        },
    )


def set_name(path, name):
    # Keep the tensor payload at its original alignment after replacing the
    # single string field. The synthetic short model has space in its name
    # record when adding whole alignment blocks.
    data = path.read_bytes()
    at = data.index(b"general.name") + len(b"general.name")
    kind, size = struct.unpack_from("<IQ", data, at)
    assert kind == 8
    span = size + 32 * max(0, (len(name) - size + 31) // 32)
    name = name.ljust(span, b" ")
    path.write_bytes(data[: at + 4] + struct.pack("<Q", span) + name + data[at + 12 + size :])


@unittest.skipUnless(os.getenv("BREWERY_QUALITY_TEST_BINS"), "requires real binaries and tiny fixtures")
class QualityRuntime(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.bins = Path(os.environ["BREWERY_QUALITY_TEST_BINS"])
        self.fixtures = Path(os.environ["BREWERY_QUALITY_TEST_FIXTURES"])
        self.llama = Path(os.environ["BREWERY_QUALITY_TEST_LLAMA"])
        (self.root / "bin").symlink_to(self.bins)
        self.model = Path(shutil.copy(self.fixtures / "tiny-qwen2-f32.gguf", self.inputs))
        self.corpus = self.fixtures / "wikitext-2-raw-test.txt"

    def configure(self, tool=None, extra_env=None, engine=None, worker_settings=None):
        tool = tool or self.llama / "llama-perplexity"
        env = {
            "BREWERY_CPU_THREADS": "2",
            "BREWERY_GGUF_QUANTIZER": str(self.llama / "llama-quantize"),
            "BREWERY_GGUF_PERPLEXITY": str(tool),
            "BREWERY_GGUF_PERPLEXITY_SHA256": sha(tool),
            "BREWERY_GGUF_QUALITY_CORPUS": str(self.corpus),
            "BREWERY_GGUF_QUALITY_CORPUS_SHA256": sha(self.corpus),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": system_libraries(
                self.llama / "llama-perplexity", Path(sys.executable).resolve(), "/bin/sh"
            ),
        }
        env.update(extra_env or {})
        save(
            self.root / "worker.json",
            {
                "root": str(self.root / "worker"),
                "source_roots": [str(self.inputs)],
                "disk_reserve_bytes": 0,
                "engine": str(engine or self.bins / "brewery-engine"),
                "engine_env": env,
            }
            | (worker_settings or {}),
        )
        save(
            self.root / "dispatch.json",
            {
                "hosts": {
                    "tiny": {
                        "local": True,
                        "worker": str(self.bins / "brewery-worker"),
                        "config": str(self.root / "worker.json"),
                        "capabilities": {
                            "gguf_output": True,
                            "gguf_quality": True,
                            "gguf_generate": "BREWERY_GGUF_LLAMA_SERVER" in env,
                            "hf_generate": "BREWERY_QWEN4_REVIEWED_TOKENIZER" in env,
                        },
                    }
                }
            },
        )

    def launch(self, tool=None, extra_env=None, engine=None):
        self.configure(tool, extra_env, engine)
        return controller(self.root, 0, startup_timeout=45)

    def probe(self, kind):
        result = subprocess.run(
            [self.bins / "brewery-dispatch", "offline-inference-probe", "tiny", kind],
            env=os.environ | {"BREWERY_DISPATCH_CONFIG": str(self.root / "dispatch.json")},
            capture_output=True,
            check=True,
            timeout=130,
        )
        return json.loads(result.stdout)

    def host(self, url):
        state, _ = request(url, "state")
        return next(host for host in state["hosts"] if host["id"] == "tiny")

    def hf_readiness(self, url, timeout=120):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            host = self.host(url)
            if "pending probe" not in host["reasons"].get("hf_generate", "").lower():
                return host
            time.sleep(0.1)
        self.fail("HF probe did not finish")

    def register(self, url, model=None, kind="gguf"):
        return request(url, "models", {"kind": kind, "host": "tiny", "path": str(model or self.model)})[0][
            "id"
        ]

    def helper(self):
        helper = Path(
            shutil.copy(Path(__file__).resolve().parents[1] / "tools/brewery-runtime-eval.py", self.root)
        )
        helper.chmod(0o700)
        return helper

    def convert(self, url, model):
        return terminal(
            url,
            "conversions",
            {
                "format": "gguf",
                "input_ids": [model],
                "options": {"preset": "BF16"},
            },
        )

    def fixture_tool(self, reference, candidate, clipped=None, write_receipt=True, score_delta=0):
        # Deterministic process-boundary fixture: both old diagnostics and the
        # new private result file. The controller, worker, and dispatcher are real.
        tool = self.root / "perplexity"
        source = Path(__file__).with_name("gguf_measurement_fixture.c")
        subprocess.run(
            [
                "cc",
                f"-DREFERENCE={reference}",
                f"-DCANDIDATE={candidate}",
                f"-DCLIPPED={clipped or reference}",
                f"-DRECEIPT={int(write_receipt)}",
                f"-DSCORE_DELTA={score_delta}",
                str(source),
                "-o",
                str(tool),
            ],
            check=True,
        )
        return tool

    def test_metric_looking_metadata_does_not_pass_short_corpus(self):
        set_name(self.model, b"Fixture: PPL = 7; metadata is not a measurement")
        self.corpus = self.root / "short.txt"
        self.corpus.write_text("a small sample")
        for tool in (self.fixture_tool(7, 7, write_receipt=False), None):
            with self.subTest(tool=tool), self.launch(tool) as url:
                flow = self.convert(url, self.register(url))
                self.assertEqual(flow["stage"], "runtime", flow)
                self.assertEqual(flow["state"], "failed", flow)
                self.assertNotIn("artifact_model_id", flow)

    def test_high_reference_ppl_cannot_approve_matching_candidate(self):
        with self.launch(self.fixture_tool(50000, 50000)) as url:
            flow = self.convert(url, self.register(url))
            self.assertEqual(flow["stage"], "runtime", flow)
            self.assertEqual(flow["state"], "failed", flow)
            self.assertNotIn("artifact_model_id", flow)

    def test_invalid_native_measurements_withhold_artifact(self):
        for value, delta in [(7, -1), ("NAN", 0), ("INFINITY", 0)]:
            with (
                self.subTest(value=value, delta=delta),
                self.launch(self.fixture_tool(value, 7, score_delta=delta)) as url,
            ):
                flow = self.convert(url, self.register(url))
                self.assertEqual(flow["stage"], "runtime", flow)
                self.assertEqual(flow["state"], "failed", flow)
                self.assertNotIn("artifact_model_id", flow)

    def test_real_dispatch_enforces_paired_quality_disk_reserve(self):
        reference_file = Path(shutil.copy(self.model, self.inputs / "reference.gguf"))
        with self.launch() as url:
            candidate = self.register(url)
            reference = self.register(url, reference_file)
            set_policy(url, {"disk_reserve_bytes": 1 << 50})
            job = terminal(
                url,
                "jobs",
                {
                    "kind": "gguf_quality",
                    "input_ids": [candidate, reference],
                    "options": {
                        "candidate_sha256": sha(self.model),
                        "reference_sha256": sha(reference_file),
                        "corpus_sha256": sha(self.corpus),
                        "ctx": 64,
                        "chunks": 4,
                    },
                },
            )
            self.assertEqual(job["state"], "failed", job)
            self.assertIn("disk reserve", job["error"].lower())

    def test_paired_payload_respects_the_worker_disk_floor(self):
        self.model = Path(shutil.copy(self.fixtures / "tiny-gpt2.gguf", self.inputs))
        reference_file = Path(shutil.copy(self.model, self.inputs / "reference.gguf"))
        with self.launch() as url:
            candidate = self.register(url)
            reference = self.register(url, reference_file)
            # GPT-2 with 50,257 tokens, 128 context and 16 chunks writes
            # about 96 MiB of logits, before the converter's margin.
            payload = 20 + 4 * 128 * 16 + 2 * (50_258 + 4) * 63 * 16
            free = shutil.disk_usage(self.root).free
            reserve = free - (64 << 20)
            self.assertGreater(free, max(reserve, payload))
            self.assertLess(free, reserve + payload)
            set_policy(url, {"disk_reserve_bytes": reserve})
            job = terminal(
                url,
                "jobs",
                {
                    "kind": "gguf_quality",
                    "input_ids": [candidate, reference],
                    "options": {
                        "candidate_sha256": sha(self.model),
                        "reference_sha256": sha(reference_file),
                        "corpus_sha256": sha(self.corpus),
                        "ctx": 128,
                        "chunks": 16,
                    },
                },
            )
            self.assertEqual(job["state"], "failed", job)
            log = self.root / "worker" / "jobs" / job["id"] / "engine-stderr.log"
            self.assertIn("insufficient disk for private reference logits", log.read_text())

    def test_native_ppl_and_kl_use_one_scoring_thread(self):
        tool = self.llama / "llama-perplexity"
        args = [
            tool,
            "-m",
            self.model,
            "-f",
            self.corpus,
            "-c",
            "64",
            "-b",
            "64",
            "-ub",
            "64",
            "-t",
            "1",
            "--chunks",
            "4",
            "-ngl",
            "0",
            "--fit",
            "off",
            "--offline",
        ]
        receipt = self.root / "result.json"
        for flags in [
            ["--save-all-logits", "base.logits"],
            ["--kl-divergence", "--kl-divergence-base", "base.logits"],
        ]:
            with self.subTest(flags=flags):
                receipt.unlink(missing_ok=True)
                subprocess.run(
                    args + flags,
                    cwd=self.root,
                    check=True,
                    capture_output=True,
                    env=os.environ | {"BREWERY_LLAMA_METRICS_FILE": str(receipt)},
                )
                self.assertEqual(json.loads(receipt.read_text()).get("scoring_threads"), 1)

    def test_unavailable_opted_in_quality_cannot_fall_back_to_verify(self):
        libs = system_libraries(self.llama / "llama-perplexity").split(":")
        incomplete = ":".join(path for path in libs if "ld-linux" not in path and "ld-musl" not in path)
        self.assertNotEqual(incomplete, ":".join(libs), "fixture needs a dynamic loader")
        with self.launch(extra_env={"BREWERY_OFFLINE_SYSTEM_LIBRARIES": incomplete}) as url:
            state, _ = request(url, "state")
            host = next(host for host in state["hosts"] if host["id"] == "tiny")
            self.assertIs(host["gguf_quality_required"], True)
            self.assertIs(host["capabilities"]["gguf_quality_ready"], False)
            self.assertIn("OFFLINE_SYSTEM_LIBRARIES", host["reasons"]["gguf_quality_ready"])
            model = self.register(url)
            with self.assertRaises(HTTPError) as error:
                request(
                    url,
                    "conversions",
                    {"format": "gguf", "input_ids": [model], "options": {"preset": "BF16"}},
                )
            with error.exception as response:
                self.assertEqual(response.code, 409)
                self.assertIn("OFFLINE_SYSTEM_LIBRARIES", response.read().decode())

    def test_quality_probe_initializes_a_fresh_worker_root(self):
        self.assertFalse((self.root / "worker").exists())
        with self.launch() as url:
            state, _ = request(url, "state")
            host = next(host for host in state["hosts"] if host["id"] == "tiny")
            self.assertIs(host["capabilities"].get("gguf_quality_ready"), True, host["reasons"])
            self.assertEqual((self.root / "worker").stat().st_mode & 0o777, 0o700)

    def test_hf_probe_keeps_the_worker_disk_floor(self):
        _, setup, pin = self.hf_setup()
        setup["BREWERY_HF_RUNTIME_RECORDS_SHA256"] = pin
        self.configure(extra_env=setup)
        baseline = self.probe("hf")
        self.assertIs(baseline["ready"], True, baseline)

        # The real HF closure fits with the base reserve (zero). No disk
        # allocation is necessary to make it fail with the configured floor.
        floor = shutil.disk_usage(self.root).free + (1 << 30)
        self.configure(
            extra_env=setup,
            worker_settings={
                "resource_bounds": {"disk_reserve_bytes": {"min": floor, "max": floor}},
            },
        )
        probe = self.probe("hf")
        self.assertIs(probe["ready"], False, probe)
        self.assertEqual(probe["reason"], "insufficient disk for verified HF runtime")

    def assert_probe_receipt(self, kind, field, digest):
        reply = self.probe(kind)
        self.assertIs(reply["ready"], True, reply)
        self.assertEqual(reply.get("expected_sha256"), digest, reply)
        self.assertIn("receipt", reply)
        receipt = reply["receipt"]
        self.assertRegex(receipt["engine_version"], r"^\d+\.\d+\.\d+")
        self.assertEqual(
            receipt,
            {
                "schema_version": 1,
                "kind": kind,
                "engine_version": receipt["engine_version"],
                "sandboxed": True,
                "pins": {field: digest},
            },
        )

    def test_quality_probe_attests_its_perplexity_pin(self):
        self.configure()
        self.assert_probe_receipt("quality", "llama_perplexity_sha256", sha(self.llama / "llama-perplexity"))

    def test_gguf_probe_attests_its_server_pin(self):
        setup = self.gguf_setup()
        self.configure(extra_env=setup)
        self.assert_probe_receipt("gguf", "llama_server_sha256", setup["BREWERY_GGUF_LLAMA_SERVER_SHA256"])

    def test_hf_probe_attests_its_records_pin(self):
        _, setup, pin = self.hf_setup()
        setup["BREWERY_HF_RUNTIME_RECORDS_SHA256"] = pin
        self.configure(extra_env=setup)
        self.assert_probe_receipt("hf", "hf_records_sha256", pin)

    def test_controller_checks_runtime_probe_receipts(self):
        # Exercise malformed and legacy engine replies through the actual
        # worker and dispatcher. Valid replies from the real engine are
        # covered by the probe tests above.
        engine = self.root / "probe-responder"
        approved = {
            "schema_version": 1,
            "kind": "quality",
            "engine_version": "1.2.3",
            "sandboxed": True,
            "pins": {"llama_perplexity_sha256": sha(self.llama / "llama-perplexity")},
        }
        key = "gguf_quality_ready"
        for receipt, reason in [
            (None, "editor runtime predates the sandboxed probe; update it"),
            (approved | {"schema_version": 2}, "Unsupported offline runtime probe receipt schema version"),
            (approved | {"kind": "gguf"}, "Offline runtime probe receipt kind does not match the request"),
            (approved | {"sandboxed": False}, "Offline runtime probe receipt is not sandboxed"),
            (approved | {"pins": {}}, "Offline runtime probe receipt is missing its kind-specific SHA-256"),
            (
                approved | {"pins": {"llama_perplexity_sha256": "f" * 64}},
                "Offline runtime probe receipt SHA-256 does not match the configured pin",
            ),
            (approved | {"engine_version": ""}, "Offline runtime probe receipt has no valid engine version"),
            (approved, "Offline runtime probe reply has no valid expected SHA-256"),
            (approved, None),
        ]:
            reply = {"ready": True}
            overrides = {}
            if receipt is not None:
                reply["receipt"] = receipt
                # Even a matching sibling from the engine cannot supply
                # a missing worker pin or override a different one.
                reply["expected_sha256"] = receipt["pins"].get("llama_perplexity_sha256")
            if reason == "Offline runtime probe reply has no valid expected SHA-256":
                overrides["BREWERY_GGUF_PERPLEXITY_SHA256"] = ""
            engine.write_text(f"#!/bin/sh\nprintf '%s\\n' '{json.dumps(reply)}'\n")
            engine.chmod(0o700)
            with self.subTest(reason=reason), self.launch(engine=engine, extra_env=overrides) as url:
                host = self.host(url)
                self.assertEqual(host["capabilities"][key], reason is None, host["reasons"].get(key))
                if reason is None:
                    self.assertEqual(host["runtime_engine_versions"][key], "1.2.3")
                else:
                    self.assertEqual(host["reasons"][key], reason)
                    self.assertNotIn(key, host.get("runtime_engine_versions", {}))

    def test_hf_probe_is_pending_during_startup_and_has_a_bounded_timeout(self):
        engine = self.root / "slow-probe"
        engine.write_text(
            "#!/bin/sh\n[ \"$1 $2\" = '--offline-inference-probe hf' ] || exit 2\n"
            "sleep 4\nprintf '%s\\n' '{\"ready\":true}'\n"
        )
        engine.chmod(0o700)
        with (
            patch.dict(os.environ, {"BREWERY_HF_PROBE_TIMEOUT_SECS": "2"}),
            self.launch(
                engine=engine, extra_env={"BREWERY_QWEN4_REVIEWED_TOKENIZER": str(self.inputs)}
            ) as url,
        ):
            host = self.host(url)
            self.assertFalse(host["capabilities"]["hf_generate"])
            self.assertIn("pending probe", host["reasons"]["hf_generate"].lower())
            host = self.hf_readiness(url, timeout=8)
            self.assertFalse(host["capabilities"]["hf_generate"])
            self.assertEqual(host["reasons"]["hf_generate"], "HF runtime probe timed out after 2 s")

    def test_gpt2_gate_uses_its_verified_context(self):
        from gguf import GGUFReader, GGUFWriter
        import numpy as np

        gpt2 = GGUFReader(self.fixtures / "tiny-gpt2.gguf")
        vocab = GGUFReader(self.model)
        self.model = self.inputs / "gpt2-small-vocabulary.gguf"
        w = GGUFWriter(self.model, "gpt2")
        # Keep the representative learned-position table. Trim only the
        # vocabulary to a byte tokenizer so its small fixture PPL is bounded.
        for key, field in gpt2.fields.items():
            if key.startswith("gpt2."):
                w.add_key_value(key, field.contents(), field.types[0])
        for key, field in vocab.fields.items():
            if key.startswith("tokenizer.ggml."):
                w.add_key_value(key, field.contents(), field.types[0])
        for tensor in gpt2.tensors:
            data = tensor.data
            if tensor.name in {"token_embd.weight", "output.weight"}:
                data = data[:288]
            w.add_tensor(tensor.name, np.ascontiguousarray(data), raw_dtype=tensor.tensor_type)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        with self.launch() as url:
            flow = self.convert(url, self.register(url))
            self.assertEqual(flow["state"], "succeeded", flow)
            job, _ = request(url, "jobs/" + flow["job_ids"]["runtime"])
            report = job["result"]
            self.assertEqual(report["ctx"], 128)
            self.assertEqual(report["scored_tokens"], 16 * 63)
            self.assertEqual(report["reference_receipt"]["scored_tokens"], 16 * 63)
            # Exercise both native structured channels through the dispatcher.
            reference = self.register(url)
            paired = terminal(
                url,
                "jobs",
                {
                    "kind": "gguf_quality",
                    "input_ids": [flow["artifact_model_id"], reference],
                    "options": {
                        "candidate_sha256": report["candidate_sha256"],
                        "reference_sha256": sha(self.model),
                        "corpus_sha256": sha(self.corpus),
                        "ctx": 128,
                        "chunks": 2,
                    },
                },
            )
            self.assertEqual(paired["state"], "succeeded", paired)
            self.assertEqual(paired["result"]["scored_tokens"], 126)
            self.assertGreater(paired["result"]["top_token_agreement"], 0.9)

    def test_paired_ratio_uses_reference_measurement_not_clipped_kl_base(self):
        # A minimal parser/dispatcher fixture. The native executable is also
        # covered by the real context and metadata tests above.
        for name in ("candidate.gguf", "reference.gguf"):
            from gguf import GGUFWriter
            import numpy as np

            w = GGUFWriter(self.inputs / name, "qwen2")
            w.add_context_length(256)
            w.add_token_list(["a", "b", "c", "d"])
            w.add_tensor("output.weight", np.ones(4, dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
        c, r = (self.inputs / f"{name}.gguf" for name in ("candidate", "reference"))
        with self.launch(self.fixture_tool(7, 17.5, clipped=4)) as url:
            job = terminal(
                url,
                "jobs",
                {
                    "kind": "gguf_quality",
                    "input_ids": [self.register(url, c), self.register(url, r)],
                    "options": {
                        "candidate_sha256": sha(c),
                        "reference_sha256": sha(r),
                        "corpus_sha256": sha(self.corpus),
                        "ctx": 256,
                        "chunks": 1,
                    },
                },
            )
            self.assertEqual(job["state"], "succeeded", job)
            self.assertEqual(job["result"]["reference_ppl"], 7)
            self.assertEqual(job["result"]["ppl_ratio"], 2.5)

    def gguf_setup(self):
        server_path = os.getenv("BREWERY_QUALITY_TEST_SERVER")
        if not server_path:
            self.skipTest("requires the pinned llama-server")
        server = Path(server_path)
        python = Path(sys.executable)
        stdlib = Path(sysconfig.get_path("stdlib")).resolve()
        helper = self.helper()
        return {
            "BREWERY_RUNTIME_EVAL": str(helper),
            "BREWERY_RUNTIME_EVAL_SHA256": sha(helper),
            "BREWERY_RUNTIME_EVAL_PYTHON": str(python),
            "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": sha(python),
            "BREWERY_GGUF_LLAMA_SERVER": str(server),
            "BREWERY_GGUF_LLAMA_SERVER_SHA256": sha(server),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": system_libraries(
                server, python, *sorted((stdlib / "lib-dynload").glob("*.so"))
            ),
            "BREWERY_OFFLINE_PYTHON_STDLIB": str(stdlib),
        }

    def test_real_offline_gguf_multiline_and_server_pin(self):
        setup = self.gguf_setup()
        server = Path(setup["BREWERY_GGUF_LLAMA_SERVER"])
        model = Path(shutil.copy(self.fixtures / "tiny-evaluation.gguf", self.inputs))
        for overrides, reason in [
            ({"BREWERY_GGUF_LLAMA_SERVER_SHA256": ""}, "LLAMA_SERVER_SHA256"),
            ({"BREWERY_GGUF_LLAMA_SERVER_SHA256": "f" * 64}, "LLAMA_SERVER_SHA256"),
            ({"BREWERY_OFFLINE_SYSTEM_LIBRARIES": str(self.inputs)}, "OFFLINE_SYSTEM_LIBRARIES"),
            ({"BREWERY_OFFLINE_PYTHON_STDLIB": str(self.inputs)}, "OFFLINE_PYTHON_STDLIB"),
            ({}, None),
        ]:
            with (
                self.subTest(reason=reason, overrides=overrides),
                self.launch(extra_env=setup | overrides) as url,
            ):
                prompt = "Write a greeting.\nThis is a second line."
                body = {
                    "kind": "generate",
                    "input_ids": [self.register(url, model)],
                    "options": {"model_sha256": sha(model), "max_tokens": 8},
                    "prompt": prompt,
                }
                if reason:
                    with self.assertRaises(HTTPError) as error:
                        request(url, "jobs", body)
                    with error.exception as response:
                        self.assertEqual(response.code, 409)
                        self.assertIn(reason, response.read().decode())
                else:
                    try:
                        job = terminal(url, "jobs", body)
                    except HTTPError as error:
                        with error:
                            self.fail(error.read().decode())
                    log = self.root / "worker" / "jobs" / job["id"] / "engine-stderr.log"
                    self.assertEqual(job["state"], "succeeded", log.read_text() if log.is_file() else job)
                    self.assertNotIn("This is a second line.", job["result"]["text"])

        omitted = setup["BREWERY_OFFLINE_SYSTEM_LIBRARIES"].split(":")
        loader = subprocess.check_output(["readelf", "-l", server], text=True)
        loader = re.search(r"Requesting program interpreter: ([^\]]+)", loader).group(1)
        incomplete = ":".join(path for path in omitted if path != loader)
        self.assertNotEqual(incomplete, ":".join(omitted), "fixture needs a dynamic loader")
        with self.launch(extra_env=setup | {"BREWERY_OFFLINE_SYSTEM_LIBRARIES": incomplete}) as url:
            state, _ = request(url, "state")
            host = next(host for host in state["hosts"] if host["id"] == "tiny")
            self.assertFalse(host["capabilities"]["gguf_generate"])
            self.assertIn("OFFLINE_SYSTEM_LIBRARIES", host["reasons"]["gguf_generate"])

    def hf_setup(self):
        runtime = os.getenv("BREWERY_QUALITY_TEST_HF_RUNTIME")
        tokenizer = os.getenv("BREWERY_QUALITY_TEST_TOKENIZER")
        if not runtime or not tokenizer:
            self.skipTest("requires the pinned HF runtime and reviewed tokenizer")
        runtime = Path(runtime)
        python = runtime / ".venv/bin/python"
        stdlib = Path(
            subprocess.check_output(
                [
                    python,
                    "-I",
                    "-B",
                    "-S",
                    "-c",
                    "import sysconfig; print(sysconfig.get_path('stdlib'))",
                ],
                text=True,
            ).strip()
        ).resolve()
        helper = self.helper()
        site = runtime / ".venv/lib/python3.12/site-packages"
        libraries = system_libraries(
            python.resolve(),
            site / "torch/lib/libtorch_cpu.so",
            *sorted((stdlib / "lib-dynload").glob("*.so")),
        )
        libraries = ":".join(p for p in libraries.split(":") if not Path(p).is_relative_to(runtime))
        pin = subprocess.check_output(
            [python.resolve(), "-I", "-B", "-S", helper, "--runtime-records-sha256", site], text=True
        ).strip()
        setup = {
            "BREWERY_RUNTIME_EVAL": str(helper),
            "BREWERY_RUNTIME_EVAL_SHA256": sha(helper),
            "BREWERY_RUNTIME_EVAL_PYTHON": str(python),
            "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": sha(python),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": libraries,
            "BREWERY_OFFLINE_PYTHON_STDLIB": str(stdlib),
            "BREWERY_QWEN4_REVIEWED_TOKENIZER": tokenizer,
        }
        return runtime, setup, pin

    def test_real_indexed_hf_checks_records_and_uses_greedy(self):
        runtime, setup, pin = self.hf_setup()
        model = self.inputs / "tiny-indexed"
        shutil.copytree(runtime / "fixture", model)
        (model / "generation_config.json").write_text('{"num_beams":4}')
        for configured in ["", "f" * 64, pin]:
            with self.launch(extra_env=setup | {"BREWERY_HF_RUNTIME_RECORDS_SHA256": configured}) as url:
                host = self.hf_readiness(url)
                self.assertEqual(host["capabilities"]["hf_generate"], configured == pin, host["reasons"])
                body = {
                    "kind": "generate",
                    "input_ids": [self.register(url, model, "hf")],
                    "options": {"model_sha256": tree_sha(model), "max_tokens": 3},
                    "prompt": "Say hello.",
                }
                if configured != pin:
                    with self.assertRaises(HTTPError) as error:
                        request(url, "jobs", body)
                    with error.exception as response:
                        self.assertEqual(response.code, 409)
                        self.assertIn("HF_RUNTIME_RECORDS_SHA256", response.read().decode())
                else:
                    job = terminal(url, "jobs", body)
                    log = self.root / "worker" / "jobs" / job["id"] / "engine-stderr.log"
                    self.assertEqual(job["state"], "succeeded", log.read_text() if log.is_file() else job)
                    self.assertEqual(job["result"]["runtime_records_sha256"], pin)
                    self.assertEqual(job["result"]["generation_config"]["num_beams"], 1)
                    self.assertFalse(job["result"]["generation_config"]["do_sample"])

        # Check only an isolated copy of the environment. Neither file should
        # become visible to Python's startup or import path.
        private = self.root / "isolated-hf"
        shutil.copytree(runtime, private, symlinks=True, copy_function=os.link)
        venv = private / ".venv"
        config = venv / "pyvenv.cfg"
        config.unlink()
        config.write_bytes(
            (runtime / ".venv/pyvenv.cfg").read_bytes() + b"\ninclude-system-site-packages = true\n"
        )
        private_setup = setup | {
            "BREWERY_RUNTIME_EVAL_PYTHON": str(venv / "bin/python"),
            "BREWERY_HF_RUNTIME_RECORDS_SHA256": pin,
        }
        for changed in ["pyvenv.cfg", "unrecorded.pth"]:
            with self.subTest(changed=changed), self.launch(extra_env=private_setup) as url:
                host = self.hf_readiness(url)
                self.assertFalse(host["capabilities"]["hf_generate"])
                self.assertIn("HF_RUNTIME_RECORDS_SHA256", host["reasons"]["hf_generate"])
            if changed == "pyvenv.cfg":
                config.unlink()
                os.link(runtime / ".venv/pyvenv.cfg", config)
                (venv / "lib/python3.12/site-packages/unrecorded.pth").write_text(
                    "# unrecorded startup file\n"
                )
