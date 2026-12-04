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
        time.sleep(.25)
    raise AssertionError(f"{path} did not finish: {row}")


def set_policy(url, limits):
    request(url, "admin/actions", {
        "action": "set_host_resources", "worker": "tiny", "revision": 0,
        "resources": limits,
    })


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
    path.write_bytes(data[:at + 4] + struct.pack("<Q", span) + name + data[at + 12 + size:])


@unittest.skipUnless(os.getenv("BREWERY_QUALITY_TEST_BINS"), "requires real binaries and tiny fixtures")
class QualityRuntime(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        (self.root / "worker").mkdir(mode=0o700)
        self.bins = Path(os.environ["BREWERY_QUALITY_TEST_BINS"])
        self.fixtures = Path(os.environ["BREWERY_QUALITY_TEST_FIXTURES"])
        self.llama = Path(os.environ["BREWERY_QUALITY_TEST_LLAMA"])
        (self.root / "bin").symlink_to(self.bins)
        self.model = Path(shutil.copy(self.fixtures / "tiny-qwen2-f32.gguf", self.inputs))
        self.corpus = self.fixtures / "wikitext-2-raw-test.txt"

    def launch(self, tool=None, extra_env=None):
        tool = tool or self.llama / "llama-perplexity"
        env = {
            "BREWERY_CPU_THREADS": "2", "BREWERY_GGUF_QUANTIZER": str(self.llama / "llama-quantize"),
            "BREWERY_GGUF_PERPLEXITY": str(tool), "BREWERY_GGUF_PERPLEXITY_SHA256": sha(tool),
            "BREWERY_GGUF_QUALITY_CORPUS": str(self.corpus), "BREWERY_GGUF_QUALITY_CORPUS_SHA256": sha(self.corpus),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": system_libraries(
                self.llama / "llama-perplexity", Path(sys.executable).resolve(), "/bin/sh"),
        }
        env.update(extra_env or {})
        save(self.root / "worker.json", {
            "root": str(self.root / "worker"), "source_roots": [str(self.inputs)], "disk_reserve_bytes": 0,
            "engine": str(self.bins / "brewery-engine"), "engine_env": env,
        })
        save(self.root / "dispatch.json", {"hosts": {"tiny": {
            "local": True, "worker": str(self.bins / "brewery-worker"),
            "config": str(self.root / "worker.json"),
            "capabilities": {
                "gguf_output": True, "gguf_quality": True,
                "gguf_generate": "BREWERY_GGUF_LLAMA_SERVER" in env,
                "hf_generate": "BREWERY_QWEN4_REVIEWED_TOKENIZER" in env,
            },
        }}})
        return controller(self.root, 0)

    def register(self, url, model=None, kind="gguf"):
        return request(url, "models", {"kind": kind, "host": "tiny", "path": str(model or self.model)})[0]["id"]

    def helper(self):
        helper = Path(shutil.copy(Path(__file__).resolve().parents[1] / "tools/brewery-runtime-eval.py", self.root))
        helper.chmod(0o700)
        return helper

    def convert(self, url, model):
        return terminal(url, "conversions", {
            "format": "gguf", "input_ids": [model], "options": {"preset": "BF16"},
        })

    def fixture_tool(self, reference, candidate, clipped=None, write_receipt=True, score_delta=0):
        # Deterministic process-boundary fixture: both old diagnostics and the
        # new private result file. The controller, worker, and dispatcher are real.
        tool = self.root / "perplexity"
        source = Path(__file__).with_name("gguf_measurement_fixture.c")
        subprocess.run(["cc", f"-DREFERENCE={reference}", f"-DCANDIDATE={candidate}",
                        f"-DCLIPPED={clipped or reference}", f"-DRECEIPT={int(write_receipt)}",
                        f"-DSCORE_DELTA={score_delta}",
                        str(source), "-o", str(tool)], check=True)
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
            with self.subTest(value=value, delta=delta), self.launch(
                self.fixture_tool(value, 7, score_delta=delta)
            ) as url:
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
            job = terminal(url, "jobs", {
                "kind": "gguf_quality", "input_ids": [candidate, reference],
                "options": {
                    "candidate_sha256": sha(self.model), "reference_sha256": sha(reference_file),
                    "corpus_sha256": sha(self.corpus), "ctx": 64, "chunks": 4,
                },
            })
            self.assertEqual(job["state"], "failed", job)
            self.assertIn("disk reserve", job["error"].lower())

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
            paired = terminal(url, "jobs", {
                "kind": "gguf_quality", "input_ids": [flow["artifact_model_id"], reference],
                "options": {
                    "candidate_sha256": report["candidate_sha256"], "reference_sha256": sha(self.model),
                    "corpus_sha256": sha(self.corpus), "ctx": 128, "chunks": 2,
                },
            })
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
            job = terminal(url, "jobs", {"kind": "gguf_quality", "input_ids": [self.register(url, c), self.register(url, r)],
                "options": {"candidate_sha256": sha(c), "reference_sha256": sha(r), "corpus_sha256": sha(self.corpus),
                            "ctx": 256, "chunks": 1}})
            self.assertEqual(job["state"], "succeeded", job)
            self.assertEqual(job["result"]["reference_ppl"], 7)
            self.assertEqual(job["result"]["ppl_ratio"], 2.5)

    def test_real_offline_gguf_multiline_and_server_pin(self):
        server_path = os.getenv("BREWERY_QUALITY_TEST_SERVER")
        if not server_path:
            self.skipTest("requires the pinned llama-server")
        server = Path(server_path)
        python = Path(sys.executable)
        stdlib = Path(sysconfig.get_path("stdlib")).resolve()
        helper = self.helper()
        setup = {
            "BREWERY_RUNTIME_EVAL": str(helper), "BREWERY_RUNTIME_EVAL_SHA256": sha(helper),
            "BREWERY_RUNTIME_EVAL_PYTHON": str(python), "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": sha(python),
            "BREWERY_GGUF_LLAMA_SERVER": str(server), "BREWERY_GGUF_LLAMA_SERVER_SHA256": sha(server),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": system_libraries(
                server, python, *sorted((stdlib / "lib-dynload").glob("*.so"))),
            "BREWERY_OFFLINE_PYTHON_STDLIB": str(stdlib),
        }
        model = Path(shutil.copy(self.fixtures / "tiny-evaluation.gguf", self.inputs))
        for overrides, reason in [
            ({"BREWERY_GGUF_LLAMA_SERVER_SHA256": ""}, "LLAMA_SERVER_SHA256"),
            ({"BREWERY_GGUF_LLAMA_SERVER_SHA256": "f" * 64}, "LLAMA_SERVER_SHA256"),
            ({"BREWERY_OFFLINE_SYSTEM_LIBRARIES": str(self.inputs)}, "OFFLINE_SYSTEM_LIBRARIES"),
            ({"BREWERY_OFFLINE_PYTHON_STDLIB": str(self.inputs)}, "OFFLINE_PYTHON_STDLIB"),
            ({}, None),
        ]:
            with self.subTest(reason=reason, overrides=overrides), self.launch(extra_env=setup | overrides) as url:
                prompt = "Write a greeting.\nThis is a second line."
                body = {
                    "kind": "generate", "input_ids": [self.register(url, model)],
                    "options": {"model_sha256": sha(model), "max_tokens": 8}, "prompt": prompt,
                }
                if reason:
                    with self.assertRaises(HTTPError) as error:
                        request(url, "jobs", body)
                    with error.exception as response:
                        self.assertEqual(response.code, 409)
                        self.assertIn(reason, response.read().decode())
                else:
                    job = terminal(url, "jobs", body)
                    log = self.root / "worker" / "jobs" / job["id"] / "engine-stderr.log"
                    self.assertEqual(job["state"], "succeeded", log.read_text() if log.is_file() else job)
                    self.assertNotIn("This is a second line.", job["result"]["text"])

    def test_real_indexed_hf_checks_records_and_uses_greedy(self):
        runtime = os.getenv("BREWERY_QUALITY_TEST_HF_RUNTIME")
        tokenizer = os.getenv("BREWERY_QUALITY_TEST_TOKENIZER")
        if not runtime or not tokenizer:
            self.skipTest("requires the pinned HF runtime and reviewed tokenizer")
        runtime = Path(runtime)
        python = runtime / ".venv/bin/python"
        stdlib = Path(subprocess.check_output([
            python, "-I", "-B", "-S", "-c", "import sysconfig; print(sysconfig.get_path('stdlib'))",
        ], text=True).strip()).resolve()
        helper = self.helper()
        site = runtime / ".venv/lib/python3.12/site-packages"
        libraries = system_libraries(python.resolve(), site / "torch/lib/libtorch_cpu.so",
                                     *sorted((stdlib / "lib-dynload").glob("*.so")))
        libraries = ":".join(p for p in libraries.split(":") if not Path(p).is_relative_to(runtime))
        pin = subprocess.check_output([python, "-I", "-B", "-S", helper, "--runtime-records-sha256"],
                                      text=True).strip()
        setup = {
            "BREWERY_RUNTIME_EVAL": str(helper), "BREWERY_RUNTIME_EVAL_SHA256": sha(helper),
            "BREWERY_RUNTIME_EVAL_PYTHON": str(python), "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": sha(python),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": libraries, "BREWERY_OFFLINE_PYTHON_STDLIB": str(stdlib),
            "BREWERY_QWEN4_REVIEWED_TOKENIZER": tokenizer,
        }
        model = self.inputs / "tiny-indexed"
        shutil.copytree(runtime / "fixture", model)
        (model / "generation_config.json").write_text('{"num_beams":4}')
        for configured in ["", "f" * 64, pin]:
            with self.launch(extra_env=setup | {"BREWERY_HF_RUNTIME_RECORDS_SHA256": configured}) as url:
                body = {
                    "kind": "generate", "input_ids": [self.register(url, model, "hf")],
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
