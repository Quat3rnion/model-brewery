"""Exercise controller restart with real dispatcher/worker and a tiny engine fixture."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError

from local_sm120 import controller, request, save
from test_gguf_quality_runtime import sha, system_libraries


@unittest.skipUnless(os.getenv("BREWERY_QUALITY_TEST_BINS"), "requires real controller and worker binaries")
class HfReadinessQueue(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bins = Path(os.environ["BREWERY_QUALITY_TEST_BINS"])
        (self.root / "bin").symlink_to(self.bins)
        self.source = self.root / "models"
        self.source.mkdir()
        self.engine = self.root / "engine"
        self.engine.write_text(f"""#!{sys.executable}
import json, pathlib, sys, time
root = pathlib.Path({str(self.root)!r})
if sys.argv[1:2] == ['--offline-inference-probe']:
    mode = (root / 'mode').read_text()
    if mode != 'initial':
        while not (root / 'release').exists():
            time.sleep(.05)
    if mode == 'fail':
        print(json.dumps({{'ready':False, 'reason':'Pinned HF fixture failed readiness'}}))
    else:
        receipt = json.loads((root / 'ready.json').read_bytes())
        print(json.dumps(receipt))
else:
    job = json.load(sys.stdin)
    if job['kind'] == 'inspect':
        time.sleep(60)
    else:
        print(json.dumps({{'text':'fixture reply'}}))
""")
        self.engine.chmod(0o700)
        self.model = self.source / "indexed"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        self.gguf = self.source / "blocker.gguf"
        self.gguf.write_bytes(b"GGUF fixture")
        self.python = Path(sys.executable).resolve()
        libs = system_libraries(self.python)
        env = {
            "BREWERY_RUNTIME_EVAL": str(self.engine),
            "BREWERY_RUNTIME_EVAL_SHA256": sha(self.engine),
            "BREWERY_RUNTIME_EVAL_PYTHON": str(self.python),
            "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": sha(self.python),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": libs,
            "BREWERY_OFFLINE_PYTHON_STDLIB": str(
                Path(sys.base_prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}"
            ),
            "BREWERY_HF_RUNTIME_RECORDS_SHA256": "a" * 64,
            "BREWERY_QWEN4_REVIEWED_TOKENIZER": str(self.source),
        }
        save(
            self.root / "ready.json",
            {
                "ready": True,
                "receipt": {
                    "schema_version": 1,
                    "kind": "hf",
                    "engine_version": "1.2.3",
                    "sandboxed": True,
                    "pins": {"hf_records_sha256": "a" * 64},
                },
            },
        )
        save(
            self.root / "worker.json",
            {
                "root": str(self.root / "worker"),
                "source_roots": [str(self.source)],
                "disk_reserve_bytes": 0,
                "engine": str(self.engine),
                "engine_env": env,
            },
        )
        (self.root / "worker").mkdir(mode=0o700)
        save(
            self.root / "dispatch.json",
            {
                "hosts": {
                    "tiny": {
                        "local": True,
                        "worker": str(self.bins / "brewery-worker"),
                        "config": str(self.root / "worker.json"),
                        "capabilities": {"hf_generate": True},
                    }
                }
            },
        )
        (self.root / "mode").write_text("initial")

    def state(self, url):
        return request(url, "state")[0]["hosts"][0]

    def wait(self, read, ok):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            value = read()
            if ok(value):
                return value
            time.sleep(0.05)
        self.fail(f"timed out: {value}")

    def queue_then_reboot(self, mode):
        with controller(self.root, 0) as url:
            self.wait(lambda: self.state(url), lambda host: host["capabilities"]["hf_generate"])

            def register(kind, path):
                return request(url, "models", {"kind": kind, "path": str(path), "host": "tiny"})[0]["id"]

            blocker = register("gguf", self.gguf)
            model = register("hf", self.model)
            running = request(url, "jobs", {"kind": "inspect", "input_ids": [blocker]})[0]["id"]
            self.wait(lambda: request(url, f"jobs/{running}")[0], lambda j: j["state"] == "running")
            body = {
                "kind": "generate",
                "input_ids": [model],
                "prompt": "Hello.",
                "options": {"model_sha256": "a" * 64},
            }
            queued = request(url, "jobs", body)[0]["id"]
            self.assertEqual(request(url, f"jobs/{queued}")[0]["state"], "queued")
        (self.root / "mode").write_text(mode)
        with controller(self.root, 0) as url:
            request(url, f"jobs/{running}/cancel", {})
            self.wait(
                lambda: request(url, f"jobs/{running}")[0], lambda j: j["state"] in {"failed", "cancelled"}
            )
            with self.assertRaises(HTTPError) as refused:
                request(url, "jobs", body | {"prompt": "New request."})
            with refused.exception as response:
                self.assertEqual(response.code, 409)
                self.assertIn("pending probe", response.read().decode())
            # Allow several scheduler ticks with no active work.
            time.sleep(1.5)
            self.assertEqual(request(url, f"jobs/{queued}")[0]["state"], "queued")
            (self.root / "release").touch()
            return self.wait(
                lambda: request(url, f"jobs/{queued}")[0], lambda j: j["state"] in {"succeeded", "failed"}
            )

    def test_queued_hf_survives_restart_and_runs_when_ready(self):
        result = self.queue_then_reboot("pass")
        self.assertEqual(result["state"], "succeeded", result)

    def test_queued_hf_reports_the_failed_probe_reason(self):
        result = self.queue_then_reboot("fail")
        self.assertEqual(result["state"], "failed", result)
        self.assertIn("Pinned HF fixture failed readiness", result["error"])

    def test_hf_probe_timeout_default_and_bounds(self):
        dispatch = self.root / "capture-dispatch"
        dispatch.write_text(f"""#!{sys.executable}
import pathlib, os, sys
if sys.argv[1:4] == ['offline-inference-probe', 'tiny', 'hf']:
    pathlib.Path({str(self.root / "deadline")!r}).write_text(sys.argv[4])
os.execv({str(self.bins / "brewery-dispatch")!r}, sys.argv)
""")
        dispatch.chmod(0o700)
        env = os.environ | {
            "BREWERY_LISTEN": "127.0.0.1:0",
            "BREWERY_DISPATCH": str(dispatch),
            "BREWERY_DISPATCH_CONFIG": str(self.root / "dispatch.json"),
        }
        env.pop("BREWERY_HF_PROBE_TIMEOUT_SECS", None)
        for limit in ["0", "601"]:
            denied = subprocess.run(
                [self.bins / "brewery"],
                timeout=10,
                capture_output=True,
                env=env
                | {"BREWERY_DATA": str(self.root / f"state-{limit}"), "BREWERY_HF_PROBE_TIMEOUT_SECS": limit},
            )
            self.assertNotEqual(denied.returncode, 0)
            self.assertIn(b"must be between 1 and 600 seconds", denied.stderr)
        for configured, expected in [(None, "120"), ("1", "1"), ("600", "600")]:
            deadline = self.root / "deadline"
            deadline.unlink(missing_ok=True)
            if configured is not None:
                env["BREWERY_HF_PROBE_TIMEOUT_SECS"] = configured
            with subprocess.Popen(
                [self.bins / "brewery"],
                stdout=subprocess.DEVNULL,
                env=env | {"BREWERY_DATA": str(self.root / f"state-{expected}")},
            ) as process:
                try:
                    self.wait(lambda: deadline.read_text() if deadline.exists() else None, bool)
                    self.assertIsNone(process.poll())
                    self.assertEqual(deadline.read_text(), expected)
                finally:
                    process.terminate()
