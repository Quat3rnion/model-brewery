#!/usr/bin/env python3
"""Controller test double at the dispatcher process boundary. No engine or SSH."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).parent
if sys.argv[1] == "protocol":
    # An older worker does not know the request.
    if (root / "old-worker").exists():
        print(json.dumps({"error": "alpha: unknown variant `protocol`, expected one of `status` or `start`"}))
        sys.exit(2)
    version = root / "protocol"
    print(json.dumps({"protocol": int(version.read_text()) if version.exists() else 2}))
    sys.exit(0)


def worker_build():
    build = root / "build"
    return build.read_text() if build.exists() else "test-build"


if sys.argv[1] == "settings-probe":
    if (root / "old-dispatcher").exists():
        print(json.dumps({"error": "invalid dispatcher action"}))
        sys.exit(2)
    settings = json.load(sys.stdin)
    with (root / "probe-calls").open("a") as calls:
        print(json.dumps(settings), file=calls)
    while (root / "probe-delay").exists():
        time.sleep(0.01)
    if (root / "probe-invalid").exists():
        print(json.dumps({"error": "beta: cpu_threads: the role refuses this value"}))
        sys.exit(2)
    if (root / "probe-fail").exists():
        print(json.dumps({"error": "alpha: the worker refused the check"}))
        sys.exit(1)
    overrides = settings["overrides"]
    values = {
        name: {"value": overrides.get(name, 4), "source": "override" if name in overrides else "baseline"}
        for name in ("cpu_threads", "verify_bytes")
    }
    tools = {
        name: {
            "requested_path": choice["path"],
            "resolved_path": choice["path"],
            "ok": not choice["path"].endswith("/missing"),
            **({"reason": "not found"} if choice["path"].endswith("/missing") else {"sha256": "a" * 64}),
        }
        for name, choice in overrides.get("tools", {}).items()
    }
    print(
        json.dumps(
            {
                "digest": settings["digest"],
                "effective": {
                    "values": values,
                    "tools": tools,
                    "bounds": {"cpu_threads": {"min": 1, "max": 32}},
                    "supported": [
                        "cpu_threads",
                        "verify_bytes",
                        "directories",
                        "formats.safetensors",
                        "tools.weight_edit",
                    ],
                    "directories": [{"path": path, "ok": True} for path in overrides.get("directories", [])],
                    "worker_build": worker_build(),
                    "protocol": 3,
                },
            }
        )
    )
    sys.exit(0)

if sys.argv[1] == "hf-token":
    if json.load(sys.stdin)["action"] == "slot":
        print(json.dumps("a" * 64))
        sys.exit(0)
    (root / "token-started").touch()
    while (root / "token-hold").exists():
        time.sleep(0.01)
    print("true")
    sys.exit(0)
if sys.argv[1] == "stat":
    if not (root / "model-stat-fixture").exists():
        sys.exit(1)
    action, host = sys.argv[1:]
    assert host in ("alpha", "beta")
    path = json.load(sys.stdin)["path"]
    with (root / "model-stat-calls").open("a") as calls:
        print(path, file=calls)
    if path.endswith("/slow.gguf"):
        time.sleep(20)
    if path.endswith("/unknown.gguf"):
        print(json.dumps({"error": "beta: unknown variant `stat`, expected one of `status` or `start`"}))
        sys.exit(2)
    print(
        json.dumps(
            {
                "/models/current.gguf": {"state": "file", "bytes": 7},
                "/models/current.safetensors": {"state": "file", "bytes": 7},
                "/models/current.safetensors/.": {"state": "missing"},
                "/models/missing.gguf": {"state": "missing"},
            }.get(path, {"state": "outside_roots"})
        )
    )
    sys.exit(0)

if sys.argv[1] == "qsa-probe":
    while (root / "qsa-probe-delay").exists():
        time.sleep(0.01)
    with (root / "qsa-probe-calls").open("a") as f:
        print(sys.argv[2], file=f)
    if (root / "qsa-runtime-ready").exists():
        if sys.argv[2] in {"qsa-picked", "qsa-skipped"}:
            config = json.loads(Path(os.environ["BREWERY_DISPATCH_CONFIG"]).read_text())
            assert config["hosts"][sys.argv[2]]["remote_worker"].startswith("/home/brewery/")
        print('{"schema":"brewery.qsa-probe.v1","ready":true}')
        sys.exit(0)
    sys.exit(1)
if sys.argv[1] == "offline-inference-probe":
    if sys.argv[3] == "hf":
        (root / f"hf-probe-{sys.argv[2]}").touch()
        delay = root / "hf-probe-delay"
        if delay.exists():
            deadline = time.monotonic() + float(delay.read_text())
            while delay.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
    kind = sys.argv[3]
    field = {"gguf": "llama_server_sha256", "hf": "hf_records_sha256", "quality": "llama_perplexity_sha256"}[
        kind
    ]
    pin = "a" * 64
    print(
        json.dumps(
            {
                "ready": True,
                "expected_sha256": pin,
                "receipt": {
                    "schema_version": 1,
                    "kind": kind,
                    "engine_version": "1.2.3",
                    "sandboxed": True,
                    "pins": {field: pin},
                },
            }
        )
    )
    sys.exit(0)
if sys.argv[1] == "gguf-eligibility":
    request = json.load(sys.stdin)
    assert request["kind"] == "inspect"
    reason = (
        "ternary presets require a ternary-trained architecture"
        if request["options"]["gguf_type"] == "TQ2_0"
        else "missing imatrix coverage for tensor blk.0.ffn_up.weight"
    )
    print(json.dumps({"eligible": False, "reason": reason}))
    sys.exit(0)
if sys.argv[1] == "suggest-paths":
    action, host = sys.argv[1:]
    payload = json.load(sys.stdin)
    assert set(payload) == {"prefix"}
    assert host in ("alpha", "beta")
    prefix = payload["prefix"]
    if prefix in ("/timeout/", "/disconnect/"):
        transport = subprocess.Popen(["sleep", "20"])
        (root / f"suggest-{prefix.strip('/')}-pid").write_text(f"{os.getpid()} {transport.pid}")
        time.sleep(20)
    if prefix == "/unreachable/":
        print("private transport diagnostics", file=sys.stderr)
        print('{"error":"private remote detail"}')
        sys.exit(1)
    if prefix == "/malformed/":
        print(json.dumps({"items": [{"path": "/malformed/../private", "kind": "file"}], "truncated": False}))
        sys.exit(0)
    if prefix == "/oversized/":
        print(" " * (64 * 1024 + 1))
        sys.exit(0)
    if not prefix:
        print(json.dumps({"items": [{"path": "/model roots", "kind": "directory"}], "truncated": False}))
        sys.exit(0)
    print(
        json.dumps(
            {
                "items": [
                    {"path": prefix + "demo model.gguf", "kind": "file"},
                    {"path": prefix + "assets", "kind": "directory"},
                ],
                "truncated": True,
            }
        )
    )
    sys.exit(0)

# A test can script more actions. The script exits when it answered.
if (root / "campaign.py").exists():
    import io
    import runpy

    body = sys.stdin.read()
    runpy.run_path(str(root / "campaign.py"), init_globals={"root": root, "body": body})
    sys.stdin = io.StringIO(body)

action, host, job_id = sys.argv[1:]
configured = None
if action == "start-configured":
    if (root / "old-dispatcher").exists():
        print(json.dumps({"error": "invalid dispatcher action"}))
        sys.exit(2)
    configured = json.load(sys.stdin)
    (root / f"{job_id}.settings").write_text(json.dumps(configured["settings"]))
    action = "start"
job = root / f"{job_id}.json"
partial = {"artifact": "/not-published/artifact"}


def state(value, progress, **kwargs):
    return {"state": value, "progress": progress, **kwargs}


def write(value):
    tmp = job.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(job)
    return value


def out(value):
    print(json.dumps(value))


def hf_manifest(files):
    data = "".join(
        f"{f['path']}\0{f['bytes']}\0{f['sha256']}\n" for f in sorted(files, key=lambda f: f["path"])
    )
    digest = hashlib.sha256(data.encode()).hexdigest()
    return dict(files=files, sha256=digest, bundle_sha256=digest, bytes=sum(f["bytes"] for f in files))


if (root / "offline").exists():
    out(state("missing", "unrelated remote message", error="test transport failure"))
    sys.exit(255)

if action == "direction-model":
    req = json.load(sys.stdin)
    if req["kind"] == "hf":
        assert host == "alpha" and req["path"] == "/models/indexed-qwen"
        out(dict(hidden_size=2, layer_count=2) if req["sha256"] == "b" * 64 else None)
        sys.exit(0)
    assert host == "alpha" and req["kind"] == "hgn-v2" and req["path"] == "/models/import-fixture.hgn"
    out(dict(hidden_size=3, layer_count=2) if req["sha256"] == "d" * 64 else None)
    sys.exit(0)

score_counts = dict(
    refused=2, fulfilled=0, harmless=2, drift=2, labelled=2, relabelled=2, runaway=0, unused=0
)
if action == "answers":
    request = json.load(sys.stdin)
    with (root / "answer-rpcs").open("a") as calls:
        print(json.dumps({"config": os.environ.get("BREWERY_DISPATCH_CONFIG", ""), **request}), file=calls)
    if request["op"] == "score_counts":
        print(json.dumps(dict(reply="score", data=dict(answers_sha256="e" * 64, counts=score_counts))))
        sys.exit(0)
    print(json.dumps({"reply": "labels", "data": {"labelled": {}, "remaining": 0}}))
    sys.exit(0)

prior = json.loads(job.read_text()) if job.exists() else None
if action == "trace-read":
    query = json.load(sys.stdin)
    assert prior and prior["state"] == "succeeded"
    if (root / "trace-pruned").exists():
        out({"status": "missing"})
    elif (root / "trace-interventions").exists():
        import base64
        import struct

        assert query["view"] == "tensor" and query["prompt"] == 0
        rows = []
        for pos, val in enumerate([1.0, -2.0]):
            if query["start"] <= pos < query["end"]:
                data = struct.pack("<f", val)
                rows.append(
                    dict(
                        position=pos,
                        shape=[1],
                        sha256=hashlib.sha256(data).hexdigest(),
                        data_base64=base64.b64encode(data).decode(),
                        node="l_out-0",
                    )
                )
        if (root / "trace-corrupt").exists() and rows:
            rows[0]["data_base64"] = "AAAAAA=="
        out(
            dict(
                status="ok",
                data=dict(
                    dtype="f32_le",
                    rows=rows,
                    missing_positions=[],
                    layer=query["layer"],
                    role=query["role"],
                    prompt=0,
                ),
            )
        )
    elif query["view"] == "manifest":
        out({"status": "ok", "data": {"schema_version": 1}})
    elif query["view"] in ("logit_lens", "model_logits"):
        assert query["prompt"] == 0 and query["start"] == 0 and query["end"] == 1
        row = {"position": 0, "top": [{"token_id": 1, "logit": 2.0}]}
        if query["view"] == "logit_lens":
            assert query["layer"] == 0
            row["layer"] = 0
        else:
            assert query["layer"] is None
        out({"status": "ok", "data": {"rows": [row]}})
    elif query["view"] == "diff_input":
        options = prior["result"]["envelope"]["options"]
        spec = {k: options[k] for k in ("positions", "roles", "layers", "top_k", "byte_cap")}
        edited = bool(options.get("interventions"))
        mismatch = root / "trace-token-mismatch"
        token = 12 if mismatch.exists() and mismatch.read_text() == job_id else 11
        top = [
            {"token_id": i, "logit": logit}
            for i, logit in ([(1, 3.0), (2, 1.0), (8, 0.0)] if edited else [(1, 2.0), (2, 1.0), (7, 0.0)])
        ]
        out(
            {
                "status": "ok",
                "data": {
                    "spec": spec,
                    "tokens": [{"position": 0, "token_id": token}],
                    "missing": [],
                    "tensors": [
                        {
                            "layer": 0,
                            "role": "l_out",
                            "position": 0,
                            "shape": [1],
                            "data_base64": "AAAAAA==" if edited else "AACAPw==",
                        }
                    ],
                    "logit_lens": [{"position": 0, "layer": 0, "top": top[: spec["top_k"]]}],
                    "model_logits": [{"position": 0, "top": top[: spec["top_k"]]}],
                },
            }
        )
    elif query["view"] == "routing_input":
        env = prior["result"]["envelope"]
        edited = bool(env["options"].get("interventions"))
        if (query["layer"], query["start"], query["end"]) != (0, 0, 1):
            out({"status": "missing"})
        else:
            out(
                {
                    "status": "ok",
                    "data": {
                        "model_id": env["inputs"][0]["id"],
                        "model_sha256": (
                            "b" if (root / "routing-digest-mismatch").exists() and edited else "a"
                        )
                        * 64,
                        "manifest_sha256": ("c" if edited else "d") * 64,
                        "lanternfish_commit": "5699379af18d6428a6589c996f516c07a91e1a86",
                        "tokens": [{"position": 0, "token_id": 11}],
                        "rows": [
                            {
                                "position": 0,
                                "logits": [1.0, 0.0],
                                "ids": [0],
                                "weights": [1.0],
                                "residual": [0.0 if edited else 1.0],
                                "top_token": 8 if edited else 7,
                            }
                        ],
                        "interventions": (
                            [{"layer": 0, "role": "ffn_out", "position": 0, "expert": 0}] if edited else []
                        ),
                    },
                }
            )
    elif query["end"] is None:
        out({"status": "too_large"})
    else:
        assert query == {"view": "tensor", "prompt": 0, "layer": 0, "role": "l_out", "start": 0, "end": 1}
        out({"status": "ok", "data": {"rows": [{"data_base64": "AACAPw=="}]}})
elif action == "status" and (root / "unreadable-status").exists():
    # A state that this controller does not know.
    print(json.dumps({"state": "paused", "progress": "paused"}))
elif action == "status":
    with (root / f"{job_id}.status-calls").open("a") as calls:
        print(time.time(), file=calls)
    sampling = root / f"{job_id}.sampling"
    staging = root / "slow-staging"
    if staging.exists() and prior and prior["state"] == "queued":
        step = time.time_ns() if staging.read_text() == "advance" else 0
        out(state("queued", f"Copying: step {step}"))
    elif sampling.exists() and prior and prior["state"] == "queued":
        polls = root / f"{job_id}.polls"
        number = int(polls.read_text()) + 1 if polls.exists() else 1
        polls.write_text(str(number))
        if number == 1:
            out(state("missing", "not yet visible"))
        elif number == 2:
            out(state("succeeded", "premature status", result=partial))
        elif number == 3:
            out(
                state(
                    "queued",
                    "Copying: 120 / 360 GB",
                    result=partial,
                    progress_detail={
                        "phase": "copy_input",
                        "unit": "bytes",
                        "completed": 120000000000,
                        "total": 360000000000,
                        "current_file": "model-001.safetensors",
                        "files_completed": 1,
                        "files_total": 3,
                        "input_index": 1,
                        "input_count": 1,
                        "updated_at_ms": int(time.time() * 1000),
                    },
                )
            )
        else:
            (root / f"{job_id}.status-pid").write_text(str(os.getpid()))
            time.sleep(20)
    elif (root / f"{job_id}.forget").exists() or prior is None:
        out(state("missing", "not launched"))
    elif prior["state"] == "running" and (root / "progress-reply.json").exists():
        print((root / "progress-reply.json").read_text())
    elif prior["state"] == "running" and not (root / "hold").exists():
        if (root / "fail-code").exists():
            out(write(state("failed", "failed", error=(root / "fail-code").read_text() + ": no")))
        elif (root / "fail").exists():
            out(write(state("failed", "failed validation", result=partial, error="validation failed")))
        else:
            payload = prior["payload"]
            if (root / "changed-weight-source").exists() and payload.get("kind") == "weight_propose":
                payload["source_sha256"] = "d" * 64
            out(write(state("succeeded", "published", result=payload)))
    else:
        out({k: v for k, v in prior.items() if k != "payload"})
elif action == "cancel":
    if prior is not None and prior["state"] in ("succeeded", "failed"):
        out(prior)
    elif (
        (root / "hf-races-cancel").exists()
        and prior
        and prior.get("payload", {}).get("kind") == "hf_download"
    ):
        out(write(state("succeeded", "published before worker saw cancellation", result=prior["payload"])))
    elif (
        (root / "weight-apply-races-cancel").exists()
        and prior
        and prior.get("payload", {}).get("kind") == "weight_apply"
    ):
        out(write(state("succeeded", "published", result=prior["payload"])))
    elif (
        (root / "qsa-races-cancel").exists() and prior and prior.get("payload", {}).get("kind") == "qsa_train"
    ):
        out(write(state("succeeded", "published", result=prior["payload"])))
    else:
        out(write(state("cancelled", "confirmed cancelled", result=partial)))
else:
    with (root / "launches").open("a") as f:
        print(job_id, "start-configured" if configured else action, host, file=f)
    if prior is not None:
        out({k: v for k, v in prior.items() if k != "payload"})
        sys.exit(0)
    envelope = configured["job"] if configured else json.load(sys.stdin)
    refused = root / "refuse-start"
    if refused.exists() and envelope["kind"] == refused.read_text():
        print(json.dumps({"error": "STRATA inputs are not supported"}))
        sys.exit(2)
    if (root / "lost-launch").exists():
        print("test transport failure", file=sys.stderr)
        sys.exit(1)
    if (root / "failstart").exists():
        (root / "failstart").unlink()
        print("test interrupted launch", file=sys.stderr)
        sys.exit(1)
    result = {"action": action, "host": host, "envelope": envelope}
    if envelope["kind"] == "trace" and (root / "trace-interventions").exists():
        result.update(
            kind="trace",
            schema_version=1,
            model_id=envelope["inputs"][0]["id"],
            model_sha256="a" * 64,
            prompts=[{}],
        )
    if action == "start" and envelope["kind"] == "sensitivity":
        options = envelope["options"]
        result = dict(
            kind="sensitivity",
            schema_version=1,
            qualification="not release-qualified",
            model_id=envelope["inputs"][0]["id"],
            model_sha256=options["model_sha256"],
            revision_sha256="b" * 64
            if (root / "sensitivity-wrong-revision").exists()
            else options.get("revision_sha256", options["model_sha256"]),
            backend=options.get("backend", "cpu"),
            corpus_sha256=options["corpus_sha256"],
            observation_count=options.get("observations", 16),
            observations_sha256="a" * 64,
            executable_sha256="a" * 64,
            manifest_sha256="a" * 64,
            tensors=[dict(name="blk.0.attn_q.weight", layer=0, shape=[2, 2], fisher=0.25)],
            layers=[dict(layer=0, elements=4, fisher=0.25)],
        )
    if action == "start" and envelope["kind"] == "circuit":
        options = envelope["options"]
        result = {
            key: options[key]
            for key in ("model_sha256", "clean_prompt", "corrupt_prompt", "target_id", "contrast_id")
        }
        result.update(
            kind="circuit",
            schema_version=1,
            qualification="not release-qualified",
            backend="cpu",
            model_id=envelope["inputs"][0]["id"],
            clean_tokens=[1],
            corrupt_tokens=[2],
            clean_metric=10,
            corrupt_metric=0,
            sites=[
                dict(layer=0, position=0, role="attn_out", attribution=-4, patched_delta=-5),
                dict(layer=0, position=0, role="l_out", attribution=2, patched_delta=2),
            ],
            top_k=options["top_k"],
            sample_lower=options.get("sample_lower", 0),
            # Two measured pairs give no correlation; claiming one is wrong.
            pearson_r=1 if (root / "circuit-wrong-correlation").exists() else None,
            spearman_rho=None,
            executable_sha256="a" * 64,
            manifest_sha256="a" * 64,
        )
    if envelope["kind"] == "trace" and (root / "crosscoder-trace").exists():
        model = envelope["inputs"][0]
        result.update(
            kind="trace",
            schema_version=1,
            model_id=model["id"],
            model_sha256=("a" if model["path"].endswith("parent.gguf") else "b") * 64,
            executable_sha256="0e4ca38c55a9afa0436eeadd06e89bf295eb201b986dd2f40305f95d3a61e46f",
            prompts=[dict(manifest_sha256=hashlib.sha256(job_id.encode()).hexdigest())],
        )
    if action == "start" and envelope["kind"] == "quantization_damage":
        options = envelope["options"]
        base = dict(output_format="gguf", gguf_type=options["gguf_type"], tensor_types={})
        profile = dict(format="gguf", name="Test damage map", preset=options["gguf_type"], overrides={})
        result = dict(
            kind="quantization_damage",
            schema_version=1,
            qualification="not release-qualified",
            reference_id=envelope["inputs"][0]["id"],
            quantized_id=envelope["inputs"][1]["id"],
            reference_sha256=options["reference_sha256"],
            quantized_sha256=options["quantized_sha256"],
            corpus_sha256="9678f9afdc31b2a9be7fec2045997e2360693ee72b893287c0d539983bff4923",
            backend="cpu",
            executable_sha256="a" * 64,
            manifest_sha256="a" * 64,
            observations=[
                dict(
                    reference_logit=12,
                    quantized_logit=10,
                    measured_drift=2,
                    predicted_recovery_sum=1,
                    w5=dict(model_logits=[]),
                )
            ],
            tensors=[
                dict(
                    name="blk.0.attn_q.weight",
                    layer=0,
                    mean_absolute_damage=1,
                    predicted_recovery=[1],
                    measured_recovery=[2],
                )
            ],
            layers=[],
            recipe_proposal=dict(
                applied=(root / "damage-bad-receipt").exists(),
                reference_sha256=options["reference_sha256"],
                baseline_sha256=options["quantized_sha256"],
                payload_bytes_delta=0,
                options=base,
                uniform_options=base,
                profile=profile,
                uniform_profile=profile,
            ),
        )
        if options.get("objective") == "corpus_nll":
            result.update(
                objective="corpus_nll",
                observations=[],
                corpus=dict(
                    observation_count=222, line_count=16, reference_mean_nll=4.4, predicted_nll_increase=1
                ),
                tensors=[
                    dict(
                        name="blk.0.attn_q.weight",
                        layer=0,
                        mean_absolute_damage=1,
                        predicted_nll_increase=1,
                        measured_recovery=None,
                    )
                ],
            )
    if envelope["kind"] == "behavior_direction" and (root / "direction-result.json").exists():
        result = json.loads((root / "direction-result.json").read_text())
    if envelope["kind"] == "scratch_indexed_hf" and (root / "indexed-result.json").exists():
        (root / "indexed-envelope.json").write_text(json.dumps(envelope))
        result = json.loads((root / "indexed-result.json").read_text())
    if envelope["kind"] == "scratch_export_lora" and (root / "lora-result.json").exists():
        (root / "lora-envelope.json").write_text(json.dumps(envelope))
        result = json.loads((root / "lora-result.json").read_text())
    if envelope["kind"] == "scratch_hgn_checks":
        import base64
        import hmac

        assert list(envelope["options"]) == ["hgn_check_grant"]
        data, sig = envelope["options"]["hgn_check_grant"].split(".")
        payload = base64.urlsafe_b64decode(data + "===")
        assert hmac.compare_digest(
            base64.urlsafe_b64decode(sig + "==="),
            hmac.digest((root / "hgn-key").read_bytes(), b"brewery.hgn-checks.v1\0" + payload, "sha256"),
        )
        claim = json.loads(payload)
        (source,) = envelope["inputs"]
        assert (claim["job_id"], claim["host"], claim["input_id"], claim["path"], claim["kind"]) == (
            job_id,
            host,
            source["id"],
            source["path"],
            source["kind"],
        )
        req = claim["request"]
        feedback = json.loads((root / f"{req['child_producer']}.json").read_text())["result"]["report"]
        # The test driver copies this dispatcher out of the source tree.
        runtime_pin = (root / "hgn-runtime-sha256").read_text().strip()
        failed_control = (root / "hgn-audit-failed-control").exists()
        result = dict(
            schema="brewery.hgn-stored-checks.v1",
            seed=26842,
            runtime="hgn_cpu",
            runtime_sha256=runtime_pin,
            executable_sha256="a" * 64,
            assets_sha256=dict(sidecar="a" * 64, config="a" * 64, tokenizer="a" * 64),
            **{k: req[k] for k in ("parent_sha256", "revision_sha256", "root_sha256")},
            tensors={
                name: dict(
                    leftover=row["leftover_after"],
                    rel_error=row["rel_error"],
                    parent_mean_abs_component=row["parent_mean_abs_component"],
                    control_shifts=[0.06 if failed_control else 0.01] * 5,
                    status="no_component"
                    if row["parent_mean_abs_component"] < 1e-6
                    else "failed"
                    if failed_control or row["rel_error"] > 0.10
                    else "passed",
                    **({"max_expert_leftover": row["leftover_after"]} if len(row["shape"]) == 3 else {}),
                )
                for name, row in feedback["tensors"].items()
            },
            prompts=[
                dict(
                    tokens=4,
                    kl_parent_child=0.015,
                    top1_agrees=True,
                    mean_abs_logit_delta=0.03,
                    max_abs_logit_delta=0.1,
                    parent_top1_logit_delta=-0.07,
                )
            ]
            * 2,
        )
        if (root / "bad-hgn-check").exists():
            result["tensors"].pop(next(iter(result["tensors"])))
    if envelope["kind"] == "scratch_hgn_ablation":
        import base64
        import hmac
        import math

        assert list(envelope["options"]) == ["hgn_edit_grant"]
        data, sig = envelope["options"]["hgn_edit_grant"].split(".")
        payload = base64.urlsafe_b64decode(data + "===")
        assert hmac.compare_digest(
            base64.urlsafe_b64decode(sig + "==="),
            hmac.digest((root / "hgn-key").read_bytes(), b"brewery.hgn-edit.v1\0" + payload, "sha256"),
        )
        claim = json.loads(payload)
        (source,) = envelope["inputs"]
        assert (claim["job_id"], claim["host"], claim["input_id"], claim["path"], claim["kind"]) == (
            job_id,
            host,
            source["id"],
            source["path"],
            source["kind"],
        )
        req = claim["request"]
        if req["producer"]:
            assert (
                req["parent_sha256"]
                == json.loads((root / f"{req['producer']}.json").read_text())["result"]["report"][
                    "revision_sha256"
                ]
            )
        norm = math.sqrt(sum(x * x for x in req["direction"]))
        layer = req["first_layer"]
        tensor = dict(
            store=0,
            variant=0,
            bytes=8,
            shape=[2, 2],
            iterations=1,
            tolerance=0.01,
            parent_mean_abs_component=1.0,
            leftover_before=0.0,
            leftover_after=0.0,
            rel_error=0.1,
            payload_sha256="c" * 64,
        )
        result = dict(
            kind="scratch_hgn_ablation",
            report=dict(
                schema="brewery.hgn-feedback.v1",
                encoder_sha256="e686f78a79315addc20b312235b835108fced8474844832fb50b882a7f7458ff",
                parent_sha256=req["parent_sha256"],
                revision_sha256=hashlib.sha256(job_id.encode()).hexdigest(),
                direction=[x / norm for x in req["direction"]],
                tensors={
                    f"layers.{layer}.linear_attn.out_proj.weight": tensor,
                    f"layers.{layer}.mlp.experts.down_proj.weight": dict(tensor, shape=[1, 2, 2]),
                },
            ),
        )
        if (root / "bad-hgn-receipt").exists():
            result["report"]["parent_sha256"] = "d" * 64
        zero_group = root / "hgn-audit-empty-group"
        if zero_group.exists():
            group = zero_group.read_text()
            for name, row in result["report"]["tensors"].items():
                if ("mlp.experts." in name) == (group == "routed"):
                    row["parent_mean_abs_component"] = 1e-7
        if (root / "hgn-audit-high-error").exists():
            result["report"]["tensors"][f"layers.{layer}.linear_attn.out_proj.weight"]["rel_error"] = 0.101
    if action == "start" and envelope["kind"] == "qsa_train":
        source, train, eval_data = envelope["inputs"]
        source_files = [
            {"path": "config.json", "bytes": 7, "sha256": "a" * 64},
            {"path": "model.safetensors", "bytes": 17, "sha256": "b" * 64},
        ]
        files = [source_files] + [
            [{"path": Path(row["path"]).name, "bytes": 20, "sha256": ch * 64}]
            for row, ch in [(train, "c"), (eval_data, "d")]
        ]
        inputs = [
            dict(row, **hf_manifest(entries), source_host=host)
            for row, entries in zip((source, train, eval_data), files, strict=True)
        ]
        for i in (1, 2):
            inputs[i]["sha256"] = files[i][0]["sha256"]
        if (root / "qsa-record-pin").exists():
            (root / f"{job_id}.qsa-pin").write_text(json.dumps(source.get("qsa_teacher_sha256")))
        base = f"/worker/jobs/{job_id}/work/qsa"
        score = dict(
            capture=None,
            kl=0.05,
            queries=16 * 5,
            capture_queries=0,
            capture_unavailable_reason="No held-out query has more fully observed blocks than the capture budget.",
        )
        metrics = dict(
            envelope["options"],
            status="passed",
            train_loss=0.04,
            heldout_loss=0.05,
            before=score,
            after=score,
            full_attention_layers=list(range(3, 64, 4)),
            budget=2048,
            indexer_update_l2=0.1,
            source_config_sha256="a" * 64,
            train_data_sha256="c" * 64,
            eval_data_sha256="d" * 64,
        )
        result = dict(
            kind="qsa_train",
            host=host,
            verified=True,
            release_qualified=False,
            inputs=inputs,
            teacher={"id": source["id"], "sha256": inputs[0]["bundle_sha256"]},
            metrics=metrics,
            artifact=dict(
                kind="qsa-indexer", path=f"{base}/qsa-indexers.safetensors", sha256="e" * 64, bytes=210000000
            ),
            metrics_file=dict(kind="json", path=f"{base}/metrics.json", sha256="f" * 64, bytes=137),
        )
        if (root / "qsa-wrong-teacher").exists():
            result["teacher"]["sha256"] = "0" * 64
        if (root / "qsa-fake-capture").exists():
            result["metrics"]["after"]["capture"] = 1
        count_fixture = root / "qsa-counts.json"
        if count_fixture.exists():
            queries, capture_queries = json.loads(count_fixture.read_text())
            score.update(queries=queries, capture_queries=capture_queries)
            if capture_queries:
                score["capture"] = 0.5
                del score["capture_unavailable_reason"]
    if action == "start" and envelope["kind"] in ("hf_download", "hf_register"):
        existing = envelope["kind"] == "hf_register"
        assert len(envelope["inputs"]) == int(existing) and "prompt" not in envelope
        options = envelope["options"]
        filename = options.get("filename")
        kind = "hf" if filename is None else "gguf" if filename.endswith(".gguf") else "safetensors"
        files = [
            dict(
                path=filename or "weights.safetensors",
                bytes=17,
                sha256="a" * 64,
                git_oid="b" * 40,
                lfs_sha256="a" * 64,
            )
        ]
        sha = "a" * 64 if filename else hf_manifest(files)["sha256"]
        result = dict(
            kind=envelope["kind"],
            repo_id=options["repo_id"],
            revision=options.get("revision", "main"),
            commit="0123456789abcdef0123456789abcdef01234567",
            verified=True,
            files=files,
            artifact=dict(
                kind=kind,
                path=f"/worker/jobs/{job_id}/work/download" + (f"/{filename}" if filename else ""),
                sha256=sha,
                bytes=17,
            ),
        )
        if filename is not None:
            result["filename"] = filename
        if existing:
            result["library_model_id"] = envelope["inputs"][0]["id"]
            result["artifact"]["path"] = envelope["inputs"][0]["path"]
        fixture = root / "hf-receipt-override.json"
        if fixture.exists():
            overrides = json.loads(fixture.read_text())
            result["artifact"].update(overrides.pop("artifact", {}))
            result.update(overrides)
    if action == "start" and envelope["kind"] == "publish_hf":
        options = envelope["options"]
        filename = "model.gguf" if envelope["inputs"][0]["kind"] == "gguf" else "model.safetensors"
        result = dict(
            kind="publish_hf",
            repo_id=options["repo_id"],
            commit="c" * 40,
            verified=True,
            model_id=envelope["inputs"][0]["id"],
            source_sha256=options["source_sha256"],
            files=[
                dict(path=filename, bytes=10, sha256="a" * 64, git_oid="b" * 40, lfs_sha256="a" * 64),
                dict(path="README.md", bytes=12, sha256="a" * 64, git_oid="c" * 40, lfs_sha256=None),
            ],
            runtime_check=options.get("runtime_check"),
            provenance=options.get("provenance"),
            override_reason=options.get("override_reason"),
            operator=options["operator"],
            release_qualified=False,
        )
    if action == "start" and envelope["kind"].startswith("weight_") and (root / "weight-fixture").exists():
        kind = envelope["kind"]
        result["kind"] = kind
        source_format = envelope["inputs"][0]["kind"]
        if source_format in ("hgn", "safetensors", "hf"):
            result["source_format"] = source_format
        source_sha = "a" * 64
        if source_format == "hf":
            files = [
                {"path": "config.json", "bytes": 3, "sha256": "a" * 64},
                {"path": "model-00001-of-00001.safetensors", "bytes": 12, "sha256": "b" * 64},
                {"path": "model.safetensors.index.json", "bytes": 9, "sha256": "c" * 64},
            ]
            source_manifest = hf_manifest(files)
            source_sha = source_manifest["sha256"]
            result["inputs"] = [dict(envelope["inputs"][0], **source_manifest)]
        if source_format == "safetensors":
            source_manifest = hf_manifest(
                [{"path": Path(envelope["inputs"][0]["path"]).name, "bytes": 18, "sha256": source_sha}]
            )
            source_manifest["sha256"] = source_sha
            result["inputs"] = [dict(envelope["inputs"][0], **source_manifest)]
        options = envelope["options"]
        packed = options.get("packed") is True and (root / "packed-weight-receipts").exists()
        if packed:
            result["packed"] = True
        dtype = "Q8G64" if source_format == "hgn" else ("Q8_0" if (root / "weight-q8").exists() else "Q4_0")
        if (root / "wrong-weight-codec").exists():
            dtype = "Q4_0" if source_format == "hgn" else "Q8G64"
        if kind == "weight_inspect" and options.get("mode") == "inventory":
            result.update(
                source_sha256=source_sha,
                report={
                    "mode": "inventory",
                    "source_sha256": source_sha,
                    "offset": 0,
                    "total": 1,
                    "next_offset": None,
                    "tensors": [{"name": "blk.0.weight", "shape": [8, 8], "dtype": "F32", "elements": 64}],
                },
            )
        if kind == "weight_inspect" and options.get("mode") == "tile":
            result.update(
                source_sha256=source_sha,
                report={
                    "mode": "tile",
                    "source_sha256": source_sha,
                    "tensor": options["tensor"],
                    "origin": options["origin"],
                    "tile_shape": options["shape"],
                    "shape": [8, 8],
                    "dtype": "F32",
                    "values": [[1.0]],
                },
            )
        if kind in ("weight_propose", "weight_tune"):
            edits = options.get("edits", [{}])
            if packed or source_format in ("safetensors", "hf"):
                edits = [dict(edit, dtype=dtype, before=1.0, after=1.5) for edit in edits]
                if not packed:
                    for edit in edits:
                        edit["dtype"] = "F32"
            result.update(
                source_sha256=source_sha,
                report={
                    "proposal": {
                        "schema": "brewery.weight-edit-proposal.v1",
                        "source_sha256": source_sha,
                        "edits": edits,
                    }
                },
                artifact={
                    "kind": "weight-edit-proposal",
                    "path": f"/worker/jobs/{job_id}/work/weight-proposal.json",
                    "sha256": "b" * 64,
                    "bytes": 12,
                },
            )
        if kind == "weight_apply":
            expected = {"source_sha256": source_sha, "proposal_sha256": "b" * 64}
            if packed:
                expected["packed"] = True
            result["proposal_sha256"] = (
                "d" if (root / "wrong-approved-weight-digest").exists() else "b"
            ) * 64
            assert options == expected
            assert envelope["inputs"][1]["kind"] == "weight-edit-proposal"
            verified = not (root / "bad-weight-verify").exists()
            artifact_kind = "gguf" if (root / "wrong-weight-output-kind").exists() else source_format
            suffix = "gguf" if (root / "wrong-weight-output-leaf").exists() else source_format
            if (root / "wrong-weight-source-format").exists():
                result["source_format"] = "gguf"
            output = {"sha256": "c" * 64, "bytes": 18}
            if source_format == "hf":
                revised = [dict(f) for f in files]
                revised[1]["sha256"] = "e" * 64
                if (root / "missing-hf-member").exists():
                    revised.pop(0)  # A plausible, digest-consistent but incomplete checkpoint.
                output = hf_manifest(revised)
                if (root / "wrong-hf-manifest-hash").exists():
                    output["sha256"] = output["bundle_sha256"] = "f" * 64
            result.update(
                verified=verified,
                source_sha256=source_sha,
                report={
                    "schema": "brewery.weight-edit-result.v1",
                    "source_sha256": source_sha,
                    "output_sha256": output["sha256"],
                    "edit_count": 1,
                    "verified": verified,
                },
                artifact=dict(output, kind=artifact_kind, path=f"/worker/jobs/{job_id}/work/edited.{suffix}"),
            )
    if action == "start" and envelope["kind"] == "scratch_neuron_score":
        (root / "score-envelope.json").write_text(json.dumps(envelope))
        opts = dict(envelope["options"])
        opts.pop("taken", None)
        ran_on = opts.pop("device", "cpu")
        result = dict(
            **opts,
            kind=envelope["kind"],
            schema_version=1,
            release_qualified=False,
            device=ran_on,
            precision="float32",
            answers=score_counts,
            report=dict(accepted=0),
            pairs=[],
            scores_sha256="a" * 64,
            runtime=dict(runtime_sha256="", python_sha256="", torch="", transformers=""),
        )
    if action == "start" and envelope["kind"] == "scratch_answer_check":
        (root / "answer-envelope.json").write_text(json.dumps(envelope))
        result = json.loads((root / "answer-outcome.json").read_text())
        result["parent_gguf_sha256"], result["revision_gguf_sha256"] = [
            row["sha256"] for row in envelope["inputs"]
        ]
    if (
        action == "start"
        and envelope["kind"] in {"inspect", "plan", "convert", "verify", "runtime"}
        and (root / "conversion-fixture").exists()
    ):
        kind = envelope["kind"]
        source = ("f" if (root / f"changed-source-{kind}").exists() else "a") * 64
        result.update(kind=kind, source_sha256=source)
        if kind == "runtime":
            gate = envelope["options"]
            ratio = 24.0 if (root / "quality-collapse").exists() else 1.2
            result.update(
                backend="cpu",
                candidate_sha256=gate["candidate_sha256"],
                source_sha256=gate["source_sha256"],
                reference_sha256="c" * 64,
                corpus_sha256="d" * 64,
                executable_sha256="e" * 64,
                llama_cpp_revision="72a780e6a6b5e64aee96379f67765760003d7948",
                ctx=2048,
                chunks=16,
                max_ratio=gate["max_ratio"],
                reference_ppl=6.0,
                scored_tokens=16368,
                candidate_context=4096,
                reference_context=4096,
                candidate_ppl=6.0 * ratio,
                ppl_ratio=ratio,
                passed=ratio <= gate["max_ratio"],
                release_qualified=False,
            )
            result["reference_receipt"] = {
                **{
                    key: result[key]
                    for key in (
                        "ctx",
                        "chunks",
                        "scored_tokens",
                        "corpus_sha256",
                        "llama_cpp_revision",
                        "executable_sha256",
                    )
                },
                "status": "approved",
                "basis": "floating_point_source",
                "ppl": 6.0,
                "max_ppl": 1000.0,
                "sha256": result["reference_sha256"],
            }
        gguf = envelope["options"].get("output_format") == "gguf"
        strata = envelope["options"].get("output_format") == "strata"
        if gguf:
            result.update(
                output_format="gguf", gguf_type=envelope["options"]["gguf_type"], release_qualified=False
            )
            if envelope["options"].get("encoder_family") == "rocmfpx":
                result["backend_receipt"] = {
                    "encoder_family": "rocmfpx",
                    "encoder_revision": envelope["options"]["encoder_revision"],
                    "executable_sha256": (
                        "d" if kind == "plan" and (root / "changed-rocmfpx-tool").exists() else "c"
                    )
                    * 64,
                }
        if recipe := envelope["options"].get("profile_recipe"):
            result["custom_profile"] = {"revision": recipe["revision"], "release_qualified": False}
        if kind in ("inspect", "plan"):
            result["disk_preflight"] = {"fits": not (root / f"no-fit-{kind}").exists()}
        if kind == "convert":
            result["report"] = {"published": True}
            result["artifact"] = {
                "kind": "hgn",
                "bytes": 9,
                "sha256": "b" * 64,
                "path": f"/worker/jobs/{job_id}/work/converted",
            }
            if gguf:
                result["artifact"].update(kind="gguf", path=f"/worker/jobs/{job_id}/work/converted.gguf")
                result["report"]["passed"] = True
                result["file_verification"] = {"status": "passed"}
            if (root / "bad-path").exists():
                result["artifact"]["path"] = "é" + result["artifact"]["path"]
        # An indexed scratch source: the editor attests its tree and architecture.
        source_pin = envelope["inputs"][0].get("indexed_scratch_gguf_source")
        if gguf and source_pin:
            result["inputs"] = [dict(envelope["inputs"][0], sha256=source_pin)]
            if kind == "convert":
                result["artifact"]["sha256"] = hashlib.sha256(source_pin.encode()).hexdigest()
        if kind == "verify":
            result["inputs"] = list(envelope["inputs"])
            result["inputs"][1].update(bytes=9, sha256=result["inputs"][1].get("sha256", "b" * 64))
            if source_pin:
                result["inputs"][0] = dict(envelope["inputs"][0], sha256=source_pin)
                result["inputs"][1]["sha256"] = hashlib.sha256(source_pin.encode()).hexdigest()
            result["file_verification"] = {"status": "passed"}
            result["report"] = {
                "passed": not (root / "bad-verify").exists(),
                "manifest_schema": 2,
                "provenance_attested": True,
                "source_tensors": 1,
                "output_tensors": 1,
                "payload_bytes": 9,
                "errors": {},
            }
        if gguf and source_pin:
            result.setdefault("report", {})["hf_export"] = {
                "architecture": "Qwen4MoeForConditionalGeneration"
            }
        if strata:
            result.pop("report", None)
            result.pop("file_verification", None)
            result.pop("custom_profile", None)
            result.update(output_format="strata", tier="balanced", release_qualified=False)
            if kind in ("inspect", "plan"):
                result["disk_preflight"] = {"fits": not (root / f"no-fit-{kind}").exists()}
                changed = (root / f"changed-writer-{kind}").exists()
                result["writer"] = {"script_sha256": ("e" if changed else "c") * 64}
                if kind == "inspect":
                    result["coverage"] = "inputs_verified"
                    result["writer_receipt"] = {
                        "command": "check",
                        "format": "strata_v1.2",
                        "tier": "balanced",
                        "source": {
                            "repo": "Quat3rnion/Qwen4-35B-A3B-BF16-abliterated",
                            "revision": "ef7fef290f00f6ee7677fd324508a32acf41d4d1",
                            "tree_sha256": "d" * 64,
                            "shards": 33,
                        },
                    }
                else:
                    result["coverage"] = "layout_plan"
                    result["plan"] = {
                        "command": "plan",
                        "format": "strata_v1.2",
                        "tier": "balanced",
                        "predicted_bytes": 22636199936,
                        "sections": [{"id": sid, "bytes": 16384} for sid in range(6)],
                    }
            elif kind == "convert":
                sections = [
                    {"id": sid, "offset": 16384 * (sid + 1), "bytes": 16384, "sha256": "b" * 64}
                    for sid in range(6)
                ]
                result["sections"] = sections
                result["writer"] = {
                    "script_sha256": ("e" if (root / "changed-writer-convert").exists() else "c") * 64,
                    "receipt": {
                        "bytes": 22636199936,
                        "sha256": "b" * 64,
                        "sections": {str(sid): [16384 * (sid + 1), 16384, "b" * 64] for sid in range(6)},
                    },
                }
                result["artifact"] = {
                    "kind": "strata",
                    "bytes": 22636199936,
                    "sha256": "b" * 64,
                    "path": f"/worker/jobs/{job_id}/work/converted.strata",
                }
                if (root / "bad-strata-artifact").exists():
                    result["artifact"]["kind"] = "gguf"
                if (root / "bad-strata-receipt").exists():
                    result["sections"][2]["sha256"] = "d" * 64
                    result["writer"]["receipt"]["sections"]["2"][2] = "d" * 64
                if (root / "bad-strata-path").exists():
                    result["artifact"]["path"] = result["artifact"]["path"].replace(
                        "converted.strata", "converted"
                    )
            if kind != "verify":
                result["inputs"] = [dict(envelope["inputs"][0], bytes=17, sha256=source)]
            else:
                result["inputs"] = list(envelope["inputs"])
                result["inputs"][0] = dict(result["inputs"][0], bytes=17, sha256=source)
                result["inputs"][1].update(bytes=22636199936, sha256="b" * 64)
                sections = [
                    {"id": sid, "offset": 16384 * (sid + 1), "bytes": 16384, "sha256": "b" * 64}
                    for sid in range(6)
                ]
                if (root / "bad-strata-section").exists():
                    sections[2]["sha256"] = "d" * 64
                result.update(
                    coverage="structural_only",
                    whole_file_hashed=True,
                    verified_sections=[0, 1, 2, 3, 4, 5],
                    sha256="b" * 64,
                    sections=sections,
                    runtime_status="unmeasured",
                    provenance_status="not_established",
                )
                if (root / "bad-strata-whole").exists():
                    result["sha256"] = "d" * 64
    if action == "start" and envelope["kind"] == "weight_prepare":
        result = dict(
            kind="weight_prepare",
            basis="operator_local",
            bundle_sha256="b" * 64,
            index_sha256="c" * 64,
            index_bytes=64,
            bytes=112000000000,
            members=33,
            completed_at_ms=1,
        )
    if action == "start":
        if (root / "blocking_start").exists():
            write(state("queued", "resolving inputs"))
            time.sleep(20)
        running = write(state("running", "worker progress", result=partial, payload=result))
        if configured:
            settings = configured["settings"]
            running = dict(
                running,
                settings={
                    "revision": settings["revision"],
                    "digest": settings["digest"],
                    "effective": {"worker_build": worker_build()},
                },
            )
        out(running)
    elif action in ("transfer", "preview_transfer"):
        if (root / "sample_launch").exists() or (root / "slow-staging").exists():
            (root / f"{job_id}.sampling").write_text(str(os.getpid()))
            write(state("queued", "resolving inputs"))
            for _ in range(3000):
                if (root / f"{job_id}.release").exists():
                    break
                time.sleep(0.01)
        result["inputs"] = [
            dict(item, source_host=item["host"], host=host, path=f"/verified/job-cache/{job_id}/{i}", bytes=7)
            for i, item in enumerate(envelope["inputs"])
        ]
        result["missing_bytes"] = len(result["inputs"]) * 7
        result["available_bytes"] = 4096
        out(write(state("succeeded", "staging complete", result=result)))
    elif action == "cleanup":
        result["removed"] = []
        out(write(state("succeeded", "cache cleaned", result=result)))
    else:
        raise ValueError(action)
