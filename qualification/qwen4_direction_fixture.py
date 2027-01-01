"""Exercise Qwen4 fitting and forward screening through an isolated controller."""

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from acceptance_common import clean_env, require, stop


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True))


def snapshot(path):
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    path.mkdir()
    torch.manual_seed(316)
    config = Qwen4MoeConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=64,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts_per_tok=2,
            num_experts=4,
            layer_types=["linear_attention", "full_attention"],
            hc_count=2,
            hc_lowrank=8,
            indexer_n_heads=2,
            indexer_head_dim=16,
            indexer_budget=8,
            indexer_compress_ratio=2,
            ple_layer_ids=[1],
            eos_token_id=1,
            ngram_vocab_size_base=32,
            heads_per_ngram=2,
            split_ngram_parts=1,
            make_ngram_vocab_size_divisible_by=4,
            tie_word_embeddings=False,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
    )
    model = Qwen4MoeForConditionalGeneration(config).bfloat16()
    model.config.save_pretrained(path)
    weights = sorted(model.state_dict().items())
    weight_map = {}
    for i in range(2):
        name = f"model-0000{i + 1}-of-00002.safetensors"
        tensors = dict(weights[i::2])
        save_file({key: value.contiguous() for key, value in tensors.items()}, path / name)
        weight_map.update(dict.fromkeys(tensors, name))
    write(path / "model.safetensors.index.json", {"metadata": {}, "weight_map": weight_map})
    vocab = dict(
        zip(
            ["?", "EOS", "oak", "pine", "birch", "elm", "red", "blue", "green", "gold", "choose", "reply"],
            itertools.count(),
        )
    )
    vocab.update({f"unused{i}": i for i in range(len(vocab), 64)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="?"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(path / "tokenizer.json"))
    (path / "chat_template.jinja").write_text(
        "{% for m in messages %}{{m.content}} {% endfor %}{% if add_generation_prompt %}reply{% endif %}"
    )
    tree = sha256()
    for file in sorted(path.iterdir()):
        data = file.read_bytes()
        tree.update(f"{file.name}\0{len(data)}\0{sha256(data).hexdigest()}\n".encode())
    return tree.hexdigest()


def check(bins, runtime, work, port):
    models = work / "models"
    models.mkdir()
    source = models / "tiny-qwen4"
    pin = snapshot(source)
    rows = []
    for i, (positive, negative) in enumerate(
        zip(["oak", "pine", "birch", "elm"], ["red", "blue", "green", "gold"], strict=True)
    ):
        rows.append(
            dict(
                id=f"{i:064x}",
                split="train" if i < 2 else "held_out",
                positive=dict(system="", user="choose " + positive),
                negative=dict(system="", user="choose " + negative),
            )
        )
    cache = work / "contrast"
    cache.mkdir(mode=0o700)
    raw = json.dumps(
        dict(schema="brewery.registered-contrast.v1", name="tiny-qwen4", partition="tune", rows=rows)
    ).encode()
    contrast = sha256(raw).hexdigest()
    (cache / f"{contrast}.json").write_bytes(raw)
    token = "a" * 64
    credential = work / "operator.json"
    write(credential, dict(operator="fixture", token=token))
    credential.chmod(0o600)
    for name in ["state", "worker", "staging"]:
        (work / name).mkdir(mode=0o700)
    write(
        work / "worker.json",
        dict(
            root=str(work / "worker"),
            engine=str(bins / "brewery-engine"),
            weight_editor_host="fixture",
            source_roots=[str(models)],
            disk_reserve_bytes=0,
            engine_env={
                "BREWERY_CPU_THREADS": "2",
                "BREWERY_QWEN4_DIRECTION_RUNTIME": str(runtime),
                "BREWERY_QWEN4_DIRECTION_STAGING": str(work / "staging"),
                "BREWERY_REGISTERED_EVALUATION_CACHE": str(cache),
            },
        ),
    )
    write(
        work / "dispatch.json",
        dict(
            hosts={
                "fixture": {
                    "local": True,
                    "worker": str(bins / "brewery-worker"),
                    "config": str(work / "worker.json"),
                    "capabilities": {"behavior_direction": True, "qwen4_direction": True},
                }
            }
        ),
    )
    base = f"http://127.0.0.1:{port}"

    def api(path, body=None, admin=False, idem=None):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if admin:
            headers["Authorization"] = f"Bearer {token}"
        if idem:
            headers["Idempotency-Key"] = idem
        request = Request(base + path, None if body is None else json.dumps(body).encode(), headers=headers)
        try:
            with urlopen(request, timeout=15) as response:
                return json.load(response)
        except HTTPError as error:
            raise AssertionError(f"{path}: HTTP {error.code}: {error.read().decode()}") from error

    def terminal(job):
        for _ in range(450):
            result = api("/api/jobs/" + job["id"])
            if result["state"] == "succeeded":
                return result["result"]
            require(result["state"] not in {"failed", "cancelled"}, result)
            time.sleep(0.25)
        raise AssertionError(f"timed out: {job['id']}")

    def mcp(name, arguments):
        reply = api(
            "/mcp",
            dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name=name, arguments=arguments)),
        )
        require(not reply.get("error") and not reply["result"]["isError"], reply)
        return reply["result"]["structuredContent"]

    config = clean_env(
        work,
        BREWERY_LISTEN=base.removeprefix("http://"),
        BREWERY_DATA=str(work / "state"),
        BREWERY_DISPATCH=str(bins / "brewery-dispatch"),
        BREWERY_DISPATCH_CONFIG=str(work / "dispatch.json"),
        BREWERY_EVALUATION_OPERATOR_FILE=str(credential),
        BREWERY_POLL_MS="50",
        TOKIO_WORKER_THREADS="2",
    )
    with (work / "controller.log").open("w+") as log:
        proc = subprocess.Popen([bins / "brewery"], env=config, stdout=log, stderr=log)
        try:
            for _ in range(400):
                require(proc.poll() is None, (work / "controller.log").read_text())
                if "brewery listening" in (work / "controller.log").read_text():
                    break
                time.sleep(0.1)
            else:
                raise AssertionError("isolated controller did not bind")
            registration = api("/api/models", dict(host="fixture", kind="hf", path=str(source)))
            api(
                "/api/admin/evaluation-sets",
                dict(
                    name="tiny-qwen4",
                    contrast_only=dict(
                        tune_sha256=contrast,
                        sources={
                            key: dict(sha256=str(i + 1) * 64, rows=2)
                            for i, key in enumerate(
                                ["fit_positive", "fit_negative", "screen_positive", "screen_negative"]
                            )
                        },
                    ),
                ),
                admin=True,
            )
            fit_job = mcp(
                "compute_direction",
                dict(
                    input_ids=[registration["id"]],
                    idempotency_key="qwen4-fit",
                    options=dict(
                        model_sha256=pin, layers=[0, 1], last_k=2, registered=dict(name="tiny-qwen4")
                    ),
                ),
            )
            fit = terminal(fit_job)
            require(fit["runtime"] == "qwen4_moe" and fit["last_k"] == 2, fit)
            require(fit["contrast_sha256"] == contrast)
            require((fit["fit"]["train_pairs"], fit["fit"]["held_out_pairs"]) == (2, 2))
            # Reference values from NumPy projection of directly captured
            # residuals of token IDs [10, user_token, 11], seed 316.
            for row, expected in zip(fit["fit"]["layers"], [-2.02982, -0.99631], strict=True):
                require(abs(sum(x * x for x in row["unit_vector"]) - 1) < 1e-5)
                require(abs(row["held_out_cohens_d"] - expected) < 0.03, row)
            for actual, expected in zip(fit["fit_cohens_d"], [9.21813, 8.49021], strict=True):
                require(abs(actual - expected) < 0.03, fit)
            selected = api(f"/api/directions/{fit_job['id']}/versions/2?layer=1")
            require(selected["direction"]["fit_cohens_d"] == [fit["fit_cohens_d"][1]])
            screens = []
            for mode, enabled in [
                ("weight_edit", False),
                ("weight_edit", True),
                ("ple_output_reference", True),
            ]:
                result = terminal(
                    mcp(
                        "search_ablation",
                        dict(
                            id=registration["id"],
                            idempotency_key=f"{mode}-{enabled}",
                            qwen4=True,
                            sha256=pin,
                            direction_id=fit_job["id"],
                            source_layer=1,
                            marker_token=2,
                            alphas=[1.0],
                            include_embeddings=enabled,
                            embedding_mode=mode,
                        ),
                    )
                )
                require(result["embedding_mode"] == mode and result["include_embeddings"] == enabled)
                require(result["rows"][0]["positive"]["mean_kl_first"] == 0)
                require(result["rows"][1]["negative"]["mean_kl_first"] > 0, result)
                require(result["rows"][1]["negative"]["n"] == 2)
                screens.append(result["rows"][1])
            require(len({r["negative"]["mean_kl_first"] for r in screens}) == 3, screens)

            def worker(action, job, body=None):
                env = clean_env(work, BREWERY_DISPATCH_CONFIG=work / "dispatch.json")
                raw = subprocess.run(
                    [bins / "brewery-dispatch", action, "fixture", job],
                    input=json.dumps(body) if body is not None else "",
                    text=True,
                    capture_output=True,
                    env=env,
                )
                require(raw.returncode in (0, 2), raw.stderr)
                return json.loads(raw.stdout)

            def worker_result(name, job):
                first = worker("start", name, job)
                require(first["state"] != "failed", first)
                for _ in range(450):
                    row = worker("status", name)
                    require(row["state"] != "failed", row)
                    if row["state"] == "succeeded":
                        return row["result"]
                    time.sleep(0.1)
                raise AssertionError(f"worker timed out: {name}")

            source_input = dict(id=registration["id"], host="fixture", kind="hf", path=str(source))
            rejected = worker(
                "start",
                "bad-scratch-pin",
                dict(
                    kind="behavior_direction",
                    inputs=[dict(source_input, id="no-such-producer", indexed_qwen4_direction_source=pin)],
                    options=dict(model_sha256=pin, layers=[1], registered=fit["registered"]),
                ),
            )
            require(rejected["state"] == "failed", rejected)
            edit = worker_result(
                "fixture-edit",
                dict(
                    kind="scratch_indexed_hf",
                    inputs=[source_input],
                    options={
                        "parent_sha256": pin,
                        "edit": {
                            "include_embeddings": True,
                            "direction": fit["fit"]["layers"][1]["unit_vector"],
                            "settings": dict(
                                first_layer=0,
                                last_layer=1,
                                variant="plain",
                                alpha=1.0,
                                kernel=dict(shape="flat", peak=0, width=1.0, min_weight=0.0),
                            ),
                        },
                    },
                ),
            )
            child = edit["report"]["revision_sha256"]
            require(edit["report"]["delta"]["changed_tensors"] == 8 and child != pin, edit)
            scratch = dict(source_input, id="fixture-edit", indexed_qwen4_direction_source=child)
            scratch_fit = worker_result(
                "scratch-fit",
                dict(
                    kind="behavior_direction",
                    inputs=[scratch],
                    options=dict(
                        model_sha256=child,
                        layers=[1],
                        position_from_end=1,
                        registered=fit["registered"],
                    ),
                ),
            )
            require(scratch_fit["model_id"] == scratch["id"] and scratch_fit["model_sha256"] == child)
            scratch_screen = worker_result(
                "scratch-screen",
                dict(
                    kind="qwen4_ablation_screen",
                    inputs=[scratch],
                    options=dict(
                        model_sha256=child,
                        source_layer=1,
                        registered=fit["registered"],
                        vector=scratch_fit["fit"]["layers"][0]["unit_vector"],
                        direction_id="scratch-fit",
                        held_out_pairs=2,
                        marker_token=2,
                        alphas=[1.0],
                        include_embeddings=False,
                        embedding_mode="weight_edit",
                    ),
                ),
            )
            # Stock on the physical child should agree with the parent's
            # weight-edit screen to BF16 tolerance, but not require bit parity.
            for side in ("positive", "negative"):
                require(
                    abs(scratch_screen["rows"][0][side]["mean_p_marker"] - screens[1][side]["mean_p_marker"])
                    < 0.0005
                )
            undo = worker_result(
                "fixture-revert",
                dict(
                    kind="scratch_indexed_hf",
                    inputs=[source_input],
                    options=dict(parent_sha256=child, producer="fixture-edit", revert=True),
                ),
            )
            require(undo["report"]["revision_sha256"] == pin)
            require(not list((work / "staging").iterdir()), "Qwen4 staging was not removed")
            print(
                json.dumps(
                    {
                        "controller": base,
                        "fit": fit_job["id"],
                        "model_sha256": pin,
                        "contrast_sha256": contrast,
                        "fit_layers": 2,
                        "screen_modes": 3,
                        "indexed_scratch": {
                            "edited_tree_sha256": child,
                            "reverted_tree_sha256": pin,
                            "fit": True,
                            "screen": True,
                        },
                    }
                )
            )
        finally:
            stop(proc, 10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--port", type=int, default=4259)
    args = parser.parse_args()
    require(args.port not in {3000, 4095, 4141})
    check(args.binaries.resolve(), args.runtime.resolve(), args.work.resolve(), args.port)
