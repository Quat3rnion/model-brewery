//! End-to-end controller tests for exporting scratch revisions and Rogue rotation
//! lists as standalone PEFT SafeTensors and GGUF LoRA adapters, plus operator
//! Library registration and protocol 10 enforcement.
use super::*;
use sha2::{Digest, Sha256};

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn ended(job: &Value) -> bool {
    matches!(
        job["state"].as_str(),
        Some("succeeded" | "failed" | "cancelled")
    )
}

fn standalone_fixture(t: &Fixture) -> (std::path::PathBuf, String) {
    let dir = t.path("lora-fixtures");
    fs::create_dir(&dir).unwrap();
    let path = dir.join("base.safetensors");
    fs::write(dir.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();

    let vals: Vec<f32> = (0..96).map(|i| ((i as f32) - 48.0) * 0.125).collect();
    let payload = bf16_bytes(&vals);
    let header = json!({
        "__metadata__": {"format": "pt"},
        "model.layers.0.mlp.down_proj.weight": {
            "dtype": "BF16",
            "shape": [8, 12],
            "data_offsets": [0, payload.len()]
        }
    })
    .to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&payload);
    let sha = format!("{:x}", Sha256::digest(&bytes));
    fs::write(&path, &bytes).unwrap();

    let config = t.path("lora-worker.json");
    fs::write(
        &config,
        json!({"source_roots":[dir],"disk_reserve_bytes":0}).to_string(),
    )
    .unwrap();
    fs::write(
        t.path("dispatch.json"),
        json!({"hosts":{"existing":{"local":true,"config":config,
          "capabilities":{"benchmark":true,"trace":true,"sensitivity":true}}}})
        .to_string(),
    )
    .unwrap();
    let _ = fs::remove_file(t.path("catalog.json"));
    for (name, script) in [
        ("editor-DISPATCH", "#!/bin/sh\nexit 1\n"),
        ("editor-WORKER", "#!/bin/sh\nexit 1\n"),
        ("editor-ENGINE", "#!/bin/sh\nexit 1\n"),
        (
            "editor-HELPER",
            r#"#!/bin/sh
test "$1" = --capabilities || exit 1
printf '%s\n' '{"schema":"brewery.weight-runtime.v1","jobs":["weight_inspect","weight_propose","weight_apply"],"formats":["gguf","hf","safetensors"],"visual":true,"packed":false}'
"#,
        ),
    ] {
        let file = t.path(name);
        fs::write(&file, script).unwrap();
        fs::set_permissions(file, fs::Permissions::from_mode(0o700)).unwrap();
    }
    (path, sha)
}

#[test]
fn standalone_rogue_scratch_and_rotation_list_export_lora_and_register_in_library() {
    let mut t = Fixture::new();
    let (base_path, base_sha) = standalone_fixture(&t);
    t.launch_with(&[
        ("BREWERY_LOCAL_EDIT_DISPATCH", t.path("editor-DISPATCH")),
        ("BREWERY_LOCAL_EDIT_WORKER", t.path("editor-WORKER")),
        ("BREWERY_LOCAL_EDIT_ENGINE", t.path("editor-ENGINE")),
        ("BREWERY_LOCAL_EDIT_HELPER", t.path("editor-HELPER")),
    ]);

    // Enable local SafeTensors editor on `existing`.
    let (status, adm_body) = t.request(
        "POST",
        "/api/admin/actions",
        Some(json!({
            "action": "set_weight_editor",
            "worker": "existing",
            "revision": 0,
            "enabled": true
        })),
        "",
    );
    assert_eq!(status, 200, "{adm_body}");

    // 1. Register standalone SafeTensors model.
    let (status, model_body) = t.request(
        "POST",
        "/api/models",
        Some(json!({
            "name": "tiny-llama",
            "host": "existing",
            "path": base_path,
            "kind": "safetensors"
        })),
        "",
    );
    assert_eq!(status, 201, "{model_body}");
    let model: Value = serde_json::from_str(&model_body).unwrap();
    let model_id = model["id"].as_str().unwrap();

    // 2. Import Rogue rotation list.
    let list_payload = json!([["r", 0, [1, 5], 90], ["r", 0, [3, 9], 90]]);
    let (status, list_body) = t.request(
        "POST",
        "/api/rotation-lists?name=rogue-test",
        Some(list_payload),
        "",
    );
    assert_eq!(status, 201, "{list_body}");
    let list: Value = serde_json::from_str(&list_body).unwrap();
    let list_id = list["id"].as_str().unwrap();
    let list_sha = list["sha256"].as_str().unwrap();

    // 3. Apply rotate_neurons to create a scratch revision.
    let (status, rev_body) = t.request(
        "POST",
        &format!("/api/scratch/{model_id}/rotate_neurons"),
        Some(json!({
            "sha256": base_sha,
            "rotation_list_id": list_id,
            "rotation_list_sha256": list_sha
        })),
        "",
    );
    assert_eq!(status, 201, "{rev_body}");
    let rev: Value = serde_json::from_str(&rev_body).unwrap();
    let rev_id = rev["id"].as_str().unwrap();
    let rev_sha = rev["sha256"].as_str().unwrap();

    // 4. Export LoRA (both PEFT and GGUF) from the scratch revision with idempotency key.
    let export_req = json!({
        "sha256": rev_sha,
        "format": "both",
        "baseline": "root",
        "max_rank": 16,
        "dtype": "f32",
        "exact_only": true
    });
    let (status, exp_body) = t.request(
        "POST",
        &format!("/api/scratch/{rev_id}/lora"),
        Some(export_req.clone()),
        "Idempotency-Key: lora-1\r\n",
    );
    assert_eq!(status, 201, "{exp_body}");
    let exp: Value = serde_json::from_str(&exp_body).unwrap();
    let exp_id = exp["id"].as_str().unwrap();
    assert_eq!(exp["qualification"], "not release-qualified");
    assert_eq!(exp["source_kind"], "scratch_standalone");
    assert_eq!(exp["report"]["all_exact"], true);
    assert_eq!(exp["report"]["max_rank_used"], 4);
    assert_eq!(exp["report"]["architecture"], "llama");
    assert_eq!(exp["report"]["peft_dir"], "peft");
    assert_eq!(exp["report"]["gguf_file"], "adapter.gguf");
    let manifest_sha = exp["report"]["manifest_sha256"].as_str().unwrap();

    // Idempotency replay returns the same ID.
    let (status, replay_body) = t.request(
        "POST",
        &format!("/api/scratch/{rev_id}/lora"),
        Some(export_req),
        "Idempotency-Key: lora-1\r\n",
    );
    assert_eq!(status, 200, "{replay_body}");
    let replay: Value = serde_json::from_str(&replay_body).unwrap();
    assert_eq!(replay["id"], exp_id);

    // List and get endpoints return the export.
    let (status, list_exp) = t.request("GET", &format!("/api/scratch/{rev_id}/lora"), None, "");
    assert_eq!(status, 200, "{list_exp}");
    let list_exp: Value = serde_json::from_str(&list_exp).unwrap();
    assert_eq!(list_exp["lora_exports"].as_array().unwrap().len(), 1);

    let (status, one_exp) = t.request("GET", &format!("/api/lora-exports/{exp_id}"), None, "");
    assert_eq!(status, 200, "{one_exp}");
    let one_exp: Value = serde_json::from_str(&one_exp).unwrap();
    assert_eq!(one_exp["id"], exp_id);

    // 5. Direct Rogue rotation-list LoRA export without creating a scratch copy.
    let (status, direct_body) = t.request(
        "POST",
        &format!("/api/rotation-lists/{list_id}/lora"),
        Some(json!({
            "rotation_list_sha256": list_sha,
            "base_model_id": model_id,
            "base_sha256": base_sha,
            "format": "both",
            "dtype": "f32",
            "exact_only": true
        })),
        "",
    );
    assert_eq!(status, 201, "{direct_body}");
    let direct: Value = serde_json::from_str(&direct_body).unwrap();
    assert_eq!(direct["source_kind"], "rotation_list_standalone");
    assert_eq!(direct["report"]["all_exact"], true);
    assert_eq!(direct["report"]["max_rank_used"], 4);

    // 6. Operator registers exported PEFT & GGUF LoRAs in the Library.
    let (status, bad_reg) = t.request(
        "POST",
        &format!("/api/admin/lora-exports/{exp_id}/register"),
        Some(json!({"manifest_sha256": "0".repeat(64)})),
        "",
    );
    assert_eq!(status, 409, "{bad_reg}");

    let (status, reg_body) = t.request(
        "POST",
        &format!("/api/admin/lora-exports/{exp_id}/register"),
        Some(json!({
            "manifest_sha256": manifest_sha,
            "name": "rogue-tiny-llama"
        })),
        "",
    );
    assert_eq!(status, 200, "{reg_body}");
    let reg: Value = serde_json::from_str(&reg_body).unwrap();
    let registered = reg["models"].as_array().unwrap();
    assert_eq!(registered.len(), 2);
    let kinds: Vec<&str> = registered
        .iter()
        .map(|m| m["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, vec!["lora", "lora-gguf"]);
    assert!(reg["lora_export"]["library_model_ids"]["peft"].is_string());
    assert!(reg["lora_export"]["library_model_ids"]["gguf"].is_string());

    // 7. Automation Flow export_lora step targeting the Rogue scratch revision.
    let (status, flow_body) = t.request(
        "POST",
        "/api/flows",
        Some(json!({
            "name": "rogue-lora-flow",
            "steps": [{
                "step_id": "export_lora",
                "kind": "export_lora",
                "depends_on": [],
                "config": {
                    "source": { "scratch_id": rev_id },
                    "format": "both",
                    "max_rank": 16,
                    "dtype": "f32",
                    "exact_only": true
                }
            }]
        })),
        "Idempotency-Key: flow-lora-1\r\n",
    );
    assert_eq!(status, 201, "{flow_body}");
    let created_flow: Value = serde_json::from_str(&flow_body).unwrap();
    let flow_id = created_flow["id"].as_str().unwrap();
    let flow_done = {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let (st, body) = t.request("GET", &format!("/api/flows/{flow_id}"), None, "");
            assert_eq!(st, 200, "{body}");
            let cur: Value = serde_json::from_str(&body).unwrap();
            if matches!(
                cur["status"].as_str(),
                Some("succeeded" | "failed" | "cancelled")
            ) {
                break cur;
            }
            assert!(Instant::now() < deadline, "flow did not finish: {cur}");
            sleep(Duration::from_millis(30));
        }
    };
    assert_eq!(flow_done["status"], "succeeded", "{flow_done}");
    assert!(flow_done["steps"][0]["outputs"]["lora_export_id"].is_string());
    assert_eq!(flow_done["steps"][0]["outputs"]["all_exact"], true);
    assert_eq!(flow_done["steps"][0]["outputs"]["max_rank_used"], 4);
    assert_eq!(
        flow_done["child_state"]["export_lora"]["kind"],
        "lora_export"
    );
}

#[test]
fn remote_editor_lora_export_requires_protocol_10_and_persists_verified_receipt() {
    let mut app = Fixture::new();
    app.launch();
    let model_id = app.register("beta", "hf", "/models/root");
    app.stop();

    let generation = "d1a19b51-ea33-4ae9-91fa-ce91f0677e8f";
    let lane = app.path(&format!("state/remote-edit/{generation}/dispatch.json"));
    fs::create_dir_all(lane.parent().unwrap()).unwrap();
    fs::write(lane, "{}").unwrap();
    let transport = json!({"alias":"beta","config":null});
    let binding = format!("{:x}", Sha256::digest(transport.to_string().as_bytes()));
    rusqlite::Connection::open(app.path("state/admin.db"))
        .unwrap()
        .execute(
            "INSERT INTO infra_host_policy(worker,body) VALUES ('beta',?1)",
            [json!({
                "revision": 1,
                "paused": false,
                "disabled_jobs": [],
                "weight_editor": true,
                "remote_editor": {
                    "generation": generation,
                    "directory": "/models",
                    "binding": binding
                }
            })
            .to_string()],
        )
        .unwrap();
    app.launch();

    let list_body = json!([["r", 0, [0, 1], 90]]);
    let (status, list_raw) =
        app.request("POST", "/api/rotation-lists?name=q4", Some(list_body), "");
    assert_eq!(status, 201, "{list_raw}");
    let list: Value = serde_json::from_str(&list_raw).unwrap();
    let list_id = list["id"].as_str().unwrap();
    let list_sha = list["sha256"].as_str().unwrap();
    let base_sha = "a".repeat(64);

    // Protocol 9 worker must be refused before launch.
    fs::write(app.path("protocol"), "9").unwrap();
    let job_old = app.json(
        "POST",
        &format!("/api/rotation-lists/{list_id}/lora"),
        Some(json!({
            "rotation_list_sha256": list_sha,
            "base_model_id": model_id,
            "base_sha256": base_sha,
            "format": "peft"
        })),
        202,
    );
    let old_id = job_old["id"].as_str().unwrap();
    let failed = app.await_job(old_id, ended);
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("worker_update_required"),
        "{failed}"
    );

    // Protocol 10 worker succeeds and persists the verified LoRA export.
    fs::write(app.path("protocol"), "10").unwrap();
    let fake_sha = "b".repeat(64);
    let report = json!({
        "schema": "brewery.lora-export.v1",
        "qualification": "not release-qualified",
        "base_sha256": base_sha,
        "revision_sha256": base_sha,
        "options": {
            "format": "peft",
            "baseline": "root",
            "max_rank": 64,
            "dtype": "bf16",
            "energy_threshold": 1.0,
            "non_matrix_policy": "error",
            "exact_only": false,
            "seed": 0
        },
        "architecture": "qwen4exp",
        "peft_dir": "peft",
        "files": [
            {"path": "peft/adapter_config.json", "sha256": fake_sha, "bytes": 128},
            {"path": "peft/adapter_model.safetensors", "sha256": fake_sha, "bytes": 1024},
            {"path": "brewery_lora_manifest.json", "sha256": fake_sha, "bytes": 512}
        ],
        "tensors": [{
            "name": "model.language_model.layers.0.mlp.experts.down_proj",
            "shape": [4, 16, 16],
            "source_dtype": "BF16",
            "is_moe_3d": true,
            "method": "exact_rotation",
            "rank": 2,
            "exact": true,
            "delta_frobenius": 1.5,
            "frobenius_error": 0.0,
            "relative_frobenius_error": 0.0,
            "max_abs_error": 0.0,
            "energy_retained": 1.0,
            "gguf_name": "blk.0.ffn_down_exps.weight"
        }],
        "skipped": [],
        "max_rank_used": 2,
        "all_exact": true,
        "worst_relative_frobenius_error": 0.0,
        "worst_max_abs_error": 0.0,
        "total_parameters": 256,
        "manifest_sha256": fake_sha
    });
    fs::write(
        app.path("lora-result.json"),
        json!({
            "kind": "scratch_export_lora",
            "work_dir": "/worker/lora-exports/job1",
            "report": report
        })
        .to_string(),
    )
    .unwrap();

    let job_ok = app.json(
        "POST",
        &format!("/api/rotation-lists/{list_id}/lora"),
        Some(json!({
            "rotation_list_sha256": list_sha,
            "base_model_id": model_id,
            "base_sha256": base_sha,
            "format": "peft"
        })),
        202,
    );
    let ok_id = job_ok["id"].as_str().unwrap();
    let done = app.await_job(ok_id, ended);
    assert_eq!(done["state"], "succeeded", "{done}");
    assert_eq!(done["result"]["export_id"], ok_id);
    assert_eq!(done["result"]["all_exact"], true);

    let stored = app.json("GET", &format!("/api/lora-exports/{ok_id}"), None, 200);
    assert_eq!(stored["source_kind"], "rotation_list_indexed_hf");
    assert_eq!(stored["job_id"], ok_id);
    assert_eq!(stored["report"]["tensors"][0]["is_moe_3d"], true);

    // Operator can register the remote-editor LoRA export in the Library.
    let reg = app.json(
        "POST",
        &format!("/api/admin/lora-exports/{ok_id}/register"),
        Some(json!({"manifest_sha256": fake_sha, "name": "qwen4-rogue-lora"})),
        200,
    );
    assert_eq!(reg["models"][0]["kind"], "lora");
    assert_eq!(reg["models"][0]["host"], "beta");
    assert_eq!(reg["models"][0]["path"], "/worker/lora-exports/job1/peft");
}
