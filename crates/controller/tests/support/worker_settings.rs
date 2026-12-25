use super::*;

/// `beta` is a static SSH worker with weight reading.
fn fixture() -> Fixture {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true},
            "beta":{"ssh":"beta","capabilities":{"inspect":true,"weight_inspect":true,
                "weight_propose":true,"weight_safetensors":true,"weight_visual":true}}
        }})
        .to_string(),
    )
    .unwrap();
    fs::write(app.path("protocol"), "3").unwrap();
    app.launch();
    app
}

fn lane(app: &Fixture, host: &str) -> Value {
    let state = app.json("GET", "/api/admin/state", None, 200);
    let host = state["hosts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == host)
        .unwrap();
    assert!(host.get("excluded_reason").is_none(), "{host}");
    host["lanes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == "worker")
        .unwrap()
        .clone()
}

fn field(lane: &Value, name: &str) -> Value {
    lane["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"] == name)
        .unwrap_or_else(|| panic!("no field {name}"))
        .clone()
}

fn action(app: &Fixture, action: &str, revision: u64, overrides: Value, status: u16) -> Value {
    let mut body = json!({"action":action,"worker":"beta","lane":"worker","revision":revision});
    if !overrides.is_null() {
        body["overrides"] = overrides;
    }
    app.json("POST", "/api/admin/actions", Some(body), status)
}

fn save(app: &Fixture, revision: u64, overrides: Value) {
    action(app, "set_worker_settings", revision, overrides, 200);
}

#[test]
fn settings_are_saved_verified_and_kept_over_a_failed_check_and_a_restart() {
    let mut app = fixture();
    let before = lane(&app, "beta");
    assert_eq!(before["status"], "unchecked");
    assert_eq!(before["revision"], 0);
    assert_eq!(field(&before, "root")["editable"], false);
    assert_eq!(field(&before, "directories")["editable"], false);

    save(&app, 0, json!({"cpu_threads":12}));
    let saved = lane(&app, "beta");
    assert_eq!(saved["status"], "verified", "{saved}");
    assert_eq!(saved["revision"], 1);
    assert_eq!(saved["requested"], json!({"cpu_threads":12}));
    assert_eq!(saved["verified"]["revision"], 1);
    assert_eq!(saved["build"], "test-build");
    assert_eq!(field(&saved, "cpu_threads")["max"], 32);
    assert_eq!(field(&saved, "formats.hgn")["editable"], false);

    let stale = action(&app, "set_worker_settings", 0, json!({}), 409);
    assert_eq!(stale["code"], "revision_conflict");
    for (overrides, name) in [
        (json!({"cpu_threads":65}), "cpu_threads"),
        (json!({"directories":["/models"]}), "directories"),
    ] {
        let refused = action(&app, "set_worker_settings", 1, overrides, 422);
        assert_eq!(refused["code"], "invalid_setting");
        assert_eq!(refused["field"], name);
    }

    app.touch("probe-fail");
    save(&app, 1, json!({"cpu_threads":8}));
    let failed = lane(&app, "beta");
    assert_eq!(failed["status"], "failed", "{failed}");
    assert!(failed["reason"].as_str().unwrap().contains("refused the check"));
    assert_eq!(failed["verified"]["revision"], 1);
    app.stop();
    app.launch();
    let after = lane(&app, "beta");
    assert_eq!(after["status"], "failed");
    assert_eq!(after["requested"], json!({"cpu_threads":8}));
    assert_eq!(after["verified"]["revision"], 1);

    app.remove("probe-fail");
    action(&app, "probe_worker_settings", 2, Value::Null, 200);
    assert_eq!(lane(&app, "beta")["status"], "verified");
}

#[test]
fn a_draft_check_returns_the_result_and_saves_nothing() {
    let app = fixture();
    action(
        &app,
        "probe_worker_settings",
        0,
        json!({"tools":{"weight_edit":{"path":"/opt/edit"}}}),
        200,
    );
    let lane_ = lane(&app, "beta");
    assert_eq!(lane_["draft"]["status"], "verified", "{lane_}");
    assert_eq!(
        lane_["draft"]["effective"]["tools"]["weight_edit"]["sha256"],
        "a".repeat(64)
    );
    assert_eq!(lane_["revision"], 0);
    assert_eq!(lane_["requested"], json!({}));
    assert_eq!(lane_["status"], "unchecked");
    action(
        &app,
        "probe_worker_settings",
        0,
        json!({"tools":{"weight_edit":{"path":"/opt/missing"}}}),
        200,
    );
    let draft = lane(&app, "beta")["draft"].clone();
    assert_eq!(draft["status"], "failed");
    assert!(draft["reason"].as_str().unwrap().contains("tools.weight_edit: not found"));
}

#[test]
fn a_slow_check_answers_checking_and_finishes_in_the_background() {
    let app = fixture();
    app.touch("probe-delay");
    let state = action(&app, "set_worker_settings", 0, json!({"cpu_threads":2}), 200);
    let beta = state["hosts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == "beta")
        .unwrap();
    assert_eq!(beta["lanes"][0]["status"], "checking", "{beta}");
    let cursor = app.json("GET", "/api/state", None, 200)["event_cursor"].clone();
    app.remove("probe-delay");
    wait_for(|| (lane(&app, "beta")["status"] == "verified").then_some(()));
    assert_ne!(
        app.json("GET", "/api/state", None, 200)["event_cursor"],
        cursor
    );
}

#[test]
fn an_old_worker_or_dispatcher_keeps_the_host_and_reports_unsupported() {
    let app = fixture();
    fs::write(app.path("protocol"), "2").unwrap();
    save(&app, 0, json!({"cpu_threads":2}));
    assert_eq!(lane(&app, "beta")["status"], "unsupported");
    fs::write(app.path("protocol"), "3").unwrap();
    app.touch("old-dispatcher");
    save(&app, 1, json!({"cpu_threads":2}));
    assert_eq!(lane(&app, "beta")["status"], "unsupported");
}

#[test]
fn a_job_starts_with_its_settings_snapshot_and_never_without_it() {
    let app = fixture();
    let model = app.register("beta", "gguf", "/models/a.gguf");
    let inspect = json!({"kind":"inspect","host":"beta","input_ids":[model]});
    let plain = app.enqueue(inspect.clone());
    app.await_job(&plain, |job| job["state"] == "succeeded");
    assert_eq!(app.launches(), [format!("{plain} start beta")]);
    assert!(!app.path(&format!("{plain}.settings")).exists());

    app.touch("hold");
    save(&app, 0, json!({"cpu_threads":12}));
    let held = app.enqueue(inspect.clone());
    app.await_job(&held, |job| job["state"] == "running");
    wait_for(|| app.path(&format!("{held}.settings")).exists().then_some(()));
    // A later change does not touch the snapshot of an allocated job.
    save(&app, 1, json!({"cpu_threads":3}));
    let settings: Value = serde_json::from_str(
        &fs::read_to_string(app.path(&format!("{held}.settings"))).unwrap(),
    )
    .unwrap();
    assert_eq!(settings["overrides"], json!({"cpu_threads":12}));
    assert_eq!(settings["revision"], 1);
    assert_eq!(settings["lane"], "worker");
    app.remove("hold");
    app.await_job(&held, |job| job["state"] == "succeeded");
    assert_eq!(app.launches()[1], format!("{held} start-configured beta"));

    fs::write(app.path("protocol"), "2").unwrap();
    let refused = app.enqueue(inspect.clone());
    let job = app.await_job(&refused, |job| job["state"] == "failed");
    assert_eq!(job["error_code"], "setting_unavailable");
    assert!(job["error"].as_str().unwrap().contains("worker_update_required"));
    assert_eq!(app.launches().len(), 2);

    fs::write(app.path("protocol"), "3").unwrap();
    app.touch("old-dispatcher");
    let refused = app.enqueue(inspect);
    let job = app.await_job(&refused, |job| job["state"] == "failed");
    assert_eq!(job["error_code"], "setting_unavailable");
    assert_eq!(app.launches().len(), 2, "no unconfigured launch");
}

#[test]
fn a_preparation_is_internal_deduplicated_and_selected_for_weight_reading() {
    let app = fixture();
    app.touch("weight-fixture");
    app.touch("hold");
    let model = app.register("beta", "hf", "/models/qwen");
    app.json(
        "POST",
        "/api/jobs",
        Some(json!({"kind":"weight_prepare","host":"beta","input_ids":[model]})),
        400,
    );
    let request = json!({"worker":"beta","lane":"worker","model_id":model});
    fs::write(app.path("protocol"), "2").unwrap();
    let old = app.json("POST", "/api/admin/weight-prepare", Some(request.clone()), 409);
    assert_eq!(old["code"], "worker_update_required");
    fs::write(app.path("protocol"), "3").unwrap();

    let job = app.json("POST", "/api/admin/weight-prepare", Some(request.clone()), 202);
    let again = app.json("POST", "/api/admin/weight-prepare", Some(request), 202);
    assert_eq!(job, again);
    let job = job["job_id"].as_str().unwrap().to_owned();
    app.await_job(&job, |job| job["state"] == "running");
    app.remove("hold");
    app.await_job(&job, |job| job["state"] == "succeeded");
    let proofs = lane(&app, "beta")["proofs"].clone();
    assert_eq!(proofs[0]["model_id"], model.as_str(), "{proofs}");
    assert_eq!(proofs[0]["state"], "ready");
    assert_eq!(proofs[0]["members"], 33);

    let inspect = json!({"kind":"weight_inspect","host":"beta","input_ids":[model],
        "options":{"mode":"inventory","offset":0,"limit":32}});
    fs::write(app.path("fail-code"), "weight_source_changed").unwrap();
    let read = app.enqueue(inspect.clone());
    let failed = app.await_job(&read, |job| job["state"] == "failed");
    assert_eq!(failed["error_code"], "weight_source_changed");
    let settings: Value = serde_json::from_str(
        &fs::read_to_string(app.path(&format!("{read}.settings"))).unwrap(),
    )
    .unwrap();
    assert_eq!(
        settings["proof"],
        json!({"bundle_sha256":"b".repeat(64),"index_sha256":"c".repeat(64)})
    );
    assert_eq!(lane(&app, "beta")["proofs"][0]["state"], "changed");

    // A changed record is not offered again.
    app.remove("fail-code");
    let read = app.enqueue(inspect);
    app.await_job(&read, |job| job["state"] == "succeeded");
    assert!(!app.path(&format!("{read}.settings")).exists());
}

#[test]
fn an_update_needs_an_installed_worker_and_the_current_revision() {
    let app = fixture();
    let stale = action(&app, "update_worker", 1, Value::Null, 409);
    assert_eq!(stale["code"], "revision_conflict");
    let refused = action(&app, "rollback_worker", 0, Value::Null, 409);
    assert_eq!(refused["code"], "conflict");
}

#[test]
fn a_backend_editor_folder_admits_a_file_without_a_download_receipt() {
    let mut app = Fixture::new();
    fs::write(app.path("protocol"), "3").unwrap();
    super::hf_download::launch_backend(&mut app);
    let model = json!({"host":"backend-hf","kind":"hf","path":"/srv/models/qwen"});
    app.json("POST", "/api/models", Some(model.clone()), 400);
    app.json(
        "POST",
        "/api/admin/actions",
        Some(json!({"action":"set_worker_settings","worker":"backend-hf","lane":"editor",
            "revision":0,"overrides":{"directories":["/srv/models"]}})),
        200,
    );
    for path in ["/srv/elsewhere/qwen", "/srv/models/../qwen"] {
        let mut outside = model.clone();
        outside["path"] = json!(path);
        app.json("POST", "/api/models", Some(outside), 400);
    }
    let id = app.json("POST", "/api/models", Some(model), 201)["id"].clone();
    app.touch("weight-fixture");
    let job = app.enqueue(json!({"kind":"weight_inspect","input_ids":[id],
        "options":{"mode":"inventory","offset":0,"limit":4}}));
    app.await_job(&job, |job| job["state"] == "succeeded");
    assert_eq!(app.launches(), [format!("{job} start-configured backend-hf")]);

    // The list is the whole list: a model outside it is named, and its jobs fail.
    let state = app.json(
        "POST",
        "/api/admin/actions",
        Some(json!({"action":"set_worker_settings","worker":"backend-hf","lane":"editor",
            "revision":1,"overrides":{"directories":["/srv/other"]}})),
        200,
    );
    let backend = state["hosts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == "backend-hf")
        .unwrap();
    assert_eq!(backend["lanes"][0]["outside_models"], json!(["qwen"]), "{backend}");
    let refused = app.json(
        "POST",
        "/api/jobs",
        Some(json!({"kind":"weight_inspect","input_ids":[id],
            "options":{"mode":"inventory","offset":0,"limit":8}})),
        400,
    );
    assert!(refused["error"].as_str().unwrap().contains("qwen is outside"));
}

#[test]
fn a_failed_update_leaves_its_reason_on_the_lane() {
    use base64::Engine as _;
    use sha2::Digest as _;
    use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};

    let mut app = Fixture::new();
    let mut blob = b"\0\0\0\x0bssh-ed25519\0\0\0\x20".to_vec();
    blob.extend([7; 32]);
    let base64 = base64::engine::general_purpose::STANDARD;
    let fingerprint = base64::engine::general_purpose::STANDARD_NO_PAD
        .encode(sha2::Sha256::digest(&blob));
    let bundle = "a".repeat(64);
    let root = format!("/home/u/.local/share/model-brewery/workers/gamma/{bundle}");
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(app.path("state/ssh-hosts"))
        .unwrap();
    std::io::Write::write_all(
        &mut fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(app.path("state/ssh-hosts/registry.json"))
            .unwrap(),
        json!({"retired":[],"rows":{"gamma":{"id":"gamma","name":"Gamma","revision":1,
            "target":{"host":"gamma.invalid","user":"u","port":22,
                "fingerprint":format!("SHA256:{fingerprint}")},
            "provision":{"status":"installed",
                "key":format!("ssh-ed25519 {}", base64.encode(&blob)),
                "install":{"bundle_id":bundle,"worker":format!("{root}/brewery-worker"),
                    "config":format!("{root}/worker.json")}}}}})
        .to_string()
        .as_bytes(),
    )
    .unwrap();
    app.launch();
    let (status, body) = app.request(
        "POST",
        "/api/admin/actions",
        Some(json!({"action":"update_worker","worker":"gamma","lane":"worker","revision":0})),
        "",
    );
    assert_ne!(status, 200, "{body}");
    let error: Value = serde_json::from_str(&body).unwrap();
    let reason = lane(&app, "gamma")["update"]["reason"].clone();
    assert_eq!(
        reason,
        format!("The last update failed: {}", error["error"].as_str().unwrap())
    );
}

#[test]
fn explicit_limits_refuse_a_value_and_null_limits_show_the_reported_ones() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"resource_bounds":{"cpu_threads":{"min":1,"max":6}}},
            "beta":{"ssh":"beta","resource_bounds":null}
        }})
        .to_string(),
    )
    .unwrap();
    fs::write(app.path("protocol"), "3").unwrap();
    app.launch();
    let refused = app.json(
        "POST",
        "/api/admin/actions",
        Some(json!({"action":"set_worker_settings","worker":"alpha","lane":"worker",
            "revision":0,"overrides":{"cpu_threads":7}})),
        422,
    );
    assert_eq!(refused["field"], "cpu_threads");
    assert_eq!(field(&lane(&app, "alpha"), "cpu_threads")["max"], 6);
    save(&app, 0, json!({"cpu_threads":20}));
    let beta = lane(&app, "beta");
    assert_eq!(beta["status"], "verified", "{beta}");
    assert_eq!(field(&beta, "cpu_threads")["max"], 32);
}
