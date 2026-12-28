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
    fs::write(app.path("protocol"), brewery_worker::PROTOCOL.to_string()).unwrap();
    app.launch();
    app
}

fn lane(app: &Fixture, host: &str) -> Value {
    lane_of(app, host, "worker")
}

fn lane_of(app: &Fixture, host: &str, id: &str) -> Value {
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
        .find(|row| row["id"] == id)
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
    app.touch("probe-delay");
    let before = lane(&app, "beta");
    assert_eq!(before["status"], "checking", "the first request checks it");
    assert_eq!(before["revision"], 0);
    assert_eq!(field(&before, "root")["editable"], false);
    // Visible, with the reason why the web app cannot change them.
    let system = field(&before, "offline_system_libraries");
    assert_eq!(system["editable"], false);
    assert!(system["reason"].as_str().unwrap().contains("installation"));
    field(&before, "gpu_libraries");
    assert_eq!(field(&before, "directories")["editable"], false);
    for name in ["tools.weight_edit", "tools.admission", "tools.gguf_split"] {
        let tool = field(&before, name);
        assert_eq!(tool["editable"], false, "{name}");
        assert_eq!(tool["reason"], "Check this worker to see its tools");
    }
    assert_eq!(field(&before, "cpu_threads")["editable"], true);
    app.remove("probe-delay");
    wait_for(|| (lane(&app, "beta")["status"] == "verified").then_some(()));

    save(&app, 0, json!({"cpu_threads":12}));
    let saved = lane(&app, "beta");
    assert_eq!(saved["status"], "verified", "{saved}");
    assert_eq!(saved["revision"], 1);
    assert_eq!(saved["requested"], json!({"cpu_threads":12}));
    assert_eq!(saved["verified"]["revision"], 1);
    assert_eq!(saved["build"], "test-build");
    assert_eq!(field(&saved, "cpu_threads")["max"], 32);
    assert_eq!(field(&saved, "formats.hgn")["editable"], false);
    // After a check, the worker's list decides which tools the lane has.
    assert_eq!(field(&saved, "tools.weight_edit")["editable"], true);
    assert_eq!(field(&saved, "tools.admission")["editable"], false);
    assert_eq!(
        field(&saved, "tools.gguf_safetensors")["reason"],
        "This is an installation switch, not a tool."
    );
    let switch = action(
        &app,
        "set_worker_settings",
        1,
        json!({"tools":{"gguf_safetensors":{"path":"/opt/x"}}}),
        422,
    );
    assert_eq!(switch["field"], "tools.gguf_safetensors");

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
    assert!(
        failed["reason"]
            .as_str()
            .unwrap()
            .contains("refused the check")
    );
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
    action(
        &app,
        "probe_worker_settings",
        0,
        json!({"tools":{"weight_edit":{"path":"/opt/missing"}}}),
        200,
    );
    let draft = lane(&app, "beta")["draft"].clone();
    assert_eq!(draft["status"], "failed");
    assert!(
        draft["reason"]
            .as_str()
            .unwrap()
            .contains("tools.weight_edit: not found")
    );
}

#[test]
fn a_slow_check_answers_checking_and_finishes_in_the_background() {
    let app = fixture();
    app.touch("probe-delay");
    let state = action(
        &app,
        "set_worker_settings",
        0,
        json!({"cpu_threads":2}),
        200,
    );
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
    let settings: Value =
        serde_json::from_str(&fs::read_to_string(app.path(&format!("{held}.settings"))).unwrap())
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
    assert!(
        job["error"]
            .as_str()
            .unwrap()
            .contains("worker_update_required")
    );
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
    let old = app.json(
        "POST",
        "/api/admin/weight-prepare",
        Some(request.clone()),
        409,
    );
    assert_eq!(old["code"], "worker_update_required");
    fs::write(app.path("protocol"), "3").unwrap();

    let job = app.json(
        "POST",
        "/api/admin/weight-prepare",
        Some(request.clone()),
        202,
    );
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
    let settings: Value =
        serde_json::from_str(&fs::read_to_string(app.path(&format!("{read}.settings"))).unwrap())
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
fn the_backend_editor_takes_no_directories_and_lists_every_tool_it_can_have() {
    let mut app = Fixture::new();
    fs::write(app.path("protocol"), "3").unwrap();
    super::hf_download::launch_backend(&mut app);
    let refused = app.json(
        "POST",
        "/api/admin/actions",
        Some(
            json!({"action":"set_worker_settings","worker":"backend-hf","lane":"editor",
            "revision":0,"overrides":{"directories":["/srv/models"]}}),
        ),
        422,
    );
    assert_eq!(refused["field"], "directories");
    let state = app.json("GET", "/api/admin/state", None, 200);
    let backend = state["hosts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == "backend-hf")
        .unwrap();
    assert_eq!(backend["lanes"][0]["id"], "editor");
    wait_for(|| (backend_editor(&app)["status"] == "verified").then_some(()));
    let editor = &backend_editor(&app);
    let directories = field(editor, "directories");
    assert_eq!(directories["editable"], false);
    assert_eq!(
        directories["reason"],
        "This worker reads only the files that it downloaded and verified. \
         Add a folder on a local worker instead."
    );
    assert_eq!(field(editor, "tools.weight_edit")["editable"], true);
    assert_eq!(field(editor, "tools.admission")["editable"], false);
}

fn backend_editor(app: &Fixture) -> Value {
    lane_of(app, "backend-hf", "editor")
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
        Some(
            json!({"action":"set_worker_settings","worker":"alpha","lane":"worker",
            "revision":0,"overrides":{"cpu_threads":7}}),
        ),
        422,
    );
    assert_eq!(refused["field"], "cpu_threads");
    assert_eq!(field(&lane(&app, "alpha"), "cpu_threads")["max"], 6);
    save(&app, 0, json!({"cpu_threads":20}));
    let beta = lane(&app, "beta");
    assert_eq!(beta["status"], "verified", "{beta}");
    assert_eq!(field(&beta, "cpu_threads")["max"], 32);
}

const PACKAGE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn executable(app: &Fixture, name: &str, body: &str) -> std::path::PathBuf {
    let path = app.path(name);
    fs::write(
        &path,
        format!("#!/usr/bin/python3\nimport json, sys\n{body}"),
    )
    .unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
    path
}

fn private(path: &std::path::Path, data: &str) {
    fs::write(path, data).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
}

/// `gamma` is an installed SSH worker with the package `a`.
fn installed_gamma(app: &Fixture) -> String {
    use base64::Engine as _;
    use sha2::Digest as _;
    use std::os::unix::fs::DirBuilderExt as _;

    let mut blob = b"\0\0\0\x0bssh-ed25519\0\0\0\x20".to_vec();
    blob.extend([7; 32]);
    let key = format!(
        "ssh-ed25519 {}",
        base64::engine::general_purpose::STANDARD.encode(&blob)
    );
    let fingerprint =
        base64::engine::general_purpose::STANDARD_NO_PAD.encode(sha2::Sha256::digest(&blob));
    let bundle = "a".repeat(64);
    let root = format!("/home/u/.local/share/model-brewery/workers/gamma/{bundle}");
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(app.path("state/ssh-hosts"))
        .unwrap();
    let identity = app.path("identity");
    assert!(
        Command::new("/usr/bin/ssh-keygen")
            .args(["-q", "-t", "ed25519", "-N", "", "-f"])
            .arg(&identity)
            .status()
            .unwrap()
            .success()
    );
    private(
        &app.path("state/ssh-hosts/registry.json"),
        &json!({"retired":[],"rows":{"gamma":{"id":"gamma","name":"Gamma","revision":1,
            "target":{"host":"gamma.invalid","user":"u","port":22,
                "fingerprint":format!("SHA256:{fingerprint}")},
            "identity_file":identity,"checked_identity":identity,
            "provision":{"status":"installed","key":key,
                "install":{"bundle_id":bundle,"worker":format!("{root}/brewery-worker"),
                    "config":format!("{root}/worker.json")}}}}})
        .to_string(),
    );
    key
}

fn gamma_worker(app: &Fixture) -> String {
    let config: Value =
        serde_json::from_slice(&fs::read(app.path("state/ssh-hosts/dispatch.json")).unwrap())
            .unwrap();
    config["hosts"]["gamma"]["remote_worker"]
        .as_str()
        .unwrap()
        .into()
}

fn probes(app: &Fixture) -> usize {
    fs::read_to_string(app.path("probe-calls"))
        .unwrap_or_default()
        .lines()
        .count()
}

fn update_action(app: &Fixture, host: &str, lane: &str, action: &str, revision: u64) {
    app.json(
        "POST",
        "/api/admin/actions",
        Some(json!({"action":action,"worker":host,"lane":lane,"revision":revision})),
        200,
    );
}

#[test]
fn a_failed_update_leaves_its_reason_on_the_lane() {
    let mut app = Fixture::new();
    installed_gamma(&app);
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
        format!(
            "The last update failed: {}",
            error["error"].as_str().unwrap()
        )
    );
}

#[test]
fn an_installed_worker_updates_and_rolls_back_with_its_settings() {
    let mut app = Fixture::new();
    fs::write(app.path("protocol"), brewery_worker::PROTOCOL.to_string()).unwrap();
    let key = installed_gamma(&app);
    let helper = executable(
        &app,
        "provision",
        &format!(
            r#"json.load(sys.stdin)
root = "/home/u/.local/share/model-brewery/workers/gamma/{PACKAGE}"
print(json.dumps({{"state": "updated", "host_key": "{key}", "bundle_id": "{PACKAGE}",
                  "worker": root + "/brewery-worker", "config": root + "/worker.json"}}))
"#
        ),
    );
    app.launch_with(&[
        ("BREWERY_SSH_PROVISION", helper),
        ("BREWERY_PROVISION_MANIFEST_SHA256", PACKAGE.into()),
    ]);
    let old = gamma_worker(&app);
    app.json(
        "POST",
        "/api/admin/actions",
        Some(
            json!({"action":"set_worker_settings","worker":"gamma","lane":"worker",
            "revision":0,"overrides":{"cpu_threads":6}}),
        ),
        200,
    );
    assert_eq!(lane(&app, "gamma")["update"]["available"], true);
    for (change, installed) in [("update_worker", true), ("rollback_worker", false)] {
        let before = probes(&app);
        update_action(&app, "gamma", "worker", change, 1);
        assert_eq!(gamma_worker(&app).contains(PACKAGE), installed, "{change}");
        assert_eq!(gamma_worker(&app) == old, !installed);
        wait_for(|| (probes(&app) > before).then_some(()));
        wait_for(|| (lane(&app, "gamma")["status"] == "verified").then_some(()));
        let after = lane(&app, "gamma");
        assert_eq!(after["requested"], json!({"cpu_threads":6}));
        assert_eq!(after["update"]["rollback_available"], true);
    }
}

#[test]
fn a_remote_editor_reads_its_listed_folders_and_keeps_them_over_an_update() {
    let generation = "00000000-0000-4000-8000-000000000007";
    let mut app = fixture();
    app.stop();
    let binding = {
        use sha2::Digest as _;
        format!(
            "{:x}",
            sha2::Sha256::digest(br#"{"alias":"beta","config":null}"#)
        )
    };
    rusqlite::Connection::open(app.path("state/admin.db"))
        .unwrap()
        .execute(
            "INSERT INTO infra_host_policy(worker,body) VALUES('beta',?1)",
            [
                json!({"revision":0,"paused":false,"disabled_jobs":[],"weight_editor":true,
                "remote_editor":{"generation":generation,"directory":"/srv/a",
                    "binding":binding}})
                .to_string(),
            ],
        )
        .unwrap();
    let lane_dir = app.path("state/remote-edit").join(generation);
    fs::create_dir(&lane_dir).unwrap();
    private(
        &lane_dir.join("dispatch.json"),
        &json!({"hosts":{"beta":{"ssh":"beta","ssh_config":lane_dir.join("ssh"),
            "remote_worker":"/home/b/hand/brewery-worker",
            "remote_config":"/home/b/hand/worker.json"}}})
        .to_string(),
    );
    let helper = executable(
        &app,
        "editor-provision",
        &format!(
            r#"json.load(sys.stdin)
root = "/home/b/.local/share/model-brewery/editors/beta/{generation}/releases/{PACKAGE}"
print(json.dumps({{"state": "updated", "root": root}}))
"#
        ),
    );
    app.launch_with(&[
        ("BREWERY_REMOTE_EDITOR_PROVISION", helper),
        ("BREWERY_REMOTE_EDITOR_PACKAGE_SHA256", PACKAGE.into()),
    ]);
    let active = || -> String {
        let config: Value =
            serde_json::from_slice(&fs::read(lane_dir.join("dispatch.json")).unwrap()).unwrap();
        config["hosts"]["beta"]["remote_worker"]
            .as_str()
            .unwrap()
            .into()
    };
    let editor = |app: &Fixture| lane_of(app, "beta", "editor");

    let models: Vec<_> = ["/srv/a/one", "/srv/b/two", "/srv/c/three"]
        .into_iter()
        .map(|path| app.register("beta", "hf", path))
        .collect();
    let set = |revision: u64, action: &str, directories: Value| {
        app.json(
            "POST",
            "/api/admin/actions",
            Some(json!({"action":action,"worker":"beta","lane":"editor",
                "revision":revision,"overrides":{"directories":directories}})),
            200,
        )
    };
    set(0, "set_worker_settings", json!(["/srv/a", "/srv/b"]));
    let saved = editor(&app);
    assert_eq!(field(&saved, "directories")["editable"], true);
    assert_eq!(saved["outside_models"], json!(["three"]), "{saved}");
    set(1, "probe_worker_settings", json!(["/srv/a"]));
    assert_eq!(
        editor(&app)["draft"]["outside_models"],
        json!(["two", "three"])
    );

    app.touch("weight-fixture");
    let inspect = |model: &String| {
        app.enqueue(
            json!({"kind":"weight_inspect","host":"beta","input_ids":[model],
            "options":{"mode":"inventory","offset":0,"limit":4}}),
        )
    };
    for model in &models[..2] {
        let job = inspect(model);
        app.await_job(&job, |job| job["state"] == "succeeded");
        let settings: Value = serde_json::from_str(
            &fs::read_to_string(app.path(&format!("{job}.settings"))).unwrap(),
        )
        .unwrap();
        assert_eq!(settings["lane"], "editor");
        assert_eq!(
            settings["overrides"]["directories"],
            json!(["/srv/a", "/srv/b"])
        );
    }
    let job = inspect(&models[2]);
    let failed = app.await_job(&job, |job| job["state"] == "failed");
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("model three is outside"),
        "{failed}"
    );

    let prepared = app.json(
        "POST",
        "/api/admin/weight-prepare",
        Some(json!({"worker":"beta","lane":"editor","model_id":models[0]})),
        202,
    );
    let prepared = prepared["job_id"].as_str().unwrap();
    app.await_job(prepared, |job| job["state"] == "succeeded");

    for (change, installed) in [("update_worker", true), ("rollback_worker", false)] {
        let before = probes(&app);
        update_action(&app, "beta", "editor", change, 1);
        assert_eq!(active().contains(PACKAGE), installed, "{}", active());
        wait_for(|| (probes(&app) > before).then_some(()));
        wait_for(|| (editor(&app)["status"] == "verified").then_some(()));
        let after = editor(&app);
        assert_eq!(after["revision"], 1);
        assert_eq!(
            after["requested"],
            json!({"directories":["/srv/a","/srv/b"]})
        );
        assert_eq!(after["proofs"][0]["state"], "ready", "{after}");
        // The update installs the release again, so no way forward is kept.
        assert_eq!(after["update"]["rollback_available"], installed);
    }
}

#[test]
fn a_new_worker_executable_or_an_old_check_is_checked_again() {
    let mut app = fixture();
    let model = app.register("beta", "gguf", "/models/a.gguf");
    save(&app, 0, json!({"cpu_threads":2}));
    assert_eq!(lane(&app, "beta")["build"], "test-build");
    // Someone replaced the files on the host. A job receipt shows it.
    fs::write(app.path("build"), "replaced").unwrap();
    let job = app.enqueue(json!({"kind":"inspect","host":"beta","input_ids":[model]}));
    app.await_job(&job, |job| job["state"] == "succeeded");
    wait_for(|| {
        let lane = lane(&app, "beta");
        (lane["build"] == "replaced" && lane["status"] == "verified").then_some(())
    });

    app.stop();
    let db = rusqlite::Connection::open(app.path("state/admin.db")).unwrap();
    db.execute(
        "UPDATE infra_lane_evidence SET body=json_set(body,'$.verified.checked_at_ms',1)",
        [],
    )
    .unwrap();
    drop(db);
    app.launch();
    let before = probes(&app);
    lane(&app, "beta");
    wait_for(|| (probes(&app) > before).then_some(()));
    wait_for(|| (lane(&app, "beta")["status"] == "verified").then_some(()));
}

#[test]
fn the_backend_editor_prepares_a_downloaded_model() {
    let mut app = Fixture::new();
    fs::write(app.path("protocol"), "3").unwrap();
    super::hf_download::launch_backend(&mut app);
    let download = app.enqueue(json!({"kind":"hf_download","options":{"repo_id":"org/repo"}}));
    let done = app.await_job(&download, |job| job["state"] == "succeeded");
    let model = done["result"]["library_model_id"].clone();
    let job = app.json(
        "POST",
        "/api/admin/weight-prepare",
        Some(json!({"worker":"backend-hf","lane":"editor","model_id":model})),
        202,
    );
    let job = job["job_id"].as_str().unwrap();
    let job = app.await_job(job, |job| {
        job["state"] == "succeeded" || job["state"] == "failed"
    });
    assert_eq!(job["state"], "succeeded", "{job}");
    assert_eq!(backend_editor(&app)["proofs"][0]["state"], "ready");
}

#[test]
fn a_failure_marks_only_the_preparation_record_that_the_job_used() {
    let app = fixture();
    app.touch("weight-fixture");
    let model = app.register("beta", "hf", "/models/qwen");
    let job = app.json(
        "POST",
        "/api/admin/weight-prepare",
        Some(json!({"worker":"beta","lane":"worker","model_id":model})),
        202,
    );
    app.await_job(job["job_id"].as_str().unwrap(), |job| {
        job["state"] == "succeeded"
    });
    let inspect = json!({"kind":"weight_inspect","host":"beta","input_ids":[model],
        "options":{"mode":"inventory","offset":0,"limit":32}});
    let state = || lane(&app, "beta")["proofs"][0]["state"].clone();

    app.touch("hold");
    let read = app.enqueue(inspect.clone());
    wait_for(|| app.path(&format!("{read}.settings")).exists().then_some(()));
    // A newer preparation replaced the record while the job ran.
    rusqlite::Connection::open(app.path("state/admin.db"))
        .unwrap()
        .execute(
            "UPDATE infra_weight_proofs SET body=json_set(body,'$.result.bundle_sha256',?1)",
            ["d".repeat(64)],
        )
        .unwrap();
    fs::write(app.path("fail-code"), "weight_source_changed").unwrap();
    app.remove("hold");
    app.await_job(&read, |job| job["state"] == "failed");
    assert_eq!(state(), "ready");

    fs::write(app.path("fail-code"), "weight_proof_invalid").unwrap();
    let read = app.enqueue(inspect);
    let failed = app.await_job(&read, |job| job["state"] == "failed");
    assert_eq!(failed["error_code"], "weight_proof_invalid");
    assert_eq!(state(), "changed");
}

#[test]
fn evidence_of_other_overrides_with_the_same_revision_is_not_verified() {
    let mut app = fixture();
    save(&app, 0, json!({"cpu_threads":12}));
    assert_eq!(lane(&app, "beta")["status"], "verified");
    app.stop();
    // An older release drops the settings; revision 1 then comes back.
    rusqlite::Connection::open(app.path("state/admin.db"))
        .unwrap()
        .execute(
            "UPDATE infra_host_policy SET body=json_set(body,'$.lanes.worker.overrides.cpu_threads',3)",
            [],
        )
        .unwrap();
    app.launch();
    let lane = lane(&app, "beta");
    assert_eq!(lane["revision"], 1);
    assert_eq!(lane["status"], "stale", "{lane}");
    assert!(lane.get("verified").is_none(), "{lane}");
}

#[test]
fn jobs_keep_the_last_verified_settings_when_a_save_is_refused() {
    for verified in [true, false] {
        let app = fixture();
        let model = app.register("beta", "gguf", "/models/a.gguf");
        let mut revision = 0;
        if verified {
            save(&app, 0, json!({"cpu_threads":2}));
            revision = 1;
        }
        app.touch("probe-invalid");
        let state = action(
            &app,
            "set_worker_settings",
            revision,
            json!({"cpu_threads":3}),
            200,
        );
        let beta = state["hosts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == "beta")
            .unwrap();
        let saved = &beta["lanes"][0];
        assert_eq!(saved["status"], "failed", "{saved}");
        assert_eq!(saved["requested"], json!({"cpu_threads":3}));
        let reason = saved["reason"].as_str().unwrap();
        assert!(reason.contains("cpu_threads: the role refuses"), "{reason}");
        assert!(reason.contains("Jobs keep"), "{reason}");

        let job = app.enqueue(json!({"kind":"inspect","host":"beta","input_ids":[model]}));
        app.await_job(&job, |job| job["state"] == "succeeded");
        let settings = app.path(&format!("{job}.settings"));
        if verified {
            let settings: Value =
                serde_json::from_str(&fs::read_to_string(settings).unwrap()).unwrap();
            assert_eq!(settings["overrides"], json!({"cpu_threads":2}));
        } else {
            assert!(!settings.exists(), "the installation baseline applies");
        }
    }
}
