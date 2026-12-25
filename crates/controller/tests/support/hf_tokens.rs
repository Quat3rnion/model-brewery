use super::*;

const TOKEN: &str = "hf_fixture_NotARealCredential_17";
const REPLACEMENT: &str = "hf_fixture_NotARealCredential_23";
const LIST: &str = "/api/settings/hf-tokens";
const ALPHA: &str = "/api/settings/alpha/hf-token";

#[test]
fn built_in_token_panel_keeps_same_origin_save_and_remove_when_operator_is_configured() {
    let mut app = Fixture::new();
    fs::write(app.path("dispatch.json"), r#"{"hosts":{}}"#).unwrap();
    let operator = app.path("operator");
    fs::write(
        &operator,
        json!({"operator":"fixture","token":"d".repeat(64)}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    let companion = app.path("dispatch");
    app.launch_with(&[
        ("BREWERY_HF_OPERATOR_FILE", operator),
        ("BREWERY_HF_WORKER", companion.clone()),
        ("BREWERY_HF_ENGINE", companion.clone()),
        ("BREWERY_HF_HFR", companion.clone()),
        ("BREWERY_HF_DISPATCH", companion),
    ]);
    let route = "/api/settings/backend-hf/hf-token";
    assert_eq!(
        app.json("GET", LIST, None, 200)["hosts"][0]["configured"],
        false
    );
    let origin = format!(
        "Origin: http://{}\r\nSec-Fetch-Site: same-origin\r\n",
        app.addr.unwrap()
    );
    assert_eq!(
        app.request("PUT", route, Some(json!({"token":TOKEN})), &origin)
            .0,
        200
    );
    assert_eq!(
        app.json("GET", LIST, None, 200)["hosts"][0]["configured"],
        true
    );
    assert_eq!(
        app.request("DELETE", route, Some(json!({})), &origin).0,
        200
    );
    assert_eq!(
        app.json("GET", LIST, None, 200)["hosts"][0]["configured"],
        false
    );
    assert_eq!(
        app.request(
            "PUT",
            route,
            Some(json!({"token":TOKEN})),
            "Origin: https://wrong.invalid\r\n"
        )
        .0,
        403
    );
}

#[test]
#[ignore = "requires matching brewery-dispatch and brewery-worker beside the controller binary"]
fn worker_managed_token_cannot_be_written_below_web_dist_or_another_source() {
    let bins = std::path::Path::new(env!("CARGO_BIN_EXE_brewery"))
        .parent()
        .unwrap();
    let dispatcher = bins.join("brewery-dispatch");
    let worker = bins.join("brewery-worker");
    assert!(
        dispatcher.is_file() && worker.is_file(),
        "build both real worker binaries first"
    );
    for protection in ["dist", "other-source", "dist-alias"] {
        let existing_source = protection == "other-source";
        let mut app = Fixture::new();
        let slot = match protection {
            "dist" => app.path("dist/slot"),
            "other-source" => app.path("sources"),
            _ => app.path("outside"),
        };
        fs::create_dir(&slot).unwrap();
        fs::set_permissions(&slot, fs::Permissions::from_mode(0o700)).unwrap();
        if protection == "dist-alias" {
            fs::create_dir(app.path("dist/assets")).unwrap();
            std::os::unix::fs::symlink(&slot, app.path("dist/assets/alias")).unwrap();
        }
        let config = app.path("alpha.json");
        let other = app.path("beta.json");
        let operator = app.path("operator");
        let key = "b".repeat(64);
        fs::write(
            &operator,
            json!({"operator":"fixture","token":key}).to_string(),
        )
        .unwrap();
        fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(
            &config,
            json!({"root":app.path("worker-alpha"), "engine":"/bin/false",
            "hf_publish":{"python":"/bin/false","token_file":slot.join("token"),"max_bytes":1024}})
            .to_string(),
        )
        .unwrap();
        fs::write(
            &other,
            json!({"root":app.path("worker-beta"), "engine":"/bin/false",
            "source_roots":[if existing_source {slot.clone()} else {app.path("not-used")}] })
            .to_string(),
        )
        .unwrap();
        fs::write(
            app.path("dispatch.json"),
            json!({"hosts":{
                "alpha":{"local":true,"worker":worker,"config":config,"hf_token_settings":true,
                         "capabilities":{"publish_hf":true}},
                "beta":{"local":true,"worker":worker,"config":other}
            }})
            .to_string(),
        )
        .unwrap();
        app.launch_with(&[
            ("BREWERY_HF_OPERATOR_FILE", operator),
            ("BREWERY_DISPATCH", dispatcher.clone()),
        ]);
        let bearer = format!("Authorization: Bearer {key}\r\n");
        assert_eq!(
            app.request("PUT", ALPHA, Some(json!({"token":TOKEN})), &bearer)
                .0,
            409,
            "{protection}"
        );
        assert!(!slot.join("token").exists());
        let (_, response) = app.request("GET", LIST, None, &bearer);
        let response: Value = serde_json::from_str(&response).unwrap();
        assert!(
            response["hosts"]
                .as_array()
                .unwrap()
                .iter()
                .all(|v| v["id"] != "alpha")
        );
    }
}

#[test]
fn legacy_download_slot_cannot_change_another_workers_publish_token() {
    peer_publish_slot(false);
}

#[test]
fn legacy_download_settings_follow_a_symlinked_peer_config() {
    peer_publish_slot(true);
}

fn add_local_peer(app: &Fixture, config: PathBuf) {
    let dispatch = app.path("dispatch.json");
    let mut settings: Value = serde_json::from_slice(&fs::read(&dispatch).unwrap()).unwrap();
    settings["hosts"]["publisher"] = json!({"local":true,"worker":"/bin/false",
        "config":config,"hf_token_settings":true,"capabilities":{"publish_hf":true}});
    fs::write(dispatch, settings.to_string()).unwrap();
}

#[test]
fn settings_allow_a_nonconflicting_symlinked_peer_config() {
    let (mut app, token_file) = fixture();
    let config = app.path("peer.json");
    fs::write(
        &config,
        json!({"root":app.path("peer"),"engine":"/bin/false"}).to_string(),
    )
    .unwrap();
    let alias = app.path("peer-link.json");
    std::os::unix::fs::symlink(config, &alias).unwrap();
    add_local_peer(&app, alias);
    app.launch();
    app.json("PUT", ALPHA, Some(json!({"token":TOKEN})), 200);
    assert_eq!(fs::read_to_string(token_file).unwrap(), TOKEN);
}

#[test]
fn settings_refuse_a_missing_or_fifo_peer_config_without_blocking() {
    let (mut app, token_file) = fixture();
    let config = app.path("peer.json");
    let alias = app.path("peer-link.json");
    std::os::unix::fs::symlink(&config, &alias).unwrap();
    add_local_peer(&app, alias);
    app.launch();
    app.json("PUT", ALPHA, Some(json!({"token":TOKEN})), 409);
    assert!(
        Command::new("mkfifo")
            .arg(&config)
            .status()
            .unwrap()
            .success()
    );
    let mut request = app.open_request("PUT", ALPHA, Some(json!({"token":TOKEN})), "");
    request
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut response = String::new();
    request
        .read_to_string(&mut response)
        .expect("Settings blocked opening a peer FIFO");
    assert!(response.starts_with("HTTP/1.0 409"), "{response}");
    app.json("GET", "/api/state", None, 200);
    assert!(!token_file.exists());
}

#[test]
fn settings_protect_the_served_root_after_a_release_symlink_switch() {
    let (mut app, _) = fixture();
    let served = app.path("served-dist");
    let next = app.path("next-dist");
    fs::rename(app.path("dist"), &served).unwrap();
    fs::create_dir(&next).unwrap();
    fs::write(next.join("index.html"), "next release").unwrap();
    std::os::unix::fs::symlink(&served, app.path("dist")).unwrap();
    let slot = served.join("private");
    fs::create_dir(&slot).unwrap();
    fs::set_permissions(&slot, fs::Permissions::from_mode(0o700)).unwrap();
    let token = slot.join("token");
    let config = app.path("downloader.json");
    let mut worker: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    worker["hf_download"]["token_file"] = json!(token);
    fs::write(config, worker.to_string()).unwrap();
    let dispatch = app.path("dispatch.json");
    let mut settings: Value = serde_json::from_slice(&fs::read(&dispatch).unwrap()).unwrap();
    settings["hosts"]["alpha"]["hf_token_file"] = json!(token);
    fs::write(dispatch, settings.to_string()).unwrap();
    app.launch();
    assert_eq!(
        app.request("GET", "/", None, ""),
        (200, "brewery static asset".into())
    );
    fs::remove_file(app.path("dist")).unwrap();
    std::os::unix::fs::symlink(&next, app.path("dist")).unwrap();
    assert_eq!(
        app.request("GET", "/", None, ""),
        (200, "brewery static asset".into())
    );
    app.json("PUT", ALPHA, Some(json!({"token":TOKEN})), 409);
    assert!(!token.exists());
}

fn peer_publish_slot(symlink: bool) {
    let (mut app, token_file) = fixture();
    let config = app.path("publish.json");
    fs::write(
        &config,
        json!({"root":app.path("publish"),"engine":"/bin/false",
            "hf_publish":{"python":"/bin/false","token_file":token_file,"max_bytes":1024}
        })
        .to_string(),
    )
    .unwrap();
    let config = if symlink {
        let alias = app.path("publish-link.json");
        std::os::unix::fs::symlink(config, &alias).unwrap();
        alias
    } else {
        config
    };
    add_local_peer(&app, config);
    fs::write(&token_file, TOKEN).unwrap();
    fs::set_permissions(&token_file, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch();
    assert_eq!(
        app.request("PUT", ALPHA, Some(json!({"token":REPLACEMENT})), "")
            .0,
        409
    );
    assert_eq!(app.request("DELETE", ALPHA, Some(json!({})), "").0, 409);
    assert_eq!(fs::read_to_string(token_file).unwrap(), TOKEN);
}

#[test]
#[ignore = "requires matching real worker and dispatcher binaries"]
fn static_token_aliases_are_not_served_and_do_not_block_removal() {
    let bins = std::path::Path::new(env!("CARGO_BIN_EXE_brewery"))
        .parent()
        .unwrap();
    let mut app = Fixture::new();
    let slot = app.path("private");
    fs::create_dir(&slot).unwrap();
    fs::set_permissions(&slot, fs::Permissions::from_mode(0o700)).unwrap();
    let token = slot.join("token");
    fs::write(&token, TOKEN).unwrap();
    fs::set_permissions(&token, fs::Permissions::from_mode(0o600)).unwrap();
    let config = app.path("worker.json");
    let operator = app.path("operator.json");
    let key = "b".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(
        &config,
        json!({"root":app.path("worker"),"engine":"/bin/false",
        "hf_publish":{"python":"/bin/false","token_file":token,"max_bytes":1024}})
        .to_string(),
    )
    .unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{"local":true,
        "worker":bins.join("brewery-worker"),"config":config,
        "hf_token_settings":true,"capabilities":{"publish_hf":true}}}})
        .to_string(),
    )
    .unwrap();
    fs::rename(app.path("dist"), app.path("release-dist")).unwrap();
    std::os::unix::fs::symlink(app.path("release-dist"), app.path("dist")).unwrap();
    fs::write(app.path("dist/asset.css"), "body {}").unwrap();
    app.launch_with(&[
        ("BREWERY_HF_OPERATOR_FILE", operator),
        ("BREWERY_DISPATCH", bins.join("brewery-dispatch")),
    ]);
    assert_eq!(
        app.request("GET", "/", None, ""),
        (200, "brewery static asset".into())
    );
    assert_eq!(
        app.request("GET", "/asset.css", None, ""),
        (200, "body {}".into())
    );
    assert_eq!(
        app.request("HEAD", "/asset.css", None, ""),
        (200, String::new())
    );
    assert_eq!(
        app.request("GET", "/asset.css", None, "Range: bytes=0-3\r\n"),
        (206, "body".into())
    );
    std::os::unix::fs::symlink(&slot, app.path("dist/alias")).unwrap();
    fs::remove_file(app.path("dist/index.html")).unwrap();
    std::os::unix::fs::symlink(&token, app.path("dist/index.html")).unwrap();
    let alias = app.request("GET", "/alias/token", None, "");
    let index = app.request("GET", "/", None, "");
    let (removed, reply) = app.request(
        "DELETE",
        ALPHA,
        Some(json!({})),
        &format!("Authorization: Bearer {key}\r\n"),
    );
    assert_eq!((alias.0, index.0, removed), (404, 404, 200), "{reply}");
    assert!(!alias.1.contains(TOKEN) && !index.1.contains(TOKEN));
    assert!(!token.exists());
}

#[test]
#[ignore = "requires matching brewery-dispatch and brewery-worker beside the controller binary"]
fn download_only_ssh_settings_do_not_require_a_token_slot_on_the_editor() {
    use sha2::{Digest, Sha256};
    let bins = std::path::Path::new(env!("CARGO_BIN_EXE_brewery"))
        .parent()
        .unwrap();
    let worker = bins.join("brewery-worker");
    let dispatcher = bins.join("brewery-dispatch");
    assert!(worker.is_file() && dispatcher.is_file());
    let mut app = Fixture::new();
    let slot = app.path("credentials");
    fs::create_dir(&slot).unwrap();
    fs::set_permissions(&slot, fs::Permissions::from_mode(0o700)).unwrap();
    let token = slot.join("token");
    let operator = app.path("operator");
    let key = "a".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    let base = app.path("base");
    fs::create_dir(&base).unwrap();
    let config = base.join("worker.json");
    let remote_worker = base.join("brewery-worker");
    std::os::unix::fs::symlink(&worker, &remote_worker).unwrap();
    fs::write(
        &config,
        json!({"root":app.path("download-state"),"engine":"/bin/false",
        "hf_download":{"hfr":"/bin/false","max_bytes":1024,"token_file":token}})
        .to_string(),
    )
    .unwrap();
    let _sshd = loopback_sshd(&app);
    let ssh = app.path("ssh-client.conf");
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{
            "ssh":"fixture-ssh","ssh_config":ssh,"remote_worker":remote_worker,
            "remote_config":config,"hf_token_settings":true,"capabilities":{"hf_download":true}
        }}})
        .to_string(),
    )
    .unwrap();
    let env = [
        ("BREWERY_HF_OPERATOR_FILE", operator),
        ("BREWERY_DISPATCH", dispatcher),
    ];
    app.launch_with(&env);
    app.stop();
    let generation = "d1a19b51-ea33-4ae9-91fa-ce91f0677e8f";
    let lane = app.path(&format!("state/remote-edit/{generation}/dispatch.json"));
    fs::create_dir(lane.parent().unwrap()).unwrap();
    let editor = app.path("editor.json");
    fs::write(
        &editor,
        json!({"root":app.path("editor-state"),"engine":"/bin/false",
        "weight_editor_host":"alpha"})
        .to_string(),
    )
    .unwrap();
    fs::write(
        lane,
        json!({"hosts":{"alpha":{"local":true,"worker":worker,"config":editor}}}).to_string(),
    )
    .unwrap();
    let transport = json!({"alias":"fixture-ssh","config":ssh});
    let binding = format!("{:x}", Sha256::digest(transport.to_string().as_bytes()));
    let admin = rusqlite::Connection::open(app.path("state/admin.db")).unwrap();
    admin.execute("INSERT INTO infra_host_policy(worker,body) VALUES ('alpha',?1)", [
        json!({"revision":1,"paused":false,"disabled_jobs":[],"weight_editor":true,"remote_editor":{
            "generation":generation,"directory":"/models","binding":binding
        }}).to_string()
    ]).unwrap();
    drop(admin);
    app.launch_with(&env);
    let bearer = format!("Authorization: Bearer {key}\r\n");
    let status = |configured| json!({"hosts":[{"id":"alpha","configured":configured}]});
    let (code, reply) = app.request("GET", LIST, None, &bearer);
    assert_eq!(code, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&reply).unwrap(),
        status(false)
    );
    for value in [TOKEN, REPLACEMENT] {
        assert_eq!(
            app.request("PUT", ALPHA, Some(json!({"token":value})), &bearer)
                .0,
            200
        );
        assert_eq!(fs::read_to_string(&token).unwrap(), value);
    }
    let (_, reply) = app.request("GET", LIST, None, &bearer);
    assert_eq!(serde_json::from_str::<Value>(&reply).unwrap(), status(true));
    assert_eq!(
        app.request("DELETE", ALPHA, Some(json!({})), &bearer).0,
        200
    );
    assert!(!token.exists());
}

#[test]
#[ignore = "requires matching brewery-dispatch and brewery-worker beside the controller binary"]
fn removing_token_reaches_indexed_publication_executor() {
    indexed_token_removal(Removal::Done);
}

#[test]
#[ignore = "requires matching brewery-dispatch and brewery-worker beside the controller binary"]
fn indexed_publication_cannot_commit_with_a_token_being_removed() {
    indexed_token_removal(Removal::Pending);
}

#[test]
#[ignore = "requires matching real binaries and a loopback sshd"]
fn timed_out_ssh_delete_cannot_remove_the_token_read_by_an_active_upload() {
    indexed_token_removal(Removal::Upload);
}

#[test]
#[ignore = "requires matching real binaries and a loopback sshd"]
fn timed_out_ssh_delete_cannot_remove_the_token_during_staging() {
    indexed_token_removal(Removal::Staging);
}

#[test]
#[ignore = "requires matching real binaries and a loopback sshd"]
fn timed_out_ssh_delete_cannot_remove_a_replacement_token() {
    indexed_token_removal(Removal::Replaced);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Removal {
    Done,
    Pending,
    Upload,
    Staging,
    Replaced,
}

fn indexed_token_removal(removal: Removal) {
    use sha2::{Digest, Sha256};
    let concurrent = removal != Removal::Done;
    let timeout = matches!(
        removal,
        Removal::Upload | Removal::Staging | Removal::Replaced
    );
    let bins = std::path::Path::new(env!("CARGO_BIN_EXE_brewery"))
        .parent()
        .unwrap();
    let dis = bins.join("brewery-dispatch");
    let worker = bins.join("brewery-worker");
    let engine = bins.join("brewery-engine");
    assert!(dis.is_file() && worker.is_file() && engine.is_file());
    let mut app = Fixture::new();
    let base = app.path("base-credentials");
    let editor = app.path("editor-credentials");
    for dir in [&base, &editor] {
        fs::create_dir(dir).unwrap();
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).unwrap();
        let path = dir.join("token");
        fs::write(&path, TOKEN).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let operator = app.path("operator");
    let operator_pin = "b".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":operator_pin}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    let path = app.path("sources");
    fs::create_dir(&path).unwrap();
    let base_cfg = app.path("base/worker.json");
    let edit_cfg = app.path("editor.toml");
    fs::create_dir(base_cfg.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&worker, base_cfg.with_file_name("brewery-worker")).unwrap();
    for (cfg, dir, lane) in [(&base_cfg, &base, "base"), (&edit_cfg, &editor, "editor")] {
        let mut config = json!({
            "root":app.path(&format!("{lane}-state")),"engine":engine,"disk_reserve_bytes":0,"source_roots":[path],
            "hf_publish":{"python":"/bin/false","token_file":dir.join("token"),"fixture_port":65534,"max_bytes":1024}
        });
        if lane == "editor" {
            config["weight_editor_host"] = json!("alpha");
        }
        fs::write(cfg, config.to_string()).unwrap();
    }
    // The existing transport binding and editor generation are provisioned
    // state. Use a distinct real worker and dispatcher config for that generation.
    let dispatch = |config: &std::path::Path| {
        json!({"hosts":{"alpha":{
            "local":true,"worker":worker,"config":config,"hf_token_settings":true,"capabilities":{"publish_hf":true}
        }}})
    };
    let _sshd = loopback_sshd(&app);
    let ssh = app.path("ssh-client.conf");
    let transport = json!({"alias":"fixture-ssh","config":ssh});
    fs::write(app.path("dispatch.json"), json!({"hosts":{"alpha":{
        "ssh":"fixture-ssh","ssh_config":ssh,"remote_worker":base_cfg.with_file_name("brewery-worker"),
        "remote_config":base_cfg,"hf_token_settings":true,"capabilities":{"publish_hf":true}
    }}}).to_string()).unwrap();
    let env = [
        ("BREWERY_HF_OPERATOR_FILE", operator),
        ("BREWERY_DISPATCH", dis),
    ];
    app.launch_with(&env);
    let snapshot = path.join("snapshot");
    let model = app.register("alpha", "hf", snapshot.to_str().unwrap());
    app.stop();
    let generation = "d1a19b51-ea33-4ae9-91fa-ce91f0677e8f";
    let scratch = "a2a7cbbb-2922-4103-8f70-79e629581304";
    let relative = "model.safetensors";
    let bytes = b"fixture";
    let entry = brewery_worker::Entry {
        path: relative.into(),
        bytes: bytes.len() as u64,
        sha256: format!("{:x}", Sha256::digest(bytes)),
    };
    let pin = brewery_worker::tree_digest(std::slice::from_ref(&entry));
    super::hf_download::seed_hf_scratch(
        &app,
        scratch,
        &model,
        "alpha",
        &pin,
        &"a".repeat(64),
        Some(generation),
    );
    // Seed the durable receipt of an independent editor job, then exercise
    // publication itself over the real controller, dispatcher, worker and engine.
    let record = app.path(&format!("editor-state/jobs/{scratch}"));
    let child = record.join("work/brewery-private-hf-scratch");
    fs::create_dir_all(&child).unwrap();
    fs::set_permissions(app.path("editor-state"), fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(child.join(relative), bytes).unwrap();
    let private_backing = app.path("brewery-private-hf-scratch");
    let mut editor_config_value: Value =
        serde_json::from_slice(&fs::read(&edit_cfg).unwrap()).unwrap();
    fs::create_dir(&private_backing).unwrap();
    fs::set_permissions(&private_backing, fs::Permissions::from_mode(0o700)).unwrap();
    editor_config_value["indexed_scratch_root"] = json!(private_backing);
    fs::write(&edit_cfg, editor_config_value.to_string()).unwrap();
    let private_tree = private_backing
        .join(scratch)
        .join("brewery-private-hf-scratch");
    fs::create_dir_all(&private_tree).unwrap();
    fs::write(private_tree.join(relative), bytes).unwrap();
    fs::write(record.join("state.json"), json!({
        "job":{"kind":"scratch_indexed_hf","inputs":[{"id":model,"kind":"hf","host":"alpha","path":snapshot}]},
        "action":"start","cancel":false,"inputs":{},"pins":[],
        "reply":{"state":"succeeded","progress":"fixture","result":{"report":{
            "revision_sha256":pin,"parent":[entry],"child":[entry],"tensors":[],
            "delta":{"schema":"brewery.indexed-scratch-delta.v1","parent_sha256":pin,"revision_sha256":pin,
                     "changed_tensors":0,"changed_bytes":0,"delta_bytes":0,"delta_sha256":pin}
        }}}
    }).to_string()).unwrap();
    let (pin, producer) = if removal == Removal::Staging {
        let producer = "22222222-2222-4222-8222-222222222222";
        let verify = "33333333-3333-4333-8333-333333333333";
        let gguf = include_bytes!("../../../engine/tests/fixtures/hf-publish/merged.gguf");
        let pin = format!("{:x}", Sha256::digest(gguf));
        let work = app.path(&format!("editor-state/jobs/{producer}/work"));
        fs::create_dir_all(&work).unwrap();
        let output = work.join("converted.gguf");
        fs::write(&output, gguf).unwrap();
        let artifact = json!({"kind":"gguf","sha256":pin,"path":output,"bytes":gguf.len()});
        fs::write(work.parent().unwrap().join("state.json"), json!({
            "job":{"kind":"convert","inputs":[{"id":scratch,"kind":"hf","host":"alpha","path":snapshot,
                "indexed_scratch_gguf_source":entry.sha256}]},
            "action":"start","cancel":false,"inputs":{},"pins":[],
            "reply":{"state":"succeeded","progress":"fixture","result":{
                "artifact":artifact,"file_verification":{"status":"passed"}
            }}
        }).to_string()).unwrap();
        let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
        db.execute(
            "INSERT INTO jobs(id,state,body,envelope,result) VALUES (?1,'succeeded',?2,'{}',?3)",
            (
                producer,
                json!({"kind":"convert","cancel_requested":false}).to_string(),
                json!({"artifact":artifact}).to_string(),
            ),
        )
        .unwrap();
        db.execute(
            "INSERT INTO jobs(id,state,body,envelope) VALUES (?1,'succeeded',?2,?3)",
            (
                verify,
                json!({"kind":"verify","cancel_requested":false}).to_string(),
                json!({"inputs":[{"id":scratch},{"id":"output"}]}).to_string(),
            ),
        )
        .unwrap();
        db.execute("INSERT INTO conversions(id,state,current_job,body) VALUES (?1,'succeeded',?2,?3)",
            (producer, verify, json!({"id":producer,"host":"alpha","state":"succeeded","stage":"verify",
                "job_ids":{"convert":producer,"verify":verify},"input_ids":[scratch],"options":{},
                "cancel_requested":false,"created_at":1,"updated_at":1,"indexed_editor":generation
            }).to_string())).unwrap();
        (pin, Some(producer))
    } else {
        (pin, None)
    };
    let editor_config = app.path(&format!("state/remote-edit/{generation}/dispatch.json"));
    fs::create_dir(editor_config.parent().unwrap()).unwrap();
    fs::write(editor_config, dispatch(&edit_cfg).to_string()).unwrap();
    // A static SSH profile gives the real admin policy a transport binding;
    // a loopback worker process stands in for the provisioned remote lane.
    let binding = format!("{:x}", Sha256::digest(transport.to_string().as_bytes()));
    let admin = rusqlite::Connection::open(app.path("state/admin.db")).unwrap();
    admin.execute("INSERT INTO infra_host_policy(worker,body) VALUES ('alpha',?1)", [
        json!({"revision":1,"paused":false,"disabled_jobs":[],"weight_editor":true,"remote_editor":{
            "generation":generation,"directory":path,"binding":binding
        }}).to_string()
    ]).unwrap();
    drop(admin);
    app.launch_with(&env);
    let credential = format!("Authorization: Bearer {operator_pin}\r\n");
    let mismatch = app.request("DELETE", ALPHA, Some(json!({})), &credential);
    assert_eq!(
        mismatch.0, 409,
        "cannot report removal while the generation has a different credential slot"
    );
    let mut config: Value = serde_json::from_slice(&fs::read(&edit_cfg).unwrap()).unwrap();
    config["hf_publish"]["token_file"] = json!(base.join("token"));
    let mut hub = None;
    if concurrent {
        let gate = base_cfg.with_file_name("brewery-worker");
        fs::remove_file(&gate).unwrap();
        fs::write(
            &gate,
            format!(
                r#"#!/usr/bin/python3
import json,pathlib,subprocess,sys,time,signal
raw=sys.stdin.buffer.read()
j=json.loads(raw)
if j.get('op')=='hf_token' and j.get('action')=='remove':
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    pathlib.Path({ready:?}).touch()
    until=time.monotonic()+55
    while not pathlib.Path({resume:?}).exists() and time.monotonic()<until:
        time.sleep(.01)
    if not pathlib.Path({resume:?}).exists():
        sys.exit(1)
    code=subprocess.run([{worker:?}, 'rpc'], input=raw, stdout=subprocess.DEVNULL if {timed_out} else None).returncode
    pathlib.Path({finished:?}).write_text(str(code))
    sys.exit(code)
sys.exit(subprocess.run([{worker:?}, 'rpc'], input=raw).returncode)
"#,
                ready = app.path("delete-ready"),
                resume = app.path("resume-delete"),
                finished = app.path("delete-finished"),
                timed_out = if timeout { "True" } else { "False" },
                worker = worker
            ),
        )
        .unwrap();
        fs::set_permissions(&gate, fs::Permissions::from_mode(0o700)).unwrap();
        let (proc, client, port) = delayed_fake_hub(&app);
        hub = Some(proc);
        config["hf_publish"]["python"] = json!(client);
        config["hf_publish"]["fixture_port"] = json!(port);
    }
    if removal == Removal::Staging {
        for (suffix, bytes) in [
            (
                "00001",
                include_bytes!(
                    "../../../engine/tests/fixtures/hf-publish/tiny-00001-of-00002.gguf"
                )
                .as_slice(),
            ),
            (
                "00002",
                include_bytes!(
                    "../../../engine/tests/fixtures/hf-publish/tiny-00002-of-00002.gguf"
                )
                .as_slice(),
            ),
        ] {
            fs::write(app.path(&format!("staged-{suffix}")), bytes).unwrap();
        }
        let splitter = app.path("splitter");
        // The engine runs a private verified copy, so the script cannot use $0.
        let script = r#"#!/bin/sh
set -eu
root="@ROOT@"
touch "$root/staging-ready"
for i in $(seq 1 500); do
    if [ -f "$root/resume-staging" ]; then
        cp "$root/staged-00001" "$5-00001-of-00002.gguf"
        cp "$root/staged-00002" "$5-00002-of-00002.gguf"
        exit 0
    fi
    sleep .02
done
exit 1
"#
        .replace(
            "@ROOT@",
            app.path("").to_str().unwrap().trim_end_matches('/'),
        );
        fs::write(&splitter, &script).unwrap();
        fs::set_permissions(&splitter, fs::Permissions::from_mode(0o700)).unwrap();
        config["hf_publish"]["gguf_split"] = json!(splitter);
        config["hf_publish"]["gguf_split_sha256"] = json!(format!(
            "{:x}",
            <sha2::Sha256 as sha2::Digest>::digest(script.as_bytes())
        ));
        config["hf_publish"]["fixture_split_bytes"] = json!(128);
        config["hf_publish"]["max_bytes"] = json!(4096);
    }
    fs::write(&edit_cfg, config.to_string()).unwrap();
    app.json("GET", LIST, None, 200);
    let publish_headers = format!("{credential}Idempotency-Key: after-removal\r\n");
    let mut body = json!({
        "model_id":scratch,"source_sha256":pin,"repo_id":"org/fixture","override_reason":"Fixture check"
    });
    if let Some(producer) = producer {
        body["producer_job_id"] = json!(producer);
    }
    if concurrent {
        let mut request = app.open_request("DELETE", ALPHA, Some(json!({})), &credential);
        wait_for(|| app.path("delete-ready").exists().then_some(()));
        if timeout {
            request
                .set_read_timeout(Some(Duration::from_secs(45)))
                .unwrap();
            let mut response = String::new();
            request.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.0 503"), "{response}");
            if removal == Removal::Replaced {
                let (status, reply) = app.request(
                    "PUT",
                    ALPHA,
                    Some(json!({"token":REPLACEMENT})),
                    &credential,
                );
                assert_eq!(status, 200, "{reply}");
                app.touch("resume-delete");
                wait_for(|| app.path("delete-finished").exists().then_some(()));
                assert_eq!(
                    fs::read_to_string(base.join("token")).ok().as_deref(),
                    Some(REPLACEMENT),
                    "late remote DELETE removed the replacement token"
                );
                return;
            }
            let (code, reply) = app.request(
                "POST",
                "/api/admin/hf-publish",
                Some(body),
                &publish_headers,
            );
            assert_eq!(code, 201, "{reply}");
            let reply: Value = serde_json::from_str(&reply).unwrap();
            let marker = if removal == Removal::Staging {
                "staging-ready"
            } else {
                "upload-ready"
            };
            wait_for(|| {
                if app.path(marker).exists() {
                    return Some(());
                }
                let detail = app.detail(id(&reply));
                assert_ne!(detail["state"], "failed", "{detail}");
                None
            });
            app.touch("resume-delete");
            wait_for(|| app.path("delete-finished").exists().then_some(()));
            let token_survived = base.join("token").exists();
            app.touch("resume-staging");
            app.touch("resume-upload");
            assert!(
                token_survived,
                "late remote DELETE removed the token at {marker}"
            );
            let done = app.await_job(id(&reply), |job| {
                matches!(job["state"].as_str(), Some("succeeded" | "failed"))
            });
            assert_eq!(done["result"]["verified"], true);
            return;
        }
        let (code, reply) = app.request(
            "POST",
            "/api/admin/hf-publish",
            Some(body),
            &publish_headers,
        );
        if code == 201 {
            let reply: Value = serde_json::from_str(&reply).unwrap();
            let id = reply["id"].as_str().unwrap();
            // Give the allocator a chance to start the job while removal is held.
            let deadline = Instant::now() + Duration::from_secs(2);
            while !app.path("upload-ready").exists() && Instant::now() < deadline {
                sleep(Duration::from_millis(20));
            }
            app.touch("resume-delete");
            let mut response = String::new();
            request.read_to_string(&mut response).unwrap();
            app.touch("resume-upload");
            let terminal = app.await_job(id, |job| {
                matches!(job["state"].as_str(), Some("succeeded" | "failed"))
            });
            if app.path("committed").exists() {
                assert_eq!(terminal["state"], "succeeded", "{terminal}");
            }
            assert!(
                !response.starts_with("HTTP/1.0 200") || !app.path("committed").exists(),
                "DELETE succeeded and an upload with the removed token committed: {response}"
            );
        } else {
            app.touch("resume-delete");
            app.touch("resume-upload");
            assert_eq!(code, 409, "{reply}");
            let mut response = String::new();
            request.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.0 200"), "{response}");
            assert!(!app.path("committed").exists());
        }
        drop(hub);
        return;
    }
    let removed = app.request("DELETE", ALPHA, Some(json!({})), &credential);
    assert_eq!(
        removed.0, 200,
        "generation credential removal: {}",
        removed.1
    );
    assert!(!base.join("token").exists());
    let (status, reply) = app.request(
        "POST",
        "/api/admin/hf-publish",
        Some(body),
        &publish_headers,
    );
    assert_eq!(status, 201, "{reply}");
    let reply: Value = serde_json::from_str(&reply).unwrap();
    let id = reply["id"].as_str().unwrap();
    app.await_job(id, |job| job["state"] == "failed");
    let stderr =
        fs::read_to_string(app.path(&format!("editor-state/jobs/{id}/engine-stderr.log"))).unwrap();
    assert!(
        stderr.contains("configure the worker Hugging Face token"),
        "{stderr}"
    );
}

fn delayed_fake_hub(app: &Fixture) -> (Sshd, PathBuf, u16) {
    let script = app.path("fake-hub");
    fs::write(&script, format!(r#"#!/usr/bin/python3
import hashlib,json,pathlib,sys,time,urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

root = pathlib.Path({root:?})
commit, head = '2'*40, '1'*40
if sys.argv[1:]==['serve']:
    class Hub(BaseHTTPRequestHandler):
        def reply(self, body):
            assert self.headers['Authorization']=='Bearer '+{token:?}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if '/revision/' in self.path:
                sha = head if self.path.split('?')[0].endswith('/main') else commit
                self.reply(json.dumps(dict(id='org/fixture',sha=sha,private=True,gated=False)).encode())
            else:
                assert '/tree/'+commit+'?' in self.path
                self.reply((root/'rows').read_bytes())
        def do_POST(self):
            assert self.headers['Authorization']=='Bearer '+{token:?}
            data=self.rfile.read(int(self.headers['Content-Length']))
            if self.path != '/upload':
                assert self.path.endswith('/paths-info/'+commit)
                rows=json.loads((root/'rows').read_bytes())
                assert set(parse_qs(data.decode())['paths'])=={{row['path'] for row in rows}}
                self.reply(json.dumps(rows).encode())
                return
            (root/'upload-ready').touch()
            while not (root/'resume-upload').exists():
                time.sleep(.01)
            rows=[]
            for name,data in json.loads(data).items():
                data=bytes.fromhex(data)
                row=dict(type='file',path=name,size=len(data),
                    oid=hashlib.sha1(('blob %d\0'%len(data)).encode()+data).hexdigest())
                if name.endswith(('.safetensors', '.gguf')):
                    row['lfs']=dict(oid=hashlib.sha256(data).hexdigest(),size=len(data))
                rows.append(row)
            (root/'rows').write_text(json.dumps(rows))
            (root/'committed').touch()
            self.reply(commit.encode())
    with HTTPServer(('127.0.0.1',0),Hub) as hub:
        (root/'hub-port').write_text(str(hub.server_port))
        hub.serve_forever()
elif sys.argv[4].startswith('import '):
    pass  # The engine's import probe.
else:
    j=json.load(sys.stdin)
    assert j['parent']==head
    files={{name:pathlib.Path(name).read_bytes().hex() for name in j['files']}}
    req=urllib.request.Request(j['endpoint']+'/upload',data=json.dumps(files).encode(),
        headers={{'Authorization':'Bearer '+j['token']}})
    print(urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open(req).read().decode())
"#, root=app.root.path(), token=TOKEN)).unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
    let server = Sshd(
        Command::new(&script)
            .arg("serve")
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let port = wait_for(|| fs::read_to_string(app.path("hub-port")).ok()?.parse().ok());
    (server, script, port)
}

struct Sshd(Child);
impl Drop for Sshd {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn sshd_executable() -> PathBuf {
    std::env::var_os("BREWERY_TEST_SSHD")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            ["/usr/sbin/sshd", "/usr/bin/sshd"]
                .into_iter()
                .map(PathBuf::from)
                .find(|path| path.is_file())
                .expect("install openssh-server or set BREWERY_TEST_SSHD")
        })
}

fn loopback_sshd(app: &Fixture) -> Sshd {
    for name in ["ssh-server", "ssh-client"] {
        assert!(
            Command::new("/usr/bin/ssh-keygen")
                .args(["-q", "-t", "ed25519", "-N", "", "-f"])
                .arg(app.path(name))
                .status()
                .unwrap()
                .success()
        );
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let key = fs::read_to_string(app.path("ssh-server.pub")).unwrap();
    let key = key.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
    fs::write(app.path("ssh-known"), format!("fixture-ssh {key}\n")).unwrap();
    let user = Command::new("/usr/bin/id").arg("-un").output().unwrap();
    let user = std::str::from_utf8(&user.stdout).unwrap().trim();
    fs::write(app.path("ssh-client.conf"), format!(
        "Host fixture-ssh\nHostName 127.0.0.1\nPort {port}\nUser {user}\nHostKeyAlias fixture-ssh\n\
         IdentityFile {}\nUserKnownHostsFile {}\nGlobalKnownHostsFile /dev/null\nIdentitiesOnly yes\n",
         app.path("ssh-client").display(), app.path("ssh-known").display())).unwrap();
    let mut proc = Sshd(
        Command::new(sshd_executable())
            .args([
                "-D",
                "-e",
                "-f",
                "/dev/null",
                "-o",
                "ListenAddress=127.0.0.1",
                "-o",
                &format!("Port={port}"),
                "-o",
                &format!("HostKey={}", app.path("ssh-server").display()),
                "-o",
                &format!("PidFile={}", app.path("ssh-pid").display()),
                "-o",
                &format!(
                    "AuthorizedKeysFile={}",
                    app.path("ssh-client.pub").display()
                ),
                "-o",
                "UsePAM=no",
                "-o",
                "PasswordAuthentication=no",
                "-o",
                "StrictModes=no",
            ])
            .stderr(Stdio::from(fs::File::create(app.path("ssh.log")).unwrap()))
            .spawn()
            .unwrap(),
    );
    wait_for(|| {
        assert!(
            proc.0.try_wait().unwrap().is_none(),
            "{}",
            fs::read_to_string(app.path("ssh.log")).unwrap()
        );
        app.path("ssh-pid").exists().then_some(())
    });
    proc
}

fn fixture() -> (Fixture, PathBuf) {
    let app = Fixture::new();
    let dir = app.path("private-creds");
    fs::create_dir(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    let token_file = dir.join("token");
    let worker_config = app.path("downloader.json");
    fs::write(
        &worker_config,
        json!({
            "root":app.path("downloader"),
            "engine":app.path("engine"),
            "hf_download":{"hfr": app.path("hfr"),"max_bytes":1000,"token_file":token_file}
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"worker":app.path("worker"),"config":worker_config,
                "capabilities":{"hf_download":true},"hf_token_file":token_file},
            "beta":{"ssh":"beta","capabilities":{"hf_download":true},"hf_token_file":token_file}
        }})
        .to_string(),
    )
    .unwrap();
    (app, token_file)
}

#[test]
fn legacy_token_panel_does_not_manage_a_publication_slot() {
    let (mut app, token_file) = fixture();
    let config = app.path("downloader.json");
    let mut worker: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    worker["hf_publish"] = json!({"python":"/bin/false","token_file":token_file,"max_bytes":1024});
    fs::write(config, worker.to_string()).unwrap();
    let operator = app.path("operator");
    fs::write(
        &operator,
        json!({"operator":"fixture","token":"e".repeat(64)}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator)]);
    let origin = format!(
        "Origin: http://{}\r\nSec-Fetch-Site: same-origin\r\n",
        app.addr.unwrap()
    );
    let (status, reply) = app.request("PUT", ALPHA, Some(json!({"token":TOKEN})), &origin);
    assert_eq!(status, 409, "{reply}");
    assert!(!token_file.exists());
    assert_eq!(app.json("GET", LIST, None, 200), json!({"hosts":[]}));
}

#[test]
fn hf_token_is_write_only_and_rotates_across_restart() {
    let (mut app, token_file) = fixture();
    app.launch();
    assert_eq!(
        app.json("GET", LIST, None, 200),
        json!({"hosts":[{"id":"alpha","configured":false}]})
    );
    assert_eq!(
        app.json("PUT", ALPHA, Some(json!({"token":TOKEN})), 200),
        json!({"id":"alpha","configured":true})
    );
    assert_eq!(fs::read_to_string(&token_file).unwrap(), TOKEN);
    assert_eq!(
        fs::metadata(&token_file).unwrap().permissions().mode() & 0o777,
        0o600
    );
    app.stop();
    app.launch();
    let expected = json!({"hosts":[{"id":"alpha","configured":true}]});
    assert_eq!(app.json("GET", LIST, None, 200), expected);
    assert_eq!(
        app.json("PUT", ALPHA, Some(json!({"token":REPLACEMENT})), 200),
        json!({"id":"alpha","configured":true})
    );
    assert_eq!(fs::read_to_string(&token_file).unwrap(), REPLACEMENT);
    for path in [LIST, "/api/settings", "/api/state"] {
        let (status, text) = app.request("GET", path, None, "");
        assert_eq!(status, 200);
        for private in [TOKEN, REPLACEMENT, token_file.to_str().unwrap()] {
            assert!(!text.contains(private));
        }
    }
    let mut conn = app.open_request("GET", LIST, None, "");
    let mut response = String::new();
    conn.read_to_string(&mut response).unwrap();
    assert!(
        response
            .to_ascii_lowercase()
            .contains("\r\ncache-control: no-store\r\n")
    );
    assert_eq!(app.request("GET", ALPHA, None, "").0, 405);
    for _ in 0..2 {
        assert_eq!(
            app.json("DELETE", ALPHA, Some(json!({})), 200),
            json!({"id":"alpha","configured":false})
        );
        assert!(!token_file.exists());
    }
    let mut pending = vec![app.path("state")];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                let bytes = fs::read(entry.path()).unwrap();
                for secret in [TOKEN, REPLACEMENT] {
                    assert!(
                        !bytes
                            .windows(secret.len())
                            .any(|bytes| bytes == secret.as_bytes())
                    );
                }
            }
        }
    }
}

#[test]
fn hf_token_rejects_nonlocal_cross_origin_busy_and_bad_input() {
    let (mut app, token_file) = fixture();
    fs::write(app.path("hold"), "").unwrap();
    app.launch();
    let token = Some(json!({"token":TOKEN}));
    for (route, status) in [
        ("/api/settings/beta/hf-token", 409),
        ("/api/settings/unknown/hf-token", 404),
    ] {
        assert_eq!(app.request("PUT", route, token.clone(), "").0, status);
    }
    for (method, body) in [("PUT", token.clone()), ("DELETE", Some(json!({})))] {
        for foreign in [
            "Origin: https://foreign.example\r\n",
            "Sec-Fetch-Site: cross-site\r\n",
        ] {
            assert_eq!(app.request(method, ALPHA, body.clone(), foreign).0, 403);
        }
        assert_eq!(app.request(method, ALPHA, None, "").0, 415);
    }
    let bad = [
        (json!({"token":["hf_invalid"]}), 422),
        (json!([TOKEN]), 422),
        (json!({"token":TOKEN,"path":"/wrong"}), 422),
        (json!({"token":format!("{TOKEN}\n")}), 400),
        (json!({"token":"x".repeat(2048)}), 413),
    ];
    for (body, status) in bad {
        let (seen, response) = app.request("PUT", ALPHA, Some(body), "");
        assert_eq!(seen, status);
        assert!(!response.contains(TOKEN));
    }
    assert_eq!(app.request("DELETE", ALPHA, Some(json!([])), "").0, 422);
    let job =
        app.enqueue(json!({"kind":"hf_download","host":"alpha","options":{"repo_id":"repo"}}));
    app.await_job(&job, |job| job["progress"] == "worker progress");
    assert_eq!(app.request("PUT", ALPHA, token, "").0, 409);
    assert_eq!(app.request("DELETE", ALPHA, Some(json!({})), "").0, 409);
    assert!(!token_file.exists());
}

#[test]
fn hf_token_refuses_unmatched_config_and_unsafe_files() {
    let (mut app, token_file) = fixture();
    app.launch();
    let token = Some(json!({"token":TOKEN}));
    let config_path = app.path("downloader.json");
    let mut config: Value = serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    config["hf_download"]["token_file"] = json!(app.path("other-token"));
    fs::write(&config_path, config.to_string()).unwrap();
    assert_eq!(app.request("PUT", ALPHA, token.clone(), "").0, 409);
    config["hf_download"]["token_file"] = json!(token_file);
    fs::write(&config_path, config.to_string()).unwrap();

    let unrelated = app.path("unrelated");
    fs::write(&unrelated, "unchanged").unwrap();
    fs::set_permissions(&unrelated, fs::Permissions::from_mode(0o600)).unwrap();
    std::os::unix::fs::symlink(&unrelated, &token_file).unwrap();
    assert_eq!(app.request("PUT", ALPHA, token.clone(), "").0, 503);
    assert_eq!(app.request("DELETE", ALPHA, Some(json!({})), "").0, 503);
    fs::remove_file(&token_file).unwrap();
    fs::hard_link(&unrelated, &token_file).unwrap();
    assert_eq!(app.request("PUT", ALPHA, token.clone(), "").0, 503);
    assert_eq!(fs::read_to_string(&unrelated).unwrap(), "unchanged");
    fs::remove_file(&token_file).unwrap();
    fs::set_permissions(
        token_file.parent().unwrap(),
        fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    assert_eq!(app.json("GET", LIST, None, 200), json!({"hosts":[]}));
    assert_eq!(app.request("PUT", ALPHA, token, "").0, 503);
    assert!(!token_file.exists());
}

#[test]
fn a_token_change_whose_client_left_still_holds_back_release_activation() {
    let mut app = Fixture::new();
    let operator = app.path("operator");
    let key = "b".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    let dispatcher = app.path("slow-token");
    fs::write(
        &dispatcher,
        "#!/bin/sh\n[ \"$1\" = hf-token ] || exit 1\ncat >/dev/null\ntouch \"$0.started\"\nsleep 4\necho true\n",
    )
    .unwrap();
    fs::set_permissions(&dispatcher, fs::Permissions::from_mode(0o700)).unwrap();
    let slot = app.path("slot");
    fs::create_dir(&slot).unwrap();
    fs::set_permissions(&slot, fs::Permissions::from_mode(0o700)).unwrap();
    let config = app.path("alpha.json");
    fs::write(
        &config,
        json!({"root":app.path("worker-alpha"), "engine":"/bin/false",
            "hf_publish":{"python":"/bin/false","token_file":slot.join("token"),"max_bytes":1024}})
        .to_string(),
    )
    .unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{"local":true,"worker":"/bin/false","config":config,
            "hf_token_settings":true,"capabilities":{"publish_hf":true}}}})
        .to_string(),
    )
    .unwrap();
    app.launch_with(&[
        ("BREWERY_HF_OPERATOR_FILE", operator),
        ("BREWERY_DISPATCH", dispatcher.clone()),
        ("BREWERY_RELEASE_ACTIVATION", "1".into()),
    ]);
    let client = app.open_request(
        "PUT",
        ALPHA,
        Some(json!({"token":TOKEN})),
        &format!("Authorization: Bearer {key}\r\n"),
    );
    let started = app.path("slow-token.started");
    super::wait_for(|| started.exists().then_some(()));
    drop(client);
    std::thread::sleep(std::time::Duration::from_millis(300));
    let lock = fs::File::create(app.path("state/release-activation.lock")).unwrap();
    fs2::FileExt::lock_exclusive(&lock).unwrap();
    fs::write(
        app.path("state/release-activation.json"),
        json!({"id":"00000000-0000-4000-8000-000000000000","release":"r",
            "state":"draining","message":"Waiting"})
        .to_string(),
    )
    .unwrap();
    let status = app.json("GET", "/api/releases/activation", None, 200);
    assert_eq!(status["busy"], true, "{status}");
    super::wait_for(|| {
        (app.json("GET", "/api/releases/activation", None, 200)["state"] == "ready").then_some(())
    });
}

// Two workers, each with its own token slot.
fn token_workers(app: &mut Fixture, dispatcher: Option<std::path::PathBuf>) -> String {
    let operator = app.path("operator");
    let key = "b".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    let mut hosts = serde_json::Map::new();
    for id in ["alpha", "beta"] {
        let slot = app.path(&format!("slot-{id}"));
        fs::create_dir(&slot).unwrap();
        fs::set_permissions(&slot, fs::Permissions::from_mode(0o700)).unwrap();
        let config = app.path(&format!("{id}.json"));
        fs::write(
            &config,
            json!({"root":app.path(&format!("worker-{id}")), "engine":"/bin/false",
                "hf_publish":{"python":"/bin/false","token_file":slot.join("token"),"max_bytes":1024}})
            .to_string(),
        )
        .unwrap();
        hosts.insert(
            id.into(),
            json!({"local":true,"worker":"/bin/false","config":config,"hf_token_settings":true,
                "capabilities":{"publish_hf":true,"inspect":true}}),
        );
    }
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":hosts}).to_string(),
    )
    .unwrap();
    let mut env = vec![("BREWERY_HF_OPERATOR_FILE", operator)];
    if let Some(dispatcher) = dispatcher {
        env.push(("BREWERY_DISPATCH", dispatcher));
    }
    app.launch_with(&env);
    format!("Authorization: Bearer {key}\r\n")
}

#[test]
fn token_status_asks_the_workers_at_the_same_time() {
    let mut app = Fixture::new();
    let dispatcher = app.path("slow-status");
    fs::write(
        &dispatcher,
        "#!/bin/sh\n[ \"$1\" = hf-token ] || exit 1\ncat >/dev/null\nsleep 3\necho true\n",
    )
    .unwrap();
    fs::set_permissions(&dispatcher, fs::Permissions::from_mode(0o700)).unwrap();
    let bearer = token_workers(&mut app, Some(dispatcher));
    let begun = std::time::Instant::now();
    let (status, reply) = app.request("GET", LIST, None, &bearer);
    assert_eq!(status, 200, "{reply}");
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["hosts"].as_array().unwrap().len(), 2, "{reply}");
    assert!(
        begun.elapsed() < std::time::Duration::from_secs(5),
        "{:?}",
        begun.elapsed()
    );
}

#[test]
fn a_token_change_does_not_let_later_jobs_overtake_a_global_job() {
    let mut app = Fixture::new();
    let bearer = token_workers(&mut app, None);
    let first = app.register("alpha", "gguf", "/models/a.gguf");
    let second = app.register("beta", "gguf", "/models/b.gguf");
    app.touch("token-hold");
    let client = app.open_request("PUT", ALPHA, Some(json!({"token":TOKEN})), &bearer);
    let started = app.path("token-started");
    super::wait_for(|| started.exists().then_some(()));
    let inspect = |input: &str| json!({"kind":"inspect","input_ids":[input],"options":{}});
    let one = app.enqueue(inspect(&first));
    let two = app.enqueue(inspect(&second));
    std::thread::sleep(std::time::Duration::from_millis(500));
    assert_eq!(app.detail(&one)["state"], "queued");
    assert_eq!(app.detail(&two)["state"], "queued");
    app.remove("token-hold");
    drop(client);
    app.await_job(&one, |job| job["state"] == "succeeded");
    app.await_job(&two, |job| job["state"] == "succeeded");
}
