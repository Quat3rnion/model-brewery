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
    for existing_source in [false, true] {
        let mut app = Fixture::new();
        let slot = if existing_source {
            app.path("sources")
        } else {
            app.path("dist/slot")
        };
        fs::create_dir(&slot).unwrap();
        fs::set_permissions(&slot, fs::Permissions::from_mode(0o700)).unwrap();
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
            409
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
#[ignore = "requires matching brewery-dispatch and brewery-worker beside the controller binary"]
fn removing_token_reaches_indexed_publication_executor() {
    use sha2::{Digest, Sha256};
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
    let pin = brewery_worker::tree_digest(&[entry.clone()]);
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
    fs::write(&edit_cfg, config.to_string()).unwrap();
    app.json("GET", LIST, None, 200);
    let removed = app.request("DELETE", ALPHA, Some(json!({})), &credential);
    assert_eq!(
        removed.0, 200,
        "generation credential removal: {}",
        removed.1
    );
    assert!(!base.join("token").exists());
    let publish_headers = format!("{credential}Idempotency-Key: after-removal\r\n");
    let (status, reply) = app.request("POST", "/api/admin/hf-publish", Some(json!({
        "model_id":scratch,"source_sha256":pin,"repo_id":"org/fixture","override_reason":"Fixture check"
    })), &publish_headers);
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

struct Sshd(Child);
impl Drop for Sshd {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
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
        Command::new("/usr/bin/sshd")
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
