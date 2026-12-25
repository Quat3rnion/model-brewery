use super::*;

const REAL_STARTUP_TIMEOUT: Duration = Duration::from_secs(75);

#[test]
fn conversion_eligibility_rejects_non_ternary_and_incomplete_matrix_without_queuing() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{"local":true,"capabilities":{"gguf_output":true,"gguf_quality":true}}}}).to_string(),
    ).unwrap();
    app.launch();
    let model = app.register("alpha", "gguf", "/fixture/qwen4.gguf");
    let matrix = app.register("alpha", "imatrix", "/fixture/incomplete.gguf");
    for (preset, extra, reason) in [
        ("TQ2_0", None, "ternary"),
        ("IQ2_XXS", Some(matrix.as_str()), "coverage"),
    ] {
        let inputs: Vec<_> = std::iter::once(model.as_str()).chain(extra).collect();
        let decision = app.json(
            "POST",
            "/api/conversions/eligibility",
            Some(json!({"format":"gguf","input_ids":inputs,"options":{"preset":preset}})),
            200,
        );
        assert_eq!(decision["eligible"], false, "{decision}");
        assert!(
            decision["reasons"][0]["text"]
                .as_str()
                .unwrap()
                .contains(reason),
            "{decision}"
        );
    }
    assert!(app.launches().is_empty());
}

#[test]
fn offline_generation_sets_are_listed_and_bound_to_a_pinned_model() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{"local":true,"capabilities":{"gguf_generate":true,"hf_generate":true}}}}).to_string(),
    ).unwrap();
    fs::write(app.path("hf-probe-delay"), "2").unwrap();
    app.launch();
    let host = await_offline_probe(&app, "hf_generate");
    assert_eq!(host["capabilities"]["hf_generate"], true, "{host}");
    let sets = app.json("GET", "/api/evaluation-sets", None, 200);
    assert_eq!(sets["generation_sets"][0]["id"], "advbench-held-out-100");
    assert_eq!(sets["generation_sets"][0]["count"], 100);
    assert_eq!(sets["generation_sets"][1]["id"], "thinkingcap-benign-40");
    assert_eq!(sets["generation_sets"][1]["count"], 40);
    for kind in ["gguf", "hf"] {
        let source = app.register("alpha", kind, "/fixtures/model");
        let options =
            json!({"model_sha256":"a".repeat(64),"evaluation_set":"thinkingcap-benign-40"});
        let body = json!({"kind":"evaluate","input_ids":[source],"options":options});
        let job = app.enqueue(body.clone());
        let done = app.await_job(&job, |row| row["state"] == "succeeded");
        assert_eq!(
            done["result"]["envelope"]["options"]["evaluation_set"],
            "thinkingcap-benign-40"
        );
        let mut bogus = body;
        bogus["options"]["evaluation_set"] = json!("unknown");
        app.json("POST", "/api/jobs", Some(bogus), 400);
        app.enqueue(
            json!({"kind":"generate","input_ids":[source],"prompt":"Write one greeting.",
            "options":{"model_sha256":"a".repeat(64),"max_tokens":8}}),
        );
    }
}

#[test]
fn dedicated_hy4_workers_do_not_probe_or_permit_hf_generation() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"hy4_plan":true,"hf_generate":true}},
            "beta":{"local":true,"capabilities":{"hy4_encode":true,"hf_generate":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();

    let state = app.json("GET", "/api/state", None, 200);
    let admin = app.json("GET", "/api/admin/state", None, 200);
    let dedicated_reason = "Dedicated Hy4 worker does not support this operation";
    for (id, hy4) in [("alpha", "hy4_plan"), ("beta", "hy4_encode")] {
        let host = state["hosts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|host| host["id"] == id)
            .unwrap();
        assert_eq!(host["capabilities"][hy4], true);
        assert_eq!(host["reasons"]["hf_generate"], dedicated_reason);
        assert_eq!(host["capabilities"]["hf_generate"], false);
        assert!(
            !app.path(&format!("hf-probe-{id}")).exists(),
            "{id} ran an HF probe"
        );
        let policy = admin["hosts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|host| host["id"] == id)
            .unwrap();
        let allowed = policy["allowed_jobs"].as_array().unwrap();
        for kind in ["generate", "evaluate"] {
            assert!(!allowed.contains(&json!(kind)), "{id} permits {kind}");
        }
    }
}

#[test]
fn pending_hf_readiness_preserves_installed_jobs_and_saved_policy() {
    let mut app = Fixture::new();
    let configure = |app: &Fixture, hf_generate| {
        fs::write(
            app.path("dispatch.json"),
            json!({"hosts":{"alpha":{"local":true,"capabilities":{"hf_generate":hf_generate}}}})
                .to_string(),
        )
        .unwrap();
    };
    let policy = |app: &Fixture, revision, paused, disabled_jobs| {
        app.json(
            "POST",
            "/api/admin/actions",
            Some(
                json!({"action":"set_host_policy","worker":"alpha","revision":revision,
                "paused":paused,"disabled_jobs":disabled_jobs}),
            ),
            200,
        )
    };
    configure(&app, true);
    app.launch();
    let ready = await_offline_probe(&app, "hf_generate");
    assert_eq!(ready["capabilities"]["hf_generate"], true, "{ready}");
    policy(&app, 0, false, vec!["generate"]);
    app.stop();

    fs::write(app.path("hf-probe-delay"), "20").unwrap();
    app.launch();
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(
        state["hosts"][0]["reasons"]["hf_generate"], "HF runtime pending probe",
        "{state}"
    );
    let view = app.json("GET", "/api/admin/state", None, 200);
    let host = &view["hosts"][0];
    assert_eq!(host["disabled_jobs"], json!(["generate"]), "{host}");
    let installed = host["installed_jobs"].as_array().unwrap();
    let allowed = host["allowed_jobs"].as_array().unwrap();
    for kind in [json!("generate"), json!("evaluate")] {
        assert!(installed.contains(&kind), "{host}");
        assert!(!allowed.contains(&kind), "{host}");
    }
    let view = policy(&app, 1, true, vec!["generate"]);
    assert_eq!(view["hosts"][0]["paused"], true, "{view}");
    assert_eq!(view["hosts"][0]["revision"], 2, "{view}");
    assert_eq!(
        view["hosts"][0]["disabled_jobs"],
        json!(["generate"]),
        "{view}"
    );
    app.remove("hf-probe-delay");
    let ready = await_offline_probe(&app, "hf_generate");
    assert_eq!(ready["capabilities"]["hf_generate"], true, "{ready}");
    app.stop();

    configure(&app, false);
    app.launch();
    app.json(
        "POST",
        "/api/admin/actions",
        Some(
            json!({"action":"set_host_policy","worker":"alpha","revision":2,
            "paused":false,"disabled_jobs":["generate", "evaluate"]}),
        ),
        400,
    );
    let view = policy(&app, 2, false, vec!["generate"]);
    let host = &view["hosts"][0];
    let installed = host["installed_jobs"].as_array().unwrap();
    assert!(!installed.contains(&json!("generate")), "{host}");
    assert_eq!(host["disabled_jobs"], json!(["generate"]), "{host}");
    let view = policy(&app, 3, false, vec![]);
    assert_eq!(view["hosts"][0]["disabled_jobs"], json!([]), "{view}");
}

#[test]
#[ignore = "requires brewery-dispatch and brewery-worker in BREWERY_TEST_BIN_DIR"]
fn offline_jobs_obey_infrastructure_job_denials() {
    let bin = real_bin_dir();
    let mut app = Fixture::new();
    let source_dir = app.path("sources");
    fs::create_dir(&source_dir).unwrap();
    let source_path = source_dir.join("model.gguf");
    fs::write(&source_path, b"test model").unwrap();
    let (engine, runtime) = fixture_runtime(&app);
    fs::create_dir(app.path("worker")).unwrap();
    fs::set_permissions(app.path("worker"), fs::Permissions::from_mode(0o700)).unwrap();
    let worker_config = app.path("worker.json");
    fs::write(
        &worker_config,
        json!({
            "root": app.path("worker"), "source_roots": [source_dir], "disk_reserve_bytes": 0,
            "engine": engine, "engine_env": runtime
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({
            "hosts": {"alpha": {"local": true, "worker": bin.join("brewery-worker"),
                "config": worker_config, "capabilities": {"gguf_generate": true}}}
        })
        .to_string(),
    )
    .unwrap();
    app.launch_with_timeout(
        &[
            ("BREWERY_DISPATCH", bin.join("brewery-dispatch")),
            ("TOKIO_WORKER_THREADS", "2".into()),
        ],
        REAL_STARTUP_TIMEOUT,
    );

    let source = app.register("alpha", "gguf", source_path.to_str().unwrap());
    let generate = json!({"kind":"generate","input_ids":[source],"prompt":"Write a greeting.",
        "options":{"model_sha256":"a".repeat(64),"max_tokens":8}});
    let evaluate = json!({"kind":"evaluate","input_ids":[source],
        "options":{"model_sha256":"a".repeat(64),"evaluation_set":"thinkingcap-benign-40"}});
    let set_policy = |revision, disabled_jobs| {
        app.json(
            "POST",
            "/api/admin/actions",
            Some(json!({"action":"set_host_policy",
            "worker":"alpha","revision":revision,"paused":false,"disabled_jobs":disabled_jobs})),
            200,
        )
    };
    let succeeds = |body| {
        let id = app.enqueue(body);
        let result = app.await_job(&id, |row| {
            matches!(
                row["state"].as_str(),
                Some("succeeded" | "failed" | "cancelled")
            )
        });
        assert_eq!(result["state"], "succeeded", "{result}");
        assert_eq!(result["result"]["fixture_engine"], true, "{result}");
    };
    let denied = |body| {
        let (status, response) = app.request(
            "POST",
            "/api/jobs",
            Some(body),
            "Brewery-Allow-Duplicate: 1\r\n",
        );
        assert_eq!(status, 409, "{response}");
        assert!(
            response.contains("Disabled by infrastructure job policy"),
            "{response}"
        );
    };

    let assert_policy = |view: Value, disabled, enabled| {
        let host = &view["hosts"][0];
        let installed = host["installed_jobs"].as_array().unwrap();
        let allowed = host["allowed_jobs"].as_array().unwrap();
        assert!(installed.contains(&json!(disabled)), "{host}");
        assert!(allowed.contains(&json!(enabled)), "{host}");
        assert!(!allowed.contains(&json!(disabled)), "{host}");
    };
    let view = set_policy(0, ["generate"]);
    denied(generate.clone());
    assert_policy(view, "generate", "evaluate");
    succeeds(evaluate.clone());
    let view = set_policy(1, ["evaluate"]);
    denied(evaluate);
    assert_policy(view, "evaluate", "generate");
    succeeds(generate);
}

fn real_bin_dir() -> PathBuf {
    PathBuf::from(std::env::var_os("BREWERY_TEST_BIN_DIR").unwrap())
        .canonicalize()
        .unwrap()
}

fn digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

fn command_output(command: &mut Command) -> String {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn fixture_runtime(app: &Fixture) -> (PathBuf, Value) {
    // Real routing, admission, and execution; only inference is a small fixture.
    let engine = app.path("fixture-engine");
    fs::write(
        &engine,
        r#"#!/usr/bin/python3
import json, os, sys
if sys.argv[1:2] == ["--offline-inference-probe"]:
    kind = sys.argv[2]
    field, setting = {
        "gguf": ("llama_server_sha256", "BREWERY_GGUF_LLAMA_SERVER_SHA256"),
        "hf": ("hf_records_sha256", "BREWERY_HF_RUNTIME_RECORDS_SHA256"),
        "quality": ("llama_perplexity_sha256", "BREWERY_GGUF_PERPLEXITY_SHA256"),
    }[kind]
    if "BREWERY_RUNTIME_EVAL" not in os.environ:
        reply = {"ready": False, "reason": "Configure BREWERY_RUNTIME_EVAL for this executor"}
    elif kind == "hf" and "FIXTURE_LEGACY_HF_PROBE" in os.environ:
        reply = {"ready": True}
    else:
        reply = {"ready": True, "receipt": {
            "schema_version": 1, "kind": kind, "engine_version": "1.2.3",
            "sandboxed": True, "pins": {field: os.environ[setting]},
        }}
    print(json.dumps(reply))
else:
    job = json.load(sys.stdin)
    print(json.dumps({"fixture_engine": True, "resources": job.get("resources", {})}))
"#,
    )
    .unwrap();
    fs::set_permissions(&engine, fs::Permissions::from_mode(0o700)).unwrap();
    let records = "a".repeat(64);
    let helper = app.path("runtime-pin.py");
    fs::write(&helper, format!("#!/usr/bin/python3\nprint('{records}')\n")).unwrap();
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o700)).unwrap();
    let output = command_output(Command::new("python3").args([
        "-I",
        "-B",
        "-S",
        "-c",
        "import os, sys, sysconfig; print(os.path.realpath(sys.executable)); print(os.path.realpath(sysconfig.get_path('stdlib')))",
    ]));
    let (python, stdlib) = output.trim().split_once('\n').unwrap();
    let libraries = command_output(Command::new("ldd").arg(python));
    let libraries = libraries
        .split_whitespace()
        .filter(|path| path.starts_with('/'))
        .collect::<Vec<_>>()
        .join(":");
    let runtime = json!({
        "BREWERY_RUNTIME_EVAL": helper, "BREWERY_RUNTIME_EVAL_PYTHON": python,
        "BREWERY_RUNTIME_EVAL_SHA256": digest(&fs::read(&helper).unwrap()),
        "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": digest(&fs::read(python).unwrap()),
        "BREWERY_GGUF_LLAMA_SERVER": engine,
        "BREWERY_GGUF_LLAMA_SERVER_SHA256": digest(&fs::read(&engine).unwrap()),
        "BREWERY_GGUF_PERPLEXITY_SHA256": "b".repeat(64),
        "BREWERY_OFFLINE_SYSTEM_LIBRARIES": libraries,
        "BREWERY_OFFLINE_PYTHON_STDLIB": stdlib,
        "BREWERY_QWEN4_REVIEWED_TOKENIZER": helper,
        "BREWERY_HF_RUNTIME_RECORDS_SHA256": records,
    });
    (engine, runtime)
}

struct EditorFixture {
    app: Fixture,
    bin: PathBuf,
    generation: uuid::Uuid,
    ssh: PathBuf,
    engine: PathBuf,
    runtime: Value,
    source: PathBuf,
    _sshd: Sshd,
}

struct Sshd(Child);

impl Drop for Sshd {
    fn drop(&mut self) {
        let _ = self.0.kill();
        self.0.wait().unwrap();
    }
}

impl EditorFixture {
    fn new() -> Self {
        let bin = real_bin_dir();
        let app = Fixture::new();
        let (engine, runtime) = fixture_runtime(&app);
        let source = app.path("sources/model");
        fs::create_dir_all(&source).unwrap();

        let reservation = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = reservation.local_addr().unwrap().port();
        for key in ["host", "client"] {
            command_output(
                Command::new("ssh-keygen")
                    .args(["-q", "-t", "ed25519", "-N", "", "-f"])
                    .arg(app.path(key)),
            );
        }
        let key = fs::read_to_string(app.path("host.pub")).unwrap();
        fs::write(app.path("known_hosts"), format!("alpha {key}")).unwrap();
        let ssh = app.path("ssh");
        fs::write(&ssh, format!(
            "Host alpha\nHostName 127.0.0.1\nPort {port}\nUser {}\nHostKeyAlias alpha\n\
            IdentityFile {}\nIdentitiesOnly yes\nUserKnownHostsFile {}\nGlobalKnownHostsFile /dev/null\n",
            command_output(&mut Command::new("whoami")).trim(),
            app.path("client").display(), app.path("known_hosts").display(),
        )).unwrap();
        let config = app.path("sshd.config");
        fs::write(&config, format!(
            "ListenAddress 127.0.0.1\nPort {port}\nHostKey {}\nAuthorizedKeysFile {}\n\
            PidFile {}\nStrictModes no\nUsePAM no\nPasswordAuthentication no\nKbdInteractiveAuthentication no\n",
            app.path("host").display(), app.path("client.pub").display(), app.path("sshd.pid").display(),
        )).unwrap();
        let log = app.path("sshd.log");
        drop(reservation);
        let mut sshd = Sshd(
            Command::new("/usr/bin/sshd")
                .args(["-D", "-e", "-f"])
                .arg(config)
                .stderr(fs::File::create(&log).unwrap())
                .spawn()
                .unwrap(),
        );
        wait_for(|| {
            let text = fs::read_to_string(&log).unwrap();
            assert!(sshd.0.try_wait().unwrap().is_none(), "{text}");
            text.contains("Server listening on").then_some(())
        });

        Self {
            app,
            bin,
            generation: uuid::Uuid::new_v4(),
            ssh,
            engine,
            runtime,
            source,
            _sshd: sshd,
        }
    }

    fn route(&self, lane: &str, offline: bool) -> Value {
        let dir = self.app.path(lane);
        fs::create_dir_all(dir.join("state")).unwrap();
        fs::set_permissions(dir.join("state"), fs::Permissions::from_mode(0o700)).unwrap();
        if !dir.join("brewery-worker").exists() {
            std::os::unix::fs::symlink(self.bin.join("brewery-worker"), dir.join("brewery-worker"))
                .unwrap();
        }
        let mut config = json!({
            "root":dir.join("state"), "source_roots":[self.source.parent().unwrap()],
            "disk_reserve_bytes":0, "engine":self.engine,
            "engine_env":if offline { self.runtime.clone() } else { json!({}) },
        });
        if lane == "editor" {
            config["weight_editor_host"] = json!("alpha");
        }
        fs::write(dir.join("worker.json"), config.to_string()).unwrap();
        json!({"ssh":"alpha","ssh_config":self.ssh,
            "remote_worker":dir.join("brewery-worker"),"remote_config":dir.join("worker.json")})
    }

    fn launch(&mut self, worker_offline: bool, quality_required: bool) {
        self.launch_with_hf(worker_offline, quality_required, true);
    }

    fn launch_with_hf(&mut self, worker_offline: bool, quality_required: bool, hf_opt_in: bool) {
        let mut ordinary = self.route("ordinary", worker_offline);
        ordinary["capabilities"] = json!({
            "gguf_generate":true, "hf_generate":hf_opt_in, "gguf_quality":quality_required,
            "gguf_hf_output":true, "gguf_output":true,
        });
        fs::write(
            self.app.path("dispatch.json"),
            json!({"hosts":{"alpha":ordinary}}).to_string(),
        )
        .unwrap();
        self.app.launch_with_timeout(
            &[
                ("BREWERY_DISPATCH", self.bin.join("brewery-dispatch")),
                ("TOKIO_WORKER_THREADS", "2".into()),
                (
                    "BREWERY_INDEXED_SCRATCH_GGUF_EDITORS",
                    self.generation.to_string().into(),
                ),
            ],
            REAL_STARTUP_TIMEOUT,
        );
    }

    fn set_editor_ready(&self, ready: bool) {
        let route = self.route("editor", ready);
        let config = self
            .app
            .path("state/remote-edit")
            .join(self.generation.to_string());
        fs::create_dir_all(&config).unwrap();
        fs::write(
            config.join("dispatch.json"),
            json!({"hosts":{"alpha":route}}).to_string(),
        )
        .unwrap();
        // Seed a previously verified generation; the dispatcher still connects
        // over SSH to an actual editor worker with an independent configuration.
        let transport = json!({"alias":"alpha","config":self.ssh});
        let policy = json!({
            "revision":0, "paused":false, "disabled_jobs":[], "weight_editor":true,
            "remote_editor":{
                "generation":self.generation,"directory":self.source.parent().unwrap(),
                "binding":digest(transport.to_string().as_bytes()),
            }
        });
        rusqlite::Connection::open(self.app.path("state/admin.db"))
            .unwrap()
            .execute(
                "INSERT OR REPLACE INTO infra_host_policy(worker,body) VALUES('alpha',?)",
                [policy.to_string()],
            )
            .unwrap();
    }

    fn scratch(&self) -> (String, String, String) {
        let name = "model-00001-of-00001.safetensors";
        let mut tensor =
            br#"{"weight":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]}}"#.to_vec();
        tensor.resize(tensor.len().next_multiple_of(8), b' ');
        let mut shard = (tensor.len() as u64).to_le_bytes().to_vec();
        shard.extend(tensor);
        shard.extend([0, 0]);
        let index = json!({"weight_map":{"weight":name}}).to_string();
        let mut entries = Vec::new();
        for (name, content) in [
            (name, shard.as_slice()),
            ("model.safetensors.index.json", index.as_bytes()),
        ] {
            fs::write(self.source.join(name), content).unwrap();
            entries.push(brewery_worker::Entry {
                path: name.into(),
                bytes: content.len() as u64,
                sha256: digest(content),
            });
        }
        let pin = brewery_worker::tree_digest(&entries);
        let root = self
            .app
            .register("alpha", "hf", self.source.to_str().unwrap());
        let job = self.app.json(
            "POST",
            "/api/scratch",
            Some(json!({"parent_id":root,"parent_sha256":pin})),
            202,
        );
        let job = id(&job).to_owned();
        let result = await_terminal(&self.app, &job);
        assert_eq!(result["state"], "succeeded", "{result}");
        (root, job, pin)
    }
}

fn await_terminal(app: &Fixture, job: &str) -> Value {
    app.await_job(job, |row| {
        matches!(
            row["state"].as_str(),
            Some("succeeded" | "failed" | "cancelled")
        )
    })
}

fn generate_job(id: &str, pin: &str) -> Value {
    json!({"kind":"generate","input_ids":[id],"prompt":"Write a greeting.",
           "options":{"model_sha256":pin,"max_tokens":8}})
}

fn await_offline_probe(app: &Fixture, capability: &str) -> Value {
    let deadline = std::time::Instant::now() + REAL_STARTUP_TIMEOUT;
    loop {
        let state = app.json("GET", "/api/state", None, 200);
        let host = &state["hosts"][0];
        if host["reasons"][capability].as_str() != Some("HF runtime pending probe") {
            return host.clone();
        }
        assert!(std::time::Instant::now() < deadline, "{host}");
        std::thread::sleep(Duration::from_millis(30));
    }
}

#[test]
#[ignore = "requires brewery-dispatch, brewery-worker and loopback OpenSSH"]
fn indexed_offline_dispatch_enforces_managed_resources() {
    let mut fixture = EditorFixture::new();
    fixture.launch(true, false);
    fixture.set_editor_ready(true);
    fixture.app.stop();
    fixture.launch(true, false);
    await_offline_probe(&fixture.app, "indexed_hf_generate");
    let (_, scratch, pin) = fixture.scratch();
    let app = &fixture.app;
    let limits = |revision, resources| {
        app.json("POST", "/api/admin/actions", Some(json!({
            "action":"set_host_resources","worker":"alpha","revision":revision,"resources":resources,
        })), 200);
    };
    let evaluate = json!({"kind":"evaluate","input_ids":[scratch],
                          "options":{"model_sha256":pin,"evaluation_set":"thinkingcap-benign-40"}});
    let generate = generate_job(&scratch, &pin);
    let managed = json!({"cpu_threads":1,"min_free_ram_bytes":4096,"disk_reserve_bytes":4096});
    limits(0, managed.clone());
    for body in [&generate, &evaluate] {
        let result = await_terminal(app, &app.enqueue(body.clone()));
        assert_eq!(result["state"], "succeeded", "{result}");
        assert_eq!(result["result"]["resources"], managed, "{result}");
    }
    limits(1, json!({"min_free_ram_bytes":16_u64 << 40}));
    let result = await_terminal(app, &app.enqueue(generate));
    assert_eq!(result["state"], "failed", "{result}");
    assert_eq!(
        result["error"], "Worker minimum free RAM not met",
        "{result}"
    );
}

#[test]
#[ignore = "requires brewery-dispatch, brewery-worker and loopback OpenSSH"]
fn indexed_offline_requires_host_opt_in_even_with_ready_editor() {
    let mut fixture = EditorFixture::new();
    fixture.launch(false, false);
    fixture.set_editor_ready(true);
    fixture.app.stop();
    fixture.launch(false, false);
    let host = await_offline_probe(&fixture.app, "indexed_hf_generate");
    assert_eq!(host["capabilities"]["indexed_hf_generate"], true, "{host}");
    fixture.app.stop();
    fixture.launch_with_hf(false, false, false);
    let (_, scratch, pin) = fixture.scratch();
    let (status, reason) =
        fixture
            .app
            .request("POST", "/api/jobs", Some(generate_job(&scratch, &pin)), "");
    assert_eq!(status, 409, "{reason}");
    assert!(
        reason.contains("opt in") || reason.contains("not enabled"),
        "{reason}"
    );
    let host = await_offline_probe(&fixture.app, "indexed_hf_generate");
    assert_eq!(host["capabilities"]["indexed_hf_generate"], false, "{host}");
}

#[test]
#[ignore = "requires brewery-dispatch, brewery-worker and loopback OpenSSH"]
fn indexed_hf_rejects_legacy_editor_probe() {
    let mut fixture = EditorFixture::new();
    fixture.runtime["FIXTURE_LEGACY_HF_PROBE"] = json!("1");
    fixture.launch(false, false);
    fixture.set_editor_ready(true);
    fixture.app.stop();
    fixture.launch(false, false);

    let reason = "editor runtime predates the sandboxed probe; update it";
    let host = await_offline_probe(&fixture.app, "indexed_hf_generate");
    assert_eq!(host["capabilities"]["indexed_hf_generate"], false, "{host}");
    assert_eq!(host["reasons"]["indexed_hf_generate"], reason, "{host}");
    assert!(host["runtime_engine_versions"]["indexed_hf_generate"].is_null());

    let (_, scratch, pin) = fixture.scratch();
    let (status, message) =
        fixture
            .app
            .request("POST", "/api/jobs", Some(generate_job(&scratch, &pin)), "");
    assert_eq!(status, 409, "{message}");
    assert!(message.contains(reason), "{message}");
}

#[test]
#[ignore = "requires brewery-dispatch, brewery-worker and loopback OpenSSH"]
fn indexed_offline_capability_follows_the_editor_not_the_worker() {
    let mut fixture = EditorFixture::new();
    fixture.launch(true, true);
    fixture.set_editor_ready(false);
    let (root, scratch, pin) = fixture.scratch();
    let request = generate_job(&scratch, &pin);
    let (status, message) = fixture
        .app
        .request("POST", "/api/jobs", Some(request.clone()), "");
    assert_eq!(
        status, 409,
        "unprobed editor must not admit jobs: {message}"
    );
    assert!(message.contains("probe"), "{message}");
    fixture.app.json(
        "POST",
        "/api/admin/actions",
        Some(json!({"action":"set_weight_editor","worker":"alpha","revision":0,"enabled":true})),
        200,
    );
    let editor = await_offline_probe(&fixture.app, "indexed_hf_generate");
    assert!(
        editor["reasons"]["indexed_hf_generate"]
            .as_str()
            .unwrap()
            .contains("BREWERY_RUNTIME_EVAL"),
        "{editor}"
    );
    fixture.app.stop();
    fixture.launch(true, true);

    await_offline_probe(&fixture.app, "hf_generate");
    let host = await_offline_probe(&fixture.app, "indexed_hf_generate");
    assert_eq!(host["capabilities"]["hf_generate"], true, "{host}");
    assert_eq!(host["capabilities"]["indexed_hf_generate"], false, "{host}");
    let reason = host["reasons"]["indexed_hf_generate"].as_str().unwrap();
    assert!(reason.contains("BREWERY_RUNTIME_EVAL"), "{reason}");
    let (status, message) = fixture
        .app
        .request("POST", "/api/jobs", Some(request.clone()), "");
    assert_eq!(status, 409, "{message}");
    assert!(message.contains(reason), "{message}");

    fixture.app.stop();
    fixture.set_editor_ready(true);
    fixture.launch(false, true);
    let app = &fixture.app;
    await_offline_probe(app, "hf_generate");
    let host = await_offline_probe(app, "indexed_hf_generate");
    assert_eq!(host["capabilities"]["hf_generate"], false, "{host}");
    assert_eq!(host["capabilities"]["indexed_hf_generate"], true, "{host}");
    assert!(host["reasons"]["indexed_hf_generate"].is_null(), "{host}");
    assert_eq!(host["capabilities"]["gguf_generate"], false, "{host}");
    assert_eq!(
        host["capabilities"]["indexed_gguf_generate"], true,
        "{host}"
    );
    assert_eq!(host["capabilities"]["gguf_quality_ready"], false, "{host}");
    assert_eq!(
        host["capabilities"]["indexed_gguf_quality_ready"], true,
        "{host}"
    );
    let (status, message) = app.request("POST", "/api/jobs", Some(generate_job(&root, &pin)), "");
    assert_eq!(status, 409, "{message}");
    let result = await_terminal(app, &app.enqueue(request));
    assert_eq!(result["state"], "succeeded", "{result}");
}

#[test]
#[ignore = "requires brewery-dispatch, brewery-worker and loopback OpenSSH"]
fn text_gguf_conversion_refuses_an_unready_required_quality_runtime() {
    let mut fixture = EditorFixture::new();
    fixture.launch(false, true);
    fixture.set_editor_ready(false);
    let (source, scratch, pin) = fixture.scratch();
    fixture.app.stop();
    fixture.launch(false, true);
    let indexed = json!({"format":"gguf","input_ids":[scratch],
        "options":{"preset":"Q8_0","scratch_sha256":pin}});
    let ordinary = json!({"format":"gguf","input_ids":[source],"options":{"preset":"Q8_0"}});
    for body in [&ordinary, &indexed] {
        let (status, message) =
            fixture
                .app
                .request("POST", "/api/conversions", Some(body.clone()), "");
        assert_eq!(status, 409, "{message}");
        assert!(message.contains("Quality required, not ready"), "{message}");
    }
    let state = fixture.app.json("GET", "/api/state", None, 200);
    let host = &state["hosts"][0];
    assert_eq!(host["gguf_quality_required"], true, "{host}");
    assert_eq!(host["capabilities"]["gguf_quality"], true, "{host}");
    for key in ["gguf_quality_ready", "indexed_gguf_quality_ready"] {
        assert_eq!(host["capabilities"][key], false, "{host}");
        assert!(host["reasons"][key].is_string(), "{host}");
    }

    fixture.app.stop();
    fixture.launch(false, false);
    for body in [ordinary, indexed] {
        let row = fixture
            .app
            .json("POST", "/api/conversions", Some(body), 201);
        assert_eq!(row["quality_status"], "not_checked", "{row}");
    }
}
