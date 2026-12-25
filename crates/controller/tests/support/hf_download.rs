use super::*;

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

#[test]
fn backend_downloads_without_a_configured_worker() {
    let mut app = Fixture::new();
    launch_backend(&mut app);
    let job = app.enqueue(json!({"kind":"hf_download","options":{"repo_id":"example/model"}}));
    let job = terminal(&app, &job);
    assert_eq!(job["host"], "backend-hf");
    assert_eq!(job["state"], "succeeded");
    assert_eq!(library(&app)[0]["id"], job["result"]["library_model_id"]);
    assert_eq!(
        app.json("GET", "/api/settings/hf-tokens", None, 200),
        json!({"hosts":[{"id":"backend-hf","configured":false}]})
    );
    assert_eq!(
        fs::read_to_string(app.path("dispatch.json")).unwrap(),
        r#"{"hosts":{}}"#
    );
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(state["hosts"][0]["capabilities"]["weight_inspect"], true);
    assert_eq!(state["hosts"][0]["capabilities"]["weight_tune"], true);
    assert_eq!(state["hosts"][0]["capabilities"]["weight_packed"], true);
    let reply = super::mcp::call(
        &app,
        "register_weight_calibration",
        json!({"name":"Train","activations":[[1,0],[0,1]],"targets":[[2,3],[2,3]]}),
    );
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let calibration = &reply["result"]["structuredContent"];
    assert_eq!(calibration["host"], "backend-hf");
    assert_eq!(calibration["kind"], "weight-calibration");
    for bad in [
        json!({"name":"Ragged","activations":[[1],[1,2]],"targets":[[2],[2]]}),
        json!({"name":"Misaligned","activations":[[1],[2]],"targets":[[2]]}),
        json!({"name":"Forged","activations":[[1]],"targets":[[2]],"path":"/private/token"}),
    ] {
        app.json("POST", "/api/models/weight-calibration", Some(bad), 400);
    }
    app.json(
        "POST",
        "/api/models/weight-calibration",
        Some(json!({"name":"Not independent","activations":[[1,0],[0,1]],"targets":[[2,3],[2,3]]})),
        409,
    );
    let model = &job["result"]["library_model_id"];
    app.json(
        "POST",
        "/api/jobs",
        Some(json!({
            "kind":"weight_inspect","input_ids":[model],
            "options":{"mode":"inventory","offset":0,"limit":16}
        })),
        201,
    );
    app.json(
        "POST",
        "/api/models",
        Some(json!({
            "host":"backend-hf","kind":"safetensors","path":"/private/not-a-publication.safetensors"
        })),
        400,
    );
}

fn fixture() -> Fixture {
    let app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true},
            "beta":{"ssh":"beta","capabilities":{"hf_download":true,"hf_register":true,"publish_hf":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app
}

fn request(options: Value) -> Value {
    json!({"kind":"hf_download","host":"beta","input_ids":[],"options":options})
}

#[test]
fn hf_download_requires_an_explicit_opted_in_host_and_closed_options() {
    let mut app = fixture();
    app.launch();
    let state = app.json("GET", "/api/state", None, 200);
    let hosts = &state["hosts"];
    assert_eq!(hosts[0]["capabilities"]["hf_download"], false);
    assert_eq!(hosts[1]["capabilities"]["hf_download"], true);
    let mut body = request(json!({"repo_id":"org/model"}));
    body["host"] = json!("alpha");
    app.json("POST", "/api/jobs", Some(body.clone()), 409);
    body["host"] = Value::Null;
    app.json("POST", "/api/jobs", Some(body.clone()), 409);
    body["host"] = json!("auto");
    app.json("POST", "/api/jobs", Some(body), 400);
    for options in [
        json!({}),
        json!({"repo_id":"https://huggingface.co/org/model"}),
        json!({"repo_id":"org/model","revision":"../main"}),
        json!({"repo_id":"org/model","revision":null}),
        json!({"repo_id":"org/model","filename":"*.gguf"}),
        json!({"repo_id":"org/model","filename":"../model.gguf"}),
        json!({"repo_id":"org/model","filename":"/private/model.gguf"}),
        json!({"repo_id":"org/model","filename":"script.py"}),
        json!({"repo_id":"org/model","filename":null}),
        json!({"repo_id":"org/model","token":"secret"}),
        json!({"repo_id":"org/model","endpoint":"http://other"}),
        json!({"repo_id":"org/model","path":"/private"}),
        json!({"repo_id":"org/model","flags":["--other"]}),
    ] {
        app.json("POST", "/api/jobs", Some(request(options)), 400);
    }
    let mut body = request(json!({"repo_id":"org/model"}));
    body["prompt"] = json!("unexpected");
    app.json("POST", "/api/jobs", Some(body.clone()), 400);
    body["prompt"] = Value::Null;
    body["input_ids"] = json!([app.register("beta", "gguf", "/models/source.gguf")]);
    app.json("POST", "/api/jobs", Some(body), 400);
    assert_eq!(app.json("GET", "/api/state", None, 200)["jobs"], json!([]));
}

fn library(app: &Fixture) -> Value {
    app.json("GET", "/api/state", None, 200)["models"].clone()
}

fn terminal(app: &Fixture, job: &str) -> Value {
    app.await_job(job, |row| {
        matches!(
            row["state"].as_str(),
            Some("succeeded" | "failed" | "cancelled")
        )
    })
}

fn launches(app: &Fixture) -> usize {
    fs::read_to_string(app.path("launches"))
        .unwrap()
        .lines()
        .count()
}

#[test]
fn attaches_the_pinned_snapshot_receipt_to_the_existing_library_entry() {
    let mut app = fixture();
    app.launch();
    let model = app.register("beta", "hf", "/models/snapshot");
    let mut body = json!({
        "kind":"hf_register","input_ids":[model],
        "options":{"repo_id":"org/model","revision":"main"}
    });
    app.json("POST", "/api/jobs", Some(body.clone()), 400);
    body["options"]["revision"] = json!(COMMIT);
    body["idempotency_key"] = json!("hf-register-existing");
    let reply = super::mcp::call(&app, "create_job", body);
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let detail = terminal(&app, id(&reply["result"]["structuredContent"]));
    assert_eq!(detail["state"], "succeeded", "{detail}");
    let receipt = &detail["result"];
    assert_eq!(receipt["library_model_id"], model);
    assert_eq!(receipt["files"][0]["lfs_sha256"], "a".repeat(64));
    let models = library(&app);
    assert_eq!(models.as_array().unwrap().len(), 1);
    assert_eq!(models[0]["id"], model);
    assert_eq!(models[0]["sha256"], receipt["artifact"]["sha256"]);
    assert_eq!(models[0]["job_id"], detail["id"]);
}

#[test]
#[ignore = "requires matching real dispatcher, worker, and engine binaries"]
fn re_registering_a_pinned_snapshot_preserves_its_library_identity() {
    let mut app = Fixture::new();
    let bins = std::path::Path::new(env!("CARGO_BIN_EXE_brewery"))
        .parent()
        .unwrap();
    let sources = app.path("sources");
    let snapshot = sources.join("snapshot");
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(snapshot.join("model.safetensors"), b"tiny").unwrap();
    let hub = app.path("registration-hub.py");
    fs::write(
        &hub,
        format!(
            r#"
import hashlib,json,pathlib,sys
from http.server import BaseHTTPRequestHandler,HTTPServer
class Hub(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/api/models/org/model/revision/{COMMIT}':
            body=dict(id='org/model',sha='{COMMIT}',private=False,gated=False)
        else:
            assert self.path == '/api/models/org/model/tree/{COMMIT}?recursive=true&expand=false'
            body=[dict(type='file',path='model.safetensors',size=4,
                       oid=hashlib.sha1(b'blob 4\0tiny').hexdigest(),
                       lfs=dict(oid=hashlib.sha256(b'tiny').hexdigest(),size=4))]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())
with HTTPServer(('127.0.0.1',0),Hub) as server:
    pathlib.Path(sys.argv[1]).write_text(str(server.server_port))
    server.serve_forever()
"#
        ),
    )
    .unwrap();
    struct Hub(Child);
    impl Drop for Hub {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let port_file = app.path("hub-port");
    let _hub = Hub(Command::new("/usr/bin/python3")
        .arg(hub)
        .arg(&port_file)
        .stderr(Stdio::null())
        .spawn()
        .unwrap());
    let port: u16 = wait_for(|| fs::read_to_string(&port_file).ok()?.parse().ok());
    let config = app.path("worker.json");
    fs::write(&config, json!({"root":app.path("worker"),"engine":bins.join("brewery-engine"),
        "source_roots":[sources],"disk_reserve_bytes":0,
        "hf_download":{"hfr":"/bin/false","fixture_port":port,"max_bytes":1024,"allow_other_jobs":true}}).to_string()).unwrap();
    fs::write(app.path("dispatch.json"), json!({"hosts":{"beta":{
        "local":true,"worker":bins.join("brewery-worker"),"config":config,"capabilities":{"hf_register":true}
    }}}).to_string()).unwrap();
    app.launch_with(&[("BREWERY_DISPATCH", bins.join("brewery-dispatch"))]);
    let model = app.register("beta", "hf", snapshot.to_str().unwrap());
    let body = json!({"kind":"hf_register","input_ids":[model],
        "options":{"repo_id":"org/model","revision":COMMIT}});
    let first = terminal(&app, &app.enqueue(body.clone()));
    assert_eq!(first["state"], "succeeded", "{first}");
    let again = terminal(&app, &app.enqueue(body));
    assert_eq!(again["state"], "succeeded", "{again}");
    assert_eq!(
        again["result"]["artifact"]["sha256"],
        first["result"]["artifact"]["sha256"]
    );
    assert_eq!(library(&app)[0]["id"], model);
    assert_eq!(library(&app)[0]["job_id"], again["id"]);
}

#[test]
fn publish_is_operator_only_and_needs_runtime_evidence_or_a_reason() {
    let mut app = fixture();
    let operator = app.path("operator");
    let key = "e".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator)]);
    let model = app.register("beta", "hf", "/models/snapshot");
    let mut body = json!({
        "model_id":model,"repo_id":"org/published","source_sha256":"a".repeat(64)
    });
    let endpoint = "/api/admin/hf-publish";
    let header = format!("Authorization: Bearer {key}\r\nIdempotency-Key: hf-publish-1\r\n");
    app.json("POST", endpoint, Some(body.clone()), 403);
    assert_eq!(
        app.request("POST", endpoint, Some(body.clone()), &header).0,
        409
    );
    body["override_reason"] = json!("Synthetic smoke test");
    app.json(
        "POST",
        "/api/jobs",
        Some(json!({
            "kind":"publish_hf","input_ids":[model],"options":body
        })),
        403,
    );
    let (status, response) = app.request("POST", endpoint, Some(body.clone()), &header);
    assert_eq!(status, 201, "{response}");
    let job = id(&serde_json::from_str(&response).unwrap()).to_owned();
    let detail = terminal(&app, &job);
    assert_eq!(detail["state"], "succeeded", "{detail}");
    assert_eq!(detail["result"]["repo_id"], "org/published");
    assert_eq!(detail["result"]["override_reason"], "Synthetic smoke test");
    assert_eq!(detail["result"]["release_qualified"], false);
    let (status, response) = app.request("POST", endpoint, Some(body), &header);
    assert_eq!(status, 200, "{response}");
    assert_eq!(id(&serde_json::from_str(&response).unwrap()), job);
    assert!(!response.contains(&key));
}

#[test]
fn gguf_conversion_runtime_verdict_controls_hub_publication() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"gguf_output":true,"gguf_quality":true,"publish_hf":true}},
            "beta":{"local":true,"capabilities":{"gguf_output":true,"publish_hf":true}}
        }})
        .to_string(),
    )
    .unwrap();
    let operator = app.path("operator");
    let key = "e".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator)]);
    app.touch("conversion-fixture");
    let source = app.register("alpha", "gguf", "/models/measured.gguf");
    let fallback = app.register("beta", "gguf", "/models/unchecked.gguf");
    let convert = |model: &str, max_ratio: Option<f64>| {
        let mut body = json!({"format":"gguf","input_ids":[model],"options":{"preset":"Q8_0"}});
        if let Some(ratio) = max_ratio {
            body["options"]["ppl_max_ratio"] = json!(ratio);
        }
        let queued = app.json("POST", "/api/conversions", Some(body), 201);
        let path = format!("/api/conversions/{}", id(&queued));
        wait_for(|| {
            let row = app.json("GET", &path, None, 200);
            matches!(row["state"].as_str(), Some("succeeded" | "failed")).then_some(row)
        })
    };
    let publish = |conversion: &Value, reason: Option<&str>, key_suffix: &str| {
        let header = format!("Authorization: Bearer {key}\r\nIdempotency-Key: {key_suffix}\r\n");
        let mut body = json!({
            "model_id":conversion["artifact_model_id"],"repo_id":"org/fixture","source_sha256":"b".repeat(64)
        });
        if let Some(reason) = reason {
            body["override_reason"] = json!(reason);
        }
        app.request("POST", "/api/admin/hf-publish", Some(body), &header)
    };

    let passed = convert(&source, None);
    assert_eq!(passed["quality_status"], "passed", "{passed}");
    let (status, body) = publish(&passed, None, "published-pass");
    assert_eq!(status, 201, "{body}");
    let job: Value = serde_json::from_str(&body).unwrap();
    let result = terminal(&app, id(&job));
    assert_eq!(result["state"], "succeeded", "{result}");
    assert_eq!(
        result["result"]["runtime_check"]["reference_receipt"]["status"],
        "approved"
    );
    assert!(result["result"]["override_reason"].is_null());

    let unchecked = convert(&fallback, None);
    assert_eq!(unchecked["quality_status"], "not_checked", "{unchecked}");
    let (status, body) = publish(&unchecked, None, "unchecked-denied");
    assert_eq!(status, 409, "{body}");
    assert!(body.contains("no passing runtime check"), "{body}");
    let (status, body) = publish(
        &unchecked,
        Some("Reviewed structural-only fixture"),
        "unchecked-override",
    );
    assert_eq!(status, 201, "{body}");
    let job: Value = serde_json::from_str(&body).unwrap();
    let result = terminal(&app, id(&job));
    assert_eq!(result["state"], "succeeded", "{result}");
    assert!(result["result"]["runtime_check"].is_null());
    assert_eq!(
        result["result"]["override_reason"],
        "Reviewed structural-only fixture"
    );

    app.touch("quality-collapse");
    let failed = convert(&source, Some(2.0));
    assert_eq!(failed["state"], "failed", "{failed}");
    assert_eq!(failed["quality_status"], "failed", "{failed}");
    assert!(failed.get("artifact_model_id").is_none());
}

#[test]
fn accepts_only_a_passing_runtime_record_for_the_selected_artifact() {
    let mut app = fixture();
    let operator = app.path("operator");
    let key = "e".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator)]);
    let model = app.register("beta", "gguf", "/models/ready.gguf");
    app.stop();
    // Seed the conversion and its mandatory runtime child. Admission and
    // publication settlement run through the public API.
    let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    let hash = "a".repeat(64);
    let job_id = "83f07e34-1bcd-489e-9652-49a3d61babd0";
    let producer = "4fed3e79-aca6-4f4c-ba13-417bd6f01e48";
    db.execute(
        "UPDATE models SET body=json_set(body,'$.job_id',?1) WHERE id=?2",
        (producer, &model),
    )
    .unwrap();
    db.execute(
        "INSERT INTO jobs(id,state,body,envelope,result) VALUES (?1,'succeeded',?2,'{}',?3)",
        (job_id, json!({
            "id":job_id,"kind":"runtime","host":"beta","state":"succeeded","progress":"ok",
            "input_ids":[],"options":{},"cancel_requested":false,"has_result":true,"created_at":1,"updated_at":1
        }).to_string(), json!({"candidate_sha256":hash,"passed":true,
            "reference_sha256":"c".repeat(64),"candidate_ppl":3.25,"release_qualified":false,
            "scored_tokens":100,"reference_receipt":{"status":"approved","sha256":"c".repeat(64),
                "path":"/private/reference"},
            "private_path":"/private/test"}).to_string()),
    ).unwrap();
    db.execute(
        "INSERT INTO conversions(id,state,current_job,body) VALUES (?1,'succeeded',?2,?3)",
        ("fixture-conversion", job_id, json!({
            "id":"fixture-conversion","host":"beta","state":"succeeded","stage":"runtime","quality_status":"passed",
            "job_ids":{"inspect":producer,"convert":producer,"runtime":job_id},"input_ids":[],"options":{},"cancel_requested":false,
            "created_at":1,"updated_at":1,"artifact_model_id":model
        }).to_string()),
    ).unwrap();
    drop(db);
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", app.path("operator"))]);
    let endpoint = "/api/admin/hf-publish";
    let header = format!("Authorization: Bearer {key}\r\nIdempotency-Key: hf-check-1\r\n");
    let mut body =
        json!({"model_id":model,"repo_id":"org/published","source_sha256":"b".repeat(64)});
    assert_eq!(
        app.request("POST", endpoint, Some(body.clone()), &header).0,
        409
    );
    body["source_sha256"] = json!(hash);
    let (status, response) = app.request("POST", endpoint, Some(body.clone()), &header);
    assert_eq!(status, 201, "{response}");
    let job = id(&serde_json::from_str(&response).unwrap()).to_owned();
    let detail = terminal(&app, &job);
    assert_eq!(detail["state"], "succeeded", "{detail}");
    assert_eq!(detail["result"]["runtime_check"]["candidate_ppl"], 3.25);
    assert_eq!(detail["result"]["runtime_check"]["scored_tokens"], 100);
    assert_eq!(
        detail["result"]["runtime_check"]["reference_receipt"],
        json!({"status":"approved","sha256":"c".repeat(64)})
    );
    assert!(
        detail["result"]["runtime_check"]
            .get("private_path")
            .is_none()
    );
    assert!(detail["result"]["override_reason"].is_null());
    let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    for (submission, approved, scored) in [
        ("unapproved", "rejected", 100),
        ("too-short", "approved", 99),
    ] {
        db.execute(
            "UPDATE jobs SET result=json_set(result,'$.reference_receipt.status',?1,'$.scored_tokens',?2) WHERE id=?3",
            (approved, scored, job_id),
        ).unwrap();
        let header = format!("Authorization: Bearer {key}\r\nIdempotency-Key: {submission}\r\n");
        let (status, response) = app.request("POST", endpoint, Some(body.clone()), &header);
        assert_eq!(status, 409, "{response}");
        assert!(response.contains("no passing runtime check"), "{response}");
    }
}

pub(super) fn seed_hf_scratch(
    app: &Fixture,
    id: &str,
    parent: &str,
    worker: &str,
    hash: &str,
    gguf: &str,
    indexed: Option<&str>,
) {
    let root = app.path(&format!("state/scratch/{id}"));
    fs::create_dir_all(&root).unwrap();
    let evidence = indexed.map(|editor| json!({
        "editor":editor,"root_model":parent,"root_sha256":hash,"parent_files":[],"revision_files":[]
    }));
    // The discard reply returns this record, so it must fit the contract.
    let kind = if indexed.is_some() {
        "scratch_indexed_hf"
    } else {
        "scratch"
    };
    let metrics: Vec<Value> = [
        "counterfact_efficacy",
        "counterfact_target_probability",
        "counterfact_target_rank",
        "counterfact_paraphrase",
        "counterfact_paraphrase_probability",
        "counterfact_paraphrase_rank",
        "counterfact_locality_probability",
        "counterfact_locality_rank",
        "zsre_efficacy",
        "zsre_target_probability",
        "zsre_target_rank",
        "zsre_paraphrase",
        "zsre_paraphrase_probability",
        "zsre_paraphrase_rank",
        "zsre_locality_probability",
        "zsre_locality_rank",
        "perplexity",
    ]
    .iter()
    .map(|name| json!({"name":name,"parent":0.5,"child":0.5,"better":"neither"}))
    .collect();
    let row = json!({
        "id":id,"kind":kind,"state":"scratch","sha256":hash,"qualification":"not release-qualified",
        "library_model_id":null,
        "provenance":{"schema":"brewery.scratch-provenance.v1","parent_id":parent,"parent_sha256":hash,
            "revision_id":id,"revision_sha256":hash,"worker":worker,"method":"copy","operations":[],
            "tensors":[],"tool":"fixture","tool_version":"1","runtime_version":"fixture","created_at_ms":1,
            "indexed_hf":evidence},
        "delta":{"schema":"brewery.weight-delta.v1","parent_sha256":hash,"revision_sha256":hash,
                 "changed_tensors":0,"changed_bytes":0,"delta_bytes":0,"delta_sha256":hash},
        "gguf":{"revision_sha256":hash,"sha256":gguf,"converter_version":"fixture","bytes":4,"job_id":"fixture"},
        "check_bundle":{"schema":"brewery.scratch-checks.v1","id":"fixture-bundle","revision_sha256":hash,
            "parent_sha256":hash,"created_at_ms":1,"qualification":"not release-qualified",
            "integrity":{"status":"passed"},"smoke":{"status":"passed"},"behavior":{"status":"passed"},
            "job_refs":[],"measured_job_id":"fixture-runtime","acknowledged_at_ms":null,
            "measured_report":{"schema":"brewery.scratch-behavior.v1","qualification":"not release-qualified",
                "parent_sha256":hash,"revision_sha256":hash,"parent_gguf_sha256":gguf,"revision_gguf_sha256":gguf,
                "runner_sha256":"c".repeat(64),"fixture_sha256":{
                    "counterfact.jsonl":"5aaebce44fb2f53e28b9bbaa97e6563c3b316677ee5ad90933bfa6cb2ed46e00",
                    "zsre.jsonl":"becf61059dc599a5865810d2b574b5d8dbf7c40a6a2947b1700c93eb4627a5a3",
                    "heldout.txt":"9678f9afdc31b2a9be7fec2045997e2360693ee72b893287c0d539983bff4923"},
                "metrics":metrics,"parent_generation":"a","child_generation":"b"}}
    });
    let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    db.execute(
        "INSERT INTO scratch_revisions(id,parent_id,state,body) VALUES (?1,?2,'scratch',?3)",
        (id, parent, row.to_string()),
    )
    .unwrap();
}

#[test]
fn same_hash_private_ggufs_cannot_share_runtime_evidence() {
    use sha2::{Digest, Sha256};
    let mut app = fixture();
    let operator = app.path("operator");
    let key = "e".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    let env = [("BREWERY_HF_OPERATOR_FILE", operator)];
    app.launch_with(&env);
    let parent = app.register("beta", "hf", "/models/root");
    app.stop();
    let scratch = "3a780500-4a28-4c24-bacd-c8e10a98e93b";
    let generation = "d1a19b51-ea33-4ae9-91fa-ce91f0677e8f";
    let producer_a = "22222222-2222-4222-8222-222222222222";
    let producer_b = "33333333-3333-4333-8333-333333333333";
    let producer_c = "44444444-4444-4444-8444-444444444444";
    let digest = "b".repeat(64);
    seed_hf_scratch(
        &app,
        scratch,
        &parent,
        "beta",
        &"a".repeat(64),
        &"f".repeat(64),
        Some(generation),
    );
    let lane = app.path(&format!("state/remote-edit/{generation}/dispatch.json"));
    fs::create_dir_all(lane.parent().unwrap()).unwrap();
    fs::write(lane, "{}").unwrap();
    let transport = json!({"alias":"beta","config":null});
    let binding = format!("{:x}", Sha256::digest(transport.to_string().as_bytes()));
    rusqlite::Connection::open(app.path("state/admin.db")).unwrap().execute(
        "INSERT INTO infra_host_policy(worker,body) VALUES ('beta',?1)",
        [json!({"revision":1,"paused":false,"disabled_jobs":[],"weight_editor":true,"remote_editor":{
            "generation":generation,"directory":"/models","binding":binding
        }}).to_string()],
    ).unwrap();
    let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    // Seed the completed structural stage and, where present, a worker
    // measurement. The controller settles each runtime verdict itself.
    for (label, producer, output, ratio) in [
        ("structural", producer_a, "output-a", None),
        ("passing", producer_b, "output-b", Some(1.2)),
        ("threshold-fail", producer_c, "output-c", Some(24.0)),
    ] {
        let path = format!("/worker/jobs/{producer}/work/converted.gguf");
        db.execute(
            "INSERT INTO jobs(id,state,body,envelope,result) VALUES (?1,'succeeded',?2,'{}',?3)",
            (
                producer,
                json!({"kind":"convert","cancel_requested":false}).to_string(),
                json!({
                    "artifact":{"kind":"gguf","sha256":digest,"path":path}
                })
                .to_string(),
            ),
        )
        .unwrap();
        let verified = format!("{label}-verify");
        let inputs = json!([
            {"id":scratch,"host":"beta","name":"Source","kind":"hf","path":"/models/root"},
            {"id":output,"host":"beta","name":"Output","kind":"gguf","path":path}
        ]);
        db.execute(
            "INSERT INTO jobs(id,state,body,envelope) VALUES (?1,'succeeded',?2,?3)",
            (
                &verified,
                json!({"kind":"verify","input_ids":[scratch,output],"cancel_requested":false})
                    .to_string(),
                json!({"inputs":inputs}).to_string(),
            ),
        )
        .unwrap();
        let mut jobs = json!({"inspect":producer,"convert":producer,"verify":verified});
        let (state, stage, quality, current) = if let Some(ratio) = ratio {
            let runtime = format!("{label}-runtime");
            let options = json!({
                "candidate_sha256":digest,"source_sha256":"a".repeat(64),
                "max_ratio":3.0,"qwen4_export":true
            });
            let reference = json!({
                "status":"approved","basis":"fresh_bf16_export","sha256":"c".repeat(64),
                "ppl":6.0,"max_ppl":1000.0,"ctx":2048,"chunks":16,"scored_tokens":16368,
                "corpus_sha256":"d".repeat(64),"executable_sha256":"e".repeat(64),
                "llama_cpp_revision":brewery_worker::gguf_quality::REVISION
            });
            db.execute(
                "INSERT INTO jobs(id,state,body,envelope,result) VALUES (?1,'succeeded',?2,?3,?4)",
                (&runtime, json!({"id":runtime,"kind":"runtime","host":"beta","state":"succeeded",
                    "progress":"ok","input_ids":[scratch,output],"options":options,
                    "cancel_requested":false,"has_result":true,"created_at":1,"updated_at":1}).to_string(),
                    json!({"kind":"runtime","inputs":inputs,"options":options}).to_string(),
                    json!({"kind":"runtime","host":"beta","backend":"cpu","candidate_sha256":digest,
                        "source_sha256":"a".repeat(64),"reference_sha256":reference["sha256"],
                        "candidate_ppl":6.0 * ratio,"reference_ppl":6.0,"ppl_ratio":ratio,
                        "max_ratio":3.0,"passed":ratio <= 3.0,"release_qualified":false,
                        "candidate_context":4096,"reference_context":4096,
                        "ctx":2048,"chunks":16,"scored_tokens":16368,
                        "corpus_sha256":reference["corpus_sha256"],"executable_sha256":reference["executable_sha256"],
                        "llama_cpp_revision":reference["llama_cpp_revision"],"reference_receipt":reference
                    }).to_string()),
            ).unwrap();
            jobs["runtime"] = json!(runtime);
            ("running", "runtime", "pending", runtime)
        } else {
            ("succeeded", "verify", "not_checked", verified)
        };
        db.execute(
            "INSERT INTO conversions(id,state,current_job,body) VALUES (?1,?2,?3,?4)",
            (label, state, current, json!({
                "id":label,"format":"gguf","host":"beta","state":state,"stage":stage,"quality_status":quality,
                "job_ids":jobs,"input_ids":[scratch],"options":{},
                "cancel_requested":false,"created_at":1,"updated_at":1,"indexed_editor":generation
            }).to_string()),
        ).unwrap();
    }
    drop(db);
    app.launch_with(&env);
    let headers = |id| format!("Authorization: Bearer {key}\r\nIdempotency-Key: {id}\r\n");
    let endpoint = "/api/admin/hf-publish";
    for (label, quality, state) in [
        ("passing", "passed", "succeeded"),
        ("threshold-fail", "failed", "failed"),
    ] {
        let path = format!("/api/conversions/{label}");
        let conversion = wait_for(|| {
            let row = app.json("GET", &path, None, 200);
            (row["state"] != "running").then_some(row)
        });
        assert_eq!(conversion["state"], state, "{conversion}");
        assert_eq!(conversion["quality_status"], quality, "{conversion}");
        assert!(conversion["artifact_model_id"].is_null(), "{conversion}");
        if quality == "failed" {
            assert!(
                conversion["error"]
                    .as_str()
                    .unwrap()
                    .contains("24.0000 exceeds")
            );
        }
    }
    assert_eq!(
        app.json("GET", "/api/models", None, 200)
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let mut body = json!({"model_id":scratch,"source_sha256":digest,"repo_id":"org/fixture"});
    body["producer_job_id"] = json!(producer_c);
    for (key, reason) in [
        ("failed-without-override", None),
        ("failed-with-override", Some("Fixture override")),
    ] {
        let mut request = body.clone();
        if let Some(reason) = reason {
            request["override_reason"] = json!(reason);
        }
        let (status, reply) = app.request("POST", endpoint, Some(request), &headers(key));
        assert_eq!(status, 409, "{reply}");
        assert!(
            reply.contains("measured GGUF runtime gate failed"),
            "{reply}"
        );
    }
    body.as_object_mut().unwrap().remove("producer_job_id");
    let (status, reply) = app.request("POST", endpoint, Some(body.clone()), &headers("ambiguous"));
    assert_eq!(status, 409, "ambiguous same-hash selection: {reply}");
    body["producer_job_id"] = json!(producer_a);
    let (status, reply) = app.request("POST", endpoint, Some(body.clone()), &headers("structural"));
    assert_eq!(
        status, 409,
        "structural output cannot use the other output's pass: {reply}"
    );
    assert!(reply.contains("no passing runtime check"), "{reply}");
    body["override_reason"] = json!("");
    let (status, reply) = app.request("POST", endpoint, Some(body.clone()), &headers("empty"));
    assert_eq!(status, 400, "{reply}");
    body["override_reason"] = json!("Fixture override");
    let (status, reply) = app.request("POST", endpoint, Some(body.clone()), &headers("override"));
    assert_eq!(status, 201, "{reply}");
    let job: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(job["options"]["producer"], producer_a);
    let detail = terminal(&app, id(&job));
    assert_eq!(detail["state"], "succeeded", "{detail}");
    assert!(detail["result"]["runtime_check"].is_null());
    assert_eq!(detail["result"]["override_reason"], "Fixture override");
    body.as_object_mut().unwrap().remove("override_reason");
    body["producer_job_id"] = json!(producer_b);
    let (status, reply) = app.request("POST", endpoint, Some(body), &headers("passing"));
    assert_eq!(status, 201, "{reply}");
    let job: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(job["options"]["producer"], producer_b);
    let detail = terminal(&app, id(&job));
    assert_eq!(detail["state"], "succeeded", "{detail}");
    assert_eq!(detail["result"]["runtime_check"]["ppl_ratio"], 1.2);
    assert!(detail["result"]["override_reason"].is_null());
}

#[test]
fn scratch_measurement_without_a_thresholded_verdict_needs_an_override() {
    let mut app = fixture();
    let operator = app.path("operator");
    let key = "e".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator.clone())]);
    let parent = app.register("beta", "safetensors", "/models/parent.safetensors");
    app.stop();
    let id = "4d2ed704-0eaa-4747-af13-369642336ef9";
    let safe = "a".repeat(64);
    let gguf = "b".repeat(64);
    seed_hf_scratch(&app, id, &parent, "beta", &safe, &gguf, None);
    let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    db.execute("UPDATE scratch_revisions SET body=json_set(body,'$.check_bundle.measured_report.metrics',json(?1)) WHERE id=?2",
        (json!([{"name":"perplexity","parent":2.0,"child":2000.0,"better":"lower"}]).to_string(), id)).unwrap();
    drop(db);
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator)]);
    let path = "/api/admin/hf-publish";
    let header = format!("Authorization: Bearer {key}\r\nIdempotency-Key: exact-runtime-pin\r\n");
    let body = |sha: &str| Some(json!({"model_id":id,"repo_id":"org/fixture","source_sha256":sha}));
    let (status, reply) = app.request("POST", path, body(&safe), &header);
    assert_eq!(status, 409, "{reply}");
    let (status, reply) = app.request("POST", path, body(&gguf), &header);
    assert_eq!(status, 409, "{reply}");
    let mut overridden = body(&gguf).unwrap();
    overridden["override_reason"] = json!("Fixture operator reviewed the regression");
    let (status, reply) = app.request("POST", path, Some(overridden), &header);
    assert_eq!(status, 201, "{reply}");
    let job: Value = serde_json::from_str(&reply).unwrap();
    assert!(job["options"]["runtime_check"].is_null());
}

#[test]
#[ignore = "requires matching brewery-dispatch and brewery-worker beside the controller binary"]
fn scratch_discard_waits_for_a_running_hub_publication() {
    use sha2::{Digest, Sha256};
    use std::path::Path;
    let bins = Path::new(env!("CARGO_BIN_EXE_brewery")).parent().unwrap();
    let mut app = Fixture::new();
    let operator = app.path("operator");
    let key = "d".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    let creds = app.path("credentials");
    fs::create_dir(&creds).unwrap();
    fs::set_permissions(&creds, fs::Permissions::from_mode(0o700)).unwrap();
    let engine = app.path("hold-engine");
    fs::write(
        &engine,
        format!(
            "#!/bin/sh\ncat >/dev/null\ntouch '{}'\nwhile :; do sleep 1; done\n",
            app.path("upload-active").display()
        ),
    )
    .unwrap();
    fs::set_permissions(&engine, fs::Permissions::from_mode(0o700)).unwrap();
    let config = app.path("worker.json");
    let dispatcher = bins.join("brewery-dispatch");
    let worker = bins.join("brewery-worker");
    assert!(dispatcher.is_file() && worker.is_file());
    let private = app.path("state/scratch");
    fs::create_dir_all(&private).unwrap();
    fs::set_permissions(&private, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(app.path("state"), fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(&config, json!({"root":app.path("worker"),"engine":engine,"disk_reserve_bytes":0,
        "hf_publish":{"python":"/bin/false","token_file":creds.join("token"),"max_bytes":1024,"scratch_root":private}
    }).to_string()).unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{"local":true,"worker":worker,
        "config":config,"capabilities":{"publish_hf":true}}}})
        .to_string(),
    )
    .unwrap();
    let env = [
        ("BREWERY_HF_OPERATOR_FILE", operator),
        ("BREWERY_DISPATCH", dispatcher),
    ];
    app.launch_with(&env);
    let parent = app.register("alpha", "safetensors", "/models/parent.safetensors");
    app.stop();
    let id = "a54f0ca9-5999-49bc-b5ba-7e86db7b9ee9";
    let bytes = b"fixture";
    let hash = format!("{:x}", Sha256::digest(bytes));
    seed_hf_scratch(&app, id, &parent, "alpha", &hash, &"a".repeat(64), None);
    fs::write(private.join(id).join("model.safetensors"), bytes).unwrap();
    app.launch_with(&env);
    let header = format!("Authorization: Bearer {key}\r\nIdempotency-Key: busy-publish\r\n");
    let (status, response) = app.request("POST", "/api/admin/hf-publish", Some(json!({
        "model_id":id,"source_sha256":hash,"repo_id":"org/fixture","override_reason":"Fixture check"
    })), &header);
    assert_eq!(status, 201, "{response}");
    let job = serde_json::from_str::<Value>(&response).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    wait_for(|| app.path("upload-active").exists().then_some(()));
    let discard = format!("/api/scratch/{id}/discard");
    let status = app.request("POST", &discard, Some(json!({})), "").0;
    app.cancel(&job);
    app.await_job(&job, |j| j["state"] == "cancelled");
    assert_eq!(
        status, 409,
        "discard completed while the dispatcher held an active upload"
    );
    assert_eq!(app.request("POST", &discard, Some(json!({})), "").0, 200);
}

#[test]
fn hf_download_registers_only_verified_artifacts_and_recovers_without_relaunch() {
    let mut app = fixture();
    fs::write(app.path("hold"), "").unwrap();
    app.launch();
    let source = request(json!({"repo_id":"org/model"}));
    let (status, body) = app.request(
        "POST",
        "/api/jobs",
        Some(source.clone()),
        "Idempotency-Key: hf-whole\r\n",
    );
    assert_eq!(status, 201);
    let whole = id(&serde_json::from_str(&body).unwrap()).to_owned();
    app.await_job(&whole, |job| job["progress"] == "worker progress");
    assert_eq!(library(&app), json!([]));
    app.stop();
    fs::remove_file(app.path("hold")).unwrap();
    app.launch();

    let detail = terminal(&app, &whole);
    assert_eq!(detail["state"], "succeeded");
    let result = &detail["result"];
    assert_eq!(result["revision"], "main");
    assert_eq!(result["commit"], COMMIT);
    assert_eq!(result["repo_id"], "org/model");
    assert_eq!(result["verified"], true);
    let saved = library(&app);
    assert_eq!(saved.as_array().unwrap().len(), 1);
    assert_eq!(saved[0]["id"], result["library_model_id"]);
    assert_eq!(saved[0]["kind"], "hf");
    assert_eq!(saved[0]["host"], "beta");
    assert_eq!(saved[0]["sha256"], result["artifact"]["sha256"]);
    assert_eq!(saved[0]["bytes"], 17);
    assert_eq!(saved[0]["job_id"], whole);
    assert_eq!(saved[0].get("available"), Some(&Value::Null));
    assert_eq!(
        saved[0]["path"],
        format!("/worker/jobs/{whole}/work/download")
    );
    assert_eq!(launches(&app), 1);
    let records = app.model_records();

    app.stop();
    // Simulate a database written by a controller that saved the verified
    // receipt but did not include metadata in its model record.
    let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    db.execute(
        "UPDATE models SET body=json_remove(body,'$.sha256','$.bytes','$.job_id','$.available','$.reason')",
        [],
    )
    .unwrap();
    drop(db);
    app.launch();
    assert_eq!(app.model_records(), records);
    let (status, body) = app.request(
        "POST",
        "/api/jobs",
        Some(source),
        "Idempotency-Key: hf-whole\r\n",
    );
    assert_eq!(status, 200);
    assert_eq!(id(&serde_json::from_str(&body).unwrap()), whole);
    assert_eq!(app.model_records(), records);
    for (filename, kind) in [
        ("quant/model.gguf", "gguf"),
        ("model.safetensors", "safetensors"),
    ] {
        let job = app.enqueue(request(json!({
            "repo_id":"org/model","revision":COMMIT,"filename":filename
        })));
        let detail = terminal(&app, &job);
        assert_eq!(detail["state"], "succeeded");
        assert_eq!(detail["result"]["filename"], filename);
        let id = &detail["result"]["library_model_id"];
        let models = library(&app);
        let registered = models
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == *id)
            .unwrap();
        assert_eq!(registered["kind"], kind);
        assert_eq!(
            registered["path"],
            format!("/worker/jobs/{job}/work/download/{filename}")
        );
    }
    assert_eq!(library(&app).as_array().unwrap().len(), 3);
}

#[test]
fn hf_download_never_registers_a_bad_receipt_or_a_success_racing_cancellation() {
    let mut app = fixture();
    app.launch();
    let body = request(json!({
        "repo_id":"org/model","revision":COMMIT,"filename":"model.gguf"
    }));
    for bad in [
        json!({"verified":false}),
        json!({"repo_id":"org/other"}),
        json!({"revision":"main"}),
        json!({"commit":"main"}),
        json!({"commit":"1111111111111111111111111111111111111111"}),
        json!({"filename":"other.gguf"}),
        json!({"artifact":{"kind":"hf"}}),
        json!({"artifact":{"path":"/worker/jobs/other/work/download/model.gguf"}}),
        json!({"artifact":{"sha256":"missing"}}),
        json!({"artifact":{"bytes":0}}),
        json!({"library_model_id":"worker-cannot-pick-id"}),
    ] {
        fs::write(app.path("hf-receipt-override.json"), bad.to_string()).unwrap();
        let job = app.enqueue(body.clone());
        let detail = terminal(&app, &job);
        assert_eq!(detail["state"], "failed", "{bad}: {detail}");
        assert_eq!(detail["has_result"], false);
        assert!(detail.get("result").is_none());
        assert_eq!(library(&app), json!([]));
    }
    fs::remove_file(app.path("hf-receipt-override.json")).unwrap();
    fs::write(app.path("hold"), "").unwrap();
    fs::write(app.path("hf-races-cancel"), "").unwrap();
    let job = app.enqueue(body);
    app.await_job(&job, |job| job["progress"] == "worker progress");
    app.cancel(&job);
    let detail = terminal(&app, &job);
    assert_eq!(detail["state"], "cancelled");
    assert_eq!(detail["cancel_requested"], true);
    assert!(detail.get("result").is_none());
    assert_eq!(library(&app), json!([]));
}

#[test]
fn hf_download_recovered_missing_job_is_not_relaunched_or_registered() {
    let mut app = fixture();
    fs::write(app.path("hold"), "").unwrap();
    fs::write(app.path("hf-races-cancel"), "").unwrap();
    app.launch();
    let job = app.enqueue(request(json!({"repo_id":"org/model"})));
    app.await_job(&job, |job| job["progress"] == "worker progress");
    app.stop();
    fs::write(app.path(&format!("{job}.forget")), "").unwrap();
    app.launch();
    let detail = terminal(&app, &job);
    assert_eq!(detail["state"], "failed");
    assert!(detail.get("result").is_none());
    assert_eq!(library(&app), json!([]));
    assert_eq!(launches(&app), 1);
}

pub(super) fn launch_backend(app: &mut Fixture) {
    fs::write(app.path("dispatch.json"), r#"{"hosts":{}}"#).unwrap();
    let companion = app.path("dispatch");
    let edit = app.path("weight-edit");
    let tune = app.path("weight-tune");
    for (path, jobs) in [
        (
            &edit,
            json!(["weight_inspect", "weight_propose", "weight_apply"]),
        ),
        (&tune, json!(["weight_tune"])),
    ] {
        let receipt = json!({"schema":"brewery.weight-runtime.v1","jobs":jobs,
            "formats":["hf","safetensors","gguf"],"visual":true,"packed":true});
        fs::write(path, format!("#!/bin/sh\nprintf '%s\\n' '{receipt}'\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    app.launch_with(&[
        ("BREWERY_HF_WORKER", companion.clone()),
        ("BREWERY_HF_ENGINE", companion.clone()),
        ("BREWERY_HF_HFR", companion.clone()),
        ("BREWERY_HF_WEIGHT_EDIT", edit),
        ("BREWERY_HF_WEIGHT_TUNE", tune),
        ("BREWERY_HF_DISPATCH", companion),
    ]);
}

#[test]
fn a_removed_calibration_batch_frees_its_place_under_the_limit() {
    let mut app = Fixture::new();
    launch_backend(&mut app);
    let batch = |n: usize| json!({"name":format!("b{n}"),"activations":[[n]],"targets":[[1]]});
    let route = "/api/models/weight-calibration";
    let first = app.json("POST", route, Some(batch(0)), 201);
    for n in 1..128 {
        app.json("POST", route, Some(batch(n)), 201);
    }
    app.json("POST", route, Some(batch(128)), 409);
    let (status, _) = app.request("DELETE", &format!("/api/models/{}", id(&first)), None, "");
    assert_eq!(status, 204);
    app.json("POST", route, Some(batch(128)), 201);
}
