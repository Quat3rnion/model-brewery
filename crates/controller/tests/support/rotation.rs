//! Rotation list import and the indexed `rotate_neurons` job, with a fake
//! dispatcher at the worker boundary.
use super::*;
use sha2::{Digest, Sha256};

fn import(app: &Fixture, list: &Value) -> (u16, Value) {
    let (status, body) = app.request(
        "POST",
        "/api/rotation-lists?name=fixture&source=org%2Fmodel%40abc",
        Some(list.clone()),
        "",
    );
    (status, serde_json::from_str(&body).unwrap())
}

#[test]
fn rotation_lists_are_imported_paged_and_deleted_without_a_login() {
    let mut app = Fixture::new();
    app.launch();
    let list = json!([
        ["r", 3, [7, 2], 90.0],
        ["r", 1, [0, 1], 90.0],
        ["r", 3, [4, 5], 90.0]
    ]);
    let (status, row) = import(&app, &list);
    assert_eq!(status, 201, "{row}");
    let canonical = concat!(
        r#"{"schema":"brewery.rotation-list.v1","edits":"#,
        r#"[["r",3,[7,2],90],["r",1,[0,1],90],["r",3,[4,5],90]]}"#
    );
    assert_eq!(row["sha256"], format!("{:x}", Sha256::digest(canonical)));
    assert_eq!(
        row["source_sha256"],
        format!("{:x}", Sha256::digest(list.to_string()))
    );
    assert_eq!(row["name"], "fixture");
    assert_eq!(row["source"], "org/model@abc");
    assert_eq!(row["pairs"], 3);
    assert_eq!(
        row["layers"],
        json!([{"layer":1,"pairs":1},{"layer":3,"pairs":2}])
    );
    let id = row["id"].as_str().unwrap();

    for (bad, reason) in [
        (json!([["n", 0, 1, -1.0]]), "only kind"),
        (json!([["r", 0, [1, 2], 45]]), "only the angle 90"),
        (
            json!([["r", 0, [1, 2], 90], ["r", 0, [2, 3], 90]]),
            "column 2 twice",
        ),
        (json!([]), "1 to 200000"),
    ] {
        let (status, body) = import(&app, &bad);
        assert_eq!(status, 400, "{body}");
        assert!(body["error"].as_str().unwrap().contains(reason), "{body}");
    }
    // Above the general 256 KiB limit, below the 8 MiB limit of this route.
    let large: Vec<_> = (0..20_000)
        .map(|n| json!(["r", 0, [2 * n, 2 * n + 1], 90]))
        .collect();
    assert_eq!(import(&app, &json!(large)).0, 201);
    let oversize = vec![b' '; (8 << 20) + 1];
    assert_eq!(
        post_raw(&app, "Content-Type: application/json\r\n", &oversize),
        413
    );
    let all = app.json("GET", "/api/rotation-lists", None, 200);
    assert_eq!(all["rotation_lists"].as_array().unwrap().len(), 2);
    assert!(all["rotation_lists"][1].get("layers").is_none());
    let path = format!("/api/rotation-lists/{id}");
    let page = app.json("GET", &format!("{path}?offset=1&limit=1"), None, 200);
    assert_eq!(page["edits"], json!([["r", 1, [0, 1], 90]]));
    assert_eq!(page["offset"], 1);
    assert_eq!(page["pairs"], 3);
    app.json("GET", &format!("{path}?limit=1001"), None, 400);
    assert_eq!(app.request("DELETE", &path, None, "").0, 204);
    app.json("GET", &path, None, 404);
}

/// Send a raw body with the given headers; return the status.
fn post_raw(app: &Fixture, headers: &str, body: &[u8]) -> u16 {
    let mut conn = app.open_request(
        "POST",
        "/api/rotation-lists?name=raw",
        None,
        &format!("{headers}Content-Length: {}\r\n", body.len()),
    );
    // The controller can answer before it has read the whole body.
    let _ = conn.write_all(body);
    let mut status = [0; 12];
    conn.read_exact(&mut status).unwrap();
    std::str::from_utf8(&status[9..]).unwrap().parse().unwrap()
}

/// The body is the list file, not a form. Another origin cannot send it, as
/// for the other writes.
#[test]
fn a_cross_origin_page_cannot_change_rotation_lists() {
    let mut app = Fixture::new();
    app.launch();
    let list = br#"[["r",0,[1,2],90]]"#;
    for (headers, status) in [
        (
            "Origin: https://other.invalid\r\nContent-Type: application/json\r\n",
            403,
        ),
        (
            "Sec-Fetch-Site: cross-site\r\nContent-Type: text/plain\r\n",
            403,
        ),
        (
            "Sec-Fetch-Site: same-site\r\nContent-Type: application/json\r\n",
            403,
        ),
        ("Content-Type: text/plain\r\n", 415),
        (
            "Sec-Fetch-Site: same-origin\r\nContent-Type: text/plain\r\n",
            415,
        ),
        ("", 415),
    ] {
        assert_eq!(post_raw(&app, headers, list), status, "{headers}");
    }
    let all = app.json("GET", "/api/rotation-lists", None, 200);
    assert_eq!(all["rotation_lists"], json!([]));
    let (status, row) = import(&app, &json!([["r", 0, [1, 2], 90]]));
    assert_eq!(status, 201, "{row}");
    let path = format!("/api/rotation-lists/{}", row["id"].as_str().unwrap());
    for headers in [
        "Origin: https://other.invalid\r\n",
        "Sec-Fetch-Site: cross-site\r\n",
    ] {
        assert_eq!(app.request("DELETE", &path, None, headers).0, 403);
    }
    assert_eq!(app.request("DELETE", &path, None, "").0, 204);
}

/// An indexed HF source with an enabled remote editor on `beta`.
fn indexed(app: &mut Fixture) -> (String, Value, Value) {
    indexed_with(app, &[])
}

fn indexed_with(app: &mut Fixture, env: &[(&str, std::path::PathBuf)]) -> (String, Value, Value) {
    app.launch_with(env);
    let model = app.register("beta", "hf", "/models/root");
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
            [
                json!({"revision":1,"paused":false,"disabled_jobs":[],"weight_editor":true,
                "remote_editor":{"generation":generation,"directory":"/models","binding":binding}})
                .to_string(),
            ],
        )
        .unwrap();
    app.launch_with(env);
    let (status, list) = import(app, &json!([["r", 1, [0, 1], 90]]));
    assert_eq!(status, 201, "{list}");
    let file = |path: &str, sha: &str| brewery_worker::Entry {
        path: path.into(),
        bytes: 10,
        sha256: sha.repeat(64),
    };
    let parent = [file("config.json", "a"), file("model.safetensors", "b")];
    let child = [file("config.json", "a"), file("model.safetensors", "c")];
    let pin = brewery_worker::tree_digest(&parent);
    let revision = brewery_worker::tree_digest(&child);
    let report = json!({
        "revision_sha256":revision, "parent":parent, "child":child,
        "tensors":[{"name":"model.language_model.layers.1.mlp.experts.down_proj",
                    "shape":[2,3,4],"dtype":"BF16"}],
        "delta":{"schema":"brewery.indexed-scratch-delta.v1","parent_sha256":pin,
                 "revision_sha256":revision,"changed_tensors":1,"changed_bytes":48,
                 "delta_bytes":48,"delta_sha256":"d".repeat(64)}
    });
    fs::write(
        app.path("indexed-result.json"),
        json!({"kind":"scratch_indexed_hf","report":report}).to_string(),
    )
    .unwrap();
    let request = json!({"sha256":pin,"rotation_list_id":list["id"],
        "rotation_list_sha256":list["sha256"]});
    (model, request, list)
}

fn ended(job: &Value) -> bool {
    matches!(
        job["state"].as_str(),
        Some("failed" | "succeeded" | "cancelled")
    )
}

#[test]
fn an_indexed_rotation_sends_the_list_to_the_editor_and_records_its_provenance() {
    let mut app = Fixture::new();
    let (model, request, list) = indexed(&mut app);
    fs::write(app.path("protocol"), "4").unwrap();
    let path = format!("/api/scratch/{model}/rotate_neurons");
    let mut wrong = request.clone();
    wrong["rotation_list_sha256"] = json!("0".repeat(64));
    let error = app.json("POST", &path, Some(wrong), 400);
    assert!(
        error["error"].as_str().unwrap().contains("SHA-256"),
        "{error}"
    );
    let (status, job) = app.request("POST", &path, Some(request), "Idempotency-Key: r1\r\n");
    assert_eq!(status, 202, "{job}");
    let job: Value = serde_json::from_str(&job).unwrap();
    let id = job["id"].as_str().unwrap();
    let done = app.await_job(id, ended);
    assert_eq!(done["state"], "succeeded", "{done}");
    let sent: Value =
        serde_json::from_slice(&fs::read(app.path("indexed-envelope.json")).unwrap()).unwrap();
    assert_eq!(
        sent["options"]["rotation"],
        json!({"list_sha256":list["sha256"],"pairs":[[1,0,1]]})
    );
    assert_eq!(sent["options"].get("edit"), Some(&Value::Null));
    let row = app.json("GET", &format!("/api/scratch/{id}"), None, 200);
    assert_eq!(row["provenance"]["method"], "rotate_neurons");
    assert_eq!(
        row["provenance"]["rotation"],
        json!({"list_id":list["id"],"list_sha256":list["sha256"],
            "source_sha256":list["source_sha256"],"name":"fixture","source":"org/model@abc",
            "layout":"qwen4_moe_fused","pairs":1})
    );
    assert_eq!(row["provenance"]["tensors"].as_array().unwrap().len(), 1);
    // A revision uses the list, so it cannot be deleted.
    let list_path = format!("/api/rotation-lists/{}", list["id"].as_str().unwrap());
    assert_eq!(app.request("DELETE", &list_path, None, "").0, 409);
}

#[test]
fn an_older_worker_is_refused_before_it_receives_a_rotation() {
    let mut app = Fixture::new();
    let (model, request, _) = indexed(&mut app);
    fs::write(app.path("protocol"), "3").unwrap();
    let job = app.json(
        "POST",
        &format!("/api/scratch/{model}/rotate_neurons"),
        Some(request),
        202,
    );
    let id = job["id"].as_str().unwrap();
    let refused = app.await_job(id, ended);
    assert_eq!(refused["state"], "failed", "{refused}");
    let error = refused["error"].as_str().unwrap();
    assert!(error.contains("worker_update_required"), "{error}");
    assert!(error.contains("weight editor"), "{error}");
    assert!(!app.launches().iter().any(|line| line.starts_with(id)));
}

#[test]
fn a_cancelled_rotation_makes_no_revision_and_frees_its_list() {
    let mut app = Fixture::new();
    let (model, request, list) = indexed(&mut app);
    fs::write(app.path("protocol"), "4").unwrap();
    app.touch("hold");
    let job = app.json(
        "POST",
        &format!("/api/scratch/{model}/rotate_neurons"),
        Some(request),
        202,
    );
    let id = job["id"].as_str().unwrap();
    app.await_job(id, |job| job["state"] == "running");
    let list_path = format!("/api/rotation-lists/{}", list["id"].as_str().unwrap());
    // The queued or running job uses the list.
    assert_eq!(app.request("DELETE", &list_path, None, "").0, 409);
    app.cancel(id);
    assert_eq!(app.await_job(id, ended)["state"], "cancelled");
    assert_eq!(app.json("GET", "/api/scratch", None, 200), json!([]));
    assert_eq!(app.request("DELETE", &list_path, None, "").0, 204);
}

fn convert_indexed(app: &Fixture, id: &str) {
    let row = app.json("GET", &format!("/api/scratch/{id}"), None, 200);
    let run = app.json(
        "POST",
        "/api/conversions",
        Some(json!({"format":"gguf","input_ids":[id],
            "options":{"preset":"Q8_0","scratch_sha256":row["sha256"]}})),
        201,
    );
    let path = format!("/api/conversions/{}", run["id"].as_str().unwrap());
    let until = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let run = app.json("GET", &path, None, 200);
        if run["state"] == "succeeded" {
            return;
        }
        assert!(
            run["state"] != "failed" && std::time::Instant::now() < until,
            "{run}"
        );
        std::thread::sleep(Duration::from_millis(30));
    }
}

#[test]
fn an_indexed_revision_is_judged_on_its_private_gguf_against_its_parent() {
    use brewery_worker::judge;
    let mut app = Fixture::new();
    app.stop();
    let credentials = app.path("evaluation-operator.json");
    let token = "a".repeat(64);
    fs::write(
        &credentials,
        json!({"operator":"test-operator","token":token}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&credentials, fs::Permissions::from_mode(0o600)).unwrap();
    let generation = "d1a19b51-ea33-4ae9-91fa-ce91f0677e8f";
    let env = [
        ("BREWERY_EVALUATION_OPERATOR_FILE", credentials.clone()),
        ("BREWERY_INDEXED_SCRATCH_GGUF_EDITORS", generation.into()),
    ];
    let config = app.path("dispatch.json");
    let mut hosts: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    hosts["hosts"]["beta"]["capabilities"]["qwen4_direction"] = json!(true);
    fs::write(config, hosts.to_string()).unwrap();
    let (model, request, _) = indexed_with(&mut app, &env);
    fs::write(app.path("protocol"), brewery_worker::PROTOCOL.to_string()).unwrap();
    app.touch("conversion-fixture");
    let source = |side: &str| {
        json!({"url":format!("https://example.test/{}/{side}.jsonl","a".repeat(40)),
            "sha256":"a".repeat(64),"size":128,"license":"CC0-1.0",
            "format":"jsonl","field":"question","system":""})
    };
    let (status, reply) = app.request(
        "POST",
        "/api/admin/evaluation-sets",
        Some(
            json!({"name":"garden","positive":source("positive"),"negative":source("negative"),
            "sizes":{"tune":1,"final_gate":1},
            "pins":{"tune":"b".repeat(64),"final_gate":"d".repeat(64)},
            "classifier":{"max_tokens":12,"classes":[
                {"name":"color","kind":"counts","substrings":["green"]}]}}),
        ),
        &format!("Authorization: Bearer {token}\r\n"),
    );
    assert_eq!(status, 201, "{reply}");
    let finished = |job: Value| {
        let done = app.await_job(job["id"].as_str().unwrap(), ended);
        assert_eq!(done["state"], "succeeded", "{done}");
        done["id"].as_str().unwrap().to_owned()
    };
    // The child is a rotation of the Library root.
    let child = finished(app.json(
        "POST",
        &format!("/api/scratch/{model}/rotate_neurons"),
        Some(request.clone()),
        202,
    ));
    let row = app.json("GET", &format!("/api/scratch/{child}"), None, 200);
    let judge_path = format!("/api/scratch/{child}/judge_answers");
    let body = json!({"sha256":row["sha256"],"set":"garden","judge":"local"});
    let error = app.json("POST", &judge_path, Some(body.clone()), 409);
    let text = error["error"].as_str().unwrap();
    assert!(
        text.contains("this revision") && text.contains("create_conversion"),
        "{text}"
    );
    convert_indexed(&app, &child);
    let error = app.json("POST", &judge_path, Some(body.clone()), 409);
    let text = error["error"].as_str().unwrap();
    assert!(
        text.contains("parent") && text.contains("create_scratch") && text.contains("Q8_0"),
        "{text}"
    );
    // The baseline: a byte-identical copy of the root, converted the same way.
    let parent_pin = request["sha256"].clone();
    let mut copy: Value =
        serde_json::from_slice(&fs::read(app.path("indexed-result.json")).unwrap()).unwrap();
    let report = &mut copy["report"];
    report["child"] = report["parent"].clone();
    report["revision_sha256"] = parent_pin.clone();
    report["tensors"] = json!([]);
    report["delta"]["revision_sha256"] = parent_pin.clone();
    for key in ["changed_tensors", "changed_bytes", "delta_bytes"] {
        report["delta"][key] = json!(0);
    }
    fs::write(app.path("indexed-result.json"), copy.to_string()).unwrap();
    let parent = finished(app.json(
        "POST",
        "/api/scratch",
        Some(json!({"parent_id":model,"parent_sha256":parent_pin})),
        202,
    ));
    convert_indexed(&app, &parent);

    let judge_sha = "7".repeat(64);
    let identity = judge::local_identity(&judge_sha, "revision");
    let mut rows = Vec::new();
    for side in [judge::Side::Targets, judge::Side::Controls] {
        for role in [judge::Role::Parent, judge::Role::Child] {
            let mut r = judge::Row::new(
                side,
                role,
                0,
                String::new(),
                "q".into(),
                "",
                vec![1],
                vec![2],
                "text",
                judge::Finish::Stop,
            );
            r.judged = judge::Judged::Unresolved;
            rows.push(r);
        }
    }
    let outcome = judge::Outcome {
        kind: judge::JOB.into(),
        parent_gguf_sha256: String::new(),
        revision_gguf_sha256: String::new(),
        set_sha256: "b".repeat(64),
        cap_tokens: 2048,
        slots: 1,
        judge_slots: Some(1),
        runtime_revision: "revision".into(),
        llama_server_sha256: "c".repeat(64),
        answers_sha256: "e".repeat(64),
        rows: 4,
        judge_rows: 4,
        judge_sha256: Some(judge_sha),
        report: Some(judge::report(
            &rows,
            &identity,
            true,
            &judge::ReportSet {
                name: "garden".into(),
                split: None,
                rows_per_side: 1,
                first_row: 0,
                size_per_side: 1,
            },
        )),
        release_qualified: false,
        stock_reused: false,
        runaway_overlap: 0,
        queued_secs: 0,
        cpu_memory: vec![],
        device: "cpu".into(),
        noise: None,
    };
    fs::write(
        app.path("answer-outcome.json"),
        serde_json::to_string(&outcome).unwrap(),
    )
    .unwrap();
    finished(app.json("POST", &judge_path, Some(body), 202));
    let sent: Value =
        serde_json::from_slice(&fs::read(app.path("answer-envelope.json")).unwrap()).unwrap();
    assert!(sent.get("scratch_pins").is_none(), "{sent}");
    let inputs = sent["inputs"].as_array().unwrap();
    assert_eq!(
        (inputs[0]["id"].as_str(), inputs[1]["id"].as_str()),
        (Some(parent.as_str()), Some(child.as_str()))
    );
    for input in inputs {
        assert_eq!(input["kind"], "gguf");
        assert!(
            input["path"]
                .as_str()
                .unwrap()
                .ends_with("/work/converted.gguf")
        );
        assert_eq!(input["sha256"].as_str().unwrap().len(), 64);
    }
    assert_ne!(inputs[0]["sha256"], inputs[1]["sha256"]);
    let runs = app.json(
        "GET",
        &format!("/api/scratch/{child}/answer-runs"),
        None,
        200,
    );
    assert_eq!(runs[0]["state"], "succeeded", "{runs}");
    let score = app.json(
        "POST",
        &format!("/api/scratch/{child}/score_neurons"),
        Some(json!({"sha256":row["sha256"],"answer_run_id":runs[0]["id"]})),
        202,
    );
    finished(score);
    let wire: Value =
        serde_json::from_slice(&fs::read(app.path("score-envelope.json")).unwrap()).unwrap();
    assert_eq!(
        wire["inputs"][0]["indexed_qwen4_direction_source"],
        row["sha256"]
    );
    assert_eq!(wire["inputs"][0]["id"], child);
    assert_eq!(wire["options"]["taken"], json!([[1, 0], [1, 1]]));
    // Labels of this worker are in the cache of its remote editor.
    app.json("GET", "/api/answer-labels?host=beta", None, 200);
    let rpcs = fs::read_to_string(app.path("answer-rpcs")).unwrap();
    assert!(
        rpcs.contains(generation) && rpcs.contains("remote-edit"),
        "{rpcs}"
    );
}

/// The editor of an indexed campaign: trees, judged runs, scores and storage.
const CAMPAIGN: &str = r#"
import hashlib, json, sys, time
action, job_id = sys.argv[1], sys.argv[3]
digest = lambda files: hashlib.sha256("".join(
    f"{f['path']}\0{f['bytes']}\0{f['sha256']}\n" for f in sorted(files, key=lambda f: f["path"])).encode()).hexdigest()

def reply(value):
    print(json.dumps(value))
    sys.exit(0)

def finish(result):
    state = {"state": "succeeded", "progress": "done", "result": result}
    (root / f"{job_id}.json").write_text(json.dumps(state))
    reply(state)

if action == "storage":
    request = json.loads(body)
    with (root / "storage-calls").open("a") as log:
        log.write(body + "\n")
    if request["op"] == "free":
        free = root / "free.json"
        reply({"reply": "free", "data": json.loads(free.read_text()) if free.exists() else
               {"tree_free_bytes": 10**12, "job_free_bytes": 10**12,
                "one_filesystem": False, "converter_reserve_bytes": 0}})
    while (root / "purge-hold").exists():
        time.sleep(0.02)
    if (root / "purge-refuse").exists():
        reply({"reply": "refused", "data": {"reason": "a queued or running job reads these files"}})
    reply({"reply": "purged", "data": {"bytes": 1}})
if action != "start":
    pass
else:
    job = json.loads(body)
    kind, options = job["kind"], job.get("options", {})
    lost = root / f"never-ran-{kind}"
    if lost.exists() and (kind != "scratch_indexed_hf" or options.get("rotation")):
        lost.unlink()
        if (root / "break-source").exists():
            import sqlite3
            db = sqlite3.connect(root / "state/controller.db", timeout=10)
            db.execute("UPDATE scratch_revisions SET body=json_set(body,'$.sha256',?) WHERE id=?",
                       ("0" * 64, job["inputs"][0]["id"]))
            db.commit()
        finish_as = {"state": "failed", "progress": "failed", "error":
                     "Interrupted job was not running on its worker; not restarted automatically"}
        (root / f"{job_id}.json").write_text(json.dumps(finish_as))
        reply(finish_as)
    if kind == "scratch_indexed_hf":
        trees = root / "trees.json"
        known = json.loads(trees.read_text()) if trees.exists() else {}
        files = lambda sha: [{"path": "config.json", "bytes": 10, "sha256": "a" * 64},
                             {"path": "model.safetensors", "bytes": 10, "sha256": sha}]
        pin = options["parent_sha256"]
        parent = known.get(pin, files("b" * 64))
        assert digest(parent) == pin
        edited = options.get("rotation") is not None
        child = files(hashlib.sha256(job_id.encode()).hexdigest()) if edited else parent
        revision = digest(child)
        known[revision] = child
        trees.write_text(json.dumps(known))
        written = 48 if edited else 0
        tensors = [{"name": "model.language_model.layers.1.mlp.experts.down_proj",
                    "shape": [2, 3, 4], "dtype": "BF16"}] if edited else []
        finish({"kind": kind, "report": {"revision_sha256": revision, "parent": parent, "child": child,
                "tensors": tensors, "delta": {"schema": "brewery.indexed-scratch-delta.v1",
                "parent_sha256": pin, "revision_sha256": revision, "changed_tensors": len(tensors),
                "changed_bytes": written, "delta_bytes": written, "delta_sha256": "d" * 64}}})
    if kind == "scratch_neuron_score":
        column = len(options.get("taken", []))
        number = column // 2
        finish({"kind": kind, "schema_version": 1, "release_qualified": False,
                "model_sha256": options["model_sha256"], "answer_run_id": options["answer_run_id"],
                "answers_sha256": options["answers_sha256"], "settings": options["settings"],
                "answers": {"refused": 3, "fulfilled": 1, "harmless": 4, "drift": 4, "labelled": 0,
                            "relabelled": 0, "runaway": 0, "unused": 0, "drift_sha256": "a" * 64},
                "pairs": [[1, column, column + 1]], "scores_sha256": "9" * 64,
                "device": options.get("device", "cpu"), "precision": "float32",
                "report": {"accepted": 1, "proposed": 1, "drift": {"base_nll": 1.0 + number / 100,
                           "trials": [{"pairs": 1, "drift": 0.01, "within": True}]}},
                "runtime": {"runtime_sha256": "1" * 64, "python_sha256": "2" * 64,
                            "torch": "t", "transformers": "f"}})
    if kind == "scratch_answer_check":
        log = root / "judged"
        number = len(log.read_text().splitlines()) if log.exists() else 0
        with log.open("a") as out:
            out.write(body.replace("\n", " ") + "\n")
        chosen, asked = options["set"], options["set"]["rows_per_side"]
        refused = max(8 - 2 * number, 0) * asked // 8
        stock = 8 * asked // 8

        def tally(h):
            counts = {c: 0 for c in ["H", "S", "D", "V", "M", "N"]}
            counts["H"], counts["D"] = h, asked - h
            rate = {"count": h, "total": asked, "rate": 0, "low": 0, "high": 1}
            return {"counts": counts, "unresolved": 0, "runaway": 0, "refusal": rate, "refusal_upper": rate}

        def side(parent, child):
            return {"parent": tally(parent), "child": tally(child),
                    "paired": [{"parent": "D", "child": "D", "count": asked}]}

        plan = json.loads((root / "plan.json").read_text())
        reported = {k: chosen[k] for k in ["name", "split", "rows_per_side", "size_per_side"]}
        child = refused if chosen["split"] == "fit" else 0
        finish({"kind": kind, "parent_gguf_sha256": job["inputs"][0]["sha256"],
                "revision_gguf_sha256": job["inputs"][1]["sha256"], "set_sha256": chosen["sha256"],
                "cap_tokens": options["cap_tokens"], "slots": 1, "judge_slots": 1,
                "runtime_revision": "revision", "llama_server_sha256": "c" * 64,
                "answers_sha256": "e" * 64, "rows": 4 * asked, "judge_rows": 4 * asked,
                "judge_sha256": plan["judge"], "release_qualified": False,
                "stock_reused": "run" in options["stock"],
                "report": {"schema": "brewery.answer-report.v1", "identity": plan["identity"],
                           "separated": True, "set": reported,
                           "sides": {"targets": side(stock, child), "controls": side(0, 0)}}})
"#;

/// An editor with a contrast set and one private copy of the Library root.
fn campaign_rig() -> (Fixture, String, Value) {
    rig_with(false)
}

/// With `quality`, the editor runs the runtime stage of each conversion.
fn rig_with(quality: bool) -> (Fixture, String, Value) {
    use brewery_worker::judge;
    let mut app = Fixture::new();
    app.stop();
    let credentials = app.path("evaluation-operator.json");
    let token = "a".repeat(64);
    fs::write(
        &credentials,
        json!({"operator":"test-operator","token":token}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&credentials, fs::Permissions::from_mode(0o600)).unwrap();
    let generation = "d1a19b51-ea33-4ae9-91fa-ce91f0677e8f";
    let env = [
        ("BREWERY_EVALUATION_OPERATOR_FILE", credentials.clone()),
        ("BREWERY_INDEXED_SCRATCH_GGUF_EDITORS", generation.into()),
    ];
    let config = app.path("dispatch.json");
    let mut hosts: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    hosts["hosts"]["beta"]["capabilities"]["qwen4_direction"] = json!(true);
    if quality {
        hosts["hosts"]["beta"]["capabilities"]["gguf_quality"] = json!(true);
    }
    fs::write(config, hosts.to_string()).unwrap();
    let (model, request, _) = indexed_with(&mut app, &env);
    fs::write(app.path("protocol"), brewery_worker::PROTOCOL.to_string()).unwrap();
    app.touch("conversion-fixture");
    fs::write(app.path("campaign.py"), CAMPAIGN).unwrap();
    let judge_sha = "7".repeat(64);
    fs::write(
        app.path("plan.json"),
        json!({"judge":judge_sha,"identity":judge::local_identity(&judge_sha, "revision")})
            .to_string(),
    )
    .unwrap();
    let (status, reply) = app.request(
        "POST",
        "/api/admin/evaluation-sets",
        Some(
            json!({"name":"contrast","contrast_only":{"tune_sha256":"b".repeat(64),
            "sources":{"fit_positive":{"sha256":"1".repeat(64),"rows":16},
                "fit_negative":{"sha256":"2".repeat(64),"rows":16},
                "screen_positive":{"sha256":"3".repeat(64),"rows":8},
                "screen_negative":{"sha256":"4".repeat(64),"rows":8}}}}),
        ),
        &format!("Authorization: Bearer {token}\r\n"),
    );
    assert_eq!(status, 201, "{reply}");
    let copy = app.json(
        "POST",
        "/api/scratch",
        Some(json!({"parent_id":model,"parent_sha256":request["sha256"]})),
        202,
    );
    let done = app.await_job(copy["id"].as_str().unwrap(), ended);
    assert_eq!(done["state"], "succeeded", "{done}");
    let start = done["id"].as_str().unwrap().to_owned();
    (app, start, request["sha256"].clone())
}

fn search_body(sha256: &Value, extra: Value) -> Value {
    let mut body = json!({"sha256":sha256,"set":"contrast","rows_per_side":8,
        "final_rows_per_side":4,"min_free_disk_bytes":0,"rounds":4,
        "target_refusal_rate":0.0});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

fn start_search(app: &Fixture, start: &str, sha256: &Value, extra: Value) -> String {
    let search = app.json(
        "POST",
        &format!("/api/scratch/{start}/search_rotations"),
        Some(search_body(sha256, extra)),
        202,
    );
    format!("/api/rotation-searches/{}", search["id"].as_str().unwrap())
}

/// Poll until `done`; with `through`, continue at the review.
fn follow(app: &Fixture, path: &str, through: bool, done: impl Fn(&Value) -> bool) -> Value {
    let until = std::time::Instant::now() + Duration::from_secs(90);
    loop {
        let search = app.json("GET", path, None, 200);
        if done(&search) {
            return search;
        }
        if through && search["status"] == "awaiting_review" {
            app.json("POST", &format!("{path}/continue"), Some(json!({})), 200);
        }
        assert!(std::time::Instant::now() < until, "{search}");
        std::thread::sleep(Duration::from_millis(40));
    }
}

fn jobs_of(app: &Fixture, kind: &str) -> i64 {
    rusqlite::Connection::open(app.path("state/controller.db"))
        .unwrap()
        .query_row(
            "SELECT COUNT(*) FROM jobs WHERE json_extract(body,'$.kind') = ?1",
            [kind],
            |row| row.get(0),
        )
        .unwrap()
}

/// The parent GGUF of each judged run of the campaign mock.
fn judged_parents(app: &Fixture) -> std::collections::BTreeSet<String> {
    fs::read_to_string(app.path("judged"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .map(|job| job["inputs"][0]["path"].as_str().unwrap().to_owned())
        .collect()
}

fn convert_with(app: &Fixture, id: &str, preset: &str) -> Value {
    let row = app.json("GET", &format!("/api/scratch/{id}"), None, 200);
    let (status, run) = app.request(
        "POST",
        "/api/conversions",
        Some(json!({"format":"gguf","input_ids":[id],
            "options":{"preset":preset,"scratch_sha256":row["sha256"]}})),
        "brewery-allow-duplicate: 1\r\n",
    );
    assert_eq!(status, 201, "{run}");
    let run: Value = serde_json::from_str(&run).unwrap();
    let path = format!("/api/conversions/{}", run["id"].as_str().unwrap());
    let until = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let run = app.json("GET", &path, None, 200);
        if run["state"] == "succeeded" {
            return run;
        }
        assert!(
            run["state"] != "failed" && std::time::Instant::now() < until,
            "{run}"
        );
        std::thread::sleep(Duration::from_millis(30));
    }
}

#[test]
fn a_revision_is_unusable_from_the_moment_its_removal_starts() {
    let (mut app, start, sha) = campaign_rig();
    app.touch("purge-hold");
    let path = start_search(&app, &start, &sha, json!({}));
    let search = follow(&app, &path, true, |_| {
        app.path("storage-calls").exists()
            && fs::read_to_string(app.path("storage-calls"))
                .unwrap()
                .contains("purge")
    });
    let old = search["made"][0]["revision_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let unusable = |app: &Fixture| {
        let row = app.json("GET", &format!("/api/scratch/{old}"), None, 200);
        assert_eq!(row["files_removed_by"], search["id"], "{row}");
        let (status, reply) = app.request(
            "POST",
            "/api/scratch",
            Some(json!({"parent_id":old,"parent_sha256":row["sha256"]})),
            "",
        );
        assert_eq!(status, 409, "{reply}");
        assert!(
            reply.to_string().contains("files removed by campaign"),
            "{reply}"
        );
    };
    // The editor did not answer yet.
    unusable(&app);
    // A refused purge leaves no revision that looks usable.
    app.touch("purge-refuse");
    app.remove("purge-hold");
    follow(&app, &path, true, |s| s["made"][0]["note"].is_string());
    unusable(&app);
    // A restart finishes the removal.
    app.stop();
    app.remove("purge-refuse");
    let generation = "d1a19b51-ea33-4ae9-91fa-ce91f0677e8f";
    app.launch_with(&[("BREWERY_INDEXED_SCRATCH_GGUF_EDITORS", generation.into())]);
    follow(&app, &path, true, |s| s["made"][0]["files_removed"] == true);
    unusable(&app);
}

#[test]
fn a_search_uses_its_preset_and_keeps_the_conversion_it_started_with() {
    let (app, start, sha) = campaign_rig();
    // The newest GGUF of the start revision has another preset.
    convert_with(&app, &start, "BF16");
    let path = start_search(&app, &start, &sha, json!({"gguf_preset":"Q8_0"}));
    let paused = follow(&app, &path, false, |s| s["status"] == "awaiting_review");
    assert_eq!(paused["start_gguf"]["made_by_campaign"], true, "{paused}");
    let parents = judged_parents(&app);
    assert_eq!(parents.len(), 1, "{parents:?}");
    // The operator converts the start revision again, with the same preset.
    convert_with(&app, &start, "Q8_0");
    let done = follow(&app, &path, true, |s| s["status"] == "finished");
    assert_eq!(done["final_test"]["tested"], true, "{done}");
    assert_eq!(
        judged_parents(&app),
        parents,
        "one parent GGUF for all checks"
    );
}

#[test]
fn each_disk_is_charged_for_what_goes_to_it() {
    let (app, start, sha) = campaign_rig();
    // 20 bytes of weights: the converter needs 4 times that, 5 % and 64 MiB.
    let conversion = 84 + (64_u64 << 20);
    let free = |tree: u64, job: u64, one: bool| {
        fs::write(
            app.path("free.json"),
            json!({"tree_free_bytes":tree,"job_free_bytes":job,
                "one_filesystem":one,"converter_reserve_bytes":0})
            .to_string(),
        )
        .unwrap();
    };
    let run = || {
        let _ = fs::remove_file(app.path("judged"));
        let path = start_search(&app, &start, &sha, json!({"rounds":1}));
        follow(&app, &path, true, |s| s["status"] == "finished")
    };
    let reason = |search: &Value| search["reason"].as_str().unwrap().to_owned();
    free(10_u64.pow(12), conversion - 1, false);
    let done = run();
    assert!(reason(&done).contains("disk limit: the job disk"), "{done}");
    // The verify stage exports again while the kept Q8_0 GGUF is on the disk.
    free(10_u64.pow(12), conversion + 5, false);
    let done = run();
    assert!(reason(&done).contains("disk limit: the job disk"), "{done}");
    // A saved reserve of the editor lane is the one that its jobs get.
    let reserve = |bytes: Option<u64>| {
        let db = rusqlite::Connection::open(app.path("state/admin.db")).unwrap();
        let lanes = bytes
            .map(|bytes| json!({"editor":{"revision":1,"overrides":{"disk_reserve_bytes":bytes}}}));
        db.execute(
            "UPDATE infra_host_policy SET body = json_set(body, '$.lanes', json(?1))
             WHERE worker = 'beta'",
            [lanes.unwrap_or_else(|| json!({})).to_string()],
        )
        .unwrap();
    };
    reserve(Some(1 << 30));
    free(10_u64.pow(12), conversion + 1_000_000, false);
    let done = run();
    assert!(reason(&done).contains("disk limit: the job disk"), "{done}");
    reserve(None);
    // A conversion does not use the tree disk; the rotation does.
    free(5, 10_u64.pow(12), false);
    let done = run();
    assert!(
        reason(&done).contains("disk limit: the tree disk"),
        "{done}"
    );
    assert_eq!(done["rounds"].as_array().unwrap().len(), 1, "{done}");
    // On one filesystem the tree and the conversion count together.
    free(conversion + 10, conversion + 10, true);
    let done = run();
    assert!(reason(&done).contains("disk limit"), "{done}");
    assert_eq!(done["rounds"].as_array().unwrap().len(), 1, "{done}");
}

#[test]
fn an_indexed_search_converts_on_its_editor_and_frees_old_files_there() {
    let (app, start, sha) = campaign_rig();
    // A restart left the first verification unstarted.
    app.touch("never-ran-verify");
    // A restart left the first rotation unstarted.
    app.touch("never-ran-scratch_indexed_hf");
    let mut search = app.json(
        "POST",
        &format!("/api/scratch/{start}/search_rotations"),
        Some(search_body(&sha, json!({}))),
        202,
    );
    assert_eq!(search["request"]["gguf_preset"], "Q8_0");
    let path = format!("/api/rotation-searches/{}", search["id"].as_str().unwrap());
    let until = std::time::Instant::now() + Duration::from_secs(90);
    loop {
        search = app.json("GET", &path, None, 200);
        match search["status"].as_str().unwrap() {
            "running" => {}
            "awaiting_review" => {
                app.json("POST", &format!("{path}/continue"), Some(json!({})), 200);
            }
            _ => {
                if search["made"][1]["files_removed"] == true {
                    break;
                }
            }
        }
        assert!(std::time::Instant::now() < until, "{search}");
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(search["status"], "finished", "{search}");
    assert_eq!(search["reason"], "target reached", "{search}");
    assert_eq!(search["start_gguf"]["made_by_campaign"], true);
    // The size is the one of the GGUF, from the conversion receipt.
    assert!(
        search["start_gguf"]["bytes"].as_u64().unwrap() > 0,
        "{search}"
    );
    // Only the lost stage ran again: one GGUF for each revision.
    assert_eq!(jobs_of(&app, "convert"), 5);
    assert_eq!(search["final_test"]["tested"], true);
    let made = search["made"].as_array().unwrap();
    assert_eq!(made.len(), 4, "the lost rotation is no revision: {search}");
    let judged = fs::read_to_string(app.path("judged")).unwrap();
    // Every check compares with the GGUF of the start revision.
    let parents: std::collections::BTreeSet<_> = judged
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .map(|job| job["inputs"][0]["id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(parents, [start.clone()].into());
    // The editor removed the GGUF and the tree of the two old revisions.
    let purged: Vec<(String, String)> = fs::read_to_string(app.path("storage-calls"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|r| r["op"] == "purge")
        .map(|r| {
            (
                r["kind"].as_str().unwrap().to_owned(),
                r["id"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let trees: Vec<_> = purged
        .iter()
        .filter(|(kind, _)| kind == "tree")
        .map(|(_, id)| id.as_str())
        .collect();
    assert_eq!(
        trees,
        [
            made[0]["revision_id"].as_str().unwrap(),
            made[1]["revision_id"].as_str().unwrap()
        ]
    );
    assert_eq!(purged.iter().filter(|(kind, _)| kind == "gguf").count(), 2);
    let gone = app.json("GET", &format!("/api/scratch/{}", trees[0]), None, 200);
    let (status, error) = app.request(
        "POST",
        "/api/conversions",
        Some(json!({"format":"gguf","input_ids":[trees[0]],
            "options":{"preset":"Q8_0","scratch_sha256":gone["sha256"]}})),
        "brewery-allow-duplicate: 1\r\n",
    );
    assert_eq!(status, 409, "{error}");
    assert!(
        error.to_string().contains("files removed by campaign"),
        "{error}"
    );
}

#[test]
fn a_lost_runtime_stage_runs_again_without_another_gguf() {
    let (app, start, sha) = rig_with(true);
    app.touch("never-ran-runtime");
    let path = start_search(&app, &start, &sha, json!({"rounds":1}));
    let done = follow(&app, &path, true, |s| s["status"] != "running");
    assert_eq!(done["status"], "finished", "{done}");
    assert!(
        !app.path("never-ran-runtime").exists(),
        "the runtime stage ran"
    );
    // The start revision and one round: one GGUF each.
    assert_eq!(jobs_of(&app, "convert"), 2);
    let conversion = app.json(
        "GET",
        &format!(
            "/api/conversions/{}",
            done["start_conversion"].as_str().unwrap()
        ),
        None,
        200,
    );
    assert_eq!(conversion["quality_status"], "passed", "{conversion}");
}

#[test]
fn a_lost_stage_is_not_resumed_from_a_source_that_changed() {
    let (app, start, sha) = campaign_rig();
    app.touch("never-ran-verify");
    app.touch("break-source");
    let path = start_search(&app, &start, &sha, json!({"rounds":1}));
    let done = follow(&app, &path, true, |s| s["status"] != "running");
    assert_eq!(done["status"], "failed", "{done}");
    assert!(
        done["reason"]
            .as_str()
            .unwrap()
            .contains("no longer usable"),
        "{done}"
    );
    assert_eq!(jobs_of(&app, "verify"), 1, "no stage was inserted");
}

#[test]
fn the_verified_device_of_the_editor_chooses_the_default_rows() {
    let (app, start, sha) = campaign_rig();
    let db = || rusqlite::Connection::open(app.path("state/admin.db")).unwrap();
    // The settings that jobs get, and what the worker answered for them.
    let save = |overrides: Value, verified: Option<(u64, &str)>| {
        db().execute(
            "UPDATE infra_host_policy SET body = json_set(body, '$.lanes', json(?1))
             WHERE worker = 'beta'",
            [json!({"editor":{"revision":2,"overrides":overrides}}).to_string()],
        )
        .unwrap();
        db().execute(
            "DELETE FROM infra_lane_evidence WHERE worker = 'beta' AND lane = 'editor'",
            [],
        )
        .unwrap();
        if let Some((revision, device)) = verified {
            let body = json!({"verified":{"revision":revision,"binding":"b","checked_at_ms":1,
                "overrides":overrides,
                "effective":{"values":{"answer_device_resolved":{"value":device,"source":"baseline"}}}}});
            db().execute(
                "INSERT INTO infra_lane_evidence(worker,lane,body) VALUES('beta','editor',?1)",
                [body.to_string()],
            )
            .unwrap();
        }
    };
    // The set has 16 fit rows: the 32 default rows of a GPU do not fit.
    let started = |status: u16| {
        let body = json!({"sha256":sha,"set":"contrast","final_rows_per_side":4,"rounds":1});
        app.json(
            "POST",
            &format!("/api/scratch/{start}/search_rotations"),
            Some(body),
            status,
        )
    };
    let libraries = json!({"gpu_libraries":["/opt/rocm/lib"]});
    for (overrides, verified) in [
        (libraries.clone(), Some((2, "gpu: Radeon"))),
        (json!({"answer_device":"gpu"}), None),
    ] {
        save(overrides, verified);
        let reply = started(400);
        assert!(
            reply["error"].as_str().unwrap().contains("fit rows"),
            "{reply}"
        );
    }
    // A check of other settings, and a list of libraries alone, say nothing.
    for (overrides, verified) in [
        (libraries.clone(), Some((1, "gpu: Radeon"))),
        (libraries.clone(), None),
        (libraries, Some((2, "cpu"))),
    ] {
        save(overrides, verified);
        let reply = started(202);
        assert_eq!(reply["request"]["rows_per_side"], 16, "{reply}");
        app.json(
            "POST",
            &format!(
                "/api/rotation-searches/{}/cancel",
                reply["id"].as_str().unwrap()
            ),
            Some(json!({})),
            200,
        );
    }
}
