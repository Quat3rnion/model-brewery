use super::*;

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

#[test]
fn backend_downloads_without_a_configured_worker() {
    let mut app = Fixture::new();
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
    // Stub the durable record written by the independent runtime-gate
    // workstream. Admission and verification run through the public API.
    let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    let hash = "a".repeat(64);
    let job_id = "83f07e34-1bcd-489e-9652-49a3d61babd0";
    db.execute(
        "INSERT INTO jobs(id,state,body,envelope,result) VALUES (?1,'succeeded',?2,'{}',?3)",
        (job_id, json!({
            "id":job_id,"kind":"gguf_quality","host":"beta","state":"succeeded","progress":"ok",
            "input_ids":[],"options":{},"cancel_requested":false,"has_result":true,"created_at":1,"updated_at":1
        }).to_string(), json!({"candidate_sha256":hash,"passed":true,
            "reference_sha256":"c".repeat(64),"candidate_ppl":3.25,"release_qualified":false,
            "private_path":"/private/test"}).to_string()),
    ).unwrap();
    db.execute(
        "INSERT INTO conversions(id,state,current_job,body) VALUES (?1,'succeeded',?2,?3)",
        ("fixture-conversion", job_id, json!({
            "id":"fixture-conversion","host":"beta","state":"succeeded","stage":"runtime","quality_status":"passed",
            "job_ids":{"runtime":job_id},"input_ids":[],"options":{},"cancel_requested":false,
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
    let (status, response) = app.request("POST", endpoint, Some(body), &header);
    assert_eq!(status, 201, "{response}");
    let job = id(&serde_json::from_str(&response).unwrap()).to_owned();
    let detail = terminal(&app, &job);
    assert_eq!(detail["state"], "succeeded", "{detail}");
    assert_eq!(detail["result"]["runtime_check"]["candidate_ppl"], 3.25);
    assert!(
        detail["result"]["runtime_check"]
            .get("private_path")
            .is_none()
    );
    assert!(detail["result"]["override_reason"].is_null());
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
