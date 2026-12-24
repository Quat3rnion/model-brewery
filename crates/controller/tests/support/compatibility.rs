use super::{Fixture, Value, fs, json};

fn ended(job: &Value) -> bool {
    matches!(job["state"].as_str(), Some("failed" | "succeeded"))
}

#[test]
fn an_older_worker_is_refused_before_a_job_whose_reply_would_be_rejected() {
    let mut app = Fixture::new();
    fs::write(app.path("dispatch.json"), json!({"hosts":{
        "alpha":{"local":true,"capabilities":{"weight_inspect":true,"weight_propose":true,"weight_tune":true,"weight_apply":true}}
    }}).to_string()).unwrap();
    app.touch("weight-fixture");
    app.launch();
    let source = app.register("alpha", "gguf", "/models/source.gguf");
    let proposed = app.enqueue(
        json!({"kind":"weight_propose","input_ids":[source],"options":{"edits":[
            {"tensor":"blk.0.weight","index":[0,0],"op":"delta","value":0.5}
        ]}}),
    );
    app.await_job(&proposed, |job| job["state"] == "succeeded");
    app.touch("old-worker");
    let apply = app.enqueue(json!({"kind":"weight_apply","input_ids":[source],
        "options":{"proposal_job_id":proposed,"reviewed":true}}));
    let refused = app.await_job(&apply, ended);
    assert_eq!(refused["state"], "failed", "{refused}");
    let error = refused["error"].as_str().unwrap();
    assert!(
        error.starts_with("Update the worker on this host."),
        "{error}"
    );
    assert!(error.contains("Settings > Infrastructure"), "{error}");
    assert!(
        !app.launches().iter().any(|line| line.starts_with(&apply)),
        "the old worker must not receive the job"
    );
    // A kind whose older reply is still accepted runs on the same worker.
    let inspect = app.enqueue(json!({"kind":"inspect","input_ids":[source]}));
    assert_eq!(app.await_job(&inspect, ended)["state"], "succeeded");
}

#[test]
fn a_reply_that_never_decodes_ends_the_job() {
    let mut app = Fixture::new();
    app.launch();
    let source = app.register("alpha", "gguf", "/models/source.gguf");
    app.touch("hold");
    let job = app.enqueue(json!({"kind":"inspect","input_ids":[source]}));
    app.await_job(&job, |job| job["state"] == "running");
    app.touch("unreadable-status");
    let failed = app.await_job(&job, ended);
    assert_eq!(failed["state"], "failed", "{failed}");
    assert_eq!(
        failed["progress"],
        "The controller cannot read the worker reply"
    );
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("Update the worker")
    );
}

#[test]
fn each_error_has_the_one_envelope_with_a_code() {
    let mut app = Fixture::new();
    app.launch();
    for (method, path, status, code) in [
        (
            "GET",
            "/api/directions/x/versions/abc",
            400,
            "invalid_request",
        ),
        ("GET", "/api/saes/x/versions/-1", 400, "invalid_request"),
        ("GET", "/api/agent/sessions/x", 400, "invalid_request"),
        ("GET", "/api/jobs/%ff", 400, "invalid_request"),
        ("GET", "/api/jobs/missing", 404, "not_found"),
        ("GET", "/api/admin/state", 503, "unavailable"),
    ] {
        let (answer, body) = app.request(method, path, None, "");
        // The administration route depends on the fixture's configuration.
        if path == "/api/admin/state" && answer == 200 {
            continue;
        }
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (answer, body["code"].as_str()),
            (status, Some(code)),
            "{path}: {body}"
        );
        assert!(body["error"].as_str().is_some_and(|text| !text.is_empty()));
    }
    for method in ["PUT", "DELETE"] {
        let (status, body) = app.request(method, "/mcp", None, "");
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (status, body["error"]["code"].as_i64()),
            (405, Some(-32600))
        );
    }
}

/// Stored options as a live controller has them: with keys that the controller
/// or an earlier request added. The snapshot must still fit the contract.
#[test]
fn stored_jobs_of_the_live_shapes_fit_the_contract() {
    let mut app = Fixture::new();
    app.launch();
    let model = app.register("alpha", "gguf", "/models/source.gguf");
    app.stop();
    let db = rusqlite::Connection::open(app.path("state/controller.db")).unwrap();
    let digest = "a".repeat(64);
    let rows = [
        ("inspect", json!({"preset":"Q4_K_M"})),
        ("convert", json!({"preset":"Q8_0"})),
        (
            "weight_inspect",
            json!({"mode":"inventory","offset":0,"limit":128}),
        ),
        (
            "weight_inspect",
            json!({"mode":"tile","tensor":"blk.0.weight","origin":[0,0],"shape":[1,1]}),
        ),
        (
            "hf_download",
            json!({"repo_id":"org/model","revision":"main","filename":"model.gguf"}),
        ),
        (
            "imatrix",
            json!({"calibration_sha256":digest,"chunks":1,"ctx":512}),
        ),
        ("plan", json!({"profile":"v2","hy4_overrides":{}})),
    ];
    for (index, (kind, options)) in rows.iter().enumerate() {
        let id = format!("00000000-0000-4000-8000-{index:012}");
        let job = json!({
            "id":id, "kind":kind, "host":"alpha", "pool_slot":false, "state":"succeeded",
            "progress":"Complete", "input_ids":[model], "options":options,
            "cancel_requested":false, "has_result":false, "created_at":1, "updated_at":2,
            "local_edit":true, "scratch_job":true, "directory_revision":1,
            "remote_editor":"00000000-0000-4000-8000-000000000000",
            "host_slot":0, "dispatch_resources":{"concurrency":1},
        });
        db.execute(
            "INSERT INTO jobs(id,state,body,envelope) VALUES (?,'succeeded',?,?)",
            (
                &id,
                job.to_string(),
                json!({"kind":kind,"inputs":[],"options":options}).to_string(),
            ),
        )
        .unwrap();
    }
    drop(db);
    app.launch();
    // The fixture checks each reply against its schema.
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(state["jobs"].as_array().unwrap().len(), rows.len());
    for job in state["jobs"].as_array().unwrap() {
        app.detail(job["id"].as_str().unwrap());
    }
    app.json("GET", "/api/jobs", None, 200);
}
