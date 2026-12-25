use super::*;

fn strata_app(capable: bool) -> Fixture {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"strata_writer":capable,
                "inspect":true,"plan":true,"convert":true,"verify":true}},
            "beta":{"local":true,"capabilities":{"strata_writer":capable}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    app.touch("conversion-fixture");
    app
}

fn await_strata(app: &Fixture, created: &Value) -> Value {
    let path = format!("/api/conversions/{}", created["id"].as_str().unwrap());
    wait_for(|| {
        let updated = app.json("GET", &path, None, 200);
        (updated["state"] != "running").then_some(updated)
    })
}

#[test]
fn strata_conversion_rejects_requests_outside_its_contract() {
    let app = strata_app(true);
    let source = app.register("alpha", "hf", "/models/qwen4-bf16");
    let other = app.register("alpha", "gguf", "/models/base.gguf");
    let base = json!({"format":"strata","input_ids":[source],"host":"alpha",
        "options":{"tier":"balanced"}});
    // A valid request is accepted.
    assert_eq!(
        app.json("POST", "/api/conversions", Some(base.clone()), 201)["state"],
        "running"
    );
    let mut cases: Vec<(Value, u16, &str)> = Vec::new();
    let mut request = base.clone();
    request["options"] = json!({});
    cases.push((request, 400, "tier is required"));
    let mut request = base.clone();
    request["options"] = json!({"tier":"compact"});
    cases.push((request, 400, "only the balanced tier exists so far"));
    let mut request = base.clone();
    request["options"] = json!({"tier":"balanced","preset":"Q8_0"});
    cases.push((request, 400, "no GGUF options are accepted"));
    let mut request = base.clone();
    request["input_ids"] = json!([other]);
    cases.push((request, 400, "the source must be an edited BF16 HF tree"));
    let mut request = base.clone();
    request["input_ids"] = json!([source, other]);
    cases.push((request, 400, "only one source is accepted"));
    let mut request = base.clone();
    request["host"] = json!("auto");
    cases.push((request, 400, "the writer needs the source worker"));
    let mut request = base.clone();
    request["host"] = json!("beta");
    cases.push((request, 400, "the host must hold the source"));
    let mut request = base.clone();
    request["profile_revision"] = json!("0".repeat(64));
    cases.push((request, 404, "an unknown profile revision is not found"));
    let mut request = base.clone();
    request["decode_backend"] = json!("cpu");
    cases.push((
        request,
        400,
        "the writer is CPU-only and takes no decode backend",
    ));
    for (request, status, why) in cases {
        let reply = app.json("POST", "/api/conversions", Some(request), status);
        let error = reply["error"].as_str().unwrap_or_default();
        assert!(
            error.contains("STRATA")
                || error.contains("tier")
                || error.contains("source")
                || error.contains("profile"),
            "{why}: {reply}"
        );
    }
}

#[test]
fn strata_conversion_requires_its_worker_capability() {
    let app = strata_app(false);
    let source = app.register("alpha", "hf", "/models/qwen4-bf16");
    let request = json!({"format":"strata","input_ids":[source],"host":"alpha",
        "options":{"tier":"balanced"}});
    let reply = app.json("POST", "/api/conversions", Some(request), 409);
    let error = reply["error"].as_str().unwrap_or_default();
    assert!(error.contains("STRATA"), "{reply}");
}

#[test]
fn strata_conversion_runs_the_balanced_workflow_and_registers_its_artifact() {
    let app = strata_app(true);
    let source = app.register("alpha", "hf", "/models/qwen4-bf16");
    let request = json!({"format":"strata","input_ids":[source],"host":"alpha",
        "options":{"tier":"balanced"}});
    let queued = app.json("POST", "/api/conversions", Some(request), 201);
    assert_eq!(queued["format"], "strata");
    let passed = await_strata(&app, &queued);
    assert_eq!(passed["state"], "succeeded", "{passed}");
    assert_eq!(passed["stage"], "verify");
    assert_eq!(passed["quality_status"], "not_checked");
    let artifact = passed["artifact_model_id"].as_str().unwrap();
    let models = app.json("GET", "/api/models", None, 200);
    let model = models
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == artifact)
        .unwrap_or_else(|| panic!("missing artifact {artifact}: {models}"));
    assert_eq!(model["kind"], "strata");
    assert_eq!(model["host"], "alpha");
    for stage in ["inspect", "plan", "convert", "verify"] {
        let job = app.detail(passed["job_ids"][stage].as_str().unwrap());
        assert_eq!(job["state"], "succeeded", "{stage}: {job}");
        assert_eq!(job["result"]["output_format"], "strata");
        assert_eq!(job["result"]["release_qualified"], false);
    }
    let convert = app.detail(passed["job_ids"]["convert"].as_str().unwrap());
    assert_eq!(convert["result"]["artifact"]["kind"], "strata");
    assert!(convert["result"]["writer"]["receipt"]["sha256"].is_string());

    for (marker, stage) in [
        ("bad-strata-artifact", "convert"),
        ("bad-strata-receipt", "verify"),
        ("bad-strata-section", "verify"),
        ("bad-strata-whole", "verify"),
        ("bad-strata-path", "convert"),
        ("no-fit-inspect", "inspect"),
        ("no-fit-plan", "plan"),
        ("changed-writer-plan", "plan"),
        ("changed-writer-convert", "convert"),
    ] {
        app.touch(marker);
        let other = app.register("alpha", "hf", "/models/qwen4-bf16-{marker}");
        let request = json!({"format":"strata","input_ids":[other],"host":"alpha",
            "options":{"tier":"balanced"}});
        let queued = app.json("POST", "/api/conversions", Some(request), 201);
        let failed = await_strata(&app, &queued);
        assert_eq!(failed["state"], "failed", "{marker}: {failed}");
        assert_eq!(failed["stage"], stage, "{marker}");
        assert!(failed["error"].is_string(), "{marker}: {failed}");
        assert!(failed.get("artifact_model_id").is_none(), "{marker}");
        app.remove(marker);
    }
}

#[test]
fn strata_conversion_has_no_runtime_quality_gate() {
    let app = strata_app(true);
    let source = app.register("alpha", "hf", "/models/qwen4-bf16");
    let request = json!({"format":"strata","input_ids":[source],"host":"alpha",
        "options":{"tier":"balanced"}});
    let queued = app.json("POST", "/api/conversions", Some(request), 201);
    // The quality fields are decided by configure_quality, not by prepare:
    // a STRATA conversion never queues or waits on a quality stage, so the
    // submission records "not checked" with the STRATA reason on every worker.
    assert_eq!(queued["quality_status"], "not_checked", "{queued}");
    let reason = queued["quality_reason"].as_str().unwrap_or_default();
    assert!(
        reason.contains("STRATA"),
        "a STRATA submission must carry the no-quality-gate reason, not a GGUF one: {queued}"
    );
}

#[test]
fn a_source_that_changes_between_stages_fails_the_conversion() {
    let app = strata_app(true);
    for (format, stages) in [
        ("strata", &["plan", "convert", "verify"][..]),
        ("hgn", &["plan", "convert"][..]),
    ] {
        for stage in stages {
            let marker = format!("changed-source-{stage}");
            app.touch(&marker);
            let source = app.register("alpha", "hf", &format!("/models/{format}-{stage}"));
            let request = if format == "strata" {
                json!({"format":"strata","input_ids":[source],"host":"alpha",
                    "options":{"tier":"balanced"}})
            } else {
                json!({"input_ids":[source],"host":"alpha","options":{}})
            };
            let queued = app.json("POST", "/api/conversions", Some(request), 201);
            let failed = await_strata(&app, &queued);
            assert_eq!(failed["state"], "failed", "{format} {stage}: {failed}");
            assert_eq!(failed["stage"], *stage, "{format}");
            app.remove(&marker);
        }
    }
}
