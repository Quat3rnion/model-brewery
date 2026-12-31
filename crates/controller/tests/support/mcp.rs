use super::*;

const ACCEPT: &str = "Accept: application/json, text/event-stream\r\n";
const VERSION: &str = "MCP-Protocol-Version: 2025-06-18\r\n";

#[test]
fn mcp_queues_paired_gguf_quality_and_lists_generation_sets() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{
            "local":true,"capabilities":{"gguf_quality":true}
        }}})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let sets = call(&app, "list_evaluation_sets", json!({}));
    assert_eq!(
        sets["result"]["structuredContent"]["generation_sets"][1]["id"],
        "thinkingcap-benign-40"
    );
    let candidate = app.register("alpha", "gguf", "/approved/candidate.gguf");
    let reference = app.register("alpha", "gguf", "/approved/reference.gguf");
    let receipt = call(
        &app,
        "create_job",
        json!({
            "kind":"gguf_quality", "idempotency_key":"gguf-quality-paired", "input_ids":[candidate, reference],
            "options":{"candidate_sha256":"a".repeat(64), "reference_sha256":"b".repeat(64),
                "corpus_sha256":"c".repeat(64), "ctx":256, "chunks":1}
        }),
    );
    assert_eq!(receipt["result"]["isError"], false, "{receipt}");
    let id = receipt["result"]["structuredContent"]["id"]
        .as_str()
        .unwrap();
    let job = app.await_job(id, |job| job["state"] == "succeeded");
    assert_eq!(
        job["result"]["envelope"]["options"]["reference_sha256"],
        "b".repeat(64)
    );
}

#[test]
fn mcp_traces_hgn_v2_on_its_non_hy4_library_worker() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts": {
            "frame-hy4-plan": {"local":true,"capabilities":{"hy4_plan":true,"trace":true}},
            "frame-hgn-trace": {"local":true,"capabilities":{"trace":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let contract = app.json("GET", "/api/openapi.json", None, 200);
    assert_eq!(
        contract["components"]["schemas"]["TraceJob"]["properties"]["input_ids"]["x-brewery-input-kinds"],
        json!([["gguf", "hgn", "hgn-v2"]])
    );
    let path = "/models/checkpoint.hgn";
    let original = app.register("frame-hy4-plan", "hgn-v2", path);
    let model = app.register("frame-hgn-trace", "hgn-v2", path);
    let mut args = json!({"idempotency_key":"hgn-v2-trace","input_ids":[model],"prompt":"one two",
        "options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":1}});
    let reply = call(&app, "start_trace", args.clone());
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let queued = &reply["result"]["structuredContent"];
    assert_eq!(queued["host"], "frame-hgn-trace");
    let job = app.await_job(queued["id"].as_str().unwrap(), |job| {
        job["state"] == "succeeded"
    });
    assert_eq!(job["result"]["envelope"]["inputs"][0]["kind"], "hgn-v2");

    args["options"]["interventions"] =
        json!([{"op":"zero","layer":0,"role":"l_out","positions":[0]}]);
    args["idempotency_key"] = json!("hgn-v2-intervention");
    let reply = call(&app, "start_trace", args.clone());
    assert_eq!(
        reply["result"]["structuredContent"]["status"], 400,
        "{reply}"
    );
    assert!(
        reply
            .to_string()
            .contains("HGN traces do not support interventions")
    );

    args["options"]
        .as_object_mut()
        .unwrap()
        .remove("interventions");
    args["input_ids"] = json!([original]);
    args["idempotency_key"] = json!("hgn-v2-hy4");
    let reply = call(&app, "start_trace", args.clone());
    assert_eq!(
        reply["result"]["structuredContent"]["status"], 409,
        "{reply}"
    );
    assert!(
        reply
            .to_string()
            .contains("Dedicated Hy4 worker does not support this operation")
    );
    args["host"] = json!("frame-hgn-trace");
    args["idempotency_key"] = json!("hgn-v2-cross-host");
    let reply = call(&app, "start_trace", args);
    assert_eq!(
        reply["result"]["structuredContent"]["status"], 400,
        "{reply}"
    );
}

#[test]
fn mcp_screens_and_traces_a_verified_hgn_direction_without_edits() {
    use brewery_worker::{behavior_direction::Behavior, trace};

    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts": {
            "alpha":{"local":true,"capabilities":{"trace":true,"behavior_direction":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let model = app.register("alpha", "hgn-v2", "/models/screen.hgn");
    let other = app.register("alpha", "hgn-v2", "/models/other.hgn");
    let sha = "a".repeat(64);
    let mut receipt = json!({
        "kind":"behavior_direction","schema_version":2,"release_qualified":false,
        "model_id":model,"model_sha256":sha,"behavior":"response_length","position":null,"last_k":3,
        "contrast_sha256":Behavior::ResponseLength.contrast_sha256(),
        "runtime":trace::HGN_RUNTIME, "runtime_sha256":"1ac8e30b17ccd7b96ff84f840c3c6d911cb2cbded57d6a5cfec86217c417aef7",
        "executable_sha256":sha,"assets_sha256":{"sidecar":sha,"config":sha,"tokenizer":sha},
        "fit":{"role":"l_out","train_pairs":12,"held_out_pairs":8,"selected_layer":1,
             "layers":[{"layer":0,"norm":2.0,"unit_vector":[0.6,0.8],
                        "held_out_margin":0.2,"held_out_cohens_d":0.4,"mean_residual_norm":1.0},
                       {"layer":1,"norm":2.0,"unit_vector":[0.0,1.0],
                        "held_out_margin":0.25,"held_out_cohens_d":0.5,"mean_residual_norm":1.0}]}
    });
    fs::write(app.path("direction-result.json"), receipt.to_string()).unwrap();
    let dir = app.enqueue(
        json!({"kind":"behavior_direction","input_ids":[model],"options":{
            "behavior":"response_length","model_sha256":sha,"layers":[0,1],"last_k":3
        }}),
    );
    app.await_job(&dir, |job| job["state"] == "succeeded");
    receipt["last_k"] = json!(1);
    receipt["runtime_sha256"] = json!(trace::HGN_RUNTIME_SHA256.trim_end());
    fs::write(app.path("direction-result.json"), receipt.to_string()).unwrap();
    let primary = app.enqueue(
        json!({"kind":"behavior_direction","input_ids":[model],"options":{
                "behavior":"response_length","model_sha256":sha,"layers":[0,1]
        }}),
    );
    app.await_job(&primary, |job| job["state"] == "succeeded");
    let args = json!({"id":model,"idempotency_key":"hgn-screen","sha256":sha,"direction_id":primary,"source_layer":1,
        "seed":7,"targets":["residual","dense","experts","all"],"first_layer":0,"last_layer":1,
        "alphas":[1,2],"second_source_layer":0,"last_k_direction_id":dir});
    let mut invalid = args.clone();
    invalid["id"] = json!(other);
    let wrong = call(&app, "search_ablation", invalid);
    assert_eq!(
        wrong["result"]["structuredContent"]["status"], 400,
        "{wrong}"
    );
    for (field, value) in [
        ("alphas", json!([4.01])),
        ("second_source_layer", json!(1)),
        ("contrast_set_id", json!("unreviewed")),
    ] {
        let mut invalid = args.clone();
        invalid.as_object_mut().unwrap().remove("id");
        invalid.as_object_mut().unwrap().remove("idempotency_key");
        invalid[field] = value;
        app.json(
            "POST",
            &format!("/api/scratch/{model}/search_ablation"),
            Some(invalid),
            if field == "contrast_set_id" { 422 } else { 400 },
        );
    }
    let reply = call(&app, "search_ablation", args);
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let screen_id = reply["result"]["structuredContent"]["id"].as_str().unwrap();
    let job = app.await_job(screen_id, |job| job["state"] == "succeeded");
    assert_eq!(job["host"], "alpha");
    let wire = &job["result"]["envelope"];
    assert_eq!(
        wire["options"]["targets"],
        json!(["residual", "dense", "experts", "all"])
    );
    assert_eq!(wire["options"]["vector"], json!([0.0, 1.0]));
    assert_eq!(wire["options"]["second_vector"], json!([0.6_f32, 0.8_f32]));
    assert_eq!(wire["options"]["last_k_variant"]["last_k"], 3);
    assert!(job["options"].get("vector").is_none());
    assert!(
        app.json("GET", "/api/scratch", None, 200)
            .as_array()
            .unwrap()
            .is_empty()
    );

    let trace_args = json!({"idempotency_key":"hgn-edit-trace","input_ids":[model],"prompt":"one two","options":{
        "layers":[0,1],"roles":["l_out"],"positions":[0],"top_k":0,
        "hgn_projection":{"direction_id":dir,"source_layer":1,"target":"experts",
            "first_layer":1,"last_layer":1,"alpha":2,"second_source_layer":0}
    }});
    let reply = call(&app, "start_trace", trace_args);
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let trace_id = reply["result"]["structuredContent"]["id"].as_str().unwrap();
    let job = app.await_job(trace_id, |job| job["state"] == "succeeded");
    let options = &job["result"]["envelope"]["options"];
    assert_eq!(options["hgn_projection"]["target"], "experts");
    assert_eq!(options["hgn_projection"]["vector"], json!([0.0, 1.0]));
    assert_eq!(
        options["hgn_projection"]["second_vector"],
        json!([0.6_f32, 0.8_f32])
    );
    assert_eq!(options["hgn_projection"]["alpha"], 2.0);
    assert_eq!(options["expected_model_sha256"], sha);
    assert!(job["options"]["hgn_projection"].get("vector").is_none());
}

#[test]
fn mcp_traces_a_verified_gguf_last_k_direction_with_scale() {
    use brewery_worker::{behavior_direction::Behavior, trace};
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts": {
            "alpha":{"local":true,"capabilities":{"trace":true,"behavior_direction":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let model = app.register("alpha", "gguf", "/models/screen.gguf");
    let sha = "a".repeat(64);
    fs::write(app.path("direction-result.json"), json!({
        "kind":"behavior_direction","schema_version":2,"release_qualified":false,
        "model_id":model,"model_sha256":sha,"behavior":"slop","position":null,"last_k":3,
        "contrast_sha256":Behavior::Slop.contrast_sha256(),
        "lanternfish_commit":trace::COMMIT,"executable_sha256":trace::SHA256,
        "fit":{"role":"l_out","train_pairs":12,"held_out_pairs":8,"selected_layer":1,
            "layers":[{"layer":1,"norm":2.0,"unit_vector":[0.0,1.0],
                       "held_out_margin":0.25,"held_out_cohens_d":0.5,"mean_residual_norm":1.0}]}
    }).to_string()).unwrap();
    let dir = app.enqueue(
        json!({"kind":"behavior_direction","input_ids":[model],"options":{
            "behavior":"slop","model_sha256":sha,"layers":[1],"last_k":3
        }}),
    );
    app.await_job(&dir, |job| job["state"] == "succeeded");
    let args = json!({"idempotency_key":"gguf-scaled-trace","input_ids":[model],"prompt":"one two","options":{
        "layers":[1],"roles":["l_out"],"positions":[0],"top_k":0,
        "gguf_projection":{"direction_id":dir,"source_layer":1,"layer":1,"positions":[0],"alpha":2}
    }});
    let reply = call(&app, "start_trace", args);
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let trace_id = reply["result"]["structuredContent"]["id"].as_str().unwrap();
    let job = app.await_job(trace_id, |job| job["state"] == "succeeded");
    let options = &job["result"]["envelope"]["options"];
    assert_eq!(options["gguf_projection"]["vector"], json!([0.0, 1.0]));
    assert_eq!(options["gguf_projection"]["alpha"], 2.0);
    assert_eq!(options["gguf_projection"]["last_k"], 3);
    assert_eq!(options["expected_model_sha256"], sha);
    assert!(job["options"]["gguf_projection"].get("vector").is_none());
}

#[test]
fn interp_benchmark_reads_the_versioned_report_without_driving_compute() {
    let mut t = Fixture::new();
    t.launch();
    let report = t.json("GET", "/api/interp/benchmark", None, 200);
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["qualification"], "not release-qualified");
    let circuit_rows = report["methods"]["x5"].as_array().unwrap();
    for method in ["attribution_patching", "activation_patching"] {
        let histogram = circuit_rows
            .iter()
            .find(|row| row["method"] == method && row["program"] == "histogram")
            .unwrap();
        assert_eq!(histogram["evaluation"], "recall_only");
        assert_eq!(histogram["precision"], Value::Null);
        assert_eq!(histogram["roc_auc"], Value::Null);
    }
    for method in ["x5", "w11"] {
        for program in ["sort", "histogram"] {
            assert!(
                report["methods"][method]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|row| row["program"] == program)
            );
        }
    }
    let reply = call(&t, "interp_benchmark", json!({}));
    assert_eq!(reply["result"]["structuredContent"], report);
    assert_eq!(
        call(&t, "interp_benchmark", json!({"program":"sort"}))["error"]["code"],
        -32602
    );
    assert!(!t.path("launches").exists());
}

#[test]
fn routing_atlas_pairs_matching_traces_over_rest_and_mcp() {
    let mut t = Fixture::new();
    fs::write(
        t.path("dispatch.json"),
        r#"{"hosts":{"alpha":{"local":true,"capabilities":{"trace":true}}}}"#,
    )
    .unwrap();
    t.launch();
    let model = t.register("alpha", "gguf", "/models/moe.gguf");
    let run = |key: &str, prompt: &str, edited: bool| {
        let mut args = json!({"idempotency_key":key,"input_ids":[model],"prompt":prompt,
            "options":{"layers":[0],"positions":[0],"top_k":1,
            "roles":["ffn_moe_logits","ffn_moe_topk","ffn_moe_route_weights","l_out"]}});
        if edited {
            args["options"]["interventions"] = json!([
                {"layer":0,"role":"ffn_out","positions":[0],"op":"zero_expert","expert":0}
            ]);
        }
        let result = call(&t, "start_trace", args);
        assert_eq!(result["result"]["isError"], false, "{result}");
        let id = result["result"]["structuredContent"]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(
            call(&t, "get_job", json!({"id":id,"wait_ms":4000}))["result"]["structuredContent"]["state"],
            "succeeded"
        );
        id
    };
    let baseline = run("routing-baseline", "one", false);
    let edit = run("routing-edit", "one", true);
    let mismatch = run("routing-wrong-source", "other", true);
    let path = format!("/api/jobs/{baseline}/trace/routing-atlas?layer=0&start=0&end=1");
    let data = t.json("GET", &path, None, 200);
    assert_eq!(data["experts"][0]["load"], 1.);
    assert_eq!(data["ablation"], Value::Null);
    t.touch("routing-digest-mismatch");
    t.json("GET", &format!("{path}&ablation_job_id={edit}"), None, 422);
    fs::remove_file(t.path("routing-digest-mismatch")).unwrap();
    t.json(
        "GET",
        &format!("{path}&ablation_job_id={mismatch}"),
        None,
        422,
    );
    let response = call(
        &t,
        "routing_atlas",
        json!({
            "id":baseline,"layer":0,"start":0,"end":1,"ablation_job_id":edit
        }),
    );
    assert_eq!(response["result"]["isError"], false, "{response}");
    let data = &response["result"]["structuredContent"];
    assert_eq!(data["ablation"]["rows"][0]["residual_l2"], 1.);
    assert_eq!(data["ablation"]["rows"][0]["top_token_changed"], true);
}

#[test]
fn search_ablation_rejects_unbounded_budget_and_requires_a_scratch_parent() {
    let mut t = Fixture::new();
    t.launch();
    let sha = "a".repeat(64);
    let mut request = json!({
        "sha256": sha, "direction_id":"fit", "assets_id":"assets", "seed":7,
        "trial_budget":33, "max_children":1, "disk_budget_bytes":8589934592_u64,
        "behavior_direction":{"prompt_sets":{"sycophancy":sha,"slop":sha,"response_length":sha}}
    });
    let (status, body) = t.request(
        "POST",
        "/api/scratch/missing/search_ablation",
        Some(request.clone()),
        "",
    );
    assert_eq!(status, 400, "{body}");
    request["trial_budget"] = json!(6);
    let (status, body) = t.request(
        "POST",
        "/api/scratch/missing/search_ablation",
        Some(request.clone()),
        "",
    );
    assert_eq!(status, 404, "{body}");
    request["id"] = json!("00000000-0000-0000-0000-000000000001");
    request["idempotency_key"] = json!("a5-test");
    let reply = call(&t, "search_ablation", request);
    assert_eq!(reply["result"]["isError"], true, "{reply}");
}

pub(super) fn call(t: &Fixture, name: &str, arguments: Value) -> Value {
    let (status, body) = t.request(
        "POST",
        "/mcp",
        Some(json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":name,"arguments":arguments}})),
        &format!("{ACCEPT}{VERSION}"),
    );
    assert_eq!(status, 200, "{name}: {body}");
    serde_json::from_str(&body).unwrap()
}

#[test]
fn mcp_conversion_create_replays_the_http_submission() {
    let mut t = Fixture::new();
    fs::write(
        t.path("dispatch.json"),
        r#"{"hosts":{"alpha":{"local":true,"capabilities":{"gguf_output":true}}}}"#,
    )
    .unwrap();
    t.touch("hold");
    t.launch();
    let source = t.register("alpha", "gguf", "/models/source.gguf");
    let body = json!({"input_ids":[source],"format":"gguf","host":"alpha",
        "options":{"preset":"Q8_0","threads":2}});
    assert_eq!(
        call(&t, "create_conversion", body.clone())["error"]["code"],
        -32602
    );
    let mut args = body.clone();
    args["idempotency_key"] = json!("bad key");
    assert_eq!(
        call(&t, "create_conversion", args.clone())["error"]["code"],
        -32602
    );
    let (status, created) = t.request(
        "POST",
        "/api/conversions",
        Some(body),
        "Idempotency-Key: conversion-mcp-test\r\n",
    );
    assert_eq!(status, 201, "{created}");
    let created: Value = serde_json::from_str(&created).unwrap();
    let inspect = created["job_ids"]["inspect"].as_str().unwrap();
    t.await_job(inspect, |job| job["progress"] == "worker progress");

    args["idempotency_key"] = json!("conversion-mcp-test");
    let reply = call(&t, "create_conversion", args.clone());
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let original = t.json(
        "GET",
        &format!("/api/conversions/{}", id(&created)),
        None,
        200,
    );
    assert_eq!(reply["result"]["structuredContent"], original);
    args["idempotency_key"] = json!("conversion-mcp-match");
    let duplicate = call(&t, "create_conversion", args.clone());
    assert_eq!(duplicate["result"]["isError"], false, "{duplicate}");
    assert_eq!(
        duplicate["result"]["structuredContent"]["id"],
        created["id"]
    );
    assert_eq!(
        duplicate["result"]["structuredContent"]["duplicate_of"],
        true
    );
    args["idempotency_key"] = json!("conversion-mcp-test");
    args["options"]["preset"] = json!("Q4_K_M");
    let conflict = call(&t, "create_conversion", args.clone());
    assert_eq!(conflict["result"]["isError"], true, "{conflict}");
    assert_eq!(
        conflict["result"]["structuredContent"],
        json!({"status":409,"details":{"error":"Idempotency-Key already used for a different request","code":"conflict"}})
    );
    args["idempotency_key"] = json!("conversion-mcp-new");
    let new = call(&t, "create_conversion", args);
    assert_eq!(new["result"]["isError"], false, "{new}");
    assert_ne!(new["result"]["structuredContent"]["id"], created["id"]);
    assert_eq!(
        t.json("GET", "/api/state", None, 200)["jobs"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn mcp_conversion_lists_reads_and_cancels_one_workflow() {
    let mut t = Fixture::new();
    t.touch("hold");
    t.touch("conversion-fixture");
    t.launch();
    let ok = |name, args| {
        let reply = call(&t, name, args);
        assert_eq!(reply["result"]["isError"], false, "{name}: {reply}");
        reply["result"]["structuredContent"].clone()
    };
    assert_eq!(
        ok("list_conversions", json!({})),
        json!({"conversions":[],"next_cursor":null,"ended_conversions_total":0})
    );
    let source = t.register("alpha", "gguf", "/models/source.gguf");
    let created = t.json(
        "POST",
        "/api/conversions",
        Some(json!({"input_ids":[source],"decode_backend":"cpu"})),
        201,
    );
    let args = json!({"id":created["id"]});
    let inspect = created["job_ids"]["inspect"].as_str().unwrap();
    t.await_job(inspect, |job| job["progress"] == "worker progress");
    assert_eq!(
        ok("get_conversion", args.clone())["stage_progress"],
        json!({"inspect":{"state":"running","progress":"worker progress"}})
    );
    let sample =
        json!({"phase":"hash_input","unit":"bytes","completed":4,"total":8,"updated_at_ms":1});
    fs::write(
        t.path("progress-reply.json"),
        json!({"state":"running","progress":"hashing","progress_detail":sample}).to_string(),
    )
    .unwrap();
    t.await_job(inspect, |job| job["progress"] == "hashing");
    assert_eq!(
        ok("get_conversion", args.clone())["stage_progress"]["inspect"]["progress_detail"],
        sample
    );
    t.remove("progress-reply.json");
    assert_eq!(
        ok("cancel_conversion", args.clone())["cancel_requested"],
        true
    );
    let cancelled = wait_for(|| {
        let row = ok("get_conversion", args.clone());
        (row["state"] == "cancelled").then_some(row)
    });
    assert_eq!(cancelled["stage"], "inspect");
    assert_eq!(cancelled["job_ids"], created["job_ids"]);
    assert_eq!(cancelled["stage_progress"]["inspect"]["state"], "cancelled");
    assert_eq!(ok("cancel_conversion", args)["state"], "cancelled");
    assert_eq!(
        ok("list_conversions", json!({}))["conversions"][0]["state"],
        "cancelled"
    );
    for tool in ["get_conversion", "cancel_conversion"] {
        let reply = call(
            &t,
            tool,
            json!({"id":"00000000-0000-0000-0000-000000000001"}),
        );
        assert_eq!(reply["result"]["isError"], true, "{reply}");
        assert_eq!(
            reply["result"]["structuredContent"],
            json!({"status":404,"details":{"error":"conversion not found","code":"not_found"}})
        );
    }

    t.remove("hold");
    let second = t.json(
        "POST",
        "/api/conversions",
        Some(json!({"input_ids":[source],"decode_backend":"cpu","options":{"seed":1}})),
        201,
    );
    let done = wait_for(|| {
        let row = ok("get_conversion", json!({"id":second["id"]}));
        (row["state"] != "running").then_some(row)
    });
    assert_eq!(done["state"], "succeeded", "{done}");
    assert_eq!(done["stage"], "verify");
    assert!(done["artifact_model_id"].is_string());
    for stage in ["inspect", "plan", "convert", "verify"] {
        assert!(done["job_ids"][stage].is_string());
        assert_eq!(done["stage_progress"][stage]["state"], "succeeded");
    }
}

#[test]
fn mcp_conversion_catalogs_are_read_only() {
    let mut t = Fixture::new();
    t.launch();
    let (status, body) = t.request(
        "POST",
        "/mcp",
        Some(json!({"jsonrpc":"2.0","id":2,"method":"tools/list"})),
        &format!("{ACCEPT}{VERSION}"),
    );
    assert_eq!(status, 200, "{body}");
    let catalog: Value = serde_json::from_str(&body).unwrap();
    let tools = catalog["result"]["tools"].as_array().unwrap();
    for (name, read_only) in [
        ("cancel_conversion", false),
        ("create_conversion", false),
        ("get_conversion", true),
        ("list_conversions", true),
        ("get_gguf_catalog", true),
        ("get_profile_catalog", true),
    ] {
        let tool = tools
            .iter()
            .find(|tool| tool["name"] == name)
            .unwrap_or_else(|| panic!("{name} is missing"));
        assert_eq!(tool["annotations"]["readOnlyHint"], read_only);
        if name == "create_conversion" {
            let schema = &tool["inputSchema"];
            assert_eq!(schema["required"], json!(["input_ids", "idempotency_key"]));
            for field in [
                "format",
                "options",
                "host",
                "profile_revision",
                "decode_backend",
                "allow_duplicate",
            ] {
                assert!(schema["properties"].get(field).is_some(), "{field}");
            }
        }
    }
    for (tool, route) in [
        ("get_gguf_catalog", "/api/profiles/gguf-catalog"),
        ("get_profile_catalog", "/api/profiles/catalog"),
    ] {
        let reply = call(&t, tool, json!({}));
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        assert_eq!(
            reply["result"]["structuredContent"],
            t.json("GET", route, None, 200)
        );
    }
    for forbidden in ["approve_publish", "import_direction", "get_settings"] {
        let reply = call(&t, forbidden, json!({}));
        assert_eq!(
            reply["error"],
            json!({"code":-32602,"message":"unknown tool"})
        );
    }
    assert!(t.launches().is_empty());
}

#[test]
fn mcp_workbench_workflow_checks_capability_and_reuses_http_admission() {
    let mut t = Fixture::new();
    t.touch("hold");
    t.launch();
    let ok = |name, args| {
        let reply = call(&t, name, args);
        assert_eq!(reply["result"]["isError"], false, "{name}: {reply}");
        reply["result"]["structuredContent"].clone()
    };
    let state = ok("get_state", json!({}));
    assert!(state["event_cursor"].is_number());
    let compact = ok("get_state", json!({"capabilities_only":true}));
    assert_eq!(compact["event_cursor"], state["event_cursor"]);
    assert!(compact.get("jobs").is_none());
    let beta = state["hosts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|host| host["id"] == "beta")
        .unwrap();
    assert_eq!(beta["capabilities"]["plan"], false);
    assert_eq!(beta["reasons"]["plan"], "not installed");
    let compact_beta = compact["hosts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|host| host["id"] == "beta")
        .unwrap();
    assert_eq!(compact_beta["capabilities"], beta["capabilities"]);
    assert_eq!(compact_beta["reasons"], beta["reasons"]);
    assert!(compact_beta.get("capability_reasons").is_none());
    let paths = ok("suggest_paths", json!({"host":"alpha","prefix":"/models/"}));
    assert_eq!(paths["items"][0]["path"], "/models/demo model.gguf");
    let source = t.register("alpha", "gguf", "/models/base.gguf");
    let input = json!({"input_ids":[source]});
    assert_eq!(
        ok("check_conversion_eligibility", input.clone()),
        t.json("POST", "/api/conversions/eligibility", Some(input), 200)
    );
    assert!(t.launches().is_empty());
    let job_args = json!({"kind":"inspect","input_ids":[source],"idempotency_key":"mcp-inspect"});
    let job = ok("create_job", job_args.clone());
    assert_eq!(job["kind"], "inspect");
    assert_eq!(ok("create_job", job_args)["id"], job["id"]);
    let denied = call(
        &t,
        "create_job",
        json!({"kind":"plan","input_ids":[t.register("beta", "gguf", "/models/base.gguf")],
            "idempotency_key":"mcp-plan"}),
    );
    assert_eq!(denied["result"]["structuredContent"]["status"], 409);
    assert_eq!(
        ok("cancel_job", json!({"id":job["id"]}))["cancel_requested"],
        true
    );
    let id = json!({"id":"00000000-0000-0000-0000-000000000001"});
    for name in [
        "get_scratch_delta",
        "read_tensor_sensitivity",
        "read_circuit",
    ] {
        let reply = call(&t, name, id.clone());
        assert_eq!(reply["result"]["isError"], true, "{name}: {reply}");
        assert_eq!(
            reply["result"]["structuredContent"]["status"], 404,
            "{name}: {reply}"
        );
    }
    let reply = call(
        &t,
        "revert_indexed_scratch",
        json!({
            "id":id["id"],"sha256":"a".repeat(64),"idempotency_key":"revert-missing"
        }),
    );
    assert_eq!(reply["result"]["isError"], true, "{reply}");
    assert_eq!(
        reply["result"]["structuredContent"]["status"], 400,
        "{reply}"
    );
}

#[test]
fn mcp_manages_prompts_models_and_profile_revisions() {
    let mut t = Fixture::new();
    t.launch();
    let ok = |name, args| {
        let reply = call(&t, name, args);
        assert_eq!(reply["result"]["isError"], false, "{name}: {reply}");
        reply["result"]["structuredContent"].clone()
    };
    let prompt = ok(
        "create_prompt",
        json!({"name":"Trial","text":"original","idempotency_key":"mcp-prompt"}),
    );
    let updated = ok(
        "update_prompt",
        json!({"id":prompt["id"],"name":"Trial","text":"updated"}),
    );
    assert_eq!(updated["id"], prompt["id"]);
    assert_eq!(ok("get_state", json!({}))["prompts"], json!([updated]));
    assert_eq!(ok("delete_prompt", json!({"id":prompt["id"]})), json!({}));
    assert_eq!(ok("get_state", json!({}))["prompts"], json!([]));

    let path = t.path("keep.gguf");
    fs::write(&path, "keep these model bytes").unwrap();
    let model = t.register("alpha", "gguf", path.to_str().unwrap());
    assert_eq!(ok("forget_model", json!({"id":model})), json!({}));
    assert_eq!(ok("list_models", json!({}))["models"], json!([]));
    assert_eq!(fs::read_to_string(path).unwrap(), "keep these model bytes");

    let fields = json!({"format":"gguf","name":"Fixture","preset":"Q4_K_M","overrides":{}});
    let profile = ok("save_profile", fields.clone());
    assert_eq!(ok("save_profile", fields), profile);
    assert_eq!(ok("list_profiles", json!({}))["profiles"], json!([profile]));
    let options = ok(
        "get_profile_export_options",
        json!({"revision":profile["revision"]}),
    );
    assert_eq!(options["encoder"], "gguf");
    assert!(t.launches().is_empty());
}

#[test]
fn mcp_queue_duplicate_requires_explicit_opt_out() {
    let mut t = Fixture::new();
    fs::write(
        t.path("dispatch.json"),
        r#"{"hosts":{"alpha":{"local":true,"capabilities":{"trace":true}}}}"#,
    )
    .unwrap();
    t.touch("hold");
    t.launch();
    let model = t.register("alpha", "gguf", "/models/trace.gguf");
    let mut args = json!({"idempotency_key":"trace-first","input_ids":[model],"prompt":"one two",
        "options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":3}});
    let queue = |args: Value| {
        let reply = call(&t, "start_trace", args);
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        reply["result"]["structuredContent"].clone()
    };
    let original = queue(args.clone());
    assert_eq!(original["kind"], "trace");
    args["idempotency_key"] = json!("trace-match");
    let duplicate = json!({"id":original["id"],"duplicate_of":true});
    assert_eq!(queue(args.clone()), duplicate);

    args["idempotency_key"] = json!("trace-false");
    args["allow_duplicate"] = json!(false);
    assert_eq!(queue(args.clone()), duplicate);
    args["idempotency_key"] = json!("trace-repeat");
    args["allow_duplicate"] = json!(true);
    let repeat = queue(args.clone());
    assert_eq!(repeat["kind"], "trace");
    assert_ne!(repeat["id"], original["id"]);
    assert_eq!(queue(args.clone()), json!({"id":repeat["id"]}));
    assert_eq!(
        t.json("GET", "/api/state", None, 200)["jobs"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    args["allow_duplicate"] = json!("true");
    assert_eq!(call(&t, "start_trace", args)["error"]["code"], -32602);
}

#[test]
fn mcp_stateless_transport_uses_workbench_guards() {
    let mut t = Fixture::new();
    t.launch();
    let ping = json!({"jsonrpc":"2.0","method":"ping","id":"probe"});
    let headers = format!(
        "{ACCEPT}{VERSION}Origin: http://{}\r\nSec-Fetch-Site: same-origin\r\n",
        t.addr.unwrap()
    );
    let (status, body) = t.request("POST", "/mcp", Some(ping.clone()), &headers);
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap(),
        json!({"jsonrpc":"2.0","id":"probe","result":{}})
    );
    for bad in [
        "Origin: http://other.invalid\r\n",
        "Origin: null\r\n",
        "Host: other.invalid\r\n",
        "Sec-Fetch-Site: cross-site\r\n",
        "Sec-Fetch-Site: same-site\r\n",
        "Sec-Fetch-Site: same-origin\r\nSec-Fetch-Site: none\r\n",
    ] {
        assert_eq!(
            t.request(
                "POST",
                "/mcp",
                Some(ping.clone()),
                &format!("{ACCEPT}{bad}")
            )
            .0,
            403,
            "{bad}"
        );
        assert_eq!(t.request("GET", "/mcp", None, bad).0, 403, "{bad}");
    }
    assert_eq!(
        t.request("GET", "/mcp", None, "Accept: text/event-stream\r\n")
            .0,
        405
    );
    assert_eq!(t.request("POST", "/mcp", None, ACCEPT).0, 415);
    assert_eq!(
        t.request("POST", "/mcp", Some(ping.clone()), "Accept: text/plain\r\n")
            .0,
        406
    );
    let bad_version = format!("{ACCEPT}MCP-Protocol-Version: 1900-01-01\r\n");
    assert_eq!(t.request("POST", "/mcp", Some(ping), &bad_version).0, 400);
    let notification = json!({"jsonrpc":"2.0","method":"notifications/initialized"});
    assert_eq!(
        t.request("POST", "/mcp", Some(notification), ACCEPT),
        (202, String::new())
    );
    let (status, body) = t.request("POST", "/mcp", Some(json!([{}])), ACCEPT);
    assert_eq!(status, 400);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        -32600
    );
}

#[test]
fn mcp_routes_trace_and_intervention_tools_without_allowing_route_selection() {
    let mut t = Fixture::new();
    fs::write(
        t.path("dispatch.json"),
        json!({
            "hosts":{"alpha":{"local":true,"capabilities":{"trace":true}}}
        })
        .to_string(),
    )
    .unwrap();
    t.launch();
    let model = t.register("alpha", "gguf", "/models/trace.gguf");
    let ok = |name, args| {
        let reply = call(&t, name, args);
        assert_eq!(reply["result"]["isError"], false, "{name}: {reply}");
        reply["result"]["structuredContent"].clone()
    };
    let saved = ok(
        "create_intervention",
        json!({"idempotency_key":"mcp-steer","name":"Direction",
        "model_id":model,"model_sha256":"a".repeat(64),
        "interventions":[{"op":"add","layer":1,"role":"l_out","positions":[0],"vector":[1.,2.]}]}),
    );
    let second = ok(
        "new_intervention_version",
        json!({"id":saved["id"],"idempotency_key":"mcp-steer-2",
        "interventions":[{"op":"zero","layer":0,"role":"l_out","positions":[0]}]}),
    );
    assert_eq!(second["version"], 2);
    assert_eq!(
        ok("list_interventions", json!({}))["interventions"][0]["latest_version"],
        2
    );
    let first = json!({"id":saved["id"],"version":1});
    assert_eq!(ok("get_intervention", first.clone()), saved);
    let url = ok("export_control_vector", first);
    let (status, gguf) = t.bytes("GET", url["url"].as_str().unwrap());
    assert_eq!(status, 200);
    assert!(gguf.starts_with(b"GGUF"));
    let invalid = call(
        &t,
        "export_control_vector",
        json!({"id":saved["id"],"version":2}),
    );
    assert_eq!(invalid["result"]["isError"], true, "{invalid}");
    assert_eq!(invalid["result"]["structuredContent"]["status"], 400);

    let mut start = json!({"idempotency_key":"mcp-trace","input_ids":[model],"prompt":"one two",
        "options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":3}});
    start["kind"] = json!("convert");
    assert_eq!(
        call(&t, "start_trace", start.clone())["error"]["code"],
        -32602
    );
    start.as_object_mut().unwrap().remove("kind");
    let queued = ok("start_trace", start.clone());
    assert_eq!(queued["kind"], "trace");
    assert_eq!(ok("start_trace", start.clone())["id"], queued["id"]);
    let wait = |id: &Value| ok("get_job", json!({"id":id,"wait_ms":4000}));
    assert_eq!(wait(&queued["id"])["state"], "succeeded");
    let manifest = json!({"id":queued["id"],"view":"manifest","prompt":0});
    assert_eq!(ok("read_trace", manifest)["schema_version"], 1);
    let lens = json!({"id":queued["id"],"view":"logit_lens","layer":0,"start":0,"end":1});
    assert_eq!(ok("read_trace", lens)["rows"][0]["layer"], 0);
    let logits = json!({"id":queued["id"],"view":"model_logits","start":0,"end":1});
    assert_eq!(ok("read_trace", logits)["rows"][0]["top"][0]["token_id"], 1);
    let mut slice = json!({"id":queued["id"],"view":"tensor","layer":0,"role":"l_out"});
    let too_large = call(&t, "read_trace", slice.clone());
    assert_eq!(too_large["result"]["isError"], true, "{too_large}");
    assert_eq!(too_large["result"]["structuredContent"]["status"], 413);
    slice["start"] = json!(0);
    slice["end"] = json!(1);
    assert_eq!(
        ok("read_trace", slice.clone())["rows"][0]["data_base64"],
        "AACAPw=="
    );
    slice["role"] = json!("l_out&prompt=1");
    assert_eq!(call(&t, "read_trace", slice)["error"]["code"], -32602);
    assert_eq!(
        call(&t, "get_job", json!({"id":"../admin/state"}))["error"]["code"],
        -32602
    );

    start["idempotency_key"] = json!("mcp-trace-edit");
    start["options"]["interventions"] = second["interventions"].clone();
    let edited = ok("start_trace", start);
    assert_eq!(wait(&edited["id"])["state"], "succeeded");
    let diff = ok(
        "diff_traces",
        json!({"a":queued["id"],"b":edited["id"],"layer":0,"start":0,"end":1}),
    );
    assert_eq!(diff["activations"][0]["l2"], 1.);
    assert_eq!(diff["qualification"], "not release-qualified");
    assert_eq!(t.launches().len(), 2);
}

#[test]
fn mcp_capabilities_do_not_read_the_job_history() {
    let mut app = Fixture::new();
    app.launch();
    let before = call(&app, "get_state", json!({"capabilities_only":true}));
    // A body that is not text fails each read of the job list. (A list skips a
    // text body that only fails to decode.)
    rusqlite::Connection::open(app.path("state/controller.db"))
        .unwrap()
        .execute(
            "INSERT INTO jobs(id,state,body,envelope) VALUES ('unreadable','succeeded',X'00','x')",
            [],
        )
        .unwrap();
    let after = call(&app, "get_state", json!({"capabilities_only":true}));
    assert_eq!(after["result"]["isError"], false, "{after}");
    assert_eq!(
        after["result"]["structuredContent"]["capabilities"],
        before["result"]["structuredContent"]["capabilities"]
    );
    let full = call(&app, "get_state", json!({}));
    assert_eq!(full["result"]["isError"], true, "{full}");
}

#[test]
fn mcp_flow_tools_enforce_publish_safety_and_exclude_approve_and_hf_token() {
    let mut t = Fixture::new();
    fs::write(
        t.path("dispatch.json"),
        json!({"hosts":{"alpha":{"local":true,"capabilities":{
            "gguf_output":true,"gguf_quality":true,"publish_hf":true
        }}}})
        .to_string(),
    )
    .unwrap();
    t.touch("hold");
    t.launch();

    let (status, body) = t.request(
        "POST",
        "/mcp",
        Some(json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})),
        &format!("{ACCEPT}{VERSION}"),
    );
    assert_eq!(status, 200, "{body}");
    let listed: Value = serde_json::from_str(&body).unwrap();
    let tools = listed["result"]["tools"].as_array().unwrap();
    let find_tool = |name: &str| tools.iter().find(|entry| entry["name"] == name);
    for name in ["list_flows", "get_flow", "create_flow", "cancel_flow"] {
        assert!(find_tool(name).is_some(), "missing MCP flow tool {name}");
    }
    assert_eq!(
        find_tool("list_flows").unwrap()["annotations"]["readOnlyHint"],
        true
    );
    assert_eq!(
        find_tool("get_flow").unwrap()["annotations"]["readOnlyHint"],
        true
    );
    assert_eq!(
        find_tool("create_flow").unwrap()["annotations"]["readOnlyHint"],
        false
    );
    assert_eq!(
        find_tool("cancel_flow").unwrap()["annotations"]["readOnlyHint"],
        false
    );
    for entry in tools {
        let name = entry["name"].as_str().unwrap();
        assert!(
            !name.contains("approve"),
            "approval tool must not be exposed on MCP: {name}"
        );
        assert!(
            !name.contains("hf_token") && !name.contains("publish_hf"),
            "HF token/publish tool must not be exposed on MCP: {name}"
        );
    }
    assert!(
        find_tool("create_flow").unwrap()["inputSchema"]["properties"]
            .get("preauthorize_publish")
            .is_none(),
        "create_flow MCP schema must not expose preauthorize_publish"
    );

    let source = t.register("alpha", "gguf", "/models/source.gguf");

    let preauth = call(
        &t,
        "create_flow",
        json!({
            "idempotency_key": "mcp-flow-preauth",
            "name": "forbidden-preauth",
            "preauthorize_publish": true,
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "depends_on": [],
                    "config": {
                        "source": {"model_id": source},
                        "format": "gguf",
                        "host": "alpha",
                        "options": {"preset": "Q8_0"}
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"],
                    "config": {"skippable_when_preauthorized": true}
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": {"from_step": "conv", "output": "artifact_model_id"},
                        "repo_id": "org/model-q8"
                    }
                }
            ]
        }),
    );
    assert_eq!(preauth["error"]["code"], -32602, "{preauth}");

    let ungated = call(
        &t,
        "create_flow",
        json!({
            "idempotency_key": "mcp-flow-ungated",
            "name": "forbidden-ungated",
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "depends_on": [],
                    "config": {
                        "source": {"model_id": source},
                        "format": "gguf",
                        "host": "alpha",
                        "options": {"preset": "Q8_0"}
                    }
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["conv"],
                    "config": {
                        "source": {"from_step": "conv", "output": "artifact_model_id"},
                        "repo_id": "org/model-q8"
                    }
                }
            ]
        }),
    );
    assert_eq!(ungated["error"]["code"], -32602, "{ungated}");

    let ok = |name, args| {
        let reply = call(&t, name, args);
        assert_eq!(reply["result"]["isError"], false, "{name}: {reply}");
        reply["result"]["structuredContent"].clone()
    };
    let created = ok(
        "create_flow",
        json!({
            "idempotency_key": "mcp-flow-gated",
            "name": "safe-gated-flow",
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "depends_on": [],
                    "config": {
                        "source": {"model_id": source},
                        "format": "gguf",
                        "host": "alpha",
                        "options": {"preset": "Q8_0"}
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"],
                    "config": {"skippable_when_preauthorized": true}
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": {"from_step": "conv", "output": "artifact_model_id"},
                        "repo_id": "org/model-q8"
                    }
                }
            ]
        }),
    );
    assert_eq!(created["preauthorize_publish"], false);
    let flow_id = created["id"].as_str().unwrap();

    let listed_flows = ok("list_flows", json!({}));
    assert!(
        listed_flows["flows"]
            .as_array()
            .unwrap()
            .iter()
            .any(|flow| flow["id"] == flow_id),
        "{listed_flows}"
    );

    let detail = ok("get_flow", json!({"id": flow_id}));
    assert_eq!(detail["id"], flow_id);
    assert_eq!(detail["name"], "safe-gated-flow");

    let cancelled = ok("cancel_flow", json!({"id": flow_id}));
    assert_eq!(cancelled["status"], "cancelled");
}

#[test]
fn mcp_accepts_json_only_supports_compact_opt_in_long_wait_and_names_bad_args() {
    let mut t = Fixture::new();
    t.touch("hold");
    t.launch();

    // 1. Accept: application/json without text/event-stream succeeds on stateless POST /mcp.
    let ping = json!({"jsonrpc":"2.0","method":"ping","id":"json-only"});
    let (status, body) = t.request(
        "POST",
        "/mcp",
        Some(ping),
        &format!("Accept: application/json\r\n{VERSION}"),
    );
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["result"],
        json!({})
    );

    // 2. Argument validation errors name the offending field.
    let unknown = call(&t, "get_state", json!({"unexpected_flag": true}));
    assert_eq!(unknown["error"]["code"], -32602);
    assert!(
        unknown["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unexpected_flag"),
        "{unknown}"
    );
    let missing = call(&t, "get_job", json!({}));
    assert_eq!(missing["error"]["code"], -32602);
    assert!(
        missing["error"]["message"].as_str().unwrap().contains("id"),
        "{missing}"
    );
    let bad_query = call(&t, "list_jobs", json!({"limit": "bad"}));
    assert_eq!(bad_query["error"]["code"], -32602);
    assert!(
        bad_query["error"]["message"]
            .as_str()
            .unwrap()
            .contains("limit"),
        "{bad_query}"
    );
    let bad_wait = call(
        &t,
        "get_job",
        json!({"id":"00000000-0000-4000-8000-000000000001","wait_ms":30001}),
    );
    assert_eq!(bad_wait["error"]["code"], -32602);

    // 3. External compact opt-in outlines large responses with JSON Pointers.
    let folder = "m".repeat(120);
    for n in 0..350 {
        t.register(
            "alpha",
            "gguf",
            &format!("/models/{folder}/compact-{n:03}.gguf"),
        );
    }
    let full = call(&t, "get_state", json!({}))["result"]["structuredContent"].clone();
    assert!(full["models"].is_array(), "{full}");
    let compact =
        call(&t, "get_state", json!({"compact": true}))["result"]["structuredContent"].clone();
    assert_eq!(compact["models"]["pointer"], "/models", "{compact}");
    assert!(compact["models"]["omitted_bytes"].is_number(), "{compact}");

    // 4. get_job wait_ms > 5000 (up to 30000) wakes on SSE state change.
    let source = t.register("alpha", "gguf", "/models/sse-wait.gguf");
    let job = call(
        &t,
        "create_job",
        json!({"kind":"inspect","input_ids":[source],"idempotency_key":"sse-wait-test"}),
    )["result"]["structuredContent"]
        .clone();
    let job_id = job["id"].as_str().unwrap().to_owned();
    let hold_path = t.path("hold");
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        let _ = fs::remove_file(hold_path);
    });
    let waited = call(&t, "get_job", json!({"id": job_id, "wait_ms": 15000}));
    releaser.join().unwrap();
    assert_eq!(waited["result"]["isError"], false, "{waited}");
    assert_eq!(
        waited["result"]["structuredContent"]["state"], "succeeded",
        "{waited}"
    );
}
