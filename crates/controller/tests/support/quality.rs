use super::*;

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
    app.launch();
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
#[ignore = "requires brewery-dispatch and brewery-worker in BREWERY_TEST_BIN_DIR"]
fn offline_jobs_obey_infrastructure_job_denials() {
    let bin = PathBuf::from(std::env::var_os("BREWERY_TEST_BIN_DIR").unwrap())
        .canonicalize()
        .unwrap();
    let mut app = Fixture::new();
    let source_dir = app.path("sources");
    fs::create_dir(&source_dir).unwrap();
    let source_path = source_dir.join("model.gguf");
    fs::write(&source_path, b"test model").unwrap();
    // Keep inference itself deterministic; the real controller, dispatcher
    // and worker must carry the request through to this fixture engine.
    let engine = app.path("fixture-engine");
    fs::write(
        &engine,
        "#!/bin/sh\nprintf '%s\\n' '{\"fixture_engine\":true}'\n",
    )
    .unwrap();
    fs::set_permissions(&engine, fs::Permissions::from_mode(0o700)).unwrap();
    let digest = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(fs::read(&engine).unwrap()))
    };
    let python = std::process::Command::new("python3")
        .args([
            "-I",
            "-B",
            "-S",
            "-c",
            "import sys, sysconfig; print(sys.executable); print(sysconfig.get_path('stdlib'))",
        ])
        .output()
        .unwrap();
    let output = String::from_utf8(python.stdout).unwrap();
    let (python, stdlib) = output.trim().split_once('\n').unwrap();
    let python_pin = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(fs::read(python).unwrap()))
    };
    let libraries = std::process::Command::new("ldd")
        .arg(python)
        .output()
        .unwrap();
    let libraries = String::from_utf8(libraries.stdout).unwrap();
    let libraries = libraries
        .split_whitespace()
        .filter(|path| path.starts_with('/'))
        .collect::<Vec<_>>()
        .join(":");
    let worker_config = app.path("worker.json");
    fs::write(
        &worker_config,
        json!({
            "root": app.path("worker"), "source_roots": [source_dir], "disk_reserve_bytes": 0,
            "engine": engine,
            "engine_env": {
                "BREWERY_RUNTIME_EVAL": engine, "BREWERY_RUNTIME_EVAL_PYTHON": python,
                "BREWERY_RUNTIME_EVAL_SHA256": digest,
                "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": python_pin,
                "BREWERY_GGUF_LLAMA_SERVER": engine,
                "BREWERY_GGUF_LLAMA_SERVER_SHA256": digest,
                "BREWERY_OFFLINE_SYSTEM_LIBRARIES": libraries,
                "BREWERY_OFFLINE_PYTHON_STDLIB": stdlib
            }
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({
            "hosts": {"alpha": {"local": true, "worker": bin.join("brewery-worker"),
                "config": worker_config, "capabilities": {"gguf_generate": true,
                    "generate": true}}}
        })
        .to_string(),
    )
    .unwrap();
    app.launch_with(&[("BREWERY_DISPATCH", bin.join("brewery-dispatch"))]);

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

    set_policy(0, ["generate"]);
    denied(generate.clone());
    succeeds(evaluate.clone());
    set_policy(1, ["evaluate"]);
    denied(evaluate);
    succeeds(generate);
}
