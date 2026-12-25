use super::*;

#[test]
fn qsa_persists_verified_teacher_digest_and_rejects_inconsistent_result() {
    let mut fx = Fixture::new();
    let mut config: Value =
        serde_json::from_str(&fs::read_to_string(fx.path("dispatch.json")).unwrap()).unwrap();
    config["hosts"]["alpha"]["capabilities"] = json!({"qsa_train":true,"hf_download":true});
    fs::write(fx.path("dispatch.json"), config.to_string()).unwrap();
    for marker in ["qsa-runtime-ready", "qsa-record-pin"] {
        fs::write(fx.path(marker), "").unwrap();
    }
    fx.launch();
    // The downloaded snapshot's accepted manifest fingerprint is 'a' * 64
    // in this fixture, whereas the structurally consistent trainer receipt
    // describes different bytes.
    let download = fx.enqueue(json!({
        "kind":"hf_download","host":"alpha","options":{"repo_id":"example/teacher"}
    }));
    let download = fx.await_job(&download, |row| row["state"] == "succeeded");
    let teacher = &download["result"]["library_model_id"];
    let pinned_sha = &download["result"]["artifact"]["sha256"];
    let train = fx.register("alpha", "qsa-corpus", "/models/train.txt");
    let eval = fx.register("alpha", "qsa-corpus", "/models/eval.txt");
    let request = json!({
        "kind":"qsa_train","input_ids":[teacher, train, eval],
        "options":{"steps":2,"seq_len":32,"seed":42,"lr":0.001}
    });
    let mut override_request = request.clone();
    override_request["options"]["qsa_teacher_sha256"] = pinned_sha.clone();
    fx.json("POST", "/api/jobs", Some(override_request), 400);
    let id = fx.enqueue(request);
    let row = fx.await_job(&id, |row| {
        matches!(row["state"].as_str(), Some("failed" | "succeeded"))
    });
    let observed: Value =
        serde_json::from_str(&fs::read_to_string(fx.path(&format!("{id}.qsa-pin"))).unwrap())
            .unwrap();
    assert_eq!(
        observed, *pinned_sha,
        "the queued teacher attestation did not reach dispatch"
    );
    assert_eq!(row["state"], "failed", "{row}");
    assert!(row.get("result").is_none());
}

#[test]
fn qsa_receipt_requires_feasible_heldout_query_counts() {
    let mut fx = Fixture::new();
    let mut config: Value =
        serde_json::from_str(&fs::read_to_string(fx.path("dispatch.json")).unwrap()).unwrap();
    config["hosts"]["alpha"]["capabilities"]["qsa_train"] = json!(true);
    fs::write(fx.path("dispatch.json"), config.to_string()).unwrap();
    fs::write(fx.path("qsa-runtime-ready"), "").unwrap();
    fx.launch();
    let teacher = fx.register("alpha", "hf", "/models/qwen");
    let train = fx.register("alpha", "qsa-corpus", "/models/train.txt");
    let eval = fx.register("alpha", "qsa-corpus", "/models/eval.txt");
    for (length, queries, capture_queries, expected) in [
        (2051, 16 * 2048, 16, "failed"), // No query has more than 512 visible blocks.
        (2052, 16 * 2049 + 1, 16, "failed"), // Scoreable rows must repeat in every layer.
        (2052, 16 * 2049, 1, "failed"),  // The same holds for competitive rows.
        (8, 16 * 6, 0, "failed"),        // An 8-token batch contributes exactly five rows.
        (2052, 16 * (2049 + 4), 16, "failed"), // A seven-token remainder is not scored.
        (2052, 16 * (2049 + 5), 16, "succeeded"), // One full batch and one eight-token tail.
        (2051, 16 * 2048, 0, "succeeded"),
    ] {
        fs::write(
            fx.path("qsa-counts.json"),
            json!([queries, capture_queries]).to_string(),
        )
        .unwrap();
        let id = fx.enqueue(json!({
            "kind":"qsa_train","input_ids":[teacher, train, eval],
            "options":{"steps":2,"seq_len":length,"seed":42,"lr":0.001}
        }));
        let row = fx.await_job(&id, |row| {
            matches!(row["state"].as_str(), Some("failed" | "succeeded"))
        });
        assert_eq!(
            row["state"], expected,
            "length={length}, queries={queries}, capture_queries={capture_queries}: {row}"
        );
        assert_eq!(row["has_result"], expected == "succeeded");
    }
    let state = fx.json("GET", "/api/state", None, 200);
    assert_eq!(
        state["models"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["kind"] == "qsa-indexer")
            .count(),
        2
    );
}

#[test]
fn qsa_training_requires_separate_inputs_and_verified_publication() {
    let mut fx = Fixture::new();
    let mut config: Value =
        serde_json::from_str(&fs::read_to_string(fx.path("dispatch.json")).unwrap()).unwrap();
    config["hosts"]["alpha"]["capabilities"]["qsa_train"] = json!(true);
    config["hosts"]["beta"]["capabilities"]["qsa_train"] = json!(true);
    fs::write(fx.path("dispatch.json"), config.to_string()).unwrap();
    fx.launch();
    let model = |host: &str, path: &str, kind: &str| {
        fx.json(
            "POST",
            "/api/models",
            Some(json!({"host":host,"path":path,"kind":kind})),
            201,
        )["id"]
            .clone()
    };
    let teacher = model("alpha", "/models/qwen", "hf");
    let train = model("alpha", "/models/train.jsonl", "qsa-corpus");
    let eval = model("alpha", "/models/eval.jsonl", "qsa-corpus");
    let foreign = model("beta", "/models/eval.jsonl", "qsa-corpus");
    fx.json(
        "POST",
        "/api/models",
        Some(json!({"host":"alpha","path":"/models/fake.safetensors","kind":"qsa-indexer"})),
        400,
    );
    let job = |heldout: &Value| {
        json!({"kind":"qsa_train","input_ids":[teacher, train, heldout],
            "options":{"steps":2,"seq_len":32,"seed":42,"lr":0.001}})
    };
    fx.json("POST", "/api/jobs", Some(job(&eval)), 409);
    fx.stop();
    fs::write(fx.path("qsa-runtime-ready"), "").unwrap();
    fx.launch();
    fx.json("POST", "/api/jobs", Some(job(&train)), 400);
    fx.json("POST", "/api/jobs", Some(job(&foreign)), 400);
    let mut bad_options = job(&eval);
    bad_options["options"]["output_format"] = json!("gguf");
    fx.json("POST", "/api/jobs", Some(bad_options), 400);
    let submit = || {
        fx.await_job(&fx.enqueue(job(&eval)), |detail| {
            matches!(detail["state"].as_str(), Some("failed" | "succeeded"))
        })
    };
    fs::write(fx.path("qsa-wrong-teacher"), "").unwrap();
    assert_eq!(submit()["state"], "failed");
    fs::remove_file(fx.path("qsa-wrong-teacher")).unwrap();
    fs::write(fx.path("qsa-fake-capture"), "").unwrap();
    assert_eq!(submit()["state"], "failed");
    fs::remove_file(fx.path("qsa-fake-capture")).unwrap();
    fs::write(fx.path("hold"), "").unwrap();
    fs::write(fx.path("qsa-races-cancel"), "").unwrap();
    let id = fx.enqueue(job(&eval));
    fx.await_job(&id, |job| job["progress"] == "worker progress");
    fx.cancel(&id);
    let cancelled = fx.await_job(&id, |job| job["state"] == "cancelled");
    assert!(cancelled.get("result").is_none());
    fs::remove_file(fx.path("hold")).unwrap();
    let completed = submit();
    assert_eq!(completed["state"], "succeeded", "{completed}");
    let library_id = &completed["result"]["library_model_id"];
    assert!(library_id.is_string());
    let state = fx.json("GET", "/api/state", None, 200);
    let artifacts: Vec<_> = state["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["kind"] == "qsa-indexer")
        .collect();
    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0]["id"], *library_id);
    assert_eq!(completed["result"]["teacher"]["id"], teacher);
    assert_eq!(artifacts[0]["qsa_provenance"]["teacher_model_id"], teacher);
    assert_eq!(
        artifacts[0]["qsa_provenance"]["teacher_sha256"],
        completed["result"]["teacher"]["sha256"]
    );
    fx.json(
        "POST",
        "/api/jobs",
        Some(json!({
            "kind":"convert","input_ids":[teacher, library_id]
        })),
        400,
    );
}

#[test]
fn a_slow_startup_probe_does_not_hold_back_the_listener() {
    let mut fx = Fixture::new();
    let mut config: Value =
        serde_json::from_str(&fs::read_to_string(fx.path("dispatch.json")).unwrap()).unwrap();
    config["hosts"]["alpha"]["capabilities"]["qsa_train"] = json!(true);
    fs::write(fx.path("dispatch.json"), config.to_string()).unwrap();
    fs::write(fx.path("qsa-runtime-ready"), "").unwrap();
    fs::write(fx.path("qsa-probe-delay"), "").unwrap();
    fx.launch();
    let qsa = || fx.json("GET", "/api/state", None, 200)["hosts"][0].clone();
    let host = qsa();
    assert_eq!(host["capabilities"]["qsa_train"], false, "unprobed: {host}");
    fs::remove_file(fx.path("qsa-probe-delay")).unwrap();
    wait_for(|| (qsa()["capabilities"]["qsa_train"] == true).then_some(()));
}
