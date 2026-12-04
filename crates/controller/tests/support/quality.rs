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
