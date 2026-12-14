use super::*;

fn configure_portable(app: &Fixture, enabled: bool) {
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"portable_inspect":enabled}},
            "beta":{"local":true,"capabilities":{"portable_inspect":enabled}}
        }})
        .to_string(),
    )
    .unwrap();
}

#[test]
fn portable_inspect_requires_opt_in_and_a_local_eligible_route() {
    let mut app = Fixture::new();
    configure_portable(&app, false);
    app.launch();
    // Registration is independent of the compute opt-in, for files and directories.
    let file = app.register("alpha", "weights", "/models/sample.npy");
    let dir = app.register("alpha", "weights", "/models/bundle");
    let submit = |input: &str, options: Value, host: Value| json!({"kind":"portable_inspect","host":host,"input_ids":[input],"options":options});
    let refused = app.json(
        "POST",
        "/api/jobs",
        Some(submit(
            &file,
            json!({"offset":0,"limit":64}),
            json!("alpha"),
        )),
        409,
    );
    assert!(
        refused["error"]
            .as_str()
            .is_some_and(|text| text.contains("portable weight inspector")),
        "{refused}"
    );
    app.stop();
    configure_portable(&app, true);
    app.launch();
    // Options must match the published request shapes exactly.
    for options in [
        json!({"offset":0,"limit":129}),
        json!({"offset":0}),
        json!({"tensor":"t","start":0,"count":1025}),
        json!({"tensor":"t","start":0,"count":2,"extra":1}),
    ] {
        app.json(
            "POST",
            "/api/jobs",
            Some(submit(&file, options, json!("alpha"))),
            400,
        );
    }
    // Kinds outside the read-only route are refused even when registered.
    let assets = app.register("alpha", "assets", "/models/assets");
    app.json(
        "POST",
        "/api/jobs",
        Some(submit(
            &assets,
            json!({"offset":0,"limit":8}),
            json!("alpha"),
        )),
        400,
    );
    // The route is local: the input's own host, never auto or another worker.
    app.json(
        "POST",
        "/api/jobs",
        Some(submit(&file, json!({"offset":0,"limit":8}), json!("auto"))),
        400,
    );
    app.json(
        "POST",
        "/api/jobs",
        Some(submit(&file, json!({"offset":0,"limit":8}), json!("beta"))),
        400,
    );
    // No prompt is accepted.
    let created = app.json(
        "POST",
        "/api/prompts",
        Some(json!({"name":"probe","text":"inspect"})),
        201,
    );
    let prompt = id(&created);
    let mut with_prompt = submit(&file, json!({"offset":0,"limit":8}), json!("alpha"));
    with_prompt["prompt_id"] = json!(prompt);
    app.json("POST", "/api/jobs", Some(with_prompt), 400);
    // A valid page and a valid slice queue on the input's own host.
    for options in [
        json!({"offset":0,"limit":64}),
        json!({"tensor":"sample","start":0,"count":4}),
    ] {
        let job = app.enqueue(submit(&dir, options, json!("alpha")));
        app.await_job(&job, |row| row["state"] == "succeeded");
        let launches = app.launches();
        assert!(
            launches
                .iter()
                .any(|line| line == &format!("{job} start alpha")),
            "{launches:?}"
        );
    }
    app.stop();
}
