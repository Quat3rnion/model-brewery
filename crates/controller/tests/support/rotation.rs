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
    app.launch();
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
    app.launch();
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
