use super::*;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use brewery_worker::trace;
use sha2::{Digest, Sha256};

#[test]
fn registered_evaluation_requires_operator_and_lists_only_metadata() {
    let mut app = Fixture::new();
    let credentials = app.path("evaluation-operator.json");
    let token = "a".repeat(64);
    fs::write(
        &credentials,
        json!({"operator":"test-operator","token":token}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&credentials, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts": {
            "alpha":{"local":true,"capabilities":{"trace":true,"behavior_direction":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch_with(&[("BREWERY_EVALUATION_OPERATOR_FILE", credentials)]);
    let source = |name: &str| {
        json!({
            "url": format!("https://example.test/repo/{}/{name}.jsonl", "a".repeat(40)),
            "sha256":"d".repeat(64), "size":128, "license":"CC0-1.0", "format":"jsonl",
            "field":"question", "system":"Name two garden plants."
        })
    };
    let data = json!({
        "name":"garden", "positive":source("positive"), "negative":source("negative"),
        "sizes":{"tune":1,"final_gate":1},
        "pins":{"tune":"b".repeat(64),"final_gate":"c".repeat(64)},
        "classifier":{"max_tokens":12,"classes":[
            {"name":"context","kind":"excluded","prefixes":["About:"]},
            {"name":"color","kind":"counts","substrings":["green"]}
        ]}
    });
    let register =
        |body, header| app.request("POST", "/api/admin/evaluation-sets", Some(body), header);
    assert_eq!(register(data.clone(), "").0, 403);
    assert_eq!(
        register(data.clone(), "Authorization: Bearer wrong\r\n").0,
        403
    );
    let auth = format!("Authorization: Bearer {token}\r\n");
    let mut bad = data.clone();
    bad["positive"]["url"] = json!("https://example.test/repo/main/positive.jsonl");
    assert_eq!(register(bad, &auth).0, 400);
    let mut bad = data.clone();
    bad["classifier"]["max_tokens"] = json!(129);
    assert_eq!(register(bad, &auth).0, 400);
    assert_eq!(register(data.clone(), &auth).0, 201);
    assert_eq!(register(data, &auth).0, 409);
    let split = |digit: &str| json!({"sha256":digit.repeat(64),"rows":2});
    let contrast = json!({"name":"shed","contrast_only":{"tune_sha256":"e".repeat(64),
        "sources":{"fit_positive":split("1"),"fit_negative":split("2"),
                   "screen_positive":split("3"),"screen_negative":split("4")}}});
    assert_eq!(register(contrast, &auth).0, 201);
    let (status, listed) = app.request("GET", "/api/evaluation-sets", None, "");
    assert_eq!(status, 200);
    let listed: Value = serde_json::from_str(&listed).unwrap();
    let item = &listed["sets"][0];
    assert_eq!(item["name"], "garden");
    assert_eq!(item["operator"], "test-operator");
    assert!(item["registered_at_ms"].as_u64().unwrap() > 0);
    assert_eq!(item["sizes"]["final_gate"], 1);
    assert!(item.get("pins").is_none());
    assert!(item.get("classifier").is_none());
    assert!(item.get("positive").is_none());
    let mcp = |name: &str| {
        let (status, reply) = app.request(
            "POST",
            "/mcp",
            Some(json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
                "params":{"name":name,"arguments":{}}})),
            "Accept: application/json, text/event-stream\r\n",
        );
        assert_eq!(status, 200, "{reply}");
        serde_json::from_str::<Value>(&reply).unwrap()
    };
    assert_eq!(
        mcp("list_evaluation_sets")["result"]["structuredContent"],
        listed
    );
    assert_eq!(
        mcp("register_evaluation_set")["error"]["message"],
        "unknown tool"
    );
    let model = app.register("alpha", "gguf", "/models/contrast.gguf");
    let sha = "a".repeat(64);
    let submit = |options: Value| {
        app.request(
            "POST",
            "/api/jobs",
            Some(json!({"kind":"behavior_direction","input_ids":[model],"options":options})),
            "",
        )
    };
    // The final-gate pin and unknown sets are refused before anything is queued.
    let (status, body) = submit(json!({
        "registered":{"name":"garden","sha256":"c".repeat(64)},
        "model_sha256":sha,"layers":[0,1]
    }));
    assert_eq!(status, 400, "{body}");
    let (status, body) = submit(json!({
        "registered":{"name":"missing"},"model_sha256":sha,"layers":[0,1]
    }));
    assert_eq!(status, 400, "{body}");
    // The mock worker echoes the stored result; the controller must have
    // completed the registered pin from its own store, not from the client.
    fs::write(
        app.path("direction-result.json"),
        json!({
            "kind":"behavior_direction","schema_version":2,"release_qualified":false,
            "model_id":model,"model_sha256":sha,"behavior":null,
            "registered":{"name":"garden","sha256":"b".repeat(64)},
            "contrast_sha256":"b".repeat(64),"position":null,
            "lanternfish_commit":trace::COMMIT,"executable_sha256":trace::SHA256,
            "fit":{"role":"l_out","train_pairs":3,"held_out_pairs":1,"selected_layer":1,
                 "layers":[{"layer":0,"norm":2.0,"unit_vector":[0.6,0.8],
                            "held_out_margin":0.2,"held_out_cohens_d":0.4,"mean_residual_norm":1.0},
                           {"layer":1,"norm":2.0,"unit_vector":[0.0,1.0],
                            "held_out_margin":0.25,"held_out_cohens_d":0.5,"mean_residual_norm":1.0}]}
        })
        .to_string(),
    )
    .unwrap();
    let dir = app.enqueue(
        json!({"kind":"behavior_direction","input_ids":[model],"options":{
            "registered":{"name":"garden"},"model_sha256":sha,"layers":[0,1]
        }}),
    );
    let job = app.await_job(&dir, |job| job["state"] == "succeeded");
    assert_eq!(
        job["options"]["registered"],
        json!({"name":"garden","sha256":"b".repeat(64)})
    );
    // The stored direction exports as the v2 bundle the import route consumes.
    let export = app.json(
        "GET",
        &format!("/api/directions/export?id={dir}"),
        None,
        200,
    );
    assert_eq!(export["id"], dir);
    assert_eq!(export["version"], 2);
    assert_eq!(export["model_id"], model);
    assert_eq!(export["manifest"]["model_sha256"], sha);
    assert_eq!(export["manifest"]["layer"], 1);
    let npy = STANDARD
        .decode(export["npy_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(npy.len(), export["bytes"].as_u64().unwrap() as usize);
    assert!(npy.starts_with(b"\x93NUMPY\x01\x00"));
    assert_eq!(
        format!("{:x}", Sha256::digest(&npy)),
        export["manifest"]["npy_sha256"].as_str().unwrap()
    );
    assert!(
        export["manifest"].get("provenance").is_some()
            && export["manifest"]["provenance"]
                .as_str()
                .unwrap()
                .starts_with("brewery:directions/")
    );
    assert_eq!(
        app.json(
            "GET",
            "/api/directions/export?id=00000000-0000-0000-0000-000000000000",
            None,
            404
        )["error"],
        "direction not found"
    );
    let (status, body) = app.request(
        "POST",
        "/api/scratch/00000000-0000-0000-0000-000000000000/search_ablation",
        Some(json!({
            "sha256":"a".repeat(64), "direction_id":"unused", "assets_id":"unused",
            "seed":1, "trial_budget":2, "max_children":1, "disk_budget_bytes":1073741824,
            "behavior_direction":{"prompt_sets":{"slop":"a".repeat(64),
                "sycophancy":"b".repeat(64),"response_length":"c".repeat(64)}},
            "registered_marker":{"name":"garden","partition":"final_gate"}
        })),
        "",
    );
    assert_eq!(status, 422, "{body}");
    // Refused at submit, not after the screen or the worker has run.
    let search = |body: Value| {
        app.request(
            "POST",
            "/api/scratch/00000000-0000-0000-0000-000000000000/search_ablation",
            Some(body),
            "",
        )
    };
    let gguf = json!({
        "sha256":"a".repeat(64), "direction_id":"unused", "assets_id":"unused",
        "seed":1, "trial_budget":3, "max_children":1, "disk_budget_bytes":1073741824,
        "behavior_direction":{"prompt_sets":{"slop":"a".repeat(64),
            "sycophancy":"b".repeat(64),"response_length":"c".repeat(64)}},
        "registered":{"name":"garden"}, "marker":"I"
    });
    let (status, body) = search(gguf.clone());
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("marker_tokens"), "{body}");
    let (status, body) = search(json!({
        "sha256":"a".repeat(64), "direction_id":"unused", "source_layer":0, "seed":1,
        "targets":["residual"], "registered":{"name":"garden"},
        "marker":"I", "marker_tokens":[40]
    }));
    assert_eq!(status, 400, "{body}");
    assert!(
        body.contains("HGN screening does not support registered"),
        "{body}"
    );
    let mut contrast = gguf;
    contrast["registered"] = json!({"name":"shed"});
    contrast["marker_tokens"] = json!([40]);
    let (status, body) = search(contrast);
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("contrast-only"), "{body}");
}
