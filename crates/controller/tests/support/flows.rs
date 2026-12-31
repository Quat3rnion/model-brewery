use super::*;

fn raw_request(
    app: &Fixture,
    method: &str,
    path: &str,
    body: Option<Value>,
    headers: &str,
) -> (u16, String) {
    app.request(method, path, body, headers)
}

fn raw_json(
    app: &Fixture,
    method: &str,
    path: &str,
    body: Option<Value>,
    headers: &str,
    expected: u16,
) -> Value {
    let (status, text) = raw_request(app, method, path, body, headers);
    assert_eq!(status, expected, "{method} {path}: {text}");
    serde_json::from_str(&text).unwrap()
}

fn flow_step<'a>(flow: &'a Value, step_id: &str) -> &'a Value {
    flow["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|step| step["step_id"] == step_id)
        .unwrap_or_else(|| panic!("missing step '{step_id}' in {flow}"))
}

fn await_flow(app: &Fixture, flow_id: &str, predicate: impl Fn(&Value) -> bool) -> Value {
    wait_for_timeout(Duration::from_secs(15), || {
        let flow = raw_json(app, "GET", &format!("/api/flows/{flow_id}"), None, "", 200);
        predicate(&flow).then_some(flow)
    })
}

fn launch_with_operator(app: &mut Fixture) -> String {
    let operator = app.path("hf-operator");
    let token = "e".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture-op","token":token}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator)]);
    token
}

fn launched_kinds(app: &Fixture) -> Vec<String> {
    app.launches()
        .into_iter()
        .filter_map(|line| line.split_whitespace().next().map(str::to_owned))
        .map(|job_id| app.detail(&job_id)["kind"].as_str().unwrap().to_owned())
        .collect()
}

fn configure_hosts(app: &Fixture) {
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"gguf_output":true,"gguf_quality":true,"publish_hf":true}},
            "beta":{"local":true,"capabilities":{"gguf_output":true,"publish_hf":true}}
        }})
        .to_string(),
    )
    .unwrap();
}

#[test]
fn flow_executes_branching_dag_and_pauses_at_approval_gate_before_publish() {
    let mut app = Fixture::new();
    configure_hosts(&app);
    let operator_token = launch_with_operator(&mut app);
    app.touch("conversion-fixture");
    let source = app.register("alpha", "gguf", "/models/source.gguf");

    // Missing Idempotency-Key must be rejected.
    let flow_body = json!({
        "name": "branching-release",
        "preauthorize_publish": false,
        "fail_fast": true,
        "steps": [
            {
                "step_id": "stock_q8",
                "kind": "convert",
                "depends_on": [],
                "config": {
                    "source": { "model_id": source },
                    "format": "gguf",
                    "options": { "preset": "Q8_0" }
                }
            },
            {
                "step_id": "branch_q6",
                "kind": "convert",
                "depends_on": [],
                "config": {
                    "source": { "model_id": source },
                    "format": "gguf",
                    "options": { "preset": "Q6_K" }
                }
            },
            {
                "step_id": "gate",
                "kind": "approval_gate",
                "depends_on": ["stock_q8", "branch_q6"],
                "config": { "skippable_when_preauthorized": false }
            },
            {
                "step_id": "upload_stock",
                "kind": "publish_hf",
                "depends_on": ["gate"],
                "config": {
                    "source": { "from_step": "stock_q8", "output": "artifact_model_id" },
                    "repo_id": "org/fixture-q8"
                }
            },
            {
                "step_id": "upload_branch",
                "kind": "publish_hf",
                "depends_on": ["gate"],
                "config": {
                    "source": { "from_step": "branch_q6", "output": "artifact_model_id" },
                    "repo_id": "org/fixture-q6"
                }
            }
        ]
    });
    raw_json(&app, "POST", "/api/flows", Some(flow_body.clone()), "", 400);

    // Invalid DAG (hgn -> publish_hf) must be rejected.
    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [
                {
                    "step_id": "hgn",
                    "kind": "convert",
                    "config": { "source": { "model_id": source }, "format": "hgn" }
                },
                {
                    "step_id": "up",
                    "kind": "publish_hf",
                    "depends_on": ["hgn"],
                    "config": {
                        "source": { "from_step": "hgn", "output": "artifact_model_id" },
                        "repo_id": "org/bad"
                    }
                }
            ]
        })),
        "Idempotency-Key: bad-dag\r\n",
        400,
    );

    let created = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(flow_body.clone()),
        "Idempotency-Key: branch-flow-1\r\n",
        201,
    );
    let flow_id = created["id"].as_str().unwrap().to_owned();
    assert_eq!(created["qualification"], "not release-qualified");
    let replayed = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(flow_body),
        "Idempotency-Key: branch-flow-1\r\n",
        200,
    );
    assert_eq!(replayed["id"], flow_id);

    let paused = await_flow(&app, &flow_id, |f| f["status"] == "awaiting_approval");
    assert_eq!(flow_step(&paused, "stock_q8")["status"], "succeeded");
    assert_eq!(
        flow_step(&paused, "stock_q8")["outputs"]["quality_status"],
        "passed"
    );
    assert_eq!(flow_step(&paused, "branch_q6")["status"], "succeeded");
    assert_eq!(
        flow_step(&paused, "branch_q6")["outputs"]["quality_status"],
        "passed"
    );
    assert_eq!(flow_step(&paused, "gate")["status"], "waiting_approval");
    assert_eq!(flow_step(&paused, "upload_stock")["status"], "pending");
    assert_eq!(flow_step(&paused, "upload_branch")["status"], "pending");
    assert!(
        !launched_kinds(&app).iter().any(|k| k == "publish_hf"),
        "publish_hf must not launch before approval"
    );

    let listed = raw_json(&app, "GET", "/api/flows?limit=10", None, "", 200);
    assert_eq!(listed["flows"][0]["id"], flow_id);

    // Approving a gate that leads to publish_hf requires operator auth.
    raw_json(
        &app,
        "POST",
        &format!("/api/flows/{flow_id}/steps/gate/approve"),
        Some(json!({})),
        "",
        403,
    );

    let approved = raw_json(
        &app,
        "POST",
        &format!("/api/flows/{flow_id}/steps/gate/approve"),
        Some(json!({})),
        &format!("Authorization: Bearer {operator_token}\r\n"),
        200,
    );
    assert_eq!(flow_step(&approved, "gate")["status"], "succeeded");
    assert_eq!(flow_step(&approved, "gate")["approved_by"], "fixture-op");

    let done = await_flow(&app, &flow_id, |f| {
        matches!(f["status"].as_str(), Some("succeeded" | "failed"))
    });
    assert_eq!(done["status"], "succeeded", "{done}");
    assert_eq!(flow_step(&done, "upload_stock")["status"], "succeeded");
    assert_eq!(
        flow_step(&done, "upload_stock")["outputs"]["verified"],
        true
    );
    assert_eq!(
        flow_step(&done, "upload_stock")["outputs"]["repo_id"],
        "org/fixture-q8"
    );
    assert_eq!(flow_step(&done, "upload_branch")["status"], "succeeded");
    assert_eq!(
        flow_step(&done, "upload_branch")["outputs"]["verified"],
        true
    );
    assert_eq!(
        flow_step(&done, "upload_branch")["outputs"]["repo_id"],
        "org/fixture-q6"
    );
    assert_eq!(done["child_state"]["stock_q8"]["kind"], "conversion");
    assert_eq!(done["child_state"]["stock_q8"]["quality_status"], "passed");
    assert_eq!(done["child_state"]["upload_stock"]["kind"], "job");
    assert_eq!(done["child_state"]["upload_stock"]["state"], "succeeded");
}

#[test]
fn preauthorized_flow_auto_publishes_only_when_quality_status_is_passed_otherwise_pauses() {
    let mut app = Fixture::new();
    configure_hosts(&app);
    app.launch();
    app.touch("conversion-fixture");
    app.json(
        "PUT",
        "/api/settings/hf-token",
        Some(json!({"token": "hf_fixture_VaultFlowTestToken_01"})),
        200,
    );
    let alpha_src = app.register("alpha", "gguf", "/models/alpha.gguf");
    let beta_src = app.register("beta", "gguf", "/models/beta.gguf");

    let gated_flow = |source: &str, repo: &str| {
        json!({
            "preauthorize_publish": true,
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "config": {
                        "source": { "model_id": source },
                        "format": "gguf",
                        "options": { "preset": "Q8_0" }
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"],
                    "config": { "skippable_when_preauthorized": true }
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": { "from_step": "conv", "output": "artifact_model_id" },
                        "repo_id": repo
                    }
                }
            ]
        })
    };

    // Case A: quality_status == "passed" auto-skips gate and publishes.
    let passed = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(gated_flow(&alpha_src, "org/passed")),
        "Idempotency-Key: preauth-pass\r\n",
        201,
    );
    let passed_id = passed["id"].as_str().unwrap();
    assert_eq!(passed["authorized_by"], "vault-operator");
    let passed_done = await_flow(&app, passed_id, |f| {
        matches!(f["status"].as_str(), Some("succeeded" | "failed"))
    });
    assert_eq!(passed_done["status"], "succeeded", "{passed_done}");
    assert_eq!(flow_step(&passed_done, "gate")["status"], "succeeded");
    assert_eq!(
        flow_step(&passed_done, "gate")["outputs"]["auto_approved"],
        true
    );
    assert_eq!(flow_step(&passed_done, "pub")["status"], "succeeded");
    let publishes_after_pass = launched_kinds(&app)
        .into_iter()
        .filter(|k| k == "publish_hf")
        .count();
    assert_eq!(publishes_after_pass, 1);

    // Case B1: quality_status == "not_checked" pauses; approving without override_reason refuses publish.
    let unchecked_refuse = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(gated_flow(&beta_src, "org/unchecked-refuse")),
        "Idempotency-Key: preauth-unchecked-1\r\n",
        201,
    );
    let ur_id = unchecked_refuse["id"].as_str().unwrap();
    let ur_paused = await_flow(&app, ur_id, |f| f["status"] == "awaiting_approval");
    assert_eq!(
        flow_step(&ur_paused, "conv")["outputs"]["quality_status"],
        "not_checked"
    );
    assert_eq!(flow_step(&ur_paused, "gate")["status"], "waiting_approval");
    assert!(
        flow_step(&ur_paused, "gate")["outputs"]["preauth_blocked_reason"]
            .as_str()
            .unwrap()
            .contains("not_checked"),
        "{ur_paused}"
    );
    assert_eq!(
        launched_kinds(&app)
            .into_iter()
            .filter(|k| k == "publish_hf")
            .count(),
        1
    );
    raw_json(
        &app,
        "POST",
        &format!("/api/flows/{ur_id}/steps/gate/approve"),
        Some(json!({})),
        "",
        200,
    );
    let ur_failed = await_flow(&app, ur_id, |f| {
        matches!(f["status"].as_str(), Some("succeeded" | "failed"))
    });
    assert_eq!(ur_failed["status"], "failed", "{ur_failed}");
    assert_eq!(flow_step(&ur_failed, "pub")["status"], "failed");
    assert!(
        flow_step(&ur_failed, "pub")["error"]
            .as_str()
            .unwrap()
            .contains("override_reason"),
        "{ur_failed}"
    );
    assert_eq!(
        launched_kinds(&app)
            .into_iter()
            .filter(|k| k == "publish_hf")
            .count(),
        1
    );

    // Case B2: manual approval WITH override_reason allows publish.
    let unchecked_ok = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(gated_flow(&beta_src, "org/unchecked-ok")),
        "Idempotency-Key: preauth-unchecked-2\r\n",
        201,
    );
    let uo_id = unchecked_ok["id"].as_str().unwrap();
    await_flow(&app, uo_id, |f| f["status"] == "awaiting_approval");
    raw_json(
        &app,
        "POST",
        &format!("/api/flows/{uo_id}/steps/gate/approve"),
        Some(json!({"override_reason": "operator reviewed unchecked export"})),
        "",
        200,
    );
    let uo_done = await_flow(&app, uo_id, |f| {
        matches!(f["status"].as_str(), Some("succeeded" | "failed"))
    });
    assert_eq!(uo_done["status"], "succeeded", "{uo_done}");
    assert_eq!(flow_step(&uo_done, "pub")["status"], "succeeded");
    assert_eq!(
        flow_step(&uo_done, "gate")["override_reason"],
        "operator reviewed unchecked export"
    );

    // Case C: pre-authorized flow with NO approval gate on unchecked artifact fails closed.
    let no_gate = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "preauthorize_publish": true,
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "config": {
                        "source": { "model_id": beta_src },
                        "format": "gguf",
                        "options": { "preset": "Q8_0" }
                    }
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["conv"],
                    "config": {
                        "source": { "from_step": "conv", "output": "artifact_model_id" },
                        "repo_id": "org/unchecked-no-gate"
                    }
                }
            ]
        })),
        "Idempotency-Key: preauth-no-gate\r\n",
        201,
    );
    let ng_failed = await_flow(&app, no_gate["id"].as_str().unwrap(), |f| {
        matches!(f["status"].as_str(), Some("succeeded" | "failed"))
    });
    assert_eq!(ng_failed["status"], "failed", "{ng_failed}");
    assert_eq!(flow_step(&ng_failed, "pub")["status"], "failed");
    assert_eq!(
        launched_kinds(&app)
            .into_iter()
            .filter(|k| k == "publish_hf")
            .count(),
        2
    );
}

#[test]
fn flow_survives_controller_restart_without_duplicate_step_submissions() {
    let mut app = Fixture::new();
    configure_hosts(&app);
    app.launch();
    app.touch("conversion-fixture");
    app.touch("hold");
    app.json(
        "PUT",
        "/api/settings/hf-token",
        Some(json!({"token": "hf_fixture_RestartFlowToken_02"})),
        200,
    );
    let source = app.register("alpha", "gguf", "/models/restart.gguf");

    let created = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "name": "restart-test",
            "preauthorize_publish": true,
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "config": {
                        "source": { "model_id": source },
                        "format": "gguf",
                        "options": { "preset": "Q8_0" }
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"],
                    "config": { "skippable_when_preauthorized": true }
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": { "from_step": "conv", "output": "artifact_model_id" },
                        "repo_id": "org/restart-ok"
                    }
                }
            ]
        })),
        "Idempotency-Key: restart-flow-1\r\n",
        201,
    );
    let flow_id = created["id"].as_str().unwrap().to_owned();
    let running = await_flow(&app, &flow_id, |f| {
        flow_step(f, "conv")["status"] == "running"
            && flow_step(f, "conv")["child_ref"]["conversion_id"].is_string()
    });
    let conv_id = flow_step(&running, "conv")["child_ref"]["conversion_id"]
        .as_str()
        .unwrap()
        .to_owned();
    wait_for(|| (!app.launches().is_empty()).then_some(()));

    app.stop();
    app.launch();

    let reloaded = raw_json(&app, "GET", &format!("/api/flows/{flow_id}"), None, "", 200);
    assert_eq!(reloaded["status"], "running");
    assert_eq!(
        flow_step(&reloaded, "conv")["child_ref"]["conversion_id"],
        conv_id
    );

    app.remove("hold");
    let done = await_flow(&app, &flow_id, |f| {
        matches!(f["status"].as_str(), Some("succeeded" | "failed"))
    });
    assert_eq!(done["status"], "succeeded", "{done}");

    let launches = launched_kinds(&app);
    for kind in [
        "inspect",
        "plan",
        "convert",
        "verify",
        "runtime",
        "publish_hf",
    ] {
        let count = launches.iter().filter(|k| k.as_str() == kind).count();
        assert_eq!(
            count, 1,
            "expected 1 launch of '{kind}', got {count}: {launches:?}"
        );
    }
}

#[test]
fn flow_cancel_stops_active_children_and_skips_pending_steps() {
    let mut app = Fixture::new();
    configure_hosts(&app);
    let _token = launch_with_operator(&mut app);
    app.touch("conversion-fixture");
    app.touch("hold");
    let source = app.register("alpha", "gguf", "/models/cancel.gguf");

    let created = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "name": "cancel-test",
            "preauthorize_publish": false,
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "config": {
                        "source": { "model_id": source },
                        "format": "gguf",
                        "options": { "preset": "Q8_0" }
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"]
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": { "from_step": "conv", "output": "artifact_model_id" },
                        "repo_id": "org/never"
                    }
                }
            ]
        })),
        "Idempotency-Key: cancel-flow-1\r\n",
        201,
    );
    let flow_id = created["id"].as_str().unwrap().to_owned();
    let running = await_flow(&app, &flow_id, |f| {
        flow_step(f, "conv")["status"] == "running"
            && flow_step(f, "conv")["child_ref"]["conversion_id"].is_string()
    });
    let conv_id = flow_step(&running, "conv")["child_ref"]["conversion_id"]
        .as_str()
        .unwrap()
        .to_owned();

    let cancelled = raw_json(
        &app,
        "POST",
        &format!("/api/flows/{flow_id}/cancel"),
        Some(json!({})),
        "",
        200,
    );
    assert_eq!(cancelled["status"], "cancelled", "{cancelled}");
    assert_eq!(flow_step(&cancelled, "conv")["status"], "cancelled");
    assert_eq!(flow_step(&cancelled, "gate")["status"], "skipped");
    assert_eq!(flow_step(&cancelled, "pub")["status"], "skipped");

    // Repeated cancel is idempotent.
    let repeated = raw_json(
        &app,
        "POST",
        &format!("/api/flows/{flow_id}/cancel"),
        Some(json!({})),
        "",
        200,
    );
    assert_eq!(repeated["status"], "cancelled");

    let conv = app.json("GET", &format!("/api/conversions/{conv_id}"), None, 200);
    assert_eq!(conv["cancel_requested"], true, "{conv}");

    app.remove("hold");
    wait_for(|| {
        let conv = app.json("GET", &format!("/api/conversions/{conv_id}"), None, 200);
        (conv["state"] == "cancelled").then_some(conv)
    });
    let after = raw_json(&app, "GET", &format!("/api/flows/{flow_id}"), None, "", 200);
    assert_eq!(after["status"], "cancelled");
    assert!(
        !launched_kinds(&app).iter().any(|k| k == "publish_hf"),
        "cancelled flow must never publish"
    );
}

#[test]
fn publish_hf_config_override_reason_is_rejected_at_submission() {
    let mut app = Fixture::new();
    configure_hosts(&app);
    app.launch();
    app.touch("conversion-fixture");
    app.json(
        "PUT",
        "/api/settings/hf-token",
        Some(json!({"token": "hf_fixture_NoBypassFlowToken_03"})),
        200,
    );
    let beta_src = app.register("beta", "gguf", "/models/beta-unchecked.gguf");

    let rejected = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "preauthorize_publish": true,
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "config": {
                        "source": { "model_id": beta_src },
                        "format": "gguf",
                        "options": { "preset": "Q8_0" }
                    }
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["conv"],
                    "config": {
                        "source": { "from_step": "conv", "output": "artifact_model_id" },
                        "repo_id": "org/bypass-preauth",
                        "override_reason": "config override must be rejected"
                    }
                }
            ]
        })),
        "Idempotency-Key: bypass-preauth\r\n",
        400,
    );
    assert!(
        rejected["error"]
            .as_str()
            .unwrap_or("")
            .contains("override_reason"),
        "{rejected}"
    );
    assert!(
        !launched_kinds(&app).iter().any(|k| k == "publish_hf"),
        "config.override_reason must never launch publish_hf"
    );
}

#[test]
fn flow_publish_hf_provisions_local_worker_token_file_from_encrypted_vault() {
    const TOKEN: &str = "hf_fixture_VaultSyncLocalWorker_42";
    let mut app = Fixture::new();
    let slot = app.path("hf-slot");
    fs::create_dir(&slot).unwrap();
    fs::set_permissions(&slot, fs::Permissions::from_mode(0o700)).unwrap();
    let token_file = slot.join("token");
    let worker_cfg = app.path("alpha.json");
    fs::write(
        &worker_cfg,
        json!({
            "root": app.path("worker-alpha"),
            "engine": "/bin/false",
            "hf_publish": {
                "python": "/bin/false",
                "token_file": token_file,
                "max_bytes": 1024
            }
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts": {
            "alpha": {
                "local": true,
                "worker": "/bin/false",
                "config": worker_cfg,
                "capabilities": {
                    "gguf_output": true,
                    "gguf_quality": true,
                    "publish_hf": true
                }
            }
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    app.touch("conversion-fixture");
    app.json(
        "PUT",
        "/api/settings/hf-token",
        Some(json!({"token": TOKEN})),
        200,
    );
    assert!(!token_file.exists());

    let source = app.register("alpha", "gguf", "/models/alpha.gguf");
    let created = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "preauthorize_publish": true,
            "steps": [
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "config": {
                        "source": { "model_id": source },
                        "format": "gguf",
                        "options": { "preset": "Q8_0" }
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"],
                    "config": { "skippable_when_preauthorized": true }
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": { "from_step": "conv", "output": "artifact_model_id" },
                        "repo_id": "org/vault-synced"
                    }
                }
            ]
        })),
        "Idempotency-Key: vault-sync-local-1\r\n",
        201,
    );
    let flow_id = created["id"].as_str().unwrap();
    let done = await_flow(&app, flow_id, |f| {
        matches!(f["status"].as_str(), Some("succeeded" | "failed"))
    });
    assert_eq!(done["status"], "succeeded", "{done}");
    assert_eq!(flow_step(&done, "pub")["status"], "succeeded");
    assert_eq!(fs::read_to_string(&token_file).unwrap(), TOKEN);
    assert!(!done.to_string().contains(TOKEN));

    for entry in fs::read_dir(app.path("state")).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            let bytes = fs::read(entry.path()).unwrap();
            assert!(
                !bytes.windows(TOKEN.len()).any(|w| w == TOKEN.as_bytes()),
                "plaintext token leaked in {:?}",
                entry.path()
            );
        }
    }
}

#[test]
fn flow_rejects_invalid_biprojected_abliterate_and_heretic_configs_with_400() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"gguf_output":true,"gguf_quality":true,"publish_hf":true,"heretic":true}},
            "beta":{"local":true,"capabilities":{"gguf_output":true,"publish_hf":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let source = app.register("alpha", "gguf", "/models/source.gguf");

    // 1. biprojected_abliterate: missing both direction and evaluation_set
    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "ablit",
                "kind": "biprojected_abliterate",
                "config": {
                    "source": { "scratch_id": "scr-1" },
                    "first_layer": 4,
                    "last_layer": 12,
                    "kernel": { "shape": "flat", "width": 2.0, "min_weight": 0.0 },
                    "alpha": 1.0
                }
            }]
        })),
        "Idempotency-Key: biproj-missing-dir\r\n",
        400,
    );

    // 2. biprojected_abliterate: both direction and evaluation_set
    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "ablit",
                "kind": "biprojected_abliterate",
                "config": {
                    "source": { "scratch_id": "scr-1" },
                    "direction": { "id": "dir-1", "version": 2, "layer": 8 },
                    "evaluation_set": "refusal-screen",
                    "first_layer": 4,
                    "last_layer": 12,
                    "kernel": { "shape": "gaussian", "width": 2.0, "min_weight": 0.0 },
                    "alpha": 1.0
                }
            }]
        })),
        "Idempotency-Key: biproj-both-dir\r\n",
        400,
    );

    // 3. biprojected_abliterate: invalid layer bounds and alpha
    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "ablit",
                "kind": "biprojected_abliterate",
                "config": {
                    "source": { "scratch_id": "scr-1" },
                    "direction": { "id": "dir-1", "version": 2, "layer": 8 },
                    "first_layer": 20,
                    "last_layer": 10,
                    "kernel": { "shape": "flat", "width": 2.0, "min_weight": 0.0 },
                    "alpha": 1.0
                }
            }]
        })),
        "Idempotency-Key: biproj-bad-layers\r\n",
        400,
    );

    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "ablit",
                "kind": "biprojected_abliterate",
                "config": {
                    "source": { "scratch_id": "scr-1" },
                    "direction": { "id": "dir-1", "version": 2, "layer": 8 },
                    "first_layer": 4,
                    "last_layer": 12,
                    "kernel": { "shape": "flat", "width": 2.0, "min_weight": 0.0 },
                    "alpha": 5.0
                }
            }]
        })),
        "Idempotency-Key: biproj-bad-alpha\r\n",
        400,
    );

    // 4. heretic: empty profile
    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "h1",
                "kind": "heretic",
                "config": {
                    "source": { "model_id": source },
                    "profile": ""
                }
            }]
        })),
        "Idempotency-Key: heretic-empty-profile\r\n",
        400,
    );

    // 5. heretic: unknown explicit host
    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "h1",
                "kind": "heretic",
                "config": {
                    "source": { "model_id": source },
                    "profile": "default-profile",
                    "host_id": "nonexistent-host"
                }
            }]
        })),
        "Idempotency-Key: heretic-unknown-host\r\n",
        400,
    );

    // 6. heretic: explicit host lacking heretic / exl3_gpu_queue capability
    let rejected = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "h1",
                "kind": "heretic",
                "config": {
                    "source": { "model_id": source },
                    "profile": "default-profile",
                    "host_id": "beta"
                }
            }]
        })),
        "Idempotency-Key: heretic-incapable-host\r\n",
        400,
    );
    assert!(
        rejected["error"]
            .as_str()
            .unwrap_or("")
            .contains("does not support heretic"),
        "{rejected}"
    );
}

#[test]
fn flow_accepts_biprojected_abliterate_and_heretic_end_to_end_dags() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"gguf_output":true,"gguf_quality":true,"publish_hf":true,"heretic":true}},
            "beta":{"local":true,"capabilities":{"gguf_output":true,"publish_hf":true,"exl3_gpu_queue":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let source = app.register("alpha", "safetensors", "/models/base.safetensors");

    // 1. create_scratch -> biprojected_abliterate -> convert -> approval_gate -> publish_hf
    let biproj = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "name": "biproj-dag",
            "preauthorize_publish": false,
            "steps": [
                {
                    "step_id": "scratch",
                    "kind": "create_scratch",
                    "config": { "source": { "model_id": source } }
                },
                {
                    "step_id": "ablit",
                    "kind": "biprojected_abliterate",
                    "depends_on": ["scratch"],
                    "config": {
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "evaluation_set": "refusal-screen",
                        "variant": "norm_preserving",
                        "first_layer": 8,
                        "last_layer": 24,
                        "kernel": { "shape": "gaussian", "width": 4.0, "min_weight": 0.1 },
                        "alpha": 1.0
                    }
                },
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "depends_on": ["ablit"],
                    "config": {
                        "source": { "from_step": "ablit", "output": "scratch_id" },
                        "format": "gguf"
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"]
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": { "from_step": "conv", "output": "private_gguf" },
                        "repo_id": "org/biproj-q8"
                    }
                }
            ]
        })),
        "Idempotency-Key: valid-biproj-dag-1\r\n",
        201,
    );
    assert_eq!(
        flow_step(&biproj, "ablit")["kind"],
        "biprojected_abliterate"
    );

    // 2. create_scratch -> heretic (on host with exl3_gpu_queue) -> convert -> approval_gate -> publish_hf
    let heretic = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "name": "heretic-dag",
            "preauthorize_publish": false,
            "steps": [
                {
                    "step_id": "scratch",
                    "kind": "create_scratch",
                    "config": { "source": { "model_id": source } }
                },
                {
                    "step_id": "heretic_step",
                    "kind": "heretic",
                    "depends_on": ["scratch"],
                    "config": {
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "profile": "default-profile",
                        "trials": 4,
                        "trial_index": 0,
                        "seed": 7,
                        "host_id": "beta"
                    }
                },
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "depends_on": ["heretic_step"],
                    "config": {
                        "source": { "from_step": "heretic_step", "output": "scratch_id" },
                        "format": "gguf"
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"]
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": { "from_step": "conv", "output": "private_gguf" },
                        "repo_id": "org/heretic-q8"
                    }
                }
            ]
        })),
        "Idempotency-Key: valid-heretic-dag-1\r\n",
        201,
    );
    assert_eq!(flow_step(&heretic, "heretic_step")["kind"], "heretic");
}

#[test]
fn flow_validates_and_accepts_contrastive_lora_dag() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"gguf_output":true,"gguf_quality":true,"publish_hf":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let source = app.register("alpha", "gguf", "/models/source.gguf");

    // 400 on invalid contrastive_lora bounds (rank=2, kl_beta=0.0, model_id source)
    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "clora",
                "kind": "contrastive_lora",
                "config": {
                    "source": { "scratch_id": "scr-1" },
                    "set": "refusal-tune",
                    "rank": 2
                }
            }]
        })),
        "Idempotency-Key: clora-bad-rank\r\n",
        400,
    );
    raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "steps": [{
                "step_id": "clora",
                "kind": "contrastive_lora",
                "config": {
                    "source": { "model_id": source },
                    "set": "refusal-tune"
                }
            }]
        })),
        "Idempotency-Key: clora-bad-source\r\n",
        400,
    );

    // 201 on valid create_scratch -> contrastive_lora -> convert -> approval_gate -> publish_hf DAG
    let created = raw_json(
        &app,
        "POST",
        "/api/flows",
        Some(json!({
            "name": "contrastive-lora-dag",
            "preauthorize_publish": false,
            "steps": [
                {
                    "step_id": "scratch",
                    "kind": "create_scratch",
                    "config": { "source": { "model_id": source } }
                },
                {
                    "step_id": "clora",
                    "kind": "contrastive_lora",
                    "depends_on": ["scratch"],
                    "config": {
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "set": "refusal-tune",
                        "rank": 16,
                        "alpha": 32.0,
                        "steps": 60,
                        "learning_rate": 0.0001,
                        "kl_beta": 0.1,
                        "max_rows_per_side": 32,
                        "merge": true
                    }
                },
                {
                    "step_id": "conv",
                    "kind": "convert",
                    "depends_on": ["clora"],
                    "config": {
                        "source": { "from_step": "clora", "output": "scratch_id" },
                        "format": "gguf"
                    }
                },
                {
                    "step_id": "gate",
                    "kind": "approval_gate",
                    "depends_on": ["conv"]
                },
                {
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "depends_on": ["gate"],
                    "config": {
                        "source": { "from_step": "conv", "output": "private_gguf" },
                        "repo_id": "org/clora-q8"
                    }
                }
            ]
        })),
        "Idempotency-Key: valid-clora-dag-1\r\n",
        201,
    );
    assert_eq!(flow_step(&created, "clora")["kind"], "contrastive_lora");
}
