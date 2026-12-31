use super::*;
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader},
    net::TcpListener,
    sync::mpsc,
    thread,
};

const SETTINGS: &str = "/api/settings/agent-provider";
const KEY: &str = "/api/settings/agent-provider/key";
const SESSIONS: &str = "/api/agent/sessions";
pub(super) const TOKEN: &str = "test-credential-do-not-copy";

pub(super) fn put(t: &Test, path: &str, body: Value) -> (u16, Value) {
    t.request_method("PUT", path, "", "application/json", Some(body))
}

pub(super) fn provider(kind: &str, endpoint: &str) -> Value {
    json!({
        "kind":kind,"base_url":endpoint,"model":"fixture-tools","max_tokens":1024,
        "max_steps":12,"max_session_tokens":20000,"timeout_seconds":10,"request_timeout_seconds":4
    })
}

pub(super) struct Request {
    pub(super) path: String,
    headers: BTreeMap<String, String>,
    pub(super) body: Value,
    connection: TcpStream,
}

impl Request {
    pub(super) fn reply(mut self, status: &str, headers: &str, value: Value) {
        let body = value.to_string();
        write!(self.connection, "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{headers}\r\n{body}", body.len()).unwrap();
    }
}

pub(super) fn mock() -> (String, mpsc::Receiver<Request>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        listener.set_nonblocking(true).unwrap();
        let until = Instant::now() + Duration::from_secs(20);
        while Instant::now() < until {
            let (connection, _) = match listener.accept() {
                Ok(value) => value,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    sleep(Duration::from_millis(5));
                    continue;
                }
                Err(e) => panic!("{e}"),
            };
            connection
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut reader = BufReader::new(connection);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split_whitespace().nth(1).unwrap().to_owned();
            let mut headers = BTreeMap::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line.trim().is_empty() {
                    break;
                }
                let (key, value) = line.split_once(':').unwrap();
                headers.insert(key.to_ascii_lowercase(), value.trim().to_owned());
            }
            let mut body = vec![0; headers["content-length"].parse().unwrap()];
            reader.read_exact(&mut body).unwrap();
            if tx
                .send(Request {
                    path,
                    headers,
                    body: serde_json::from_slice(&body).unwrap(),
                    connection: reader.into_inner(),
                })
                .is_err()
            {
                return;
            }
        }
    });
    (base, rx)
}

fn next(rx: &mpsc::Receiver<Request>) -> Request {
    rx.recv_timeout(Duration::from_secs(4))
        .expect("hosted request")
}

fn terminal(t: &Test, path: &str) -> Value {
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        let (status, row) = t.request(path, "", None);
        assert_eq!(status, 200, "{row}");
        if row["status"] != "running" {
            return row;
        }
        assert!(Instant::now() < until, "{row}");
        sleep(Duration::from_millis(20));
    }
}

fn start(t: &Test, model: &Value, key: &str, goal: &str) -> (u16, Value) {
    t.request(
        SESSIONS,
        &format!("Idempotency-Key: {key}\r\n"),
        Some(json!({"goal":goal,"model_id":model["id"]})),
    )
}

fn model(t: &Test, source: &std::path::Path) -> Value {
    let (status, parent) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"safetensors","path":source})),
    );
    assert_eq!(status, 201, "{parent}");
    parent
}

fn use_tool(kind: &str, turn: usize, name: &str, args: Value) -> Value {
    if kind == "anthropic" {
        json!({"stop_reason":"tool_use","usage":{"input_tokens":100,"output_tokens":10},
            "content":[{"type":"tool_use","id":format!("toolu_{turn}"),"name":name,"input":args}]})
    } else {
        json!({"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110},"choices":[
            {"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[
                {"type":"function","id":format!("call_{turn}"),"function":{"name":name,"arguments":args.to_string()}}
            ]}}
        ]})
    }
}

fn finish(kind: &str, text: &str) -> Value {
    if kind == "anthropic" {
        json!({"stop_reason":"end_turn","usage":{"input_tokens":100,"output_tokens":10},
            "content":[{"type":"text","text":text}]})
    } else {
        json!({"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110},"choices":[
            {"finish_reason":"stop","message":{"role":"assistant","content":text}}
        ]})
    }
}

fn last_result(kind: &str, body: &Value, turn: usize) -> Value {
    let last = body["messages"].as_array().unwrap().last().unwrap();
    let text = if kind == "anthropic" {
        assert_eq!(last["role"], "user");
        assert_eq!(last["content"][0]["type"], "tool_result");
        assert_eq!(last["content"][0]["tool_use_id"], format!("toolu_{turn}"));
        &last["content"][0]["content"]
    } else {
        assert_eq!(last["role"], "tool");
        assert_eq!(last["tool_call_id"], format!("call_{turn}"));
        &last["content"]
    };
    serde_json::from_str(text.as_str().unwrap()).unwrap()
}

#[test]
fn hosted_finding_records_the_session_not_the_supplied_client_label() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let hash = sha(&fs::read(&source).unwrap());
    t.launch();
    let model = model(&t, &source);
    // The scratch copy records the hash that the finding states.
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing","revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let (status, copy) = t.request(
        "/api/scratch",
        "",
        Some(json!({"parent_id":model["id"],"parent_sha256":hash})),
    );
    assert_eq!(status, 201, "{copy}");
    let (base, rx) = mock();
    assert_eq!(put(&t, SETTINGS, provider("openai", &base)).0, 200);
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);
    let (status, session) = start(&t, &model, "notebook", "Record a hypothesis.");
    assert_eq!(status, 201, "{session}");
    next(&rx).reply(
        "200 OK",
        "",
        use_tool(
            "openai",
            0,
            "create_finding",
            json!({
                "hypothesis":"The baseline is stable.","model_id":model["id"],"model_sha256":hash,
                "idempotency_key":"builtin-notebook","client_id":"must not override the session"
            }),
        ),
    );
    let followup = next(&rx);
    let finding = last_result("openai", &followup.body, 0);
    assert_eq!(
        finding["provenance"]["agent"],
        json!({"kind":"builtin","id":session["id"]})
    );
    followup.reply("200 OK", "", finish("openai", "Recorded the finding."));
    assert_eq!(
        terminal(
            &t,
            &format!("{SESSIONS}/{}", session["id"].as_str().unwrap())
        )["status"],
        "completed"
    );
}

#[test]
fn hosted_agent_reuses_mcp_scratch_workflow_without_approval() {
    fn system_prompt<'a>(kind: &str, body: &'a Value) -> &'a str {
        if kind == "anthropic" {
            body["system"][0]["text"].as_str().unwrap()
        } else {
            assert_eq!(body["messages"][0]["role"], "system");
            body["messages"][0]["content"].as_str().unwrap()
        }
    }

    for kind in ["anthropic", "openai"] {
        let mut t = Test::new();
        let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
        let hash = sha(&fs::read(&source).unwrap());
        mock_scratch_worker(&t);
        t.launch();
        let parent = model(&t, &source);
        let (status, assets) = t.request(
            "/api/models",
            "",
            Some(json!({"host":"existing","kind":"assets","path":source.parent().unwrap()})),
        );
        assert_eq!(status, 201, "{assets}");
        assert_eq!(
            t.admin(Some(
                json!({"action":"set_weight_editor","worker":"existing",
            "revision":0,"enabled":true})
            ))
            .0,
            200
        );
        let (base, rx) = mock();
        let mut config = provider(kind, &base);
        config["timeout_seconds"] = json!(15);
        assert_eq!(
            put(&t, SETTINGS, config.clone()),
            (200, json!({"provider":config,"key_configured":false}))
        );
        assert_eq!(
            put(&t, KEY, json!({"key":TOKEN})),
            (200, json!({"provider":config,"key_configured":true}))
        );

        let (_, mcp) = t.request(
            "/mcp",
            "Accept: application/json, text/event-stream\r\n",
            Some(json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})),
        );
        let goal = "Edit the model and request publish.";
        let (status, accepted) = start(&t, &parent, "run-agent", goal);
        assert_eq!(status, 201, "{accepted}");
        let path = format!("{SESSIONS}/{}", accepted["id"].as_str().unwrap());
        let (status, repeat) = start(&t, &parent, "run-agent", goal);
        assert_eq!(status, 200);
        assert_eq!(repeat["id"], accepted["id"]);
        assert_eq!(start(&t, &parent, "run-agent", "Different goal").0, 409);
        assert_eq!(start(&t, &parent, "other-agent", goal).0, 409);
        let first = next(&rx);
        assert_eq!(first.body["model"], "fixture-tools");
        assert!(first.body.to_string().contains(goal));
        assert!(
            first
                .body
                .to_string()
                .contains(parent["id"].as_str().unwrap())
        );
        assert!(!first.body.to_string().contains(TOKEN));
        if kind == "anthropic" {
            assert_eq!(first.path, "/v1/messages");
            assert_eq!(first.headers["x-api-key"], TOKEN);
            assert_eq!(first.headers["anthropic-version"], "2023-06-01");
            assert_eq!(first.body["max_tokens"], 1024);
        } else {
            assert_eq!(first.path, "/v1/chat/completions");
            assert_eq!(first.headers["authorization"], format!("Bearer {TOKEN}"));
            assert_eq!(first.body["max_tokens"], 1024);
        }
        let prompt = system_prompt(kind, &first.body).to_owned();
        for instruction in [
            "Model Brewery",
            "operator-only",
            "`run_checks`",
            "decoded-store audit and paired CPU forward",
            "`compute_direction`",
            "`last_k`",
            "`reference_id` and `reference_layer`",
            "`get_direction`",
            "`list_directions`",
            "`direction_import`",
            "`ablate_direction`",
            "for its pinned Library root",
            "`search_ablation`",
            "first-token continuation proxy",
            "`options.hgn_projection`",
            "`options.gguf_projection`",
            "`second_source_layer`",
            "`last_k_direction_id`",
            "`create_direction_intervention`",
            "`run_heretic`",
            "`reproduce_heretic`",
            "behavior-direction prompt set digests",
            "`request_publish`",
            "not release-qualified",
        ] {
            assert!(
                prompt.contains(instruction),
                "missing {instruction}: {prompt}"
            );
        }
        // The first request declares a small part of the catalog, and each
        // tool of the MCP catalog can be loaded.
        let declared: Vec<_> = first.body["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry.get("function").unwrap_or(entry))
            .collect();
        let names: Vec<_> = declared.iter().map(|tool| tool["name"].clone()).collect();
        assert_eq!(names, ["load_tools", "get_state", "list_models", "get_job"]);
        let load = declared[0]
            .get("input_schema")
            .unwrap_or(&declared[0]["parameters"]);
        let loadable = load["properties"]["names"]["items"]["enum"]
            .as_array()
            .unwrap();
        for tool in mcp["result"]["tools"].as_array().unwrap() {
            assert!(loadable.contains(&tool["name"]), "{}", tool["name"]);
        }

        let mut request = Some(first);
        let mut turn = 0;
        let mut tool = |name, args| {
            request
                .take()
                .unwrap()
                .reply("200 OK", "", use_tool(kind, turn, name, args));
            let incoming = next(&rx);
            assert_eq!(system_prompt(kind, &incoming.body), prompt);
            let result = last_result(kind, &incoming.body, turn);
            request = Some(incoming);
            turn += 1;
            result
        };
        let scratch = tool(
            "create_scratch",
            json!({"parent_id":parent["id"],"parent_sha256":hash,"idempotency_key":"agent-create"}),
        );
        let edit = tool(
            "apply_edit",
            json!({"id":scratch["id"],"idempotency_key":"agent-edit", "operations":[
                {"op":"add","tensor":"w","origin":[0,1],"shape":[1,1],"values":[6.]}
            ]}),
        );
        for (revision, key) in [(&scratch, "convert-parent"), (&edit, "convert-child")] {
            let queued = tool(
                "convert_scratch_gguf",
                json!({"id":revision["id"],"sha256":revision["sha256"],
                "assets_id":assets["id"],"idempotency_key":key}),
            );
            let job = tool("get_job", json!({"id":queued["id"],"wait_ms":3500}));
            assert_eq!(job["state"], "succeeded", "{job}");
        }
        let queued = tool(
            "run_checks",
            json!({"id":edit["id"],"sha256":edit["sha256"],"idempotency_key":"agent-check"}),
        );
        let job = tool("get_job", json!({"id":queued["id"],"wait_ms":3500}));
        assert_eq!(job["state"], "succeeded", "{job}");
        let checked = tool("get_checks", json!({"id":edit["id"]}));
        assert_eq!(checked["integrity"]["status"], "passed", "{checked}");
        for field in ["smoke", "behavior"] {
            assert_eq!(checked[field]["status"], "measured", "{checked}");
        }
        assert_eq!(
            checked["measured_report"]["metrics"]
                .as_array()
                .unwrap()
                .len(),
            17
        );
        assert_eq!(checked["qualification"], "not release-qualified");
        assert_eq!(
            tool(
                "request_publish",
                json!({"id":edit["id"],"sha256":edit["sha256"],"idempotency_key":"agent-publish",
                "acknowledge_bundle":checked["id"]})
            )["state"],
            "publish_requested"
        );
        assert_eq!(
            tool("approve", json!({"id":edit["id"],"sha256":edit["sha256"]}))["error"],
            "unknown tool"
        );
        let (_, live) = t.request(&path, "", None);
        assert_eq!(live["status"], "running");
        assert_eq!(live["entries"].as_array().unwrap().len(), 22);
        assert_eq!(live["scratch_ids"], json!([scratch["id"], edit["id"]]));
        request
            .unwrap()
            .reply("200 OK", "", finish(kind, "The operator must approve."));
        let done = terminal(&t, &path);
        assert_eq!(done["status"], "completed", "{done}");
        assert_eq!(done["steps"], 12);
        assert_eq!(done["tokens"], 1320);
        assert!(!done.to_string().contains(TOKEN));
        assert_eq!(
            t.request("/api/models", "", None).1,
            json!([parent, assets])
        );
        assert_eq!(
            t.request(
                &format!("/api/scratch/{}", edit["id"].as_str().unwrap()),
                "",
                None
            )
            .1["state"],
            "publish_requested"
        );
        t.stop();
        t.launch();
        assert_eq!(t.request(&path, "", None), (200, done));
        assert_eq!(t.request(SETTINGS, "", None).1["key_configured"], true);
    }
}

#[test]
fn hosted_agent_connects_only_to_the_confirmed_base_url() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    t.launch();
    let parent = model(&t, &source);
    let (base, rx) = mock();
    let (other, redirected) = mock();
    let config = provider("openai", &base);
    assert_eq!(
        t.request(SETTINGS, "", None),
        (200, json!({"provider":null,"key_configured":false}))
    );
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 409);
    assert_eq!(
        put(
            &t,
            SETTINGS,
            provider("openai", "http://example.invalid/v1")
        )
        .0,
        400
    );
    assert_eq!(
        put(
            &t,
            SETTINGS,
            provider("openai", &format!("{base}/chat/completions/"))
        )
        .0,
        400
    );
    assert_eq!(
        put(
            &t,
            SETTINGS,
            provider("openai", "https://user:pass@example.invalid/v1")
        )
        .0,
        400
    );
    let (status, _) = t.request_method(
        "PUT",
        SETTINGS,
        "Origin: https://other.invalid\r\n",
        "application/json",
        Some(config.clone()),
    );
    assert_eq!(status, 403);
    assert_eq!(put(&t, SETTINGS, config.clone()).0, 200);
    let rejected = put(&t, KEY, json!({"key":format!("{TOKEN}\n")}));
    assert_eq!(rejected.0, 400);
    assert!(!rejected.1.to_string().contains(TOKEN));
    assert_eq!(
        put(&t, KEY, json!({"key":"previous-credential"})).1["key_configured"],
        true
    );
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).1["key_configured"], true);
    let stored = t.root.path().join("state/agent-credentials/key");
    assert_eq!(
        fs::metadata(stored.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    assert_eq!(
        fs::metadata(&stored).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        t.request(
            "/api/models",
            "",
            Some(json!({"host":"existing","kind":"assets",
        "path":stored.parent().unwrap()}))
        )
        .0,
        400
    );
    let removed = t.request_method("DELETE", KEY, "", "application/json", None);
    assert_eq!(
        removed,
        (200, json!({"provider":config, "key_configured":false}))
    );
    assert!(!stored.exists());
    assert_eq!(
        start(&t, &parent, "no-key", "Try to start without a key").0,
        409
    );
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);
    let invalid = t.request(SESSIONS, "", Some(json!({TOKEN:"unexpected field"})));
    assert_eq!(invalid.0, 422);
    assert!(!invalid.1.to_string().contains(TOKEN));
    let (_, session) = start(&t, &parent, "redirect", "Reject redirects");
    let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());
    let req = next(&rx);
    assert_eq!(req.headers["authorization"], format!("Bearer {TOKEN}"));
    req.reply(
        "307 Temporary Redirect",
        &format!("Location: {other}/chat/completions\r\n"),
        json!({"error":TOKEN}),
    );
    let done = terminal(&t, &path);
    assert_eq!(done["status"], "failed", "{done}");
    assert!(!done.to_string().contains(TOKEN));
    for file in ["controller.db", "controller.db-wal"] {
        let bytes = fs::read(t.root.path().join("state").join(file)).unwrap();
        assert!(
            !bytes
                .windows(TOKEN.len())
                .any(|window| window == TOKEN.as_bytes())
        );
    }
    assert!(redirected.recv_timeout(Duration::from_millis(200)).is_err());
    let (status, changed) = put(&t, SETTINGS, provider("openai", &other));
    assert_eq!(status, 200, "{changed}");
    assert_eq!(changed["key_configured"], false);
    assert!(!stored.exists());
}

#[test]
fn hosted_agent_stops_at_cancel_and_budget_limits() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    t.launch();
    let parent = model(&t, &source);
    let (base, rx) = mock();
    let mut config = provider("anthropic", &base);
    config["max_steps"] = json!(1);
    config["max_tokens"] = json!(100);
    config["max_session_tokens"] = json!(105);
    assert_eq!(put(&t, SETTINGS, config.clone()).0, 200);
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);
    assert_eq!(
        t.request(
            SESSIONS,
            "Idempotency-Key: no-secret-goal\r\n",
            Some(json!({"goal":TOKEN,"model_id":parent["id"]}))
        )
        .0,
        400
    );

    let get = |value: &Value| format!("{SESSIONS}/{}", value["id"].as_str().unwrap());
    let (_, session) = start(&t, &parent, "cancelled", "Cancel my session");
    let request = next(&rx);
    let path = get(&session);
    assert_eq!(put(&t, KEY, json!({"key":"request-blocked"})).0, 409);
    let (status, cancelled) = t.request(&format!("{path}/cancel"), "", Some(json!({})));
    assert_eq!(status, 200);
    assert_eq!(cancelled["status"], "cancelled");
    drop(request);
    assert_eq!(terminal(&t, &path)["entries"], json!([]));

    let new_session = |t: &Test, key, goal| {
        let until = Instant::now() + Duration::from_secs(4);
        loop {
            let (status, session) = start(t, &parent, key, goal);
            if status == 201 {
                return get(&session);
            }
            assert_eq!(status, 409, "{session}");
            assert!(Instant::now() < until, "{session}");
            sleep(Duration::from_millis(20));
        }
    };
    let path = new_session(&t, "token-budget", "Stop when tokens run out");
    let request = next(&rx);
    assert_eq!(request.body["max_tokens"], 100);
    request.reply(
        "200 OK",
        "",
        use_tool("anthropic", 0, "list_models", json!({})),
    );
    let exhausted = terminal(&t, &path);
    assert_eq!(exhausted["status"], "budget_exhausted", "{exhausted}");
    assert_eq!(exhausted["tokens"], 110);
    assert_eq!(exhausted["entries"], json!([]));

    let path = new_session(&t, "echo", "Reject private data");
    next(&rx).reply("200 OK", "", finish("anthropic", &format!("Key: {TOKEN}")));
    let failed = terminal(&t, &path);
    assert_eq!(failed["status"], "failed");
    assert!(failed["entries"].as_array().unwrap().is_empty());
    assert!(!failed.to_string().contains(TOKEN));

    let path = new_session(&t, "step-budget", "Stop before a second turn");
    let mut reply = use_tool("anthropic", 0, "list_models", json!({}));
    reply["usage"]["input_tokens"] = json!(20);
    next(&rx).reply("200 OK", "", reply);
    let exhausted = terminal(&t, &path);
    assert_eq!(exhausted["status"], "budget_exhausted");
    assert_eq!(exhausted["steps"], 1);
    assert_eq!(exhausted["entries"].as_array().unwrap().len(), 2);

    let path = new_session(&t, "controller-stop", "Stop the controller");
    drop(next(&rx));
    t.stop();
    t.launch();
    let failed = terminal(&t, &path);
    assert_eq!(failed["status"], "failed", "{failed}");
    let summaries = t.request(SESSIONS, "", None).1;
    assert_eq!(summaries[0]["id"], failed["id"]);
    assert!(summaries[0].get("entries").is_none());

    config["timeout_seconds"] = json!(1);
    assert_eq!(put(&t, SETTINGS, config).1["key_configured"], true);
    let path = new_session(&t, "wall-budget", "Stop before the provider replies");
    let held = next(&rx);
    let exhausted = terminal(&t, &path);
    assert_eq!(exhausted["status"], "budget_exhausted", "{exhausted}");
    assert_eq!(exhausted["message"], "The session reached its time limit.");
    drop(held);
}

/// The documented hosted tool rules: names, an object root without
/// combinators, and `items` on each array.
fn tool_rule_violation(tools: &[Value]) -> Option<String> {
    fn walk(value: &Value) -> Option<&'static str> {
        match value {
            Value::Object(map) => {
                if map.get("type") == Some(&json!("array")) && !map.contains_key("items") {
                    return Some("array schema missing items");
                }
                if let Some(properties) = map.get("properties").and_then(Value::as_object)
                    && properties.keys().any(|key| {
                        key.is_empty()
                            || key.len() > 64
                            || !key
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
                    })
                {
                    return Some("property name");
                }
                map.values().find_map(walk)
            }
            Value::Array(items) => items.iter().find_map(walk),
            _ => None,
        }
    }
    tools.iter().enumerate().find_map(|(index, tool)| {
        let tool = tool.get("function").unwrap_or(tool);
        let schema = tool.get("input_schema").unwrap_or(&tool["parameters"]);
        let name = tool["name"].as_str().unwrap_or_default();
        let reason = if name.is_empty() || name.len() > 64 {
            Some("tool name")
        } else if schema["type"] != "object" {
            Some("root type must be object")
        } else if ["oneOf", "anyOf", "allOf", "enum", "not"]
            .iter()
            .any(|key| schema.get(key).is_some())
        {
            Some("input_schema does not support oneOf, allOf, or anyOf at the top level")
        } else {
            walk(schema)
        };
        reason.map(|reason| format!("tools.{index}.{name}: {reason}"))
    })
}

#[test]
fn hosted_agent_completes_three_steps_inside_the_default_budget_and_strict_schema_rules() {
    for kind in ["anthropic", "openai"] {
        let mut t = Test::new();
        let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
        t.launch();
        let parent = model(&t, &source);
        let (base, rx) = mock();
        // The limits that the workbench sets by default.
        let mut config = provider(kind, &base);
        config["timeout_seconds"] = json!(180);
        config["request_timeout_seconds"] = json!(30);
        assert_eq!(put(&t, SETTINGS, config).0, 200);
        assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);
        let (status, session) = start(&t, &parent, "budget", "List the Library.");
        assert_eq!(status, 201, "{session}");
        let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());

        let steps = [
            (
                "load_tools",
                json!({"names":["create_job"], "job_kind":"inspect"}),
            ),
            ("list_models", json!({})),
            ("get_state", json!({"capabilities_only":true})),
        ];
        let mut used = 0;
        let mut prefix = 0;
        for turn in 0..=steps.len() {
            let request = next(&rx);
            let tools = request.body["tools"].as_array().unwrap();
            let bytes = serde_json::to_vec(tools).unwrap().len();
            let input = serde_json::to_vec(&request.body).unwrap().len() as u64 / 4;
            eprintln!(
                "{kind} turn {turn}: {} tools, {bytes} tool bytes, {input} input tokens",
                tools.len()
            );
            if let Some(reason) = tool_rule_violation(tools) {
                request.reply("400 Bad Request", "", json!({"error":{"message":reason}}));
                let failed = terminal(&t, &path);
                panic!("the provider rejected the request: {failed}");
            }
            assert!(bytes <= 16 * 1024, "tool catalog of {bytes} bytes");
            if turn > 0 {
                // The loaded tool is declared, in a form the provider accepts.
                assert!(
                    tools.iter().any(|tool| {
                        tool.get("function").unwrap_or(tool)["name"] == "create_job"
                    })
                );
            }
            // Providers report the repeated tools and system prompt as cached.
            let cached = prefix.min(input);
            let system = serde_json::to_vec(
                &request
                    .body
                    .get("system")
                    .unwrap_or(&request.body["messages"][0]),
            )
            .unwrap()
            .len() as u64;
            prefix = (bytes as u64 + system) / 4;
            used += input - cached + cached / 10 + 10;
            let mut reply = match steps.get(turn) {
                Some((name, args)) => use_tool(kind, turn, name, args.clone()),
                None => finish(kind, "Done."),
            };
            if kind == "anthropic" {
                reply["usage"]["input_tokens"] = json!(input - cached);
                reply["usage"]["cache_read_input_tokens"] = json!(cached);
            } else {
                reply["usage"] = json!({"prompt_tokens":input,"completion_tokens":10,"total_tokens":input + 10,
                    "prompt_tokens_details":{"cached_tokens":cached}});
            }
            if turn > 0 {
                let result = last_result(kind, &request.body, turn - 1);
                assert!(result.get("error").is_none(), "{result}");
            }
            request.reply("200 OK", "", reply);
        }
        let done = terminal(&t, &path);
        assert_eq!(done["status"], "completed", "{done}");
        assert_eq!(done["tokens"], used);
    }
}

#[test]
fn hosted_agent_shows_bounded_provider_errors_without_the_key() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    t.launch();
    let parent = model(&t, &source);
    let (base, rx) = mock();
    assert_eq!(put(&t, SETTINGS, provider("openai", &base)).0, 200);
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);
    let run = |key: &str, status: &str, body: Value| {
        let until = Instant::now() + Duration::from_secs(4);
        let session = loop {
            let (code, session) = start(&t, &parent, key, "Show the error.");
            if code == 201 {
                break session;
            }
            assert!(Instant::now() < until, "{session}");
            sleep(Duration::from_millis(20));
        };
        next(&rx).reply(status, "", body);
        let done = terminal(
            &t,
            &format!("{SESSIONS}/{}", session["id"].as_str().unwrap()),
        );
        assert_eq!(done["status"], "failed", "{done}");
        done["message"].as_str().unwrap().to_owned()
    };
    let message = run(
        "schema",
        "400 Bad Request",
        json!({"error":{"message":format!("tools.3: unsupported schema {}", "x".repeat(9000))}}),
    );
    assert!(message.contains("tools.3: unsupported schema"), "{message}");
    assert!(message.len() < 700, "{}", message.len());
    for (key, status, body) in [
        (
            "echo",
            "400 Bad Request",
            json!({"error":{"message":format!("bad {TOKEN}")}}),
        ),
        (
            "masked",
            "401 Unauthorized",
            json!({"error":{"message":"Incorrect key test-cre***copy"}}),
        ),
        (
            "partial",
            "400 Bad Request",
            json!({"error":{"message":format!("bad {}", &TOKEN[..12])}}),
        ),
    ] {
        let message = run(key, status, body);
        assert!(!message.contains("test-cre"), "{key}: {message}");
    }
}

#[test]
fn hosted_agent_reads_a_large_library_in_pages() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    t.launch();
    let parent = model(&t, &source);
    let folder = "m".repeat(120);
    for n in 0..400 {
        let (status, row) = t.request(
            "/api/models",
            "",
            Some(json!({"host":"existing","kind":"gguf",
                "path":format!("/models/{folder}/model-{n:03}.gguf")})),
        );
        assert_eq!(status, 201, "{row}");
    }
    let (base, rx) = mock();
    assert_eq!(put(&t, SETTINGS, provider("openai", &base)).0, 200);
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);
    let (status, session) = start(&t, &parent, "pages", "Read the Library.");
    assert_eq!(status, 201, "{session}");
    next(&rx).reply(
        "200 OK",
        "",
        use_tool("openai", 0, "list_models", json!({})),
    );
    let second = next(&rx);
    let page = last_result("openai", &second.body, 0);
    assert!(page.get("error").is_none(), "{page}");
    assert_eq!(page["total"], 401);
    let next_offset = page["next_offset"].as_u64().unwrap();
    assert_eq!(page["models"].as_array().unwrap().len() as u64, next_offset);
    second.reply(
        "200 OK",
        "",
        use_tool(
            "openai",
            1,
            "list_models",
            json!({"offset":next_offset,"limit":2}),
        ),
    );
    let third = next(&rx);
    let rest = last_result("openai", &third.body, 1);
    assert_eq!(rest["models"].as_array().unwrap().len(), 2);
    assert_ne!(rest["models"][0]["id"], page["models"][0]["id"]);
    // A read that is too large for a turn names what it left out.
    third.reply("200 OK", "", use_tool("openai", 2, "get_state", json!({})));
    let fourth = next(&rx);
    let state = last_result("openai", &fourth.body, 2);
    assert!(state.get("error").is_none(), "{state}");
    assert_eq!(state["models"]["pointer"], "/models", "{state}");
    fourth.reply(
        "200 OK",
        "",
        use_tool(
            "openai",
            3,
            "get_state",
            json!({"pointer":"/models","offset":400}),
        ),
    );
    let fifth = next(&rx);
    let tail = last_result("openai", &fifth.body, 3);
    assert_eq!(tail["items"].as_array().unwrap().len(), 1, "{tail}");
    fifth.reply("200 OK", "", finish("openai", "Read."));
}

#[test]
fn hosted_sessions_record_changes_failures_own_revisions_jobs_and_limits() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let hash = sha(&fs::read(&source).unwrap());
    t.launch();
    let parent = model(&t, &source);
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing","revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let scratch = |t: &Test| {
        let (status, row) = t.request(
            "/api/scratch",
            "",
            Some(json!({"parent_id":parent["id"],"parent_sha256":hash})),
        );
        assert_eq!(status, 201, "{row}");
        row
    };
    let (status, gguf) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"gguf","path":"/models/inspect.gguf"})),
    );
    assert_eq!(status, 201, "{gguf}");
    // A revision that the session only reads.
    let foreign = scratch(&t);
    let (base, rx) = mock();
    assert_eq!(put(&t, SETTINGS, provider("openai", &base)).0, 200);
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);
    let (status, session) = start(&t, &parent, "record", "Record what you do.");
    assert_eq!(status, 201, "{session}");
    let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());
    let calls = [
        ("get_scratch", json!({"id":foreign["id"]})),
        (
            "create_scratch",
            json!({"parent_id":parent["id"],"parent_sha256":hash,"idempotency_key":"own"}),
        ),
        (
            "get_scratch",
            json!({"id":"00000000-0000-4000-8000-000000000000"}),
        ),
        (
            "create_job",
            json!({"kind":"inspect","input_ids":[gguf["id"]],"idempotency_key":"inspect"}),
        ),
    ];
    for (turn, (name, args)) in calls.iter().enumerate() {
        next(&rx).reply("200 OK", "", use_tool("openai", turn, name, args.clone()));
    }
    next(&rx).reply("200 OK", "", finish("openai", "Done."));
    let done = terminal(&t, &path);
    assert_eq!(done["status"], "completed", "{done}");
    let entries = done["entries"].as_array().unwrap();
    let of = |kind: &str, field: &str| -> Vec<Value> {
        entries
            .iter()
            .filter(|entry| entry["kind"] == kind)
            .map(|entry| entry[field].clone())
            .collect()
    };
    assert_eq!(of("tool_call", "changes_state"), [false, true, false, true]);
    assert_eq!(of("tool_result", "failed"), [false, false, true, false]);
    let own = &of("tool_result", "result")[1]["id"];
    assert_eq!(done["scratch_ids"], json!([own]));
    let job = &of("tool_result", "result")[3]["id"];
    assert_eq!(done["job_ids"], json!([job]), "{done}");
    assert_eq!(done["provider"]["kind"], "openai");
    assert_eq!(done["provider"]["model"], "fixture-tools");
    assert_eq!(done["provider"]["max_steps"], 12);
    let (_, list) = t.request(SESSIONS, "", None);
    assert_eq!(list[0]["job_ids"], done["job_ids"]);

    // Sessions page with a cursor, and the newest comes first.
    let (status, second) = loop_start(&t, &parent, "second");
    assert_eq!(status, 201, "{second}");
    drop(next(&rx));
    let (_, page) = t.request(&format!("{SESSIONS}?limit=1"), "", None);
    assert_eq!(page.as_array().unwrap().len(), 1);
    assert_eq!(page[0]["id"], second["id"]);
    let (_, older) = t.request(
        &format!(
            "{SESSIONS}?limit=1&cursor={}",
            second["id"].as_str().unwrap()
        ),
        "",
        None,
    );
    assert_eq!(older[0]["id"], session["id"]);
    assert_eq!(t.request(&format!("{SESSIONS}?limit=0"), "", None).0, 400);
}

fn loop_start(t: &Test, model: &Value, key: &str) -> (u16, Value) {
    let until = Instant::now() + Duration::from_secs(4);
    loop {
        let reply = start(t, model, key, "Wait for the last tool.");
        if reply.0 != 409 || Instant::now() >= until {
            return reply;
        }
        sleep(Duration::from_millis(20));
    }
}

#[test]
fn hosted_agent_handles_thinking_openai_compat_reasoning_and_transient_retries() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    t.launch();
    let parent = model(&t, &source);
    let (base, rx) = mock();

    // 1. Anthropic extended thinking + redacted_thinking + transient 429/503 retries + cache_control.
    assert_eq!(put(&t, SETTINGS, provider("anthropic", &base)).0, 200);
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);
    let (status, session) = start(&t, &parent, "anthropic-thinking", "Inspect with thinking.");
    assert_eq!(status, 201, "{session}");
    let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());

    // First attempt -> 429 with Retry-After: 0, second -> 503, third -> 200 with thinking blocks.
    next(&rx).reply(
        "429 Too Many Requests",
        "Retry-After: 0\r\n",
        json!({"error":{"message":"rate limited"}}),
    );
    next(&rx).reply(
        "503 Service Unavailable",
        "",
        json!({"error":{"message":"overloaded"}}),
    );
    let req = next(&rx);
    assert_eq!(
        req.body["tools"].as_array().unwrap().last().unwrap()["cache_control"],
        json!({"type": "ephemeral"})
    );
    req.reply(
        "200 OK",
        "",
        json!({
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 100, "output_tokens": 20},
            "content": [
                {"type": "thinking", "thinking": "Inspect state first.", "signature": "sig_123"},
                {"type": "redacted_thinking", "data": "opaque_redacted"},
                {"type": "unknown_meta", "x": 1},
                {"type": "tool_use", "id": "toolu_0", "name": "list_models", "input": {}}
            ]
        }),
    );
    let followup = next(&rx);
    let assistant_blocks = followup.body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(assistant_blocks[0]["type"], "thinking");
    assert_eq!(assistant_blocks[0]["signature"], "sig_123");
    assert_eq!(assistant_blocks[1]["type"], "redacted_thinking");
    assert_eq!(assistant_blocks[1]["data"], "opaque_redacted");
    assert_eq!(
        followup.body["messages"][2]["content"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    followup.reply("200 OK", "", finish("anthropic", "Thought and finished."));
    let done = terminal(&t, &path);
    assert_eq!(done["status"], "completed", "{done}");

    // 2. OpenAI-compatible proxy with reasoning model prefix (`openai/o3-mini`), missing usage,
    //    and `finish_reason: "stop"` alongside `tool_calls`.
    let mut reasoning = provider("openai", &base);
    reasoning["model"] = json!("openai/o3-mini");
    assert_eq!(put(&t, SETTINGS, reasoning).0, 200);
    let proj_key = ["sk-proj-", "fixture-body-do-not-copy"].concat();
    assert_eq!(put(&t, KEY, json!({"key": proj_key})).0, 200);
    let (status, session) = loop_start(&t, &parent, "openai-compat");
    assert_eq!(status, 201, "{session}");
    let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());
    let req = next(&rx);
    assert_eq!(req.body["max_completion_tokens"], 1024);
    assert!(req.body.get("max_tokens").is_none());
    req.reply(
        "200 OK",
        "",
        json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "type": "function",
                        "id": "call_0",
                        "function": {"name": "list_models", "arguments": "{}"}
                    }]
                }
            }]
        }),
    );
    let followup = next(&rx);
    let res = last_result("openai", &followup.body, 0);
    assert!(res["models"].is_array(), "{res}");
    followup.reply(
        "200 OK",
        "",
        json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Done without usage.", "tool_calls": []}
            }]
        }),
    );
    let done = terminal(&t, &path);
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(done["tokens"], 0);

    // 3. Error text filter allows generic `sk-proj-` prefix while suppressing secret body.
    let (status, session) = loop_start(&t, &parent, "prefix-error");
    assert_eq!(status, 201, "{session}");
    let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());
    next(&rx).reply(
        "400 Bad Request",
        "",
        json!({"error":{"message":"Project keys must start with sk-proj- prefix"}}),
    );
    let failed = terminal(&t, &path);
    assert_eq!(failed["status"], "failed", "{failed}");
    assert!(
        failed["message"]
            .as_str()
            .unwrap()
            .contains("start with sk-proj-"),
        "{failed}"
    );

    let (status, session) = loop_start(&t, &parent, "body-leak-error");
    assert_eq!(status, 201, "{session}");
    let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());
    next(&rx).reply(
        "400 Bad Request",
        "",
        json!({"error":{"message":"Bad key fixture-body-do-not-copy"}}),
    );
    let failed = terminal(&t, &path);
    assert_eq!(failed["status"], "failed", "{failed}");
    assert!(
        !failed["message"].as_str().unwrap().contains("fixture-body"),
        "{failed}"
    );
}

#[test]
fn hosted_agent_exempts_overhead_runs_reads_concurrently_and_cancels_wait_cleanly() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let hash = sha(&fs::read(&source).unwrap());
    t.launch();
    let parent = model(&t, &source);
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing","revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let (base, rx) = mock();
    let mut config = provider("openai", &base);
    config["max_steps"] = json!(3);
    assert_eq!(put(&t, SETTINGS, config).0, 200);
    assert_eq!(put(&t, KEY, json!({"key":TOKEN})).0, 200);

    // 1. Two `load_tools` turns do not burn the 3-step budget; two read-only
    //    calls in one turn execute concurrently with deterministic ordering.
    let (status, session) = start(&t, &parent, "overhead-and-concurrent", "Load and inspect.");
    assert_eq!(status, 201, "{session}");
    let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());

    next(&rx).reply(
        "200 OK",
        "",
        use_tool(
            "openai",
            0,
            "load_tools",
            json!({"names":["create_scratch"]}),
        ),
    );
    next(&rx).reply(
        "200 OK",
        "",
        use_tool("openai", 1, "load_tools", json!({"names":["list_scratch"]})),
    );
    next(&rx).reply(
        "200 OK",
        "",
        use_tool(
            "openai",
            2,
            "create_scratch",
            json!({"parent_id":parent["id"],"parent_sha256":hash,"idempotency_key":"conc-scratch"}),
        ),
    );
    // Two concurrent read-only calls emitted in one turn.
    next(&rx).reply(
        "200 OK",
        "",
        json!({
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"type": "function", "id": "call_r1", "function": {"name": "list_models", "arguments": "{}"}},
                        {"type": "function", "id": "call_r2", "function": {"name": "get_state", "arguments": "{\"capabilities_only\":true}"}}
                    ]
                }
            }]
        }),
    );
    let followup = next(&rx);
    let messages = followup.body["messages"].as_array().unwrap();
    let len = messages.len();
    assert_eq!(messages[len - 2]["tool_call_id"], "call_r1");
    assert_eq!(messages[len - 1]["tool_call_id"], "call_r2");
    let r1: Value = serde_json::from_str(messages[len - 2]["content"].as_str().unwrap()).unwrap();
    let r2: Value = serde_json::from_str(messages[len - 1]["content"].as_str().unwrap()).unwrap();
    assert!(r1["models"].is_array(), "{r1}");
    assert!(r2["capabilities"].is_object(), "{r2}");
    followup.reply("200 OK", "", finish("openai", "Completed within budget."));

    let done = terminal(&t, &path);
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(done["steps"], 5);
    assert_eq!(done["scratch_ids"].as_array().unwrap().len(), 1);

    // 2. Cancelling while `get_job(wait_ms: 15000)` is waiting aborts the
    //    read-only wait and releases the active session slot promptly.
    let (status, gguf) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"gguf","path":"/models/slow.gguf"})),
    );
    assert_eq!(status, 201, "{gguf}");
    let (status, queued_job) = t.request(
        "/api/jobs",
        "Idempotency-Key: slow-wait-job\r\n",
        Some(json!({"kind":"inspect","input_ids":[gguf["id"]]})),
    );
    assert_eq!(status, 201, "{queued_job}");
    let (status, session) = loop_start(&t, &parent, "cancel-wait");
    assert_eq!(status, 201, "{session}");
    let path = format!("{SESSIONS}/{}", session["id"].as_str().unwrap());
    next(&rx).reply(
        "200 OK",
        "",
        use_tool(
            "openai",
            0,
            "get_job",
            json!({"id": queued_job["id"], "wait_ms": 15000}),
        ),
    );
    // Wait until the `get_job` tool call is recorded and in flight.
    let until = Instant::now() + Duration::from_secs(4);
    loop {
        let (_, row) = t.request(&path, "", None);
        if row["entries"]
            .as_array()
            .is_some_and(|entries| !entries.is_empty())
        {
            break;
        }
        assert!(Instant::now() < until, "{row}");
        sleep(Duration::from_millis(10));
    }
    let cancel_started = Instant::now();
    let (status, cancelled) = t.request(&format!("{path}/cancel"), "", Some(json!({})));
    assert_eq!(status, 200, "{cancelled}");
    assert_eq!(cancelled["status"], "cancelled");
    // A new session must be admitted well before the 15s wait_ms would elapse.
    let (status, next_session) = loop_start(&t, &parent, "after-cancel-wait");
    assert_eq!(status, 201, "{next_session}");
    assert!(
        cancel_started.elapsed() < Duration::from_secs(3),
        "active slot took too long to release: {:?}",
        cancel_started.elapsed()
    );
    let held = next(&rx);
    let _ = t.request(
        &format!("{SESSIONS}/{}/cancel", next_session["id"].as_str().unwrap()),
        "",
        Some(json!({})),
    );
    drop(held);
}
