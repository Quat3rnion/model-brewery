use serde_json::{Value, json};

#[path = "support/compatibility.rs"]
mod compatibility;
#[path = "support/contract.rs"]
mod contract;

#[path = "support/hf_download.rs"]
mod hf_download;

#[path = "support/hf_tokens.rs"]
mod hf_tokens;

#[path = "support/infra_hosts.rs"]
mod infra_hosts;

#[path = "support/interventions.rs"]
mod interventions;

#[path = "support/history.rs"]
mod history;

#[path = "support/hgn_ablation.rs"]
mod hgn_ablation;
#[path = "support/mcp.rs"]
mod mcp;

#[path = "support/crosscoder.rs"]
mod crosscoder;
#[path = "support/sae.rs"]
mod sae;

#[path = "support/sensitivity.rs"]
mod sensitivity;

#[path = "support/circuit.rs"]
mod circuit;

#[path = "support/findings.rs"]
mod findings;
#[path = "support/flows.rs"]
mod flows;

#[path = "support/damage.rs"]
mod damage;

#[path = "support/weights.rs"]
mod weights;
#[path = "support/worker_settings.rs"]
mod worker_settings;

#[path = "support/direction_import.rs"]
mod direction_import;
#[path = "support/lora.rs"]
mod lora;
#[path = "support/registered_evaluation.rs"]
mod registered_evaluation;
#[path = "support/rotation.rs"]
mod rotation;
#[path = "support/settings.rs"]
mod settings;
use std::{
    fs,
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    os::unix::fs::PermissionsExt,
    path::PathBuf,
    process::{Child, Command, Stdio},
    thread::sleep,
    time::{Duration, Instant},
};

#[path = "support/conversions.rs"]
mod conversions;
#[path = "support/quality.rs"]
mod quality;

#[path = "support/eligibility.rs"]
mod eligibility;

#[path = "support/exl3_layer.rs"]
mod exl3_layer;

#[path = "support/qsa.rs"]
mod qsa;
#[path = "support/strata.rs"]
mod strata;
#[path = "support/strata_conversion.rs"]
mod strata_conversion;

#[test]
fn release_activation_status_is_read_only_over_http_and_mcp() {
    let mut app = Fixture::new();
    app.launch();
    let status = app.json("GET", "/api/releases/activation", None, 200);
    assert_eq!(status, json!({"state":"disabled"}));
    assert_eq!(
        mcp::call(&app, "get_release_activation", json!({}))["result"]["structuredContent"],
        status
    );
    app.json("POST", "/api/releases/activation", Some(json!({})), 405);
}

struct Fixture {
    root: tempfile::TempDir,
    addr: Option<SocketAddr>,
    child: Option<Child>,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        fs::write(
            root.path().join("dispatch.json"),
            json!({
                "hosts": {
                    "alpha":{"local":true},
                    "beta":{"ssh":"beta","capabilities":{"generate":true,"evaluate":true,"baseline":true,"plan":false},"reasons":{"plan":"not installed"},"baseline_sources":[{"id":"provider","label":"Controlled test baseline"}]}
                }
            }).to_string(),
        )
        .unwrap();
        fs::create_dir(root.path().join("dist")).unwrap();
        fs::write(root.path().join("dist/index.html"), "brewery static asset").unwrap();
        let dispatch = root.path().join("dispatch");
        fs::write(&dispatch, include_str!("support/dispatch.py")).unwrap();
        fs::set_permissions(&dispatch, fs::Permissions::from_mode(0o700)).unwrap();
        Self {
            root,
            addr: None,
            child: None,
        }
    }

    fn launch(&mut self) {
        self.launch_with(&[]);
    }

    fn launch_with(&mut self, env: &[(&str, PathBuf)]) {
        self.launch_with_timeout(env, Duration::from_secs(7));
    }

    fn launch_with_timeout(&mut self, env: &[(&str, PathBuf)], startup: Duration) {
        let log_path = self.path("server.log");
        let log = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_brewery"))
            .env("BREWERY_LISTEN", "127.0.0.1:0")
            .env("BREWERY_DATA", self.path("state"))
            .env("BREWERY_DISPATCH", self.path("dispatch"))
            .env("BREWERY_DISPATCH_CONFIG", self.path("dispatch.json"))
            .env("BREWERY_WEB_DIST", self.path("dist"))
            .env("BREWERY_POLL_MS", "25")
            .envs(env.iter().map(|(key, value)| (*key, value)))
            .stdout(Stdio::from(log))
            .spawn()
            .unwrap();
        self.child = Some(child);
        self.addr = Some(wait_for_timeout(startup, || {
            assert!(
                self.child.as_mut().unwrap().try_wait().unwrap().is_none(),
                "controller exited before binding"
            );
            let text = fs::read_to_string(&log_path).unwrap();
            text.lines().find_map(|line| {
                line.strip_prefix("brewery listening on http://")?
                    .parse()
                    .ok()
            })
        }));
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            child.wait().unwrap();
        }
    }

    fn path(&self, key: &str) -> PathBuf {
        self.root.path().join(key)
    }

    fn open_request(
        &self,
        method: &str,
        path: &str,
        body: Option<Value>,
        headers: &str,
    ) -> contract::Checked {
        let addr = self.addr.unwrap();
        let mut conn = TcpStream::connect(addr).unwrap();
        conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let body = body.as_ref().map(Value::to_string);
        let host = if headers.contains("Host:") {
            String::new()
        } else {
            format!("Host: {addr}\r\n")
        };
        write!(conn, "{method} {path} HTTP/1.0\r\n{host}{headers}").unwrap();
        if let Some(body) = &body {
            write!(
                conn,
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            )
            .unwrap();
        }
        write!(conn, "\r\n{}", body.as_deref().unwrap_or("")).unwrap();
        contract::Checked::new(conn, method, path)
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<Value>,
        headers: &str,
    ) -> (u16, String) {
        let mut conn = self.open_request(method, path, body, headers);
        let mut data = String::new();
        conn.read_to_string(&mut data).unwrap();
        let (head, body) = data.split_once("\r\n\r\n").unwrap();
        (
            head.split_whitespace().nth(1).unwrap().parse().unwrap(),
            body.to_owned(),
        )
    }

    fn bytes(&self, method: &str, path: &str) -> (u16, Vec<u8>) {
        let mut conn = self.open_request(method, path, None, "");
        let mut data = Vec::new();
        conn.read_to_end(&mut data).unwrap();
        let split = data.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&data[..split]).unwrap();
        (
            head.split_whitespace().nth(1).unwrap().parse().unwrap(),
            data.split_off(split + 4),
        )
    }

    fn json(&self, method: &str, path: &str, body: Option<Value>, expected: u16) -> Value {
        let (status, body) = self.request(method, path, body, "");
        assert_eq!(status, expected, "{method} {path}: {body}");
        if status == 204 {
            Value::Null
        } else {
            serde_json::from_str(&body).unwrap()
        }
    }

    fn register(&self, host: &str, kind: &str, path: &str) -> String {
        id(&self.json(
            "POST",
            "/api/models",
            Some(json!({"host":host,"path":path,"kind":kind})),
            201,
        ))
        .into()
    }

    fn model_records(&self) -> Value {
        let mut state = self.json("GET", "/api/state", None, 200);
        let mut models = state["models"].take();
        for model in models.as_array_mut().unwrap() {
            let model = model.as_object_mut().unwrap();
            model.remove("available");
            model.remove("reason");
        }
        models
    }

    fn enqueue(&self, body: Value) -> String {
        // Worker tests explicitly queue new work, including identical jobs
        // under different worker/receipt conditions. Dedupe tests use POST directly.
        let (status, response) = self.request(
            "POST",
            "/api/jobs",
            Some(body),
            "Brewery-Allow-Duplicate: 1\r\n",
        );
        assert_eq!(status, 201, "{response}");
        id(&serde_json::from_str(&response).unwrap()).into()
    }

    fn detail(&self, id: &str) -> Value {
        self.json("GET", &format!("/api/jobs/{id}"), None, 200)
    }

    fn await_job(&self, id: &str, condition: impl Fn(&Value) -> bool) -> Value {
        wait_for(|| {
            let job = self.detail(id);
            condition(&job).then_some(job)
        })
    }

    fn cancel(&self, id: &str) -> Value {
        self.json(
            "POST",
            &format!("/api/jobs/{id}/cancel"),
            Some(json!({})),
            200,
        )
    }

    fn launches(&self) -> Vec<String> {
        fs::read_to_string(self.path("launches"))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn touch(&self, file: &str) {
        fs::write(self.path(file), "").unwrap();
    }
    fn remove(&self, file: &str) {
        fs::remove_file(self.path(file)).unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn wait_for<T>(f: impl FnMut() -> Option<T>) -> T {
    wait_for_timeout(Duration::from_secs(7), f)
}

fn wait_for_timeout<T>(timeout: Duration, mut f: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(result) = f() {
            return result;
        }
        assert!(Instant::now() < deadline, "timed out");
        sleep(Duration::from_millis(20));
    }
}

fn id(value: &Value) -> &str {
    value["id"].as_str().unwrap()
}

const SUGGEST: &str = "/api/suggestions/paths";

#[path = "support/openapi.rs"]
mod openapi;

#[path = "support/idempotency.rs"]
mod idempotency;

#[path = "support/dedupe.rs"]
mod dedupe;

#[path = "support/portable.rs"]
mod portable;

#[test]
fn suggestions_bound_dispatch_and_leave_compute_idle() {
    let mut app = Fixture::new();
    app.launch();
    for prefix in ["/unreachable/", "/malformed/", "/oversized/"] {
        let error = app.json(
            "POST",
            SUGGEST,
            Some(json!({"host":"alpha","prefix":prefix})),
            502,
        );
        assert_eq!(
            error,
            json!({"error":"path suggestions unavailable","code":"bad_gateway"})
        );
    }
    assert_eq!(
        app.json(
            "POST",
            SUGGEST,
            Some(json!({"host":"beta","prefix":""})),
            200
        ),
        json!({"items":[{"path":"/model roots","kind":"directory"}],"truncated":false})
    );

    let mut timed = app.open_request(
        "POST",
        SUGGEST,
        Some(json!({"host":"alpha","prefix":"/timeout/"})),
        "",
    );
    let abandoned = app.open_request(
        "POST",
        SUGGEST,
        Some(json!({"host":"beta","prefix":"/disconnect/"})),
        "",
    );
    let pids = |key| {
        wait_for(|| {
            let value = fs::read_to_string(app.path(key)).ok()?;
            let (dispatcher, transport) = value.split_once(' ')?;
            Some([
                dispatcher.parse::<u32>().ok()?,
                transport.parse::<u32>().ok()?,
            ])
        })
    };
    let timed_pids = pids("suggest-timeout-pid");
    let abandoned_pids = pids("suggest-disconnect-pid");
    let finished = |pids: [u32; 2]| {
        pids.into_iter().all(|pid| {
            // An orphan may remain as a zombie until init reaps it.
            fs::read_to_string(format!("/proc/{pid}/stat")).map_or(true, |stat| {
                stat.rsplit_once(") ")
                    .is_some_and(|(_, fields)| fields.starts_with("Z "))
            })
        })
    };
    app.json(
        "POST",
        SUGGEST,
        Some(json!({"host":"alpha","prefix":""})),
        503,
    );
    assert!(
        app.launches().is_empty(),
        "suggestions cannot launch queue jobs"
    );
    drop(abandoned);
    // Prove cancellation before the normal request timeout, not merely eventual reaping.
    let start = Instant::now();
    wait_for(|| finished(abandoned_pids).then_some(()));
    assert!(start.elapsed() < Duration::from_secs(2));
    let mut response = String::new();
    timed.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.0 504"), "{response}");
    wait_for(|| finished(timed_pids).then_some(()));
    assert!(app.launches().is_empty());
    let job = app.enqueue(json!({"kind":"cache_cleanup","host":"alpha"}));
    app.await_job(&job, |job| job["state"] == "succeeded");
}

#[test]
fn suggestions_validate_same_origin_json_and_forward_space_preserving_prefix() {
    let mut app = Fixture::new();
    app.launch();
    let body = json!({"host":"alpha","prefix":"/model roots/"});
    let (code, raw) = app.request(
        "POST",
        SUGGEST,
        Some(body.clone()),
        &format!(
            "Origin: http://{}\r\nSec-Fetch-Site: same-origin\r\n",
            app.addr.unwrap()
        ),
    );
    assert_eq!(code, 200, "{raw}");
    assert_eq!(
        serde_json::from_str::<Value>(&raw).unwrap(),
        json!({
            "items":[{"path":"/model roots/demo model.gguf","kind":"file"},
                     {"path":"/model roots/assets","kind":"directory"}],"truncated":true
        })
    );
    assert_eq!(
        app.request("POST", SUGGEST, Some(body), "Origin: http://other.test\r\n")
            .0,
        403
    );
    assert_eq!(
        app.request("POST", SUGGEST, None, "Content-Type: text/plain\r\n")
            .0,
        415
    );
    for host in ["unknown", "auto", "--option", " alpha"] {
        app.json(
            "POST",
            SUGGEST,
            Some(json!({"host":host,"prefix":"/"})),
            400,
        );
    }
    for prefix in [
        "relative".into(),
        "/a/../b".into(),
        "/a/./b".into(),
        "/a//b".into(),
        "/a\nb".into(),
        format!("/{}", "é".repeat(2048)),
    ] {
        app.json(
            "POST",
            SUGGEST,
            Some(json!({"host":"alpha","prefix":prefix})),
            400,
        );
    }
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(state["models"], json!([]));
    assert_eq!(state["jobs"], json!([]));
    assert!(app.launches().is_empty());
}

#[test]
fn hy4_gate_encode_requires_the_exact_same_worker_opt_in() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"hy4_encode":true}},
            "beta":{"local":true,"capabilities":{"hy4_plan":true}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let model = |host| {
        app.json(
            "POST",
            "/api/models",
            Some(json!({
                "name":"Pinned Hy4","host":host,"kind":"hf","path":"/models/hy4"
            })),
            201,
        )["id"]
            .clone()
    };
    let source = model("alpha");
    let other = model("beta");
    let body = json!({"kind":"convert","host":"alpha","input_ids":[source],
        "options":{"hy4_overrides":{"blk.1.attn_gate.weight":"Q8_0"}}});
    app.json("POST", "/api/jobs", Some(body.clone()), 201);
    for (key, value, status) in [
        ("kind", json!("plan"), 409),
        ("host", json!("auto"), 400),
        ("input_ids", json!([other]), 400),
        (
            "options",
            json!({"hy4_overrides":{"blk.1.ffn_down_exps.weight":"Q8_0"}}),
            400,
        ),
        (
            "options",
            json!({"hy4_overrides":{"blk.1.attn_gate.weight":"Q8_0"},"threads":1}),
            400,
        ),
        ("options", json!({}), 409),
    ] {
        let mut bad = body.clone();
        bad[key] = value;
        app.json("POST", "/api/jobs", Some(bad), status);
    }
    app.json(
        "POST",
        "/api/conversions",
        Some(json!({"host":"alpha","input_ids":[source],
        "options":body["options"]})),
        400,
    );
}

#[test]
fn diff_traces_matches_prompts_and_tokens() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({
            "hosts":{"alpha":{"local":true,"capabilities":{"trace":true}}}
        })
        .to_string(),
    )
    .unwrap();
    app.launch();
    let model = app.register("alpha", "gguf", "/models/trace.gguf");
    let request = json!({"kind":"trace","host":"alpha","input_ids":[model],"prompt":"one two",
        "options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":3}});
    let run = |body| {
        let id = app.enqueue(body);
        app.await_job(&id, |job| job["state"] == "succeeded");
        id
    };
    let a = run(request.clone());
    let mut edited = request.clone();
    edited["options"]["interventions"] =
        json!([{"layer":0,"role":"l_out","positions":[0],"op":"zero"}]);
    let b = run(edited);
    let path = format!("/api/diff/traces?a={a}&b={b}");
    let result = app.json("GET", &path, None, 200);
    assert_eq!(app.json("GET", &path, None, 200), result);
    app.json("GET", &format!("{path}&start=2&end=1"), None, 400);
    let row = &result["activations"][0];
    assert_eq!(row["layer"], 0);
    assert_eq!(row["role"], "l_out");
    assert_eq!(row["position"], 0);
    assert_eq!(row["l2"], 1.);
    assert_eq!(row["linf"], 1.);
    assert!(row["cosine"].is_null());
    for key in ["model_logits", "logit_lens"] {
        let logits = &result[key][0];
        assert_eq!(logits["entered"], json!([8]));
        assert_eq!(logits["exited"], json!([7]));
        assert_eq!(logits["shared_count"], 2);
        assert_eq!(logits["linf"], 1.);
        assert!((logits["kl_a_to_b_shared"].as_f64().unwrap() - 0.08260774489474476).abs() < 1e-12);
    }
    let mut other = request.clone();
    other["prompt"] = json!("different text");
    let different = run(other);
    app.json(
        "GET",
        &format!("/api/diff/traces?a={a}&b={different}"),
        None,
        422,
    );
    let mut other = request;
    other["options"]["top_k"] = json!(2);
    let different = run(other);
    app.json(
        "GET",
        &format!("/api/diff/traces?a={a}&b={different}"),
        None,
        422,
    );
    fs::write(app.path("trace-token-mismatch"), &b).unwrap();
    app.json("GET", &format!("{path}&start=0&end=1"), None, 422);
    fs::write(app.path("trace-pruned"), "").unwrap();
    app.json("GET", &path, None, 404);
}

#[test]
fn trace_admits_hgn_library_input_but_not_hgn_interventions() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        r#"{"hosts":{"alpha":{"local":true,"capabilities":{"trace":true}}}}"#,
    )
    .unwrap();
    app.launch();
    let model = app.register("alpha", "hgn", "/models/checkpoint.hgn");
    let mut body = json!({"kind":"trace","host":"alpha","input_ids":[model],"prompt":"one two",
        "options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":1,
                   "interventions":[{"op":"zero","layer":0,"role":"l_out","positions":[0]}]}});
    app.json("POST", "/api/jobs", Some(body.clone()), 400);
    body["options"]
        .as_object_mut()
        .unwrap()
        .remove("interventions");
    let id = app.enqueue(body);
    let job = app.await_job(&id, |job| job["state"] == "succeeded");
    assert_eq!(job["result"]["envelope"]["inputs"][0]["kind"], "hgn");
}

#[test]
fn trace_admission_and_reads_are_bounded() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({
            "hosts": {"alpha":{"local":true,"capabilities":{"trace":true}}, "beta":{"local":true}},
            "trace":{"default_byte_cap":65536,"max_byte_cap":131072,"retain_jobs":2}
        })
        .to_string(),
    )
    .unwrap();
    app.launch();
    let model = app.register("alpha", "gguf", "/models/trace.gguf");
    let body = json!({"kind":"trace","host":"alpha","input_ids":[model],"prompt":"one two",
        "options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":2}});
    for (key, value) in [
        ("byte_cap", json!(131073)),
        ("roles", json!(["../weights"])),
        ("positions", json!([4096])),
        ("prompts", json!(["conflicts with prompt"])),
        ("layers", json!((0..65).collect::<Vec<_>>())),
        ("retain_jobs", json!(10)),
        (
            "interventions",
            json!([{"op":"zero","layer":0,"role":"kq_soft_max","positions":[0]}]),
        ),
    ] {
        let mut bad = body.clone();
        bad["options"][key] = value;
        app.json("POST", "/api/jobs", Some(bad), 400);
    }
    let mut off = body.clone();
    off["host"] = json!("beta");
    app.json("POST", "/api/jobs", Some(off), 409);
    assert!(app.launches().is_empty());
    assert_eq!(
        app.json("GET", "/api/settings", None, 200)["trace"],
        json!({"default_byte_cap":65536,"max_byte_cap":131072,"retain_jobs":2})
    );
    let id = app.enqueue(body);
    let job = app.await_job(&id, |job| job["state"] == "succeeded");
    assert_eq!(job["result"]["envelope"]["options"]["byte_cap"], 65536);
    assert_eq!(job["result"]["envelope"]["options"]["retain_jobs"], 2);
    let path = format!("/api/jobs/{id}/trace");
    assert_eq!(app.json("GET", &path, None, 200)["schema_version"], 1);
    app.json(
        "GET",
        &format!("{path}/tensor?layer=0&role=l_out&start=2&end=1"),
        None,
        400,
    );
    assert_eq!(
        app.json(
            "GET",
            &format!("{path}/tensor?layer=0&role=l_out&start=0&end=1"),
            None,
            200
        )["rows"][0]["data_base64"],
        "AACAPw=="
    );
    app.json(
        "GET",
        &format!("{path}/tensor?layer=0&role=l_out"),
        None,
        413,
    );
    fs::write(app.path("trace-pruned"), "").unwrap();
    app.json("GET", &path, None, 404);

    let mut large = json!({"kind":"trace","input_ids":[model],
        "options":{"layers":(0..65).collect::<Vec<_>>(),"roles":["l_out"],"positions":[0],"top_k":0,
            "full_dump":true,"byte_cap":33554433,"prompts":["one","two"],
            "interventions":[{"op":"scale","factor":0.5,"layer":0,"role":"l_out","positions":[0]}]}});
    app.json("POST", "/api/jobs", Some(large.clone()), 400);
    large["options"]["byte_cap"] = json!(131072);
    let multi = app.enqueue(large);
    let done = app.await_job(&multi, |job| job["state"] == "succeeded");
    assert_eq!(
        done["result"]["envelope"]["options"]["prompts"],
        json!(["one", "two"])
    );
}

#[test]
fn hy4_plan_requires_an_opted_in_source_host_and_exact_override() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"capabilities":{"hy4_plan":true}},
            "beta":{"local":true}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let model = |host| {
        app.json(
            "POST",
            "/api/models",
            Some(json!({
                "name":"Pinned Hy4","host":host,"kind":"hf","path":"/models/hy4"
            })),
            201,
        )["id"]
            .clone()
    };
    let source = model("alpha");
    let other = model("beta");
    let body = json!({"kind":"plan","host":"alpha","input_ids":[source],
        "options":{"hy4_overrides":{"blk.1.ffn_down_exps.weight":"Q8_0"}}});
    app.json("POST", "/api/jobs", Some(body.clone()), 201);
    for (key, value, status) in [
        ("kind", json!("convert"), 409),
        ("input_ids", json!([other]), 400),
        (
            "options",
            json!({"hy4_overrides":{"blk.1.ffn_up_exps.weight":"Q8_0"}}),
            400,
        ),
        (
            "options",
            json!({"hy4_overrides":{"blk.1.ffn_down_exps.weight":"Q8_0"},"threads":1}),
            400,
        ),
    ] {
        let mut bad = body.clone();
        bad[key] = value;
        app.json("POST", "/api/jobs", Some(bad), status);
    }
    let mut generic = body.clone();
    generic["options"] = json!({});
    app.json("POST", "/api/jobs", Some(generic), 409);
    let mut off = body;
    off["host"] = json!("beta");
    off["input_ids"] = json!([other]);
    app.json("POST", "/api/jobs", Some(off), 409);
}

#[test]
fn benchmark_jobs_only_dispatch_ids_allowlisted_for_an_opted_in_host() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{
                "local":true,"capabilities":{"benchmark":true},
                "benchmark_targets":[{"id":"local-model","label":"Local model"}],
                "benchmarks":[{"id":"tools"},{"id":"better-bench"}]
            },
            "beta":{
                "local":true,"capabilities":{"benchmark":true},
                "benchmark_targets":[{"id":"other-model"}],
                "benchmarks":[{"id":"other-suite"}]
            },
            "off":{
                "local":true,
                "benchmark_targets":[{"id":"local-model"}],
                "benchmarks":[{"id":"tools"}]
            }
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(state["capabilities"]["benchmark"], true);
    assert_eq!(
        state["hosts"][0]["benchmark_targets"],
        json!([{"id":"local-model","label":"Local model"}])
    );
    assert_eq!(
        state["hosts"][0]["benchmarks"],
        json!([{"id":"tools"},{"id":"better-bench"}])
    );
    assert_eq!(state["hosts"][2]["capabilities"]["benchmark"], false);
    let options = json!({"benchmark_target":"local-model","benchmarks":["better-bench","tools"]});
    let valid = json!({"kind":"benchmark","host":"alpha","input_ids":[],"options":options});
    for invalid in [
        json!({"benchmark_target":"other-model","benchmarks":["tools"]}),
        json!({"benchmark_target":"local-model","benchmarks":["other-suite"]}),
        json!({"benchmark_target":"local-model","benchmarks":["tools","tools"]}),
        json!({"benchmark_target":"local-model","benchmarks":[]}),
        json!({"benchmark_target":"local-model","benchmarks":["a","b","c","d","e","f","g","h","i"]}),
        json!({"benchmark_target":"../local-model","benchmarks":["tools"]}),
        json!({"benchmark_target":"local-model","benchmarks":["https://example.test"]}),
        json!({"benchmark_target":"local-model","benchmarks":["Tools"]}),
        json!({"benchmark_target":"local-model","benchmarks":"tools"}),
        json!({"benchmark_target":"local-model","benchmarks":["tools"],"args":["--anything"]}),
        json!({"benchmark_target":"local-model"}),
    ] {
        let mut job = valid.clone();
        job["options"] = invalid;
        app.json("POST", "/api/jobs", Some(job), 400);
    }
    let mut wrong_host = valid.clone();
    wrong_host["host"] = json!("off");
    app.json("POST", "/api/jobs", Some(wrong_host), 409);
    let mut with_prompt = valid.clone();
    with_prompt["prompt"] = json!("Not allowed");
    app.json("POST", "/api/jobs", Some(with_prompt), 400);
    let input = app.register("alpha", "gguf", "/allowed/a.gguf");
    let mut with_input = valid.clone();
    with_input["input_ids"] = json!([input]);
    app.json("POST", "/api/jobs", Some(with_input), 400);
    let mut without_host = valid.clone();
    without_host.as_object_mut().unwrap().remove("host");
    app.json("POST", "/api/jobs", Some(without_host), 400);
    assert!(app.launches().is_empty());
    let job = app.enqueue(valid);
    let done = app.await_job(&job, |job| job["state"] == "succeeded");
    assert_eq!(
        done["result"],
        json!({
            "action":"start","host":"alpha",
            "envelope":{"kind":"benchmark","inputs":[],"options":options}
        })
    );
}

#[test]
fn malformed_benchmark_allowlists_prevent_controller_startup() {
    let app = Fixture::new();
    for choices in [
        json!([{"id":"good","url":"http://example.test"}]),
        json!([{"id":"good","args":["--unsafe"]}]),
        json!([{"id":"../bad"}]),
        json!([{"id":"same"},{"id":"same"}]),
    ] {
        fs::write(
            app.path("dispatch.json"),
            json!({"hosts":{"alpha":{"local":true,"benchmark_targets":choices}}}).to_string(),
        )
        .unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_brewery"))
            .env("BREWERY_LISTEN", "127.0.0.1:0")
            .env("BREWERY_DATA", app.path("state"))
            .env("BREWERY_DISPATCH_CONFIG", app.path("dispatch.json"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("benchmark_targets"));
    }
}

#[test]
fn status_polls_of_a_running_job_back_off_and_a_cancel_stays_prompt() {
    let mut app = Fixture::new();
    app.launch_with(&[("BREWERY_POLL_MS", "200".into())]);
    app.touch("hold");
    let source = app.register("alpha", "gguf", "/registered/source.gguf");
    let job = app.enqueue(json!({"kind":"inspect","host":"alpha","input_ids":[source]}));
    let calls = || {
        fs::read_to_string(app.path(&format!("{job}.status-calls")))
            .unwrap_or_default()
            .lines()
            .count()
    };
    wait_for(|| (calls() >= 3).then_some(()));
    let before = calls();
    sleep(Duration::from_secs(3));
    // One call per second at most; without backoff there are about ten.
    let during = calls() - before;
    assert!((1..=4).contains(&during), "{during} status calls in 3 s");
    let started = Instant::now();
    app.cancel(&job);
    app.await_job(&job, |job| job["state"] == "cancelled");
    assert!(
        started.elapsed() < Duration::from_millis(900),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn the_launch_limit_ends_only_a_launch_that_stops_advancing() {
    let mut app = Fixture::new();
    app.launch_with(&[("BREWERY_DISPATCH_TIMEOUT_SECS", "2".into())]);
    let source = app.register("alpha", "gguf", "/registered/source.gguf");
    let transfer = json!({"kind":"transfer","host":"beta","input_ids":[source]});

    fs::write(app.path("slow-staging"), "advance").unwrap();
    let advancing = app.enqueue(transfer.clone());
    wait_for(|| (!app.launches().is_empty()).then_some(()));
    sleep(Duration::from_millis(3500));
    assert_eq!(app.launches(), [format!("{advancing} transfer beta")]);
    app.touch(&format!("{advancing}.release"));
    app.await_job(&advancing, |job| job["state"] == "succeeded");

    fs::write(app.path("slow-staging"), "stalled").unwrap();
    let stalled = app.enqueue(transfer);
    // Killed at the limit and launched again, which resumes staging.
    wait_for(|| {
        let launches = app.launches();
        (launches
            .iter()
            .filter(|line| line.starts_with(&stalled))
            .count()
            == 2)
            .then_some(())
    });
    app.cancel(&stalled);
}

#[test]
fn in_flight_staging_progress_is_advisory_and_cancellable() {
    let mut app = Fixture::new();
    app.launch();
    let source = app.register("alpha", "gguf", "/registered/source.gguf");
    app.touch("sample_launch");
    let transfer = app.enqueue(json!({"kind":"transfer","host":"beta","input_ids":[source]}));
    let next = app.enqueue(json!({"kind":"cache_cleanup","host":"beta"}));

    let copy = app.await_job(&transfer, |job| job["progress"] == "Copying: 120 / 360 GB");
    assert_eq!(copy["state"], "running");
    assert_eq!(copy["has_result"], false);
    assert!(copy.get("result").is_none());
    assert_eq!(copy["events"].as_array().unwrap().len(), 2);
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(state["jobs"][0]["progress"], copy["progress"]);
    assert_eq!(app.detail(&next)["state"], "queued");
    assert_eq!(app.launches(), [format!("{transfer} transfer beta")]);

    let status_pid_file = app.path(&format!("{transfer}.status-pid"));
    let pid = |file| wait_for(|| fs::read_to_string(&file).ok().filter(|pid| !pid.is_empty()));
    let status_pid = pid(status_pid_file);
    let launch_pid = pid(app.path(&format!("{transfer}.sampling")));
    app.cancel(&transfer);
    let cancelled = app.await_job(&transfer, |job| job["state"] == "cancelled");
    assert!(cancelled.get("result").is_none());
    wait_for(|| {
        (!PathBuf::from(format!("/proc/{status_pid}")).exists()
            && !PathBuf::from(format!("/proc/{launch_pid}")).exists())
        .then_some(())
    });
    app.await_job(&next, |job| job["state"] == "succeeded");
    assert_eq!(
        app.launches(),
        [
            format!("{transfer} transfer beta"),
            format!("{next} cleanup beta")
        ]
    );
}

#[test]
fn same_origin_library_survives_restart() {
    let mut app = Fixture::new();
    app.launch();
    assert_eq!(
        app.request("GET", "/", None, ""),
        (200, "brewery static asset".into())
    );
    assert_eq!(
        app.request("GET", "/api/state", None, "Host: rebound.example\r\n")
            .0,
        403
    );
    assert_eq!(
        app.request("GET", "/api/state", None, "Sec-Fetch-Site: cross-site\r\n")
            .0,
        403
    );
    assert_eq!(
        app.request(
            "POST",
            "/api/prompts",
            Some(json!({"name":"x","text":"y"})),
            "Origin: https://different.example\r\n"
        )
        .0,
        403
    );
    assert_eq!(
        app.request("DELETE", "/api/models/unknown", None, "Origin: null\r\n")
            .0,
        403
    );
    assert_eq!(
        app.request("POST", "/api/prompts", None, "Content-Type: text/plain\r\n")
            .0,
        415
    );
    let created = app.json(
        "POST",
        "/api/prompts",
        Some(json!({"name":"p","text":"Which is longer?\n"})),
        201,
    );
    app.json(
        "POST",
        "/api/models",
        Some(json!({"host":"ghost","path":"/a.gguf","kind":"gguf"})),
        400,
    );
    app.json(
        "POST",
        "/api/models",
        Some(json!({"host":"alpha","path":"/models/../a.gguf","kind":"gguf"})),
        400,
    );
    let model = app.json(
        "POST",
        "/api/models",
        Some(json!({"host":"alpha","path":"/models/a file.gguf","kind":"gguf"})),
        201,
    );
    app.stop();
    app.launch();
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(state["hosts"][1]["reasons"]["plan"], "not installed");
    let mut model = model;
    model.as_object_mut().unwrap().remove("available");
    model.as_object_mut().unwrap().remove("reason");
    assert_eq!(app.model_records(), json!([model]));
    assert_eq!(state["prompts"][0], created);
    app.json(
        "DELETE",
        &format!("/api/models/{}", model["id"].as_str().unwrap()),
        None,
        204,
    );
    assert_eq!(
        app.json("GET", "/api/state", None, 200)["models"],
        json!([])
    );
}

#[test]
fn legacy_model_records_keep_their_identity_and_report_unknown_availability() {
    let mut app = Fixture::new();
    let state = app.path("state");
    fs::create_dir(&state).unwrap();
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).unwrap();
    let db = rusqlite::Connection::open(state.join("controller.db")).unwrap();
    db.execute_batch(
        "CREATE TABLE models(id TEXT PRIMARY KEY, body TEXT NOT NULL);
         INSERT INTO models VALUES
         ('legacy-a','{\"id\":\"legacy-a\",\"name\":\"Manual\",\"host\":\"alpha\",\"path\":\"/models/a.gguf\",\"kind\":\"gguf\"}'),
         ('legacy-b','{\"id\":\"legacy-b\",\"name\":\"Old host\",\"host\":\"gone\",\"path\":\"/models/b\",\"kind\":\"hf\"}');",
    )
    .unwrap();
    drop(db);
    app.launch();
    let state = app.json("GET", "/api/state", None, 200);
    let models = state["models"].as_array().unwrap();
    assert_eq!(models.len(), 2);
    for (model, (id, name, host, path, kind)) in models.iter().zip([
        ("legacy-a", "Manual", "alpha", "/models/a.gguf", "gguf"),
        ("legacy-b", "Old host", "gone", "/models/b", "hf"),
    ]) {
        assert_eq!(model["id"], id);
        assert_eq!(model["name"], name);
        assert_eq!(model["host"], host);
        assert_eq!(model["path"], path);
        assert_eq!(model["kind"], kind);
        let expected = if host == "gone" {
            json!(false)
        } else {
            Value::Null
        };
        assert_eq!(model.get("available"), Some(&expected));
        if host == "gone" {
            assert_eq!(
                model["reason"],
                "The owning worker is not configured or is disabled."
            );
        } else {
            assert!(model["reason"].as_str().is_some_and(|s| !s.is_empty()));
        }
        for missing in ["sha256", "bytes", "job_id"] {
            assert!(model.get(missing).is_none());
        }
    }
}

#[test]
fn library_checks_models_asynchronously_and_caches_worker_replies() {
    let mut app = Fixture::new();
    app.touch("model-stat-fixture");
    app.launch();
    let paths = [
        ("alpha", "/models/slow.gguf"),
        ("alpha", "/models/current.gguf"),
        ("beta", "/models/missing.gguf"),
        ("beta", "/outside/outside.gguf"),
        ("beta", "/models/unknown.gguf"),
    ];
    for (host, path) in paths {
        app.register(host, "gguf", path);
    }
    let start = Instant::now();
    let first = app.json("GET", "/api/state", None, 200);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "snapshot waited for worker"
    );
    assert!(first["models"][0]["available"].is_null());
    let state = wait_for(|| {
        let state = app.json("GET", "/api/state", None, 200);
        (state["models"][0]["reason"] == "The controller could not check this path on the worker."
            && state["models"][4]["reason"]
                == "Worker does not report file state. Update the worker."
            && state["models"][1]["available"] == true
            && state["models"][2]["available"] == false
            && state["models"][3]["available"] == false)
            .then_some(state)
    });
    let models = state["models"].as_array().unwrap();
    assert!(models[0]["available"].is_null());
    assert_eq!(models[1]["bytes"], 7);
    assert!(models[1].get("sha256").is_none());
    assert_eq!(
        models[2]["reason"],
        "The model path does not exist on the worker."
    );
    assert_eq!(
        models[3]["reason"],
        "The worker does not allow access to this path."
    );
    assert!(models[4]["available"].is_null());
    for _ in 0..3 {
        app.json("GET", "/api/state", None, 200);
    }
    let calls = fs::read_to_string(app.path("model-stat-calls")).unwrap();
    for (_, path) in paths {
        assert_eq!(
            calls.lines().filter(|line| *line == path).count(),
            1,
            "{calls}"
        );
    }
    assert_eq!(state["event_cursor"], first["event_cursor"]);
    assert_eq!(state["jobs"], json!([]));
}

#[test]
fn library_preserves_directory_suffix_when_checking_safetensors_paths() {
    let mut app = Fixture::new();
    app.touch("model-stat-fixture");
    app.launch();
    app.register("beta", "safetensors", "/models/current.safetensors");
    app.register("beta", "safetensors", "/models/current.safetensors/.");
    let state = wait_for(|| {
        let state = app.json("GET", "/api/state", None, 200);
        state["models"]
            .as_array()
            .unwrap()
            .iter()
            .all(|model| model["available"].is_boolean())
            .then_some(state)
    });
    assert_eq!(state["models"][0]["available"], true);
    assert_eq!(state["models"][1]["available"], false);
    let calls = fs::read_to_string(app.path("model-stat-calls")).unwrap();
    assert!(
        calls
            .lines()
            .any(|path| path == "/models/current.safetensors/.")
    );
}

#[test]
fn library_coalesces_paths_and_checks_other_workers_during_a_backlog() {
    let mut app = Fixture::new();
    app.touch("model-stat-fixture");
    app.launch();
    for _ in 0..8 {
        app.register("alpha", "gguf", "/models/slow.gguf");
        app.register("alpha", "gguf", "/models//slow.gguf");
    }
    for suffix in 0..8 {
        app.register("alpha", "gguf", &format!("/models/{suffix}/slow.gguf"));
    }
    let beta = [
        app.register("beta", "gguf", "/models/current.gguf"),
        app.register("beta", "gguf", "/models//current.gguf"),
        app.register("beta", "gguf", "/models/./current.gguf"),
    ];
    let start = Instant::now();
    loop {
        let state = app.json("GET", "/api/state", None, 200);
        let models = state["models"].as_array().unwrap();
        if beta.iter().all(|id| {
            models
                .iter()
                .any(|model| model["id"] == id.as_str() && model["available"] == true)
        }) {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "alpha backlog blocked beta"
        );
        sleep(Duration::from_millis(20));
    }
    let calls = fs::read_to_string(app.path("model-stat-calls")).unwrap();
    assert_eq!(calls.lines().count(), 2, "{calls}");
    assert_eq!(
        calls
            .lines()
            .filter(|line| *line == "/models/slow.gguf")
            .count(),
        1
    );
}

#[test]
fn job_detail_returns_submitted_prompt_after_edit_and_restart() {
    let mut app = Fixture::new();
    app.launch();
    let a = app.register("alpha", "gguf", "/models/a.gguf");
    let b = app.register("alpha", "gguf", "/models/b.gguf");
    let saved = app.json(
        "POST",
        "/api/prompts",
        Some(json!({"name":"Saved","text":"Original\n"})),
        201,
    );
    app.touch("hold");
    let from_saved =
        app.enqueue(json!({"kind":"compare","input_ids":[a,b],"prompt_id":id(&saved)}));
    let typed = app.enqueue(json!({"kind":"compare","input_ids":[a,b],"prompt":"Typed prompt\n"}));
    let no_prompt = app.enqueue(json!({"kind":"cache_cleanup","host":"alpha"}));
    app.json(
        "PUT",
        &format!("/api/prompts/{}", id(&saved)),
        Some(json!({"name":"Saved","text":"Edited"})),
        200,
    );
    app.stop();
    app.launch();
    let detail = app.detail(&from_saved);
    assert_eq!(detail["prompt_text"], "Original\n");
    assert_eq!(detail["prompt_id"], id(&saved));
    let detail = app.detail(&typed);
    assert_eq!(detail["prompt_text"], "Typed prompt\n");
    assert!(detail["prompt_id"].is_null());
    assert_eq!(
        app.detail(&no_prompt).get("prompt_text"),
        Some(&Value::Null)
    );
}

#[test]
fn saved_prompt_put_replaces_fields_without_changing_id() {
    let mut app = Fixture::new();
    app.launch();
    let saved = app.json(
        "POST",
        "/api/prompts",
        Some(json!({"name":"Old name","text":"Old text"})),
        201,
    );
    let path = format!("/api/prompts/{}", id(&saved));
    let change = json!({"name":"New name","text":"New text\n"});
    for (request, status) in [
        (json!({"name":"","text":"Valid text"}), 400),
        (json!({"name":"Valid name","text":""}), 400),
        (json!({"name":"Valid name"}), 422),
    ] {
        app.json("PUT", &path, Some(request), status);
    }
    assert_eq!(
        app.request(
            "PUT",
            &path,
            Some(change.clone()),
            "Sec-Fetch-Site: cross-site\r\n"
        )
        .0,
        403
    );
    app.json("PUT", &path, None, 415);
    let before = app.json("GET", "/api/state", None, 200);
    assert_eq!(before["prompts"], json!([saved]));
    let updated = app.json("PUT", &path, Some(change.clone()), 200);
    assert_eq!(
        updated,
        json!({"id":id(&saved),"name":"New name","text":"New text\n"})
    );
    let updated_state = app.json("GET", "/api/state", None, 200);
    assert_eq!(
        updated_state["event_cursor"],
        before["event_cursor"].as_i64().unwrap() + 1
    );
    assert_eq!(app.json("PUT", &path, Some(change.clone()), 200), updated);
    assert_eq!(app.json("GET", "/api/state", None, 200), updated_state);
    app.stop();
    app.launch();
    assert_eq!(
        app.json("GET", "/api/state", None, 200)["prompts"],
        json!([updated])
    );
    app.json("PUT", "/api/prompts/missing", Some(change), 404);
}

#[test]
fn saved_prompt_delete_refuses_active_jobs_and_preserves_history() {
    let mut app = Fixture::new();
    app.launch();
    let saved = app.json(
        "POST",
        "/api/prompts",
        Some(json!({"name":"Test","text":"Keep this text in job history."})),
        201,
    );
    let other = app.json(
        "POST",
        "/api/prompts",
        Some(json!({"name":"Queued","text":"Text for the queued job."})),
        201,
    );
    let path = format!("/api/prompts/{}", id(&saved));
    let a = app.register("alpha", "gguf", "/models/a.gguf");
    let b = app.register("beta", "gguf", "/models/b.gguf");
    app.touch("hold");
    let submit = |prompt: &Value| {
        app.enqueue(json!({"kind":"compare","input_ids":[a,b],"prompt_id":id(prompt)}))
    };
    let running = submit(&saved);
    app.await_job(&running, |job| job["progress"] == "worker progress");
    let queued = submit(&other);
    assert_eq!(app.detail(&queued)["state"], "queued");
    let blocked = |path: &str, job: &str| {
        assert_eq!(
            app.json("DELETE", path, None, 409)["error"],
            format!("Job {job} uses this prompt.")
        );
    };
    blocked(&path, &running);
    let other_path = format!("/api/prompts/{}", id(&other));
    blocked(&other_path, &queued);
    assert_eq!(
        app.request("DELETE", &path, None, "Origin: null\r\n").0,
        403
    );
    app.remove("hold");
    let completed = app.await_job(&running, |job| job["state"] == "succeeded");
    app.await_job(&queued, |job| job["state"] == "succeeded");
    app.json("DELETE", &other_path, None, 204);

    app.touch("hold");
    let active = submit(&saved);
    app.await_job(&active, |job| job["progress"] == "worker progress");
    app.touch("offline");
    let cancelling = app.cancel(&active);
    assert_eq!(cancelling["state"], "running");
    assert_eq!(cancelling["cancel_requested"], true);
    blocked(&path, &active);
    app.remove("offline");
    app.await_job(&active, |job| job["state"] == "cancelled");
    let cursor = app.json("GET", "/api/state", None, 200)["event_cursor"]
        .as_i64()
        .unwrap();
    app.json("DELETE", &path, None, 204);
    app.json("DELETE", &path, None, 404);
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(state["prompts"], json!([]));
    assert_eq!(state["event_cursor"], cursor + 1);
    assert_eq!(app.detail(&running), completed);
    assert_eq!(
        completed["result"]["envelope"]["prompt"],
        "Keep this text in job history."
    );
}

#[test]
fn fifo_holds_slot_during_transport_loss_and_reconciles_restart() {
    let mut app = Fixture::new();
    app.launch();
    let a = app.register("alpha", "gguf", "/model roots/a'.gguf");
    let b = app.register("beta", "gguf", "/models/b.gguf");
    let saved = app.json(
        "POST",
        "/api/prompts",
        Some(json!({"name":"unicode","text":"<< Café? >>\n"})),
        201,
    );
    app.touch("hold");
    let compare = app.enqueue(
        json!({"kind":"compare","input_ids":[a,b],"prompt_id":id(&saved),"options":{"n":0}}),
    );
    let active = app.await_job(&compare, |job| job["progress"] == "worker progress");
    assert!(
        active.get("result").is_none(),
        "must not publish staging data"
    );
    assert_eq!(active["has_result"], false);
    let next = app.enqueue(json!({"kind":"inspect","input_ids":[b]}));
    let queued_cancel = app.enqueue(json!({"kind":"cache_cleanup","host":"beta"}));
    assert_eq!(app.cancel(&queued_cancel)["state"], "cancelled");
    app.json("DELETE", &format!("/api/models/{b}"), None, 204);
    app.touch("offline");
    let offline = app.await_job(&compare, |job| {
        job["error"]
            .as_str()
            .is_some_and(|error| error.contains("transport failure"))
    });
    assert_eq!(offline["state"], "running");
    app.stop();
    app.launch();
    app.await_job(&compare, |job| {
        job["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|event| event["progress"] == "Controller was interrupted; reconciling with worker")
    });
    assert_eq!(app.detail(&next)["state"], "queued");
    assert_eq!(app.launches(), [format!("{compare} start alpha")]);
    app.remove("offline");
    app.remove("hold");
    let completed = app.await_job(&compare, |job| job["state"] == "succeeded");
    assert_eq!(completed["result"]["host"], "alpha");
    assert_eq!(
        completed["result"]["envelope"]["inputs"][0]["path"],
        "/model roots/a'.gguf"
    );
    assert_eq!(completed["result"]["envelope"]["inputs"][1]["host"], "beta");
    assert_eq!(completed["result"]["envelope"]["prompt"], "<< Café? >>\n");
    let completed_next = app.await_job(&next, |job| job["state"] == "succeeded");
    assert_eq!(
        completed_next["result"]["envelope"]["inputs"][0]["path"],
        "/models/b.gguf"
    );
    assert_eq!(
        app.launches(),
        [
            format!("{compare} start alpha"),
            format!("{next} start beta")
        ]
    );
    assert_eq!(app.cancel(&compare)["state"], "succeeded");
    assert_eq!(
        app.detail(&compare),
        completed,
        "terminal result and log are immutable"
    );
    let state = app.json("GET", "/api/state", None, 200);
    assert_eq!(state["jobs"][0]["has_result"], true);
    assert!(state["jobs"][0].get("result").is_none());
}

#[test]
fn restart_missing_fails_without_launching_again() {
    let mut app = Fixture::new();
    app.launch();
    let a = app.register("alpha", "hf", "/allowed/hf");
    app.touch("hold");
    let running = app.enqueue(json!({"kind":"inspect","input_ids":[a]}));
    app.await_job(&running, |job| job["progress"] == "worker progress");
    app.stop();
    app.touch(&format!("{running}.forget"));
    app.launch();
    let failed = app.await_job(&running, |job| job["state"] == "failed");
    assert!(failed["error"].as_str().unwrap().contains("not restarted"));
    assert!(failed.get("result").is_none());
    assert_eq!(app.launches(), [format!("{running} start alpha")]);
}

#[test]
fn live_reconnect_reuses_id_and_running_cancel_discards_partials() {
    let mut app = Fixture::new();
    app.launch();
    let a = app.register("alpha", "gguf", "/allowed/model.gguf");
    app.touch("failstart");
    app.touch("hold");
    let running = app.enqueue(json!({"kind":"inspect","input_ids":[a]}));
    app.await_job(&running, |job| job["progress"] == "worker progress");
    assert_eq!(
        app.launches(),
        [
            format!("{running} start alpha"),
            format!("{running} start alpha")
        ]
    );
    app.touch("offline");
    assert_eq!(app.cancel(&running)["cancel_requested"], true);
    let cancelled = app.await_job(&running, |job| {
        job["error"]
            .as_str()
            .is_some_and(|error| error.contains("transport failure"))
    });
    assert_eq!(
        cancelled["state"], "running",
        "unreachable cannot confirm cancellation"
    );
    app.remove("offline");
    let cancelled = app.await_job(&running, |job| job["state"] == "cancelled");
    assert!(cancelled.get("result").is_none());

    app.touch("blocking_start");
    let blocked = app.enqueue(json!({"kind":"inspect","input_ids":[a]}));
    wait_for(|| app.path(&format!("{blocked}.json")).exists().then_some(()));
    app.cancel(&blocked);
    app.await_job(&blocked, |job| job["state"] == "cancelled");

    app.remove("blocking_start");
    app.remove("hold");
    app.touch("fail");
    let bad = app.enqueue(json!({"kind":"inspect","input_ids":[a]}));
    let bad = app.await_job(&bad, |job| job["state"] == "failed");
    assert_eq!(bad["error"], "validation failed");
    assert!(bad.get("result").is_none());
}

#[test]
fn transfer_and_evaluation_workflows_use_registered_paths_and_typed_options() {
    let mut app = Fixture::new();
    app.launch();
    let a = app.register("alpha", "gguf", "/purported/model.gguf");
    let hgn = app.register("beta", "hgn", "/verified/bundle");
    let preview = app.enqueue(json!({"kind":"transfer_preview","host":"beta","input_ids":[a]}));
    let preview = app.await_job(&preview, |job| job["state"] == "succeeded");
    assert_eq!(preview["result"]["action"], "preview_transfer");
    assert_eq!(preview["result"]["missing_bytes"], 7);
    let transfer = app.enqueue(json!({"kind":"transfer","host":"beta","input_ids":[a]}));
    let transfer = app.await_job(&transfer, |job| job["state"] == "succeeded");
    let artifact = app.register(
        "beta",
        "gguf",
        transfer["result"]["inputs"][0]["path"].as_str().unwrap(),
    );
    let cleanup = app.enqueue(
        json!({"kind":"cache_cleanup","host":"beta","options":{"bundle_sha256":"b".repeat(64)}}),
    );
    let cleanup = app.await_job(&cleanup, |job| job["state"] == "succeeded");
    assert_eq!(cleanup["result"]["action"], "cleanup");
    assert_eq!(cleanup["result"]["envelope"]["kind"], "cache-cleanup");
    let generated = app.enqueue(
        json!({"kind":"generate","input_ids":[hgn],"prompt":"Hello","options":{"max_tokens":64}}),
    );
    let generated = app.await_job(&generated, |job| job["state"] == "succeeded");
    assert_eq!(
        generated["result"]["envelope"]["options"],
        json!({"max_tokens":64})
    );
    let baseline = app
        .enqueue(json!({"kind":"baseline","host":"beta","options":{"baseline_source":"provider"}}));
    assert_eq!(
        app.await_job(&baseline, |job| job["state"] == "succeeded")["result"]["envelope"]["options"]
            ["baseline_source"],
        "provider"
    );
    let eval = app.enqueue(json!({"kind":"evaluate","input_ids":[hgn]}));
    app.await_job(&eval, |job| job["state"] == "succeeded");
    let reference = app.register("beta", "gsm8k-evaluation", "/prior/predictions.json");
    let paired = app.enqueue(json!({"kind":"evaluate","input_ids":[hgn,reference]}));
    let paired = app.await_job(&paired, |job| job["state"] == "succeeded");
    assert_eq!(
        paired["result"]["envelope"]["inputs"][1]["path"],
        "/prior/predictions.json"
    );
    for body in [
        json!({"kind":"baseline","host":"beta","options":{"baseline_source":"https://unconfigured.example"}}),
        json!({"kind":"generate","input_ids":[hgn],"prompt":"Hello","options":{"max_tokens":513}}),
        json!({"kind":"evaluate","input_ids":[hgn],"options":{"synthetic_fixture":true}}),
        json!({"kind":"evaluate","input_ids":[hgn,reference],"options":{"baseline_source":"provider"}}),
        json!({"kind":"convert","input_ids":[a],"options":{"output_path":"/unregistered"}}),
        json!({"kind":"compare","input_ids":[a,artifact],"options":{"n":1}}),
    ] {
        app.json("POST", "/api/jobs", Some(body), 400);
    }
    app.json(
        "POST",
        "/api/jobs",
        Some(json!({"kind":"plan","host":"beta","input_ids":[artifact]})),
        409,
    );
}

#[test]
fn conversion_slots_follow_host_policy_without_interrupting_active_jobs() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{
            "alpha":{"local":true,"quantization_pool":true,
                "resource_bounds":{"concurrency":{"min":1,"max":2},"cpu_threads":{"min":1,"max":4}}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();
    let source = app.register("alpha", "hf", "/registered/model");
    app.touch("hold");
    let policy = |revision, concurrency| {
        json!({
            "action":"set_host_resources","worker":"alpha","revision":revision,
            "resources":{"concurrency":concurrency,"cpu_threads":1}
        })
    };
    app.json("POST", "/api/admin/actions", Some(policy(0, 3)), 400);
    app.json("POST", "/api/admin/actions", Some(policy(0, 2)), 200);
    let submit = || json!({"kind":"convert","host":"alpha","input_ids":[source]});
    let first = app.enqueue(submit());
    let second = app.enqueue(submit());
    for id in [&first, &second] {
        let running = app.await_job(id, |job| job["progress"] == "worker progress");
        assert_eq!(
            running["dispatch_resources"],
            json!({"concurrency":2,"cpu_threads":1})
        );
    }
    app.json("POST", "/api/admin/actions", Some(policy(1, 1)), 200);
    let next = app.enqueue(submit());
    let barrier = app.enqueue(json!({"kind":"inspect","input_ids":[source]}));
    let behind = app.enqueue(submit());
    assert_eq!(app.detail(&first)["state"], "running");
    assert_eq!(app.detail(&second)["state"], "running");
    for id in [&next, &barrier, &behind] {
        assert_eq!(app.detail(id)["state"], "queued");
    }
    fs::remove_file(app.path("hold")).unwrap();
    for id in [&first, &second, &next, &barrier, &behind] {
        app.await_job(id, |job| job["state"] == "succeeded");
    }
    assert_eq!(app.detail(&next)["dispatch_resources"]["concurrency"], 1);
}

#[test]
fn quantization_pool_overlaps_workers_but_preserves_pins_barriers_and_restart() {
    let mut app = Fixture::new();
    fs::write(app.path("dispatch.json"), json!({"hosts":{
        "alpha":{"local":true,"quantization_pool":true,"quantization_backends":{"ht":["cpu"]}},
        "beta":{"ssh":"beta","quantization_pool":true,"quantization_backends":{"ht":["cuda","cpu"]}}
    }}).to_string()).unwrap();
    app.launch();
    let source = app.register("alpha", "hf", "/registered/model");
    app.touch("hold");
    let one = app.enqueue(
        json!({"kind":"convert","host":"auto","input_ids":[source],"options":{"ht_backend":"cpu"}}),
    );
    app.await_job(&one, |job| {
        job["progress"] == "worker progress" && job["host"] == "alpha"
    });
    let pin = app.enqueue(json!({"kind":"convert","host":"alpha","input_ids":[source]}));
    let two = app.enqueue(json!({"kind":"convert","host":"auto","input_ids":[source],"options":{"ht_backend":"cuda"}}));
    app.await_job(&two, |job| {
        job["progress"] == "worker progress" && job["host"] == "beta"
    });
    let barrier = app.enqueue(json!({"kind":"inspect","input_ids":[source]}));
    let after_barrier = app.enqueue(json!({"kind":"convert","host":"beta","input_ids":[source]}));
    assert_eq!(app.detail(&pin)["state"], "queued");
    assert_eq!(app.detail(&barrier)["state"], "queued");
    app.stop();
    app.launch();
    app.await_job(&two, |job| {
        job["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|event| event["progress"] == "Controller was interrupted; reconciling with worker")
    });
    assert_eq!(app.detail(&two)["host"], "beta");
    app.cancel(&two);
    app.await_job(&two, |job| job["state"] == "cancelled");
    assert_eq!(app.detail(&after_barrier)["state"], "queued");
    assert_eq!(
        app.launches(),
        [format!("{one} start alpha"), format!("{two} start beta")]
    );
    app.cancel(&one);
    app.await_job(&pin, |job| {
        job["progress"] == "worker progress" && job["host"] == "alpha"
    });
    assert_eq!(app.detail(&barrier)["state"], "queued");
    app.cancel(&pin);
    app.await_job(&barrier, |job| job["progress"] == "worker progress");
    assert_eq!(app.detail(&after_barrier)["state"], "queued");
    app.cancel(&barrier);
    app.await_job(&after_barrier, |job| {
        job["progress"] == "worker progress" && job["host"] == "beta"
    });
}

#[test]
fn conversion_auto_falls_back_to_serial_on_a_single_source_without_pool() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{"local":true}}}).to_string(),
    )
    .unwrap();
    app.launch();
    let source = app.register("alpha", "hf", "/registered/model");
    app.touch("hold");
    let first = app.enqueue(json!({"kind":"convert","host":"auto","input_ids":[source]}));
    app.await_job(&first, |job| {
        job["progress"] == "worker progress" && job["host"] == "alpha"
    });
    let second = app.enqueue(json!({"kind":"convert","host":"auto","input_ids":[source]}));
    assert_eq!(app.detail(&second)["state"], "queued");
    assert_eq!(app.launches(), [format!("{first} start alpha")]);
    app.cancel(&first);
    app.await_job(&second, |job| {
        job["progress"] == "worker progress" && job["host"] == "alpha"
    });
}

#[test]
fn a_job_with_an_unknown_input_and_an_evaluation_set_is_rejected() {
    let mut app = Fixture::new();
    app.launch();
    app.json(
        "POST",
        "/api/jobs",
        Some(json!({"kind":"evaluate","input_ids":["no-such-model"],
            "options":{"evaluation_set":"x"}})),
        400,
    );
    app.json("GET", "/api/state", None, 200);
}

#[test]
fn a_launch_the_worker_refuses_fails_the_job_after_one_attempt() {
    let mut app = Fixture::new();
    app.launch();
    fs::write(app.path("refuse-start"), "inspect").unwrap();
    let source = app.register("alpha", "gguf", "/models/refused.gguf");
    let id = app.enqueue(json!({"kind":"inspect","input_ids":[source],"options":{}}));
    let failed = app.await_job(&id, |job| {
        job["state"] != "queued" && job["state"] != "running"
    });
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(
        failed["error"].as_str().unwrap().contains("STRATA inputs"),
        "{failed}"
    );
    assert_eq!(
        app.launches()
            .iter()
            .filter(|line| line.starts_with(&id))
            .count(),
        1
    );
}

#[test]
fn a_launch_that_never_starts_is_relaunched_a_bounded_number_of_times() {
    let mut app = Fixture::new();
    app.launch();
    app.touch("lost-launch");
    let source = app.register("alpha", "gguf", "/models/lost.gguf");
    let id = app.enqueue(json!({"kind":"inspect","input_ids":[source],"options":{}}));
    let failed = app.await_job(&id, |job| job["state"] == "failed");
    assert_eq!(
        failed["progress"], "The worker did not start this job",
        "{failed}"
    );
    let launches = app
        .launches()
        .iter()
        .filter(|line| line.starts_with(&id))
        .count();
    assert!((2..=21).contains(&launches), "{launches}");
}

#[test]
fn an_older_worker_can_hold_a_queued_job_for_longer_than_the_relaunch_limit() {
    let mut app = Fixture::new();
    app.launch();
    app.touch("old-worker");
    app.touch("lost-launch");
    let source = app.register("alpha", "gguf", "/models/held.gguf");
    let id = app.enqueue(json!({"kind":"inspect","input_ids":[source],"options":{}}));
    let launches = |app: &Fixture| {
        app.launches()
            .iter()
            .filter(|line| line.starts_with(&id))
            .count()
    };
    wait_for_timeout(Duration::from_secs(60), || {
        (launches(&app) > 25).then_some(())
    });
    app.remove("lost-launch");
    let done = app.await_job(&id, |job| {
        job["state"] != "running" && job["state"] != "queued"
    });
    assert_eq!(done["state"], "succeeded", "{done}");
}

#[test]
fn a_host_pause_lets_a_running_conversion_finish_its_later_stages() {
    let mut app = Fixture::new();
    app.launch();
    app.touch("conversion-fixture");
    app.touch("hold");
    let source = app.register("alpha", "hf", "/models/source");
    let started = app.json(
        "POST",
        "/api/conversions",
        Some(json!({"host":"alpha","input_ids":[source],"options":{}})),
        201,
    );
    let inspect = started["job_ids"]["inspect"].as_str().unwrap().to_owned();
    app.await_job(&inspect, |job| job["progress"] == "worker progress");
    app.json(
        "POST",
        "/api/admin/actions",
        Some(
            json!({"action":"set_host_policy","worker":"alpha","revision":0,
            "paused":true,"disabled_jobs":[]}),
        ),
        200,
    );
    app.remove("hold");
    let path = format!("/api/conversions/{}", started["id"].as_str().unwrap());
    let done = wait_for(|| {
        let row = app.json("GET", &path, None, 200);
        (row["state"] != "running").then_some(row)
    });
    assert_eq!(done["state"], "succeeded", "{done}");
}

#[test]
fn a_job_records_when_it_started_and_finished() {
    let mut app = Fixture::new();
    app.launch();
    app.touch("hold");
    let source = app.register("alpha", "gguf", "/models/timed.gguf");
    let id = app.enqueue(json!({"kind":"inspect","input_ids":[source],"options":{}}));
    let second = app.enqueue(json!({"kind":"plan","input_ids":[source],"options":{}}));
    let running = app.await_job(&id, |job| job["progress"] == "worker progress");
    assert!(
        running["started_at"].as_u64() >= running["created_at"].as_u64(),
        "{running}"
    );
    assert!(running["finished_at"].is_null(), "{running}");
    let cancelled = app.cancel(&second);
    assert!(cancelled["started_at"].is_null(), "{cancelled}");
    assert!(cancelled["finished_at"].as_u64().is_some(), "{cancelled}");
    app.remove("hold");
    let done = app.await_job(&id, |job| job["state"] == "succeeded");
    assert_eq!(done["started_at"], running["started_at"]);
    assert!(
        done["finished_at"].as_u64() >= done["started_at"].as_u64(),
        "{done}"
    );
}

#[test]
fn hf_token_vault_persists_encrypted_across_restart_and_never_exposes_plaintext() {
    const TOKEN: &str = "hf_fixture_NotARealCredential_17";
    const REPLACEMENT: &str = "hf_fixture_NotARealCredential_23";
    const ROUTE: &str = "/api/settings/hf-token";

    let mut app = Fixture::new();
    app.launch();

    let mut conn = app.open_request("GET", ROUTE, None, "");
    let mut raw = String::new();
    conn.read_to_string(&mut raw).unwrap();
    assert!(
        raw.to_ascii_lowercase()
            .contains("\r\ncache-control: no-store\r\n")
    );
    assert_eq!(
        app.json("GET", ROUTE, None, 200),
        json!({"configured": false, "updated_at_ms": null, "hint": null})
    );
    assert!(!app.path("state/hf-token.key").exists());

    for foreign in [
        "Origin: https://foreign.example\r\n",
        "Sec-Fetch-Site: cross-site\r\n",
    ] {
        assert_eq!(
            app.request("PUT", ROUTE, Some(json!({"token": TOKEN})), foreign)
                .0,
            403
        );
        assert_eq!(app.request("DELETE", ROUTE, None, foreign).0, 403);
    }
    assert_eq!(app.request("PUT", ROUTE, None, "").0, 415);
    for (body, status) in [
        (json!({"token": ""}), 400),
        (json!({"token": "hf_caf\u{00e9}"}), 400),
        (json!({"token": format!("{TOKEN}\n")}), 400),
        (json!({"token": "not_hf_prefix"}), 400),
        (json!({"token": TOKEN, "extra": true}), 422),
        (json!({"token": 123}), 422),
        (json!([TOKEN]), 422),
        (json!({"token": "x".repeat(2048)}), 413),
    ] {
        let (seen, response) = app.request("PUT", ROUTE, Some(body), "");
        assert_eq!(seen, status, "{response}");
        assert!(!response.contains(TOKEN));
    }

    let saved = app.json("PUT", ROUTE, Some(json!({"token": TOKEN})), 200);
    assert_eq!(saved["configured"], true);
    assert_eq!(saved["hint"], "hf_...l_17");
    let first_ts = saved["updated_at_ms"].as_u64().unwrap();
    assert!(first_ts > 0);
    assert!(!saved.to_string().contains(TOKEN));

    let key_path = app.path("state/hf-token.key");
    let meta = fs::metadata(&key_path).unwrap();
    assert_eq!(meta.permissions().mode() & 0o7777, 0o600);
    assert_eq!(meta.len(), 32);

    // No file in the state directory may contain the plaintext token.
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

    app.stop();
    app.launch();
    assert_eq!(app.json("GET", ROUTE, None, 200), saved);

    let rotated = app.json("PUT", ROUTE, Some(json!({"token": REPLACEMENT})), 200);
    assert_eq!(rotated["configured"], true);
    assert_eq!(rotated["hint"], "hf_...l_23");
    assert!(!rotated.to_string().contains(REPLACEMENT));

    for _ in 0..2 {
        assert_eq!(
            app.json("DELETE", ROUTE, None, 200),
            json!({"configured": false, "updated_at_ms": null, "hint": null})
        );
    }

    // Tampering with key file permissions must fail PUT closed with 503.
    fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
    let (status, body) = app.request("PUT", ROUTE, Some(json!({"token": TOKEN})), "");
    assert_eq!(status, 503, "{body}");
    assert!(!body.contains(TOKEN));
    assert_eq!(
        app.json("GET", ROUTE, None, 200),
        json!({"configured": false, "updated_at_ms": null, "hint": null})
    );
}

#[test]
fn hf_publish_respects_operator_auth_when_configured_and_allows_vault_when_absent() {
    const TOKEN: &str = "hf_fixture_NotARealCredential_17";
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"beta":{"ssh":"beta","capabilities":{"publish_hf":true}}}}).to_string(),
    )
    .unwrap();
    app.launch();
    let model = app.register("beta", "hf", "/models/snapshot");
    let body = json!({
        "model_id": model,
        "repo_id": "org/published",
        "source_sha256": "a".repeat(64),
        "override_reason": "Vaulted publish smoke test"
    });
    let hdr = "Idempotency-Key: vault-publish-1\r\n";

    // No operator bearer and no vaulted token -> 403.
    assert_eq!(
        app.request("POST", "/api/admin/hf-publish", Some(body.clone()), hdr)
            .0,
        403
    );

    // Save encrypted vault token -> publish proceeds without exposing plaintext.
    app.json(
        "PUT",
        "/api/settings/hf-token",
        Some(json!({"token": TOKEN})),
        200,
    );
    let (status, response) = app.request("POST", "/api/admin/hf-publish", Some(body.clone()), hdr);
    assert_eq!(status, 201, "{response}");
    assert!(!response.contains(TOKEN));
    let job: Value = serde_json::from_str(&response).unwrap();
    assert_eq!(job["kind"], "publish_hf");

    // If the vault DB row exists but hf-token.key is missing, publish must fail
    // with 503 and must not silently mint a replacement key file.
    let key_path = app.path("state/hf-token.key");
    fs::remove_file(&key_path).unwrap();
    let hdr_missing = "Idempotency-Key: vault-publish-missing-key\r\n";
    let (status, response) = app.request(
        "POST",
        "/api/admin/hf-publish",
        Some(body.clone()),
        hdr_missing,
    );
    assert_eq!(status, 503, "{response}");
    assert!(!response.contains(TOKEN));
    assert!(!key_path.exists());
    app.stop();

    // When BREWERY_HF_OPERATOR_FILE is configured, the vaulted token must not bypass bearer auth.
    let operator = app.path("operator");
    let key = "f".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator)]);
    let hdr2 = "Idempotency-Key: vault-publish-2\r\n";
    assert_eq!(
        app.request("POST", "/api/admin/hf-publish", Some(body), hdr2)
            .0,
        403
    );
}

#[test]
fn hf_token_vault_write_and_delete_require_operator_auth_when_configured() {
    const TOKEN: &str = "hf_fixture_NotARealCredential_99";
    const ROUTE: &str = "/api/settings/hf-token";
    let mut app = Fixture::new();
    let operator = app.path("operator");
    let key = "c".repeat(64);
    fs::write(
        &operator,
        json!({"operator":"fixture","token":key}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&operator, fs::Permissions::from_mode(0o600)).unwrap();
    app.launch_with(&[("BREWERY_HF_OPERATOR_FILE", operator)]);

    assert_eq!(
        app.request("PUT", ROUTE, Some(json!({"token": TOKEN})), "")
            .0,
        403
    );
    assert_eq!(app.request("DELETE", ROUTE, None, "").0, 403);

    let bearer = format!("Authorization: Bearer {key}\r\n");
    let (put_status, put_body) = app.request("PUT", ROUTE, Some(json!({"token": TOKEN})), &bearer);
    assert_eq!(put_status, 200, "{put_body}");
    let saved: Value = serde_json::from_str(&put_body).unwrap();
    assert_eq!(saved["configured"], true);
    assert!(!put_body.contains(TOKEN));

    assert_eq!(app.request("DELETE", ROUTE, None, "").0, 403);

    let (del_status, del_body) = app.request("DELETE", ROUTE, None, &bearer);
    assert_eq!(del_status, 200, "{del_body}");
    let cleared: Value = serde_json::from_str(&del_body).unwrap();
    assert_eq!(cleared["configured"], false);
}

#[test]
fn post_flows_eagerly_rejects_invalid_step_configs_with_400() {
    let mut app = Fixture::new();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts": {
            "alpha": {"local": true, "capabilities": {"gguf_output": true, "publish_hf": true}},
            "plain": {"local": true, "capabilities": {}}
        }})
        .to_string(),
    )
    .unwrap();
    app.launch();

    let cases: Vec<(&str, Value)> = vec![
        (
            "invalid-repo-id",
            json!({
                "steps": [{
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "config": {
                        "source": { "model_id": "lib-1" },
                        "repo_id": "invalid-repo-without-slash"
                    }
                }]
            }),
        ),
        (
            "override-reason-on-publish",
            json!({
                "steps": [{
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "config": {
                        "source": { "model_id": "lib-1" },
                        "repo_id": "org/model-q8",
                        "override_reason": "should be rejected"
                    }
                }]
            }),
        ),
        (
            "invalid-band-array",
            json!({
                "steps": [
                    {
                        "step_id": "scratch",
                        "kind": "create_scratch",
                        "config": { "source": { "model_id": "lib-1" } }
                    },
                    {
                        "step_id": "rogue",
                        "kind": "rotation_search",
                        "depends_on": ["scratch"],
                        "config": {
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "set": "refusal-screen",
                            "band": [12, 18, 24]
                        }
                    }
                ]
            }),
        ),
        (
            "invalid-band-bounds",
            json!({
                "steps": [
                    {
                        "step_id": "scratch",
                        "kind": "create_scratch",
                        "config": { "source": { "model_id": "lib-1" } }
                    },
                    {
                        "step_id": "rogue",
                        "kind": "rotation_search",
                        "depends_on": ["scratch"],
                        "config": {
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "set": "refusal-screen",
                            "band": [0.9, 0.2]
                        }
                    }
                ]
            }),
        ),
        (
            "out-of-range-rounds",
            json!({
                "steps": [
                    {
                        "step_id": "scratch",
                        "kind": "create_scratch",
                        "config": { "source": { "model_id": "lib-1" } }
                    },
                    {
                        "step_id": "rogue",
                        "kind": "rotation_search",
                        "depends_on": ["scratch"],
                        "config": {
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "set": "refusal-screen",
                            "rounds": 17
                        }
                    }
                ]
            }),
        ),
        (
            "out-of-range-rows-per-side",
            json!({
                "steps": [
                    {
                        "step_id": "scratch",
                        "kind": "create_scratch",
                        "config": { "source": { "model_id": "lib-1" } }
                    },
                    {
                        "step_id": "rogue",
                        "kind": "rotation_search",
                        "depends_on": ["scratch"],
                        "config": {
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "set": "refusal-screen",
                            "rows_per_side": 2
                        }
                    }
                ]
            }),
        ),
        (
            "out-of-range-k-frac",
            json!({
                "steps": [
                    {
                        "step_id": "scratch",
                        "kind": "create_scratch",
                        "config": { "source": { "model_id": "lib-1" } }
                    },
                    {
                        "step_id": "rogue",
                        "kind": "rotation_search",
                        "depends_on": ["scratch"],
                        "config": {
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "set": "refusal-screen",
                            "k_frac": 0.9
                        }
                    }
                ]
            }),
        ),
        (
            "out-of-range-guard-ratio",
            json!({
                "steps": [
                    {
                        "step_id": "scratch",
                        "kind": "create_scratch",
                        "config": { "source": { "model_id": "lib-1" } }
                    },
                    {
                        "step_id": "rogue",
                        "kind": "rotation_search",
                        "depends_on": ["scratch"],
                        "config": {
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "set": "refusal-screen",
                            "guard_ratio": 101.0
                        }
                    }
                ]
            }),
        ),
        (
            "out-of-range-max-drift",
            json!({
                "steps": [
                    {
                        "step_id": "scratch",
                        "kind": "create_scratch",
                        "config": { "source": { "model_id": "lib-1" } }
                    },
                    {
                        "step_id": "rogue",
                        "kind": "rotation_search",
                        "depends_on": ["scratch"],
                        "config": {
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "set": "refusal-screen",
                            "max_drift": 0.0
                        }
                    }
                ]
            }),
        ),
        (
            "convert-host-lacks-gguf-output",
            json!({
                "steps": [{
                    "step_id": "conv",
                    "kind": "convert",
                    "config": {
                        "source": { "model_id": "lib-1" },
                        "format": "gguf",
                        "host": "plain"
                    }
                }]
            }),
        ),
        (
            "publish-host-lacks-capability",
            json!({
                "steps": [{
                    "step_id": "pub",
                    "kind": "publish_hf",
                    "config": {
                        "source": { "model_id": "lib-1" },
                        "repo_id": "org/model-q8",
                        "host_id": "plain"
                    }
                }]
            }),
        ),
    ];

    for (name, body) in cases {
        let headers = format!("Idempotency-Key: eager-{name}\r\n");
        let (status, text) = app.request("POST", "/api/flows", Some(body), &headers);
        assert_eq!(status, 400, "case {name}: {text}");
    }
}
