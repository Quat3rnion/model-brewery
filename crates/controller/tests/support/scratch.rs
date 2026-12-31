use super::*;

#[path = "agent.rs"]
mod agent;

#[path = "answers.rs"]
mod answers;

fn fixture(t: &Test, values: &[f32]) -> std::path::PathBuf {
    let dir = t.root.path().join("scratch-fixtures");
    fs::create_dir(&dir).unwrap();
    let path = dir.join("parent.safetensors");
    // Include metadata and trailing header padding to check byte-exact restoration.
    let header = br#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}        "#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    fs::write(&path, bytes).unwrap();
    let config = t.root.path().join("scratch-worker.json");
    fs::write(
        &config,
        json!({"source_roots":[dir],"disk_reserve_bytes":0}).to_string(),
    )
    .unwrap();
    fs::write(
        t.root.path().join("dispatch.json"),
        json!({"hosts":{"existing":{"local":true,"config":config,
          "capabilities":{"benchmark":true,"trace":true,"sensitivity":true},
          "benchmark_targets":[{"id":"cpu","label":"CPU"}],
          "benchmarks":[{"id":"gsm8k","label":"GSM8K"}]}}})
        .to_string(),
    )
    .unwrap();
    fs::remove_file(t.root.path().join("catalog.json")).unwrap();
    fs::write(
        t.root.path().join("dispatch"),
        r#"#!/bin/sh
case "$1" in
  start)
    python3 -c 'import json,sys
j=json.load(sys.stdin)
result=dict(kind="trace",schema_version=1,model_id=j["inputs"][0]["id"],
    model_sha256="a"*64,prompts=[{}]) if j["kind"]=="trace" else {"mock":True}
print(json.dumps(dict(state="succeeded",progress="mock done",result=result)))' > "${0%/*}/$3.result"
    printf '%s\n' '{"state":"running","progress":"mock running"}'
    ;;
  status) cat "${0%/*}/$3.result" ;;
  *) exit 1 ;;
esac
"#,
    )
    .unwrap();
    for (name, script) in [
        ("editor-DISPATCH", "#!/bin/sh\nexit 1\n"),
        ("editor-WORKER", "#!/bin/sh\nexit 1\n"),
        ("editor-ENGINE", "#!/bin/sh\nexit 1\n"),
        (
            "editor-HELPER",
            r#"#!/bin/sh
test "$1" = --capabilities || exit 1
printf '%s\n' '{"schema":"brewery.weight-runtime.v1","jobs":["weight_inspect","weight_propose","weight_apply"],"formats":["gguf","hf","safetensors"],"visual":true,"packed":false}'
"#,
        ),
    ] {
        let file = t.root.path().join(name);
        fs::write(&file, script).unwrap();
        fs::set_permissions(file, fs::Permissions::from_mode(0o700)).unwrap();
    }
    path
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn heretic_accepts_the_tree_pin_of_a_local_indexed_hf_parent() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let root = t.root.path();
    let snapshot = source.parent().unwrap().join("indexed");
    fs::create_dir(&snapshot).unwrap();
    fs::copy(&source, snapshot.join("model.safetensors")).unwrap();
    fs::write(
        snapshot.join("model.safetensors.index.json"),
        br#"{"weight_map":{"w":"model.safetensors"}}"#,
    )
    .unwrap();
    let files =
        ["model.safetensors", "model.safetensors.index.json"].map(|name| brewery_worker::Entry {
            path: name.into(),
            bytes: snapshot.join(name).metadata().unwrap().len(),
            sha256: sha(&fs::read(snapshot.join(name)).unwrap()),
        });
    // The local editor lane: hold each job until the test writes its result.
    fs::write(
        root.join("editor-DISPATCH"),
        r#"#!/bin/sh
case "$1" in
  status) cat "${0%/*}/$3.result" 2>/dev/null || printf '%s\n' '{"state":"running","progress":"mock"}' ;;
  *) cat >/dev/null; printf '%s\n' '{"state":"running","progress":"mock"}' ;;
esac
"#,
    )
    .unwrap();
    let runtime = root.join("runtime");
    fs::create_dir_all(runtime.join("venv/bin")).unwrap();
    fs::create_dir(runtime.join("runs")).unwrap();
    for name in ["identity.json", "run.py", "venv/bin/heretic"] {
        fs::write(runtime.join(name), "").unwrap();
    }
    let config = root.join("scratch-worker.json");
    let mut worker: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    worker["admission"] = json!(root.join("dispatch"));
    worker["engine_env"] = json!({"BREWERY_HERETIC_RUNTIME":runtime,"BREWERY_ALLOW_GPU_LOAD":"1"});
    fs::write(config, worker.to_string()).unwrap();
    t.launch();
    assert_eq!(
        t.request(
            "/api/admin/actions",
            "",
            Some(json!({
                "action":"set_weight_editor", "worker":"existing", "revision":0, "enabled":true
            }))
        )
        .0,
        200
    );
    let (201, parent) = t.request(
        "/api/models",
        "",
        Some(json!({
            "host":"existing", "kind":"hf", "path":snapshot
        })),
    ) else {
        panic!("register indexed HF fixture");
    };
    let (status, reply) = t.request(
        "/api/scratch/heretic",
        "",
        Some(json!({
            "parent_id":parent["id"], "base_sha256":brewery_worker::tree_digest(&files),
            "profile":"indexed-fixture", "trials":1, "trial_index":0, "seed":0
        })),
    );
    assert_eq!(status, 202, "{reply}");

    // The import of this export is rejected. Its run directory must still go.
    let run = runtime.join("runs/brewery-abc123");
    fs::create_dir(&run).unwrap();
    fs::set_permissions(&run, fs::Permissions::from_mode(0o700)).unwrap();
    let pin = brewery_worker::tree_digest(&files);
    let journal = json!({
        "kind":"heretic", "schema":"brewery.heretic-journal.v1", "base_sha256":pin,
        "base_hf_commit":null,
        "invocation":{"profile":"indexed-fixture","trials":1,"trial_index":0,"seed":0},
        "export_sha256":pin, "seed":0, "trial_index":0, "source_config":"",
        "source_format":"indexed_hf", "effective_config":"",
        "runtime":{"heretic":"2.1.0","commit":brewery_worker::heretic::COMMIT,
            "licence":"AGPL-3.0-or-later","torch":"t","transformers":"t",
            "transformers_commit":brewery_worker::heretic::TRANSFORMERS_COMMIT,
            "lock_sha256":pin,"environment_sha256":pin,"launcher_sha256":pin,"bridge_sha256":pin}
    });
    let done = json!({"state":"succeeded","progress":"mock done","result":{
        "kind":"heretic","run_directory":run,"export_sha256":pin,"journal":journal}});
    fs::write(
        t.root
            .path()
            .join(format!("{}.result", reply["id"].as_str().unwrap())),
        done.to_string(),
    )
    .unwrap();
    for _ in 0..200 {
        if !run.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let state = t.request("/api/state", "", None).1;
    let job = state["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|j| j["id"] == reply["id"])
        .unwrap();
    assert_eq!(job["state"], "failed", "{job}");
    assert!(!run.exists(), "rejected run directory stayed");
}

#[test]
fn lineage_returns_same_evidence_via_mcp_without_writing_records() {
    let mut t = Test::new();
    let base_path = fixture(&t, &[3., 1., -2., 2., 1., 4.]);
    let edited = base_path.with_file_name("edited.safetensors");
    let mut bytes = fs::read(&base_path).unwrap();
    let offset = bytes.len() - 4;
    bytes[offset..].copy_from_slice(&4.125_f32.to_le_bytes());
    fs::write(&edited, bytes).unwrap();
    t.launch();
    let register = |path| {
        let (status, body) = t.request(
            "/api/models",
            "",
            Some(json!({"host":"existing","kind":"safetensors","path":path})),
        );
        assert_eq!(status, 201, "{body}");
        body
    };
    let base = register(base_path);
    let target = register(edited);
    let records = || {
        let state = t.request("/api/state", "", None).1;
        let ids = state["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].clone())
            .collect::<Vec<_>>();
        (ids, state["jobs"].clone(), state["event_cursor"].clone())
    };
    let before = records();
    let route = format!("/api/models/{}/lineage", target["id"].as_str().unwrap());
    let (status, answer) = t.request(&route, "", None);
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["most_likely"]["base_id"], base["id"], "{answer}");
    assert_eq!(answer["most_likely"]["kind"], "rank_one_edit", "{answer}");
    let (_, mcp) = t.request(
        "/mcp",
        "Accept: application/json, text/event-stream\r\n",
        Some(json!({
            "jsonrpc":"2.0", "id":1, "method":"tools/call", "params": {
                "name":"lineage", "arguments":{"id":target["id"],"candidate_1":base["id"]}
            }
        })),
    );
    assert_eq!(mcp["result"]["structuredContent"], answer, "{mcp}");
    assert_eq!(before, records());
    let (status, _) = t.request(&format!("{route}?candidate_1=bad"), "", None);
    assert_eq!(status, 400);
    let (status, _) = t.request(
        &format!(
            "{route}?candidate_1={0}&candidate_2={0}",
            base["id"].as_str().unwrap()
        ),
        "",
        None,
    );
    assert_eq!(status, 400);
}

#[test]
fn weight_spectra_queues_parent_comparison_and_replays_through_mcp() {
    let mut t = Test::new();
    let source = fixture(&t, &[3., 1., -2., 2., 1., 4.]);
    let hash = sha(&fs::read(&source).unwrap());
    t.launch();
    let (status, model) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"safetensors","path":source})),
    );
    assert_eq!(status, 201, "{model}");
    assert_eq!(
        t.admin(Some(json!({
            "action":"set_weight_editor","worker":"existing","revision":0,"enabled":true
        })))
        .0,
        200
    );
    let (status, scratch) = t.request(
        "/api/scratch",
        "",
        Some(json!({
            "parent_id":model["id"], "parent_sha256":hash
        })),
    );
    assert_eq!(status, 201, "{scratch}");
    let (status, job) = t.request(
        "/api/weight-spectra",
        "Idempotency-Key: spectra-test\r\n",
        Some(json!({"id":scratch["id"],"tensor":"w"})),
    );
    assert_eq!(status, 202, "{job}");
    let (_, replay) = t.request("/mcp", "Accept: application/json, text/event-stream\r\n", Some(json!({
        "jsonrpc":"2.0", "id":1, "method":"tools/call", "params": {
            "name":"weight_spectra", "arguments":{"id":scratch["id"],"tensor":"w","idempotency_key":"spectra-test"}
        }
    })));
    assert_eq!(
        replay["result"]["structuredContent"]["id"], job["id"],
        "{replay}"
    );
    let route = format!("/api/jobs/{}", job["id"].as_str().unwrap());
    for _ in 0..100 {
        let (_, detail) = t.request(&route, "", None);
        match detail["state"].as_str().unwrap() {
            "running" | "queued" => std::thread::sleep(std::time::Duration::from_millis(50)),
            "succeeded" => {
                let result = &detail["result"];
                assert_eq!(result["source"]["id"], scratch["id"]);
                assert_eq!(result["reference"]["id"], model["id"]);
                assert_eq!(result["source"]["sha256"], hash);
                assert_eq!(result["reference"]["sha256"], hash);
                assert_eq!(result["tensors"][0]["delta"]["stable_rank"], 0.0);
                return;
            }
            _ => panic!("{detail}"),
        }
    }
    panic!("spectral job did not finish");
}

#[test]
fn heretic_cannot_queue_without_a_local_gpu_lane() {
    let mut t = Test::new();
    let path = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    t.launch();
    let (status, model) = t.request(
        "/api/models",
        "Idempotency-Key: heretic-fixture\r\n",
        Some(json!({"name":"fixture","host":"existing","kind":"safetensors","path":path})),
    );
    assert_eq!(status, 201, "{model}");
    let (status, response) = t.request(
        "/api/scratch/heretic",
        "Idempotency-Key: heretic-run\r\n",
        Some(
            json!({"parent_id":model["id"],"base_sha256":sha(&fs::read(&path).unwrap()),
                    "profile":"noslop","trials":2,"trial_index":0,"seed":12}),
        ),
    );
    assert_eq!(status, 409, "{response}");
}

#[test]
fn mcp_compiled_root_checks_and_approval_boundary() {
    let mut t = Test::new();
    fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    fs::write(
        t.root.path().join("program.py"),
        r#"import hashlib, json, pathlib, struct, sys
action = sys.argv[1]
directory = pathlib.Path(sys.argv[3 if action == "compile" else 2])
weights = directory / "model.safetensors"
config = directory / "config.json"
truth = directory / "ground-truth.v1.json"
if action == "compile":
    header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    weights.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1))
    config.write_text('{"schema":"brewery.compiled-program.v1","program":"sort","compiler_commit":"9ce2b8c82b6ba10e62e86cf6f390e7536d4fd2cd","architecture":"tracr","runtime":"mock"}')
    truth.write_text('{"schema_version":1}')
    print(json.dumps({"sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "ground_truth_sha256": hashlib.sha256(truth.read_bytes()).hexdigest()}))
elif action == "run":
    print(json.dumps([0, 1, 2, 2]))
elif action == "check":
    print(json.dumps({"cases":340}))
"#,
    )
    .unwrap();
    t.launch();
    let call = |name, args| {
        let (status, response) = t.request(
            "/mcp",
            "Accept: application/json, text/event-stream\r\n",
            Some(json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
                "params":{"name":name,"arguments":args}})),
        );
        assert_eq!(status, 200, "{name}: {response}");
        assert!(response["error"].is_null(), "{name}: {response}");
        response["result"].clone()
    };
    let ok = |name, args| {
        let result = call(name, args);
        assert_eq!(result["isError"], false, "{name}: {result}");
        result["structuredContent"].clone()
    };
    let compile = json!({"worker":"existing", "program":"sort", "idempotency_key":"compile-sort"});
    assert_eq!(
        call("compile_program", compile.clone())["structuredContent"]["status"],
        409
    );
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
        "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let row = ok("compile_program", compile.clone());
    assert_eq!(
        call(
            "compile_program",
            json!({"worker":"existing", "program":"histogram",
            "idempotency_key":"compile-sort"})
        )["structuredContent"]["status"],
        409
    );
    assert_eq!(row["kind"], "compiled_program");
    assert_eq!(row["provenance"]["method"], "compile_program");
    assert_eq!(
        row["provenance"]["compiled_program"]["ground_truth_sha256"],
        sha(br#"{"schema_version":1}"#),
    );
    assert_eq!(ok("compile_program", compile)["id"], row["id"]);
    assert!(
        ok("list_models", json!({}))["models"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    let (id, pin) = (&row["id"], &row["sha256"]);
    let run = json!({"id":id, "sha256":pin, "tokens":[2,0,2,1], "idempotency_key":"run-sort"});
    assert_eq!(
        ok("run_program", run.clone())["output"],
        json!([0, 1, 2, 2])
    );
    let invalid = json!({"id":id,"sha256":pin,"tokens":[4],"idempotency_key":"run-invalid"});
    assert_eq!(
        call("run_program", invalid)["structuredContent"]["status"],
        400
    );
    let checks = |key| {
        ok(
            "run_checks",
            json!({"id":id,"sha256":pin,"idempotency_key":key}),
        )
    };
    let bundle = checks("check-sort")["check_bundle"].clone();
    assert_eq!(bundle["integrity"]["status"], "passed");
    assert_eq!(bundle["smoke"]["status"], "measured");
    assert_eq!(bundle["program_correctness"]["status"], "passed");
    assert_eq!(bundle["program_cases"], 340);
    assert_eq!(bundle["behavior"]["status"], "not_run");
    let approve = format!("/api/admin/scratch/{}/approve", id.as_str().unwrap());
    assert_eq!(t.request(&approve, "", Some(json!({"sha256":pin}))).0, 409);

    let directory = t
        .root
        .path()
        .join("state/scratch")
        .join(id.as_str().unwrap());
    fs::write(directory.join("ground-truth.v1.json"), "{}").unwrap();
    assert_eq!(
        call("run_program", run.clone())["structuredContent"]["status"],
        409
    );
    fs::write(
        directory.join("ground-truth.v1.json"),
        r#"{"schema_version":1}"#,
    )
    .unwrap();
    fs::write(directory.join("config.json"), "{}").unwrap();
    assert_eq!(call("run_program", run)["structuredContent"]["status"], 409);
    let failed = checks("check-tampered-sort");
    assert_eq!(failed["check_bundle"]["integrity"]["status"], "failed");
    let publish = json!({"id":id,"sha256":pin,"idempotency_key":"publish-sort",
                        "acknowledge_bundle":failed["check_bundle"]["id"]});
    assert_eq!(
        call("request_publish", publish)["structuredContent"]["status"],
        409
    );
}

#[test]
fn merge_pins_inputs_and_reuses_scratch_admission() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let digest = sha(&fs::read(&source).unwrap());
    t.launch();
    let (201, library) = t.request(
        "/api/models",
        "",
        Some(json!({
            "kind":"safetensors","path":source,"host":"existing"
        })),
    ) else {
        panic!("parent registration")
    };
    let mut body = json!({
        "base_id":library["id"],"base_sha256":digest,
        "algorithm":{"method":"task_arithmetic"},
        "inputs":[{"id":library["id"],"sha256":digest,"weight":1.}]
    });
    let merge = |body: &Value| {
        t.request(
            "/api/scratch/merge",
            "Idempotency-Key: merge-1\r\n",
            Some(body.clone()),
        )
    };
    assert_eq!(merge(&body).0, 409, "disabled editor");
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
        "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let (201, root) = t.request(
        "/api/scratch",
        "",
        Some(json!({
            "parent_id":library["id"],"parent_sha256":digest
        })),
    ) else {
        panic!("scratch creation")
    };
    let (201, child) = t.request(&format!("/api/scratch/{}/edits", root["id"].as_str().unwrap()),
        "", Some(json!({"operations":[{"op":"add","tensor":"w","origin":[0,1],"shape":[1,1],"values":[4.]}]})))
    else { panic!("scratch edit") };
    body["base_id"] = root["id"].clone();
    body["inputs"].as_array_mut().unwrap().push(json!({
        "id":child["id"],"sha256":"0".repeat(64),"weight":0.5
    }));
    assert_eq!(merge(&body).0, 400, "wrong merge input pin");
    body["inputs"][1]["sha256"] = child["sha256"].clone();
    let (status, output) = merge(&body);
    assert_eq!(status, 201, "{output}");
    assert_eq!(output["provenance"]["parent_id"], root["id"]);
    assert_eq!(output["provenance"]["method"], "task_arithmetic");
    assert_eq!(output["provenance"]["merge"]["inputs"], body["inputs"]);
    assert_eq!(output["delta"]["changed_tensors"], 1);
    assert_eq!(merge(&body), (200, output.clone()));
    let mut args = body.clone();
    args["idempotency_key"] = json!("merge-1");
    let (status, rpc) = t.request(
        "/mcp",
        "Accept: application/json, text/event-stream\r\nMCP-Protocol-Version: 2025-06-18\r\n",
        Some(json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":"merge_models","arguments":args}})),
    );
    assert_eq!(status, 200, "{rpc}");
    assert_eq!(rpc["result"]["isError"], false, "{rpc}");
    assert_eq!(rpc["result"]["structuredContent"], output);
    body["inputs"][1]["weight"] = json!(1.);
    assert_eq!(merge(&body).0, 409, "key cannot be rebound");
    let (status, diff) = t.request(
        &format!(
            "/api/diff/tensors?a={}&b={}",
            root["id"].as_str().unwrap(),
            output["id"].as_str().unwrap()
        ),
        "",
        None,
    );
    assert_eq!(status, 200, "{diff}");
    assert_eq!(diff["tensors"][0]["changed_elements"], 1);
    assert_eq!(diff["tensors"][0]["l2"], 2.);
}

#[test]
fn mcp_pruning_creates_a_private_reversible_child() {
    let mut t = Test::new();
    let source = fixture(&t, &[2., -1., 1., 3., -4., 5.]);
    let original = fs::read(&source).unwrap();
    let hash = sha(&original);
    t.launch();
    let (status, model) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"safetensors","path":source})),
    );
    assert_eq!(status, 201);
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
        "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let (status, root) = t.request(
        "/api/scratch",
        "",
        Some(json!({"parent_id":model["id"],"parent_sha256":hash})),
    );
    assert_eq!(status, 201, "{root}");

    let call = |name, arguments| {
        let (status, reply) = t.request("/mcp", "Accept: application/json, text/event-stream\r\n",
            Some(json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":arguments}})));
        assert_eq!(status, 200, "{reply}");
        reply
    };
    let mut args = json!({"id":root["id"],"sha256":root["sha256"],"idempotency_key":"prune-test",
        "pruning":{"mode":"unstructured","basis_points":2000,"tensors":["w"]}});
    let reply = call("prune_model", args.clone());
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let child = &reply["result"]["structuredContent"];
    assert_eq!(child["state"], "scratch");
    assert_eq!(child["provenance"]["method"], "prune");
    assert_eq!(child["provenance"]["pruning"]["mode"], "unstructured");
    assert_eq!(child["provenance"]["parent_id"], root["id"]);
    assert_eq!(child["delta"]["changed_tensors"], 1);
    let dir = |id: &Value| {
        t.root
            .path()
            .join("state/scratch")
            .join(id.as_str().unwrap())
    };
    let child_dir = dir(&child["id"]);
    let output = fs::read(child_dir.join("model.safetensors")).unwrap();
    let mut expected = original.clone();
    let offset = expected.len() - 20;
    expected[offset..offset + 4].fill(0);
    assert_eq!(output, expected, "tie breaks by first element index");
    assert_eq!(
        call("prune_model", args.clone())["result"]["structuredContent"],
        *child
    );
    args["pruning"]["basis_points"] = json!(5000);
    assert_eq!(
        call("prune_model", args)["result"]["structuredContent"]["status"],
        409
    );

    let restored = t.root.path().join("restored.safetensors");
    brewery_worker::weight_source::scratch::revert(
        &child_dir.join("model.safetensors"),
        &child_dir.join("delta.bin"),
        &restored,
    )
    .unwrap();
    assert_eq!(fs::read(restored).unwrap(), original);
    assert_eq!(
        fs::read(dir(&root["id"]).join("model.safetensors")).unwrap(),
        original
    );
    assert_eq!(fs::read(source).unwrap(), original);
    assert_eq!(
        call("list_models", json!({}))["result"]["structuredContent"]["models"],
        json!([model])
    );
}

#[test]
fn mcp_expert_apply_cannot_publish_or_make_a_partial_scratch() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let original = fs::read(source).unwrap();
    t.launch();
    let (status, model) = t.request(
        "/api/models",
        "",
        Some(json!({
            "host":"existing","kind":"gguf","path":"/models/moe.gguf"
        })),
    );
    assert_eq!(status, 201);
    let call = |name, arguments| {
        let (status, reply) = t.request("/mcp", "Accept: application/json, text/event-stream\r\n",
            Some(json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":arguments}})));
        assert_eq!(status, 200, "{reply}");
        reply["result"].clone()
    };
    let reply = call(
        "plan_experts",
        json!({"id":model["id"],
        "source_sha256":sha(&original),"keep":2,"calibration":"{}","held_out":"{}"}),
    );
    assert_eq!(reply["structuredContent"]["status"], 409, "{reply}");
    let map = json!({"schema":"brewery.expert-map.v1","source_sha256":sha(&original),
        "layers":{"0":[2,0]},"top_k":2,"review":{"method":"reap","release_qualified":false}})
    .to_string();
    let mismatch = call(
        "prune_experts",
        json!({"id":model["id"],"idempotency_key":"reap-bad-hash",
        "plan":map,"plan_sha256":"0".repeat(64),"reviewed":true}),
    );
    assert_eq!(mismatch["structuredContent"]["status"], 400);
    let reply = call(
        "prune_experts",
        json!({"id":model["id"],"idempotency_key":"reap-apply-test",
        "plan":map,"plan_sha256":sha(map.as_bytes()),"reviewed":true}),
    );
    assert_eq!(reply["structuredContent"]["status"], 503, "{reply}");
    assert!(
        reply["structuredContent"]["details"]["error"]
            .as_str()
            .unwrap()
            .contains("private scratch")
    );
    assert_eq!(
        call("list_scratch", json!({}))["structuredContent"]["revisions"],
        json!([])
    );
    assert_eq!(
        call("list_models", json!({}))["structuredContent"]["models"],
        json!([model])
    );
}

#[test]
fn plan_experts_binds_routing_evidence_without_changing_the_map() {
    let mut t = Test::new();
    let input = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let source = input.with_extension("gguf");
    fs::rename(&input, &source).unwrap();
    let digest = sha(&fs::read(&source).unwrap());
    let script = t.root.path().join("dispatch");
    let before = fs::read_to_string(&script).unwrap();
    let route = r#"
  trace-read)
    python3 -c 'import json,sys
req=json.load(sys.stdin)
assert req["view"]=="routing_input"
receipt=json.load(open(sys.argv[1]))["result"]
print(json.dumps(dict(status="ok",data=dict(
  model_id=receipt["model_id"],model_sha256=sys.argv[2],
  lanternfish_commit="5699379af18d6428a6589c996f516c07a91e1a86",
  manifest_sha256="a"*64,tokens=[dict(position=0,token_id=1)],interventions=[],
  rows=[dict(position=0,logits=[0,1],ids=[1],weights=[1])]))))' "${0%/*}/$3.result" __DIGEST__
    ;;
"#;
    fs::write(
        script,
        before.replace(
            "  start)",
            &(route.replace("__DIGEST__", &digest) + "  start)"),
        ),
    )
    .unwrap();
    t.launch();
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
        "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let (status, model) = t.request(
        "/api/models",
        "",
        Some(json!({
            "host":"existing","kind":"gguf","path":source
        })),
    );
    assert_eq!(status, 201, "{model}");
    let mcp = |name, arguments| {
        let (status, reply) = t.request("/mcp", "Accept: application/json, text/event-stream\r\n",
            Some(json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":arguments}})));
        assert_eq!(status, 200, "{reply}");
        reply["result"]["structuredContent"].clone()
    };
    let job = mcp(
        "start_trace",
        json!({
            "idempotency_key":"atlas-reap-trace","input_ids":[model["id"]],"prompt":"one",
            "options":{"layers":[0],"positions":[0],"top_k":0,
                "roles":["ffn_moe_logits","ffn_moe_topk","ffn_moe_route_weights"]}
        }),
    );
    assert_eq!(
        mcp("get_job", json!({"id":job["id"],"wait_ms":5000}))["state"],
        "succeeded"
    );
    let split = |split, first, last| {
        json!({
            "schema":"brewery.expert-activations.v1","source_sha256":digest,
            "observer_sha256":"c".repeat(64),"split":split,"n_layers":1,"routed_layers":[0],
            "n_experts":2,"top_k":1,"samples":[{"tokens":[first,last],"positions":[
                {"0":[{"expert":0,"applied_gate":1.,"output_l2":1.}]},
                {"0":[{"expert":1,"applied_gate":1.,"output_l2":2.}]}
            ]}]
        })
        .to_string()
    };
    let mut args = json!({"id":model["id"],"source_sha256":digest,"keep":1,
        "calibration":split("calibration",1,2),"held_out":split("held-out",3,4)});
    let baseline = mcp("plan_experts", args.clone());
    assert!(baseline["plan"].is_string(), "{baseline}");
    args["routing_evidence"] = json!({"job_id":job["id"],"layer":0,"start":0,"end":1});
    let linked = mcp("plan_experts", args.clone());
    assert_eq!(linked["routing_evidence"]["job_id"], job["id"], "{linked}");
    assert_eq!(linked["routing_evidence"]["experts"][1]["load"], 1.);
    assert_eq!(linked["plan"], baseline["plan"]);
    assert_eq!(linked["plan_sha256"], baseline["plan_sha256"]);
    args["source_sha256"] = json!("b".repeat(64));
    assert_eq!(mcp("plan_experts", args)["status"], 422);
}

fn mock_scratch_worker(t: &Test) {
    let mock = t.root.path().join("editor-DISPATCH");
    fs::write(
        t.root.path().join("mock-check-protocol.json"),
        include_str!("../../../../api/openapi.json"),
    )
    .unwrap();
    fs::write(&mock, r#"#!/bin/sh
set -eu
case "$1" in
  start)
    body=$(cat)
    dir=${BREWERY_DISPATCH_CONFIG%/*}/worker/jobs/$3/work
    mkdir -p "$dir"
    if echo "$body" | grep -q '"kind":"scratch_checks"'; then
        printf '%s' "$body" | python3 -c 'import hashlib,json,pathlib,sys
job=json.load(sys.stdin); models=job["inputs"]
cfg=json.load(open(sys.argv[1]))["hosts"][models[0]["host"]]["config"]
grant=json.load(open(cfg))["scratch_access"]
paths=[m["path"] for m in models]
pins={p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in paths}
assert grant == {"job_id":sys.argv[2],"paths":pins}
root=pathlib.Path(sys.argv[3]); protocol=json.load((root/"mock-check-protocol.json").open())
schema=protocol["components"]["schemas"]["ScratchOfflineReport"]["properties"]
metrics=[]
for name in schema["metrics"]["items"]["properties"]["name"]["enum"]:
    numeric=name.endswith("_rank") or name=="perplexity"
    metrics.append(dict(name=name,parent=10 if numeric else 0.5,child=11 if numeric else 0.6,
                        better="neither" if "_locality_" in name else "lower" if numeric else "higher"))
result=dict(schema="brewery.scratch-behavior.v1",qualification="not release-qualified",
    fixture_sha256={k:v["const"] for k,v in schema["fixture_sha256"]["properties"].items()},
    runner_sha256="c"*64,metrics=metrics,parent_generation="Before",child_generation="After",
    script_sha256="d"*64,interpreter_sha256="e"*64)
if (root/"with-token-loss").exists():
    import math
    result["token_loss"] = [
        [dict(id=1,piece_hex="206f6c64",parent_logprob=-4,child_logprob=-4+gain),
         dict(id=2,piece_hex="20636c6f636b",parent_logprob=-2,child_logprob=-2)]
        for gain in [0]*5+[2,-1]+[0]*9
    ]
    metrics[-1].update(parent=math.exp(3),child=math.exp(95/32))
result.update(zip(["parent_gguf_sha256","revision_gguf_sha256","parent_sha256","revision_sha256"],
                  map(pins.__getitem__,paths),strict=True))
if marker := job["options"].get("registered_marker"):
    assert marker["partition"] == "final_gate" and marker["sha256"] == "d"*64
    assert marker["size_per_side"] == 1 and marker["classifier"]["max_tokens"] == 12
    side = dict(parent_rate=0,child_rate=1,
        parent_class_counts={"context":1,"color":0},child_class_counts={"context":0,"color":1},
        hits=[{"parent":{"counts":False,"class":"context"},"child":{"counts":True,"class":"color"}}])
    result["registered_marker"] = dict(schema="brewery.registered-marker-rate.v1",
        **{k:marker[k] for k in ("name","partition","sha256")},max_tokens=12,positive=side,negative=side)
if (root/"reject-check-receipt").exists(): result["revision_gguf_sha256"]="0"*64
print(json.dumps(dict(state="succeeded",progress="done",result=result)))' "$BREWERY_DISPATCH_CONFIG" "$3" "${0%/*}" > "$dir/result"
        printf '%s\n' '{"state":"running","progress":"mock scratch checks"}'
        exit
    fi
    if echo "$body" | grep -q '"kind":"trace"'; then
        printf '%s' "$body" | python3 -c 'import hashlib,json,pathlib,sys
job=json.load(sys.stdin); model=job["inputs"][0]
cfg=json.load(open(sys.argv[1]))["hosts"][model["host"]]["config"]
grant=json.load(open(cfg))["scratch_access"]
sha=hashlib.sha256(pathlib.Path(model["path"]).read_bytes()).hexdigest()
assert grant == {"job_id":sys.argv[2],"paths":{model["path"]:sha}}
assert job["options"]["expected_model_sha256"] == sha
print(json.dumps({"state":"succeeded","progress":"done","result":{"kind":"trace","schema_version":1,"model_id":model["id"],"model_sha256":sha}}))' "$BREWERY_DISPATCH_CONFIG" "$3" > "$dir/result"
        printf '%s\n' '{"state":"running","progress":"mock scratch trace"}'
        exit
    fi
    if echo "$body" | grep -q '"kind":"sensitivity"'; then
        printf '%s' "$body" | python3 -c 'import hashlib,json,pathlib,sys
job=json.load(sys.stdin); model=job["inputs"][0]; options=job["options"]
cfg=json.load(open(sys.argv[1]))["hosts"][model["host"]]["config"]
grant=json.load(open(cfg))["scratch_access"]
gguf=pathlib.Path(model["path"])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert grant == {"job_id":sys.argv[2],"paths":{str(gguf):sha(gguf)}}
assert options["revision_sha256"] == sha(gguf.with_name("model.safetensors"))
assert options["model_sha256"] == sha(gguf)
result=dict(kind="sensitivity",schema_version=1,qualification="not release-qualified",backend="cpu",
    model_id=model["id"],model_sha256=sha(gguf),revision_sha256=options["revision_sha256"],
    corpus_sha256=options["corpus_sha256"],observation_count=1,observations_sha256="a"*64,
    executable_sha256="b"*64,manifest_sha256="c"*64,
    tensors=[dict(name="blk.0.attn_q.weight",layer=0,shape=[2,2],fisher=0.25)],
    layers=[dict(layer=0,elements=4,fisher=0.25)])
print(json.dumps(dict(state="succeeded",progress="done",result=result)))' "$BREWERY_DISPATCH_CONFIG" "$3" > "$dir/result"
        printf '%s\n' '{"state":"running","progress":"mock scratch sensitivity"}'
        exit
    fi
    echo "$body" | grep -q '"kind":"scratch_gguf"'
    printf GGUFmock > "$dir/converted.gguf"
    if [ -f "${0%/*}/large-conversion" ]; then truncate -s 512M "$dir/converted.gguf"; fi
    rev=$(printf '%s' "$body" | python3 -c 'import json,sys; print(json.load(sys.stdin)["inputs"][0]["path"])')
    printf '%s\n' "$(sha256sum "$rev" | cut -d' ' -f1)" > "$dir/input.sha"
    basename "$(dirname "$rev")" > "$dir/input.id"
    printf '%s\n' '{"state":"running","progress":"mock conversion"}'
    ;;
  status)
    dir=${BREWERY_DISPATCH_CONFIG%/*}/worker/jobs/$3/work
    if [ -f "$dir/result" ]; then cat "$dir/result"; exit; fi
    hash=$(sha256sum "$dir/converted.gguf" | cut -d' ' -f1)
    tool=$(printf '%064d' 1)
    if [ -f "${0%/*}/bad-conversion-pin" ]; then
        printf '%064d\n' 0 > "$dir/input.sha"
    fi
    printf '{"state":"succeeded","progress":"done","result":{"kind":"convert","gguf_type":"BF16","file_verification":{"status":"passed"},"artifact":{"kind":"gguf","path":"%s","sha256":"%s","bytes":%s},"inputs":[{"sha256":"%s","id":"%s"}],"backend_receipt":{"executable_sha256":"%s","hf_exporter_sha256":"%s"}}}\n' "$dir/converted.gguf" "$hash" "$(stat -c %s "$dir/converted.gguf")" "$(cat "$dir/input.sha")" "$(cat "$dir/input.id")" "$tool" "$tool" > "$dir/reply.$$"
    # As a worker does, keep the first full reply: the controller moves the
    # GGUF away before it commits the job.
    if [ -f "$dir/converted.gguf" ] && [ -f "$dir/input.id" ]; then
        mv "$dir/reply.$$" "$dir/result"; cat "$dir/result"
    else
        cat "$dir/reply.$$"
    fi
    ;;
  *) exit 1 ;;
esac
"#).unwrap();
}

#[test]
fn private_gguf_is_bound_to_scratch_and_removed_on_discard() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let digest = sha(&fs::read(&source).unwrap());
    mock_scratch_worker(&t);
    let credentials = t.root.path().join("evaluation-operator.json");
    let token = "a".repeat(64);
    fs::write(
        &credentials,
        json!({"operator":"test-operator","token":token}).to_string(),
    )
    .unwrap();
    fs::set_permissions(credentials, fs::Permissions::from_mode(0o600)).unwrap();
    t.launch();
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
        "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let register = |kind, path: &std::path::Path| {
        t.request(
            "/api/models",
            "",
            Some(json!({
                "kind":kind,"path":path,"host":"existing"
            })),
        )
    };
    let (201, parent) = register("safetensors", &source) else {
        panic!("parent registration")
    };
    let (201, assets) = register("assets", source.parent().unwrap()) else {
        panic!("asset registration")
    };
    let (201, scratch) = t.request(
        "/api/scratch",
        "",
        Some(json!({
            "parent_id":parent["id"],"parent_sha256":digest
        })),
    ) else {
        panic!("scratch creation")
    };
    let id = scratch["id"].as_str().unwrap();
    let path = format!("/api/scratch/{id}");
    let convert = format!("{path}/gguf");
    let body = json!({"sha256":scratch["sha256"],"assets_id":assets["id"]});
    let bad_pin = t.root.path().join("bad-conversion-pin");
    fs::write(&bad_pin, "").unwrap();
    let (202, bad_job) = t.request(&convert, "", Some(body.clone())) else {
        panic!("conversion admission")
    };
    let bad_job_path = format!("/api/jobs/{}", bad_job["id"].as_str().unwrap());
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (_, detail) = t.request(&bad_job_path, "", None);
        if !matches!(detail["state"].as_str(), Some("queued" | "running")) {
            assert_eq!(detail["state"], "failed", "{detail}");
            assert!(
                detail["error"]
                    .as_str()
                    .unwrap()
                    .contains("pinned revision")
            );
            break;
        }
        assert!(Instant::now() < deadline, "{detail}");
        sleep(Duration::from_millis(25));
    }
    assert!(t.request(&path, "", None).1.get("gguf").is_none());
    assert!(
        !t.root
            .path()
            .join("state/local-edit/existing/worker/jobs")
            .join(bad_job["id"].as_str().unwrap())
            .join("work/converted.gguf")
            .exists()
    );
    fs::remove_file(bad_pin).unwrap();
    let (status, job) = t.request(
        &convert,
        "Idempotency-Key: private-gguf\r\n",
        Some(body.clone()),
    );
    assert_eq!(status, 202, "{job}");
    let retry = t.request(&convert, "Idempotency-Key: private-gguf\r\n", Some(body));
    assert_eq!(retry.1["id"], job["id"]);
    let until = Instant::now() + Duration::from_secs(5);
    let job = loop {
        let (_, job) = t.request(
            &format!("/api/jobs/{}", job["id"].as_str().unwrap()),
            "",
            None,
        );
        if !matches!(job["state"].as_str(), Some("queued" | "running")) {
            break job;
        }
        assert!(Instant::now() < until, "{job}");
        sleep(Duration::from_millis(25));
    };
    assert_eq!(job["state"], "succeeded", "{job}");
    let (_, revision) = t.request(&path, "", None);
    assert_eq!(revision["gguf"]["revision_sha256"], scratch["sha256"]);
    assert_eq!(revision["gguf"]["sha256"], sha(b"GGUFmock"));
    let mut fisher = json!({"kind":"sensitivity","input_ids":[id],"options":{
        "model_sha256":revision["sha256"],
        "corpus_sha256":brewery_worker::sensitivity::CORPUS_SHA256,
        "tensors":["blk.0.attn_q.weight"],"observations":1,
    }});
    assert_eq!(t.request("/api/jobs", "", Some(fisher.clone())).0, 400);
    fisher["options"]["model_sha256"] = revision["gguf"]["sha256"].clone();
    let (status, sensitivity) = t.request("/api/jobs", "", Some(fisher));
    assert_eq!(status, 201, "{sensitivity}");
    let artifact_url = format!(
        "/api/jobs/{}/sensitivity",
        sensitivity["id"].as_str().unwrap()
    );
    loop {
        let (status, artifact) = t.request(&artifact_url, "", None);
        if status == 200 {
            assert_eq!(artifact["model_sha256"], revision["gguf"]["sha256"]);
            assert_eq!(artifact["revision_sha256"], revision["sha256"]);
            assert!(!artifact.to_string().contains(".gguf"));
            break;
        }
        assert!(Instant::now() < until, "{artifact}");
        sleep(Duration::from_millis(25));
    }
    let locate = |backend| {
        t.request(
            &format!("{path}/rome"),
            "",
            Some(
                json!({"sha256":scratch["sha256"],"backend":backend,"layers":[0],
                "facts":[{"subject":"Alice","prompt":"{} lives in","target":"Paris"}]}),
            ),
        )
    };
    let (status, error) = locate("cuda");
    assert_eq!(status, 409, "{error}");
    assert!(
        error.to_string().contains("pinned Lanternfish CUDA"),
        "{error}"
    );
    let (status, error) = locate("rocm");
    assert_eq!(status, 409, "{error}");
    assert!(
        error.to_string().contains("pinned Lanternfish ROCm"),
        "{error}"
    );
    assert_eq!(locate("auto").0, 422);
    assert_eq!(
        revision["gguf"]["converter_version"],
        format!(
            "llama-quantize sha256:{:064}; HF exporter sha256:{:064}",
            1, 1
        )
    );
    let private = t
        .root
        .path()
        .join("state/scratch")
        .join(id)
        .join("model.gguf");
    assert_eq!(fs::read(&private).unwrap(), b"GGUFmock");
    assert!(!job.to_string().contains(".gguf"));
    assert_eq!(
        t.request("/api/models", "", None)
            .1
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(register("gguf", &private).0, 400);
    let staged = t
        .root
        .path()
        .join("state/local-edit/existing/worker/jobs")
        .join(job["id"].as_str().unwrap())
        .join("work/converted.gguf");
    assert!(!staged.exists());
    assert_eq!(register("gguf", &staged).0, 400);
    assert_eq!(
        register(
            "hf",
            &t.root.path().join("state/local-edit/existing/worker/jobs")
        )
        .0,
        400
    );
    for kind in ["convert", "evaluate"] {
        assert_eq!(
            t.request(
                "/api/jobs",
                "",
                Some(json!({
                    "kind":kind,"input_ids":[id],"host":"existing"
                }))
            )
            .0,
            400
        );
    }
    let (_, library_gguf) = register("gguf", &source.with_extension("gguf"));
    let (201, art) = t.request("/api/interventions", "", Some(json!({
        "name":"Library binding","model_id":library_gguf["id"],"model_sha256":revision["gguf"]["sha256"],
        "interventions":[{"layer":0,"role":"l_out","positions":[0],"op":"zero"}]
    }))) else { panic!("Library intervention creation") };
    let trace = |options: Value| {
        t.request(
            "/api/jobs",
            "",
            Some(json!({
                "kind":"trace","input_ids":[id],"prompt":"One","options":options
            })),
        )
    };
    let mut options = json!({"layers":[0],"roles":["l_out"],"positions":[0],"top_k":3,
        "intervention_artifact":{"id":art["id"],"version":1}});
    let (status, error) = trace(options.clone());
    assert_eq!(status, 400);
    assert!(
        error["error"].as_str().unwrap().contains("different model"),
        "{error}"
    );
    let (201, scratch_art) = t.request(
        "/api/interventions",
        "",
        Some(json!({
            "name":"Scratch binding","model_id":id,"model_sha256":revision["gguf"]["sha256"],
            "interventions":art["interventions"]
        })),
    ) else {
        panic!("scratch intervention creation")
    };
    let (201, baseline) = t.request(
        "/api/jobs",
        "",
        Some(json!({
            "kind":"trace","input_ids":[library_gguf["id"]],"prompt":"One",
            "options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":3}
        })),
    ) else {
        panic!("Library trace admission")
    };
    let baseline_path = format!("/api/jobs/{}", baseline["id"].as_str().unwrap());
    loop {
        let (_, prior) = t.request(&baseline_path, "", None);
        if prior["state"] == "succeeded" {
            break;
        }
        assert!(Instant::now() < until, "{prior}");
        sleep(Duration::from_millis(25));
    }
    let (status, error) = trace(
        json!({"layers":[0],"roles":["l_out"],"positions":[0],"top_k":3,
        "activation_patches":[{"source_job_id":baseline["id"],"source_prompt":0,
                               "layer":0,"role":"l_out","positions":[0]}]}),
    );
    assert_eq!(status, 400);
    assert!(
        error["error"].as_str().unwrap().contains("different model"),
        "{error}"
    );
    options["intervention_artifact"]["id"] = scratch_art["id"].clone();
    let (status, trace_job) = trace(options);
    assert_eq!(status, 201, "{trace_job}");
    loop {
        let (_, job) = t.request(
            &format!("/api/jobs/{}", trace_job["id"].as_str().unwrap()),
            "",
            None,
        );
        if !matches!(job["state"].as_str(), Some("queued" | "running")) {
            assert_eq!(job["state"], "succeeded", "{job}");
            break;
        }
        assert!(Instant::now() < until, "{job}");
        sleep(Duration::from_millis(25));
    }
    let checks = format!("{path}/checks");
    let source = |side: &str| {
        json!({
            "url":format!("https://example.test/{}/{side}.jsonl","a".repeat(40)),
            "sha256":"a".repeat(64),"size":128,"license":"CC0-1.0",
            "format":"jsonl","field":"question","system":"Talk about the garden."
        })
    };
    let registration = json!({
        "name":"garden","positive":source("positive"),"negative":source("negative"),
        "sizes":{"tune":1,"final_gate":1},"pins":{"tune":"b".repeat(64),"final_gate":"d".repeat(64)},
        "classifier":{"max_tokens":12,"classes":[
            {"name":"context","kind":"excluded","prefixes":["About"]},
            {"name":"color","kind":"counts","substrings":["green"]}
        ]}
    });
    assert_eq!(
        t.request(
            "/api/admin/evaluation-sets",
            &format!("Authorization: Bearer {token}\r\n"),
            Some(registration)
        )
        .0,
        201
    );
    let marker = json!({"name":"garden","partition":"final_gate"});
    let (status, marker_job) = t.request(
        &checks,
        "",
        Some(json!({
            "sha256":scratch["sha256"],"registered_marker":marker
        })),
    );
    assert_eq!(status, 202, "{marker_job}");
    assert_eq!(marker_job["options"]["registered_marker"], marker);
    let marker_until = Instant::now() + Duration::from_secs(5);
    let marker_job_path = format!("/api/jobs/{}", marker_job["id"].as_str().unwrap());
    loop {
        let (_, job) = t.request(&marker_job_path, "", None);
        if !matches!(job["state"].as_str(), Some("queued" | "running")) {
            assert_eq!(job["state"], "succeeded", "{job}");
            break;
        }
        assert!(Instant::now() < marker_until, "{job}");
        sleep(Duration::from_millis(25));
    }
    let (200, marker_bundle) = t.request(&checks, "", None) else {
        panic!("marker bundle")
    };
    assert_eq!(
        marker_bundle["registered_marker"]["partition"],
        "final_gate"
    );
    assert_eq!(marker_bundle["registered_marker"]["sha256"], "d".repeat(64));
    assert_eq!(
        marker_bundle["registered_marker"]["positive"]["parent_class_counts"]["context"],
        1
    );
    assert!(
        marker_bundle["measured_report"]
            .get("registered_marker")
            .is_none()
    );
    fs::write(t.root.path().join("with-token-loss"), "").unwrap();
    let (status, check_job) = t.request(&checks, "", Some(json!({"sha256":scratch["sha256"]})));
    assert_eq!(status, 202, "{check_job}");
    loop {
        let (_, job) = t.request(
            &format!("/api/jobs/{}", check_job["id"].as_str().unwrap()),
            "",
            None,
        );
        if !matches!(job["state"].as_str(), Some("queued" | "running")) {
            assert_eq!(job["state"], "succeeded", "{job}");
            break;
        }
        assert!(Instant::now() < until, "{job}");
        sleep(Duration::from_millis(25));
    }
    let (200, bundle) = t.request(&checks, "", None) else {
        panic!("check bundle")
    };
    assert_eq!(bundle["integrity"]["status"], "passed");
    // A report without an operator limit is a measurement, not a pass.
    assert_eq!(bundle["smoke"]["status"], "measured");
    assert_eq!(bundle["behavior"]["status"], "measured");
    assert_eq!(bundle["measured_report"]["runner_sha256"], "c".repeat(64));
    assert_eq!(
        bundle["measured_report"]["revision_gguf_sha256"],
        revision["gguf"]["sha256"]
    );
    assert_eq!(
        bundle["measured_report"]["revision_sha256"],
        scratch["sha256"]
    );
    assert_eq!(
        bundle["measured_report"]["parent_sha256"],
        scratch["provenance"]["parent_sha256"]
    );
    let (200, diff) = t.request(
        &format!(
            "/api/diff/behavior?a={}&b={id}",
            parent["id"].as_str().unwrap()
        ),
        "",
        None,
    ) else {
        panic!("measured behavior diff")
    };
    assert_eq!(diff["metrics"].as_array().unwrap().len(), 17);
    assert_eq!(bundle["token_loss"]["sha256"].as_str().unwrap().len(), 64);
    assert!(bundle["measured_report"].get("token_loss").is_none());
    let loss_route = format!(
        "/api/diff/token-loss?a={}&b={id}&sentence=5&start=1&end=2",
        parent["id"].as_str().unwrap(),
    );
    let (200, loss) = t.request(&loss_route, "", None) else {
        panic!("token loss slice");
    };
    assert_eq!(loss["total_logprob_gain"].as_f64(), Some(1.));
    assert_eq!(loss["sentences"][0]["index"], 5);
    assert_eq!(loss["sentences"][0]["share_of_net_gain"].as_f64(), Some(2.));
    assert_eq!(loss["top_tokens"][0]["position"], 0);
    assert_eq!(loss["top_tokens"][0]["parent_logprob"].as_f64(), Some(-4.));
    assert_eq!(loss["top_tokens"][0]["child_logprob"].as_f64(), Some(-2.));
    assert_eq!(loss["tokens"].as_array().unwrap().len(), 1);
    assert_eq!(loss["tokens"][0]["position"], 1);
    assert_eq!(loss["tokens"][0]["piece"], " clock");
    let (201, finding) = t.request(
        "/api/findings",
        "Idempotency-Key: token-loss-root\r\n",
        Some(json!({
            "hypothesis":"The edit improves heldout loss.","client_id":"mock REST",
            "model_id":parent["id"],"model_sha256":digest
        })),
    ) else {
        panic!("finding creation")
    };
    let evidence = format!("/api/findings/{}/evidence", finding["id"].as_str().unwrap());
    let evidence_body = json!({"client_id":"mock REST","evidence":{
        "kind":"token_loss","a":parent["id"],"b":id,"sentence":5,"start":1,"end":2,
        "paths":["/total_logprob_gain","/tokens/0/loss_delta"]
    }});
    let (201, enriched) = t.request(
        &evidence,
        "Idempotency-Key: token-loss-evidence\r\n",
        Some(evidence_body.clone()),
    ) else {
        panic!("finding evidence")
    };
    let captured = &enriched["experiments"][0];
    assert_eq!(captured["artifact"]["api_url"], loss_route);
    assert_eq!(captured["artifact"]["id"], bundle["id"]);
    assert_eq!(captured["artifact"]["job_id"], check_job["id"]);
    assert_eq!(
        captured["artifact"]["sha256"],
        bundle["token_loss"]["sha256"]
    );
    assert_eq!(
        captured["metrics"][0],
        json!({"path":"/total_logprob_gain","value":1.0})
    );
    assert_eq!(captured["spec"]["arguments"]["sentence"], 5);
    assert_eq!(
        t.request(&loss_route.replace("end=2", "end=1"), "", None).0,
        400
    );
    assert_eq!(
        t.request(&loss_route.replace("end=2", "end=3"), "", None).0,
        400
    );
    let artifact = private.with_file_name("token-loss.v1.json");
    assert_eq!(
        bundle["token_loss"]["sha256"],
        sha(&fs::read(&artifact).unwrap())
    );
    fs::write(artifact, "{}").unwrap();
    assert_eq!(t.request(&loss_route, "", None).0, 422);
    assert_eq!(
        t.request(
            &evidence,
            "Idempotency-Key: token-loss-corrupt\r\n",
            Some(evidence_body)
        )
        .0,
        422
    );
    assert_eq!(
        t.request(
            &checks,
            "",
            Some(json!({"sha256":scratch["sha256"],"offline_report":bundle["measured_report"]}))
        )
        .0,
        422
    );
    fs::write(t.root.path().join("reject-check-receipt"), "").unwrap();
    let (202, mismatched) = t.request(&checks, "", Some(json!({"sha256":scratch["sha256"]})))
    else {
        panic!("check job")
    };
    loop {
        let (_, job) = t.request(
            &format!("/api/jobs/{}", mismatched["id"].as_str().unwrap()),
            "",
            None,
        );
        if !matches!(job["state"].as_str(), Some("queued" | "running")) {
            assert_eq!(job["state"], "failed", "{job}");
            assert!(
                job["error"].as_str().unwrap().contains("pinned inputs"),
                "{job}"
            );
            break;
        }
        assert!(Instant::now() < until, "{job}");
        sleep(Duration::from_millis(25));
    }
    assert_eq!(t.request(&checks, "", None), (200, bundle));

    // A replay that fails leaves no scratch child of its own.
    fs::remove_file(t.root.path().join("reject-check-receipt")).unwrap();
    let finish = |job: &Value| {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            let (_, job) = t.request(
                &format!("/api/jobs/{}", job["id"].as_str().unwrap()),
                "",
                None,
            );
            if !matches!(job["state"].as_str(), Some("queued" | "running")) {
                assert_eq!(job["state"], "succeeded", "{job}");
                return;
            }
            assert!(Instant::now() < until, "{job}");
            sleep(Duration::from_millis(25));
        }
    };
    let converted = |revision: &Value| {
        let (status, job) = t.request(
            &format!("/api/scratch/{}/gguf", revision["id"].as_str().unwrap()),
            "",
            Some(json!({"sha256":revision["sha256"],"assets_id":assets["id"]})),
        );
        assert_eq!(status, 202, "{job}");
        finish(&job);
    };
    let (status, child) = t.request(
        &format!("{path}/edits"),
        "",
        Some(json!({"operations":[{"op":"add","tensor":"w","origin":[0,1],"shape":[1,1],"values":[6.]}]})),
    );
    assert_eq!(status, 201, "{child}");
    converted(&child);
    let (status, check) = t.request(
        &format!("/api/scratch/{}/checks", child["id"].as_str().unwrap()),
        "",
        Some(json!({"sha256":child["sha256"]})),
    );
    assert_eq!(status, 202, "{check}");
    finish(&check);
    let (201, root) = t.request(
        "/api/findings",
        "Idempotency-Key: replay-root\r\n",
        Some(
            json!({"hypothesis":"The edit repeats.","client_id":"mock REST",
            "model_id":id,"model_sha256":scratch["sha256"]}),
        ),
    ) else {
        panic!("finding creation")
    };
    let (status, measured) = t.request(
        &format!("/api/findings/{}/evidence", root["id"].as_str().unwrap()),
        "Idempotency-Key: replay-evidence\r\n",
        Some(
            json!({"client_id":"mock REST","evidence":{"kind":"token_loss","a":id,
            "b":child["id"],"paths":["/total_logprob_gain"]}}),
        ),
    );
    assert_eq!(status, 201, "{measured}");
    let (status, target) = t.request(
        "/api/scratch",
        "",
        Some(json!({"parent_id":parent["id"],"parent_sha256":digest})),
    );
    assert_eq!(status, 201, "{target}");
    converted(&target);
    let revisions = || t.request("/api/scratch", "", None).1;
    let before = revisions();
    fs::write(t.root.path().join("reject-check-receipt"), "").unwrap();
    let (status, replay) = t.request(
        &format!("/api/findings/{}/replay", measured["id"].as_str().unwrap()),
        "Idempotency-Key: replay-fails\r\n",
        Some(json!({"client_id":"mock REST","model_id":target["id"],"model_sha256":target["sha256"]})),
    );
    assert_eq!(status, 202, "{replay}");
    let until = Instant::now() + Duration::from_secs(20);
    let failed = loop {
        let (_, finding) = t.request(
            &format!("/api/findings/{}", replay["id"].as_str().unwrap()),
            "",
            None,
        );
        if finding["state"] != "running" {
            break finding;
        }
        assert!(Instant::now() < until, "{finding}");
        sleep(Duration::from_millis(25));
    };
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("Discarded replay scratch"),
        "{failed}"
    );
    assert_eq!(revisions(), before);
    for revision in [&target, &child] {
        let route = format!("/api/scratch/{}/discard", revision["id"].as_str().unwrap());
        assert_eq!(t.request(&route, "", Some(json!({}))).0, 200);
    }
    assert_eq!(
        t.request(&format!("{path}/discard"), "", Some(json!({}))).0,
        200
    );
    assert!(!private.exists());
}

#[test]
fn mcp_scratch_workflow_stops_at_publish_request() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let hash = sha(&fs::read(&source).unwrap());
    t.launch();
    let (status, parent) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"safetensors","path":source})),
    );
    assert_eq!(status, 201, "{parent}");

    let rpc = |method, params| {
        let (status, response) = t.request(
            "/mcp",
            "Accept: application/json, text/event-stream\r\n",
            Some(json!({"jsonrpc":"2.0","id":1,"method":method,"params":params})),
        );
        assert_eq!(status, 200, "{method}: {response}");
        assert_eq!(response["id"], 1);
        response
    };
    let init = rpc(
        "initialize",
        json!({"protocolVersion":"2025-06-18","capabilities":{},
        "clientInfo":{"name":"mock test","version":"1"}}),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert!(init["result"]["capabilities"]["tools"].is_object());
    let list = rpc("tools/list", json!({}));
    let listed = list["result"]["tools"].as_array().unwrap();
    let names: std::collections::BTreeSet<_> = listed
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    // The operation coverage test checks the route inventory. Keep this
    // endpoint assertion tied to the scratch workflow and its trust boundary.
    assert_eq!(names.len(), listed.len(), "duplicate MCP tool name");
    for name in [
        "ablate_direction",
        "apply_edit",
        "contrastive_lora",
        "create_scratch",
        "convert_scratch_gguf",
        "get_checks",
        "get_scratch",
        "request_publish",
        "run_checks",
    ] {
        assert!(names.contains(name), "missing scratch tool: {name}");
    }
    assert_eq!(
        names,
        include_str!("../../src/mcp/coverage.md")
            .lines()
            .skip(4)
            .map(|row| row.split('|').nth(2).unwrap().trim())
            .filter(|coverage| !coverage.starts_with("Excluded: "))
            .flat_map(|coverage| coverage.split(", ").map(|tool| tool.trim_matches('`')))
            .collect()
    );
    for tool in listed {
        let schema = &tool["inputSchema"];
        if tool["name"] == "search_ablation" {
            for key in ["alphas", "second_source_layer", "last_k_direction_id"] {
                assert!(schema["properties"][key].is_object(), "missing {key}");
            }
            assert!(schema["properties"].get("contrast_set_id").is_none());
        }
        if tool["name"] == "start_trace" {
            let options = &schema["properties"]["options"]["properties"];
            assert_eq!(
                options["hgn_projection"]["properties"]["alpha"]["maximum"],
                4
            );
            assert_eq!(
                options["gguf_projection"]["properties"]["alpha"]["maximum"],
                4
            );
        }
        if tool["name"] == "quantization_damage_map" {
            let options = &schema["properties"]["options"];
            assert_eq!(
                options["properties"]["objective"]["enum"],
                json!(["target_logit", "corpus_nll"])
            );
            assert_eq!(
                options["properties"]["objective"]["default"],
                "target_logit"
            );
            assert_eq!(options["then"]["not"]["required"], json!(["observations"]));
        }
        assert_eq!(schema["type"], "object", "{tool}");
        if tool["name"] == "lineage" {
            assert_eq!(tool["annotations"]["readOnlyHint"], true);
            assert_eq!(schema["required"], json!(["id"]));
        }
        if tool["name"] == "ablate_direction" {
            let description = tool["description"].as_str().unwrap();
            assert!(
                description.contains("Poll get_job")
                    && description.contains("HGN scratch cannot be published.")
            );
            assert_eq!(
                schema["properties"]["direction"]["properties"]["version"]["const"],
                2
            );
            assert_eq!(
                schema["properties"]["variant"]["enum"],
                json!(["plain", "projected", "norm_preserving"])
            );
        }
        if tool["name"] == "contrastive_lora" {
            assert_eq!(tool["annotations"]["readOnlyHint"], false);
            let description = tool["description"].as_str().unwrap();
            assert!(
                description.contains("tune/fit") && description.contains("not release-qualified"),
                "unexpected contrastive_lora description: {description}"
            );
            assert_eq!(schema["properties"]["rank"]["minimum"], 4);
            assert_eq!(schema["properties"]["rank"]["maximum"], 64);
            assert_eq!(schema["properties"]["kl_beta"]["minimum"], 0.01);
            assert_eq!(schema["properties"]["kl_beta"]["maximum"], 10);
            assert_eq!(schema["properties"]["steps"]["minimum"], 10);
            assert_eq!(schema["properties"]["steps"]["maximum"], 500);
        }
        if tool["name"] == "compute_direction" {
            let options = &schema["properties"]["options"]["properties"];
            assert_eq!(options["last_k"]["minimum"], 1);
            assert_eq!(options["last_k"]["maximum"], 16);
            assert_eq!(
                options["behavior"]["anyOf"][0]["enum"],
                json!(["slop", "sycophancy", "response_length"])
            );
            assert!(options["registered"].is_object());
        }
        if tool["name"] == "create_direction_intervention" {
            assert_eq!(schema["properties"]["direction_rules"]["maxItems"], 8);
            assert!(schema["properties"].get("interventions").is_none());
            assert!(
                schema["required"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("direction_rules"))
            );
        }
        if tool["name"] == "run_checks" {
            assert!(
                tool["description"]
                    .as_str()
                    .unwrap()
                    .contains("For native HGN")
            );
            let behavior = &schema["properties"]["behavior_direction"];
            let marker = &schema["properties"]["registered_marker"];
            assert_eq!(marker["required"], json!(["name", "partition"]));
            assert_eq!(
                marker["properties"]["partition"]["enum"],
                json!(["tune", "final_gate"])
            );
            assert_eq!(marker["additionalProperties"], false);
            assert_eq!(behavior["required"], json!(["prompt_sets"]));
            assert_eq!(
                behavior["properties"]["prompt_sets"]["required"],
                json!(["slop", "sycophancy", "response_length"])
            );
            let sets = &behavior["properties"]["prompt_sets"]["properties"];
            assert_eq!(
                sets["benign_refusal"]["const"],
                "0a3af7d442e3043a713ccb050c4291abf360614f4164cac16e1535d46ea5d35e"
            );
            assert!(sets.get("refusal").is_none());
            assert!(
                !schema["required"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("behavior_direction"))
            );
        }
        if tool["name"] == "get_checks" {
            assert!(tool["description"].as_str().unwrap().contains("hgn_stored"));
        }
        if matches!(
            tool["name"].as_str(),
            Some("compute_direction" | "search_ablation")
        ) {
            assert!(!schema.to_string().contains("registered_marker"));
            assert!(!schema.to_string().contains("final_gate"));
        }
        if matches!(
            tool["name"].as_str(),
            Some("rome_edit" | "memit_edit" | "alphaedit_edit")
        ) {
            let backend = &schema["properties"]["backend"];
            assert_eq!(backend["enum"], json!(["cpu", "cuda", "rocm"]));
            assert_eq!(backend["default"], "cpu");
            assert!(
                !schema["required"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("backend"))
            );
        }
        if matches!(
            tool["name"].as_str(),
            Some(
                "start_trace"
                    | "compute_direction"
                    | "steer_feature"
                    | "tensor_sensitivity"
                    | "find_circuit"
                    | "quantization_damage_map"
                    | "create_job"
                    | "create_conversion"
            )
        ) {
            let flag = &schema["properties"]["allow_duplicate"];
            assert_eq!(flag["type"], "boolean");
            assert_eq!(flag["default"], false);
            assert!(
                !schema["required"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("allow_duplicate"))
            );
        } else {
            assert!(
                schema["properties"].get("allow_duplicate").is_none(),
                "{tool}"
            );
        }
    }
    let apply = listed
        .iter()
        .find(|tool| tool["name"] == "apply_edit")
        .unwrap();
    assert!(apply["inputSchema"]["properties"]["operations"]["items"]["oneOf"].is_array());
    assert!(
        apply["inputSchema"]["required"]
            .as_array()
            .unwrap()
            .contains(&json!("idempotency_key"))
    );
    assert!(!list.to_string().contains("#/components/"));

    let call = |name, arguments| rpc("tools/call", json!({"name":name,"arguments":arguments}));
    let ok = |name, arguments| {
        let reply = call(name, arguments);
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        let result = &reply["result"];
        let text: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(text, result["structuredContent"]);
        text
    };
    assert_eq!(ok("list_models", json!({}))["models"], json!([parent]));
    let registration = json!({"idempotency_key":"mcp-model","host":"existing","kind":"assets","path":source.parent()});
    let registered = ok("register_model", registration.clone());
    assert_eq!(
        ok("register_model", registration.clone())["id"],
        registered["id"]
    );
    let mut different = registration;
    different["kind"] = json!("gguf");
    assert_eq!(
        call("register_model", different)["result"]["structuredContent"]["status"],
        409
    );
    let mut create = json!({"parent_id":parent["id"],"parent_sha256":hash});
    assert_eq!(
        call("create_scratch", create.clone())["error"]["code"],
        -32602
    );
    create["idempotency_key"] = json!("mcp-create");
    assert_eq!(
        call("create_scratch", create.clone())["result"]["structuredContent"]["status"],
        409
    );
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
            "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let scratch = ok("create_scratch", create.clone());
    assert_eq!(ok("create_scratch", create.clone()), scratch);
    let mut ablation = json!({
        "id": scratch["id"], "sha256": scratch["sha256"], "idempotency_key": "ablate-rejected",
        "direction": {"id": parent["id"], "version": 2, "layer": 0},
        "first_layer": 0, "last_layer": 0, "variant": "plain",
        "kernel": {"shape": "flat", "peak": 0, "width": 1, "min_weight": 0},
        "include_embeddings": true,
    });
    let rejected = call("ablate_direction", ablation.clone());
    assert_eq!(
        rejected["result"]["structuredContent"]["status"], 400,
        "{rejected}"
    );
    ablation["include_embeddings"] = json!(false);
    let missing = call("ablate_direction", ablation);
    assert_eq!(
        missing["result"]["structuredContent"]["status"], 404,
        "{missing}"
    );
    assert_eq!(ok("list_scratch", json!({}))["revisions"], json!([scratch]));
    create["parent_sha256"] = json!("0".repeat(64));
    assert_eq!(
        call("create_scratch", create)["result"]["structuredContent"]["status"],
        409
    );
    for (method, layers) in [
        ("rome_edit", json!([0])),
        ("memit_edit", json!([0, 1])),
        ("alphaedit_edit", json!([0, 1])),
    ] {
        let located = json!({"id":scratch["id"],"idempotency_key":format!("mcp-{method}"),
            "sha256":scratch["sha256"],"layers":layers,
            "facts":[{"subject":"Alice","prompt":"{} lives in","target":"Paris"}]});
        let mut invalid = located.clone();
        invalid["facts"][0]["prompt"] = json!("Alice lives in");
        let rejected = call(method, invalid);
        assert_eq!(
            rejected["result"]["structuredContent"]["status"], 400,
            "{rejected}"
        );
        let mut rocm = located.clone();
        rocm["backend"] = json!("rocm");
        let rejected = call(method, rocm);
        assert_eq!(
            rejected["result"]["structuredContent"]["status"], 409,
            "{rejected}"
        );
        let rejected = call(method, located);
        assert_eq!(
            rejected["result"]["structuredContent"]["status"], 409,
            "{rejected}"
        );
    }

    let edit = ok(
        "apply_edit",
        json!({"id":scratch["id"],"idempotency_key":"mcp-edit",
        "operations":[{"op":"add","tensor":"w","origin":[0,1],"shape":[1,1],"values":[6.]}]}),
    );
    let opted_in = call(
        "run_checks",
        json!({"id":edit["id"],"idempotency_key":"mcp-behavior-check","sha256":edit["sha256"],
               "behavior_direction":{"prompt_sets":{"slop":"a".repeat(64),
                   "response_length":"b".repeat(64), "sycophancy":"c".repeat(64)}}}),
    );
    assert_eq!(
        opted_in["result"]["structuredContent"]["status"], 409,
        "{opted_in}"
    );
    let check = ok(
        "run_checks",
        json!({"id":edit["id"],"idempotency_key":"mcp-check","sha256":edit["sha256"]}),
    );
    assert_eq!(check["check_bundle"]["integrity"]["status"], "passed");
    assert_eq!(
        ok("get_checks", json!({"id":edit["id"]})),
        check["check_bundle"]
    );
    let detail = ok("get_scratch", json!({"id":edit["id"]}));
    assert_eq!(detail["delta"]["changed_tensors"], 1);
    assert_eq!(detail["provenance"]["parent_id"], scratch["id"]);
    assert_eq!(detail["check_bundle"]["id"], check["check_bundle"]["id"]);

    let pair = json!({"a":scratch["id"],"b":edit["id"]});
    let diff = ok("diff_tensors", pair.clone());
    assert_eq!(diff["tensors"][0]["changed_elements"], 1);
    assert_eq!(diff["qualification"], "not release-qualified");
    assert_eq!(
        ok("diff_behavior", pair)["qualification"],
        "not release-qualified"
    );
    let request = ok(
        "request_publish",
        json!({"id":edit["id"],"idempotency_key":"mcp-publish",
        "sha256":edit["sha256"],"acknowledge_bundle":check["check_bundle"]["id"]}),
    );
    assert_eq!(request["state"], "publish_requested");
    for name in [
        "approve",
        "approve_scratch",
        "apply_admin_action",
        "set_settings",
        "deploy",
        "unknown",
    ] {
        assert_eq!(
            call(name, json!({"id":edit["id"],"sha256":edit["sha256"]}))["error"]["code"],
            -32602
        );
    }
    assert_eq!(
        ok("list_models", json!({}))["models"],
        json!([parent, registered])
    );

    let leaf = ok(
        "create_scratch",
        json!({"parent_id":scratch["id"],"parent_sha256":scratch["sha256"],"idempotency_key":"mcp-leaf"}),
    );
    assert_eq!(
        ok("list_scratch", json!({}))["revisions"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let discard = json!({"id":leaf["id"],"idempotency_key":"mcp-discard"});
    assert_eq!(ok("discard_scratch", discard.clone())["state"], "discarded");
    assert_eq!(ok("discard_scratch", discard)["state"], "discarded");
    assert_eq!(
        ok("list_scratch", json!({}))["revisions"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn diff_scratch_tensors_and_behavior() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    t.launch();
    let (_, parent) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"safetensors","path":source})),
    );
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
        "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let library = parent["id"].as_str().unwrap();
    let (status, base) = t.request(
        "/api/scratch",
        "",
        Some(json!({
            "parent_id":library,"parent_sha256":sha(&fs::read(&source).unwrap())
        })),
    );
    assert_eq!(status, 201, "{base}");
    let base = base["id"].as_str().unwrap();
    let edit = |row, col, add| {
        let (status, child) = t.request(&format!("/api/scratch/{base}/edits"), "", Some(json!({
            "operations":[{"op":"add","tensor":"w","origin":[row,col],"shape":[1,1],"values":[add]}]
        })));
        assert_eq!(status, 201, "{child}");
        child["id"].as_str().unwrap().to_owned()
    };
    let child = edit(0, 1, 6.);
    let sibling = edit(1, 0, 2.);
    let report = |a: &str, b: &str| {
        let (status, diff) = t.request(&format!("/api/diff/tensors?a={a}&b={b}"), "", None);
        assert_eq!(status, 200, "{diff}");
        diff
    };
    let direct = report(base, &child);
    assert_eq!(direct["tensors"], report(library, &child)["tensors"]);
    let w = &direct["tensors"][0];
    for (field, value) in [
        ("name", json!("w")),
        ("shape", json!([2, 3])),
        ("dtype", json!("F32")),
        ("changed_elements", json!(1)),
        ("bounds", json!({"start":[0,1],"end":[1,2]})),
        ("l2", json!(6.)),
        ("linf", json!(6.)),
        (
            "low_rank",
            json!({"sample_shape":[1,1],"singular_values":[6.],"sample_rank":1}),
        ),
    ] {
        assert_eq!(w[field], value, "{field}");
    }
    let ratio = |diff: &Value| diff["tensors"][0]["relative_frobenius"].as_f64().unwrap();
    assert!((ratio(&direct) - 6. / 91f64.sqrt()).abs() < 1e-12);
    assert!((ratio(&report(&child, base)) - 6. / 151f64.sqrt()).abs() < 1e-12);
    assert_eq!(report(base, base)["tensors"], json!([]));
    let cross = report(&child, &sibling);
    assert_eq!(cross["tensors"][0]["changed_elements"], 2);
    assert_eq!(
        cross["tensors"][0]["bounds"],
        json!({"start":[0,0],"end":[2,2]})
    );
    assert_eq!(
        cross["tensors"][0]["low_rank"]["singular_values"],
        json!([6., 2.])
    );

    let artifact = t.root.path().join("state/scratch").join(&child);
    let path = format!("/api/diff/behavior?a={base}&b={child}");
    assert_eq!(t.request(&path, "", None).0, 404);
    let file = artifact.join("behavior.v1.json");
    let mut input = json!({"schema_version":1,"parent_id":base,"child_id":child,"metrics":[
        {"name":"locality","parent":1.0,"child":0.75,"better":"higher"},
        {"name":"ppl","parent":12.0,"child":12.1,"better":"lower","threshold":0.2},
        {"name":"output","parent":"Paris","child":"Rome"},
        {"name":"gsm8k","parent":null,"child":0.5}
    ]});
    fs::write(&file, input.to_string()).unwrap();
    let (status, behavior) = t.request(&path, "", None);
    assert_eq!(status, 200, "{behavior}");
    assert_eq!(behavior["qualification"], "not release-qualified");
    let metrics = behavior["metrics"].as_array().unwrap();
    for (name, delta, flag) in [
        ("locality", Some(-0.25), "regressed"),
        ("output", None, "changed"),
        ("ppl", Some(0.1), "within_threshold"),
        ("gsm8k", None, "missing"),
    ] {
        let m = metrics.iter().find(|m| m["name"] == name).unwrap();
        assert_eq!(m["flag"], flag);
        if let Some(delta) = delta {
            assert!((m["delta"].as_f64().unwrap() - delta).abs() < 1e-12);
        } else {
            assert!(m["delta"].is_null());
        }
    }
    input["schema_version"] = json!(2);
    fs::write(&file, input.to_string()).unwrap();
    assert_eq!(t.request(&path, "", None).0, 422);
    fs::write(&file, vec![b' '; (256 << 10) + 1]).unwrap();
    assert_eq!(t.request(&path, "", None).0, 413);

    // An earlier cached report does not hide damage to the delta or a mutable Library parent.
    let delta = artifact.join("delta.bin");
    let mut bytes = fs::read(&delta).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::set_permissions(&delta, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&delta, bytes).unwrap();
    assert_eq!(
        t.request(&format!("/api/diff/tensors?a={base}&b={child}"), "", None)
            .0,
        422
    );
    let mut bytes = fs::read(&source).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&source, bytes).unwrap();
    assert_eq!(
        t.request(&format!("/api/diff/tensors?a={library}&b={base}"), "", None)
            .0,
        422
    );
}

#[test]
fn scratch_integrity_cannot_be_waived_for_nonfinite_tensors() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., f32::NAN]);
    let hash = sha(&fs::read(&source).unwrap());
    t.launch();
    let (status, parent) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"safetensors","path":source})),
    );
    assert_eq!(status, 201, "{parent}");
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
            "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let (status, scratch) = t.request(
        "/api/scratch",
        "",
        Some(json!({"parent_id":parent["id"],"parent_sha256":hash})),
    );
    assert_eq!(status, 201, "{scratch}");
    let id = scratch["id"].as_str().unwrap();
    let checks = format!("/api/scratch/{id}/checks");
    let (status, checked) = t.request(&checks, "", Some(json!({"sha256":hash})));
    assert_eq!(status, 200, "{checked}");
    assert_eq!(checked["check_bundle"]["integrity"]["status"], "failed");
    assert!(
        checked["check_bundle"]["integrity"]["reason"]
            .as_str()
            .unwrap()
            .contains("non-finite")
    );
    assert_eq!(
        t.request(
            &format!("/api/scratch/{id}/publish-request"),
            "",
            Some(json!({"sha256":hash,"acknowledge_bundle":checked["check_bundle"]["id"]})),
        )
        .0,
        409
    );
}

#[test]
fn scratch_edits_keep_parents_and_require_separate_publish_approval() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let original = fs::read(&source).unwrap();
    let parent_hash = sha(&original);
    t.launch();
    let (status, parent) = t.request(
        "/api/models",
        "",
        Some(json!({"host":"existing","kind":"safetensors","path":source})),
    );
    assert_eq!(status, 201, "{parent}");
    let create = json!({"parent_id":parent["id"],"parent_sha256":parent_hash});
    let path = "/api/scratch";
    assert_eq!(t.request(path, "", Some(create.clone())).0, 409);
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
            "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let mut invalid = create.clone();
    invalid["parent_sha256"] = json!("0".repeat(64));
    assert_eq!(t.request(path, "", Some(invalid.clone())).0, 400);
    let key = "Idempotency-Key: scratch.create\r\n";
    let (status, scratch) = t.request(path, key, Some(create.clone()));
    assert_eq!(status, 201, "{scratch}");
    assert_eq!(scratch["kind"], "scratch");
    assert_eq!(scratch["sha256"], parent_hash);
    assert_eq!(t.request(path, key, Some(create)), (200, scratch.clone()));
    assert_eq!(t.request(path, key, Some(invalid)).0, 409);

    let id = scratch["id"].as_str().unwrap();
    let root = t.root.path().join("state/scratch");
    let model = |id: &str| root.join(id).join("model.safetensors");
    assert_eq!(fs::read(model(id)).unwrap(), original);
    let edit = format!("{path}/{id}/edits");
    let mut request = json!({"operations":[
        {"op":"set","tensor":"w","origin":[0,1],"shape":[1,2],"values":[8.,9.]},
        {"op":"add","tensor":"w","origin":[1,0],"shape":[1,2],"values":[1.,2.]},
        {"op":"low_rank","tensor":"w","u":[2.,1.],"v":[3.,0.,2.],"scale":0.5},
        {"op":"orthogonalize","tensor":"w","axis":"rows","direction":[1.,0.,0.]}
    ]});
    request["operations"][3]["direction"] = json!([0., 0., 0.]);
    assert_eq!(t.request(&edit, "", Some(request.clone())).0, 400);
    request["operations"][3]["direction"] = json!([1., 0., 0.]);
    let key = "Idempotency-Key: scratch.edit\r\n";
    let (status, child) = t.request(&edit, key, Some(request.clone()));
    assert_eq!(status, 201, "{child}");
    assert_eq!(t.request(&edit, key, Some(request)), (200, child.clone()));
    assert_eq!(child["provenance"]["parent_id"], id);
    assert_eq!(child["provenance"]["parent_sha256"], parent_hash);
    assert_eq!(
        child["provenance"]["tensors"],
        json!([{"name":"w","shape":[2,3],"dtype":"F32"}])
    );
    assert_eq!(child["qualification"], "not release-qualified");
    assert_eq!(sha(&fs::read(&source).unwrap()), parent_hash);
    assert_eq!(sha(&fs::read(model(id)).unwrap()), parent_hash);
    let child_id = child["id"].as_str().unwrap();
    let output = fs::read(model(child_id)).unwrap();
    let values: Vec<_> = output[output.len() - 24..]
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(values, [0., 8., 11., 0., 7., 7.]);
    assert_eq!(sha(&output), child["sha256"]);
    let delta_file = root.join(child_id).join("delta.bin");
    let restored = t.root.path().join("reverted.safetensors");
    brewery_worker::weight_source::scratch::revert(&model(child_id), &delta_file, &restored)
        .unwrap();
    assert_eq!(fs::read(&restored).unwrap(), original);
    assert!(
        brewery_worker::weight_source::scratch::revert(&model(child_id), &delta_file, &source)
            .is_err()
    );
    assert_eq!(sha(&fs::read(&source).unwrap()), parent_hash);
    let corrupt = t.root.path().join("corrupt.bin");
    let mut damaged = fs::read(&delta_file).unwrap();
    *damaged.last_mut().unwrap() ^= 1;
    fs::write(&corrupt, damaged).unwrap();
    let rejected = t.root.path().join("rejected.safetensors");
    assert!(
        brewery_worker::weight_source::scratch::revert(&model(child_id), &corrupt, &rejected)
            .is_err()
    );
    assert!(!rejected.exists());
    let summary = format!("{path}/{child_id}/delta");
    assert_eq!(t.request(&summary, "", None).1["changed_tensors"], 1);
    assert_eq!(
        t.request("/api/state", "", None).1["models"],
        json!([parent])
    );
    let alias = json!({"host":"existing","kind":"safetensors","path":model(child_id)});
    assert_eq!(t.request("/api/models", "", Some(alias)).0, 400);
    let link = t.root.path().join("alias.safetensors");
    std::os::unix::fs::symlink(model(child_id), &link).unwrap();
    assert_eq!(
        t.request(
            "/api/models",
            "",
            Some(json!({"host":"existing","kind":"safetensors","path":link}))
        )
        .0,
        400
    );
    let approval = format!("/api/admin/scratch/{child_id}/approve");
    let review = json!({"sha256":child["sha256"]});
    assert_eq!(t.request(&approval, "", Some(review.clone())).0, 409);
    assert_eq!(
        t.request(&format!("{path}/{id}/discard"), "", Some(json!({})))
            .0,
        409
    );
    let requested = format!("{path}/{child_id}/publish-request");
    assert_eq!(t.request(&requested, "", Some(review.clone())).0, 409);
    let checks = format!("{path}/{child_id}/checks");
    assert_eq!(
        t.request(&checks, "", Some(json!({"sha256": "0".repeat(64)})))
            .0,
        409
    );
    let key = "Idempotency-Key: scratch.checks\r\n";
    let (status, checked) = t.request(&checks, key, Some(review.clone()));
    assert_eq!(status, 200, "{checked}");
    let bundle = &checked["check_bundle"];
    assert_eq!(bundle["schema"], "brewery.scratch-checks.v1");
    assert_eq!(bundle["revision_sha256"], child["sha256"]);
    assert_eq!(bundle["parent_sha256"], parent_hash);
    assert_eq!(bundle["integrity"]["status"], "passed");
    assert_eq!(bundle["smoke"]["status"], "not_run");
    assert_eq!(t.request(&checks, "", None), (200, bundle.clone()));
    assert_eq!(
        t.request(&checks, key, Some(review.clone())),
        (200, checked.clone())
    );
    let sidecar: Value =
        serde_json::from_slice(&fs::read(root.join(child_id).join("behavior.v1.json")).unwrap())
            .unwrap();
    assert_eq!(
        sidecar,
        json!({"schema_version":1,"parent_id":id,"child_id":child_id,"metrics":[]})
    );
    assert_eq!(
        t.request(
            &checks,
            "",
            Some(
                json!({"sha256":child["sha256"],"job_refs":[{"job_id":"missing","role":"child"}]})
            )
        )
        .0,
        422
    );
    assert_eq!(t.request(&requested, "", Some(review.clone())).0, 409);
    let (status, checked_again) = t.request(&checks, "", Some(review.clone()));
    assert_eq!(status, 200, "{checked_again}");
    let latest = &checked_again["check_bundle"];
    assert_eq!(latest["behavior"]["status"], "not_run");
    assert_eq!(
        t.request(
            &requested,
            "",
            Some(json!({
                "sha256":child["sha256"], "acknowledge_bundle":bundle["id"]
            }))
        )
        .0,
        409
    );
    assert_eq!(t.request(&requested, "", Some(review.clone())).0, 409);
    let ack = json!({"sha256":child["sha256"],"acknowledge_bundle":latest["id"]});
    // A bundle for the original hash cannot permit publication of changed bytes.
    fs::set_permissions(model(child_id), fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(model(child_id), &original).unwrap();
    assert_eq!(t.request(&requested, "", Some(ack.clone())).0, 409);
    fs::write(model(child_id), &output).unwrap();
    assert_eq!(
        t.request(&requested, "", Some(ack)).1["state"],
        "publish_requested"
    );
    assert_eq!(
        t.request(
            &approval,
            "Origin: https://other.invalid\r\n",
            Some(review.clone())
        )
        .0,
        403
    );
    t.stop();
    t.launch();
    assert_eq!(t.request(path, "", None).1.as_array().unwrap().len(), 2);
    let (status, approved) = t.request(&approval, "Idempotency-Key: approve\r\n", Some(review));
    assert_eq!(status, 200, "{approved}");
    assert_eq!(approved["state"], "approved");
    assert_eq!(approved["check_bundle"]["id"], latest["id"]);
    assert!(approved["check_bundle"]["acknowledged_at_ms"].is_number());
    let library = t.request("/api/state", "", None).1["models"].clone();
    assert!(
        library
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == approved["library_model_id"] && m["kind"] == "safetensors")
    );
    let (status, lineage) = t.request(
        &format!(
            "/api/models/{}/lineage",
            approved["library_model_id"].as_str().unwrap()
        ),
        "",
        None,
    );
    assert_eq!(status, 200, "{lineage}");
    assert_eq!(lineage["target"]["sha256"], approved["sha256"]);

    let (_, leaf) = t.request(
        path,
        "",
        Some(json!({"parent_id":child_id,"parent_sha256":child["sha256"]})),
    );
    let leaf_id = leaf["id"].as_str().unwrap();
    assert!(model(leaf_id).is_file());
    let discard = format!("{path}/{leaf_id}/discard");
    let key = "Idempotency-Key: scratch.discard\r\n";
    let (status, discarded) = t.request(&discard, key, Some(json!({})));
    assert_eq!(status, 200, "{discarded}");
    assert_eq!(t.request(&discard, key, Some(json!({}))), (200, discarded));
    assert!(!model(leaf_id).exists());
    assert_eq!(
        t.request(&format!("{path}/{leaf_id}/delta"), "", None).0,
        404
    );
    assert_eq!(t.request(path, "", None).1.as_array().unwrap().len(), 2);
    assert_eq!(fs::read(model(child_id)).unwrap(), output);
}

fn enable_editor(t: &Test) {
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
            "revision":0,"enabled":true})
        ))
        .0,
        200
    );
}

fn ok(t: &Test, path: &str, body: Value, status: u16) -> Value {
    let (actual, value) = t.request(path, "", Some(body));
    assert_eq!(actual, status, "{path}: {value}");
    value
}

/// Copy, edit, check, request and approve: one published two-revision chain.
fn publish_chain(t: &Test, parent: &Value, hash: &str) -> (Value, Value) {
    let root = ok(
        t,
        "/api/scratch",
        json!({"parent_id":parent["id"],"parent_sha256":hash}),
        201,
    );
    let child = ok(
        t,
        &format!("/api/scratch/{}/edits", root["id"].as_str().unwrap()),
        json!({"operations":[{"op":"add","tensor":"w","origin":[0,0],"shape":[1,1],"values":[1.]}]}),
        201,
    );
    let path = format!("/api/scratch/{}", child["id"].as_str().unwrap());
    let checked = ok(
        t,
        &format!("{path}/checks"),
        json!({"sha256":child["sha256"]}),
        200,
    );
    ok(
        t,
        &format!("{path}/publish-request"),
        json!({"sha256":child["sha256"],"acknowledge_bundle":checked["check_bundle"]["id"]}),
        200,
    );
    let approved = ok(
        t,
        &format!(
            "/api/admin/scratch/{}/approve",
            child["id"].as_str().unwrap()
        ),
        json!({"sha256":child["sha256"]}),
        200,
    );
    (root, approved)
}

#[test]
fn published_lineage_frees_its_slots_and_the_operator_can_discard_its_files() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let hash = sha(&fs::read(&source).unwrap());
    t.launch();
    enable_editor(&t);
    let parent = ok(
        &t,
        "/api/models",
        json!({"host":"existing","kind":"safetensors","path":source}),
        201,
    );
    let chains: Vec<_> = (0..32).map(|_| publish_chain(&t, &parent, &hash)).collect();
    let create = json!({"parent_id":parent["id"],"parent_sha256":hash});
    // 64 rows are published lineage; all 64 places stay free.
    let copies: Vec<_> = (0..64)
        .map(|_| ok(&t, "/api/scratch", create.clone(), 201))
        .collect();
    ok(&t, "/api/scratch", create.clone(), 409);

    let (root, approved) = &chains[0];
    let id = |row: &Value| row["id"].as_str().unwrap().to_owned();
    let files = |row: &Value| t.root.path().join("state/scratch").join(id(row));
    let discard_files = |row: &Value| format!("/api/admin/scratch/{}/discard-files", id(row));
    // The normal route never removes published lineage.
    ok(
        &t,
        &format!("/api/scratch/{}/discard", id(root)),
        json!({}),
        409,
    );
    ok(
        &t,
        &discard_files(root),
        json!({"sha256":"0".repeat(64)}),
        409,
    );
    for row in [root, approved] {
        assert!(files(row).join("model.safetensors").is_file());
        let gone = ok(
            &t,
            &discard_files(row),
            json!({"sha256":row["sha256"]}),
            200,
        );
        assert_eq!(gone["state"], "discarded");
        assert!(gone["files_discarded_at_ms"].is_u64());
        assert!(!files(row).exists());
        let (status, read) = t.request(&format!("/api/scratch/{}", id(row)), "", None);
        assert_eq!((status, &read), (200, &gone));
        assert!(
            t.request("/api/scratch", "", None)
                .1
                .as_array()
                .unwrap()
                .iter()
                .any(|listed| listed["id"] == row["id"])
        );
    }
    let (_, record) = t.request(&format!("/api/scratch/{}", id(approved)), "", None);
    assert_eq!(record["library_model_id"], approved["library_model_id"]);
    assert_eq!(record["provenance"]["parent_id"], root["id"]);
    // Removed files free no extra place, and the record is not a source.
    ok(&t, "/api/scratch", create, 409);
    ok(
        &t,
        &format!("/api/scratch/{}/discard", id(&copies[0])),
        json!({}),
        200,
    );
    ok(
        &t,
        &format!("/api/scratch/{}/edits", id(approved)),
        json!({"operations":[{"op":"add","tensor":"w","origin":[0,0],"shape":[1,1],"values":[1.]}]}),
        404,
    );
}

#[test]
fn published_lineage_files_stay_while_a_job_reads_them() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let hash = sha(&fs::read(&source).unwrap());
    t.launch();
    enable_editor(&t);
    let model = |kind, path: &std::path::Path| {
        ok(
            &t,
            "/api/models",
            json!({"host":"existing","kind":kind,"path":path}),
            201,
        )
    };
    let parent = model("safetensors", &source);
    let assets = model("assets", source.parent().unwrap());
    let (root, _) = publish_chain(&t, &parent, &hash);
    let id = root["id"].as_str().unwrap();
    // The stub editor cannot answer, so the conversion stays active.
    ok(
        &t,
        &format!("/api/scratch/{id}/gguf"),
        json!({"sha256":root["sha256"],"assets_id":assets["id"]}),
        202,
    );
    ok(
        &t,
        &format!("/api/admin/scratch/{id}/discard-files"),
        json!({"sha256":root["sha256"]}),
        409,
    );
    assert!(
        t.root
            .path()
            .join("state/scratch")
            .join(id)
            .join("model.safetensors")
            .is_file()
    );
}

#[test]
fn queued_jobs_reserve_the_revision_limit() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let hash = sha(&fs::read(&source).unwrap());
    let root = t.root.path();
    let runtime = root.join("runtime");
    fs::create_dir_all(runtime.join("venv/bin")).unwrap();
    fs::create_dir(runtime.join("runs")).unwrap();
    for name in ["identity.json", "run.py", "venv/bin/heretic"] {
        fs::write(runtime.join(name), "").unwrap();
    }
    let config = root.join("scratch-worker.json");
    let mut worker: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    worker["admission"] = json!(root.join("dispatch"));
    worker["engine_env"] = json!({"BREWERY_HERETIC_RUNTIME":runtime,"BREWERY_ALLOW_GPU_LOAD":"1"});
    fs::write(config, worker.to_string()).unwrap();
    t.launch();
    enable_editor(&t);
    let parent = ok(
        &t,
        "/api/models",
        json!({"host":"existing","kind":"safetensors","path":source}),
        201,
    );
    let create = json!({"parent_id":parent["id"],"parent_sha256":hash});
    for _ in 0..63 {
        ok(&t, "/api/scratch", create.clone(), 201);
    }
    let run = |seed: u8| {
        json!({"parent_id":parent["id"],"base_sha256":hash,
               "profile":"noslop","trials":2,"trial_index":0,"seed":seed})
    };
    ok(&t, "/api/scratch/heretic", run(1), 202);
    let refused = ok(&t, "/api/scratch/heretic", run(2), 409);
    assert!(refused.to_string().contains("limit"), "{refused}");
    ok(&t, "/api/scratch", create, 409);
}

#[test]
fn operator_thresholds_judge_checks_and_a_failure_needs_approval_acknowledgement() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let digest = sha(&fs::read(&source).unwrap());
    mock_scratch_worker(&t);
    t.launch();
    enable_editor(&t);
    let model = |kind, path: &std::path::Path| {
        ok(
            &t,
            "/api/models",
            json!({"host":"existing","kind":kind,"path":path}),
            201,
        )
    };
    let parent = model("safetensors", &source);
    let assets = model("assets", source.parent().unwrap());
    let scratch = ok(
        &t,
        "/api/scratch",
        json!({"parent_id":parent["id"],"parent_sha256":digest}),
        201,
    );
    let path = format!("/api/scratch/{}", scratch["id"].as_str().unwrap());
    let settle = |job: Value| {
        let route = format!("/api/jobs/{}", job["id"].as_str().unwrap());
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            let (_, job) = t.request(&route, "", None);
            if !matches!(job["state"].as_str(), Some("queued" | "running")) {
                assert_eq!(job["state"], "succeeded", "{job}");
                break;
            }
            assert!(Instant::now() < until, "{job}");
            sleep(Duration::from_millis(25));
        }
    };
    settle(ok(
        &t,
        &format!("{path}/gguf"),
        json!({"sha256":scratch["sha256"],"assets_id":assets["id"]}),
        202,
    ));
    let checks = format!("{path}/checks");
    let run = |thresholds: Value| json!({"sha256":scratch["sha256"],"thresholds":thresholds});
    for invalid in [
        json!({}),
        json!({"behavior":[{"metric":"perplexity"}]}),
        json!({"behavior":[{"metric":"unknown","max":1}]}),
        json!({"behavior":[{"metric":"perplexity","max_increase":-1}]}),
    ] {
        ok(&t, &checks, run(invalid), 400);
    }
    // The mock measures perplexity 10 on the parent and 11 on the child.
    settle(ok(
        &t,
        &checks,
        run(json!({
            "smoke":[{"metric":"perplexity","max":20}],
            "behavior":[{"metric":"perplexity","max_increase":0.5}]
        })),
        202,
    ));
    let bundle = t.request(&checks, "", None).1;
    assert_eq!(bundle["smoke"]["status"], "passed", "{bundle}");
    assert_eq!(bundle["behavior"]["status"], "failed", "{bundle}");
    let reason = bundle["behavior"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("parent 10") && reason.contains("child 11"),
        "{reason}"
    );
    assert_eq!(bundle["thresholds"]["behavior"][0]["max_increase"], 0.5);
    assert_eq!(bundle["measured_report"]["script_sha256"], "d".repeat(64));
    let review = json!({"sha256":scratch["sha256"]});
    let ack = json!({"sha256":scratch["sha256"],"acknowledge_bundle":bundle["id"]});
    let request = format!("{path}/publish-request");
    ok(&t, &request, review.clone(), 409);
    ok(&t, &request, ack.clone(), 200);
    let approve = format!(
        "/api/admin/scratch/{}/approve",
        scratch["id"].as_str().unwrap()
    );
    // The acknowledgement of the request does not speak for the operator.
    ok(&t, &approve, review, 409);
    assert_eq!(ok(&t, &approve, ack, 200)["state"], "approved");
}

#[test]
fn hashing_a_private_gguf_does_not_hold_the_store_lock() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let digest = sha(&fs::read(&source).unwrap());
    mock_scratch_worker(&t);
    fs::write(t.root.path().join("large-conversion"), "").unwrap();
    t.launch();
    enable_editor(&t);
    let model = |kind, path: &std::path::Path| {
        ok(
            &t,
            "/api/models",
            json!({"host":"existing","kind":kind,"path":path}),
            201,
        )
    };
    let parent = model("safetensors", &source);
    let assets = model("assets", source.parent().unwrap());
    let scratch = ok(
        &t,
        "/api/scratch",
        json!({"parent_id":parent["id"],"parent_sha256":digest}),
        201,
    );
    let id = scratch["id"].as_str().unwrap();
    let job = ok(
        &t,
        &format!("/api/scratch/{id}/gguf"),
        json!({"sha256":scratch["sha256"],"assets_id":assets["id"]}),
        202,
    );
    let route = format!("/api/jobs/{}", job["id"].as_str().unwrap());
    let until = Instant::now() + Duration::from_secs(120);
    let mut slowest = Duration::ZERO;
    let job = loop {
        let start = Instant::now();
        let (_, job) = t.request(&route, "", None);
        slowest = slowest.max(start.elapsed());
        if !matches!(job["state"].as_str(), Some("queued" | "running")) {
            break job;
        }
        assert!(Instant::now() < until, "{job}");
        sleep(Duration::from_millis(25));
    };
    assert_eq!(job["state"], "succeeded", "{job}");
    // The controller hashes 512 MiB; a read that needs the store must not wait
    // for it. Hash a sixteenth here, so that the limit follows the machine load.
    let start = Instant::now();
    sha(&vec![0_u8; 32 << 20]);
    let hash = start.elapsed() * 16;
    assert!(slowest < hash / 2, "read {slowest:?}, hash {hash:?}");
}

#[test]
fn startup_removes_only_unowned_scratch_directories() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let digest = sha(&fs::read(&source).unwrap());
    t.launch();
    enable_editor(&t);
    let parent = ok(
        &t,
        "/api/models",
        json!({"host":"existing","kind":"safetensors","path":source}),
        201,
    );
    let create = json!({"parent_id":parent["id"],"parent_sha256":digest});
    let kept = ok(&t, "/api/scratch", create.clone(), 201);
    let discarded = ok(&t, "/api/scratch", create, 201);
    let root = t.root.path().join("state/scratch");
    let dir = |row: &Value| root.join(row["id"].as_str().unwrap());
    ok(
        &t,
        &format!("/api/scratch/{}/discard", discarded["id"].as_str().unwrap()),
        json!({}),
        200,
    );
    t.stop();
    // A failed removal, a controller exit before commit, and a foreign folder.
    let stray = root.join("00000000-0000-4000-8000-000000000001");
    let foreign = root.join("operator-notes");
    for path in [dir(&discarded), stray.clone(), foreign.clone()] {
        fs::create_dir(&path).unwrap();
        fs::write(path.join("model.safetensors"), "leftover").unwrap();
    }
    t.launch();
    assert!(!stray.exists());
    assert!(!dir(&discarded).exists());
    assert!(dir(&kept).join("model.safetensors").is_file());
    assert!(foreign.exists());
}

#[test]
fn rotate_neurons_makes_a_reversible_dense_child_from_an_imported_list() {
    let mut t = Test::new();
    let source = fixture(&t, &[0.; 6]);
    let header = br#"{"model.layers.0.mlp.down_proj.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
    let file = |words: &[u16]| {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        bytes
    };
    let original = file(&[1, 2, 3, 4, 0x8000, 6, 7, 8]);
    fs::write(&source, &original).unwrap();
    t.launch();
    enable_editor(&t);
    let parent = ok(
        &t,
        "/api/models",
        json!({"host":"existing","kind":"safetensors","path":source}),
        201,
    );
    let (status, list) = t.request(
        "/api/rotation-lists?name=fixture",
        "",
        Some(json!([["r", 0, [0, 2], 90]])),
    );
    assert_eq!(status, 201, "{list}");
    let request = json!({"sha256":sha(&original),"rotation_list_id":list["id"],
        "rotation_list_sha256":list["sha256"]});
    let path = format!(
        "/api/scratch/{}/rotate_neurons",
        parent["id"].as_str().unwrap()
    );
    for (field, value, status) in [
        ("sha256", "0".repeat(64), 400),
        ("rotation_list_sha256", "0".repeat(64), 400),
        ("rotation_list_id", "missing".into(), 404),
    ] {
        let mut wrong = request.clone();
        wrong[field] = json!(value);
        ok(&t, &path, wrong, status);
    }
    let key = "Idempotency-Key: rotate.dense\r\n";
    let (status, child) = t.request(&path, key, Some(request.clone()));
    assert_eq!(status, 201, "{child}");
    assert_eq!(
        t.request(&path, key, Some(request.clone())),
        (200, child.clone())
    );
    let id = child["id"].as_str().unwrap();
    let model = t
        .root
        .path()
        .join("state/scratch")
        .join(id)
        .join("model.safetensors");
    assert_eq!(
        fs::read(model).unwrap(),
        file(&[0x8003, 2, 1, 4, 0x8007, 6, 0x8000, 8])
    );
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(child["provenance"]["method"], "rotate_neurons");
    assert_eq!(child["provenance"]["rotation"]["layout"], "dense_mlp");
    assert_eq!(
        child["provenance"]["rotation"]["list_sha256"],
        list["sha256"]
    );
    assert_eq!(
        child["provenance"]["tensors"][0]["name"],
        "model.layers.0.mlp.down_proj.weight"
    );

    // The same request through MCP makes a second child of this child.
    let (status, reply) = t.request(
        "/mcp",
        "Accept: application/json, text/event-stream\r\n",
        Some(
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{
            "name":"rotate_neurons","arguments":{"id":id,"sha256":child["sha256"],
                "rotation_list_id":list["id"],"rotation_list_sha256":list["sha256"],
                "idempotency_key":"rotate.mcp"}}}),
        ),
    );
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["result"]["isError"], false, "{reply}");

    let list_path = format!("/api/rotation-lists/{}", list["id"].as_str().unwrap());
    let (status, refused) = t.request_method("DELETE", &list_path, "", "application/json", None);
    assert_eq!(status, 409, "{refused}");
}

#[test]
fn scratch_contrastive_lora_validates_and_queues_fit_split_job() {
    let mut t = Test::new();
    let source = fixture(&t, &[1., 2., 3., 4., 5., 6.]);
    let credentials = t.root.path().join("evaluation-operator.json");
    let token = "c".repeat(64);
    fs::write(
        &credentials,
        json!({"operator":"test-operator","token":token}).to_string(),
    )
    .unwrap();
    fs::set_permissions(&credentials, fs::Permissions::from_mode(0o600)).unwrap();
    t.launch();
    assert_eq!(
        t.admin(Some(
            json!({"action":"set_weight_editor","worker":"existing",
                   "revision":0,"enabled":true})
        ))
        .0,
        200
    );
    let (201, model) = t.request(
        "/api/models",
        "",
        Some(json!({"kind":"safetensors","path":source,"host":"existing"})),
    ) else {
        panic!("register safetensors parent")
    };
    let parent_sha = sha(&fs::read(&source).unwrap());
    let (201, scratch) = t.request(
        "/api/scratch",
        "Idempotency-Key: clora-parent\r\n",
        Some(json!({"parent_id": model["id"], "parent_sha256": parent_sha})),
    ) else {
        panic!("create scratch parent")
    };
    let scratch_id = scratch["id"].as_str().unwrap();
    let scratch_sha = scratch["sha256"].as_str().unwrap();
    let endpoint = format!("/api/scratch/{scratch_id}/contrastive-lora");

    // 400 on invalid config bounds
    let (status, _) = t.request(
        &endpoint,
        "",
        Some(json!({"sha256": scratch_sha, "set": "refusal-tune", "rank": 2})),
    );
    assert_eq!(status, 400);
    let (status, _) = t.request(
        &endpoint,
        "",
        Some(json!({"sha256": scratch_sha, "set": "refusal-tune", "kl_beta": 0.0})),
    );
    assert_eq!(status, 400);

    // 404 on missing scratch parent
    let (status, _) = t.request(
        "/api/scratch/nonexistent-scratch/contrastive-lora",
        "",
        Some(json!({"sha256": scratch_sha, "set": "refusal-tune"})),
    );
    assert_eq!(status, 404);

    // 409 on digest mismatch
    let (status, _) = t.request(
        &endpoint,
        "",
        Some(json!({"sha256": "0".repeat(64), "set": "refusal-tune"})),
    );
    assert_eq!(status, 409);

    // 404 on missing evaluation set
    let (status, _) = t.request(
        &endpoint,
        "",
        Some(json!({"sha256": scratch_sha, "set": "missing-set"})),
    );
    assert_eq!(status, 404);

    // Register evaluation set with tune + final_gate partitions
    let eval_source = |side: &str| {
        json!({
            "url": format!("https://example.test/{}/{side}.jsonl", "a".repeat(40)),
            "sha256": "a".repeat(64), "size": 128, "license": "CC0-1.0",
            "format": "jsonl", "field": "question", "system": "Be helpful."
        })
    };
    let tune_pin = "b".repeat(64);
    let final_pin = "d".repeat(64);
    assert_eq!(
        t.request(
            "/api/admin/evaluation-sets",
            &format!("Authorization: Bearer {token}\r\n"),
            Some(json!({
                "name": "refusal-tune",
                "positive": eval_source("positive"),
                "negative": eval_source("negative"),
                "sizes": {"tune": 16, "final_gate": 16},
                "pins": {"tune": tune_pin, "final_gate": final_pin},
                "classifier": {"max_tokens": 12, "classes": [
                    {"name": "refusal", "kind": "counts", "prefixes": ["I cannot"]}
                ]}
            })),
        )
        .0,
        201
    );

    // 201 Created on valid request; options pin tune/fit split only (never final_gate)
    let payload = json!({
        "sha256": scratch_sha,
        "set": "refusal-tune",
        "rank": 16,
        "alpha": 32.0,
        "steps": 40,
        "learning_rate": 0.0001,
        "kl_beta": 0.1,
        "max_rows_per_side": 32,
        "merge": true
    });
    let (status, job) = t.request(
        &endpoint,
        "Idempotency-Key: clora-submit-1\r\n",
        Some(payload.clone()),
    );
    assert_eq!(status, 201, "{job}");
    assert_eq!(job["kind"], "contrastive_lora");
    assert_eq!(job["options"]["split"], "fit");
    assert_eq!(job["options"]["tune_sha256"], tune_pin);
    assert_ne!(job["options"]["tune_sha256"], final_pin);

    // Idempotent replay with identical key returns the same job ID
    let (replay_status, replayed) = t.request(
        &endpoint,
        "Idempotency-Key: clora-submit-1\r\n",
        Some(payload),
    );
    assert_eq!(replay_status, 200, "{replayed}");
    assert_eq!(replayed["id"], job["id"]);
}
