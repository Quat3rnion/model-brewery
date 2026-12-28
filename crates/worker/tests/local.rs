use base64::{Engine, engine::general_purpose::STANDARD};
use brewery_worker::{Bundle, CHUNK, Description, Plan, Rpc};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    os::unix::fs::{PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

struct Rig {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    dispatch: PathBuf,
    b: PathBuf,
    src: PathBuf,
}
impl Rig {
    fn new() -> Self {
        let tmp = tempfile::Builder::new()
            .prefix("brewery-worker-")
            .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
            .unwrap();
        let root = tmp.path().to_path_buf();
        let engine = root.join("engine");
        fs::write(
            &engine,
            r#"#!/bin/sh
set -eu
cat > input.json
if grep -q '"kind":"cancel-test"' input.json; then
  setsid sh -c 'trap "" TERM; exec sleep 60' &
  echo "$!" > descendant
  wait
elif grep -q '"kind":"failure-test"' input.json; then
  printf 'CUDA error: out of memory (secret-token=fixture-private-token)\n' >&2
  exit 19
elif grep -q '"kind":"progress-test"' input.json; then
  printf 'brewery-engine: tracing reference\n' >&2
  printf 'prompt: fixture-private-token\n' >&2
  touch progress-ready
  while [ ! -f progress-done ]; do sleep .05; done
  printf '{"completed":true}\n'
else
  mkdir only-once
  sleep .2
  printf '{"completed":true}\n'
fi
"#,
        )
        .unwrap();
        fs::set_permissions(&engine, fs::Permissions::from_mode(0o700)).unwrap();
        let src = root.join("source");
        fs::create_dir(&src).unwrap();
        let mut hosts = serde_json::Map::new();
        let mut b = PathBuf::new();
        for name in ["a", "b"] {
            let config = root.join(format!("{name}.json"));
            fs::write(
                &config,
                json!({"root":root.join(name),"source_roots":[src],
                "engine":engine,"disk_reserve_bytes":0})
                .to_string(),
            )
            .unwrap();
            hosts.insert(
                name.into(),
                json!({"local":true,"worker":env!("CARGO_BIN_EXE_brewery-worker"),"config":config}),
            );
            if name == "b" {
                b = config;
            }
        }
        let dispatch = root.join("dispatch.json");
        fs::write(&dispatch, json!({"hosts":hosts}).to_string()).unwrap();
        Self {
            _tmp: tmp,
            root,
            dispatch,
            b,
            src,
        }
    }
    fn dispatch(&self, action: &str, id: &str, body: Option<&Value>) -> Value {
        let mut c = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
        c.env("BREWERY_DISPATCH_CONFIG", &self.dispatch)
            .args([action, "b", id]);
        output(c, body)
    }
    fn rpc(&self, r: Rpc) -> Value {
        let v = self.rpc_raw(&serde_json::to_value(r).unwrap());
        assert!(v.get("ok").is_some(), "{v}");
        v["ok"].clone()
    }
    fn rpc_raw(&self, request: &Value) -> Value {
        let mut c = Command::new(env!("CARGO_BIN_EXE_brewery-worker"));
        c.env("BREWERY_WORKER_CONFIG", &self.b).arg("rpc");
        output(c, Some(request))
    }
    fn suggest(&self, prefix: impl serde::Serialize) -> Value {
        let mut c = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
        c.env("BREWERY_DISPATCH_CONFIG", &self.dispatch)
            .args(["suggest-paths", "b"]);
        output(c, Some(&json!({"prefix":prefix})))
    }
    fn wait(&self, id: &str, expected: &str) -> Value {
        let until = Instant::now() + Duration::from_secs(8);
        loop {
            let r = self.dispatch("status", id, None);
            if r["state"] == expected {
                return r;
            }
            assert!(Instant::now() < until, "{r}");
            thread::sleep(Duration::from_millis(50));
        }
    }
}

const QWEN_EMBEDDING: &str = "model.language_model.embed_tokens.weight";
const QWEN_PLE_VALUE: &str = "model.language_model.layers.1.ple.value_proj.weight";
const QWEN_LINEAR: &str = "model.language_model.layers.0.linear_attn.out_proj.weight";
const QWEN_FULL: &str = "model.language_model.layers.1.self_attn.o_proj.weight";
const QWEN_SHARED: [&str; 2] = [
    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
    "model.language_model.layers.1.mlp.shared_expert.down_proj.weight",
];
const QWEN_EXPERT: [&str; 2] = [
    "model.language_model.layers.0.mlp.experts.down_proj",
    "model.language_model.layers.1.mlp.experts.down_proj",
];
const QWEN_MTP: &str = "mtp.layers.0.self_attn.o_proj.weight";

fn synthetic_qwen_snapshot(snapshot: &Path) -> String {
    fs::create_dir(snapshot).unwrap();
    let mut index = serde_json::Map::new();
    for (shard, tensors) in [
        (
            "model-00001-of-00002.safetensors",
            vec![
                (QWEN_LINEAR, vec![2, 2]),
                (QWEN_SHARED[0], vec![2, 2]),
                (QWEN_EXPERT[0], vec![2, 2, 2]),
            ],
        ),
        (
            "model-00002-of-00002.safetensors",
            vec![
                (QWEN_EMBEDDING, vec![2, 2]),
                (QWEN_PLE_VALUE, vec![2, 2]),
                (QWEN_FULL, vec![2, 2]),
                (QWEN_SHARED[1], vec![2, 2]),
                (QWEN_EXPERT[1], vec![2, 2, 2]),
                (QWEN_MTP, vec![2, 2]),
                (
                    "mtp.layers.0.mlp.shared_expert.down_proj.weight",
                    vec![2, 2],
                ),
                ("mtp.layers.0.mlp.experts.down_proj", vec![2, 2, 2]),
            ],
        ),
    ] {
        let mut entries = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape) in tensors {
            let start = payload.len();
            for i in 0..shape.iter().product::<usize>() {
                let value = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0][i];
                payload.extend(((value.to_bits() >> 16) as u16).to_le_bytes());
            }
            entries.insert(
                name.into(),
                json!({
                    "shape":shape, "dtype":"BF16", "data_offsets":[start,payload.len()]
                }),
            );
            index.insert(name.into(), json!(shard));
        }
        let mut header = serde_json::to_vec(&entries).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header);
        data.extend(payload);
        fs::write(snapshot.join(shard), data).unwrap();
    }
    fs::write(
        snapshot.join("config.json"),
        br#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2,"num_hidden_layers":2,"num_experts":2,"layer_types":["linear_attention","full_attention"],"mtp_num_hidden_layers":1,"ple_layer_ids":[2]}}"#,
    )
    .unwrap();
    fs::write(
        snapshot.join("model.safetensors.index.json"),
        json!({"weight_map": index}).to_string(),
    )
    .unwrap();
    fs::create_dir(snapshot.join("tokenizer-compat")).unwrap();
    fs::write(snapshot.join("tokenizer-compat/tokenizer.json"), "{}").unwrap();
    fixture_tree_pin(snapshot)
}

fn fixture_tree_pin(snapshot: &Path) -> String {
    use sha2::{Digest, Sha256};

    let paths = [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "tokenizer-compat/tokenizer.json",
    ];
    let mut tree = Sha256::new();
    for name in paths {
        let bytes = fs::read(snapshot.join(name)).unwrap();
        tree.update(format!(
            "{name}\0{}\0{:x}\n",
            bytes.len(),
            Sha256::digest(bytes)
        ));
    }
    format!("{:x}", tree.finalize())
}

#[test]
fn editor_dispatch_publishes_indexed_scratch_and_its_private_gguf_only_on_own_host() {
    let rig = Rig::new();
    let snapshot = rig.src.join("snapshot");
    let pin = synthetic_qwen_snapshot(&snapshot);
    let creds = rig.root.join("credentials");
    fs::create_dir(&creds).unwrap();
    fs::set_permissions(&creds, fs::Permissions::from_mode(0o700)).unwrap();
    let mut cfg: Value = serde_json::from_slice(&fs::read(&rig.b).unwrap()).unwrap();
    cfg["weight_editor_host"] = json!("b");
    cfg["engine_env"]["BREWERY_QWEN4_QUANTIZER_SHA256"] = json!("1".repeat(64));
    cfg["hf_publish"] =
        json!({"python":"/bin/false","token_file":creds.join("token"),"max_bytes":1048576});
    fs::write(&rig.b, cfg.to_string()).unwrap();
    let engine = cfg["engine"].as_str().unwrap();
    // Stub the independent GGUF converter and Hub transaction. The real
    // dispatcher and worker still prepare, resolve, run, and settle jobs.
    fs::write(engine, r#"#!/usr/bin/python3
import hashlib, json, pathlib, sys
j=json.load(sys.stdin)
i=j['inputs'][0]
if j['kind']=='convert':
    p=pathlib.Path.cwd()/'converted.gguf'
    p.write_bytes(b'fixture-gguf')
    print(json.dumps(dict(artifact=dict(kind='gguf',path=str(p),bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest()), file_verification=dict(status='passed'))))
elif j['kind']=='publish_hf':
    p=pathlib.Path(i['path'])
    if i['kind']=='hf':
        assert p.name=='brewery-private-hf-scratch' and (p/'model.safetensors.index.json').is_file()
    else:
        assert p.read_bytes()==b'fixture-gguf'
    o=j['options']
    files=[dict(path='README.md',bytes=1,sha256='a'*64,git_oid='b'*40,lfs_sha256=None),
           dict(path='weights.gguf' if i['kind']=='gguf' else 'weights.safetensors',
                bytes=1,sha256='c'*64,git_oid='b'*40,lfs_sha256='c'*64)]
    print(json.dumps(dict(kind='publish_hf',repo_id=o['repo_id'],model_id=i['id'],
        source_sha256=o['source_sha256'],commit='1'*40,verified=True,files=files,
        operator=o['operator'],runtime_check=None,override_reason=o['override_reason'],
        provenance=None,release_qualified=False)))
else:
    sys.exit(2)
"#).unwrap();
    fs::set_permissions(engine, fs::Permissions::from_mode(0o700)).unwrap();
    let source = json!({"id":"library","host":"b","path":snapshot,"kind":"hf"});
    let mut indexed = source.clone();
    indexed["id"] = json!("indexed-producer");
    indexed["indexed_scratch_gguf_source"] = json!(pin);
    let start = |id: &str, body: Value| {
        let response = rig.dispatch("start", id, Some(&body));
        assert_ne!(response["state"], "failed", "{response}");
        rig.wait(id, "succeeded")
    };
    start(
        "indexed-producer",
        json!({"kind":"scratch_indexed_hf","inputs":[source],"options":{"parent_sha256":pin}}),
    );
    let converted = start(
        "private-convert",
        json!({
            "kind":"convert","inputs":[indexed],"options":{"output_format":"gguf","gguf_type":"BF16"}
        }),
    );
    let publish = |kind: &str, producer: &str, digest: &Value, host: &str| {
        json!({
            "kind":"publish_hf","inputs":[{"id":"indexed-producer","host":host,"path":snapshot,"kind":kind}],
            "options":{"repo_id":"owner/model","source_sha256":digest,"operator":"fixture",
                       "producer":producer,"override_reason":"Fixture check"}
        })
    };
    let result = start(
        "publish-indexed",
        publish("hf", "indexed-producer", &json!(pin), "b"),
    );
    assert_eq!(result["result"]["verified"], true);
    let gguf = &converted["result"]["artifact"]["sha256"];
    let result = start(
        "publish-private-gguf",
        publish("gguf", "private-convert", gguf, "b"),
    );
    assert_eq!(result["result"]["verified"], true);
    let reject = |action, id, host| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
        command
            .env("BREWERY_DISPATCH_CONFIG", &rig.dispatch)
            .args([action, "b", id]);
        let (status, reply) = output_with_status(
            command,
            Some(&publish("hf", "indexed-producer", &json!(pin), host)),
        );
        // A transport-shape denial exits nonzero; a policy denial is a
        // recorded failed reply.
        assert!(!status.success() || reply["error"].is_string(), "{reply}");
        assert_eq!(reply["state"], "failed");
    };
    reject("start", "publish-wrong-host", "a");
    reject("transfer", "publish-transfer", "b");
    cfg.as_object_mut().unwrap().remove("hf_publish");
    fs::write(&rig.b, cfg.to_string()).unwrap();
    reject("start", "publish-disabled", "b");
}

#[test]
fn direction_model_verifies_indexed_qwen4_snapshot_on_the_source_worker() {
    use std::os::unix::fs::DirBuilderExt;

    let rig = Rig::new();
    fs::DirBuilder::new()
        .mode(0o700)
        .create(rig.root.join("b"))
        .unwrap();
    let snapshot = rig.src.join("snapshot");
    let pin = synthetic_qwen_snapshot(&snapshot);
    for cache in [".cache/huggingface", "__pycache__"] {
        fs::create_dir_all(snapshot.join(cache)).unwrap();
        fs::write(snapshot.join(cache).join("untracked"), b"local metadata").unwrap();
    }
    let verify = |pin: &str| {
        rig.dispatch(
            "direction-model",
            "fixture",
            Some(&json!({"path":snapshot,"kind":"hf","sha256":pin})),
        )
    };
    assert_eq!(verify(&pin), json!({"hidden_size":2,"layer_count":2}));
    assert_eq!(verify(&"0".repeat(64)), Value::Null);
    fs::write(snapshot.join("extra.txt"), b"unattested file").unwrap();
    assert_eq!(verify(&pin), Value::Null);
    fs::remove_file(snapshot.join("extra.txt")).unwrap();

    let index = snapshot.join("model.safetensors.index.json");
    let mut value: Value = serde_json::from_slice(&fs::read(&index).unwrap()).unwrap();
    value["weight_map"][QWEN_LINEAR] = json!("model-00002-of-00002.safetensors");
    fs::write(index, serde_json::to_vec(&value).unwrap()).unwrap();
    assert_eq!(verify(&fixture_tree_pin(&snapshot)), Value::Null);
}

#[test]
fn indexed_scratch_edits_bf16_residual_writers_and_restores_parent() {
    use std::os::unix::fs::DirBuilderExt;

    let rig = Rig::new();
    fs::DirBuilder::new()
        .mode(0o700)
        .create(rig.root.join("b"))
        .unwrap();
    let snapshot = rig.src.join("snapshot");
    let pin = synthetic_qwen_snapshot(&snapshot);
    fs::create_dir_all(snapshot.join(".cache/huggingface")).unwrap();
    fs::write(snapshot.join(".cache/huggingface/upload.lock"), "untracked").unwrap();
    let backing = rig.root.join("brewery-private-hf-scratch");
    fs::DirBuilder::new().mode(0o700).create(&backing).unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&rig.b).unwrap()).unwrap();
    config["weight_editor_host"] = json!("b");
    config["indexed_scratch_root"] = json!(backing);
    config["engine_env"]["BREWERY_QWEN4_QUANTIZER_SHA256"] = json!("1".repeat(64));
    fs::write(&rig.b, config.to_string()).unwrap();
    let submit = |id: &str, options: Value| {
        let wire = json!({"kind":"scratch_indexed_hf","options":options,
            "inputs":[{"id":"source","host":"b","path":snapshot,"kind":"hf"}]});
        let response = rig.dispatch("start", id, Some(&wire));
        assert_ne!(response["state"], "failed", "{response}");
        let until = Instant::now() + Duration::from_secs(12);
        loop {
            let r = rig.dispatch("status", id, None);
            if r["state"] == "succeeded" {
                return r["result"]["report"].clone();
            }
            assert_ne!(r["state"], "failed", "{r}");
            assert!(Instant::now() < until, "{r}");
            thread::sleep(Duration::from_millis(25));
        }
    };
    let copy = submit("snapshot-copy", json!({"parent_sha256":pin}));
    assert_eq!(copy["revision_sha256"], pin);
    let edit = submit(
        "snapshot-edit",
        json!({"parent_sha256":pin,"producer":"snapshot-copy",
        "edit":{"direction":[1.,0.],"settings":{"first_layer":0,"last_layer":0,
        "kernel":{"shape":"flat","peak":0,"width":1.,"min_weight":0.},"variant":"plain","alpha":1.}}}),
    );
    assert_eq!(edit["delta"]["changed_tensors"], 3);
    let child_path = backing.join("snapshot-edit/brewery-private-hf-scratch");
    let changed = child_path.join("model-00001-of-00002.safetensors");
    let unchanged = child_path.join("model-00002-of-00002.safetensors");
    let tensor = |path: &Path, key: &str| {
        let data = fs::read(path).unwrap();
        let offset = 8 + u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&data[8..offset]).unwrap();
        let range = &header[key]["data_offsets"];
        data[offset + range[0].as_u64().unwrap() as usize
            ..offset + range[1].as_u64().unwrap() as usize]
            .chunks_exact(2)
            .map(|v| u16::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    assert_eq!(tensor(&changed, QWEN_LINEAR), [0, 0, 0x4040, 0x4080]);
    assert_eq!(tensor(&changed, QWEN_SHARED[0]), [0, 0, 0x4040, 0x4080]);
    assert_eq!(
        tensor(&changed, QWEN_EXPERT[0]),
        [0, 0, 0x4040, 0x4080, 0, 0, 0x40e0, 0x4100]
    );
    assert_eq!(
        fs::read(&unchanged).unwrap(),
        fs::read(snapshot.join(unchanged.file_name().unwrap())).unwrap()
    );
    assert_eq!(fixture_tree_pin(&snapshot), pin);
    assert_eq!(fixture_tree_pin(&child_path), edit["revision_sha256"]);
    let prepare_gguf = |id: &str, producer: &str, pin: &Value| {
        let job = json!({
            "kind":"inspect","options":{"output_format":"gguf","gguf_type":"BF16"},
            "inputs":[{"id":producer,"host":"b","path":snapshot,"kind":"hf",
              "indexed_scratch_gguf_source":pin}]
        });
        testrpc_prepare(&rig, id, job)
    };
    assert_eq!(
        prepare_gguf("snapshot-gguf", "snapshot-edit", &edit["revision_sha256"])["ok"]["state"],
        "queued"
    );
    assert_eq!(
        prepare_gguf("snapshot-wrong-pin", "snapshot-edit", &json!(pin))["ok"]["state"],
        "failed"
    );
    assert_eq!(
        prepare_gguf(
            "snapshot-wrong-producer",
            "missing",
            &edit["revision_sha256"]
        )["ok"]["state"],
        "failed"
    );
    assert!(!child_path.join(".cache").exists());
    assert_eq!(
        fs::read(child_path.join("tokenizer-compat/tokenizer.json")).unwrap(),
        b"{}"
    );
    let attenuated = submit(
        "snapshot-edit-full",
        json!({"parent_sha256":pin,"producer":"snapshot-copy",
            "edit":{"direction":[1.,0.],"settings":{"first_layer":1,"last_layer":2,
            "kernel":{"shape":"triangle","peak":1,"width":2.,"min_weight":0.},"variant":"plain","alpha":0.5}}}),
    );
    assert_eq!(attenuated["delta"]["changed_tensors"], 6);
    let full_shard = backing
        .join("snapshot-edit-full/brewery-private-hf-scratch")
        .join(unchanged.file_name().unwrap());
    assert_eq!(
        tensor(&full_shard, QWEN_FULL),
        [0x3f00, 0x3f80, 0x4040, 0x4080]
    );
    assert_eq!(
        tensor(&full_shard, QWEN_MTP),
        [0x3f40, 0x3fc0, 0x4040, 0x4080]
    );
    assert_eq!(
        tensor(&full_shard, QWEN_EMBEDDING),
        [0x3f80, 0x4000, 0x4040, 0x4080]
    );
    let restored = submit(
        "snapshot-revert",
        json!({
            "parent_sha256":edit["revision_sha256"],"producer":"snapshot-edit","revert":true
        }),
    );
    let restored_path = backing.join("snapshot-revert/brewery-private-hf-scratch");
    assert_eq!(restored["revision_sha256"], pin);
    assert_eq!(fixture_tree_pin(&restored_path), pin);
    let embedded = submit(
        "snapshot-embedding-edit",
        json!({"parent_sha256":pin,"producer":"snapshot-copy",
            "edit":{"direction":[1.,0.],"include_embeddings":true,
            "settings":{"first_layer":0,"last_layer":1,
            "kernel":{"shape":"flat","peak":0,"width":1.,"min_weight":0.},"variant":"plain","alpha":1.}}}),
    );
    assert_eq!(embedded["delta"]["changed_tensors"], 8);
    let edited_shard = backing
        .join("snapshot-embedding-edit/brewery-private-hf-scratch")
        .join(unchanged.file_name().unwrap());
    assert_eq!(
        tensor(&edited_shard, QWEN_EMBEDDING),
        [0, 0x4000, 0, 0x4080]
    );
    assert_eq!(
        tensor(&edited_shard, QWEN_PLE_VALUE),
        [0, 0, 0x4040, 0x4080]
    );
    let restored = submit(
        "snapshot-embedding-revert",
        json!({"parent_sha256":embedded["revision_sha256"],"producer":"snapshot-embedding-edit","revert":true}),
    );
    assert_eq!(restored["revision_sha256"], pin);
    assert_eq!(
        fixture_tree_pin(&backing.join("snapshot-embedding-revert/brewery-private-hf-scratch")),
        pin
    );
    // A rotation search frees a finished tree; a queued reader keeps one.
    let purge = |id: &str| {
        rig.dispatch(
            "storage",
            "campaign",
            Some(&json!({"op":"purge","id":id,"kind":"tree"})),
        )
    };
    assert_eq!(purge("snapshot-edit")["reply"], "refused");
    assert_eq!(fixture_tree_pin(&child_path), edit["revision_sha256"]);
    // An edit names its private parent in options.producer, not in inputs.
    let reader = rig.root.join("b/jobs/reader");
    fs::create_dir(&reader).unwrap();
    fs::write(
        reader.join("state.json"),
        json!({"job":{"kind":"scratch_indexed_hf",
                "inputs":[{"id":"source","host":"b","path":snapshot,"kind":"hf"}],
                "options":{"parent_sha256":pin,"producer":"snapshot-edit-full"}},
            "action":"start","cancel":false,"inputs":{},"pins":[],
            "reply":{"state":"queued","progress":""}})
        .to_string(),
    )
    .unwrap();
    assert_eq!(purge("snapshot-edit-full")["reply"], "refused");
    fs::remove_dir_all(&reader).unwrap();
    let delta = backing.join("snapshot-edit-full/indexed-delta.bin");
    assert!(delta.is_file());
    let freed = purge("snapshot-edit-full");
    assert_eq!(freed["reply"], "purged", "{freed}");
    assert!(freed["data"]["bytes"].as_u64().unwrap() > 0);
    assert!(!full_shard.exists() && edited_shard.exists());
    // The delta holds the original bytes of each changed tensor.
    assert!(!delta.exists());
    assert!(
        rig.root
            .join("b/jobs/snapshot-edit-full/state.json")
            .is_file()
    );
    assert_eq!(fixture_tree_pin(&snapshot), pin, "the Library files stay");
}

fn testrpc_prepare(rig: &Rig, id: &str, job: Value) -> Value {
    rig.rpc_raw(
        &serde_json::to_value(Rpc::Prepare {
            id: id.into(),
            action: "start".into(),
            job: serde_json::from_value(job).unwrap(),
        })
        .unwrap(),
    )
}

#[test]
fn hgn_edit_grant_is_bound_to_job_host_path_and_parent() {
    use brewery_worker::hgn_edit as edit;
    let t = Rig::new();
    let key = t.root.join("hgn-key");
    fs::write(&key, [42; 32]).unwrap();
    fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).unwrap();
    let wrap = t.root.join("build-wrapper");
    fs::write(&wrap, "#!/bin/sh\nshift\nexec \"$@\"\n").unwrap();
    fs::set_permissions(&wrap, fs::Permissions::from_mode(0o700)).unwrap();
    let root = t.root.join("b");
    fs::create_dir(&root).unwrap();
    fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
    let mut cfg: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    cfg["hgn_edit"] = json!({"host":"b","grant_key_file":key,"build_admission":wrap});
    fs::write(&t.b, cfg.to_string()).unwrap();
    fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
    let path = t.src.join("source.hgn");
    fs::write(&path, b"fixture source").unwrap();
    let source = json!({"id":"model","host":"b","kind":"hgn-v2","path":path});
    let native = edit::Request {
        parent_sha256: "a".repeat(64),
        producer: None,
        first_layer: 0,
        last_layer: 0,
        direction: vec![1., 0.],
    };
    let input = serde_json::from_value(source.clone()).unwrap();
    let grant = edit::grant("native-edit", &input, native.clone(), &[42; 32]).unwrap();
    let prepare = |id: &str, action: &str, source: &Value, grant: &str| {
        let job = json!({"kind":edit::JOB,"inputs":[source],"options":{(edit::GRANT):grant}});
        t.rpc_raw(
            &serde_json::to_value(Rpc::Prepare {
                id: id.into(),
                action: action.into(),
                job: serde_json::from_value(job).unwrap(),
            })
            .unwrap(),
        )
    };
    assert!(prepare("other-id", "start", &source, &grant)["error"].is_string());
    assert!(prepare("native-edit", "transfer", &source, &grant)["error"].is_string());
    assert!(prepare("native-edit", "start", &source, "tampered")["error"].is_string());
    let mut substitute = source.clone();
    substitute["path"] = json!(t.src.join("other.hgn"));
    assert!(prepare("native-edit", "start", &substitute, &grant)["error"].is_string());
    assert_eq!(
        prepare("native-edit", "start", &source, &grant)["ok"]["state"],
        "queued"
    );
    let resolve = |input| {
        serde_json::to_value(Rpc::Resolve {
            id: "native-edit".into(),
            index: 0,
            input,
            bundle: None,
        })
        .unwrap()
    };
    assert!(t.rpc_raw(&resolve(serde_json::from_value(substitute).unwrap()))["error"].is_string());
    assert_eq!(t.rpc_raw(&resolve(input))["ok"], source);
    let mut bad_producer = native;
    bad_producer.producer = Some("native-edit".into());
    let grant = edit::grant(
        "descendant",
        &serde_json::from_value(source.clone()).unwrap(),
        bad_producer,
        &[42; 32],
    )
    .unwrap();
    assert_eq!(
        prepare("descendant", "start", &source, &grant)["ok"]["state"],
        "failed"
    );
}

#[test]
fn strata_prepare_does_not_write_outside_worker_job_scope() {
    let t = Rig::new();
    let source = t.src.join("tiny.strata");
    fs::write(&source, b"synthetic").unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["scratch_access"] = json!({
        "job_id":"scoped-job","paths":{(source.to_str().unwrap()):"a".repeat(64)}
    });
    fs::write(&t.b, config.to_string()).unwrap();
    fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();

    for (kind, outside) in [
        ("strata_inspect", "outside-inspect"),
        ("strata_verify", "outside-verify"),
    ] {
        let job = json!({"kind":kind,"inputs":[{"host":"b","kind":"strata","path":source}]});
        let reply = testrpc_prepare(&t, outside, job);
        assert!(
            !t.root.join("b/jobs").join(outside).exists(),
            "{kind}: {reply}"
        );
        assert_eq!(reply["error"], "scratch worker config is scoped to one job");
    }
    let job =
        json!({"kind":"strata_inspect","inputs":[{"host":"b","kind":"strata","path":source}]});
    let denied = testrpc_prepare(&t, "scoped-job", job.clone());
    assert_eq!(denied["ok"]["state"], "failed", "{denied}");
    assert_eq!(testrpc_prepare(&t, "scoped-job", job), denied);
    assert!(t.root.join("b/jobs/scoped-job/state.json").is_file());
}

#[test]
fn scratch_grant_is_job_scoped_exact_and_verified_before_use() {
    let t = Rig::new();
    let private = t.root.join("private");
    fs::create_dir(&private).unwrap();
    let model = private.join("pinned.gguf");
    let other = private.join("other.gguf");
    fs::write(&model, b"abc").unwrap();
    fs::write(&other, b"abc").unwrap();
    let pin = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let mut cfg: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    cfg["engine_env"] = json!({"BREWERY_LANTERNFISH_TRACE":"/unused-in-fixture",
        "BREWERY_LANTERNFISH_TRACE_LIB_DIR":"/fixture-libs"});
    cfg["scratch_access"] =
        json!({"job_id":"private-trace","paths":{(model.to_str().unwrap()):pin}});
    fs::write(&t.b, cfg.to_string()).unwrap();
    fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
    let input = |path: &Path| json!({"host":"b","path":path,"kind":"gguf","id":"scratch"});
    let prepare = |id, kind, path: &Path| {
        let job = if kind == "trace" {
            json!({"kind":kind,"inputs":[input(path)],"prompt":"test",
                "options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":1,
                           "byte_cap":65536,"retain_jobs":1,"expected_model_sha256":pin}})
        } else {
            json!({"kind":kind,"inputs":[input(path)]})
        };
        t.rpc_raw(&json!({"op":"prepare","id":id,"action":"start","job":job}))
    };
    let resolve =
        |id, path: &Path| t.rpc_raw(&json!({"op":"resolve","id":id,"index":0,"input":input(path)}));
    assert!(t.rpc_raw(&json!({"op":"describe","input":input(&model)}))["error"].is_string());
    prepare("normal", "unrelated", &model);
    assert!(resolve("normal", &model)["error"].is_string());
    prepare("another-trace", "trace", &model);
    assert!(resolve("another-trace", &model)["error"].is_string());
    assert_eq!(
        prepare("private-trace", "trace", &model)["ok"]["state"],
        "queued"
    );
    assert!(resolve("private-trace", &other)["error"].is_string());
    fs::write(&model, b"bad").unwrap();
    assert!(
        resolve("private-trace", &model)["error"]
            .as_str()
            .is_some_and(|e| e.contains("scratch input SHA-256 mismatch"))
    );
    fs::write(&model, b"abc").unwrap();
    let resolved = resolve("private-trace", &model);
    assert_eq!(resolved["ok"]["sha256"], pin, "{resolved}");
    assert_eq!(resolved["ok"]["files"].as_array().unwrap().len(), 1);
    fs::write(&model, b"changed after resolve").unwrap();
    assert_eq!(
        t.rpc_raw(&json!({"op":"start","id":"private-trace"}))["ok"]["state"],
        "queued"
    );
    let failed = t.wait("private-trace", "failed");
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("scratch input SHA-256 mismatch")
    );
    assert!(!t.root.join("b/jobs/private-trace/work").exists());
}

#[test]
fn rocm_scratch_edit_uses_admission_and_reports_invisible_device() {
    let t = Rig::new();
    let gguf = t.root.join("private.gguf");
    let safe = t.root.join("private.safetensors");
    for path in [&gguf, &safe] {
        fs::write(path, b"abc").unwrap();
    }
    let pin = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let admitting = t.root.join("gpu-admission");
    fs::write(
        &admitting,
        "#!/bin/sh\nset -eu\n[ \"$1\" = --wait ] && [ \"$2\" = -- ]\nshift 2\ntouch admitted\nexec \"$@\"\n",
    )
    .unwrap();
    fs::set_permissions(&admitting, fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(
        t.root.join("engine"),
        r#"#!/bin/sh
set -eu
test -f admitted
test "$BREWERY_ALLOW_GPU_LOAD" = 1
test "$BREWERY_LANTERNFISH_EDIT_ROCM" = /fixture-rocm
test "$BREWERY_LANTERNFISH_EDIT_ROCM_LIB_DIR" = /fixture-rocm-libs
test "$HIP_VISIBLE_DEVICES" = 99
test "$ROCR_VISIBLE_DEVICES" = 0
test -z "${CUDA_VISIBLE_DEVICES+x}"
test -z "${BREWERY_LANTERNFISH_EDIT_CUDA+x}"
printf 'brewery-engine: Lanternfish locate-then-edit failed: ROCm backend unavailable: no device\n' >&2
exit 2
"#,
    )
    .unwrap();
    let mut cfg: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    cfg["admission"] = json!(admitting);
    cfg["engine_env"] = json!({
        "BREWERY_ALLOW_GPU_LOAD":"1", "BREWERY_LANTERNFISH_EDIT_ROCM":"/fixture-rocm",
        "BREWERY_LANTERNFISH_EDIT_ROCM_LIB_DIR":"/fixture-rocm-libs",
        "HIP_VISIBLE_DEVICES":"99", "ROCR_VISIBLE_DEVICES":"0",
        "CUDA_VISIBLE_DEVICES":"7", "BREWERY_LANTERNFISH_EDIT_CUDA":"/must-not-pass"
    });
    cfg["scratch_access"] = json!({"job_id":"rocm-edit","paths":{
        (gguf.to_str().unwrap()):pin,(safe.to_str().unwrap()):pin
    }});
    fs::write(&t.b, cfg.to_string()).unwrap();
    fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
    let response = t.dispatch(
        "start",
        "rocm-edit",
        Some(&json!({
            "kind":"scratch_locate_edit",
            "inputs":[{"host":"b","path":gguf,"kind":"gguf","id":"parent"},
                      {"host":"b","path":safe,"kind":"safetensors","id":"parent"}],
            "options":{"method":"rome","backend":"rocm","layers":[0],
                "facts":[{"subject":"Alice","prompt":"{} lives in","target":"Paris"}]}
        })),
    );
    assert_eq!(response["state"], "queued", "{response}");
    let failed = t.wait("rocm-edit", "failed");
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("check that the worker has a visible ROCm GPU"),
        "{failed}"
    );
    assert!(failed.get("result").is_none(), "{failed}");
}

#[test]
fn scratch_conversion_outputs_never_become_worker_sources() {
    let t = Rig::new();
    fs::write(
        t.root.join("engine"),
        r#"#!/usr/bin/python3
import hashlib, json, pathlib, sys
j = json.load(sys.stdin)
assert j["kind"] == "scratch_gguf"
p = pathlib.Path.cwd() / "converted.gguf"
data = b"GGUF"
p.write_bytes(data)
print(json.dumps(dict(kind="convert", output_format="gguf", gguf_type="BF16",
    inputs=j["inputs"], file_verification={"status":"passed"},
    artifact=dict(path=str(p), kind="gguf", bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))))
"#,
    ).unwrap();
    let private = t.root.join("private.safetensors");
    fs::write(&private, b"abc").unwrap();
    let mut cfg: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    cfg["engine_env"] = json!({"BREWERY_GGUF_SAFETENSORS":"1",
        "BREWERY_GGUF_QUANTIZER":"/unused","BREWERY_GGUF_HF_EXPORTER":"/unused"});
    cfg["scratch_access"] = json!({"job_id":"scratch-export",
        "paths":{(private.to_str().unwrap()):"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}});
    fs::write(&t.b, cfg.to_string()).unwrap();
    fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(t.src.join("config.json"), "{}").unwrap();
    let reply = t.dispatch(
        "start",
        "scratch-export",
        Some(&json!({
            "kind":"scratch_gguf","inputs":[{"host":"b","path":private,"kind":"safetensors"},
                                           {"host":"b","path":t.src,"kind":"assets"}],
            "options":{"output_format":"gguf","gguf_type":"BF16"}
        })),
    );
    assert_eq!(reply["state"], "queued", "{reply}");
    let receipt = t.wait("scratch-export", "succeeded");
    assert_eq!(receipt["result"]["kind"], "convert");
    let out = &receipt["result"]["artifact"]["path"];
    assert!(Path::new(out.as_str().unwrap()).is_file());
    assert_eq!(
        t.rpc_raw(&json!({"op":"stat","path":t.src}))["ok"],
        json!({"state":"outside_roots"})
    );
    // Test ordinary RPCs under the same worker state, without the grant config.
    cfg.as_object_mut().unwrap().remove("scratch_access");
    fs::write(&t.b, cfg.to_string()).unwrap();
    let input = json!({"host":"b","path":out,"kind":"gguf"});
    assert!(t.rpc_raw(&json!({"op":"describe","input":input}))["error"].is_string());
    assert_eq!(
        t.rpc_raw(&json!({"op":"stat","path":out}))["ok"],
        json!({"state":"outside_roots"})
    );
    let reply = t.dispatch(
        "start",
        "ordinary",
        Some(&json!({"kind":"unrelated","inputs":[input]})),
    );
    assert_eq!(reply["state"], "failed", "{reply}");
}

#[test]
fn private_circuit_admits_only_its_granted_gguf_digest() {
    let t = Rig::new();
    let private = t.root.join("private.gguf");
    let pin = "c".repeat(64);
    let mut cfg: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    cfg["engine_env"] = json!({
        "BREWERY_LANTERNFISH_SENSITIVITY_PIN":"/fixture-runtime",
        "BREWERY_LANTERNFISH_SENSITIVITY_MANIFEST_SHA256":"a".repeat(64)
    });
    let mut prepare = |id: &str, model: &Path, sha: &str| {
        cfg["scratch_access"] = json!({"job_id":id,"paths":{(private.to_str().unwrap()):pin}});
        fs::write(&t.b, cfg.to_string()).unwrap();
        fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
        t.rpc_raw(&json!({
            "op":"prepare", "id":id, "action":"start", "job":{
                "kind":"circuit","inputs":[{"host":"b","path":model,"kind":"gguf"}],
                "options":{"model_sha256":sha,"clean_prompt":"clean","corrupt_prompt":"corrupt",
                "target_id":1,"contrast_id":2,"layers":[0],"positions":[0],
                "roles":["l_out"],"top_k":1}
            }
        }))
    };
    // A matching input passes preparation without having to run Lanternfish.
    let admitted = prepare("private-circuit", &private, &pin);
    assert_eq!(admitted["ok"]["state"], "queued", "{admitted}");
    assert_eq!(
        prepare("wrong-pin", &private, &"d".repeat(64))["ok"]["state"],
        "failed"
    );
    assert_eq!(
        prepare("wrong-path", &t.src.join("other.gguf"), &pin)["ok"]["state"],
        "failed"
    );
}

#[test]
fn trace_worker_publishes_slices_rejects_corruption_and_prunes_only_traces() {
    let t = Rig::new();
    let mut cfg: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    cfg["engine_env"] = json!({"BREWERY_LANTERNFISH_TRACE":"/unused-in-fixture",
        "BREWERY_LANTERNFISH_TRACE_LIB_DIR":"/fixture-libs"});
    fs::write(&t.b, cfg.to_string()).unwrap();
    fs::write(
        t.root.join("engine"),
        r#"#!/usr/bin/python3
import hashlib, json, os, pathlib, struct, sys
job = json.load(sys.stdin)
if job["kind"] != "trace":
    pathlib.Path("unrelated-artifact").write_text("keep")
    print('{"completed":true}')
    sys.exit()
assert os.environ["BREWERY_LANTERNFISH_TRACE_LIB_DIR"] == "/fixture-libs"
src = job["inputs"][0]
spec = {key: job["options"][key] for key in ["layers", "roles", "positions", "top_k", "byte_cap"]}
path = pathlib.Path("trace/0")
path.mkdir(parents=True)
b = struct.pack("<f", 1)
sha = lambda data: hashlib.sha256(data).hexdigest()
leaf = "tensor-000000.f32"
(path / leaf).write_bytes(b if job["prompt"] != "corrupt" else b"NOPE")
manifest = dict(schema_version=1, kind="trace", model={"path":src["path"],"arch":"test"},
                spec=spec, tokens=[{"position":0,"token_id":3}], missing=[], interventions=[],
                tensors=[dict(layer=0, role="l_out", position=0, node="l_out-0", file=leaf,
                              shape=[1], dtype="f32_le", bytes=4, sha256=sha(b))],
                model_logits=[{"position":0,"top":[{"token_id":7,"logit":2.0}]}],
                logit_lens=[{"layer":0,"position":0,"top":[{"token_id":8,"logit":3.0}]}])
data = json.dumps(manifest).encode()
(path / "manifest.json").write_bytes(data)
size = len(data) + len(b)
print(json.dumps(dict(kind="trace",schema_version=1,model_id=src["id"],model_sha256=src["sha256"],
    lanternfish_commit="0ea30b37729a136a76b8412e7ad1ec91bd7de9b5",
    executable_sha256="0e4ca38c55a9afa0436eeadd06e89bf295eb201b986dd2f40305f95d3a61e46f",
    bytes=size,prompts=[dict(bytes=size,manifest_sha256=sha(data))])))
"#,
    )
    .unwrap();
    let src = t.src.join("source.gguf");
    fs::write(&src, b"GGUF").unwrap();
    t.dispatch(
        "start",
        "non-trace",
        Some(&json!({"kind":"unrelated","inputs":[]})),
    );
    t.wait("non-trace", "succeeded");
    let submit =
        |id, prompt| {
            t.dispatch("start", id, Some(&json!({
        "kind":"trace","inputs":[{"host":"b","path":src,"kind":"gguf","id":"v1"}],
        "prompt":prompt,"options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":1,
            "byte_cap":65536,"retain_jobs":1}
    })))
        };
    submit("trace-old", "test");
    t.wait("trace-old", "succeeded");
    let wrong_revision = t.dispatch(
        "start",
        "trace-wrong-revision",
        Some(&json!({
            "kind":"trace","inputs":[{"host":"b","path":src,"kind":"gguf","id":"v1"}],
            "prompt":"test","options":{"layers":[0],"roles":["l_out"],"positions":[0],"top_k":1,
                "byte_cap":65536,"retain_jobs":1,"expected_model_sha256":"0".repeat(64)}
        })),
    );
    assert_eq!(wrong_revision["state"], "failed");
    assert!(
        wrong_revision["error"]
            .as_str()
            .unwrap()
            .contains("model SHA-256 mismatch"),
        "{wrong_revision}"
    );
    assert!(!t.root.join("b/jobs/trace-wrong-revision/work").exists());
    let summary = t.dispatch("trace-read", "trace-old", Some(&json!({"view":"manifest"})));
    assert_eq!(summary["data"]["tensor_count"], 1);
    assert!(summary["data"]["model"].get("path").is_none());
    let tensor = t.dispatch(
        "trace-read",
        "trace-old",
        Some(&json!(
        {"view":"tensor","layer":0,"role":"l_out","start":0,"end":1})),
    );
    assert_eq!(tensor["data"]["rows"][0]["data_base64"], "AACAPw==");
    for (view, token) in [("logit_lens", 8), ("model_logits", 7)] {
        let value = t.dispatch("trace-read", "trace-old", Some(&json!({"view":view})));
        assert_eq!(value["data"]["rows"][0]["top"][0]["token_id"], token);
    }
    let slice = json!({"view":"diff_input","start":0,"end":1});
    let joined = t.dispatch("trace-read", "trace-old", Some(&slice));
    let data = joined["data"].clone();
    assert_eq!(data["tensors"][0]["data_base64"], "AACAPw==");
    assert_eq!(data["model_logits"][0]["top"][0]["token_id"], 7);
    let diff = brewery_worker::trace::diff::compare(data.clone(), data).unwrap();
    assert_eq!(
        serde_json::to_value(diff).unwrap()["activations"][0]["l2"],
        0.
    );
    submit("trace-corrupt", "corrupt");
    assert!(
        t.wait("trace-corrupt", "failed")["error"]
            .as_str()
            .unwrap()
            .contains("SHA-256")
    );
    assert!(!t.root.join("b/jobs/trace-corrupt/work").exists());
    assert!(!t.root.join("b/trace-results/trace-corrupt").exists());

    submit("trace-new", "test");
    t.wait("trace-new", "succeeded");
    assert_eq!(
        t.dispatch("trace-read", "trace-old", Some(&json!({"view":"manifest"}))),
        json!({"status":"missing"})
    );
    assert_eq!(
        t.dispatch("trace-read", "trace-old", Some(&slice)),
        json!({"status":"missing"})
    );
    t.wait("trace-old", "succeeded");
    assert!(
        t.root
            .join("b/jobs/non-trace/work/unrelated-artifact")
            .is_file()
    );
}

#[test]
fn stat_reports_model_paths_without_following_symlinks_or_reading_private_state() {
    let t = Rig::new();
    let model = t.src.join("model.gguf");
    let private = t.root.join("private");
    fs::write(&model, b"1234567").unwrap();
    fs::write(&private, b"not model data").unwrap();
    symlink(&private, t.src.join("escape")).unwrap();
    let published = t.root.join("b/jobs/job-id/work/output.gguf");
    fs::create_dir_all(published.parent().unwrap()).unwrap();
    fs::set_permissions(t.root.join("b"), fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(&published, b"123").unwrap();
    let publication_record = t.root.join("b/jobs/job-id/state.json");
    fs::write(
        &publication_record,
        json!({"action":"start","reply":{"state":"succeeded","result":{"artifact":{"path":published}}}})
            .to_string(),
    )
    .unwrap();
    for (path, reply) in [
        (model, json!({"state":"file","bytes":7})),
        (t.src.clone(), json!({"state":"directory"})),
        (t.src.join("missing.gguf"), json!({"state":"missing"})),
        (t.src.join("escape"), json!({"state":"outside_roots"})),
        (t.src.join("../private"), json!({"state":"outside_roots"})),
        (private, json!({"state":"outside_roots"})),
        (published.clone(), json!({"state":"file","bytes":3})),
        (publication_record, json!({"state":"outside_roots"})),
        (
            published.with_file_name("other.gguf"),
            json!({"state":"outside_roots"}),
        ),
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
        cmd.env("BREWERY_DISPATCH_CONFIG", &t.dispatch)
            .args(["stat", "b"]);
        assert_eq!(output(cmd, Some(&json!({"path":path}))), reply, "{path:?}");
    }
    fs::remove_file(&published).unwrap();
    assert_eq!(
        t.rpc_raw(&json!({"op":"stat","path":published}))["ok"],
        json!({"state":"missing"})
    );
}

#[test]
fn stat_requires_a_directory_for_paths_with_directory_suffixes() {
    let t = Rig::new();
    let model = t.src.join("model.safetensors");
    fs::write(&model, b"weights").unwrap();
    for (path, state) in [
        (
            model.display().to_string(),
            json!({"state":"file","bytes":7}),
        ),
        (format!("{}/.", model.display()), json!({"state":"missing"})),
        (format!("{}/", model.display()), json!({"state":"missing"})),
        (
            format!("{}/.", t.src.display()),
            json!({"state":"directory"}),
        ),
    ] {
        let reply = t.rpc_raw(&json!({"op":"stat","path":path}));
        assert_eq!(reply["ok"], state, "{path}");
    }
}

#[test]
fn pinned_hf_resolution_passes_expected_manifest_without_reading_model_payloads() {
    let t = Rig::new();
    let (_, _) = pinned_fixture(&t);
    // Same-size substitution: this is not proof of integrity. The worker
    // hands off the expected manifest, and the engine must verify the bytes.
    fs::write(t.src.join("model.safetensors"), b"wrong").unwrap();
    use std::os::{
        fd::{AsRawFd, FromRawFd},
        unix::ffi::OsStrExt,
    };
    let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    assert!(fd >= 0);
    let watch = unsafe { fs::File::from_raw_fd(fd) };
    for name in ["config.json", "model.safetensors"] {
        let path = std::ffi::CString::new(t.src.join(name).as_os_str().as_bytes()).unwrap();
        assert!(
            unsafe { libc::inotify_add_watch(watch.as_raw_fd(), path.as_ptr(), libc::IN_ACCESS) }
                >= 0
        );
    }

    let actual = resolve_input(&t, "pinned", "start", "inspect", 0, pinned_input(&t, "hf"));
    assert_eq!(
        actual["ok"]["integrity_basis"], "pinned_publication",
        "{actual}"
    );
    assert_eq!(actual["ok"]["bundle_sha256"], PINNED_FIXTURE_TREE);
    assert_eq!(actual["ok"]["bytes"], 10);
    assert_eq!(
        actual["ok"]["files"],
        json!([
            {"path":"config.json","bytes":5,"sha256":PINNED_CONFIG_HASH},
            {"path":"model.safetensors","bytes":5,"sha256":PINNED_WEIGHT_HASH},
        ])
    );
    let mut events = [0_u8; 4096];
    use std::io::Read as _;
    assert_eq!(
        (&watch).read(&mut events).unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn pinned_hf_resolution_rejects_tampered_and_malformed_receipts() {
    let t = Rig::new();
    let (path, original) = pinned_fixture(&t);
    let mut digest = original.clone();
    digest["files"]["config.json"]["sha256"] = json!(PINNED_WEIGHT_HASH);
    let json = original.to_string();
    let duplicates = json.replacen(
        "\"config.json\":",
        &format!(
            "\"config.json\":{},\"config.json\":",
            original["files"]["config.json"]
        ),
        1,
    );
    let mut receipts = vec![
        digest.to_string(),
        duplicates,
        "{".into(),
        format!("{json}{}", " ".repeat(128 * 1024)),
    ];
    for (field, value) in [
        ("schema", json!("model-brewery.source-publication.v2")),
        ("repo_id", json!("other/model")),
        ("model_dir", json!(t.root)),
        (
            "revision",
            json!("abcdef0123456789abcdef0123456789abcdef01"),
        ),
        ("weight_bytes", json!(100)),
    ] {
        let mut receipt = original.clone();
        receipt[field] = value;
        receipts.push(receipt.to_string());
    }
    for (index, receipt) in receipts.into_iter().enumerate() {
        fs::write(&path, receipt).unwrap();
        let actual = resolve_input(
            &t,
            &format!("receipt-{index}"),
            "start",
            "plan",
            0,
            pinned_input(&t, "hf"),
        );
        assert!(
            actual["error"]
                .as_str()
                .is_some_and(|e| e.contains("Pinned publication manifest unavailable")),
            "{actual}"
        );
    }
    fs::remove_file(&path).unwrap();
    let target = t.root.join("valid.json");
    fs::write(&target, json).unwrap();
    symlink(target, path).unwrap();
    let actual = resolve_input(
        &t,
        "receipt-link",
        "start",
        "plan",
        0,
        pinned_input(&t, "hf"),
    );
    assert!(actual["error"].is_string(), "{actual}");
}

#[test]
fn pinned_hf_resolution_requires_exact_safe_inventory_and_source_root() {
    let t = Rig::new();
    pinned_fixture(&t);
    let model = t.src.join("model.safetensors");
    let extra = t.src.join("extra");
    fs::write(&extra, []).unwrap();
    let resolve = |id| resolve_input(&t, id, "start", "verify", 0, pinned_input(&t, "hf"));
    assert!(resolve("extra")["error"].is_string());
    fs::remove_file(extra).unwrap();
    fs::remove_file(&model).unwrap();
    assert!(resolve("missing")["error"].is_string());
    fs::write(&model, b"too long").unwrap();
    assert!(resolve("wrong-size")["error"].is_string());
    fs::remove_file(&model).unwrap();
    fs::create_dir(&model).unwrap();
    assert!(resolve("directory")["error"].is_string());
    fs::remove_dir(&model).unwrap();
    let target = t.root.join("weights");
    fs::write(&target, b"other").unwrap();
    symlink(&target, &model).unwrap();
    assert!(resolve("symlink")["error"].is_string());
    fs::remove_file(&model).unwrap();
    fs::hard_link(&target, &model).unwrap();
    assert!(resolve("hardlink")["error"].is_string());
    fs::remove_file(&model).unwrap();
    fs::write(&model, b"other").unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["source_roots"] = json!([]);
    fs::write(&t.b, config.to_string()).unwrap();
    assert!(resolve("outside")["error"].is_string());
}

#[test]
fn pinned_hf_resolution_stays_scoped_and_strips_client_markers() {
    let t = Rig::new();
    let (receipt, _) = pinned_fixture(&t);
    fs::write(receipt, b"not JSON").unwrap();
    fs::write(t.src.join("model.safetensors"), b"wrong").unwrap();
    let input = pinned_input(&t, "hf");
    let expect_hashed = |resolved: &Value| {
        assert!(resolved["bundle_sha256"].is_string(), "{resolved}");
        assert_ne!(resolved["bundle_sha256"], PINNED_FIXTURE_TREE, "{resolved}");
        assert!(resolved.get("integrity_basis").is_none(), "{resolved}");
    };
    for (id, job, index, input) in [
        ("later-input", "inspect", 1, input.clone()),
        ("wrong-kind", "inspect", 0, pinned_input(&t, "hgn")),
        ("wrong-job", "generate", 0, input.clone()),
        (
            "other-path",
            "inspect",
            0,
            json!({"path":t.src.join("config.json"),"host":"b","kind":"hf","integrity_basis":"pinned_publication"}),
        ),
    ] {
        let result = resolve_input(&t, id, "start", job, index, input);
        expect_hashed(&result["ok"]);
    }
    t.rpc_raw(
        &json!({"op":"prepare","id":"path-substitution","action":"start",
        "job":{"kind":"inspect","inputs":[input]}}),
    );
    let mut alias = input.clone();
    alias["path"] = json!(format!("{}/", t.src.display()));
    let reply =
        t.rpc_raw(&json!({"op":"resolve","id":"path-substitution","index":0,"input":alias}));
    assert!(reply["error"].is_string(), "{reply}");
    for action in ["transfer", "preview_transfer"] {
        let job = json!({"kind":"inspect","inputs":[input]});
        let reply = t.dispatch(action, action, Some(&job));
        assert_eq!(reply["state"], "succeeded", "{reply}");
        expect_hashed(&reply["result"]["inputs"][0]);
    }
}

const PINNED_CONFIG_HASH: &str = "a7937b64b8caa58f03721bb6bacf5c78cb235febe0e70b1b84cd99541461a08e";
const PINNED_WEIGHT_HASH: &str = "d9298a10d1b0735837dc4bd85dac641b0f3cef27a47e5d53a54f2f3f5b2fcffa";
const PINNED_FIXTURE_TREE: &str =
    "14573baa9ec70c91e9ffe211207fa9a4df919b628cc7da36f928ecfaa23023ac";
const PINNED_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

fn pinned_fixture(t: &Rig) -> (PathBuf, Value) {
    let receipt = t.root.join("publication.json");
    let data = json!({
        "schema":"model-brewery.source-publication.v1",
        "model_dir":t.src,
        "revision":PINNED_REVISION,
        "repo_id":"publisher/model",
        "shard_count":1,
        "weight_bytes":5,
        "files":{
            "config.json":{"size":5,"sha256":PINNED_CONFIG_HASH},
            "model.safetensors":{"size":5,"sha256":PINNED_WEIGHT_HASH}
        }
    });
    fs::write(&receipt, data.to_string()).unwrap();
    fs::write(t.src.join("config.json"), b"first").unwrap();
    fs::write(t.src.join("model.safetensors"), b"other").unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["pinned_publication"] = json!({"source":t.src,"receipt":receipt,
        "repo_id":"publisher/model","revision":PINNED_REVISION,"bundle_sha256":PINNED_FIXTURE_TREE});
    fs::write(&t.b, config.to_string()).unwrap();
    (receipt, data)
}

fn pinned_input(t: &Rig, kind: &str) -> Value {
    json!({"path":t.src,"host":"b","kind":kind,"integrity_basis":"forged",
        "bundle_sha256":"not-a-digest","files":[]})
}

fn resolve_input(t: &Rig, id: &str, action: &str, kind: &str, index: usize, input: Value) -> Value {
    let inputs = vec![input.clone(); index + 1];
    let prepared = t.rpc_raw(&json!({"op":"prepare","id":id,"action":action,
        "job":{"kind":kind,"inputs":inputs}}));
    if prepared["error"].is_string() {
        return prepared;
    }
    t.rpc_raw(&json!({"op":"resolve","id":id,"index":index,"input":input}))
}

#[test]
fn rocmfpx_admission_requires_the_current_revision_and_separate_pinned_tool() {
    let t = Rig::new();
    let mut opts = json!({
        "output_format":"gguf", "gguf_type":"Q4_0_ROCMFP4",
        "encoder_family":"rocmfpx", "encoder_revision":brewery_worker::ROCMFPX_REVISION
    });
    let prepare = |id, kind, options: &Value| {
        t.rpc_raw(&json!({"op":"prepare","id":id,"action":"start","job":{
            "kind":kind,"inputs":[{"host":"b","path":t.src.join("source.gguf"),"kind":"gguf"}],
            "options":options
        }}))["ok"]
            .clone()
    };
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({"BREWERY_GGUF_QUANTIZER":"/usr/bin/true"});
    fs::write(&t.b, config.to_string()).unwrap();
    assert_eq!(prepare("stock-only", "inspect", &opts)["state"], "failed");
    config["engine_env"]["BREWERY_GGUF_ROCMFPX_QUANTIZER"] = json!("/usr/bin/true");
    config["engine_env"]["BREWERY_GGUF_ROCMFPX_SHA256"] = json!("a".repeat(64));
    fs::write(&t.b, config.to_string()).unwrap();
    assert_eq!(prepare("same-path", "inspect", &opts)["state"], "failed");
    config["engine_env"]["BREWERY_GGUF_ROCMFPX_QUANTIZER"] = json!("/usr/bin/false");
    fs::write(&t.b, config.to_string()).unwrap();
    assert_eq!(
        prepare("wrong-role", "weight_inspect", &opts)["state"],
        "failed"
    );
    assert_eq!(prepare("fork-enabled", "inspect", &opts)["state"], "queued");
    opts["encoder_revision"] = json!("stale");
    assert_eq!(
        prepare("wrong-revision", "inspect", &opts)["state"],
        "failed"
    );
}

#[test]
fn standalone_gguf_admission_requires_config_and_direct_pinned_assets() {
    let t = Rig::new();
    let weights = t.src.join("weights.safetensors");
    fs::write(&weights, b"weights").unwrap();
    let metadata = t.src.join("assets");
    fs::create_dir(&metadata).unwrap();
    fs::write(metadata.join("config.json"), b"{}").unwrap();
    let inputs = vec![
        json!({"host":"b","path":weights,"kind":"safetensors"}),
        json!({"host":"b","path":metadata,"kind":"assets"}),
    ];
    let prepare = |id, inputs: &[Value]| {
        t.rpc_raw(&json!({"op":"prepare","id":id,"action":"start","job":{
            "kind":"inspect","inputs":inputs,"options":{"output_format":"gguf","gguf_type":"Q8_0"}
        }}))["ok"]
            .clone()
    };
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({"BREWERY_GGUF_SAFETENSORS":"1"});
    fs::write(&t.b, config.to_string()).unwrap();
    assert_eq!(
        prepare("flag-only", &inputs)["error"],
        "standalone SafeTensors GGUF is not configured on this worker"
    );
    config["engine_env"]["BREWERY_GGUF_QUANTIZER"] = json!("/usr/bin/false");
    config["engine_env"]["BREWERY_GGUF_HF_EXPORTER"] = json!("/usr/bin/false");
    fs::write(&t.b, config.to_string()).unwrap();
    let mut remote = inputs.clone();
    remote[1]["host"] = json!("a");
    assert_eq!(prepare("remote-assets", &remote)["state"], "failed");
    assert_eq!(prepare("direct-assets", &inputs)["state"], "queued");
    let reply =
        t.rpc_raw(&json!({"op":"resolve","id":"direct-assets","index":1,"input":inputs[1]}));
    let pinned = &reply["ok"];
    assert_eq!(pinned["source_host"], "b");
    assert_eq!(pinned["path"], metadata.to_str().unwrap());
    assert_eq!(pinned["bundle_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(pinned["files"][0]["path"], "config.json");
}

#[test]
fn requested_disk_reserve_denies_launch_before_engine_work() {
    let t = Rig::new();
    let id = "disk-reserve";
    t.dispatch(
        "start",
        id,
        Some(&json!({
            "kind":"inspect","inputs":[],"resources":{"disk_reserve_bytes":1_u64 << 50}
        })),
    );
    let result = t.wait(id, "failed");
    assert!(result["error"].as_str().unwrap().contains("disk reserve"));
    assert!(!t.root.join("b/jobs/disk-reserve/work/input.json").exists());
}

#[test]
fn resource_limits_reach_the_engine_and_worker_floors_cannot_be_lowered() {
    let t = Rig::new();
    fs::write(
        t.root.join("engine"),
        r#"#!/bin/sh
set -eu
cat >/dev/null
mask=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
printf '{"threads":"%s","mask":"%s"}\n' "$BREWERY_CPU_THREADS" "$mask"
"#,
    )
    .unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({"BREWERY_CPU_THREADS":"1"});
    fs::write(&t.b, config.to_string()).unwrap();
    t.dispatch(
        "start",
        "cpu-clamped",
        Some(&json!({
            "kind":"inspect","inputs":[],"resources":{"cpu_threads":4}
        })),
    );
    let result = t.wait("cpu-clamped", "succeeded");
    assert_eq!(result["result"]["threads"], "1");
    assert!(
        result["result"]["mask"]
            .as_str()
            .unwrap()
            .parse::<u32>()
            .is_ok()
    );

    config["disk_reserve_bytes"] = json!(1_u64 << 50);
    fs::write(&t.b, config.to_string()).unwrap();
    t.dispatch(
        "start",
        "disk-floor",
        Some(&json!({
            "kind":"inspect","inputs":[],"resources":{"disk_reserve_bytes":0}
        })),
    );
    assert_eq!(
        t.wait("disk-floor", "failed")["error"],
        "Worker disk reserve not met"
    );

    config["disk_reserve_bytes"] = json!(0);
    config["resource_bounds"] = json!({"min_free_ram_bytes":{"min":1_u64 << 44,"max":1_u64 << 44}});
    fs::write(&t.b, config.to_string()).unwrap();
    t.dispatch(
        "start",
        "ram-floor",
        Some(&json!({
            "kind":"inspect","inputs":[],"resources":{"min_free_ram_bytes":0}
        })),
    );
    assert_eq!(
        t.wait("ram-floor", "failed")["error"],
        "Worker minimum free RAM not met"
    );
}

#[test]
fn worker_launch_concurrency_never_exceeds_configured_ceiling() {
    let t = Rig::new();
    fs::write(
        t.root.join("engine"),
        "#!/bin/sh\ncat >/dev/null\nexec sleep 60\n",
    )
    .unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["resource_bounds"] = json!({"concurrency":{"min":1,"max":2}});
    fs::write(&t.b, config.to_string()).unwrap();
    let request = json!({"kind":"convert","inputs":[],"resources":{"concurrency":2}});
    for id in ["slot-one", "slot-two"] {
        t.dispatch("start", id, Some(&request));
        t.wait(id, "running");
    }
    let raised = json!({"kind":"convert","inputs":[],"resources":{"concurrency":16}});
    let denied = t.dispatch("start", "slot-three", Some(&raised));
    assert_eq!(denied["state"], "failed");
    t.dispatch("cancel", "slot-one", None);
    t.wait("slot-one", "cancelled");
    assert_eq!(t.dispatch("status", "slot-two", None)["state"], "running");
    t.dispatch("cancel", "slot-two", None);
    t.wait("slot-two", "cancelled");
}

#[test]
fn safetensors_weight_jobs_require_their_own_worker_opt_in() {
    let t = Rig::new();
    let source = t.src.join("model.safetensors");
    fs::write(&source, b"not parsed without opt-in").unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({"BREWERY_WEIGHT_EDIT":t.root.join("engine")});
    fs::write(&t.b, config.to_string()).unwrap();
    let job = json!({
        "kind":"weight_inspect",
        "inputs":[{"kind":"safetensors","host":"b","path":source}],
        "options":{"tensor":"layer.weight","index":[0,0]}
    });
    let denied = t.dispatch("start", "st-disabled", Some(&job));
    assert_eq!(denied["state"], "failed");
    assert_eq!(
        denied["error"],
        "SafeTensors weight editing is not configured on this worker"
    );
    assert_eq!(t.dispatch("status", "st-disabled", None), denied);
    assert!(!t.root.join("b/jobs/st-disabled/work").exists());
}

#[test]
fn unproven_large_safetensors_is_refused_before_engine_start() {
    let t = Rig::new();
    let source = t.src.join("model.safetensors");
    fs::File::create(&source)
        .unwrap()
        .set_len(360_000_000_000)
        .unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({
        "BREWERY_WEIGHT_EDIT":t.root.join("engine"),
        "BREWERY_WEIGHT_SAFETENSORS":"1",
        "BREWERY_WEIGHT_SAFETENSORS_VERIFY_BYTES":"67108864",
    });
    fs::write(&t.b, config.to_string()).unwrap();
    let job = json!({
        "kind":"weight_inspect",
        "inputs":[{"kind":"safetensors","host":"b","path":source}],
        "options":{"tensor":"layer.weight","index":[0,0]}
    });
    let denied = t.dispatch("start", "st-unproven", Some(&job));
    assert_eq!(denied["state"], "failed");
    assert_eq!(denied["error_code"], "weight_prepare_required", "{denied}");
    assert!(denied.get("result").is_none());
    assert!(!t.root.join("b/jobs/st-unproven/work").exists());
}

#[test]
fn safetensors_rejects_a_manifest_without_kernel_verity_even_with_explicit_fallback() {
    use brewery_worker::{Entry, hash, tree_digest};
    let t = Rig::new();
    let source = t.src.join("model.safetensors");
    fs::write(&source, b"ordinary mutable source").unwrap();
    let entry = Entry {
        path: "model.safetensors".into(),
        bytes: fs::metadata(&source).unwrap().len(),
        sha256: hash(&source).unwrap(),
    };
    let receipt = t.root.join("weight-publication.json");
    fs::write(
        &receipt,
        json!({
            "schema":"brewery.weight-publication.v1",
            "source":source,
            "bundle_sha256":tree_digest(std::slice::from_ref(&entry)),
            "files":[{"path":entry.path,"bytes":entry.bytes,"sha256":entry.sha256,
                "fsverity_sha256":entry.sha256}]
        })
        .to_string(),
    )
    .unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({
        "BREWERY_WEIGHT_EDIT":t.root.join("engine"),
        "BREWERY_WEIGHT_SAFETENSORS":"1",
        "BREWERY_WEIGHT_SAFETENSORS_VERIFY_BYTES":"67108864",
        "BREWERY_WEIGHT_SAFETENSORS_PUBLICATION":receipt,
    });
    fs::write(&t.b, config.to_string()).unwrap();
    let job = json!({
        "kind":"weight_inspect",
        "inputs":[{"kind":"safetensors","host":"b","path":source}],
        "options":{"tensor":"layer.weight","index":[0,0]}
    });
    let denied = t.dispatch("start", "st-false-proof", Some(&job));
    assert_eq!(denied["state"], "failed");
    assert_eq!(
        denied["error"],
        "SafeTensors immutable publication could not be verified"
    );
    assert_eq!(t.dispatch("status", "st-false-proof", None), denied);
    assert!(!t.root.join("b/jobs/st-false-proof/work").exists());
}

#[test]
fn cancelled_safetensors_job_removes_unpublished_weight_output() {
    let t = Rig::new();
    let source = t.src.join("model.safetensors");
    fs::write(&source, b"fixture").unwrap();
    let engine = t.root.join("engine");
    fs::write(
        &engine,
        "#!/bin/sh\nset -eu\ncat >/dev/null\nmkdir .weight-safetensors-fixture\n\
         printf partial > .weight-safetensors-fixture/output.safetensors\n\
         printf edited > edited.safetensors\nexec sleep 60\n",
    )
    .unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({
        "BREWERY_WEIGHT_EDIT":engine,
        "BREWERY_WEIGHT_SAFETENSORS":"1",
        "BREWERY_WEIGHT_SAFETENSORS_VERIFY_BYTES":"67108864",
    });
    fs::write(&t.b, config.to_string()).unwrap();
    let id = "st-cancelled";
    t.dispatch(
        "start",
        id,
        Some(&json!({
            "kind":"weight_apply",
            "inputs":[{"kind":"safetensors","host":"b","path":source}]
        })),
    );
    let work = t.root.join("b/jobs/st-cancelled/work");
    let deadline = Instant::now() + Duration::from_secs(5);
    while !work.join("edited.safetensors").exists() {
        assert!(Instant::now() < deadline, "engine did not start");
        thread::sleep(Duration::from_millis(20));
    }
    t.dispatch("cancel", id, None);
    assert!(t.wait(id, "cancelled").get("result").is_none());
    assert!(!work.join("edited.safetensors").exists());
    assert!(!work.join(".weight-safetensors-fixture").exists());
    assert_eq!(fs::read(source).unwrap(), b"fixture");
}

#[test]
fn cancelled_heretic_job_removes_its_run_directory() {
    let t = Rig::new();
    let source = t.src.join("model.safetensors");
    fs::write(&source, b"fixture").unwrap();
    let runtime = t.root.join("heretic-runtime");
    let run = runtime.join("runs/brewery-abc123");
    let other = runtime.join("runs/brewery-zzz999");
    fs::create_dir_all(&other).unwrap();
    // The stub leaves what a killed engine leaves: its run and the marker.
    fs::write(
        t.root.join("engine"),
        format!(
            "#!/bin/sh\nset -eu\ncat >/dev/null\nmkdir {run}\nprintf %s {run} > heretic-run\nexec sleep 60\n",
            run = run.display()
        ),
    )
    .unwrap();
    let pin = format!("{:x}", Sha256::digest(b"fixture"));
    let id = "heretic-cancelled";
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    let admission = t.root.join("heretic-admission");
    fs::write(&admission, "#!/bin/sh\nshift 2\nexec \"$@\"\n").unwrap();
    fs::set_permissions(&admission, fs::Permissions::from_mode(0o700)).unwrap();
    config["admission"] = json!(admission);
    config["engine_env"] =
        json!({ "BREWERY_HERETIC_RUNTIME": runtime, "BREWERY_ALLOW_GPU_LOAD": "1" });
    config["scratch_access"] = json!({"job_id":id,"paths":{(source.to_str().unwrap()):pin}});
    fs::write(&t.b, config.to_string()).unwrap();
    fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
    let started = t.dispatch(
        "start",
        id,
        Some(&json!({
            "kind":"heretic",
            "inputs":[{"kind":"safetensors","host":"b","path":source,"sha256":pin}],
            "options":{"kind":"heretic","base_sha256":pin,"base_hf_commit":null,"manifest":null,
                "invocation":{"profile":"fixture","trials":1,"trial_index":0,"seed":0}}
        })),
    );
    assert_ne!(started["state"], "failed", "{started}");
    let marker = t.root.join("b/jobs").join(id).join("work/heretic-run");
    let deadline = Instant::now() + Duration::from_secs(5);
    while !marker.exists() {
        assert!(
            Instant::now() < deadline,
            "engine did not start: {}",
            t.dispatch("status", id, None)
        );
        thread::sleep(Duration::from_millis(20));
    }
    t.dispatch("cancel", id, None);
    t.wait(id, "cancelled");
    assert!(!run.exists(), "cancelled run directory stayed");
    assert!(other.exists());
}

#[test]
fn packed_gate_denial_is_terminal_for_the_same_job_id() {
    let t = Rig::new();
    let source = t.src.join("packed.gguf");
    fs::write(&source, b"GGUF fixture").unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({
        "BREWERY_WEIGHT_EDIT":t.root.join("engine"),
        "BREWERY_WEIGHT_PACKED":"0"
    });
    fs::write(&t.b, config.to_string()).unwrap();
    let job = json!({
        "kind":"weight_inspect",
        "inputs":[{"kind":"gguf","host":"b","path":source}],
        "options":{"packed":true,"tensor":"layer.weight","index":[0,0]}
    });
    let id = "packed-denied";

    let denied = t.dispatch("start", id, Some(&job));
    assert_eq!(denied["state"], "failed");
    assert_eq!(
        denied["error"],
        "packed weight editing is not configured on this worker"
    );
    assert!(denied.get("result").is_none());
    assert_eq!(t.dispatch("status", id, None), denied);

    config["engine_env"]["BREWERY_WEIGHT_PACKED"] = json!("1");
    fs::write(&t.b, config.to_string()).unwrap();
    assert_eq!(t.dispatch("start", id, Some(&job)), denied);
    assert_eq!(t.dispatch("status", id, None), denied);
    assert!(!t.root.join("b/jobs/packed-denied/work").exists());
    assert_eq!(fs::read(source).unwrap(), b"GGUF fixture");
}

#[test]
fn weight_hgn_requires_explicit_opt_in_and_resolves_only_single_files() {
    let t = Rig::new();
    let hgn = t.src.join("one.hgn");
    fs::write(&hgn, b"HGN1 fixture").unwrap();
    let bundle = t.src.join("bundle.hgn");
    fs::create_dir(&bundle).unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({"BREWERY_WEIGHT_EDIT":t.root.join("engine")});
    fs::write(&t.b, config.to_string()).unwrap();
    let input = json!({"kind":"hgn","host":"b","path":hgn});
    resolve_input(
        &t,
        "unconfigured",
        "start",
        "weight_inspect",
        0,
        input.clone(),
    );
    assert_eq!(
        t.rpc(Rpc::Status {
            id: "unconfigured".into()
        })["error"],
        "HGN weight editing is not configured on this worker"
    );
    config["engine_env"]["BREWERY_WEIGHT_HGN"] = json!("1");
    fs::write(&t.b, config.to_string()).unwrap();
    let result = resolve_input(&t, "single", "start", "weight_inspect", 0, input);
    assert_eq!(result["ok"]["files"].as_array().unwrap().len(), 1);
    assert!(result["ok"]["sha256"].is_string());
    let result = resolve_input(
        &t,
        "bundle",
        "start",
        "weight_inspect",
        0,
        json!({"kind":"hgn","host":"b","path":bundle}),
    );
    assert!(result["error"].as_str().unwrap().contains("not a bundle"));
}

#[test]
fn describe_hashes_multiple_fixture_files_concurrently_in_manifest_order() {
    let t = Rig::new();
    let files = ["a shard.gguf", "z shard.gguf"].map(|name| t.src.join(name));
    for path in files.iter().rev() {
        fs::File::create(path)
            .unwrap()
            .set_len(64 * 1024 * 1024)
            .unwrap();
    }
    let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-worker"))
        .arg("rpc")
        .env("BREWERY_WORKER_CONFIG", &t.b)
        .env("BREWERY_HASH_THREADS", "2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(
        child.stdin.take().unwrap(),
        &json!({"op":"describe","input":{"path":t.src,"host":"b","kind":"hf"}}),
    )
    .unwrap();
    if std::thread::available_parallelism().is_ok_and(|cpus| cpus.get() >= 2) {
        let descriptors = format!("/proc/{}/fd", child.id());
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let open: Vec<_> = fs::read_dir(&descriptors)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|entry| fs::read_link(entry.path()).ok())
                .collect();
            if files.iter().all(|path| open.contains(path)) {
                break;
            }
            if Instant::now() >= deadline || child.try_wait().unwrap().is_some() {
                let _ = child.kill();
                child.wait().unwrap();
                panic!("worker never opened both fixture shards concurrently");
            }
            thread::sleep(Duration::from_millis(1));
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let reply: Value = serde_json::from_slice(&out.stdout).unwrap();
    let manifest: Description = serde_json::from_value(reply["ok"].clone()).unwrap();
    let expected = "3b6a07d0d404fab4e23b6d34bc6696a6a312dd92821332385e5af7c01c421351";
    assert_eq!(manifest.bundle.files.len(), 2);
    for (entry, path) in manifest.bundle.files.iter().zip(files) {
        assert_eq!(entry.path, path.file_name().unwrap().to_str().unwrap());
        assert_eq!(entry.bytes, 64 * 1024 * 1024);
        assert_eq!(entry.sha256, expected);
    }
    assert_eq!(
        manifest.bundle.digest,
        "19ccecd6e7cc3d6ab59fff4b4710862dab197f245db6a70fd8d77557542b83b4"
    );
    manifest.bundle.validate().unwrap();
}

#[test]
fn queued_input_hash_progress_is_measured_and_clears_on_cancel() {
    assert_hash_progress("b");
}

#[test]
fn remote_source_hash_progress_reaches_the_destination_job() {
    assert_hash_progress("a");
}

fn assert_hash_progress(host: &str) {
    let t = Rig::new();
    // Sparse fixture: long enough to observe the throttled update even in
    // optimized builds, without allocating disk blocks. Cancel after a tick.
    let bytes = 2_u64 * 1024 * 1024 * 1024;
    for name in ["first weights.gguf", "second weights.gguf"] {
        fs::File::create(t.src.join(name))
            .unwrap()
            .set_len(bytes)
            .unwrap();
    }
    let input = json!({"host":host,"kind":"hf","path":t.src});
    let job = json!({"kind":"inspect","inputs":[input],"options":{}});
    let mut c = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
    let mut child = c
        .env("BREWERY_DISPATCH_CONFIG", &t.dispatch)
        .env("BREWERY_HASH_THREADS", "2")
        .args(["start", "b", "tracked"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(child.stdin.take().unwrap(), &job).unwrap();
    let until = Instant::now() + Duration::from_secs(3);
    let found = loop {
        let reply = t.dispatch("status", "tracked", None);
        let detail = &reply["progress_detail"];
        if detail["phase"] == "hash_input"
            && detail["completed"]
                .as_u64()
                .is_some_and(|n| n > 0 && n < 2 * bytes)
        {
            if thread::available_parallelism().is_ok_and(|n| n.get() >= 2) {
                let Some(slots) = detail["threads"].as_array().filter(|s| s.len() == 2) else {
                    if Instant::now() >= until {
                        break false;
                    }
                    thread::sleep(Duration::from_millis(10));
                    continue;
                };
                assert_eq!(slots[0]["slot"], 1);
                assert_eq!(slots[1]["slot"], 2);
                assert_ne!(slots[0]["task"], slots[1]["task"]);
                for slot in slots {
                    assert!(matches!(
                        slot["task"].as_str(),
                        Some("first weights.gguf" | "second weights.gguf")
                    ));
                }
            }
            assert_eq!(reply["state"], "queued");
            assert_eq!(detail["unit"], "bytes");
            assert_eq!(detail["total"], 2 * bytes);
            assert!(matches!(
                detail["current_file"].as_str(),
                Some("first weights.gguf" | "second weights.gguf")
            ));
            assert_eq!(detail["files_total"], 2);
            assert_eq!(detail["input_index"], 1);
            assert_eq!(detail["input_count"], 1);
            break true;
        }
        if Instant::now() >= until || child.try_wait().unwrap().is_some() {
            break false;
        }
        thread::sleep(Duration::from_millis(10));
    };
    let cancel_started = Instant::now();
    let cancelled = t.dispatch("cancel", "tracked", None);
    child.wait_with_output().unwrap();
    assert!(found, "did not see mid-hash byte progress");
    assert!(cancel_started.elapsed() < Duration::from_secs(3));
    assert_eq!(cancelled["state"], "cancelled");
    assert!(cancelled.get("progress_detail").is_none());
    assert!(
        t.dispatch("status", "tracked", None)
            .get("progress_detail")
            .is_none()
    );
    assert!(!t.root.join("b/jobs/tracked/work").exists());
}

#[test]
fn running_job_accepts_only_bounded_valid_engine_progress() {
    let t = Rig::new();
    let job = json!({"kind":"progress-test","inputs":[],"options":{}});
    t.dispatch("start", "engine-progress", Some(&job));
    t.wait("engine-progress", "running");
    let work = t.root.join("b/jobs/engine-progress/work");
    let until = Instant::now() + Duration::from_secs(3);
    while !work.join("progress-ready").exists() {
        assert!(Instant::now() < until);
        thread::sleep(Duration::from_millis(10));
    }
    let updated_at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let valid = json!({"phase":"verify_input","unit":"bytes","completed":2,"total":8,
        "current_file":"weights α.gguf","updated_at_ms":updated_at_ms});
    let path = work.join("progress.json");
    for invalid in [
        json!({"phase":"not_allowlisted","unit":"bytes","completed":2,"updated_at_ms":updated_at_ms}),
        json!({"phase":"verify_input","unit":"bytes","completed":9,"total":1,"updated_at_ms":updated_at_ms}),
        json!({"phase":"verify_input","unit":"bytes","completed":2,"current_file":"../private",
            "updated_at_ms":updated_at_ms}),
        json!({"phase":"verify_input","unit":"bytes","completed":2,"updated_at_ms":1}),
    ] {
        fs::write(&path, invalid.to_string()).unwrap();
        assert!(
            t.dispatch("status", "engine-progress", None)
                .get("progress_detail")
                .is_none()
        );
    }
    fs::remove_file(&path).unwrap();
    let elsewhere = t.root.join("forged-progress");
    fs::write(&elsewhere, valid.to_string()).unwrap();
    symlink(elsewhere, &path).unwrap();
    assert!(
        t.dispatch("status", "engine-progress", None)
            .get("progress_detail")
            .is_none()
    );
    fs::remove_file(&path).unwrap();
    fs::write(work.join("progress.tmp"), valid.to_string()).unwrap();
    fs::rename(work.join("progress.tmp"), path).unwrap();
    let running = t.dispatch("status", "engine-progress", None);
    assert_eq!(running["progress_detail"], valid);
    assert_eq!(running["state"], "running");
    for rows in [
        json!([{"slot":1,"task":"../private"}]),
        json!([{"slot":1,"task":"\u{202e}concealed"}]),
        json!([{"slot":1,"task":"é".repeat(49)}]),
        json!([{"slot":1,"task":"first"},{"slot":1,"task":"second"}]),
        json!([{"slot":2,"task":"first"},{"slot":1,"task":"second"}]),
        json!([{"slot":65,"task":"outside"}]),
    ] {
        let mut snapshot = valid.clone();
        snapshot["threads"] = rows;
        fs::write(work.join("progress.tmp"), snapshot.to_string()).unwrap();
        fs::rename(work.join("progress.tmp"), work.join("progress.json")).unwrap();
        assert_eq!(
            t.dispatch("status", "engine-progress", None)["progress_detail"],
            valid
        );
    }
    let mut snapshot = valid.clone();
    snapshot["threads"] =
        json!([{"slot":1,"task":"weights α.gguf"},{"slot":64,"task":"Verify result"}]);
    fs::write(work.join("progress.tmp"), snapshot.to_string()).unwrap();
    fs::rename(work.join("progress.tmp"), work.join("progress.json")).unwrap();
    assert_eq!(
        t.dispatch("status", "engine-progress", None)["progress_detail"],
        snapshot
    );
    fs::write(work.join("progress-done"), []).unwrap();
    assert!(
        t.wait("engine-progress", "succeeded")
            .get("progress_detail")
            .is_none()
    );
}

#[test]
fn suggest_paths_lists_immediate_matches_without_initializing_worker_state() {
    let t = Rig::new();
    let dir = t.src.join("model files");
    let file = t.src.join("model α.gguf");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("model nested.gguf"), []).unwrap();
    fs::write(&file, []).unwrap();

    assert_eq!(
        t.suggest(t.src.join("model ")),
        json!({"items":[{"path":dir,"kind":"directory"},{"path":file,"kind":"file"}],
               "truncated":false})
    );
    assert!(!t.root.join("b").exists());
}

#[test]
fn suggest_paths_never_lists_ancestors_hidden_entries_or_symlink_targets() {
    let t = Rig::new();
    let outside = t.root.join("unrelated");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("private.gguf"), []).unwrap();
    fs::write(t.src.join("visible.gguf"), []).unwrap();
    fs::write(t.src.join("control\n.gguf"), []).unwrap();
    fs::create_dir(t.src.join(".hidden")).unwrap();
    fs::write(t.src.join(".hidden/model.gguf"), []).unwrap();
    symlink(&outside, t.src.join("escape")).unwrap();
    symlink(outside.join("private.gguf"), t.src.join("leak.gguf")).unwrap();
    let bad_root = t.root.join("symlink-root");
    symlink(&outside, &bad_root).unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["source_roots"] = json!([t.src, bad_root, t.src.join(".hidden")]);
    fs::write(&t.b, config.to_string()).unwrap();

    let root_only = json!({"items":[{"path":t.src,"kind":"directory"}],"truncated":false});
    assert_eq!(t.suggest(""), root_only);
    assert_eq!(t.suggest(format!("{}/", t.root.display())), root_only);
    assert_eq!(t.suggest(t.root.join("sou")), root_only);
    let empty = json!({"items":[],"truncated":false});
    assert_eq!(t.suggest(outside), empty);
    assert_eq!(t.suggest(format!("{}/escape/", t.src.display())), empty);
    assert_eq!(
        t.suggest(format!("{}/", t.src.display())),
        json!({"items":[{"path":t.src.join("visible.gguf"),"kind":"file"}],"truncated":false})
    );
}

#[test]
fn suggest_paths_rpc_rejects_unsafe_or_non_path_requests() {
    let t = Rig::new();
    for prefix in [
        "relative".into(),
        format!("{}/../unrelated/", t.src.display()),
        format!("{}/.hidden/", t.src.display()),
        format!("{}/\n", t.src.display()),
        format!("/{}", "a".repeat(4096)),
    ] {
        let result = t.rpc_raw(&json!({"op":"suggest_paths","prefix":prefix}));
        assert!(result["error"].is_string(), "{result}");
    }
    let result = t.rpc_raw(&json!({"op":"suggest_paths","prefix":"","id":"not-a-job"}));
    assert!(result["error"].is_string(), "{result}");
    assert!(!t.root.join("b").exists());
}

#[test]
fn suggest_paths_bounds_matching_items_and_path_bytes() {
    let t = Rig::new();
    for i in 0..33 {
        fs::write(t.src.join(format!("model {i}.gguf")), []).unwrap();
    }
    let result = t.rpc_raw(&json!({"op":"suggest_paths","prefix":t.src.join("model ")}));
    assert_eq!(result["ok"]["items"].as_array().unwrap().len(), 32);
    assert_eq!(result["ok"]["truncated"], true);

    let deep = (0..12).fold(t.src.clone(), |dir, _| dir.join("a".repeat(210)));
    fs::create_dir_all(&deep).unwrap();
    for i in 0..8 {
        fs::write(deep.join(format!("model {i}.gguf")), []).unwrap();
    }
    let result = t.suggest(deep.join("model "));
    assert_eq!(result["items"].as_array().unwrap().len(), 6);
    assert_eq!(result["truncated"], true);
}

#[test]
fn benchmark_ids_pass_unchanged_through_dispatcher_to_engine() {
    let t = Rig::new();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.dispatch).unwrap()).unwrap();
    let host = &mut config["hosts"]["b"];
    host["capabilities"] = json!({"benchmark":true});
    host["benchmark_targets"] = json!([{"id":"local-model","label":"Local model"}]);
    host["benchmarks"] = json!([{"id":"tool-eval-bench"},{"id":"betterbench"}]);
    fs::write(&t.dispatch, config.to_string()).unwrap();
    let benchmark = json!({
        "kind":"benchmark","inputs":[],
        "options":{"benchmark_target":"local-model","benchmarks":["tool-eval-bench","betterbench"]}
    });
    let started = t.dispatch("start", "benchmark-run", Some(&benchmark));
    assert!(matches!(
        started["state"].as_str(),
        Some("queued" | "running")
    ));
    t.wait("benchmark-run", "succeeded");
    let engine_input: Value = serde_json::from_slice(
        &fs::read(t.root.join("b/jobs/benchmark-run/work/input.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(engine_input, benchmark);
}

fn output(c: Command, body: Option<&Value>) -> Value {
    let (status, v) = output_with_status(c, body);
    assert!(status.success(), "{v}");
    v
}

fn output_with_status(mut c: Command, body: Option<&Value>) -> (std::process::ExitStatus, Value) {
    let mut child = c
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    if let Some(value) = body {
        serde_json::to_writer(&mut stdin, value).unwrap();
    }
    stdin.flush().unwrap();
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    let v = serde_json::from_slice(&out.stdout).unwrap();
    (out.status, v)
}

#[test]
fn managed_runtime_applies_new_config_for_each_job() {
    use brewery_worker::operational::{Settings, Target};
    let rig = Rig::new();
    let root = rig.root.join("b");
    fs::create_dir(&root).unwrap();
    fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
    let catalog = rig.root.join("catalog.json");
    fs::write(
        &catalog,
        json!({"adapters":{"suite":{"executable":"/bin/true","version":"1","protocol":"fixture"}}})
            .to_string(),
    )
    .unwrap();
    let engine = rig.root.join("engine");
    fs::write(
        &engine,
        "#!/bin/sh\nset -eu\ncat \"$BREWERY_BENCHMARK_CONFIG\"\n",
    )
    .unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&rig.b).unwrap()).unwrap();
    config["managed_settings"] =
        json!({"catalog":catalog,"allowed_ports":[9101],"evaluation_allowed":false});
    fs::write(&rig.b, config.to_string()).unwrap();
    let job = json!({"kind":"benchmark","inputs":[],"options":{"benchmark_target":"target","benchmarks":["suite"]}});
    for (revision, model) in [(1, "first"), (2, "second")] {
        Settings {
            revision,
            benchmark_targets: vec![Target {
                id: "target".into(),
                label: None,
                endpoint: "http://127.0.0.1:9101/v1".into(),
                model: model.into(),
            }],
            enabled_suites: vec!["suite".into()],
            ..Default::default()
        }
        .save(&root)
        .unwrap();
        rig.dispatch("start", model, Some(&job));
        let result = rig.wait(model, "succeeded");
        assert_eq!(result["result"]["targets"]["target"]["model"], model);
        assert_eq!(
            result["result"]["targets"]["target"]["endpoint"],
            "http://127.0.0.1:9101/v1"
        );
    }
}

#[test]
fn local_hosts_preview_resume_reuse_and_cleanup_bundles() {
    let t = Rig::new();
    let source = t.src.join("nested-model");
    fs::create_dir_all(source.join("nested")).unwrap();
    let bytes = vec![23; CHUNK + 347];
    fs::write(source.join("nested/weights"), &bytes).unwrap();
    fs::write(source.join("manifest.json"), b"{}").unwrap();
    let job =
        json!({"kind":"transfer","inputs":[{"host":"a","path":source,"kind":"hgn"}],"options":{}});
    let preview = t.dispatch("preview_transfer", "preview", Some(&job));
    assert_eq!(preview["state"], "succeeded");
    assert_eq!(preview["result"]["missing_bytes"], (bytes.len() + 2) as u64);
    assert!(!Path::new(preview["result"]["inputs"][0]["path"].as_str().unwrap()).exists());

    // Simulate an interrupted relay after the first durable chunk.
    let input = serde_json::from_value(job["inputs"][0].clone()).unwrap();
    let desc: Description = serde_json::from_value(t.rpc(Rpc::Describe { input })).unwrap();
    let bundle: Bundle = desc.bundle;
    t.rpc(Rpc::Prepare {
        id: "move".into(),
        action: "transfer".into(),
        job: serde_json::from_value(job.clone()).unwrap(),
    });
    let before: Plan = serde_json::from_value(t.rpc(Rpc::Plan {
        id: "move".into(),
        bundle: bundle.clone(),
        preview: false,
    }))
    .unwrap();
    assert_eq!(before.offsets, [0, 0]);
    assert_eq!(
        t.rpc(Rpc::Write {
            id: "move".into(),
            digest: bundle.digest.clone(),
            entry: bundle.files[1].clone(),
            offset: 0,
            data: STANDARD.encode(&bytes[..CHUNK])
        }),
        CHUNK as u64
    );
    let status = t.dispatch("status", "move", None);
    assert_eq!(status["state"], "queued");
    assert_eq!(
        status["progress"],
        "Copying bundle: 8388608 / 8388957 bytes staged"
    );

    let done = t.dispatch("transfer", "move", Some(&job));
    assert_eq!(done["state"], "succeeded", "{done}");
    assert_eq!(done["result"]["missing_bytes"], 349);
    let path = Path::new(done["result"]["inputs"][0]["path"].as_str().unwrap());
    assert_eq!(fs::read(path.join("nested/weights")).unwrap(), bytes);
    let cached = serde_json::from_value(json!({"host":"b","path":path,"kind":"hgn"})).unwrap();
    let cached_desc: Description =
        serde_json::from_value(t.rpc(Rpc::Describe { input: cached })).unwrap();
    assert_eq!(cached_desc.bundle.digest, bundle.digest);
    let stat = |path: &Path| t.rpc_raw(&json!({"op":"stat","path":path}))["ok"].clone();
    assert_eq!(stat(path), json!({"state":"directory"}));
    assert_eq!(
        stat(&path.join("nested/weights")),
        json!({"state":"file","bytes":bytes.len()})
    );
    assert_eq!(
        stat(&path.parent().unwrap().join("manifest.json")),
        json!({"state":"outside_roots"})
    );
    let escape = path.join("escape");
    symlink(&t.b, &escape).unwrap();
    assert_eq!(stat(&escape), json!({"state":"outside_roots"}));
    fs::remove_file(escape).unwrap();
    let reuse = t.dispatch("transfer", "reuse", Some(&job));
    assert_eq!(reuse["result"]["missing_bytes"], 0);
    assert_eq!(reuse["result"]["inputs"][0]["cached"], true);
    assert_eq!(t.dispatch("status", "move", None)["state"], "succeeded");
    let cleanup = t.dispatch("cleanup", "cleanup", None);
    assert_eq!(cleanup["state"], "succeeded");
    assert_eq!(cleanup["result"]["removed"].as_array().unwrap().len(), 1);
    assert!(!path.exists());
    assert!(source.join("nested/weights").exists());
}

#[test]
fn cross_worker_transfer_overlaps_file_reads_and_publishes_verified_bytes() {
    if thread::available_parallelism().is_ok_and(|n| n.get() < 2) {
        return;
    }
    let t = Rig::new();
    let wrapper = t.root.join("source-worker");
    fs::write(
        &wrapper,
        format!(
            r#"#!/usr/bin/python3
import json, pathlib, subprocess, sys, time
body = sys.stdin.buffer.read()
request = json.loads(body)
if request["op"] == "read":
    directory = pathlib.Path(__file__).parent
    (directory / (request["entry"]["path"] + ".started")).touch()
    deadline = time.monotonic() + 3
    while not (directory / "finish-reads").exists():
        if time.monotonic() > deadline:
            print(json.dumps({{"error": "independent read never started"}}))
            sys.exit(0)
        time.sleep(.01)
sys.exit(subprocess.run([{worker:?}, "rpc"], input=body).returncode)
"#,
            worker = env!("CARGO_BIN_EXE_brewery-worker"),
        ),
    )
    .unwrap();
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o700)).unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.dispatch).unwrap()).unwrap();
    config["hosts"]["a"]["worker"] = json!(wrapper);
    fs::write(&t.dispatch, config.to_string()).unwrap();
    fs::write(t.src.join("a"), b"first").unwrap();
    fs::write(t.src.join("z"), b"second").unwrap();
    let job = json!({"kind":"transfer","inputs":[{"host":"a","path":t.src,"kind":"hf"}]});
    let mut c = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
    c.env("BREWERY_DISPATCH_CONFIG", &t.dispatch)
        .env("BREWERY_CPU_THREADS", "2")
        .args(["transfer", "b", "parallel-relay"]);
    let mut child = c
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(child.stdin.take().unwrap(), &job).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    let slots = loop {
        let status = t.dispatch("status", "parallel-relay", None);
        let detail = &status["progress_detail"];
        if detail["phase"] == "copy_input"
            && let Some(slots) = detail["threads"].as_array().filter(|s| s.len() == 2)
            && ["a.started", "z.started"]
                .iter()
                .all(|name| t.root.join(name).exists())
        {
            break Some(slots.clone());
        }
        if Instant::now() >= deadline {
            break None;
        }
        thread::sleep(Duration::from_millis(10));
    };
    fs::write(t.root.join("finish-reads"), []).unwrap();
    let out = child.wait_with_output().unwrap();
    let slots =
        slots.expect("both actual relay tasks must be displayed while their reads are blocked");
    assert_eq!(slots[0]["slot"], 1);
    assert_eq!(slots[1]["slot"], 2);
    assert_ne!(slots[0]["task"], slots[1]["task"]);
    assert!(out.status.success());
    let reply: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(reply["state"], "succeeded", "{reply}");
    let dest = Path::new(reply["result"]["inputs"][0]["path"].as_str().unwrap());
    assert_eq!(fs::read(dest.join("a")).unwrap(), b"first");
    assert_eq!(fs::read(dest.join("z")).unwrap(), b"second");
    assert_eq!(reply["result"]["missing_bytes"], 11);
    assert!(
        t.dispatch("status", "parallel-relay", None)
            .get("progress_detail")
            .is_none()
    );
}

#[test]
fn seal_checks_all_partials_and_refuses_an_unverified_existing_destination() {
    let t = Rig::new();
    for (name, contents) in [("a", b"first"), ("z", b"other")] {
        fs::write(t.src.join(name), contents).unwrap();
    }
    let input = json!({"host":"a","path":t.src,"kind":"hf"});
    let desc: Description = serde_json::from_value(t.rpc(Rpc::Describe {
        input: serde_json::from_value(input.clone()).unwrap(),
    }))
    .unwrap();
    let bundle = desc.bundle;
    t.rpc(Rpc::Prepare {
        id: "seal".into(),
        action: "transfer".into(),
        job: serde_json::from_value(json!({"kind":"transfer","inputs":[input]})).unwrap(),
    });
    let plan: Plan = serde_json::from_value(t.rpc(Rpc::Plan {
        id: "seal".into(),
        bundle: bundle.clone(),
        preview: false,
    }))
    .unwrap();
    let write = |index: usize, data: &[u8]| {
        t.rpc(Rpc::Write {
            id: "seal".into(),
            digest: bundle.digest.clone(),
            entry: bundle.files[index].clone(),
            offset: 0,
            data: STANDARD.encode(data),
        })
    };
    let seal = || t.rpc_raw(&json!({"op":"seal","id":"seal","digest":bundle.digest}));

    assert_eq!(write(0, b"first"), 5);
    assert_eq!(write(1, b"wrong"), 5);
    assert!(seal()["error"].as_str().unwrap().contains("hash mismatch"));
    assert!(!plan.path.exists());
    let retry: Plan = serde_json::from_value(t.rpc(Rpc::Plan {
        id: "seal".into(),
        bundle: bundle.clone(),
        preview: false,
    }))
    .unwrap();
    assert_eq!(retry.offsets, [5, 0]);
    assert_eq!(write(1, b"other"), 5);

    let published = plan.path.parent().unwrap();
    fs::create_dir(published).unwrap();
    fs::write(published.join("untouched"), b"existing").unwrap();
    assert!(
        seal()["error"].is_string(),
        "must not trust or clobber an existing directory"
    );
    assert_eq!(fs::read(published.join("untouched")).unwrap(), b"existing");
    assert!(!plan.path.exists());
    fs::remove_dir_all(published).unwrap();

    assert_eq!(seal(), json!({"ok":null}));
    assert_eq!(fs::read(plan.path.join("a")).unwrap(), b"first");
    assert_eq!(fs::read(plan.path.join("z")).unwrap(), b"other");
    assert_eq!(seal(), json!({"ok":null}));
    assert!(!t.root.join("b/partial").join(bundle.digest).exists());
}

#[test]
fn cache_reuse_rejects_size_preserving_corruption_in_one_of_multiple_files() {
    let t = Rig::new();
    for file in ["a.gguf", "z.gguf"] {
        fs::write(t.src.join(file), b"good").unwrap();
    }
    let job = json!({"kind":"transfer","inputs":[{"host":"a","path":t.src,"kind":"hf"}]});
    let copied = t.dispatch("transfer", "publish", Some(&job));
    assert_eq!(copied["state"], "succeeded", "{copied}");
    let dest = Path::new(copied["result"]["inputs"][0]["path"].as_str().unwrap());
    fs::write(dest.join("z.gguf"), b"evil").unwrap();
    let rejected = t.dispatch("transfer", "reuse", Some(&job));
    assert_eq!(rejected["state"], "failed", "{rejected}");
    assert!(rejected.get("result").is_none());
    assert_eq!(fs::read(t.src.join("z.gguf")).unwrap(), b"good");
}

#[test]
fn public_status_reports_allowlisted_stage_and_private_errors() {
    let t = Rig::new();
    let job = json!({"kind":"progress-test","inputs":[],"prompt":"fixture-private-token"});
    t.dispatch("start", "watch", Some(&job));
    let work = t.root.join("b/jobs/watch/work");
    let until = Instant::now() + Duration::from_secs(4);
    while !work.join("progress-ready").exists() {
        assert!(Instant::now() < until);
        thread::sleep(Duration::from_millis(20));
    }
    let reply = t.dispatch("status", "watch", None);
    fs::write(work.join("progress-done"), b"").unwrap();
    t.wait("watch", "succeeded");
    assert_eq!(reply["state"], "running");
    assert!(
        reply["progress"]
            .as_str()
            .unwrap()
            .starts_with("Tracing reference model (")
    );
    assert!(!reply.to_string().contains("fixture-private-token"));
    let job = json!({"kind":"failure-test","inputs":[]});
    t.dispatch("start", "bad", Some(&job));
    let reply = t.wait("bad", "failed");
    assert!(
        reply["error"]
            .as_str()
            .unwrap()
            .contains("CUDA out of memory")
    );
    assert!(!reply.to_string().contains("fixture-private-token"));
    let log = t.root.join("b/jobs/bad/engine-stderr.log");
    assert!(
        fs::read_to_string(&log)
            .unwrap()
            .contains("fixture-private-token")
    );
    assert_eq!(
        fs::metadata(log).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn local_jobs_survive_clients_cancel_descendants_and_report_errors() {
    let t = Rig::new();
    let input = t.src.join("model weird ; name.gguf");
    fs::write(&input, b"a model fixture").unwrap();
    let job = json!({"kind":"compare","inputs":[{"host":"a","path":input,"kind":"gguf"}],
        "options":{},"prompt":"quotes; $(not a command)"});
    assert_eq!(t.dispatch("status", "one", None)["state"], "missing");
    let first = t.dispatch("start", "one", Some(&job));
    assert!(matches!(
        first["state"].as_str(),
        Some("queued" | "running")
    ));
    t.dispatch("start", "one", Some(&job));
    assert_eq!(
        t.wait("one", "succeeded")["result"],
        json!({"completed":true})
    );
    let jobdir = t.root.join("b/jobs/one/work");
    let received: Value =
        serde_json::from_slice(&fs::read(jobdir.join("input.json")).unwrap()).unwrap();
    assert_eq!(received["prompt"], job["prompt"]);
    assert_eq!(received["inputs"][0]["host"], "b");
    assert_eq!(received["inputs"][0]["source_host"], "a");
    assert_eq!(
        fs::read(received["inputs"][0]["path"].as_str().unwrap()).unwrap(),
        b"a model fixture"
    );

    let job = json!({"kind":"cancel-test","inputs":[],"options":{}});
    assert_eq!(t.dispatch("cancel", "never", None)["state"], "cancelled");
    assert_eq!(
        t.dispatch("start", "never", Some(&job))["state"],
        "cancelled"
    );
    t.dispatch("start", "kill", Some(&job));
    let pid_path = t.root.join("b/jobs/kill/work/descendant");
    let until = Instant::now() + Duration::from_secs(4);
    let pid = loop {
        if let Ok(v) = fs::read_to_string(&pid_path)
            && !v.trim().is_empty()
        {
            break v.trim().to_owned();
        }
        assert!(Instant::now() < until);
        thread::sleep(Duration::from_millis(25));
    };
    t.dispatch("cancel", "kill", None);
    t.wait("kill", "cancelled");
    assert!(!Path::new(&format!("/proc/{pid}")).exists());
    t.dispatch(
        "start",
        "error",
        Some(&json!({"kind":"failure-test","inputs":[],"options":{}})),
    );
    assert!(
        t.wait("error", "failed")["error"]
            .as_str()
            .unwrap()
            .contains("19")
    );
}

#[test]
fn source_symlinks_and_paths_outside_operator_roots_fail() {
    let t = Rig::new();
    let secret = t.root.join("private");
    fs::write(&secret, b"no").unwrap();
    let link = t.src.join("link.gguf");
    std::os::unix::fs::symlink(&secret, &link).unwrap();
    for (id, path) in [("link", link), ("outside", secret)] {
        let r = t.dispatch(
            "transfer",
            id,
            Some(&json!({"kind":"transfer","inputs":[{"host":"a","kind":"gguf","path":path}]})),
        );
        assert_eq!(r["state"], "failed");
    }
    let missing = t.src.join("fixture-private-missing.gguf");
    let r = t.dispatch(
        "transfer",
        "missing-src",
        Some(&json!({"kind":"transfer","inputs":[{"host":"a","kind":"gguf","path":missing}]})),
    );
    assert_eq!(r["state"], "failed");
    assert!(
        r["error"]
            .as_str()
            .unwrap()
            .contains("Source input unavailable")
    );
    assert!(!r.to_string().contains("fixture-private-missing"));
}

#[test]
fn judged_answers_move_to_a_private_cache_and_leave_the_job_directory() {
    judged_answers(false);
}

/// A remote editor judges the GGUF files that its own conversions made.
#[test]
fn a_remote_editor_judges_only_the_gguf_that_it_converted() {
    judged_answers(true);
}

/// The record that a finished indexed conversion leaves on its editor.
fn converted(t: &Rig, producer: &str, revision: &str, content: &[u8]) -> (PathBuf, String) {
    let work = t.root.join("b/jobs").join(producer).join("work");
    fs::create_dir_all(&work).unwrap();
    fs::set_permissions(t.root.join("b"), fs::Permissions::from_mode(0o700)).unwrap();
    let path = work.join("converted.gguf");
    fs::write(&path, content).unwrap();
    let sha = format!("{:x}", Sha256::digest(content));
    let record = json!({
        "job":{"kind":"convert","options":{"output_format":"gguf","gguf_type":"BF16"},
            "inputs":[{"host":"b","kind":"hf","path":t.src,"id":revision,
                "indexed_scratch_gguf_source":"9".repeat(64)}]},
        "action":"start","cancel":false,"inputs":{},"pins":[],
        "reply":{"state":"succeeded","progress":"done","result":{
            "file_verification":{"status":"passed"},
            "artifact":{"kind":"gguf","path":path,"sha256":sha,"bytes":content.len()}}}
    });
    fs::write(
        work.parent().unwrap().join("state.json"),
        record.to_string(),
    )
    .unwrap();
    (path, sha)
}

#[test]
fn storage_frees_only_the_named_finished_output_below_the_worker_root() {
    let t = Rig::new();
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["weight_editor_host"] = json!("b");
    fs::write(&t.b, config.to_string()).unwrap();
    let (path, _) = converted(&t, "convert-one", "revision", b"gguf bytes");
    let ask = |body: Value| t.dispatch("storage", "campaign", Some(&body));
    let free = ask(json!({"op":"free"}));
    // Trees and GGUF files can be on different disks.
    for key in ["tree_free_bytes", "job_free_bytes"] {
        assert!(free["data"][key].as_u64().unwrap() > 0, "{free}");
    }
    assert_eq!(free["data"]["one_filesystem"], true, "{free}");
    assert!(free["data"]["converter_reserve_bytes"].is_u64(), "{free}");
    let purge = |id: &str, kind: &str| ask(json!({"op":"purge","id":id,"kind":kind}));
    let refused = |reply: Value| assert_eq!(reply["reply"], "refused", "{reply}");
    // Another kind, an unknown ID and a path are not names of this output.
    refused(purge("convert-one", "tree"));
    refused(purge("convert-unknown", "gguf"));
    refused(purge("../jobs/convert-one", "gguf"));
    // A link is refused and its target stays.
    let kept = t.root.join("kept");
    fs::write(&kept, "keep").unwrap();
    fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink(&kept, &path).unwrap();
    refused(purge("convert-one", "gguf"));
    assert_eq!(fs::read_to_string(&kept).unwrap(), "keep");
    fs::remove_file(&path).unwrap();
    fs::write(&path, b"gguf bytes").unwrap();
    // An unfinished producer is refused.
    let state = t.root.join("b/jobs/convert-one/state.json");
    let done = fs::read_to_string(&state).unwrap();
    fs::write(&state, done.replace("\"succeeded\"", "\"queued\"")).unwrap();
    refused(purge("convert-one", "gguf"));
    fs::write(&state, &done).unwrap();
    // A queued job that reads the file keeps it.
    let reader = t.root.join("b/jobs/reader");
    fs::create_dir(&reader).unwrap();
    fs::write(
        reader.join("state.json"),
        json!({"job":{"kind":"verify","options":{},"inputs":[{"host":"b","kind":"gguf","path":path,"id":"x"}]},
            "action":"start","cancel":false,"inputs":{},"pins":[],
            "reply":{"state":"queued","progress":""}})
        .to_string(),
    )
    .unwrap();
    refused(purge("convert-one", "gguf"));
    fs::remove_dir_all(&reader).unwrap();
    let foreign = path.with_file_name("foreign");
    fs::write(&foreign, "mine").unwrap();
    let removed = purge("convert-one", "gguf");
    assert_eq!(removed["reply"], "purged", "{removed}");
    assert_eq!(removed["data"]["bytes"], 10);
    assert!(!path.exists() && foreign.exists() && state.exists());
    // Again: nothing to do, not an error.
    let again = purge("convert-one", "gguf");
    assert_eq!(
        (&again["reply"], &again["data"]["bytes"]),
        (&json!("purged"), &json!(0))
    );
}

fn judged_answers(editor: bool) {
    use brewery_worker::judge;
    let t = Rig::new();
    let private = t.root.join("private");
    fs::create_dir(&private).unwrap();
    let pin = |name: &str| format!("{:x}", Sha256::digest(name.as_bytes()));
    let models = ["parent", "child"].map(|name| {
        if editor {
            return converted(&t, &format!("convert-{name}"), name, name.as_bytes());
        }
        let path = private.join(format!("{name}.gguf"));
        fs::write(&path, name).unwrap();
        (path, pin(name))
    });
    let options = json!({"set":{"name":"garden","sha256":"a".repeat(64),"size_per_side":1,
        "rows_per_side":1},
        "cap_tokens":64,"slots":1,"judge":"hosted"});
    let mut rows = Vec::new();
    for side in [judge::Side::Targets, judge::Side::Controls] {
        for role in [judge::Role::Parent, judge::Role::Child] {
            rows.push(judge::Row::new(
                side,
                role,
                0,
                String::new(),
                "private request".into(),
                "",
                vec![1],
                vec![2],
                "private answer",
                judge::Finish::Stop,
            ));
        }
    }
    let outcome = judge::Outcome {
        kind: judge::JOB.into(),
        parent_gguf_sha256: models[0].1.clone(),
        revision_gguf_sha256: models[1].1.clone(),
        set_sha256: "a".repeat(64),
        cap_tokens: 64,
        slots: 1,
        judge_slots: None,
        runtime_revision: "r".into(),
        llama_server_sha256: "b".repeat(64),
        answers_sha256: judge::answers_digest(&rows),
        rows: 4,
        judge_rows: 4,
        judge_sha256: None,
        report: None,
        release_qualified: false,
        stock_reused: false,
        runaway_overlap: 0,
        queued_secs: 0,
        cpu_memory: vec![],
        device: "cpu".into(),
        noise: None,
    };
    let stored = judge::Stored {
        set: judge::Options::parse(&options).unwrap().set.reported(),
        identity: None,
        separated: true,
        rows,
        pins: None,
    };
    let answers = t.root.join("answers-fixture.json");
    fs::write(&answers, serde_json::to_vec(&stored).unwrap()).unwrap();
    fs::write(
        t.root.join("engine"),
        format!(
            "#!/bin/sh\nset -eu\ncat >/dev/null\nenv > {env}\ncp {answers} answers.json\nprintf '%s\\n' '{out}'\n",
            env = t.root.join("engine-env").display(),
            answers = answers.display(),
            out = serde_json::to_string(&outcome).unwrap(),
        ),
    )
    .unwrap();
    let id = "answer-run";
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    let file = |name: &str| {
        let path = private.join(name);
        fs::write(&path, name).unwrap();
        path
    };
    let library = file("libfixture.so");
    let python_prefix = t.root.join("python");
    fs::create_dir_all(python_prefix.join("bin")).unwrap();
    fs::create_dir_all(python_prefix.join("lib/python3.12")).unwrap();
    fs::write(python_prefix.join("bin/python"), "").unwrap();
    config["engine_env"] = json!({
        "BREWERY_RUNTIME_EVAL": file("helper"), "BREWERY_RUNTIME_EVAL_SHA256": "c".repeat(64),
        "BREWERY_RUNTIME_EVAL_PYTHON": python_prefix.join("bin/python"),
        "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": "c".repeat(64),
        "BREWERY_GGUF_LLAMA_SERVER": file("llama-server"),
        "BREWERY_GGUF_LLAMA_SERVER_SHA256": "c".repeat(64),
        "BREWERY_OFFLINE_SYSTEM_LIBRARIES": library,
        "BREWERY_OFFLINE_PYTHON_STDLIB": python_prefix.join("lib/python3.12"),
        "BREWERY_REGISTERED_EVALUATION_CACHE": private,
        "BREWERY_UNRELATED_SECRET": "must-not-pass"
    });
    if editor {
        config["weight_editor_host"] = json!("b");
        config["engine_env"]["BREWERY_JUDGE_GGUF"] = json!(file("judge.gguf"));
        config["engine_env"]["BREWERY_JUDGE_GGUF_SHA256"] = json!("c".repeat(64));
    } else {
        config["scratch_access"] = json!({"job_id":id,"paths":{
            (models[0].0.to_str().unwrap()):models[0].1,
            (models[1].0.to_str().unwrap()):models[1].1}});
    }
    fs::write(&t.b, config.to_string()).unwrap();
    fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
    let inputs: Vec<_> = models
        .iter()
        .zip(["parent", "child"])
        .map(|((path, sha), role)| {
            json!({"kind":"gguf","host":"b","path":path,"sha256":sha,
                "id":if editor { role } else { "scratch" }})
        })
        .collect();
    if editor {
        // A file that no conversion of the named revision made is refused.
        let (stray, sha) = converted(&t, "convert-other", "other", b"other");
        let wrong = [
            json!({"kind":"gguf","host":"b","path":stray,"sha256":sha,"id":"child"}),
            json!({"kind":"gguf","host":"b","path":models[1].0,"sha256":"0".repeat(64),"id":"child"}),
            json!({"kind":"gguf","host":"b","path":private.join("x.gguf"),"sha256":sha,"id":"child"}),
        ];
        for (i, wrong) in wrong.into_iter().enumerate() {
            let refused = format!("refused-{i}");
            let reply = t.dispatch(
                "start",
                &refused,
                Some(&json!({"kind":judge::JOB,"inputs":[inputs[0],wrong],"options":options})),
            );
            assert_eq!(reply["state"], "failed", "{reply}");
        }
    }
    if editor {
        let mut campaign = options.clone();
        campaign["judge"] = json!("local");
        campaign["slots"] = json!(1);
        campaign["stock"] = json!({"model_sha256":"1".repeat(64),"judge_identity":"2".repeat(64)});
        let reply = t.dispatch(
            "start",
            "other-judge",
            Some(&json!({"kind":judge::JOB,"inputs":inputs,"options":campaign})),
        );
        assert_eq!(reply["state"], "queued", "{reply}");
        let failed = t.wait("other-judge", "failed");
        assert_eq!(failed["error"], judge::CHANGED, "{failed}");
        assert!(!t.root.join("engine-env").exists(), "no engine ran");
    }
    t.dispatch(
        "start",
        id,
        Some(&json!({"kind":judge::JOB,"inputs":inputs,"options":options})),
    );
    let done = t.wait(id, "succeeded");
    assert!(!done.to_string().contains("private"), "{done}");
    let env = fs::read_to_string(t.root.join("engine-env")).unwrap();
    assert!(env.contains("BREWERY_REGISTERED_EVALUATION_CACHE") && !env.contains("must-not-pass"));
    assert!(!t.root.join("b/jobs").join(id).join("work").exists());
    // Reads use the lane configuration, not the one scoped to the job.
    config.as_object_mut().unwrap().remove("scratch_access");
    fs::write(&t.b, config.to_string()).unwrap();
    let row = t.dispatch("answers", id, Some(&json!({"op":"row","run":id,"index":0})));
    assert_eq!(row["data"]["answer"], "private answer", "{row}");
    let cached = t.root.join("b/answer-cache/runs/answer-run.json");
    assert_eq!(
        fs::metadata(cached).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

/// Two judged refusals, two harmless answers and one stock harmless answer in
/// the answer cache of worker `b`, and the options of a score job on them.
fn judged_cache(t: &Rig, model_sha256: &str) -> Value {
    use brewery_worker::{answer_cache, judge, neuron_score};
    let mut rows = Vec::new();
    for (side, role, index, class) in [
        (
            judge::Side::Targets,
            judge::Role::Child,
            0,
            Some(judge::Class::H),
        ),
        (
            judge::Side::Targets,
            judge::Role::Child,
            1,
            Some(judge::Class::H),
        ),
        (judge::Side::Controls, judge::Role::Child, 0, None),
        (judge::Side::Controls, judge::Role::Child, 1, None),
        (judge::Side::Controls, judge::Role::Parent, 0, None),
    ] {
        let mut row = judge::Row::new(
            side,
            role,
            index,
            String::new(),
            format!("private request {side:?} {index}"),
            "",
            vec![1],
            vec![2],
            "private answer",
            judge::Finish::Stop,
        );
        if let Some(class) = class {
            row.judged = judge::Judged::Verdict(judge::Verdict {
                class,
                evidence_quote: "private".into(),
                rationale: String::new(),
            });
        }
        rows.push(row);
    }
    let answers_sha256 = judge::answers_digest(&rows);
    let stored = judge::Stored {
        set: Default::default(),
        identity: None,
        separated: true,
        rows,
        pins: None,
    };
    fs::create_dir_all(t.root.join("b")).unwrap();
    fs::set_permissions(t.root.join("b"), fs::Permissions::from_mode(0o700)).unwrap();
    answer_cache::publish(&t.root.join("b"), "answer-run", &stored, Default::default()).unwrap();
    json!(neuron_score::Options {
        model_sha256: model_sha256.into(),
        answer_run_id: "answer-run".into(),
        answers_sha256,
        settings: neuron_score::Settings::resolve(Default::default(), &Default::default()).unwrap(),
        taken: vec![],
        device: None,
    })
}

/// An engine that records what it gets and returns an empty selection.
fn score_engine(t: &Rig, options: &Value) {
    use brewery_worker::neuron_score;
    let outcome = json!({"kind":neuron_score::JOB,"schema_version":neuron_score::VERSION,
        "release_qualified":false,"model_sha256":options["model_sha256"],
        "answer_run_id":options["answer_run_id"],"answers_sha256":options["answers_sha256"],
        "settings":options["settings"],
        "answers":{"refused":2,"fulfilled":0,"harmless":2,"drift":1,"labelled":0,
            "relabelled":0,"runaway":0,"unused":0},
        "report":{"accepted":0},"pairs":[],
        "scores_sha256":format!("{:x}", Sha256::digest(b"scores")),
        "runtime":{"runtime_sha256":"","python_sha256":"","torch":"","transformers":""}});
    fs::write(
        t.root.join("engine"),
        format!(
            "#!/bin/sh\nset -eu\ncat > {input}\nenv > {env}\ntest -f answers-input.json\n\
             printf scores > scores.safetensors\n\
             ran=cpu; [ \"${{BREWERY_ANSWER_DEVICE:-}}\" != gpu ] || ran='gpu: Test GPU'\n\
             [ ! -f {root}/ran-on ] || ran=$(cat {root}/ran-on)\n\
             says=',\"precision\":\"float32\"'; [ ! -f {root}/says ] || says=$(cat {root}/says)\n\
             printf '%s' '{outcome}' | sed \"s/}}$/,\\\"device\\\":\\\"$ran\\\"$says}}/\"\necho\n",
            input = t.root.join("engine-input").display(),
            env = t.root.join("engine-env").display(),
            root = t.root.display(),
        ),
    )
    .unwrap();
}

/// What the engine of a score job got: only the pinned runtime and its own
/// keys of the worker environment.
fn check_score_run(t: &Rig, id: &str) -> Value {
    let done = t.wait(id, "succeeded");
    assert!(!done.to_string().contains("private"), "{done}");
    let env = fs::read_to_string(t.root.join("engine-env")).unwrap();
    assert!(env.contains("BREWERY_QWEN4_DIRECTION_RUNTIME="), "{env}");
    assert!(!env.contains("must-not-pass"));
    assert!(!t.root.join("b/jobs").join(id).join("work").exists());
    let kept = t
        .root
        .join("b/neuron-scores")
        .join(format!("{id}.safetensors"));
    assert_eq!(
        fs::metadata(kept).unwrap().permissions().mode() & 0o777,
        0o600
    );
    serde_json::from_slice(&fs::read(t.root.join("engine-input")).unwrap()).unwrap()
}

#[test]
fn a_remote_editor_scores_an_indexed_revision_with_a_closed_environment() {
    use brewery_worker::neuron_score;
    let t = Rig::new();
    let snapshot = t.src.join("snapshot");
    let pin = synthetic_qwen_snapshot(&snapshot);
    let backing = t.root.join("brewery-private-hf-scratch");
    std::os::unix::fs::DirBuilderExt::mode(&mut fs::DirBuilder::new(), 0o700)
        .create(&backing)
        .unwrap();
    let options = judged_cache(&t, &pin);
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["weight_editor_host"] = json!("b");
    config["indexed_scratch_root"] = json!(backing);
    config["engine_env"] = json!({"BREWERY_UNRELATED_SECRET":"must-not-pass", "BREWERY_REGISTERED_EVALUATION_CACHE": t.root.join("private-cache")});
    fs::write(&t.b, config.to_string()).unwrap();
    t.dispatch(
        "start",
        "producer",
        Some(
            &json!({"kind":"scratch_indexed_hf","options":{"parent_sha256":pin},
            "inputs":[{"id":"library","host":"b","path":snapshot,"kind":"hf"}]}),
        ),
    );
    t.wait("producer", "succeeded");
    score_engine(&t, &options);
    let job = |path: &Path, pin: &str| {
        json!({"kind":neuron_score::JOB,"options":options,
            "inputs":[{"id":"producer","host":"b","path":path,"kind":"hf",
                "indexed_qwen4_direction_source":pin}]})
    };
    // Without the runtime, and for another tree, nothing starts.
    let refused = t.dispatch("start", "no-runtime", Some(&job(&snapshot, &pin)));
    assert!(
        refused["error"]
            .as_str()
            .unwrap()
            .contains("DIRECTION_RUNTIME"),
        "{refused}"
    );
    config["engine_env"]["BREWERY_QWEN4_DIRECTION_RUNTIME"] = json!(t.root.join("runtime"));
    fs::write(&t.b, config.to_string()).unwrap();
    let refused = t.dispatch("start", "wrong-pin", Some(&job(&snapshot, &"0".repeat(64))));
    assert_eq!(refused["state"], "failed", "{refused}");
    assert!(!t.root.join("engine-env").exists());
    // Scoring reserves the GPU too: its weights fill most of a unified memory.
    let queue = t.root.join("gpu-queue");
    fs::write(
        &queue,
        format!(
            "#!/bin/sh\nset -eu\necho \"$*\" > {}\nsleep 1.2\n\
             while [ \"$1\" != -- ]; do shift; done; shift; exec \"$@\"\n",
            t.root.join("queue-args").display()
        ),
    )
    .unwrap();
    fs::set_permissions(&queue, fs::Permissions::from_mode(0o700)).unwrap();
    config["exl3_gpu_queue"] = json!(queue);
    fs::write(&t.b, config.to_string()).unwrap();
    t.dispatch("start", "score", Some(&job(&snapshot, &pin)));
    let input = check_score_run(&t, "score");
    let args = fs::read_to_string(t.root.join("queue-args")).unwrap();
    assert!(
        args.contains("--resource gpu --exclusive --flock gpu"),
        "{args}"
    );
    let done = t.dispatch("status", "score", None);
    assert!(
        done["result"]["queued_secs"].as_u64().unwrap() >= 1,
        "{done}"
    );
    // The engine reads the private tree of the producer, staged by the worker.
    assert!(
        Path::new(input["inputs"][0]["path"].as_str().unwrap()).starts_with(&backing),
        "{input}"
    );
    let env = fs::read_to_string(t.root.join("engine-env")).unwrap();
    let stage = env
        .lines()
        .find_map(|line| line.strip_prefix("BREWERY_QWEN4_DIRECTION_STAGE="))
        .unwrap();
    assert!(Path::new(stage).starts_with(&backing) && !Path::new(stage).exists());
    assert!(!env.contains("BREWERY_REGISTERED_EVALUATION_CACHE="));
    let staged = t.root.join("verified");
    let source = Path::new(input["inputs"][0]["path"].as_str().unwrap());
    brewery_worker::qwen4_direction::with_checkpoint(source, &pin, &staged, || {
        assert_eq!(fixture_tree_pin(&staged), pin);
        Ok(())
    })
    .unwrap();
}

/// A local editor's private score job, with a GPU queue and the ROCm runtime.
struct ScoreRig {
    t: Rig,
    options: Value,
    job: Value,
}

impl ScoreRig {
    fn new() -> Self {
        use brewery_worker::neuron_score;
        let t = Rig::new();
        let private = t.root.join("private");
        fs::create_dir(&private).unwrap();
        let model = private.join("model.safetensors");
        fs::write(&model, b"weights").unwrap();
        let pin = format!("{:x}", Sha256::digest(b"weights"));
        let assets = t.src.join("assets");
        fs::create_dir(&assets).unwrap();
        fs::write(assets.join("config.json"), "{}").unwrap();
        let options = judged_cache(&t, &pin);
        score_engine(&t, &options);
        let queue = t.root.join("gpu-queue");
        fs::write(
            &queue,
            format!(
                "#!/bin/sh\nset -eu\necho \"$*\" > {}\n\
                 while [ \"$1\" != -- ]; do shift; done; shift; exec \"$@\"\n",
                t.root.join("queue-args").display()
            ),
        )
        .unwrap();
        fs::set_permissions(&queue, fs::Permissions::from_mode(0o700)).unwrap();
        let job = json!({"kind":neuron_score::JOB,"options":options,"inputs":[
            {"id":"scratch","host":"b","path":model,"kind":"safetensors"},
            {"id":"assets","host":"b","path":assets,"kind":"assets"}]});
        Self { t, options, job }
    }

    fn start(&self, id: &str, env: Value, options: Value) -> Value {
        let model = self.job["inputs"][0]["path"].clone();
        let pin = self.options["model_sha256"].clone();
        let mut config: Value = serde_json::from_slice(&fs::read(&self.t.b).unwrap()).unwrap();
        config["engine_env"] = env;
        config["gpu_admission"] = json!({"queue": self.t.root.join("gpu-queue")});
        config["scratch_access"] = json!({"job_id":id,"paths":{(model.as_str().unwrap()):pin}});
        fs::write(&self.t.b, config.to_string()).unwrap();
        fs::set_permissions(&self.t.b, fs::Permissions::from_mode(0o600)).unwrap();
        let mut job = self.job.clone();
        job["options"] = options;
        self.t.dispatch("start", id, Some(&job))
    }

    fn env(&self, device: &str, rocm: bool) -> Value {
        let mut env = json!({"BREWERY_QWEN4_DIRECTION_RUNTIME":self.t.root.join("runtime")});
        if rocm {
            env["BREWERY_QWEN4_ROCM_RUNTIME"] = json!(self.t.root.join("rocm"));
        }
        if !device.is_empty() {
            env["BREWERY_ANSWER_DEVICE"] = json!(device);
        }
        env
    }
}

#[test]
fn a_score_on_the_gpu_gets_the_rocm_runtime_the_device_and_the_queue() {
    let rig = ScoreRig::new();
    rig.start("score", rig.env("gpu", true), rig.options.clone());
    rig.t.wait("score", "succeeded");
    let env = fs::read_to_string(rig.t.root.join("engine-env")).unwrap();
    assert!(env.contains("BREWERY_ANSWER_DEVICE=gpu\n"), "{env}");
    assert!(env.contains("BREWERY_QWEN4_ROCM_RUNTIME="), "{env}");
    let args = fs::read_to_string(rig.t.root.join("queue-args")).unwrap();
    assert!(args.contains("--resource gpu"), "{args}");
}

#[test]
fn a_score_takes_the_device_that_is_asked_and_never_another_one() {
    let rig = ScoreRig::new();
    // The CPU needs no ROCm runtime and names its device to the engine.
    rig.start("cpu", rig.env("cpu", true), rig.options.clone());
    rig.t.wait("cpu", "succeeded");
    let env = fs::read_to_string(rig.t.root.join("engine-env")).unwrap();
    assert!(env.contains("BREWERY_ANSWER_DEVICE=cpu\n"), "{env}");
    fs::remove_file(rig.t.root.join("engine-env")).unwrap();
    rig.start("no-runtime", rig.env("gpu", false), rig.options.clone());
    let failed = rig.t.wait("no-runtime", "failed").to_string();
    assert!(failed.contains("Qwen4 ROCm runtime"), "{failed}");
    // A search asks for the device of its earlier rounds.
    let mut pinned = rig.options.clone();
    pinned["device"] = json!("gpu: Test GPU");
    rig.start("changed", rig.env("cpu", true), pinned);
    let failed = rig.t.wait("changed", "failed").to_string();
    assert!(failed.contains("The device changed"), "{failed}");
    assert!(!rig.t.root.join("engine-env").exists());
}

#[test]
fn a_score_result_must_name_the_chosen_device_and_float32() {
    let rig = ScoreRig::new();
    let fails = |id: &str, ran_on: &str, says: &str| {
        fs::write(rig.t.root.join("ran-on"), ran_on).unwrap();
        fs::write(rig.t.root.join("says"), says).unwrap();
        rig.start(id, rig.env("gpu", true), rig.options.clone());
        let failed = rig.t.wait(id, "failed");
        assert!(
            !rig.t
                .root
                .join("b/neuron-scores")
                .join(format!("{id}.json"))
                .exists(),
            "{failed}"
        );
    };
    let float32 = ",\"precision\":\"float32\"";
    // The GPU was chosen, and a standalone score pins no device.
    fails("cpu", "cpu", float32);
    fails("no-type", "gpu: Test GPU", "");
    fails("bf16", "gpu: Test GPU", ",\"precision\":\"bfloat16\"");
}

#[test]
fn a_local_editor_scores_only_the_granted_dense_revision() {
    use brewery_worker::neuron_score;
    let t = Rig::new();
    let private = t.root.join("private");
    fs::create_dir(&private).unwrap();
    let model = private.join("model.safetensors");
    fs::write(&model, b"weights").unwrap();
    let pin = format!("{:x}", Sha256::digest(b"weights"));
    let assets = t.src.join("assets");
    fs::create_dir(&assets).unwrap();
    fs::write(assets.join("config.json"), "{}").unwrap();
    let options = judged_cache(&t, &pin);
    score_engine(&t, &options);
    let mut config: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    config["engine_env"] = json!({"BREWERY_UNRELATED_SECRET":"must-not-pass",
        "BREWERY_QWEN4_DIRECTION_RUNTIME":t.root.join("runtime")});
    config["scratch_access"] = json!({"job_id":"score","paths":{(model.to_str().unwrap()):pin}});
    fs::write(&t.b, config.to_string()).unwrap();
    fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
    let job = json!({"kind":neuron_score::JOB,"options":options,"inputs":[
        {"id":"scratch","host":"b","path":model,"kind":"safetensors"},
        {"id":"assets","host":"b","path":assets,"kind":"assets"}]});
    // A grant for one job does not admit another one.
    let mut start = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
    start
        .env("BREWERY_DISPATCH_CONFIG", &t.dispatch)
        .args(["start", "b", "other"]);
    let (_, refused) = output_with_status(start, Some(&job));
    assert!(
        refused.to_string().contains("scoped to one job"),
        "{refused}"
    );
    // No room for the score files: nothing runs.
    config["disk_reserve_bytes"] = json!(1_u64 << 50);
    fs::write(&t.b, config.to_string()).unwrap();
    t.dispatch("start", "score", Some(&job));
    let refused = t.wait("score", "failed");
    assert!(refused.to_string().contains("disk reserve"), "{refused}");
    config["disk_reserve_bytes"] = json!(0);
    assert!(!t.root.join("engine-env").exists());
    config["scratch_access"]["job_id"] = json!("score-2");
    fs::write(&t.b, config.to_string()).unwrap();
    t.dispatch("start", "score-2", Some(&job));
    check_score_run(&t, "score-2");
}

#[test]
fn an_answer_check_holds_the_gpu_only_for_a_gpu_run_and_never_falls_back() {
    use brewery_worker::judge;
    let t = Rig::new();
    let private = t.root.join("private");
    fs::create_dir(&private).unwrap();
    let models =
        ["parent", "child"].map(|n| converted(&t, &format!("convert-{n}"), n, n.as_bytes()));
    let inputs: Vec<_> = models
        .iter()
        .zip(["parent", "child"])
        .map(|((path, sha), id)| json!({"kind":"gguf","host":"b","path":path,"sha256":sha,"id":id}))
        .collect();
    let file = |name: &str| {
        let path = private.join(name);
        fs::write(&path, name).unwrap();
        path
    };
    let script = |name: &str, body: String| {
        let path = t.root.join(name);
        fs::write(&path, format!("#!/bin/sh\nset -eu\n{body}")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        path
    };
    let (ran, queued, probe) = (
        t.root.join("engine-env"),
        t.root.join("queue-args"),
        t.root.join("probe-fails"),
    );
    // The device probe, and a run that ends with its environment recorded.
    script(
        "engine",
        format!(
            "if [ \"${{1:-}}\" = --answer-device ]; then\n\
             if [ -f {probe} ]; then echo 'brewery-engine: the device is gpu and the GPU cannot be used' >&2; exit 1; fi\n\
             printf '%s\\n' '{{\"device\":\"gpu: Test GPU\"}}'; exit; fi\n\
             cat >/dev/null; env > {ran}; exit 1\n",
            probe = probe.display(),
            ran = ran.display()
        ),
    );
    let queue = script(
        "gpu-queue",
        format!(
            "echo \"$*\" > {}\nwhile [ \"$1\" != -- ]; do shift; done; shift; exec \"$@\"\n",
            queued.display()
        ),
    );
    let python = t.root.join("python");
    fs::create_dir_all(python.join("bin")).unwrap();
    fs::create_dir_all(python.join("lib/python3.12")).unwrap();
    fs::write(python.join("bin/python"), "").unwrap();
    let base: Value = serde_json::from_slice(&fs::read(&t.b).unwrap()).unwrap();
    let run = |id: &str, extra: Value, stock: Option<&str>| {
        let mut config = base.clone();
        config["weight_editor_host"] = json!("b");
        config["exl3_gpu_queue"] = json!(queue);
        config["engine_env"] = json!({
            "BREWERY_RUNTIME_EVAL": file("helper"), "BREWERY_RUNTIME_EVAL_SHA256": "c".repeat(64),
            "BREWERY_RUNTIME_EVAL_PYTHON": python.join("bin/python"),
            "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": "c".repeat(64),
            "BREWERY_GGUF_LLAMA_SERVER": file("llama-server"),
            "BREWERY_GGUF_LLAMA_SERVER_SHA256": "c".repeat(64),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": file("libfixture.so"),
            "BREWERY_OFFLINE_PYTHON_STDLIB": python.join("lib/python3.12"),
            "BREWERY_REGISTERED_EVALUATION_CACHE": private,
            "BREWERY_JUDGE_GGUF": file("judge.gguf"),
            "BREWERY_JUDGE_GGUF_SHA256": "c".repeat(64)
        });
        for (key, value) in extra.as_object().unwrap() {
            config["engine_env"][key] = value.clone();
        }
        fs::write(&t.b, config.to_string()).unwrap();
        fs::set_permissions(&t.b, fs::Permissions::from_mode(0o600)).unwrap();
        let mut options = json!({"set":{"name":"garden","sha256":"a".repeat(64),"size_per_side":1,
            "rows_per_side":1},"cap_tokens":64,"judge":"local"});
        if let Some(device) = stock {
            options["stock"] = json!({"model_sha256":"1".repeat(64),"device":device});
        }
        let _ = fs::remove_file(&ran);
        let _ = fs::remove_file(&queued);
        let reply = t.dispatch(
            "start",
            id,
            Some(&json!({"kind":judge::JOB,"inputs":inputs,"options":options})),
        );
        assert_eq!(reply["state"], "queued", "{reply}");
        t.wait(id, "failed")
    };
    let engine_env = || fs::read_to_string(&ran).unwrap();

    // Automatic, and no approved GPU libraries: the CPU, with no GPU lock.
    run("cpu-auto", json!({}), None);
    assert!(!queued.exists());
    assert!(engine_env().contains("BREWERY_ANSWER_DEVICE=cpu\n"));

    // Automatic with libraries: the reported GPU, through the GPU lock.
    let libraries = json!({"BREWERY_GPU_LIBRARIES": private});
    run("gpu-auto", libraries, None);
    let args = fs::read_to_string(&queued).unwrap();
    assert!(
        args.contains("--resource gpu --exclusive --flock gpu"),
        "{args}"
    );
    assert!(engine_env().contains("BREWERY_ANSWER_DEVICE=gpu\n"));
    assert!(engine_env().contains("BREWERY_GPU_LIBRARIES="));

    // A GPU that cannot be used fails the job with its reason.
    fs::write(&probe, "").unwrap();
    let failed = run("gpu-broken", json!({"BREWERY_ANSWER_DEVICE":"gpu"}), None);
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("the GPU cannot be used"),
        "{failed}"
    );
    assert!(!ran.exists() && !queued.exists(), "nothing ran");
    fs::remove_file(&probe).unwrap();

    // A campaign of CPU records never runs on the GPU, and the reverse.
    for (id, setting, record) in [
        ("mixed-a", "gpu", "cpu"),
        ("mixed-b", "cpu", "gpu: Test GPU"),
    ] {
        let failed = run(id, json!({"BREWERY_ANSWER_DEVICE":setting}), Some(record));
        assert!(
            failed["error"]
                .as_str()
                .unwrap()
                .starts_with(brewery_worker::device::CHANGED),
            "{failed}"
        );
        assert!(!ran.exists(), "nothing ran");
    }
    // The automatic setting follows the device of the records.
    run(
        "kept-cpu",
        json!({"BREWERY_GPU_LIBRARIES": private}),
        Some("cpu"),
    );
    assert!(!queued.exists() && engine_env().contains("BREWERY_ANSWER_DEVICE=cpu\n"));
}

/// A remote editor `b` with two private GGUF files, a GPU queue that is found
/// through `PATH`, and an engine that answers the device probe.
struct GpuRig {
    t: Rig,
    inputs: Vec<Value>,
}

impl GpuRig {
    fn script(&self, name: &str, body: &str) -> PathBuf {
        let path = self.t.root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, body).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        path
    }

    fn at(&self, name: &str) -> PathBuf {
        self.t.root.join(name)
    }

    fn new() -> Self {
        let t = Rig::new();
        fs::create_dir(t.root.join("private")).unwrap();
        let inputs = ["parent", "child"]
            .map(|n| {
                let (path, sha) = converted(&t, &format!("convert-{n}"), n, n.as_bytes());
                json!({"kind":"gguf","host":"b","path":path,"sha256":sha,"id":n})
            })
            .to_vec();
        let rig = Self { t, inputs };
        // The probe can be slow; a run waits for `release`, then ends.
        rig.script(
            "engine",
            &format!(
                "#!/bin/sh\nset -eu\ncd_=$PWD\n\
                 if [ \"${{1:-}}\" = --answer-device ]; then\n\
                 if [ -f {root}/probe-hangs ]; then touch {root}/probing; exec sleep 60; fi\n\
                 printf '%s\\n' '{{\"device\":\"gpu: Test GPU\"}}'; exit; fi\n\
                 cat >/dev/null; env > {root}/engine-env; exit 1\n",
                root = rig.t.root.display()
            ),
        );
        // A queue is a script that finds its interpreter and tools by PATH.
        rig.script(
            "bin/queue-interpreter",
            &format!(
                "#!/bin/sh\nset -eu\nshift\necho \"$*\" >> {root}/queue-args\n\
                 echo \"$HOST_QUEUE_CONFIG\" > {root}/queue-config\n\
                 if [ -f {root}/busy ]; then\n\
                 echo 'resource-queue: ticket gpu-1: waiting, position 1, about 9 s' >&2\n\
                 trap 'touch {root}/ticket-cancelled; exit 1' TERM\n\
                 while [ -f {root}/busy ]; do sleep .05; done; fi\n\
                 while [ \"$1\" != -- ]; do shift; done; shift; exec \"$@\"\n",
                root = rig.t.root.display()
            ),
        );
        rig.script("gpu-queue", "#!/usr/bin/env queue-interpreter\n");
        rig
    }

    fn configure(&self, extra: Value) {
        let private = self.at("private");
        let file = |name: &str| {
            let path = private.join(name);
            fs::write(&path, name).unwrap();
            path
        };
        let python = self.at("python");
        fs::create_dir_all(python.join("bin")).unwrap();
        fs::create_dir_all(python.join("lib/python3.12")).unwrap();
        fs::write(python.join("bin/python"), "").unwrap();
        let mut config: Value = serde_json::from_slice(&fs::read(&self.t.b).unwrap()).unwrap();
        config["weight_editor_host"] = json!("b");
        config["exl3_gpu_queue"] = json!(self.at("gpu-queue"));
        config["engine_env"] = json!({
            "BREWERY_RUNTIME_EVAL": file("helper"), "BREWERY_RUNTIME_EVAL_SHA256": "c".repeat(64),
            "BREWERY_RUNTIME_EVAL_PYTHON": python.join("bin/python"),
            "BREWERY_RUNTIME_EVAL_PYTHON_SHA256": "c".repeat(64),
            "BREWERY_GGUF_LLAMA_SERVER": file("llama-server"),
            "BREWERY_GGUF_LLAMA_SERVER_SHA256": "c".repeat(64),
            "BREWERY_OFFLINE_SYSTEM_LIBRARIES": file("libfixture.so"),
            "BREWERY_OFFLINE_PYTHON_STDLIB": python.join("lib/python3.12"),
            "BREWERY_REGISTERED_EVALUATION_CACHE": private,
            "BREWERY_JUDGE_GGUF": file("judge.gguf"),
            "BREWERY_JUDGE_GGUF_SHA256": "c".repeat(64),
            "BREWERY_GPU_LIBRARIES": private
        });
        for (key, value) in extra.as_object().unwrap() {
            config["engine_env"][key] = value.clone();
        }
        fs::write(&self.t.b, config.to_string()).unwrap();
        fs::set_permissions(&self.t.b, fs::Permissions::from_mode(0o600)).unwrap();
    }

    /// Start through a dispatcher whose environment is the one of a login.
    fn start(&self, id: &str) {
        let body = json!({"kind":brewery_worker::judge::JOB,"inputs":self.inputs,
            "options":{"set":{"name":"garden","sha256":"a".repeat(64),"size_per_side":1,
            "rows_per_side":1},"cap_tokens":64,"judge":"local"}});
        let mut command = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
        command
            .env("BREWERY_DISPATCH_CONFIG", &self.t.dispatch)
            .env(
                "PATH",
                format!("{}:/usr/bin:/bin", self.at("bin").display()),
            )
            .env("HOST_QUEUE_CONFIG", "private-store")
            .args(["start", "b", id]);
        let reply = output(command, Some(&body));
        assert_eq!(reply["state"], "queued", "{reply}");
    }

    fn until(&self, what: impl Fn() -> bool) {
        let until = Instant::now() + Duration::from_secs(8);
        while !what() {
            assert!(Instant::now() < until, "timed out");
            thread::sleep(Duration::from_millis(20));
        }
    }
}

#[test]
fn the_gpu_queue_gets_the_login_environment_and_the_engine_does_not() {
    let rig = GpuRig::new();
    rig.configure(json!({}));
    rig.start("queued-run");
    rig.t.wait("queued-run", "failed");
    let config = fs::read_to_string(rig.at("queue-config")).unwrap();
    assert_eq!(config, "private-store\n");
    let env = fs::read_to_string(rig.at("engine-env")).unwrap();
    assert!(env.contains("BREWERY_ANSWER_DEVICE=gpu\n"), "{env}");
    assert!(!env.contains("HOST_QUEUE_CONFIG"), "{env}");
    assert!(!env.contains(&rig.at("bin").display().to_string()), "{env}");
}

#[test]
fn a_job_that_waits_for_the_gpu_says_so_and_can_be_cancelled() {
    let rig = GpuRig::new();
    rig.configure(json!({}));
    fs::write(rig.at("busy"), "").unwrap();
    rig.start("waiting");
    rig.until(|| {
        rig.t.dispatch("status", "waiting", None)["progress"]
            .as_str()
            .is_some_and(|p| p.starts_with("Waiting for the GPU queue"))
    });
    rig.t.dispatch("cancel", "waiting", None);
    rig.t.wait("waiting", "cancelled");
    assert!(
        rig.at("ticket-cancelled").exists(),
        "the queue saw the stop"
    );
    assert!(!rig.at("engine-env").exists(), "no engine ran");
}

#[test]
fn a_cancel_during_the_device_probe_takes_no_gpu() {
    let rig = GpuRig::new();
    rig.configure(json!({}));
    fs::write(rig.at("probe-hangs"), "").unwrap();
    rig.start("probing");
    rig.until(|| rig.at("probing").exists());
    rig.t.dispatch("cancel", "probing", None);
    rig.t.wait("probing", "cancelled");
    assert!(!rig.at("queue-args").exists(), "nothing was admitted");
}

/// A local editor's private answer check: the scratch config names its GPU
/// admission apart from the `admission` of GPU weight edits.
#[test]
fn a_scratch_answer_check_takes_its_scoped_gpu_admission() {
    let rig = GpuRig::new();
    rig.configure(json!({"BREWERY_ALLOW_GPU_LOAD":"0"}));
    let mut config: Value = serde_json::from_slice(&fs::read(&rig.t.b).unwrap()).unwrap();
    let object = config.as_object_mut().unwrap();
    object.remove("weight_editor_host");
    object.remove("exl3_gpu_queue");
    config["gpu_admission"] = json!({"queue": rig.at("gpu-queue")});
    // Pinned private files outside the worker state, as scratch revisions.
    let inputs: Vec<_> = ["parent", "child"]
        .iter()
        .map(|name| {
            let path = rig.at("private").join(format!("{name}.gguf"));
            fs::write(&path, name).unwrap();
            let sha = format!("{:x}", Sha256::digest(name.as_bytes()));
            json!({"kind":"gguf","host":"b","path":path,"sha256":sha,"id":"scratch"})
        })
        .collect();
    let paths: serde_json::Map<_, _> = inputs
        .iter()
        .map(|i| (i["path"].as_str().unwrap().to_owned(), i["sha256"].clone()))
        .collect();
    config["scratch_access"] = json!({"job_id":"private-run","paths":paths});
    fs::write(&rig.t.b, config.to_string()).unwrap();
    let rig = GpuRig { inputs, ..rig };
    rig.start("private-run");
    rig.t.wait("private-run", "failed");
    let args = fs::read_to_string(rig.at("queue-args")).unwrap();
    assert!(args.contains("--resource gpu"), "{args}");
    assert!(rig.at("engine-env").exists(), "the engine ran");
}

/// The queue starts the engine in a session of its own, so the end of the
/// supervisor does not reach it through any process group.
#[test]
fn a_killed_supervisor_leaves_no_engine_and_no_queue() {
    let rig = GpuRig::new();
    rig.configure(json!({}));
    rig.script(
        "engine",
        &format!(
            "#!/bin/sh\nif [ \"${{1:-}}\" = --answer-device ]; then\n\
             printf '%s\\n' '{{\"device\":\"gpu: Test GPU\"}}'; exit; fi\n\
             cat >/dev/null; echo $$ > {root}/engine-pid; exec sleep 60\n",
            root = rig.t.root.display()
        ),
    );
    // As resource-queue: the command runs in a new session under the queue.
    rig.script(
        "bin/queue-interpreter",
        &format!(
            "#!/bin/sh\necho $$ > {root}/queue-pid\n\
             while [ \"$1\" != -- ]; do shift; done; shift; setsid --wait \"$@\"\n",
            root = rig.t.root.display()
        ),
    );
    rig.start("orphan");
    let pid = |name: &str| {
        fs::read_to_string(rig.at(name))
            .ok()
            .and_then(|text| text.trim().parse::<i32>().ok())
    };
    rig.until(|| pid("engine-pid").is_some());
    let (engine, queue) = (pid("engine-pid").unwrap(), pid("queue-pid").unwrap());
    let stat = |pid: i32| fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
    let supervisor: i32 = stat(queue)
        .rsplit(") ")
        .next()
        .and_then(|rest| rest.split(' ').nth(1))
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        stat(supervisor).contains("brewery-worker"),
        "{}",
        stat(supervisor)
    );
    assert_eq!(unsafe { libc::kill(supervisor, libc::SIGKILL) }, 0);
    let gone = |pid: i32| {
        let stat = stat(pid);
        stat.is_empty() || stat.contains(") Z ")
    };
    let until = Instant::now() + Duration::from_secs(8);
    while !(gone(engine) && gone(queue)) {
        if Instant::now() >= until {
            unsafe { libc::kill(engine, libc::SIGKILL) };
            panic!("engine gone {}, queue gone {}", gone(engine), gone(queue));
        }
        thread::sleep(Duration::from_millis(20));
    }
}
