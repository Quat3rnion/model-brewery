//! A source above the 64 MiB fallback through the real dispatcher, worker,
//! engine and SafeTensors helper.
//! Run with: cargo build -p brewery-engine, then
//! BREWERY_TEST_GGUF_PY=<gguf-py> cargo test -p brewery-worker --test weight_prepare -- --ignored
use brewery_worker::worker_settings::{Lane, Overrides, Proof, Settings};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const WORKER: &str = env!("CARGO_BIN_EXE_brewery-worker");

struct Rig {
    root: PathBuf,
    dispatch: PathBuf,
}

impl Rig {
    fn dispatcher(&self, args: &[&str], body: Option<&Value>) -> Value {
        let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"))
            .env("BREWERY_DISPATCH_CONFIG", &self.dispatch)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        if let Some(body) = body {
            stdin.write_all(body.to_string().as_bytes()).unwrap();
        }
        drop(stdin);
        serde_json::from_slice(&child.wait_with_output().unwrap().stdout).unwrap()
    }

    fn run(&self, id: &str, job: Value, proof: Option<&Proof>) -> Value {
        let started = match proof {
            Some(proof) => {
                let settings = Settings::new(
                    Lane::Editor,
                    1,
                    "binding",
                    Overrides::default(),
                    Some(proof.clone()),
                )
                .unwrap();
                self.dispatcher(
                    &["start-configured", "b", id],
                    Some(&json!({"job":job,"settings":settings})),
                )
            }
            None => self.dispatcher(&["start", "b", id], Some(&job)),
        };
        if started["state"] == "failed" {
            return started;
        }
        let until = Instant::now() + Duration::from_secs(120);
        loop {
            let reply = self.dispatcher(&["status", "b", id], None);
            if !matches!(reply["state"].as_str(), Some("queued" | "running")) {
                return reply;
            }
            assert!(Instant::now() < until, "{reply}");
            thread::sleep(Duration::from_millis(100));
        }
    }

    fn succeed(&self, id: &str, job: Value, proof: &Proof) -> Value {
        let done = self.run(id, job, Some(proof));
        let log = self
            .root
            .join("state/jobs")
            .join(id)
            .join("engine-stderr.log");
        assert_eq!(
            done["state"],
            "succeeded",
            "{done} {}",
            fs::read_to_string(log).unwrap_or_default()
        );
        done["result"].clone()
    }
}

fn tree(root: &Path) -> Vec<String> {
    let mut pending = vec![root.to_path_buf()];
    let mut names = Vec::new();
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                names.push(
                    path.strip_prefix(root)
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .to_owned(),
                );
            }
        }
    }
    names
}

fn shard(name: &str, values: &[f32], padding: usize) -> Vec<u8> {
    let bytes = values.len() * 4;
    let mut header = json!({
        name:{"dtype":"F32","shape":[2,2],"data_offsets":[0,bytes]},
        format!("{name}.padding"):{"dtype":"U8","shape":[padding],"data_offsets":[bytes,bytes + padding]},
    })
    .to_string()
    .into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    out.resize(out.len() + padding, 7);
    out
}

#[test]
#[ignore = "requires the built engine, NumPy and the pinned gguf-py checkout"]
fn a_prepared_large_source_can_be_read_proposed_and_applied() {
    let gguf = std::env::var("BREWERY_TEST_GGUF_PY").unwrap();
    let tmp = tempfile::Builder::new()
        .prefix("brewery-prepared-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let engine = Path::new(WORKER).with_file_name("brewery-engine");
    assert!(engine.is_file(), "build brewery-engine first");
    let tools = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools")
        .canonicalize()
        .unwrap();
    // With BREWERY_TEST_PACKAGED_WEIGHT_RUNTIME, the installed launcher and
    // its Bubblewrap sandbox run instead of the source helpers.
    let packaged = std::env::var_os("BREWERY_TEST_PACKAGED_WEIGHT_RUNTIME").map(PathBuf::from);
    let [helper, tuner] = ["edit", "tune"].map(|name| {
        if let Some(packaged) = &packaged {
            return packaged.join(format!("brewery-weight-{name}"));
        }
        let path = root.join(name);
        fs::write(
            &path,
            format!(
                "#!/bin/sh\nexport PYTHONPATH='{gguf}'\nexec /usr/bin/python3 -B '{}/weight_{name}.py' \"$@\"\n",
                tools.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        path
    });
    let src = root.join("source");
    fs::create_dir(&src).unwrap();
    let config = root.join("worker.json");
    fs::write(
        &config,
        json!({"root":root.join("state"),"source_roots":[src],"engine":engine,
            "disk_reserve_bytes":0,"engine_env":{"BREWERY_WEIGHT_EDIT":helper,"BREWERY_WEIGHT_TUNE":tuner,
            "BREWERY_WEIGHT_SAFETENSORS":"1","BREWERY_WEIGHT_VISUAL":"1",
            "BREWERY_WEIGHT_SAFETENSORS_VERIFY_BYTES":"67108864"}})
        .to_string(),
    )
    .unwrap();
    let dispatch = root.join("dispatch.json");
    fs::write(
        &dispatch,
        json!({"hosts":{"b":{"local":true,"worker":WORKER,"config":config}}}).to_string(),
    )
    .unwrap();
    let rig = Rig { root, dispatch };

    let standalone = src.join("model.safetensors");
    fs::write(
        &standalone,
        shard("layer.weight", &[1., 2., 3., 4.], 65 << 20),
    )
    .unwrap();
    let hf = src.join("model.hf");
    fs::create_dir(&hf).unwrap();
    let first = "model-00001-of-00002.safetensors";
    let second = "model-00002-of-00002.safetensors";
    fs::write(
        hf.join(first),
        shard("layer.weight", &[1., 2., 3., 4.], 33 << 20),
    )
    .unwrap();
    fs::write(
        hf.join(second),
        shard("other.weight", &[5., 6., 7., 8.], 33 << 20),
    )
    .unwrap();
    fs::write(
        hf.join("model.safetensors.index.json"),
        json!({"weight_map":{"layer.weight":first,"layer.weight.padding":first,
            "other.weight":second,"other.weight.padding":second}})
        .to_string(),
    )
    .unwrap();

    // The shape of a Hub download: a client cache and code beside the model.
    fs::create_dir_all(hf.join(".cache/huggingface/download")).unwrap();
    let cache = hf.join(".cache/huggingface/download/config.json.metadata");
    fs::write(&cache, "commit").unwrap();
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::write(hf.join(name), "{}").unwrap();
    }
    // Every top-level file is a member and reaches the edited copy.
    let extras = [
        "README.md",
        "LICENSE",
        "modeling_fixture.py",
        "chat_template.jinja",
        ".gitattributes",
    ];
    for name in extras {
        fs::write(hf.join(name), format!("{name}\n")).unwrap();
    }
    // Subfolders of a real snapshot, and the compiled files that are ignored.
    let nested = [
        "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/merges.txt",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/vocab.json",
        "mtp/deeper/overlay.safetensors",
    ];
    for name in nested
        .iter()
        .chain(&["__pycache__/modeling.cpython-312.pyc"])
    {
        let path = hf.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, format!("{name}\n")).unwrap();
    }
    // A source below the fallback limit takes the copy instead of the record.
    let small = src.join("small.hf");
    fs::create_dir_all(small.join("tokenizer-compat")).unwrap();
    fs::write(
        small.join(first),
        shard("layer.weight", &[1., 2., 3., 4.], 16),
    )
    .unwrap();
    fs::write(
        small.join("model.safetensors.index.json"),
        json!({"weight_map":{"layer.weight":first,"layer.weight.padding":first}}).to_string(),
    )
    .unwrap();
    fs::write(small.join("tokenizer-compat/vocab.json"), "{}").unwrap();
    let unproven = rig.run(
        "small",
        json!({"kind":"weight_inspect","inputs":[{"host":"b","kind":"hf","path":small}],
            "options":{"tensor":"layer.weight","index":[0,1]}}),
        None,
    );
    assert_eq!(unproven["result"]["report"]["value"], 2.0, "{unproven}");

    let calibration = src.join("calibration.json");
    let held_out = src.join("held-out.json");
    fs::write(
        &calibration,
        br#"{"activations":[[0,1]],"targets":[[3,4]]}"#,
    )
    .unwrap();
    fs::write(&held_out, br#"{"activations":[[1,0]],"targets":[[1,3]]}"#).unwrap();

    for (kind, source, member) in [
        ("safetensors", &standalone, standalone.clone()),
        ("hf", &hf, hf.join(first)),
    ] {
        let input = json!({"host":"b","kind":kind,"path":source});
        let job =
            |kind: &str, options: Value| json!({"kind":kind,"inputs":[input],"options":options});
        let inspect = job(
            "weight_inspect",
            json!({"tensor":"layer.weight","index":[0,1]}),
        );
        let denied = rig.run(&format!("{kind}-before"), inspect.clone(), None);
        assert_eq!(denied["error_code"], "weight_prepare_required", "{denied}");

        let prepared = rig.run(
            &format!("{kind}-prepare"),
            job("weight_prepare", json!({})),
            None,
        );
        assert_eq!(prepared["state"], "succeeded", "{prepared}");
        let result = &prepared["result"];
        let proof = Proof {
            bundle_sha256: result["bundle_sha256"].as_str().unwrap().into(),
            index_sha256: result["index_sha256"].as_str().unwrap().into(),
        };
        let inspected = rig.succeed(&format!("{kind}-inspect"), inspect.clone(), &proof);
        assert_eq!(inspected["report"]["value"], 2.0);
        let sha = inspected["source_sha256"].clone();
        let listed = rig.succeed(
            &format!("{kind}-list"),
            job(
                "weight_inspect",
                json!({"mode":"inventory","offset":0,"limit":16,"source_sha256":sha}),
            ),
            &proof,
        );
        assert!(listed["report"]["tensors"].as_array().unwrap().len() >= 2);
        let tile = job(
            "weight_inspect",
            json!({"mode":"tile","tensor":"layer.weight","origin":[0,0],"shape":[2,2],"source_sha256":sha}),
        );
        let tiled = rig.succeed(&format!("{kind}-tile"), tile.clone(), &proof);
        assert_eq!(tiled["report"]["values"], json!([[1., 2.], [3., 4.]]));
        let proposed = rig.succeed(
            &format!("{kind}-propose"),
            job(
                "weight_propose",
                json!({"edits":[{"tensor":"layer.weight","index":[0,1],"op":"set","value":6.0}],"source_sha256":sha}),
            ),
            &proof,
        );
        if kind == "hf" {
            fs::write(hf.join(".cache/huggingface/download/later.lock"), "x").unwrap();
        }
        let weights = |path: &Path| json!({"host":"b","kind":"weight-calibration","path":path});
        let tuned = rig.succeed(
            &format!("{kind}-tune"),
            json!({"kind":"weight_tune",
                "inputs":[input, weights(&calibration), weights(&held_out)],
                "options":{"tensor":"layer.weight","indices":[[0,1]],"max_update":1.0,"source_sha256":sha}}),
            &proof,
        );
        assert_eq!(tuned["proposal"]["edits"][0]["after"], 3.0);
        let artifact = &proposed["artifact"];
        let proposal = json!({"host":"b","kind":"weight-edit-proposal","path":artifact["path"]});
        // The proposal is an output of this worker, outside the model folders.
        let copy = src.join(format!("{kind}-proposal.json"));
        fs::copy(artifact["path"].as_str().unwrap(), &copy).unwrap();
        let proposal = json!({"host":"b","kind":proposal["kind"],"path":copy});
        let applied = rig.succeed(
            &format!("{kind}-apply"),
            json!({"kind":"weight_apply","inputs":[input, proposal],
                "options":{"source_sha256":sha,"proposal_sha256":artifact["sha256"]}}),
            &proof,
        );
        assert_eq!(applied["verified"], true);
        if kind == "hf" {
            let output = Path::new(applied["artifact"]["path"].as_str().unwrap());
            for name in extras.iter().chain(&[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors.index.json",
                second,
            ]) {
                assert_eq!(
                    fs::read(output.join(name)).unwrap(),
                    fs::read(hf.join(name)).unwrap(),
                    "{name}"
                );
            }
            for name in nested {
                assert_eq!(
                    fs::read(output.join(name)).unwrap(),
                    fs::read(hf.join(name)).unwrap(),
                    "{name}"
                );
            }
            let mut names = tree(output);
            names.sort();
            let mut expected: Vec<_> = extras
                .iter()
                .chain(&nested)
                .chain(&[
                    "config.json",
                    first,
                    second,
                    "model.safetensors.index.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                ])
                .map(|name| name.to_string())
                .collect();
            expected.sort();
            assert_eq!(names, expected);
            // Only the edited value differs.
            let mut edited = fs::read(hf.join(first)).unwrap();
            let at = 12 + u64::from_le_bytes(edited[..8].try_into().unwrap()) as usize;
            edited[at..at + 4].copy_from_slice(&6f32.to_le_bytes());
            assert_eq!(fs::read(output.join(first)).unwrap(), edited);
        }

        // A same-size change that keeps the recorded stamps: only the chunk
        // check of the consumed bytes can find it.
        let mut bytes = fs::read(&member).unwrap();
        let at = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        bytes[at] ^= 1;
        fs::write(&member, bytes).unwrap();
        let denied = rig.run(&format!("{kind}-changed"), tile.clone(), Some(&proof));
        assert_eq!(denied["error_code"], "weight_source_changed", "{denied}");
        let record = rig
            .root
            .join("state/weight-proofs")
            .join(&proof.bundle_sha256)
            .join(format!("{:x}", Sha256::digest(source.to_str().unwrap())))
            .join("record.json");
        let mut stored: Value = serde_json::from_slice(&fs::read(&record).unwrap()).unwrap();
        for row in stored["members"].as_array_mut().unwrap() {
            use std::os::unix::fs::MetadataExt;
            let path = if kind == "hf" {
                source.join(row["path"].as_str().unwrap())
            } else {
                source.clone()
            };
            let m = fs::metadata(path).unwrap();
            row["stamp"] = json!({"device":m.dev(),"inode":m.ino(),"bytes":m.len(),
                "mtime":[m.mtime(),m.mtime_nsec()],"ctime":[m.ctime(),m.ctime_nsec()]});
        }
        fs::write(&record, stored.to_string()).unwrap();
        let denied = rig.run(&format!("{kind}-chunk"), tile, Some(&proof));
        assert_eq!(denied["state"], "failed", "{denied}");
        assert_eq!(denied["error_code"], "weight_source_changed", "{denied}");
    }
}
