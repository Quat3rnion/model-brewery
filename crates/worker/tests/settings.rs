//! Worker settings and weight preparation through the real dispatcher, worker
//! and detached supervisor, with a fixture engine.
use brewery_worker::worker_settings::{
    Formats, Lane, Overrides, Proof, Settings, ToolChoice, ToolId,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const WORKER: &str = env!("CARGO_BIN_EXE_brewery-worker");

const ENGINE: &str = r#"#!/usr/bin/python3
import json, os, sys, time
if sys.argv[1:] == ['--answer-device']:
    libraries = os.environ.get('BREWERY_GPU_LIBRARIES')
    gpu = libraries and os.environ.get('BREWERY_ANSWER_DEVICE') != 'cpu'
    print(json.dumps({'device': 'gpu: Test GPU' if gpu else 'cpu'}))
    sys.exit()
job = json.load(sys.stdin)
mode = job['options'].get('mode')
if mode == 'sleep':
    time.sleep(60)
elif mode == 'until-released':
    while not os.path.exists(os.path.join(os.path.dirname(__file__), 'release')):
        time.sleep(.05)
elif mode == 'noisy':
    for _ in range(3000):
        sys.stderr.write('n' * 1023 + '\n')
    sys.stderr.flush()
keys = ['BREWERY_CPU_THREADS', 'OMP_NUM_THREADS', 'BREWERY_WEIGHT_PACKED',
        'BREWERY_WEIGHT_CHUNK_INDEX', 'BREWERY_WEIGHT_CHUNK_INDEX_SHA256',
        'BREWERY_WEIGHT_EDIT', 'BREWERY_WEIGHT_SAFETENSORS_VERIFY_BYTES']
print(json.dumps(dict(env={k: os.environ.get(k) for k in keys},
                      cpus=len(os.sched_getaffinity(0)))))
"#;

struct Rig {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    dispatch: PathBuf,
    src: PathBuf,
}

fn script(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn run(mut command: Command, body: Option<&[u8]>) -> Value {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    if let Some(body) = body {
        stdin.write_all(body).unwrap();
    }
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    serde_json::from_slice(&output.stdout).unwrap_or_else(|_| {
        panic!(
            "{} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

impl Rig {
    fn new(edit: impl Fn(&Path, &mut Value)) -> Self {
        let tmp = tempfile::Builder::new()
            .prefix("brewery-settings-")
            .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
            .unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let engine = root.join("engine");
        script(&engine, ENGINE);
        let src = root.join("source");
        fs::create_dir(&src).unwrap();
        let config = root.join("worker.json");
        let mut value = json!({"root":root.join("state"),"source_roots":[src],
            "engine":engine,"disk_reserve_bytes":0,
            "engine_env":{"BREWERY_WEIGHT_EDIT":engine,"BREWERY_WEIGHT_SAFETENSORS":"1",
                "BREWERY_WEIGHT_SAFETENSORS_VERIFY_BYTES":"67108864"}});
        edit(&root, &mut value);
        fs::write(&config, value.to_string()).unwrap();
        let dispatch = root.join("dispatch.json");
        fs::write(
            &dispatch,
            json!({"hosts":{"b":{"local":true,"worker":WORKER,"config":config}}}).to_string(),
        )
        .unwrap();
        Self {
            _tmp: tmp,
            root,
            dispatch,
            src,
        }
    }

    fn dispatcher(&self, args: &[&str], body: Option<&Value>) -> Value {
        let mut command = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
        command
            .env("BREWERY_DISPATCH_CONFIG", &self.dispatch)
            .args(args);
        run(
            command,
            body.map(|b| b.to_string()).as_deref().map(str::as_bytes),
        )
    }

    fn probe(&self, overrides: Overrides) -> Value {
        let settings = settings(overrides, None);
        let reply = self.dispatcher(
            &["settings-probe", "b"],
            Some(&serde_json::to_value(&settings).unwrap()),
        );
        assert_eq!(reply["digest"], settings.digest, "{reply}");
        reply["effective"].clone()
    }

    fn start(&self, id: &str, job: &Value, settings: &Settings) -> Value {
        self.dispatcher(
            &["start-configured", "b", id],
            Some(&json!({"job":job,"settings":settings})),
        )
    }

    fn status(&self, id: &str) -> Value {
        self.dispatcher(&["status", "b", id], None)
    }

    fn finish(&self, id: &str) -> Value {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            let reply = self.status(id);
            if !matches!(reply["state"].as_str(), Some("queued" | "running")) {
                return reply;
            }
            assert!(Instant::now() < until, "{reply}");
            thread::sleep(Duration::from_millis(50));
        }
    }
}

fn settings(overrides: Overrides, proof: Option<Proof>) -> Settings {
    Settings::new(Lane::Editor, 1, "binding", overrides, proof).unwrap()
}

/// An engine job kind, so that the CPU limits apply.
fn fixture(mode: &str) -> Value {
    json!({"kind":"verify","inputs":[],"options":{"mode":mode}})
}

fn tool(path: &Path) -> Option<BTreeMap<ToolId, ToolChoice>> {
    Some(BTreeMap::from([(
        ToolId::WeightEdit,
        ToolChoice {
            path: path.into(),
            sha256: None,
        },
    )]))
}

#[test]
fn a_probe_reports_values_tools_folders_and_the_build() {
    let rig = Rig::new(|_, _| {});
    let other = rig.root.join("other");
    fs::create_dir(&other).unwrap();
    let helper = rig.root.join("helper");
    script(&helper, "#!/bin/sh\necho \"helper 7.1 $*\"\n");
    let effective = rig.probe(Overrides {
        cpu_threads: Some(2),
        directories: Some(vec![other.clone(), rig.root.join("absent")]),
        tools: tool(&helper),
        ..Overrides::default()
    });
    assert_eq!(
        effective["values"]["cpu_threads"],
        json!({"value":2,"source":"override"})
    );
    assert_eq!(
        effective["values"]["engine_stall_secs"]["source"],
        "baseline"
    );
    let state = &effective["tools"]["weight_edit"];
    assert_eq!(state["ok"], true, "{state}");
    assert_eq!(state["sha256"], sha(&fs::read(&helper).unwrap()));
    assert_eq!(state["version"], "helper 7.1 --version");
    assert_eq!(effective["directories"][0], json!({"path":other,"ok":true}));
    assert_eq!(effective["directories"][1]["ok"], false);
    assert_eq!(effective["worker_build"], sha(&fs::read(WORKER).unwrap()));
    assert_eq!(effective["protocol"], brewery_worker::PROTOCOL);
    assert!(effective["bounds"]["cpu_threads"]["max"].as_u64().unwrap() >= 2);
    let supported = effective["supported"].as_array().unwrap();
    assert!(
        supported.contains(&json!("tools.admission")),
        "{supported:?}"
    );
    assert!(!supported.contains(&json!("tools.gguf_safetensors")));
    // A probe starts no job.
    assert_eq!(
        fs::read_dir(rig.root.join("state/jobs")).map_or(0, |d| d.count()),
        0
    );
}

#[test]
fn a_probe_refuses_a_tool_inside_a_model_folder_and_a_protected_folder() {
    let rig = Rig::new(|_, _| {});
    let planted = rig.src.join("helper");
    script(&planted, "#!/bin/sh\necho planted\n");
    let effective = rig.probe(Overrides {
        directories: Some(vec![rig.src.clone()]),
        tools: tool(&planted),
        ..Overrides::default()
    });
    assert_eq!(effective["tools"]["weight_edit"]["ok"], false);
    assert_eq!(effective["tools"]["weight_edit"]["version"], Value::Null);
    let private = settings(
        Overrides {
            directories: Some(vec![rig.root.clone()]),
            ..Overrides::default()
        },
        None,
    );
    let refused = rig.dispatcher(
        &["settings-probe", "b"],
        Some(&serde_json::to_value(&private).unwrap()),
    );
    assert!(
        refused["error"].as_str().unwrap().contains("directories:"),
        "{refused}"
    );
}

#[test]
fn a_bad_tool_disables_only_the_work_that_needs_it() {
    let rig = Rig::new(|_, _| {});
    let bad = settings(
        Overrides {
            tools: tool(&rig.root.join("absent")),
            ..Overrides::default()
        },
        None,
    );
    let reply = rig.start("other-work", &fixture("env"), &bad);
    assert_eq!(reply["state"], "queued", "{reply}");
    let done = rig.finish("other-work");
    assert_eq!(done["state"], "succeeded", "{done}");
    // The job does not fall back to the installed tool.
    let used = done["result"]["env"]["BREWERY_WEIGHT_EDIT"]
        .as_str()
        .unwrap();
    assert!(!used.ends_with("/engine"), "{used}");
    assert_eq!(
        rig.probe(Overrides::default())["tools"]["weight_edit"]["ok"],
        true
    );
}

#[test]
fn a_configured_job_applies_settings_in_the_detached_supervisor() {
    let rig = Rig::new(|_, config| {
        config["engine_env"]["OMP_NUM_THREADS"] = json!("2");
    });
    let helper = rig.root.join("helper");
    script(&helper, "#!/bin/sh\ntrue\n");
    let cpus = thread::available_parallelism().unwrap().get().min(6);
    let chosen = settings(
        Overrides {
            cpu_threads: Some(cpus as u32),
            formats: Some(Formats {
                packed: Some(true),
                ..Formats::default()
            }),
            tools: tool(&helper),
            ..Overrides::default()
        },
        None,
    );
    let reply = rig.start("configured", &fixture("env"), &chosen);
    assert_eq!(reply["settings"]["digest"], chosen.digest, "{reply}");
    let done = rig.finish("configured");
    assert_eq!(done["state"], "succeeded", "{done}");
    let env = &done["result"]["env"];
    assert_eq!(env["BREWERY_CPU_THREADS"], cpus.to_string());
    assert_eq!(env["OMP_NUM_THREADS"], cpus.to_string());
    assert_eq!(env["BREWERY_WEIGHT_PACKED"], "1");
    assert_eq!(env["BREWERY_WEIGHT_EDIT"], json!(helper));
    assert_eq!(done["result"]["cpus"], cpus);

    // The same ID with the same settings is a retry. Other settings, or no
    // settings, are a different request.
    assert_eq!(
        rig.start("configured", &fixture("env"), &chosen)["state"],
        "succeeded"
    );
    let other = settings(Overrides::default(), None);
    assert_ne!(
        rig.start("configured", &fixture("env"), &other)["state"],
        "succeeded"
    );
    let plain = rig.dispatcher(&["start", "b", "configured"], Some(&fixture("env")));
    assert!(
        plain["error"]
            .as_str()
            .unwrap()
            .contains("different request"),
        "{plain}"
    );
}

#[test]
fn supervision_limits_come_from_the_settings() {
    let rig = Rig::new(|_, _| {});
    for (id, overrides, expected) in [
        (
            "deadline",
            Overrides {
                engine_deadline_secs: Some(1),
                ..Overrides::default()
            },
            "deadline of 1 s",
        ),
        (
            "stall",
            Overrides {
                engine_stall_secs: Some(1),
                ..Overrides::default()
            },
            "no progress for 1 s",
        ),
    ] {
        rig.start(id, &fixture("sleep"), &settings(overrides, None));
        let done = rig.finish(id);
        assert!(done["error"].as_str().unwrap().contains(expected), "{done}");
    }
    rig.start(
        "log",
        &fixture("noisy"),
        &settings(
            Overrides {
                engine_log_cap_bytes: Some(8192),
                ..Overrides::default()
            },
            None,
        ),
    );
    assert_eq!(rig.finish("log")["state"], "succeeded");
    let log = rig.root.join("state/jobs/log/engine-stderr.log");
    assert!(fs::metadata(log).unwrap().len() <= 8192);
}

#[test]
fn resource_floors_and_concurrency_come_from_the_settings() {
    let rig = Rig::new(|_, _| {});
    let job = json!({"kind":"verify","inputs":[],"options":{}});
    rig.start(
        "ram",
        &job,
        &settings(
            Overrides {
                min_free_ram_bytes: Some(16 << 40),
                ..Overrides::default()
            },
            None,
        ),
    );
    let done = rig.finish("ram");
    assert!(
        done["error"].as_str().unwrap().contains("free RAM"),
        "{done}"
    );
    // An explicit job request above the old default of one concurrent job and
    // four threads needs a configured job.
    let cpus = thread::available_parallelism().unwrap().get().min(6);
    let mut wide = job.clone();
    wide["kind"] = json!("convert");
    wide["resources"] = json!({"concurrency":2,"cpu_threads":cpus});
    let reply = rig.start("wide", &wide, &settings(Overrides::default(), None));
    assert_eq!(reply["state"], "queued", "{reply}");
    let done = rig.finish("wide");
    assert_eq!(done["result"]["cpus"], cpus, "{done}");
}

/// A HF directory above the 64 MiB fallback.
fn large_hf(src: &Path) -> (PathBuf, Vec<(String, Vec<u8>)>) {
    let dir = src.join("large");
    fs::create_dir(&dir).unwrap();
    let mut shard = vec![0u8; (64 << 20) + 4097];
    for (index, byte) in shard.iter_mut().enumerate() {
        *byte = (index % 251) as u8;
    }
    let files = vec![
        ("model-00001-of-00001.safetensors".to_owned(), shard),
        ("model.safetensors.index.json".to_owned(), b"{}".to_vec()),
    ];
    for (name, bytes) in &files {
        fs::write(dir.join(name), bytes).unwrap();
    }
    (dir, files)
}

fn inspect(source: &Path, kind: &str) -> Value {
    json!({"kind":"weight_inspect","inputs":[{"kind":kind,"host":"b","path":source}],
        "options":{"tensor":"layer.weight","index":[0,0]}})
}

fn prepare(source: &Path, kind: &str) -> Value {
    json!({"kind":"weight_prepare","inputs":[{"kind":kind,"host":"b","path":source}],"options":{}})
}

#[test]
fn preparation_makes_a_large_source_readable_without_hashing_it_again() {
    let rig = Rig::new(|_, _| {});
    let (source, files) = large_hf(&rig.src);
    let none = settings(Overrides::default(), None);
    for id in ["before-plain", "before"] {
        let denied = if id == "before" {
            rig.start(id, &inspect(&source, "hf"), &none)
        } else {
            rig.dispatcher(&["start", "b", id], Some(&inspect(&source, "hf")))
        };
        assert_eq!(denied["state"], "failed", "{denied}");
        assert_eq!(denied["error_code"], "weight_prepare_required", "{denied}");
    }

    let started = rig.dispatcher(&["start", "b", "prep"], Some(&prepare(&source, "hf")));
    assert_eq!(started["state"], "queued", "{started}");
    let done = rig.finish("prep");
    assert_eq!(done["state"], "succeeded", "{done}");
    let result = &done["result"];
    let members: Vec<_> = files
        .iter()
        .map(|(name, bytes)| brewery_worker::Entry {
            path: name.clone(),
            bytes: bytes.len() as u64,
            sha256: sha(bytes),
        })
        .collect();
    let bundle = brewery_worker::tree_digest(&members);
    assert_eq!(result["kind"], "weight_prepare");
    assert_eq!(result["basis"], "operator_local");
    assert_eq!(result["bundle_sha256"], bundle);
    assert_eq!(result["members"], 2);
    assert_eq!(
        result["bytes"],
        members.iter().map(|m| m.bytes).sum::<u64>()
    );
    let store = rig
        .root
        .join("state/weight-proofs")
        .join(&bundle)
        .join(sha(source.to_str().unwrap().as_bytes()));
    let index = fs::read(store.join("index.json")).unwrap();
    assert_eq!(result["index_sha256"], sha(&index));
    assert_eq!(result["index_bytes"], index.len());
    let witnesses: Value = serde_json::from_slice(&index).unwrap();
    assert_eq!(
        witnesses["files"][0]["chunk_sha256"][64],
        sha(&files[0].1[64 << 20..])
    );
    assert_eq!(
        fs::metadata(&store).unwrap().permissions().mode() & 0o077,
        0
    );

    let proven = settings(
        Overrides::default(),
        Some(Proof {
            bundle_sha256: bundle.clone(),
            index_sha256: sha(&index),
        }),
    );
    let reply = rig.start("after", &inspect(&source, "hf"), &proven);
    assert_eq!(reply["state"], "queued", "{reply}");
    let done = rig.finish("after");
    assert_eq!(done["state"], "succeeded", "{done}");
    assert_eq!(
        done["result"]["env"]["BREWERY_WEIGHT_CHUNK_INDEX"],
        json!(store.join("index.json"))
    );
    assert_eq!(
        done["result"]["env"]["BREWERY_WEIGHT_CHUNK_INDEX_SHA256"],
        sha(&index)
    );
    let state: Value =
        serde_json::from_slice(&fs::read(rig.root.join("state/jobs/after/state.json")).unwrap())
            .unwrap();
    assert_eq!(state["inputs"]["0"]["bundle_sha256"], bundle);

    // A same-size change.
    let shard = source.join(&files[0].0);
    let mut changed = files[0].1.clone();
    changed[1 << 20] ^= 1;
    fs::write(&shard, changed).unwrap();
    let denied = rig.start("changed", &inspect(&source, "hf"), &proven);
    assert_eq!(denied["error_code"], "weight_source_changed", "{denied}");

    fs::write(store.join("index.json"), b"{}").unwrap();
    let denied = rig.start("tampered", &inspect(&source, "hf"), &proven);
    assert_eq!(denied["error_code"], "weight_proof_invalid", "{denied}");
}

#[test]
fn a_cancelled_or_refused_preparation_leaves_nothing_selectable() {
    let rig = Rig::new(|_, _| {});
    let source = rig.src.join("sparse.safetensors");
    fs::File::create(&source)
        .unwrap()
        .set_len(16 << 30)
        .unwrap();
    rig.dispatcher(
        &["start", "b", "stop"],
        Some(&prepare(&source, "safetensors")),
    );
    let until = Instant::now() + Duration::from_secs(30);
    loop {
        let reply = rig.status("stop");
        if reply["progress_detail"]["completed"]
            .as_u64()
            .is_some_and(|n| n > 0)
        {
            assert_eq!(reply["progress_detail"]["unit"], "bytes");
            assert_eq!(reply["progress_detail"]["total"], 16u64 << 30);
            break;
        }
        assert!(
            reply["state"] != "failed" && Instant::now() < until,
            "{reply}"
        );
        thread::sleep(Duration::from_millis(50));
    }
    rig.dispatcher(&["cancel", "b", "stop"], None);
    assert_eq!(rig.finish("stop")["state"], "cancelled");
    assert!(!rig.root.join("state/weight-proofs").exists());

    let slow = settings(
        Overrides {
            engine_deadline_secs: Some(1),
            ..Overrides::default()
        },
        None,
    );
    rig.start("late", &prepare(&source, "safetensors"), &slow);
    let done = rig.finish("late");
    assert!(
        done["error"].as_str().unwrap().contains("deadline"),
        "{done}"
    );
    assert!(!rig.root.join("state/weight-proofs").exists());

    let outside = rig.root.join("outside.safetensors");
    fs::write(&outside, b"x").unwrap();
    let denied = rig.dispatcher(
        &["start", "b", "out"],
        Some(&prepare(&outside, "safetensors")),
    );
    assert_eq!(denied["state"], "failed", "{denied}");
}

#[test]
fn a_remote_editor_can_prepare_its_own_source_only() {
    let rig = Rig::new(|_, config| config["weight_editor_host"] = json!("b"));
    let source = rig.src.join("model.safetensors");
    fs::write(&source, b"prepared bytes").unwrap();
    rig.dispatcher(
        &["start", "b", "prep"],
        Some(&prepare(&source, "safetensors")),
    );
    let done = rig.finish("prep");
    assert_eq!(done["result"]["members"], 1, "{done}");
    let mut other = prepare(&source, "safetensors");
    other["options"] = json!({"extra":true});
    let denied = rig.dispatcher(&["start", "b", "options"], Some(&other));
    assert_eq!(denied["state"], "failed", "{denied}");
}

#[test]
fn folders_are_the_full_list_and_never_the_backend_download_area() {
    let rig = Rig::new(|_, _| {});
    let other = rig.root.join("other");
    fs::create_dir(&other).unwrap();
    let source = rig.src.join("model.safetensors");
    fs::write(&source, b"prepared bytes").unwrap();
    let only = |directories: Vec<PathBuf>| {
        settings(
            Overrides {
                directories: Some(directories),
                ..Overrides::default()
            },
            None,
        )
    };
    let denied = rig.start(
        "removed",
        &prepare(&source, "safetensors"),
        &only(vec![other.clone()]),
    );
    assert_eq!(denied["state"], "failed", "{denied}");
    rig.start(
        "kept",
        &prepare(&source, "safetensors"),
        &only(vec![other, rig.src.clone()]),
    );
    assert_eq!(rig.finish("kept")["state"], "succeeded");

    // The backend editor reads its verified download area, not model folders.
    let backend = Rig::new(|root, config| {
        let downloads = root.join("downloads");
        fs::create_dir(&downloads).unwrap();
        fs::set_permissions(&downloads, fs::Permissions::from_mode(0o700)).unwrap();
        config["source_roots"] = json!([]);
        config["backend_weight_download_root"] = json!(downloads);
    });
    let effective = backend.probe(Overrides::default());
    let supported = effective["supported"].as_array().unwrap();
    assert!(!supported.contains(&json!("directories")), "{supported:?}");
}

fn proof_of(done: &Value) -> Proof {
    Proof {
        bundle_sha256: done["result"]["bundle_sha256"].as_str().unwrap().into(),
        index_sha256: done["result"]["index_sha256"].as_str().unwrap().into(),
    }
}

/// An indexed checkpoint with a Hub client cache beside it.
fn snapshot(dir: &Path) {
    fs::create_dir_all(dir.join(".cache/huggingface/download")).unwrap();
    for (name, text) in [
        ("model-00001-of-00001.safetensors", "shard"),
        (
            "model.safetensors.index.json",
            r#"{"weight_map":{"layer.weight":"model-00001-of-00001.safetensors"}}"#,
        ),
        ("config.json", "{}"),
        ("tokenizer.json", "{}"),
        ("modeling_fixture.py", "pass"),
        (".cache/huggingface/download/config.json.metadata", "commit"),
    ] {
        fs::write(dir.join(name), text).unwrap();
    }
}

#[test]
fn subdirectories_of_a_snapshot_are_not_members() {
    let rig = Rig::new(|_, _| {});
    let dir = rig.src.join("snapshot");
    snapshot(&dir);
    fs::write(dir.join("README.md"), "card").unwrap();
    let cache = dir.join(".cache");
    let aside = rig.root.join("cache-aside");
    fs::rename(&cache, &aside).unwrap();
    let prepared = |id: &str| {
        rig.dispatcher(&["start", "b", id], Some(&prepare(&dir, "hf")));
        let done = rig.finish(id);
        assert_eq!(done["result"]["members"], 6, "{done}");
        done
    };
    let flat = prepared("flat");
    let none = settings(Overrides::default(), None);
    let proven = settings(Overrides::default(), Some(proof_of(&flat)));

    // A folder that gains a cache does not change.
    fs::rename(&aside, &cache).unwrap();
    fs::create_dir(dir.join(".git")).unwrap();
    std::os::unix::fs::symlink("/etc/hostname", cache.join("link")).unwrap();
    rig.start("cached", &inspect(&dir, "hf"), &proven);
    let cached = rig.finish("cached");
    assert_eq!(cached["state"], "succeeded", "{cached}");
    assert_eq!(
        prepared("nested")["result"]["bundle_sha256"],
        flat["result"]["bundle_sha256"]
    );
    // The bounded fallback sees the same members.
    rig.start("fallback", &inspect(&dir, "hf"), &none);
    assert_eq!(rig.finish("fallback")["state"], "succeeded");
    let state: Value =
        serde_json::from_slice(&fs::read(rig.root.join("state/jobs/fallback/state.json")).unwrap())
            .unwrap();
    assert_eq!(
        state["inputs"]["0"]["bundle_sha256"],
        flat["result"]["bundle_sha256"]
    );

    // A link among the bound members is still refused.
    fs::remove_file(dir.join("config.json")).unwrap();
    std::os::unix::fs::symlink(dir.join("tokenizer.json"), dir.join("config.json")).unwrap();
    let denied = rig.dispatcher(&["start", "b", "linked"], Some(&prepare(&dir, "hf")));
    assert_eq!(denied["state"], "failed", "{denied}");
    fs::remove_file(dir.join("config.json")).unwrap();
    fs::hard_link(dir.join("tokenizer.json"), dir.join("config.json")).unwrap();
    let denied = rig.dispatcher(&["start", "b", "hard"], Some(&prepare(&dir, "hf")));
    assert_eq!(denied["state"], "failed", "{denied}");
}

#[test]
fn a_remote_editor_accepts_several_folders_from_the_settings() {
    let rig = Rig::new(|_, config| config["weight_editor_host"] = json!("b"));
    let other = rig.root.join("other");
    fs::create_dir(&other).unwrap();
    let chosen = settings(
        Overrides {
            directories: Some(vec![rig.src.clone(), other.clone()]),
            ..Overrides::default()
        },
        None,
    );
    for (id, directory) in [("first", &rig.src), ("second", &other)] {
        let model = directory.join("model.safetensors");
        fs::write(&model, id).unwrap();
        let reply = rig.start(id, &inspect(&model, "safetensors"), &chosen);
        assert_eq!(reply["state"], "queued", "{reply}");
        assert_eq!(rig.finish(id)["state"], "succeeded");
    }
}

#[test]
fn two_copies_of_one_source_each_keep_a_record() {
    let rig = Rig::new(|_, _| {});
    let copies: Vec<_> = ["one", "two"]
        .iter()
        .map(|name| {
            let dir = rig.src.join(name);
            fs::create_dir(&dir).unwrap();
            let model = dir.join("model.safetensors");
            fs::write(&model, b"the same bytes").unwrap();
            let id = format!("prep-{name}");
            rig.dispatcher(&["start", "b", &id], Some(&prepare(&model, "safetensors")));
            (model, proof_of(&rig.finish(&id)))
        })
        .collect();
    assert_eq!(copies[0].1.bundle_sha256, copies[1].1.bundle_sha256);
    for (index, (model, proof)) in copies.iter().enumerate() {
        let id = format!("read-{index}");
        rig.start(
            &id,
            &inspect(model, "safetensors"),
            &settings(Overrides::default(), Some(proof.clone())),
        );
        let done = rig.finish(&id);
        assert_eq!(done["state"], "succeeded", "{done}");
    }
}

fn lane_settings(lane: Lane, overrides: Value) -> Settings {
    let overrides: Overrides = serde_json::from_value(overrides).unwrap();
    Settings::new(lane, 1, "binding", overrides, None).unwrap()
}

/// The override that selects only the field `name`.
fn one(name: &str, directory: &Path) -> Value {
    match name.split_once('.') {
        Some(("formats", format)) => json!({"formats":{format:true}}),
        _ if name == "directories" => json!({"directories":[directory]}),
        _ if name == "engine_log_cap_bytes" => json!({name:8192}),
        _ => json!({name:1}),
    }
}

const FIELDS: [&str; 13] = [
    "formats.visual",
    "formats.packed",
    "formats.hgn",
    "formats.safetensors",
    "cpu_threads",
    "concurrency",
    "min_free_ram_bytes",
    "disk_reserve_bytes",
    "verify_bytes",
    "engine_deadline_secs",
    "engine_stall_secs",
    "engine_log_cap_bytes",
    "directories",
];

fn private(path: &Path) {
    fs::create_dir(path).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

#[test]
fn each_role_supports_only_the_fields_that_it_uses() {
    type Edit = fn(&Path, &mut Value);
    let roles: [(&str, Lane, Edit, &[&str]); 5] = [
        ("worker", Lane::Worker, |_, _| {}, &[]),
        ("local editor", Lane::Editor, |_, _| {}, &["concurrency"]),
        (
            "remote editor",
            Lane::Editor,
            |_, config| config["weight_editor_host"] = json!("b"),
            &["concurrency"],
        ),
        (
            "backend editor",
            Lane::Editor,
            |root, config| {
                private(&root.join("downloads"));
                config["source_roots"] = json!([]);
                config["backend_weight_download_root"] = json!(root.join("downloads"));
            },
            &["concurrency", "directories"],
        ),
        (
            "downloader",
            Lane::Download,
            |_, config| {
                config["source_roots"] = json!([]);
                config["engine_env"] = json!({});
                config["hf_download"] = json!({"hfr":"/usr/bin/false","max_bytes":1000});
            },
            &[
                "formats.visual",
                "formats.packed",
                "formats.hgn",
                "formats.safetensors",
                "cpu_threads",
                "concurrency",
                "min_free_ram_bytes",
                "verify_bytes",
                "directories",
            ],
        ),
    ];
    for (role, lane, edit, refused) in roles {
        let rig = Rig::new(edit);
        let probe = |overrides: Value| {
            rig.dispatcher(
                &["settings-probe", "b"],
                Some(&serde_json::to_value(lane_settings(lane, overrides)).unwrap()),
            )
        };
        let base = probe(json!({}));
        let supported = base["effective"]["supported"].as_array().unwrap().clone();
        for name in FIELDS {
            let used = !refused.contains(&name);
            assert_eq!(supported.contains(&json!(name)), used, "{role} {name}");
            let reply = probe(one(name, &rig.src));
            if !used {
                assert!(
                    base["effective"]["values"].get(name).is_none(),
                    "{role} {name}"
                );
                let error = reply["error"].as_str().unwrap();
                assert!(error.contains(&format!("{name}: ")), "{role} {error}");
            } else if name == "directories" {
                assert_eq!(reply["effective"]["directories"][0]["ok"], true, "{role}");
            } else {
                assert_eq!(
                    reply["effective"]["values"][name]["source"], "override",
                    "{role} {name} {reply}"
                );
            }
        }
        // A tool that a role offers can be chosen; the others are refused. The
        // downloader offers few, so all of them are tried there.
        let tool = |name: &str| {
            probe(json!({"tools":{name.trim_start_matches("tools."):{"path":"/usr/bin/true"}}}))
        };
        for name in supported.iter().filter_map(Value::as_str) {
            if name.starts_with("tools.")
                && (role == "downloader"
                    || ["tools.weight_edit", "tools.gguf_quantizer"].contains(&name))
            {
                assert!(tool(name)["effective"].is_object(), "{role} {name}");
            }
        }
        if role == "downloader" {
            assert!(!supported.contains(&json!("tools.weight_edit")));
            assert!(supported.contains(&json!("tools.hfr")));
            let error = tool("tools.weight_edit")["error"].to_string();
            assert!(error.contains("tools.weight_edit: "), "{error}");
            let denied = rig.start(
                "refused",
                &json!({"kind":"hf_download","inputs":[],"options":{}}),
                &lane_settings(lane, json!({"cpu_threads":2})),
            );
            assert!(
                denied["error"].as_str().unwrap().contains("cpu_threads: "),
                "{denied}"
            );
        }
    }
}

#[test]
fn the_concurrency_setting_opens_a_second_slot() {
    let rig = Rig::new(|_, _| {});
    let two = lane_settings(Lane::Worker, json!({"concurrency":2}));
    let job = json!({"kind":"convert","inputs":[],"options":{"mode":"until-released"}});
    for id in ["one", "two"] {
        rig.start(id, &job, &two);
    }
    let until = Instant::now() + Duration::from_secs(20);
    while ["one", "two"].iter().any(|id| {
        rig.status(id)["state"] != "running"
            || !rig.root.join("state/jobs").join(id).join("work").is_dir()
    }) {
        assert!(Instant::now() < until, "{}", rig.status("two"));
        thread::sleep(Duration::from_millis(50));
    }
    fs::write(rig.root.join("release"), "").unwrap();
    for id in ["one", "two"] {
        assert_eq!(rig.finish(id)["state"], "succeeded");
    }
}

#[test]
fn free_ram_applies_to_editor_jobs() {
    let rig = Rig::new(|_, config| config["weight_editor_host"] = json!("b"));
    let source = rig.src.join("model.safetensors");
    fs::write(&source, b"x").unwrap();
    rig.start(
        "ram",
        &inspect(&source, "safetensors"),
        &settings(
            Overrides {
                min_free_ram_bytes: Some(16 << 40),
                ..Overrides::default()
            },
            None,
        ),
    );
    let done = rig.finish("ram");
    assert!(
        done["error"].as_str().unwrap().contains("free RAM"),
        "{done}"
    );
}

#[test]
fn a_chosen_tool_runs_by_its_canonical_path_and_is_checked_again_at_start() {
    let rig = Rig::new(|_, _| {});
    let target = rig.root.join("helper-1");
    script(&target, "#!/bin/sh\ntrue\n");
    let link = rig.root.join("helper");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let chosen = lane_settings(Lane::Worker, json!({"tools":{"weight_edit":{"path":link}}}));
    let job = |mode: &str| json!({"kind":"convert","inputs":[],"options":{"mode":mode}});
    rig.start("first", &job("until-released"), &chosen);
    rig.start("waiting", &job("env"), &chosen);
    let until = Instant::now() + Duration::from_secs(20);
    while rig.status("waiting")["progress"] != "waiting for a conversion slot" {
        assert!(Instant::now() < until, "{}", rig.status("waiting"));
        thread::sleep(Duration::from_millis(50));
    }
    // The tool changes while the second job waits.
    script(&target, "#!/bin/sh\nfalse\n");
    fs::write(rig.root.join("release"), "").unwrap();
    let done = rig.finish("first");
    assert_eq!(
        done["result"]["env"]["BREWERY_WEIGHT_EDIT"],
        json!(target),
        "{done}"
    );
    let done = rig.finish("waiting");
    assert_eq!(done["error_code"], "setting_unavailable", "{done}");
    assert!(
        done["error"]
            .as_str()
            .unwrap()
            .contains("tools.weight_edit"),
        "{done}"
    );
}

#[test]
fn a_probe_never_runs_a_wrapper_and_shows_no_gpu_to_a_version_probe() {
    let rig = Rig::new(|root, config| {
        let marker = root.join("wrapper-ran");
        let wrapper = root.join("queue");
        script(
            &wrapper,
            &format!("#!/bin/sh\ntouch {}\n", marker.display()),
        );
        for name in ["admission", "exl3_gpu_queue", "hf_gguf_build_queue"] {
            config[name] = json!(wrapper);
        }
        config["engine_env"]["BREWERY_CONVERTER_ADMISSION"] = json!(wrapper);
    });
    let helper = rig.root.join("helper");
    script(
        &helper,
        "#!/bin/sh\necho \"cuda=${CUDA_VISIBLE_DEVICES-unset} hip=${HIP_VISIBLE_DEVICES-unset}\"\n",
    );
    let effective = rig.probe(Overrides {
        tools: tool(&helper),
        ..Overrides::default()
    });
    assert!(!rig.root.join("wrapper-ran").exists());
    for name in [
        "admission",
        "exl3_gpu_queue",
        "hf_gguf_build_queue",
        "converter_admission",
    ] {
        let state = &effective["tools"][name];
        assert_eq!(state["ok"], true, "{name} {state}");
        assert!(
            state["sha256"].is_string() && state.get("version").is_none(),
            "{name}"
        );
    }
    assert_eq!(effective["tools"]["weight_edit"]["version"], "cuda= hip=");
}

/// Visible subfolders like those of a real Hub snapshot.
fn nest(dir: &Path) {
    for (name, text) in [
        ("tokenizer-compat/tokenizer.json", "{}"),
        ("tokenizer-compat/chat_template.jinja", "template"),
        ("mtp/overlay.safetensors", "overlay"),
        ("vision/.hidden/processor.json", "{}"),
        ("__pycache__/modeling.cpython-312.pyc", "compiled"),
        ("tokenizer-compat/__pycache__/x.pyc", "compiled"),
    ] {
        let path = dir.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }
    fs::create_dir(dir.join("empty")).unwrap();
}

#[test]
fn files_in_visible_subfolders_are_members() {
    let rig = Rig::new(|_, _| {});
    let dir = rig.src.join("snapshot");
    snapshot(&dir);
    rig.dispatcher(&["start", "b", "flat"], Some(&prepare(&dir, "hf")));
    let flat = rig.finish("flat");
    let old = settings(Overrides::default(), Some(proof_of(&flat)));
    nest(&dir);
    // A record that lacks the nested files is never accepted.
    let denied = rig.start("stale", &inspect(&dir, "hf"), &old);
    assert_eq!(denied["error_code"], "weight_source_changed", "{denied}");

    rig.dispatcher(&["start", "b", "nested"], Some(&prepare(&dir, "hf")));
    let done = rig.finish("nested");
    let members: Vec<_> = [
        "config.json",
        "mtp/overlay.safetensors",
        "model-00001-of-00001.safetensors",
        "model.safetensors.index.json",
        "modeling_fixture.py",
        "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/tokenizer.json",
        "tokenizer.json",
        "vision/.hidden/processor.json",
    ]
    .iter()
    .map(|name| {
        let bytes = fs::read(dir.join(name)).unwrap();
        brewery_worker::Entry {
            path: (*name).into(),
            bytes: bytes.len() as u64,
            sha256: sha(&bytes),
        }
    })
    .collect();
    let mut sorted = members.clone();
    sorted.sort_by(|a, b| a.path.cmp(&b.path));
    assert_eq!(done["result"]["members"], 9, "{done}");
    assert_eq!(
        done["result"]["bundle_sha256"],
        brewery_worker::tree_digest(&sorted)
    );
    // The bounded fallback reads the same members.
    rig.start(
        "fallback",
        &inspect(&dir, "hf"),
        &settings(Overrides::default(), None),
    );
    let fallback = rig.finish("fallback");
    assert_eq!(fallback["state"], "succeeded", "{fallback}");
    rig.start(
        "proven",
        &inspect(&dir, "hf"),
        &settings(Overrides::default(), Some(proof_of(&done))),
    );
    assert_eq!(rig.finish("proven")["state"], "succeeded");

    // A link at any level, and a folder that is too deep, are refused.
    let refused = |id: &str| {
        let denied = rig.dispatcher(&["start", "b", id], Some(&prepare(&dir, "hf")));
        assert_eq!(denied["state"], "failed", "{id} {denied}");
    };
    let link = dir.join("mtp/link");
    std::os::unix::fs::symlink(dir.join("config.json"), &link).unwrap();
    refused("file-link");
    fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(&rig.src, &link).unwrap();
    refused("folder-link");
    fs::remove_file(&link).unwrap();
    let deep = dir.join(["d"; 16].join("/"));
    fs::create_dir_all(&deep).unwrap();
    fs::write(deep.join("file.json"), "{}").unwrap();
    refused("deep");
}

#[test]
fn settings_change_nothing_for_a_worker_without_them() {
    let rig = Rig::new(|_, _| {});
    let reply = rig.dispatcher(&["start", "b", "plain"], Some(&fixture("env")));
    assert_eq!(
        reply,
        json!({"state":"queued","progress":"launch submitted"})
    );
    assert_eq!(rig.finish("plain")["state"], "succeeded");
    let state: Value =
        serde_json::from_slice(&fs::read(rig.root.join("state/jobs/plain/state.json")).unwrap())
            .unwrap();
    assert!(state.get("snapshot").is_none() && state["reply"].get("error_code").is_none());
    let mut bytes = Vec::new();
    fs::File::open(rig.root.join("worker.json"))
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(!bytes.is_empty());
}

#[test]
fn the_answer_device_and_gpu_libraries_pass_the_real_settings_probe() {
    let rig = Rig::new(|_, config| {
        config["weight_editor_host"] = json!("b");
    });
    let libraries = rig.root.join("rocm");
    fs::create_dir(&libraries).unwrap();
    let overrides = |value: Value| serde_json::from_value::<Overrides>(value).unwrap();
    for device in ["gpu", "cpu"] {
        let effective = rig.probe(overrides(json!({ "answer_device": device })));
        assert_eq!(
            effective["values"]["answer_device"],
            json!({"value":device,"source":"override"})
        );
        let supported = effective["supported"].as_array().unwrap();
        for name in [
            "answer_device",
            "gpu_libraries",
            "answer_cache_bytes",
            "tools.exl3_gpu_queue",
        ] {
            assert!(supported.contains(&json!(name)), "{name}: {supported:?}");
        }
    }
    let effective = rig.probe(overrides(json!({"gpu_libraries":[libraries]})));
    assert_eq!(
        effective["values"]["gpu_libraries"],
        json!({"value":libraries,"source":"override"})
    );
    // A folder that others can write is never mounted.
    fs::set_permissions(&libraries, fs::Permissions::from_mode(0o770)).unwrap();
    let refused = rig.dispatcher(
        &["settings-probe", "b"],
        Some(
            &serde_json::to_value(settings(
                overrides(json!({"gpu_libraries":[libraries]})),
                None,
            ))
            .unwrap(),
        ),
    );
    assert!(refused.to_string().contains("gpu_libraries"), "{refused}");
    assert!(refused.to_string().contains("writable"), "{refused}");
}

#[test]
fn a_probe_reports_the_device_that_answers_would_run_on() {
    let rig = Rig::new(|root, config| {
        config["weight_editor_host"] = json!("b");
        config["engine_env"]["BREWERY_RUNTIME_EVAL"] = json!(root.join("engine"));
        config["engine_env"]["BREWERY_GGUF_LLAMA_SERVER"] = json!(root.join("engine"));
    });
    let libraries = rig.root.join("rocm");
    fs::create_dir(&libraries).unwrap();
    let resolved = |value: Value| {
        let effective = rig.probe(serde_json::from_value(value).unwrap());
        effective["values"]["answer_device_resolved"]["value"].clone()
    };
    assert_eq!(resolved(json!({})), "cpu");
    assert_eq!(
        resolved(json!({"gpu_libraries":[libraries]})),
        "gpu: Test GPU"
    );
    assert_eq!(
        resolved(json!({"gpu_libraries":[libraries],"answer_device":"cpu"})),
        "cpu"
    );
}

#[test]
fn a_missing_gpu_library_fails_the_probe_and_no_cpu_job() {
    let rig = Rig::new(|_, _| {});
    let missing = rig.root.join("rocm-gone/lib");
    let overrides: Overrides = serde_json::from_value(json!({"gpu_libraries":[missing]})).unwrap();
    let sent = settings(overrides, None);
    let probe = rig.dispatcher(
        &["settings-probe", "b"],
        Some(&serde_json::to_value(&sent).unwrap()),
    );
    assert!(probe.to_string().contains("gpu_libraries"), "{probe}");
    let reply = rig.start("cpu-job", &fixture("quiet"), &sent);
    assert_ne!(reply["state"], "failed", "{reply}");
    assert_eq!(rig.finish("cpu-job")["state"], "succeeded");
}
