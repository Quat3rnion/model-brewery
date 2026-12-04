use serde_json::{json, Value};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
    thread,
    time::Duration,
};
use tiny_http::{Response, Server, StatusCode};

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const CONFIG: &[u8] = br#"{"model_type":"qwen4_moe"}"#;
const INDEX: &[u8] = br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#;
const SHARDS: [(&str, &[u8]); 2] = [
    ("model-00001-of-00002.safetensors", b"tiny-shard-one"),
    ("model-00002-of-00002.safetensors", b"tiny-shard-two"),
];

fn git_blob(bytes: &[u8]) -> String {
    let mut git = Sha1::new();
    git.update(format!("blob {}\0", bytes.len()));
    git.update(bytes);
    format!("{:x}", git.finalize())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn register(root: &Path, snapshot: &Path, port: u16) -> Output {
    let config = root.join("hf-policy.json");
    fs::write(
        &config,
        json!([{"hfr":"/bin/false","max_bytes":10000,"fixture_port":port},
             root.join("unused-stage"), 0])
        .to_string(),
    )
    .unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
        .current_dir(root)
        .env("BREWERY_HF_DOWNLOAD_CONFIG", config)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(json!({
        "kind":"hf_register","inputs":[{"id":"existing","kind":"hf","host":"frame","path":snapshot}],
        "options":{"repo_id":"owner/model","revision":COMMIT}
    }).to_string().as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn checks_both_shards_of_an_existing_snapshot_and_returns_an_offline_receipt() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let root = dir.path();
    let snapshot = root.join("snapshot");
    fs::create_dir(&snapshot).unwrap();
    let mut rows = Vec::new();
    for (name, bytes) in [
        ("config.json", CONFIG),
        ("model.safetensors.index.json", INDEX),
    ]
    .into_iter()
    .chain(SHARDS)
    {
        fs::write(snapshot.join(name), bytes).unwrap();
        let mut row = json!({"type":"file","path":name,"size":bytes.len(),"oid":git_blob(bytes)});
        if name.ends_with(".safetensors") {
            row["lfs"] = json!({"size":bytes.len(),"oid":sha256(bytes)});
        }
        rows.push(row);
    }
    let hub = Server::http("127.0.0.1:0").unwrap();
    let port = hub.server_addr().to_ip().unwrap().port();
    let server = thread::spawn(move || {
        for _ in 0..4 {
            let Some(request) = hub.recv_timeout(Duration::from_secs(4)).unwrap() else {
                break;
            };
            let response = match request.url() {
                path if path == format!("/api/models/owner/model/revision/{COMMIT}") => {
                    Response::from_string(
                        json!({"id":"owner/model","sha":COMMIT,
                        "private":false,"gated":false})
                        .to_string(),
                    )
                }
                path if path
                    == format!(
                        "/api/models/owner/model/tree/{COMMIT}?recursive=true&expand=false"
                    ) =>
                {
                    Response::from_string(json!(rows).to_string())
                }
                _ => Response::from_string("").with_status_code(StatusCode(404)),
            };
            request.respond(response).unwrap();
        }
    });
    let success = register(root, &snapshot, port);
    assert!(
        success.status.success(),
        "{}",
        String::from_utf8_lossy(&success.stderr)
    );
    let receipt: Value = serde_json::from_slice(&success.stdout).unwrap();
    assert_eq!(receipt["library_model_id"], "existing");
    assert_eq!(receipt["commit"], COMMIT);
    assert_eq!(receipt["verified"], true);
    let files = receipt["files"].as_array().unwrap();
    assert_eq!(files.len(), 4);
    for (name, bytes) in SHARDS {
        let file = files.iter().find(|f| f["path"] == name).unwrap();
        assert_eq!(file["sha256"], sha256(bytes));
        assert_eq!(file["lfs_sha256"], sha256(bytes));
    }
    let corrupted = snapshot.join(SHARDS[1].0);
    fs::write(&corrupted, vec![0; SHARDS[1].1.len()]).unwrap();
    let failure = register(root, &snapshot, port);
    assert!(!failure.status.success());
    assert!(failure.stdout.is_empty());
    assert_eq!(fs::read(corrupted).unwrap(), vec![0; SHARDS[1].1.len()]);
    server.join().unwrap();
    let offline = |snapshot: &Path| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
            .arg("--verify-hf-receipt")
            .arg(snapshot)
            .current_dir(root)
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        serde_json::to_writer(child.stdin.take().unwrap(), &receipt).unwrap();
        child.wait_with_output().unwrap()
    };
    assert!(!offline(&snapshot).status.success());
    fs::write(snapshot.join(SHARDS[1].0), SHARDS[1].1).unwrap();
    let checked = offline(&snapshot);
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&checked.stdout).unwrap(),
        json!({"verified":true})
    );
}
