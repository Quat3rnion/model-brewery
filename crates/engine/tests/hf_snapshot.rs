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
        json!([{"hfr":"/bin/false","max_bytes":(16<<20),"fixture_port":port},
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
    // A name that no download can use must not block the rest of a snapshot.
    rows.push(json!({"type":"file","path":"figure (1).png","size":1,"oid":git_blob(b"x")}));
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

#[test]
fn registration_rejects_inventory_changes_during_verification() {
    use std::{ffi::CString, io::Read, os::fd::FromRawFd, os::unix::ffi::OsStrExt};
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let root = dir.path();
    let snapshot = root.join("snapshot");
    fs::create_dir(&snapshot).unwrap();
    let bytes = vec![42u8; 8 << 20];
    let path = snapshot.join(SHARDS[1].0);
    fs::write(&path, &bytes).unwrap();
    fs::write(snapshot.join(SHARDS[0].0), SHARDS[0].1).unwrap();
    let files = [(SHARDS[0].0, SHARDS[0].1), (SHARDS[1].0, bytes.as_slice())];
    let rows: Vec<_> = files
        .into_iter()
        .map(|(path, bytes)| {
            json!({
                "type":"file","path":path,"size":bytes.len(),"oid":git_blob(bytes),
                "lfs":{"size":bytes.len(),"oid":sha256(bytes)}
            })
        })
        .collect();
    let hub = Server::http("127.0.0.1:0").unwrap();
    let port = hub.server_addr().to_ip().unwrap().port();
    let server = thread::spawn(move || {
        for _ in 0..2 {
            let request = hub.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
            let body = if request.url().contains("/revision/") {
                json!({"id":"owner/model","sha":COMMIT,"private":false,"gated":false})
            } else {
                json!(rows)
            };
            request
                .respond(Response::from_string(body.to_string()))
                .unwrap();
        }
    });
    let fd = unsafe { libc::inotify_init1(libc::IN_CLOEXEC) };
    assert!(fd >= 0);
    let name = CString::new(path.as_os_str().as_bytes()).unwrap();
    assert!(unsafe { libc::inotify_add_watch(fd, name.as_ptr(), libc::IN_OPEN) } >= 0);
    let root_copy = snapshot.clone();
    let mutation = thread::spawn(move || {
        let mut watch = unsafe { fs::File::from_raw_fd(fd) };
        let mut poll = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        assert_eq!(
            unsafe { libc::poll(&mut poll, 1, 8000) },
            1,
            "engine did not reach hashing"
        );
        assert!(watch.read(&mut [0u8; 512]).unwrap() > 0);
        // The first shard has already been hashed. Replace it with identical
        // bytes in a different inode and add an unexpected file.
        let replacement = root_copy.join("replacement");
        fs::write(&replacement, SHARDS[0].1).unwrap();
        fs::rename(replacement, root_copy.join(SHARDS[0].0)).unwrap();
        fs::write(root_copy.join("extra.txt"), "unattested").unwrap();
    });
    let result = register(root, &snapshot, port);
    server.join().unwrap();
    mutation.join().unwrap();
    assert!(
        !result.status.success(),
        "snapshot changed but a receipt was issued"
    );
    assert!(result.stdout.is_empty());
}
