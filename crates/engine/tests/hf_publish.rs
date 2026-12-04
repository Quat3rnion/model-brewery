use serde_json::{Value, json};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::Duration,
};
use tiny_http::{Response, Server, StatusCode};

const HEAD: &str = "1111111111111111111111111111111111111111";
const COMMIT: &str = "2222222222222222222222222222222222222222";
const TOKEN: &str = "hf_local_fixture_not_a_secret";

fn fixture_script(root: &Path, name: &str, script: &str) -> PathBuf {
    let path = root.join(name);
    fs::write(&path, script).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
    path
}

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn tiny_gguf(split: Option<(u16, u16)>) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(if split.is_some() { 2u64 } else { 0 }.to_le_bytes());
    if let Some((index, count)) = split {
        for (key, value) in [("split.no", index), ("split.count", count)] {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(2u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
    }
    bytes
}

#[derive(Clone, Copy)]
enum Case {
    Retry,
    Mutation,
    Unrelated,
    BadSplit,
    HiddenSplit,
    RemoteMismatch,
}

#[test]
fn publish_stages_splits_retries_and_verifies_the_remote_commit() {
    publish(Case::Retry);
}

#[test]
fn source_mutation_cannot_change_the_bytes_sent_to_the_hub() {
    publish(Case::Mutation);
}

#[test]
fn unrelated_remote_paths_do_not_block_pinned_verification() {
    publish(Case::Unrelated);
}

#[test]
fn split_headers_must_match_output_names_and_complete_set() {
    publish(Case::BadSplit);
}

#[test]
fn split_header_cannot_hide_behind_a_single_file_name() {
    publish(Case::HiddenSplit);
}

#[test]
fn remote_lfs_mismatch_cannot_return_success() {
    publish(Case::RemoteMismatch);
}

fn publish(case: Case) {
    let tmp = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let dir = tmp.path();
    let input = dir.join("weights.gguf");
    let original = tiny_gguf(matches!(case, Case::HiddenSplit).then_some((0, 2)));
    fs::write(&input, &original).unwrap();
    let sha = digest(&original);
    let state = dir.join("work");
    fs::create_dir(&state).unwrap();
    let key = dir.join("secret");
    fs::create_dir(&key).unwrap();
    fs::set_permissions(&key, fs::Permissions::from_mode(0o700)).unwrap();
    let key = key.join("hub-token");
    fs::write(&key, TOKEN).unwrap();
    fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).unwrap();
    let a = tiny_gguf(Some((0, 2)));
    let b = tiny_gguf(Some((
        if matches!(case, Case::BadSplit) { 0 } else { 1 },
        2,
    )));
    fs::write(dir.join("one"), &a).unwrap();
    fs::write(dir.join("two"), &b).unwrap();
    let splitter = fixture_script(
        dir,
        "splitter",
        r#"#!/bin/sh
/bin/cp "${0%/*}/one" "$5-00001-of-00002.gguf"
/bin/cp "${0%/*}/two" "$5-00002-of-00002.gguf"
"#,
    );
    // The test interpreter supplies the same minimal Hub client interface as
    // huggingface_hub, but directs its calls to the fixture's /upload route.
    let python = fixture_script(
        dir,
        "python",
        r#"#!/usr/bin/python3
import sys, types, urllib.request, urllib.error, json, pathlib
from types import SimpleNamespace as NS
hub = types.ModuleType('huggingface_hub')
errors = types.ModuleType('huggingface_hub.errors')
class Status(Exception):
    def __init__(self, code):
        self.response = NS(status_code=code)
errors.HfHubHTTPError = Status
hub.CommitOperationAdd = lambda **kwargs: NS(**kwargs)
class API:
    def __init__(self, endpoint, token):
        self.endpoint, self.token = endpoint, token
    def create_commit(self, **kwargs):
        assert kwargs['parent_commit'] == '1'*40
        original = pathlib.Path(sys.argv[0]).with_name('weights.gguf')
        if original.with_suffix('.mutate').exists():
            original.write_bytes(b'x' * original.stat().st_size)
        data = {op.path_in_repo:list(pathlib.Path(op.path_or_fileobj).read_bytes()) for op in kwargs['operations']}
        try:
            req = urllib.request.Request(self.endpoint+'/upload', method='POST',
                data=json.dumps(data).encode(),headers={'Authorization':'Bearer '+self.token})
            return NS(oid=urllib.request.urlopen(req).read().decode())
        except urllib.error.HTTPError as e:
            raise Status(e.code)
hub.HfApi = API
sys.modules['huggingface_hub'] = hub
sys.modules['huggingface_hub.errors'] = errors
exec(sys.argv[4])
"#,
    );
    if matches!(case, Case::Mutation) {
        fs::write(dir.join("weights.mutate"), "").unwrap();
    }
    let split = matches!(case, Case::Retry | Case::BadSplit);
    let hub = Server::http("127.0.0.1:0").unwrap();
    let port = hub.server_addr().to_ip().unwrap().port();
    let expected = original.clone();
    let server = thread::spawn(move || {
        let mut uploaded = BTreeMap::<String, Vec<u8>>::new();
        let mut uploads = 0;
        for _ in 0..(if matches!(case, Case::Retry) { 5 } else { 4 }) {
            let Some(mut request) = hub.recv_timeout(Duration::from_secs(3)).unwrap() else {
                break;
            };
            assert_eq!(
                request
                    .headers()
                    .iter()
                    .find(|h| h.field.equiv("Authorization"))
                    .unwrap()
                    .value
                    .as_str(),
                format!("Bearer {TOKEN}")
            );
            let response = match request.url() {
                "/api/models/org/published/revision/main" => Response::from_string(
                    json!({"id":"org/published","sha":HEAD,"private":true,"gated":false})
                        .to_string(),
                ),
                "/upload" => {
                    let mut data = String::new();
                    request.as_reader().read_to_string(&mut data).unwrap();
                    uploads += 1;
                    if uploads == 1 && matches!(case, Case::Retry) {
                        Response::from_string("synthetic transient")
                            .with_status_code(StatusCode(400))
                    } else {
                        uploaded = serde_json::from_str(&data).unwrap();
                        Response::from_string(COMMIT)
                    }
                }
                url if url == format!("/api/models/org/published/revision/{COMMIT}") => {
                    Response::from_string(
                        json!({"id":"org/published","sha":COMMIT,"private":true,"gated":false})
                            .to_string(),
                    )
                }
                url if url
                    == format!(
                        "/api/models/org/published/tree/{COMMIT}?recursive=true&expand=false"
                    ) =>
                {
                    let mut rows: Vec<_> = uploaded.iter().map(|(path,data)| {
                        let mut sha = Sha1::new();
                        sha.update(format!("blob {}\0",data.len()));
                        sha.update(data);
                        let mut row = json!({"type":"file","path":path,"size":data.len(),"oid":format!("{:x}",sha.finalize())});
                        if path.ends_with(".gguf") {
                            let oid = if matches!(case, Case::RemoteMismatch) {"f".repeat(64)} else {digest(data)};
                            row["lfs"] = json!({"oid":oid,"size":data.len()});
                        }
                        row
                    }).collect();
                    if matches!(case, Case::Unrelated) {
                        rows.push(
                            json!({"type":"file","path":"café.txt","size":1,"oid":"0".repeat(40)}),
                        );
                    }
                    Response::from_string(json!(rows).to_string())
                }
                other => panic!("unexpected route {other}"),
            };
            request.respond(response).unwrap();
        }
        if matches!(case, Case::BadSplit | Case::HiddenSplit) {
            assert_eq!(uploads, 0, "invalid split reached commit");
        } else {
            assert_eq!(uploads, if matches!(case, Case::Retry) { 2 } else { 1 });
            if split {
                assert_eq!(uploaded["weights-00001-of-00002.gguf"], a);
                assert_eq!(uploaded["weights-00002-of-00002.gguf"], b);
            } else {
                assert_eq!(
                    uploaded["weights.gguf"], expected,
                    "unverified bytes reached commit"
                );
            }
            let card = String::from_utf8_lossy(&uploaded["README.md"]);
            assert!(
                card.contains("Quality check override") && card.contains("Synthetic smoke test")
            );
            assert!(
                !uploaded
                    .values()
                    .any(|s| String::from_utf8_lossy(s).contains(TOKEN))
            );
        }
    });
    let policy = dir.join("publish.json");
    fs::write(
        &policy,
        json!([{
        "python":python,"gguf_split":splitter,"token_file":key,"max_bytes":1024,
        "fixture_port":port,"fixture_split_bytes":if split {10} else {1024}
    },0])
        .to_string(),
    )
    .unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
        .env("BREWERY_HF_PUBLISH_CONFIG", policy)
        .current_dir(state)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    cmd.stdin
        .take()
        .unwrap()
        .write_all(
            json!({
                "kind":"publish_hf",
                "inputs":[{"id":"demo","kind":"gguf","path":input,"host":"frame"}],
                "options":{"repo_id":"org/published","source_sha256":sha,
                    "operator":"fixture", "override_reason":"Synthetic smoke test"}
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
    let out = cmd.wait_with_output().unwrap();
    if matches!(
        case,
        Case::BadSplit | Case::HiddenSplit | Case::RemoteMismatch
    ) {
        assert!(
            !out.status.success(),
            "invalid publication returned success: {:?}",
            out.stdout
        );
        assert!(out.stdout.is_empty());
        server.join().unwrap();
        return;
    }
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!String::from_utf8_lossy(&out.stdout).contains(TOKEN));
    assert!(!String::from_utf8_lossy(&out.stderr).contains(TOKEN));
    let result: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(result["commit"], COMMIT);
    assert_eq!(result["verified"], true);
    assert_eq!(
        result["files"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| f["lfs_sha256"].is_string())
            .count(),
        if split { 2 } else { 1 }
    );
    if !matches!(case, Case::Mutation) {
        assert_eq!(fs::read(input).unwrap(), original);
    }
    server.join().unwrap();
}
