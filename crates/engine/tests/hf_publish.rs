use serde_json::{json, Value};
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

fn real_split_fixture() -> (Vec<u8>, Vec<u8>) {
    // Generated on Frame with llama-gguf-split 72a780e6a (build 12974):
    // --split --no-tensor-first-split tiny.gguf tiny
    let first = include_bytes!("fixtures/hf-publish/tiny-00001-of-00002.gguf");
    let second = include_bytes!("fixtures/hf-publish/tiny-00002-of-00002.gguf");
    assert_eq!(
        digest(first),
        "d1214446e7a72947fc3164a760d427be2934b58c8e70fc2b5974d8a5a228e749"
    );
    assert_eq!(
        digest(second),
        "77bb1ff59c3e4271506b3feb220d3c8d7974aa40e56002ab54e635e311230c92"
    );
    (first.to_vec(), second.to_vec())
}

fn tiny_gguf(split: Option<(u16, u16, u32)>, tensors: &[&str], alignment: Option<u32>) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    let fields = 3 * u64::from(split.is_some()) + 2 * u64::from(alignment.is_some());
    bytes.extend(fields.to_le_bytes());
    if let Some((index, count, total)) = split {
        for (key, value) in [("split.no", index), ("split.count", count)] {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(2u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend(19u64.to_le_bytes());
        bytes.extend(b"split.tensors.count");
        bytes.extend(5u32.to_le_bytes());
        bytes.extend(total.to_le_bytes());
    }
    if let Some(alignment) = alignment {
        bytes.extend(20u64.to_le_bytes());
        bytes.extend(b"general.architecture");
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(5u64.to_le_bytes());
        bytes.extend(b"llama");
        bytes.extend(17u64.to_le_bytes());
        bytes.extend(b"general.alignment");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(alignment.to_le_bytes());
    }
    // Keep the tensor layout otherwise valid when testing invalid metadata.
    let stride = match alignment {
        Some(8192) => 8192,
        _ => 32,
    };
    for (i, name) in tensors.iter().enumerate() {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(((i * stride) as u64).to_le_bytes());
    }
    bytes.resize(
        bytes.len().next_multiple_of(stride) + tensors.len() * stride,
        0,
    );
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
    ManyRemotePages,
    DuplicateTensor,
    WrongTensorTotal,
    MissingTensor,
    SubstitutedTensor,
    MetadataOnly,
    FileLimit,
    TruncatedOutput,
    TruncatedInput,
    TruncatedPadding,
    Alignment8192,
    InvalidAlignment(u32),
    WrongSplitType,
    Merged,
    LargeDestination,
    FlippedPayloadByte,
    ChangedTensorType,
    UnpinnedSplitter,
    MissingToken,
    TransientVerification,
}

#[test]
fn split_payload_extents_must_fit_in_the_input() {
    publish(Case::TruncatedInput);
}

#[test]
fn split_payload_extents_must_fit_in_the_output() {
    publish(Case::TruncatedOutput);
}

#[test]
fn split_payload_must_include_final_padding() {
    publish(Case::TruncatedPadding);
}

#[test]
fn publication_accepts_8192_alignment_but_rejects_invalid_values() {
    publish(Case::InvalidAlignment(0));
    publish(Case::InvalidAlignment(3));
    publish(Case::Alignment8192);
}

#[test]
fn comparison_parses_8192_alignment_but_rejects_invalid_values() {
    let tmp = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let root = tmp.path();
    let model = root.join("weights.gguf");
    let input = json!({"kind":"gguf","host":"frame","path":model});
    let request = json!({"kind":"compare","inputs":[input,input],"options":{},"prompt":"fixture"});

    for (alignment, diagnostic) in [
        (0, "invalid GGUF alignment"),
        (3, "invalid GGUF alignment"),
        // Comparison resolves the backend only after it parses both headers.
        (8192, "invalid BREWERY_LANTERNFISH executable"),
    ] {
        fs::write(&model, tiny_gguf(None, &["weight.a"], Some(alignment))).unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
            .current_dir(root)
            .env("BREWERY_LANTERNFISH", root.join("missing-backend"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(), "{request}").unwrap();
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && out.stdout.is_empty() && stderr.contains(diagnostic),
            "alignment {alignment}: {stderr}"
        );
        assert!(!root.join("comparison").exists());
    }
}

#[test]
fn split_indices_and_counts_must_be_uint16() {
    publish(Case::WrongSplitType);
}

#[test]
fn accepts_a_real_merged_gguf_with_split_count_zero() {
    publish(Case::Merged);
}

#[test]
fn main_preflight_requests_only_the_commit_sha() {
    publish(Case::LargeDestination);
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

#[test]
fn publication_checks_staged_paths_without_paging_through_unrelated_files() {
    publish(Case::ManyRemotePages);
}

#[test]
fn split_publication_checks_the_combined_tensor_inventory() {
    for case in [
        Case::DuplicateTensor,
        Case::WrongTensorTotal,
        Case::MissingTensor,
        Case::SubstitutedTensor,
    ] {
        publish(case);
    }
}

#[test]
fn split_publication_compares_each_tensor_type_and_payload() {
    publish(Case::FlippedPayloadByte);
    publish(Case::ChangedTensorType);
}

#[test]
fn a_splitter_that_differs_from_its_pin_does_not_run() {
    publish(Case::UnpinnedSplitter);
}

#[test]
fn a_missing_token_fails_before_anything_is_staged() {
    publish(Case::MissingToken);
}

#[test]
fn one_failed_verification_request_does_not_fail_a_committed_upload() {
    publish(Case::TransientVerification);
}

#[test]
fn accepts_real_llama_split_with_a_metadata_only_first_shard() {
    publish(Case::MetadataOnly);
}

#[test]
fn generated_readme_counts_toward_the_publication_file_limit() {
    publish(Case::FileLimit);
}

fn publish(case: Case) {
    let tmp = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let dir = tmp.path();
    let tree = matches!(case, Case::FileLimit);
    let presplit = matches!(
        case,
        Case::TruncatedInput | Case::TruncatedPadding | Case::WrongSplitType
    );
    let input = dir.join(if tree {
        "snapshot"
    } else if presplit {
        "weights-00001-of-00002.gguf"
    } else {
        "weights.gguf"
    });
    let alignment = match case {
        Case::Alignment8192 => Some(8192),
        Case::InvalidAlignment(n) => Some(n),
        _ => None,
    };
    let mut original = tiny_gguf(
        matches!(case, Case::HiddenSplit).then_some((0, 2, 2)),
        if alignment.is_some() {
            &["weight.a"]
        } else {
            &["weight.a", "weight.b"]
        },
        alignment,
    );
    if matches!(case, Case::Merged) {
        original = include_bytes!("fixtures/hf-publish/merged.gguf").to_vec();
        // Frame's llama-gguf-split 72a780e6a --merge on the fixture above.
        assert_eq!(
            digest(&original),
            "e333f6c832e9f01946a23c6d4b1b54ea9c5046c4d1b785430a48d7b4ccaac297"
        );
    }
    if matches!(case, Case::MetadataOnly) {
        // The real shards below are a split of this merged file.
        original = include_bytes!("fixtures/hf-publish/merged.gguf").to_vec();
    }
    let sha = if tree {
        fs::create_dir(&input).unwrap();
        let entries: Vec<_> = (0..4096)
            .map(|i| {
                let path = format!("part-{i:04}.safetensors");
                fs::write(input.join(&path), b"x").unwrap();
                brewery_worker::Entry {
                    path,
                    bytes: 1,
                    sha256: digest(b"x"),
                }
            })
            .collect();
        brewery_worker::tree_digest(&entries)
    } else if !presplit {
        fs::write(&input, &original).unwrap();
        digest(&original)
    } else {
        String::new()
    };
    let state = dir.join("work");
    fs::create_dir(&state).unwrap();
    let key = dir.join("secret");
    fs::create_dir(&key).unwrap();
    fs::set_permissions(&key, fs::Permissions::from_mode(0o700)).unwrap();
    let key = key.join("hub-token");
    fs::write(&key, TOKEN).unwrap();
    fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).unwrap();
    if matches!(case, Case::MissingToken) {
        fs::remove_file(&key).unwrap();
    }
    let (mut a, mut b) = if matches!(case, Case::MetadataOnly) {
        real_split_fixture()
    } else {
        let a = tiny_gguf(
            Some((
                0,
                2,
                if matches!(case, Case::MissingTensor) {
                    3
                } else {
                    2
                },
            )),
            &["weight.a"],
            None,
        );
        let names: &[&str] = match case {
            Case::DuplicateTensor => &["weight.a"],
            Case::SubstitutedTensor => &["weight.c"],
            _ => &["weight.b"],
        };
        let total = if matches!(case, Case::WrongTensorTotal | Case::MissingTensor) {
            3
        } else {
            2
        };
        (
            a,
            tiny_gguf(
                Some((if matches!(case, Case::BadSplit) { 0 } else { 1 }, 2, total)),
                names,
                None,
            ),
        )
    };
    if matches!(case, Case::FlippedPayloadByte) {
        let payload = b.len() - 32; // the only F32 value, before its padding
        b[payload] ^= 1;
    }
    if matches!(case, Case::ChangedTensorType) {
        // The type field follows the name, one dimension count and one size.
        let at = b.windows(8).position(|w| w == b"weight.b").unwrap() + 8 + 4 + 8;
        b[at..at + 4].copy_from_slice(&26u32.to_le_bytes()); // I32, same size as F32
    }
    if matches!(case, Case::TruncatedInput | Case::TruncatedOutput) {
        b.truncate(b.len() - 31); // table remains intact; F32 payload loses three bytes
    }
    if matches!(case, Case::TruncatedPadding) {
        b.pop(); // keep the full F32 payload; remove only the last byte of padding
    }
    if matches!(case, Case::WrongSplitType) {
        let type_offset = 24 + 8 + "split.no".len();
        a[type_offset..type_offset + 4].copy_from_slice(&4u32.to_le_bytes());
        a.splice(type_offset + 6..type_offset + 6, [0, 0]);
    }
    let sha = if presplit {
        let files = [
            ("weights-00001-of-00002.gguf", &a),
            ("weights-00002-of-00002.gguf", &b),
        ];
        let entries = files.map(|(path, bytes)| {
            fs::write(dir.join(path), bytes).unwrap();
            brewery_worker::Entry {
                path: path.into(),
                bytes: bytes.len() as u64,
                sha256: digest(bytes),
            }
        });
        brewery_worker::tree_digest(&entries)
    } else {
        sha
    };
    fs::write(dir.join("one"), &a).unwrap();
    fs::write(dir.join("two"), &b).unwrap();
    // The engine runs a private verified copy, so the script cannot use $0.
    let splitter = fixture_script(
        dir,
        "splitter",
        &format!(
            "#!/bin/sh\n/bin/cp '{0}/one' \"$5-00001-of-00002.gguf\"\n/bin/cp '{0}/two' \"$5-00002-of-00002.gguf\"\n",
            dir.display()
        ),
    );
    let mut splitter_sha = digest(&fs::read(&splitter).unwrap());
    if matches!(case, Case::UnpinnedSplitter) {
        splitter_sha = "0".repeat(64);
    }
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
    let split = matches!(
        case,
        Case::Retry
            | Case::BadSplit
            | Case::DuplicateTensor
            | Case::WrongTensorTotal
            | Case::MissingTensor
            | Case::SubstitutedTensor
            | Case::MetadataOnly
            | Case::TruncatedOutput
            | Case::FlippedPayloadByte
            | Case::ChangedTensorType
            | Case::UnpinnedSplitter
    );
    let invalid = matches!(
        case,
        Case::BadSplit
            | Case::HiddenSplit
            | Case::DuplicateTensor
            | Case::WrongTensorTotal
            | Case::MissingTensor
            | Case::SubstitutedTensor
            | Case::FileLimit
            | Case::TruncatedInput
            | Case::TruncatedOutput
            | Case::TruncatedPadding
            | Case::InvalidAlignment(_)
            | Case::WrongSplitType
            | Case::FlippedPayloadByte
            | Case::ChangedTensorType
            | Case::UnpinnedSplitter
            | Case::MissingToken
    );
    let hub = Server::http("127.0.0.1:0").unwrap();
    let port = hub.server_addr().to_ip().unwrap().port();
    let expected = original.clone();
    let server = thread::spawn(move || {
        let mut uploaded = BTreeMap::<String, Vec<u8>>::new();
        let mut uploads = 0;
        let mut failed_verification = false;
        for _ in 0..(if matches!(case, Case::ManyRemotePages) {
            40
        } else if matches!(case, Case::Retry | Case::TransientVerification) {
            6
        } else {
            5
        }) {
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
            let route = request.url().to_owned();
            let response = match route.as_str() {
                "/api/models/org/published/revision/main" if matches!(case, Case::LargeDestination) =>
                    Response::from_string(json!({"id":"org/published","sha":HEAD,"siblings":[{"rfilename":"x".repeat(5<<20)}]}).to_string()),
                "/api/models/org/published/revision/main?expand=sha" if matches!(case, Case::LargeDestination) =>
                    Response::from_string(json!({"id":"org/published","sha":HEAD}).to_string()),
                "/api/models/org/published/revision/main" | "/api/models/org/published/revision/main?expand=sha" =>
                    Response::from_string(json!({"id":"org/published","sha":HEAD,"private":true,"gated":false}).to_string()),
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
                url if url.starts_with(&format!("/api/models/org/published/tree/{COMMIT}?"))
                    || url == format!("/api/models/org/published/paths-info/{COMMIT}") =>
                {
                    let scoped = url.contains("/paths-info/");
                    if scoped && matches!(case, Case::TransientVerification) && !failed_verification {
                        failed_verification = true;
                        request
                            .respond(Response::empty(StatusCode(503)))
                            .unwrap();
                        continue;
                    }
                    let page: u32 = url
                        .split("cursor=")
                        .nth(1)
                        .and_then(|p| p.parse().ok())
                        .unwrap_or(0);
                    if scoped {
                        assert_eq!(request.method(), &tiny_http::Method::Post);
                        let mut body = String::new();
                        request.as_reader().read_to_string(&mut body).unwrap();
                        let paths: Vec<_> = url::form_urlencoded::parse(body.as_bytes())
                            .filter_map(|(k, v)| (k == "paths").then(|| v.into_owned()))
                            .collect();
                        assert_eq!(paths, uploaded.keys().cloned().collect::<Vec<_>>());
                    }
                    let mut rows: Vec<_> = uploaded.iter().filter(|_| page == 0).map(|(path,data)| {
                        let mut sha = Sha1::new();
                        sha.update(format!("blob {}\0",data.len()));
                        sha.update(data);
                        let mut row = json!({"type":"file","path":path,"size":data.len(),"oid":format!("{:x}",sha.finalize())});
                        if path.ends_with(".gguf") || path.ends_with(".safetensors") {
                            let oid = if matches!(case, Case::RemoteMismatch) {"f".repeat(64)} else {digest(data)};
                            row["lfs"] = json!({"oid":oid,"size":data.len()});
                        }
                        row
                    }).collect();
                    if !scoped && matches!(case, Case::Unrelated | Case::ManyRemotePages) {
                        rows.push(
                            json!({"type":"file","path":"café.txt","size":1,"oid":"0".repeat(40)}),
                        );
                    }
                    let mut response = Response::from_string(json!(rows).to_string());
                    if !scoped && matches!(case, Case::ManyRemotePages) && page < 35 {
                        response.add_header(tiny_http::Header::from_bytes("Link", format!(
                            "<http://127.0.0.1:{port}/api/models/org/published/tree/{COMMIT}?cursor={}>; rel=\"next\"", page+1
                        )).unwrap());
                    }
                    response
                }
                other => panic!("unexpected route {other}"),
            };
            request.respond(response).unwrap();
        }
        if invalid {
            assert_eq!(uploads, 0, "invalid publication reached commit");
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
            assert!(!uploaded
                .values()
                .any(|s| String::from_utf8_lossy(s).contains(TOKEN)));
        }
    });
    let policy = dir.join("publish.json");
    let max_bytes = if alignment.is_some() { 32 << 10 } else { 8192 };
    let threshold = if split {
        10
    } else if alignment.is_some() {
        max_bytes
    } else {
        1024
    };
    fs::write(
        &policy,
        json!([{
        "python":python,"gguf_split":splitter,"gguf_split_sha256":splitter_sha,"token_file":key,"max_bytes":max_bytes,
        "fixture_port":port,"fixture_split_bytes":threshold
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
                "inputs":[{"id":"demo","kind":if tree {"hf"} else {"gguf"},"path":input,"host":"frame"}],
                "options":{"repo_id":"org/published","source_sha256":sha,
                    "operator":"fixture", "override_reason":"Synthetic smoke test"}
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
    let out = cmd.wait_with_output().unwrap();
    if matches!(case, Case::MissingToken) {
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains("token"),
            "{stderr}"
        );
        let progress = fs::read_to_string(dir.join("work/progress.json")).unwrap_or_default();
        assert!(!progress.contains("hf_publish_stage"), "{progress}");
        return;
    }
    if invalid || matches!(case, Case::RemoteMismatch) {
        server.join().unwrap();
        assert!(
            !out.status.success(),
            "invalid publication returned success: {:?}",
            out.stdout
        );
        assert!(out.stdout.is_empty());
        if matches!(case, Case::FileLimit) {
            assert!(String::from_utf8_lossy(&out.stderr).contains("too many files"));
        }
        let diagnostic = match case {
            Case::FlippedPayloadByte | Case::ChangedTensorType => {
                Some("type, shape or payload differs")
            }
            Case::UnpinnedSplitter => Some("GGUF splitter SHA-256 mismatch"),
            Case::TruncatedPadding => Some("GGUF tensor payload is truncated"),
            Case::InvalidAlignment(_) => Some("invalid GGUF alignment"),
            _ => None,
        };
        if let Some(diagnostic) = diagnostic {
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(stderr.contains(diagnostic), "{stderr}");
        }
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
