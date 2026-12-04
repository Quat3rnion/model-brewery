use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Command, Output, Stdio},
};

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn run(root: &Path, kind: &str, options: Value, models: [&Path; 2]) -> Output {
    let script = r#"#!/bin/sh
case "$*" in
  --version) printf '%s\n' 'version: 1.1.0-dev (build 12974, commit 72a780e6a)' >&2; exit 0;;
esac
mode=ppl
while [ "$#" -gt 0 ]; do
  case "$1" in
    --save-all-logits)
      printf '_logits_\000\001\000\000\004\000\000\000\001\000\000\000' > "$2"
      truncate -s 3076 "$2"; shift;;
    --kl-divergence) mode=kl;;
  esac
  shift
done
if [ "$mode" = kl ]; then
  printf '%s\n' 'Mean PPL(Q)                   : 17.5 ± 0.1' \
    'Mean PPL(base)                : 7 ± 0.1' 'Mean    KLD: 0.23 ± 0.01' \
    '99.0%   KLD: 2.10' 'Same top p: 71.25 ± 0.5 %'
else
  printf '%s\n' 'perplexity: calculating perplexity over 1 chunks, n_ctx=256, batch_size=256, n_seq=1' \
    'perplexity: 0.04 seconds per pass - ETA Final estimate: PPL = 7 +/- 0.1' >&2
fi
"#;
    let tool = root.join("perplexity");
    fs::write(&tool, script).unwrap();
    fs::set_permissions(&tool, fs::Permissions::from_mode(0o700)).unwrap();
    let corpus = root.join("held-out.txt");
    fs::write(&corpus, "test text from a pinned fixture\n").unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
        .current_dir(root)
        .env("BREWERY_GGUF_PERPLEXITY", tool)
        .env("BREWERY_GGUF_PERPLEXITY_SHA256", sha(script.as_bytes()))
        .env("BREWERY_GGUF_QUALITY_CORPUS", &corpus)
        .env(
            "BREWERY_GGUF_QUALITY_CORPUS_SHA256",
            sha(&fs::read(&corpus).unwrap()),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    write!(
        child.stdin.take().unwrap(),
        "{}",
        json!({
            "kind":kind,
            "inputs":models.map(|path| json!({"kind":"gguf","path":path,"host":"fixture"})),
            "options":options
        })
    )
    .unwrap();
    child.wait_with_output().unwrap()
}

fn gguf(tensor: u8) -> Vec<u8> {
    fn str(out: &mut Vec<u8>, value: &[u8]) {
        out.extend((value.len() as u64).to_le_bytes());
        out.extend(value);
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    out.extend(2u64.to_le_bytes());
    str(&mut out, b"general.architecture");
    out.extend(8u32.to_le_bytes());
    str(&mut out, b"qwen4exp");
    str(&mut out, b"tokenizer.ggml.tokens");
    out.extend(9u32.to_le_bytes());
    out.extend(8u32.to_le_bytes());
    out.extend(4u64.to_le_bytes());
    for t in [b"a", b"b", b"c", b"d"] {
        str(&mut out, t);
    }
    str(&mut out, b"output.weight");
    out.extend(1u32.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    out.extend(0u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.resize(out.len().next_multiple_of(32) + 4, 0);
    *out.last_mut().unwrap() = tensor;
    out
}

#[test]
#[ignore = "requires bubblewrap and permission to unshare the network namespace"]
fn gguf_quality_reports_paired_ppl_kl_and_pins_the_inputs() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let candidate = root.join("candidate.gguf");
    let reference = root.join("reference.gguf");
    fs::write(&candidate, gguf(1)).unwrap();
    fs::write(&reference, gguf(2)).unwrap();
    let request = json!({
        "candidate_sha256":sha(&gguf(1)), "reference_sha256":sha(&gguf(2)),
        "corpus_sha256":sha(b"test text from a pinned fixture\n"), "ctx":256, "chunks":1
    });
    let output = run(
        root,
        "gguf_quality",
        request.clone(),
        [&candidate, &reference],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["candidate_ppl"], 17.5);
    assert_eq!(report["reference_ppl"], 7.0);
    assert_eq!(report["ppl_ratio"], 2.5);
    assert_eq!(report["mean_kl"], 0.23);
    assert_eq!(report["p99_kl"], 2.10);
    assert_eq!(report["top_token_agreement"], 0.7125);
    assert_eq!(report["candidate_sha256"], request["candidate_sha256"]);
    assert_eq!(report["corpus_sha256"], request["corpus_sha256"]);
    assert_eq!(
        report["llama_cpp_revision"],
        "72a780e6a6b5e64aee96379f67765760003d7948"
    );
    assert_eq!(report["release_qualified"], false);
}

#[test]
fn gguf_quality_rejects_a_changed_candidate_before_runtime() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let candidate = root.join("candidate.gguf");
    let reference = root.join("reference.gguf");
    fs::write(&candidate, gguf(1)).unwrap();
    fs::write(&reference, gguf(2)).unwrap();
    let request = json!({
        "candidate_sha256":"f".repeat(64), "reference_sha256":sha(&gguf(2)),
        "corpus_sha256":sha(b"test text from a pinned fixture\n"), "ctx":256, "chunks":1
    });
    let changed = run(root, "gguf_quality", request, [&candidate, &reference]);
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("candidate SHA-256 mismatch"));
}
