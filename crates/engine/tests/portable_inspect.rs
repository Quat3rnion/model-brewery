use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

/// Minimal safetensors fixture: one BF16 vector and one I64 scalar, the same
/// shape the qualification suite builds.
fn fixture(root: &Path) -> PathBuf {
    let name = "model.safetensors";
    let mut header = json!({
        "weights": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
        "scalar": {"dtype": "I64", "shape": [], "data_offsets": [4, 12]},
    })
    .to_string()
    .into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend([0x80, 0x3f, 0x00, 0xC0]); // 1.0 and -2.0 as little-endian BF16 pairs
    bytes.extend((2u64).to_le_bytes());
    let path = root.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

fn python() -> Option<PathBuf> {
    std::env::var_os("PATH")
        .and_then(|paths| {
            std::env::split_paths(&paths).find_map(|dir| {
                let candidate = dir.join("python3");
                candidate.is_file().then_some(candidate)
            })
        })
        .or_else(|| {
            Path::new("/usr/bin/python3")
                .exists()
                .then(|| "/usr/bin/python3".into())
        })
}

fn tool() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/portable_inspect.py")
        .canonicalize()
        .unwrap()
}

fn execute(root: &Path, input: &Value, options: Value) -> Output {
    let cwd = tempfile::tempdir_in(root).unwrap().keep();
    let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
        .current_dir(cwd)
        .env(
            "BREWERY_INSPECT_PYTHON",
            python().expect("python3 is required"),
        )
        .env("BREWERY_INSPECT_TOOL", tool())
        .env_remove("BREWERY_EXPECTED_SOURCE_SHA256")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    writeln!(
        child.stdin.take().unwrap(),
        "{}",
        json!({"kind": "portable_inspect", "inputs": [input], "options": options})
    )
    .unwrap();
    child.wait_with_output().unwrap()
}

fn input(kind: &str, path: &Path) -> Value {
    json!({"kind": kind, "host": "fixture", "path": path})
}

#[test]
fn inventory_page_returns_the_validated_report() {
    let root = tempfile::tempdir().unwrap();
    let path = fixture(root.path());
    let output = execute(
        root.path(),
        &input("weights", &path),
        json!({"offset": 0, "limit": 64}),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let report = &result["report"];
    assert_eq!(report["format"], "safetensors");
    assert_eq!(report["total"], 2);
    assert_eq!(report["offset"], 0);
    assert!(report["next_offset"].is_null());
    assert_eq!(report["tensors"].as_array().unwrap().len(), 2);
    assert!(report["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .all(|t| t.get("values").is_none()));
    assert_eq!(result["kind"], "portable_inspect");
    assert_eq!(result["host"], "fixture");
}

#[test]
fn slice_returns_only_the_selected_entries_values() {
    let root = tempfile::tempdir().unwrap();
    let path = fixture(root.path());
    let output = execute(
        root.path(),
        &input("weights", &path),
        json!({"tensor": "weights", "start": 1, "count": 1}),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let tensors = result["report"]["tensors"].as_array().unwrap();
    assert_eq!(tensors.len(), 1);
    assert_eq!(tensors[0]["name"], "weights");
    assert_eq!(tensors[0]["values"], json!([-2.0]));
    assert!(result["report"]["next_offset"].is_null());
}

#[test]
fn registered_model_kinds_use_the_same_local_route() {
    let root = tempfile::tempdir().unwrap();
    let path = fixture(root.path());
    for kind in [
        "safetensors",
        "hf",
        "gguf",
        "hgn",
        "hgn-v2",
        "ht43",
        "brewery-bundle",
    ] {
        let output = execute(
            root.path(),
            &input(kind, &path),
            json!({"offset": 0, "limit": 8}),
        );
        assert!(
            output.status.success(),
            "{kind}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn invalid_options_kinds_and_missing_tools_are_refused() {
    let root = tempfile::tempdir().unwrap();
    let path = fixture(root.path());
    // limit above the contract bound.
    let refused = execute(
        root.path(),
        &input("weights", &path),
        json!({"offset": 0, "limit": 129}),
    );
    assert!(!refused.status.success());
    // count above the contract bound.
    let refused = execute(
        root.path(),
        &input("weights", &path),
        json!({"tensor": "weights", "start": 0, "count": 1025}),
    );
    assert!(!refused.status.success());
    // A kind outside the read-only route.
    let refused = execute(
        root.path(),
        &input("assets", &path),
        json!({"offset": 0, "limit": 8}),
    );
    assert!(!refused.status.success());
    // Missing tool configuration.
    let cwd = tempfile::tempdir_in(root.path()).unwrap().keep();
    let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
        .current_dir(cwd)
        .env("BREWERY_INSPECT_PYTHON", python().unwrap())
        .env_remove("BREWERY_INSPECT_TOOL")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    writeln!(
        child.stdin.take().unwrap(),
        "{}",
        json!({"kind": "portable_inspect", "inputs": [input("weights", &path)], "options": {"offset": 0, "limit": 8}})
    )
    .unwrap();
    let refused = child.wait_with_output().unwrap();
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("BREWERY_INSPECT_TOOL"), "{stderr}");
}
