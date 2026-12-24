use serde_json::json;
use std::{
    fs,
    io::Write,
    process::{Command, Stdio},
};

fn run(pinned: bool, prepare: impl FnOnce(&std::path::Path)) -> String {
    let root = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    prepare(root.path());
    let mut command = Command::new(env!("CARGO_BIN_EXE_brewery-engine"));
    command
        .current_dir(root.path())
        .env_remove("BREWERY_EXPECTED_SOURCE_SHA256")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if pinned {
        command.env("BREWERY_EXPECTED_SOURCE_SHA256", "0".repeat(64));
    }
    let mut child = command.spawn().unwrap();
    let job = json!({"kind":"qsa_train","inputs":[],
        "options":{"steps":1,"seq_len":8,"seed":0,"lr":0.001}});
    writeln!(child.stdin.take().unwrap(), "{job}").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success() && out.stdout.is_empty());
    String::from_utf8(out.stderr).unwrap()
}

#[test]
fn a_source_pinned_worker_refuses_qsa_training() {
    let error = run(true, |_| {});
    assert!(error.contains("source-pinned"), "{error}");
}

#[test]
fn an_existing_output_is_refused_before_training() {
    let error = run(false, |cwd| fs::create_dir(cwd.join("qsa")).unwrap());
    assert!(error.contains("already exists"), "{error}");
}
