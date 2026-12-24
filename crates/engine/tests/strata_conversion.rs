//! The engine runs the Strata writer only when it matches the built-in pin, and
//! it runs it isolated from the worker's Python environment.
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

fn native() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../native/strata")
        .canonicalize()
        .unwrap()
}

fn python() -> PathBuf {
    // The writer imports NumPy and zstandard. Name an interpreter that has them.
    std::env::var_os("BREWERY_TEST_PYTHON")
        .map_or_else(|| "/usr/bin/python3".into(), PathBuf::from)
}

fn plan(writer: &Path, cwd: &Path) -> Output {
    let source = cwd.join("source");
    if !source.exists() {
        fs::create_dir(&source).unwrap();
        fs::write(source.join("config.json"), b"{}").unwrap();
    }
    // A hostile module on PYTHONPATH must not reach the isolated writer.
    fs::write(cwd.join("argparse.py"), b"raise SystemExit('shadowed')").unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
        .current_dir(cwd)
        .env("BREWERY_STRATA_PYTHON", python())
        .env("BREWERY_STRATA_WRITER", writer)
        .env("BREWERY_STRATA_LAYOUT", native().join("layout"))
        .env("PYTHONPATH", cwd)
        .env_remove("BREWERY_STRATA_SOURCE_MANIFEST")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let job = json!({"kind":"plan","inputs":[{"kind":"hf","host":"fixture","path":source}],
        "options":{"output_format":"strata","tier":"balanced"}});
    writeln!(child.stdin.take().unwrap(), "{job}").unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn the_pinned_writer_plans_and_a_changed_writer_does_not_start() {
    let root = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let copy = root.path().join("writer");
    fs::create_dir(&copy).unwrap();
    for name in ["writer.py", "direct_hash.py"] {
        fs::copy(native().join(name), copy.join(name)).unwrap();
    }
    let writer = copy.join("writer.py");

    let good = root.path().join("good");
    fs::create_dir(&good).unwrap();
    let out = plan(&native().join("writer.py"), &good);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let result: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(result["plan"]["command"], "plan");
    let pinned = <sha2::Sha256 as sha2::Digest>::digest(fs::read(native().join("writer.py")).unwrap());
    assert_eq!(result["writer"]["script_sha256"], format!("{pinned:x}"));

    let marker = root.path().join("ran");
    let mut bytes = fs::read(&writer).unwrap();
    writeln!(bytes, "open({marker:?}, 'w')").unwrap();
    fs::write(&writer, bytes).unwrap();
    let bad = root.path().join("bad");
    fs::create_dir(&bad).unwrap();
    let out = plan(&writer, &bad);
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && error.contains("pinned STRATA writer"),
        "{error}"
    );
    assert!(!marker.exists());
}
