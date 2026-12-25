//! The Strata conversion target: derived Qwen4 Balanced STRATA v1.2 packs.
//!
//! The pinned writer (native/strata/writer.py) is the only converter. The
//! engine validates the resolved inputs, runs the writer under the
//! worker-supplied paths, records the writer receipt, and verifies the output
//! structurally with per-section SHA-256 values. Only the writer reads model
//! bytes; the controller never touches them.

use crate::{converter, integrity, progress::Progress, supervise, Job};
use anyhow::{bail, ensure, Context, Result};
use brewery_worker::strata as wire;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};

const OUTPUT_NAME: &str = "converted.strata";
const MAX_RECEIPT: u64 = 1 << 20;
const PAGE: u64 = 16384;
const SOURCE_SHARDS: u64 = 33;
const SOURCE_MANIFEST: &str = "BREWERY_STRATA_SOURCE_MANIFEST";
// The writer this engine was built with. A different file does not run.
const WRITER_SOURCE: &str = include_str!("../../../native/strata/writer.py");
const HASH_SOURCE: &str = include_str!("../../../native/strata/direct_hash.py");
// Run the verified bytes, never the files on disk. `__file__` still names the
// configured writer, which pins its own evidence files beside it.
const BOOTSTRAP: &str = r#"
import json, os, sys, types
path = sys.argv.pop(1)
source = json.load(sys.stdin)
for name, file in (("direct_hash", os.path.join(os.path.dirname(path), "direct_hash.py")),
                   ("__main__", path)):
    module = sys.modules[name] = types.ModuleType(name)
    module.__file__ = sys.argv[0] = file
    exec(compile(source[name], file, "exec"), module.__dict__)
"#;

/// Refuse a configured writer that differs from the pinned one.
fn check_writer(writer: &Path) -> Result<()> {
    for (path, pinned) in [
        (writer.to_owned(), WRITER_SOURCE),
        (writer.with_file_name("direct_hash.py"), HASH_SOURCE),
    ] {
        let mut bytes = Vec::new();
        fs::File::open(&path)
            .with_context(|| format!("cannot open the STRATA writer file {}", path.display()))?
            .take(pinned.len() as u64 + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes == pinned.as_bytes(),
            "{} does not match the pinned STRATA writer of this engine",
            path.display()
        );
    }
    Ok(())
}

fn bind_source(
    args: &mut Vec<String>,
    path: Option<&Path>,
    source_sha: &str,
) -> Result<Option<String>> {
    let Some(path) = path else { return Ok(None) };
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(MAX_RECEIPT + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        !bytes.is_empty() && bytes.len() as u64 <= MAX_RECEIPT,
        "invalid STRATA manifest size"
    );
    let manifest: Value = serde_json::from_slice(&bytes)?;
    ensure!(
        manifest["source"]["tree_sha256"].as_str() == Some(source_sha),
        "STRATA manifest and PLE donor must match the registered source tree"
    );
    args.push("--source-manifest".into());
    args.push(path.to_str().context("non-UTF8 manifest path")?.into());
    Ok(Some(format!("{:x}", Sha256::digest(&bytes))))
}

fn check_binding(receipt: &Value, expected: Option<&str>) -> Result<()> {
    let matched = match expected {
        Some(sha) => receipt["source_manifest"]["sha256"].as_str() == Some(sha),
        None => receipt.get("source_manifest").is_none(),
    };
    ensure!(
        matched,
        "STRATA source manifest does not match writer receipt"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_must_acknowledge_operator_manifest() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("source.json");
        let bytes = json!({"source":{"tree_sha256":"a".repeat(64)}}).to_string();
        fs::write(&path, &bytes).unwrap();
        let mut args = vec!["check".to_owned()];
        let binding = bind_source(&mut args, Some(&path), &"a".repeat(64)).unwrap();
        assert_eq!(args[1], "--source-manifest");
        assert_eq!(Path::new(&args[2]), path);
        assert!(check_binding(&json!({}), binding.as_deref()).is_err());
        assert!(check_binding(
            &json!({"source_manifest":{"sha256":"bad"}}),
            binding.as_deref()
        )
        .is_err());
        let receipt = json!({"source_manifest":{"sha256":format!("{:x}", Sha256::digest(&bytes))}});
        check_binding(&receipt, binding.as_deref()).unwrap();
        assert!(check_binding(&receipt, None).is_err());
        check_binding(&json!({}), None).unwrap();
    }

    #[test]
    fn a_writer_with_one_changed_byte_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let writer = root.path().join("writer.py");
        let hash = root.path().join("direct_hash.py");
        fs::write(&writer, WRITER_SOURCE).unwrap();
        fs::write(&hash, HASH_SOURCE).unwrap();
        check_writer(&writer).unwrap();
        for (path, source) in [(&writer, WRITER_SOURCE), (&hash, HASH_SOURCE)] {
            fs::write(path, format!("{source}\n")).unwrap();
            assert!(check_writer(&writer)
                .unwrap_err()
                .to_string()
                .contains("pinned"));
            fs::write(path, source).unwrap();
        }
    }

    #[test]
    fn manifest_must_match_the_registered_source_before_launch() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("source.json");
        let sha = "a".repeat(64);
        fs::write(&path, json!({"source":{"tree_sha256":sha}}).to_string()).unwrap();
        assert!(bind_source(&mut Vec::new(), Some(&path), &"b".repeat(64)).is_err());
        assert!(bind_source(&mut Vec::new(), Some(&path), &sha).is_ok());
    }
}

pub fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    ensure!(
        job.prompt.is_none(),
        "STRATA conversion stages do not accept a prompt"
    );
    let options = job
        .options
        .as_object()
        .context("STRATA options must be an object")?;
    ensure!(
        options.len() == 2
            && options.get("output_format").and_then(Value::as_str) == Some(wire::FORMAT)
            && options.get("tier").and_then(Value::as_str) == Some(wire::TIER),
        "STRATA conversion accepts only output_format strata and tier balanced"
    );
    match job.kind.as_str() {
        "inspect" => inspect(job, cwd, progress),
        "plan" => plan(job, cwd, progress),
        "convert" => convert(job, cwd, progress),
        "verify" => verify(job, progress),
        _ => bail!("unexpected STRATA conversion stage {}", job.kind),
    }
}

fn header(kind: &str, host: &str) -> Value {
    json!({
        "kind": kind,
        "host": host,
        "output_format": wire::FORMAT,
        "tier": wire::TIER,
        "release_qualified": false,
    })
}

fn digest(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|text| text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

fn runtime_path(var: &str, directory: bool) -> Result<PathBuf> {
    let configured = env::var_os(var)
        .with_context(|| format!("{var} must point at the pinned STRATA runtime"))?;
    let path = PathBuf::from(&configured);
    ensure!(path.is_absolute(), "{var} must be an absolute path");
    let path = path
        .canonicalize()
        .with_context(|| format!("invalid {var} executable or directory"))?;
    let meta = fs::symlink_metadata(&path)?;
    let ok = if directory {
        meta.is_dir()
    } else {
        meta.is_file()
    };
    ensure!(
        ok,
        "{var} is not a {}",
        if directory {
            "directory"
        } else {
            "regular file"
        }
    );
    Ok(path)
}

/// Keep the configured invocation path: a venv Python loses its packages when
/// its symlink is resolved.
fn python_path() -> Result<PathBuf> {
    runtime_path(wire::PYTHON, false)?;
    Ok(env::var_os(wire::PYTHON).context("STRATA Python")?.into())
}

fn layout_dir() -> Result<PathBuf> {
    runtime_path(wire::LAYOUT, true)
}

/// The template header fixes the Balanced section geometry. The writer pads
/// every section to exactly those extents, so the prediction is exact for this
/// tier. It is only a disk estimate; the writer remains the authority.
fn predicted_bytes(layout: &Path) -> Result<u64> {
    let path = layout.join("Balanced.header");
    let mut header = [0u8; 16384];
    fs::File::open(&path)
        .with_context(|| format!("cannot open {}", path.display()))?
        .read_exact(&mut header)
        .with_context(|| format!("cannot read {}", path.display()))?;
    ensure!(
        &header[..8] == b"STRATA\0\x01",
        "unsupported Balanced layout header"
    );
    let mut end = PAGE;
    for sid in 0..6usize {
        let entry = &header[32 + sid * 64..][..16];
        let offset = u64::from_le_bytes(entry[..8].try_into().unwrap());
        let bytes = u64::from_le_bytes(entry[8..].try_into().unwrap());
        ensure!(
            offset >= PAGE && offset % PAGE == 0 && bytes > 0 && bytes % PAGE == 0,
            "misaligned Balanced layout section {sid}"
        );
        end = end.max(offset + bytes);
    }
    Ok(end)
}

fn preflight(cwd: &Path, layout: &Path) -> Result<Value> {
    let disk = converter::disk_preflight(cwd, predicted_bytes(layout)?)?;
    ensure!(
        disk["fits"] == true,
        "the STRATA output does not fit on the output filesystem"
    );
    Ok(disk)
}

/// The writer that every stage runs: the one this engine was built with.
fn writer_digest() -> String {
    format!("{:x}", Sha256::digest(WRITER_SOURCE))
}

fn source_input(job: &Job) -> Result<&crate::Input> {
    let [source] = job.inputs.as_slice() else {
        bail!("STRATA conversion needs one edited BF16 HF source");
    };
    ensure!(
        source.kind == "hf",
        "STRATA conversion needs one edited BF16 HF source"
    );
    Ok(source)
}

/// Run the pinned writer and capture its single JSON receipt line.
fn writer_run(
    python: &Path,
    writer: &Path,
    args: &[String],
    source_sha: &str,
    name: &'static str,
    progress: &Progress,
) -> Result<Value> {
    let mut args = args.to_vec();
    let manifest = if name != "strata_plan" && env::var_os(SOURCE_MANIFEST).is_some() {
        Some(runtime_path(SOURCE_MANIFEST, false)?)
    } else {
        None
    };
    let binding = bind_source(&mut args, manifest.as_deref(), source_sha)?;
    check_writer(writer)?;
    let cwd = env::current_dir()?;
    let mut command = Command::new(python);
    command
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", &cwd)
        .env("TMPDIR", &cwd)
        .env("LC_ALL", "C.UTF-8")
        .args(["-I", "-B", "-c", BOOTSTRAP])
        .arg(writer)
        .args(args);
    let request = json!({"__main__":WRITER_SOURCE, "direct_hash":HASH_SOURCE});
    let phase = progress.start(name, "bytes", None);
    let output = supervise::capture(
        &mut command,
        Some(serde_json::to_vec(&request)?),
        &cwd,
        supervise::Limits::new(24 * supervise::HOUR),
    )
    .context("cannot run the STRATA writer")?;
    ensure!(
        output.status.success(),
        "the STRATA writer failed: {}",
        output.tail(8)
    );
    phase.finish();
    ensure!(
        (output.stdout.len() as u64) <= MAX_RECEIPT,
        "the STRATA writer receipt is too large"
    );
    let receipt = serde_json::from_slice(&output.stdout)
        .context("the STRATA writer did not return one JSON receipt")?;
    check_binding(&receipt, binding.as_deref())?;
    Ok(receipt)
}

fn validate_check(receipt: &Value) -> Result<()> {
    ensure!(
        receipt["command"] == "check"
            && receipt["format"] == "strata_v1.2"
            && receipt["tier"] == wire::TIER
            && receipt["source"]["repo"].is_string()
            && receipt["source"]["shards"] == SOURCE_SHARDS
            && digest(&receipt["source"]["tree_sha256"])
            && receipt["source"]["revision"].as_str().is_some_and(|rev| {
                rev.len() == 40 && rev.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
            && digest(&receipt["ple"]["companion_sha256"])
            && digest(&receipt["ple"]["receipt_sha256"])
            && digest(&receipt["ple"]["header_sha256"]),
        "the STRATA writer check receipt is incomplete"
    );
    Ok(())
}

fn validate_plan(receipt: &Value) -> Result<()> {
    ensure!(
        receipt["command"] == "plan"
            && receipt["format"] == "strata_v1.2"
            && receipt["tier"] == wire::TIER
            && receipt["predicted_bytes"]
                .as_u64()
                .is_some_and(|bytes| bytes > PAGE)
            && receipt["sections"].as_array().is_some_and(|sections| {
                sections.len() == 6
                    && sections.iter().enumerate().all(|(index, section)| {
                        section["id"].as_u64() == Some(index as u64)
                            && section["bytes"]
                                .as_u64()
                                .is_some_and(|bytes| bytes > 0 && bytes % PAGE == 0)
                    })
            }),
        "the STRATA writer plan receipt is incomplete"
    );
    Ok(())
}

/// Normalize the writer receipt's per-section table into sorted records.
fn normalize_sections(receipt: &Value) -> Result<Vec<Value>> {
    let sections = receipt["sections"]
        .as_object()
        .context("the writer receipt lacks a section table")?;
    ensure!(
        sections.len() == 6,
        "the writer receipt must cover six sections"
    );
    let mut normalized = Vec::new();
    for sid in 0..6u64 {
        let entry = sections
            .get(&sid.to_string())
            .and_then(Value::as_array)
            .with_context(|| format!("writer receipt section {sid} is malformed"))?;
        ensure!(
            entry.len() == 3,
            "writer receipt section {sid} is malformed"
        );
        let offset = entry[0]
            .as_u64()
            .context("writer receipt section offset is invalid")?;
        let bytes = entry[1]
            .as_u64()
            .context("writer receipt section length is invalid")?;
        ensure!(
            offset >= PAGE
                && offset % PAGE == 0
                && bytes > 0
                && bytes % PAGE == 0
                && digest(&entry[2]),
            "writer receipt section {sid} is malformed"
        );
        normalized.push(json!({
            "id": sid,
            "offset": offset,
            "bytes": bytes,
            "sha256": entry[2],
        }));
    }
    Ok(normalized)
}

fn validate_write(receipt: &Value) -> Result<()> {
    ensure!(
        receipt["bytes"].as_u64().is_some_and(|bytes| bytes > PAGE) && digest(&receipt["sha256"]),
        "the STRATA writer receipt lacks a whole-file identity"
    );
    normalize_sections(receipt)?;
    Ok(())
}

fn inspect(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let source = source_input(job)?;
    let ids = integrity::check_inputs(&job.inputs, progress)?;
    let layout = layout_dir()?;
    let disk = preflight(cwd, &layout)?;
    let python = python_path()?;
    let writer = runtime_path(wire::WRITER, false)?;
    let mut args = vec![
        "check".to_string(),
        "--source-dir".to_string(),
        source.path.to_string_lossy().into_owned(),
        "--layout-dir".to_string(),
        layout.to_string_lossy().into_owned(),
    ];
    for (flag, var) in [
        ("--ple", wire::PLE),
        ("--ple-receipt", wire::PLE_RECEIPT),
        ("--ple-donor", wire::PLE_DONOR),
    ] {
        args.push(flag.to_string());
        args.push(runtime_path(var, false)?.to_string_lossy().into_owned());
    }
    ids.iter().try_for_each(integrity::Identity::check)?;
    let receipt = writer_run(
        &python,
        &writer,
        &args,
        &ids[0].sha256,
        "strata_check",
        progress,
    )?;
    validate_check(&receipt)?;
    ids.iter().try_for_each(integrity::Identity::check)?;
    let mut result = header("inspect", &source.host);
    result["inputs"] = json!(ids
        .iter()
        .zip(&job.inputs)
        .map(|(id, input)| id.input(input))
        .collect::<Vec<_>>());
    result["writer"] = json!({"script_sha256": writer_digest()});
    result["coverage"] = json!("inputs_verified");
    result["disk_preflight"] = disk;
    result["writer_receipt"] = receipt;
    Ok(result)
}

fn plan(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let source = source_input(job)?;
    let ids = integrity::check_inputs(&job.inputs, progress)?;
    let layout = layout_dir()?;
    let disk = preflight(cwd, &layout)?;
    let python = python_path()?;
    let writer = runtime_path(wire::WRITER, false)?;
    let args = vec![
        "plan".to_string(),
        "--layout-dir".to_string(),
        layout.to_string_lossy().into_owned(),
    ];
    ids.iter().try_for_each(integrity::Identity::check)?;
    let receipt = writer_run(
        &python,
        &writer,
        &args,
        &ids[0].sha256,
        "strata_plan",
        progress,
    )?;
    validate_plan(&receipt)?;
    ids.iter().try_for_each(integrity::Identity::check)?;
    let mut result = header("plan", &source.host);
    result["inputs"] = json!(ids
        .iter()
        .zip(&job.inputs)
        .map(|(id, input)| id.input(input))
        .collect::<Vec<_>>());
    result["writer"] = json!({"script_sha256": writer_digest()});
    result["coverage"] = json!("layout_plan");
    result["disk_preflight"] = disk;
    result["plan"] = receipt;
    Ok(result)
}

fn convert(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let source = source_input(job)?;
    let ids = integrity::check_inputs(&job.inputs, progress)?;
    let output = cwd.join(OUTPUT_NAME);
    ensure!(
        fs::symlink_metadata(&output).is_err(),
        "the STRATA output already exists"
    );
    let layout = layout_dir()?;
    let disk = preflight(cwd, &layout)?;
    let python = python_path()?;
    let writer = runtime_path(wire::WRITER, false)?;
    let mut args = vec![
        "write".to_string(),
        output.to_string_lossy().into_owned(),
        "--source-dir".to_string(),
        source.path.to_string_lossy().into_owned(),
        "--layout-dir".to_string(),
        layout.to_string_lossy().into_owned(),
        "--accept-native-nondraft-only".to_string(),
    ];
    for (flag, var) in [
        ("--ple", wire::PLE),
        ("--ple-receipt", wire::PLE_RECEIPT),
        ("--ple-donor", wire::PLE_DONOR),
    ] {
        args.push(flag.to_string());
        args.push(runtime_path(var, false)?.to_string_lossy().into_owned());
    }
    ids.iter().try_for_each(integrity::Identity::check)?;
    let receipt = writer_run(
        &python,
        &writer,
        &args,
        &ids[0].sha256,
        "strata_write",
        progress,
    )?;
    validate_write(&receipt)?;
    // The engine independently identifies the written pack; the receipt must
    // describe exactly those bytes.
    let identity = integrity::identify_output(&output, progress)?;
    ensure!(
        identity.sha256 == receipt["sha256"].as_str().unwrap_or_default()
            && identity.bytes == receipt["bytes"].as_u64().unwrap_or_default(),
        "the STRATA writer receipt does not match the written pack"
    );
    ids.iter().try_for_each(integrity::Identity::check)?;
    let mut result = header("convert", &source.host);
    result["inputs"] = json!(ids
        .iter()
        .zip(&job.inputs)
        .map(|(id, input)| id.input(input))
        .collect::<Vec<_>>());
    result["disk_preflight"] = disk;
    result["artifact"] = identity.artifact(&output, wire::KIND);
    result["sections"] = json!(normalize_sections(&receipt)?);
    result["writer"] = json!({"script_sha256": writer_digest(), "receipt": receipt});
    Ok(result)
}

fn verify(job: &Job, progress: &Progress) -> Result<Value> {
    let [source, output] = job.inputs.as_slice() else {
        bail!("STRATA verify needs the source and the converted pack");
    };
    ensure!(
        source.kind == "hf" && output.kind == wire::KIND,
        "STRATA verify needs the HF source and the converted pack"
    );
    let ids = integrity::check_inputs(&job.inputs, progress)?;
    let payload = crate::strata::verify_pack(&output.path, progress)?;
    ensure!(
        payload["tier"] == wire::TIER,
        "the converted pack is not the balanced tier"
    );
    ids.iter().try_for_each(integrity::Identity::check)?;
    let fields = payload
        .as_object()
        .context("the structural result is not an object")?;
    let mut result = header("verify", &source.host);
    result["inputs"] = json!(ids
        .iter()
        .zip(&job.inputs)
        .map(|(id, input)| id.input(input))
        .collect::<Vec<_>>());
    for (key, value) in fields {
        result[key.clone()] = value.clone();
    }
    Ok(result)
}
