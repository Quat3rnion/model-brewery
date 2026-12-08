//! Admission and source identity shared by the controller, worker and engine.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{fs::Metadata, os::unix::fs::MetadataExt, path::Path};

pub const KIND: &str = "strata";
pub const INSPECT: &str = "strata_inspect";
pub const VERIFY: &str = "strata_verify";
pub const STAMP: &str = "strata_source_stamp";
// Conversion format and the only tier it supports so far.
pub const FORMAT: &str = "strata";
pub const TIER: &str = "balanced";
// Pinned writer runtime paths. The operator supplies them through the worker's
// engine environment; the engine refuses a STRATA conversion stage without them.
pub const PYTHON: &str = "BREWERY_STRATA_PYTHON";
pub const WRITER: &str = "BREWERY_STRATA_WRITER";
pub const LAYOUT: &str = "BREWERY_STRATA_LAYOUT";
pub const PLE: &str = "BREWERY_STRATA_PLE";
pub const PLE_RECEIPT: &str = "BREWERY_STRATA_PLE_RECEIPT";
pub const PLE_DONOR: &str = "BREWERY_STRATA_PLE_DONOR";
pub const WRITER_ENV: [&str; 6] = [PYTHON, WRITER, LAYOUT, PLE, PLE_RECEIPT, PLE_DONOR];

/// True for the inspect/plan/convert/verify stages of a STRATA conversion.
pub fn conversion(options: &Value) -> bool {
    options.get("output_format").and_then(Value::as_str) == Some(FORMAT)
}

pub fn job(kind: &str) -> bool {
    matches!(kind, INSPECT | VERIFY)
}

pub fn source(kind: &str, path: &Path) -> bool {
    kind == KIND && path.extension().is_some_and(|ext| ext == KIND)
}

pub fn expected_sha256<'a>(kind: &str, options: &'a Value) -> Result<Option<&'a str>> {
    let Some(options) = options.as_object() else {
        anyhow::bail!("STRATA job options must be an object");
    };
    if options.is_empty() {
        return Ok(None);
    }
    let pin = options.get("expected_sha256").and_then(Value::as_str);
    ensure!(
        kind == VERIFY && options.len() == 1 && pin.is_some_and(crate::is_digest),
        "Only strata_verify accepts expected_sha256 (64 lowercase hexadecimal digits)"
    );
    Ok(pin)
}

pub fn valid_receipt(
    kind: &str,
    host: &str,
    pin: Option<&str>,
    receipt: &Map<String, Value>,
) -> bool {
    let field = |key| receipt.get(key).unwrap_or(&Value::Null);
    let verified = kind == VERIFY;
    field("kind") == kind
        && field("host") == host
        && field("format") == "strata_v1.2"
        && field("architecture") == "qwen4_moe_text"
        && field("runtime_status") == "unmeasured"
        && field("provenance_status") == "not_established"
        && field("release_qualified") == false
        && field("whole_file_hashed") == verified
        && field("expected_sha256_matched") == pin.is_some()
        && !receipt.contains_key("artifact")
        && if verified {
            field("coverage") == "structural_only"
                && field("verified_sections") == &json!([0, 1, 2, 3, 4, 5])
                && field("sha256").as_str().is_some_and(crate::is_digest)
                && pin.is_none_or(|pin| field("sha256") == pin)
        } else {
            field("coverage") == "metadata_only"
                && field("verified_sections") == &json!([0, 3])
                && !receipt.contains_key("sha256")
        }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Stamp {
    dev: u64,
    ino: u64,
    pub bytes: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl Stamp {
    pub fn new(meta: &Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            bytes: meta.len(),
            mtime: (meta.mtime(), meta.mtime_nsec()),
            ctime: (meta.ctime(), meta.ctime_nsec()),
        }
    }
}
