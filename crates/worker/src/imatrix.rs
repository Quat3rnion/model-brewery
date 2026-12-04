use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const JOB: &str = "imatrix";
pub const CALIBRATION: &str = "imatrix-calibration";
pub const OUTPUT: &str = "imatrix.gguf";
pub const TOOL: &str = "BREWERY_QWEN4_IMATRIX";
pub const PIN: &str = "BREWERY_QWEN4_IMATRIX_SHA256";
pub const REVISION: &str = "72a780e6a6b5e64aee96379f67765760003d7948";
pub const CALIBRATION_LIMIT: u64 = 8 << 20;
pub const MATRIX_LIMIT: u64 = 1 << 30;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub source_sha256: String,
    pub calibration_sha256: String,
    pub ctx: u64,
    pub chunks: u64,
    pub threads: Option<u64>,
}

impl Options {
    pub fn parse(value: &Value) -> Result<Self> {
        let options: Self = serde_json::from_value(value.clone())?;
        ensure!(
            crate::is_digest(&options.source_sha256)
                && crate::is_digest(&options.calibration_sha256)
                && (64..=4096).contains(&options.ctx)
                && options.ctx.is_multiple_of(32)
                && (1..=512).contains(&options.chunks)
                && options.threads.is_none_or(|n| (1..=64).contains(&n)),
            "imatrix requires two SHA-256 pins, ctx 64..4096 in multiples of 32, chunks 1..512 and optional threads 1..64"
        );
        Ok(options)
    }
}
