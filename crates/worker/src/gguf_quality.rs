use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const JOB: &str = "gguf_quality";
pub const STAGE: &str = "runtime";
pub const TOOL: &str = "BREWERY_GGUF_PERPLEXITY";
pub const TOOL_PIN: &str = "BREWERY_GGUF_PERPLEXITY_SHA256";
pub const CORPUS: &str = "BREWERY_GGUF_QUALITY_CORPUS";
pub const CORPUS_PIN: &str = "BREWERY_GGUF_QUALITY_CORPUS_SHA256";
pub const REVISION: &str = crate::imatrix::REVISION;
pub const GATE_CTX: u64 = 2048;
pub const GATE_CHUNKS: u64 = 16;
pub const MIN_SCORED_TOKENS: u64 = 100;
pub const MAX_REFERENCE_PPL: f64 = 1000.0;
pub const DEFAULT_MAX_RATIO: f64 = 3.0;

pub fn gate_context(candidate: u64, reference: u64) -> Option<u64> {
    let ctx = GATE_CTX.min(candidate).min(reference) / 32 * 32;
    (ctx >= 64).then_some(ctx)
}

pub fn scored_tokens(ctx: u64, chunks: u64) -> u64 {
    (ctx / 2).saturating_sub(1).saturating_mul(chunks)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub candidate_sha256: String,
    pub reference_sha256: String,
    pub corpus_sha256: String,
    pub ctx: u64,
    pub chunks: u64,
    pub threads: Option<u64>,
}

impl Options {
    pub fn parse(value: &Value) -> Result<Self> {
        let options: Self = serde_json::from_value(value.clone())?;
        ensure!(
            crate::is_digest(&options.candidate_sha256)
                && crate::is_digest(&options.reference_sha256)
                && crate::is_digest(&options.corpus_sha256)
                && (64..=4096).contains(&options.ctx)
                && options.ctx.is_multiple_of(32)
                && (1..=32).contains(&options.chunks)
                && scored_tokens(options.ctx, options.chunks) >= MIN_SCORED_TOKENS
                && options.threads.is_none_or(|n| (1..=64).contains(&n)),
            "GGUF quality needs SHA-256 pins, ctx 64..4096 in multiples of 32, chunks 1..32, at least 100 scored tokens, and optional threads 1..64"
        );
        Ok(options)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Gate {
    pub candidate_sha256: String,
    pub source_sha256: String,
    pub max_ratio: f64,
    pub threads: Option<u64>,
    pub qwen4_export: bool,
}

impl Gate {
    pub fn parse(value: &Value) -> Result<Self> {
        let gate: Self = serde_json::from_value(value.clone())?;
        ensure!(
            crate::is_digest(&gate.candidate_sha256)
                && crate::is_digest(&gate.source_sha256)
                && valid_ratio(gate.max_ratio)
                && gate.threads.is_none_or(|n| (1..=64).contains(&n)),
            "invalid GGUF runtime gate"
        );
        Ok(gate)
    }
}

pub fn valid_ratio(n: f64) -> bool {
    (1.0..=100.0).contains(&n)
}
