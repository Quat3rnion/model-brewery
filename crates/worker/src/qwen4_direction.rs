//! Contract shared by the controller, worker, and offline Qwen4 CPU engine.
use crate::behavior_direction::{self, Registered};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, os::unix::fs::MetadataExt, path::Path};

pub const CAPABILITY: &str = "qwen4_direction";
pub const SCREEN: &str = "qwen4_ablation_screen";
pub const RUNTIME: &str = "qwen4_moe";
pub const RUNTIME_ENV: &str = "BREWERY_QWEN4_DIRECTION_RUNTIME";
pub const STAGING_ROOT_ENV: &str = "BREWERY_QWEN4_DIRECTION_STAGING";
pub const STAGE_ENV: &str = "BREWERY_QWEN4_DIRECTION_STAGE";
pub const RUNTIME_SHA256: &str = "824aa16281063599ce1372b49c6467a5491f734f0a0e4421320fe2b32f070874";
/// The GPU runtime of neuron scores: tools/qwen4-rocm-runtime.
pub const ROCM_RUNTIME_ENV: &str = "BREWERY_QWEN4_ROCM_RUNTIME";
pub const ROCM_RUNTIME_SHA256: &str =
    "0b3f5139fe7ed7c971016d239bcae783d64c49739cd03a15401c72bdb2ffedde";
pub const TRANSFORMERS_REVISION: &str = "c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c";
pub const TRANSFORMERS_ARCHIVE: &str =
    "transformers-c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c.tar.gz";
pub const TRANSFORMERS_ARCHIVE_SHA256: &str =
    "a8e5b0a250af2b4533df3ae176fd48cb61fd6a1d8370347a0c601f4cdfa914ee";
pub const SCRATCH_PIN: &str = "indexed_qwen4_direction_source";

pub fn job(kind: &str, source_kind: &str) -> bool {
    source_kind == "hf"
        && matches!(
            kind,
            behavior_direction::JOB | SCREEN | crate::neuron_score::JOB
        )
}

pub fn model_sha256(options: &Value) -> Result<&str> {
    options["model_sha256"]
        .as_str()
        .filter(|s| crate::is_digest(s))
        .context("expected the indexed HF tree SHA-256")
}

pub fn verify_runtime(result: &Value) -> bool {
    result["runtime"] == RUNTIME
        && result["runtime_sha256"] == RUNTIME_SHA256
        && result["transformers_revision"] == TRANSFORMERS_REVISION
        && result["executable_sha256"]
            .as_str()
            .is_some_and(crate::is_digest)
}

/// Stage only the verified indexed inventory. The runtime never follows a
/// path supplied by a checkpoint index outside this private view.
pub fn with_checkpoint<T>(
    source: &Path,
    pin: &str,
    staged: &Path,
    run: impl FnOnce() -> Result<T>,
) -> Result<T> {
    use crate::weight_spectra::source::{Checkpoint, INDEXED};
    let checkpoint = Checkpoint::open(("direction", source, INDEXED, Some(pin)), &mut || Ok(()))?;
    let unchanged = || {
        for (fd, old) in &checkpoint.files {
            let now = fd.metadata()?;
            ensure!(
                (now.len(), now.mtime(), now.mtime_nsec())
                    == (old.len(), old.mtime(), old.mtime_nsec()),
                "indexed checkpoint changed during the Qwen4 job"
            );
        }
        Ok::<_, anyhow::Error>(())
    };
    for (entry, (file, _)) in checkpoint.manifest.iter().zip(&checkpoint.files) {
        let target = staged.join(&entry.path);
        fs::create_dir_all(target.parent().unwrap())?;
        crate::weight_source::scratch::indexed::link(file, &target)?;
    }
    unchanged()?;
    let result = run()?;
    unchanged()?;
    Ok(result)
}

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingMode {
    #[default]
    WeightEdit,
    PleOutputReference,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Screen {
    pub model_sha256: String,
    pub direction_id: String,
    pub source_layer: usize,
    pub registered: Registered,
    pub held_out_pairs: usize,
    pub marker_token: usize,
    pub alphas: Vec<f64>,
    pub include_embeddings: bool,
    pub embedding_mode: EmbeddingMode,
    pub vector: Vec<f32>,
}

impl Screen {
    pub fn parse(value: &Value) -> Result<Self> {
        let r: Self = serde_json::from_value(value.clone())?;
        r.registered.check()?;
        model_sha256(value)?;
        crate::token(&r.direction_id)?;
        ensure!(
            r.registered
                .splits
                .as_ref()
                .is_some_and(|c| c.held_out == r.held_out_pairs)
                && r.source_layer < 4096
                && (2..=behavior_direction::MAX_REGISTERED_ROWS).contains(&r.held_out_pairs)
                && r.marker_token < 262144
                && (1..=4).contains(&r.alphas.len())
                && r.alphas
                    .iter()
                    .enumerate()
                    .all(|(i, a)| { *a > 0.0 && *a <= 4.0 && !r.alphas[..i].contains(a) })
                && (r.include_embeddings || matches!(r.embedding_mode, EmbeddingMode::WeightEdit))
                && (1..=16384).contains(&r.vector.len())
                && (behavior_direction::residual_norm(&r.vector) - 1.0).abs() < 1e-5,
            "invalid Qwen4 screen settings or direction"
        );
        Ok(r)
    }

    pub fn verify(&self, result: &Value, id: &str) -> Result<()> {
        ensure!(
            result["kind"] == SCREEN
                && result["schema_version"] == behavior_direction::VERSION
                && result["release_qualified"] == false
                && result["model_id"] == id
                && result["model_sha256"] == self.model_sha256
                && result["registered"] == json!(self.registered)
                && result["direction_id"] == self.direction_id
                && result["source_layer"] == self.source_layer
                && result["marker_token"] == self.marker_token
                && result["include_embeddings"] == self.include_embeddings
                && result["embedding_mode"] == json!(self.embedding_mode)
                && verify_runtime(result),
            "Qwen4 screen result does not match the request"
        );
        let rows = result["rows"]
            .as_array()
            .context("missing Qwen4 screen rows")?;
        ensure!(
            rows.len() == self.alphas.len() + 1,
            "wrong Qwen4 trial count"
        );
        for (i, row) in rows.iter().enumerate() {
            ensure!(
                row["alpha"] == json!(self.alphas.get(i.wrapping_sub(1))),
                "wrong Qwen4 screen alpha"
            );
            for side in ["positive", "negative"] {
                let stats = &row[side];
                ensure!(
                    stats["n"] == self.held_out_pairs
                        && stats["marker_top1"]
                            .as_u64()
                            .is_some_and(|n| n <= self.held_out_pairs as u64)
                        && stats["marker_rate"]
                            .as_f64()
                            .zip(stats["marker_top1"].as_u64())
                            .is_some_and(|(rate, hits)| (rate
                                - hits as f64 / self.held_out_pairs as f64)
                                .abs()
                                <= 1e-12)
                        && stats["mean_p_marker"]
                            .as_f64()
                            .is_some_and(|p| (0.0..=1.0).contains(&p))
                        && stats["mean_kl_first"]
                            .as_f64()
                            .is_some_and(|kl| kl >= 0.0 && (i != 0 || kl == 0.0)),
                    "invalid Qwen4 screen statistics"
                );
            }
        }
        Ok(())
    }
}
