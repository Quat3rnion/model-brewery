//! Bounded KL-anchored Contrastive LoRA / DPO scratch edit contract.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

pub const JOB: &str = "contrastive_lora";
pub const SPLIT_FIT: &str = "fit";

pub const DEFAULT_RANK: u32 = 16;
pub const MIN_RANK: u32 = 4;
pub const MAX_RANK: u32 = 64;

pub const DEFAULT_ALPHA: f64 = 32.0;
pub const MIN_ALPHA: f64 = 1.0;
pub const MAX_ALPHA: f64 = 128.0;

pub const DEFAULT_STEPS: u32 = 80;
pub const MIN_STEPS: u32 = 10;
pub const MAX_STEPS: u32 = 500;

pub const DEFAULT_LEARNING_RATE: f64 = 1e-4;
pub const MAX_LEARNING_RATE: f64 = 1e-2;

pub const DEFAULT_KL_BETA: f64 = 0.1;
pub const MIN_KL_BETA: f64 = 0.01;
pub const MAX_KL_BETA: f64 = 10.0;

pub const DEFAULT_MAX_ROWS_PER_SIDE: usize = 64;
pub const MIN_ROWS_PER_SIDE: usize = 8;
pub const MAX_ROWS_PER_SIDE: usize = 256;

pub const MAX_TARGET_MODULES: usize = 32;
pub const MAX_TARGET_MODULE_LEN: usize = 64;

pub const DEFAULT_TARGET_MODULES: &[&str] = &[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

fn default_rank() -> u32 {
    DEFAULT_RANK
}

fn default_alpha() -> f64 {
    DEFAULT_ALPHA
}

fn default_steps() -> u32 {
    DEFAULT_STEPS
}

fn default_learning_rate() -> f64 {
    DEFAULT_LEARNING_RATE
}

fn default_kl_beta() -> f64 {
    DEFAULT_KL_BETA
}

fn default_max_rows_per_side() -> usize {
    DEFAULT_MAX_ROWS_PER_SIDE
}

fn default_merge() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub sha256: String,
    pub set: String,
    #[serde(default = "default_rank")]
    pub rank: u32,
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default = "default_learning_rate")]
    pub learning_rate: f64,
    #[serde(default = "default_kl_beta")]
    pub kl_beta: f64,
    #[serde(default = "default_max_rows_per_side")]
    pub max_rows_per_side: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_modules: Option<Vec<String>>,
    #[serde(default = "default_merge")]
    pub merge: bool,
}

impl Request {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            crate::is_digest(&self.sha256),
            "expected a lowercase 64-hex parent SHA-256"
        );
        self.validate_params()
    }

    pub fn validate_params(&self) -> Result<()> {
        ensure!(
            crate::scratch_eval::registered::name_valid(&self.set),
            "invalid registered evaluation set name"
        );
        ensure!(
            (MIN_RANK..=MAX_RANK).contains(&self.rank),
            "rank must be between {MIN_RANK} and {MAX_RANK}"
        );
        ensure!(
            self.alpha.is_finite() && (MIN_ALPHA..=MAX_ALPHA).contains(&self.alpha),
            "alpha must be finite and between {MIN_ALPHA} and {MAX_ALPHA}"
        );
        ensure!(
            (MIN_STEPS..=MAX_STEPS).contains(&self.steps),
            "steps must be between {MIN_STEPS} and {MAX_STEPS}"
        );
        ensure!(
            self.learning_rate.is_finite()
                && self.learning_rate > 0.0
                && self.learning_rate <= MAX_LEARNING_RATE,
            "learning_rate must be finite and in (0.0, {MAX_LEARNING_RATE}]"
        );
        ensure!(
            self.kl_beta.is_finite() && (MIN_KL_BETA..=MAX_KL_BETA).contains(&self.kl_beta),
            "kl_beta must be finite and between {MIN_KL_BETA} and {MAX_KL_BETA}"
        );
        ensure!(
            (MIN_ROWS_PER_SIDE..=MAX_ROWS_PER_SIDE).contains(&self.max_rows_per_side),
            "max_rows_per_side must be between {MIN_ROWS_PER_SIDE} and {MAX_ROWS_PER_SIDE}"
        );
        if let Some(modules) = &self.target_modules {
            validate_target_modules(modules)?;
        }
        Ok(())
    }

    pub fn resolved_target_modules(&self) -> Vec<String> {
        match &self.target_modules {
            Some(modules) => modules.clone(),
            None => DEFAULT_TARGET_MODULES
                .iter()
                .map(|&name| name.to_owned())
                .collect(),
        }
    }
}

pub fn validate_target_modules(modules: &[String]) -> Result<()> {
    ensure!(
        (1..=MAX_TARGET_MODULES).contains(&modules.len()),
        "target_modules must contain 1 to {MAX_TARGET_MODULES} module names"
    );
    let mut seen = BTreeSet::new();
    for module in modules {
        let bytes = module.as_bytes();
        ensure!(
            (1..=MAX_TARGET_MODULE_LEN).contains(&bytes.len())
                && bytes[0].is_ascii_alphanumeric()
                && bytes
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')),
            "invalid target_modules entry '{module}': use non-empty ASCII module names"
        );
        ensure!(
            seen.insert(module.as_str()),
            "duplicate target_modules entry '{module}'"
        );
    }
    Ok(())
}

/// Envelope options stored on the queued `contrastive_lora` job.
/// Always pins the `tune` / `fit` partition digest and never exposes `screen` or `final_gate`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub parent_id: String,
    pub sha256: String,
    pub set: String,
    pub tune_sha256: String,
    pub split: String,
    pub rank: u32,
    pub alpha: f64,
    pub steps: u32,
    pub learning_rate: f64,
    pub kl_beta: f64,
    pub max_rows_per_side: usize,
    pub target_modules: Vec<String>,
    pub merge: bool,
}

impl Options {
    pub fn from_request(parent_id: String, req: &Request, tune_sha256: String) -> Result<Self> {
        req.validate()?;
        ensure!(
            crate::is_digest(&tune_sha256),
            "expected a lowercase tune partition SHA-256"
        );
        ensure!(!parent_id.trim().is_empty(), "parent_id must not be empty");
        Ok(Self {
            parent_id,
            sha256: req.sha256.clone(),
            set: req.set.clone(),
            tune_sha256,
            split: SPLIT_FIT.into(),
            rank: req.rank,
            alpha: req.alpha,
            steps: req.steps,
            learning_rate: req.learning_rate,
            kl_beta: req.kl_beta,
            max_rows_per_side: req.max_rows_per_side,
            target_modules: req.resolved_target_modules(),
            merge: req.merge,
        })
    }

    pub fn parse(options: &Value) -> Result<Self> {
        let parsed: Self = serde_json::from_value(options.clone())?;
        ensure!(
            !parsed.parent_id.trim().is_empty(),
            "parent_id must not be empty"
        );
        ensure!(
            crate::is_digest(&parsed.sha256),
            "expected a lowercase 64-hex parent SHA-256"
        );
        ensure!(
            crate::is_digest(&parsed.tune_sha256),
            "expected a lowercase tune partition SHA-256"
        );
        ensure!(
            parsed.split == SPLIT_FIT,
            "contrastive_lora may only read the fit/tune split"
        );
        let req = Request {
            sha256: parsed.sha256.clone(),
            set: parsed.set.clone(),
            rank: parsed.rank,
            alpha: parsed.alpha,
            steps: parsed.steps,
            learning_rate: parsed.learning_rate,
            kl_beta: parsed.kl_beta,
            max_rows_per_side: parsed.max_rows_per_side,
            target_modules: Some(parsed.target_modules.clone()),
            merge: parsed.merge,
        };
        req.validate()?;
        Ok(parsed)
    }
}

/// Verified training receipt written by `crates/engine/src/contrastive_lora.py`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub final_loss: f64,
    pub mean_kl: f64,
    pub steps_completed: u32,
    pub tensors_merged: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_sha256: Option<String>,
}

impl Receipt {
    pub fn validate(&self, expected_steps: u32) -> Result<()> {
        ensure!(
            self.final_loss.is_finite(),
            "contrastive_lora final_loss must be finite"
        );
        ensure!(
            self.mean_kl.is_finite() && self.mean_kl >= 0.0,
            "contrastive_lora mean_kl must be finite and non-negative"
        );
        ensure!(
            self.steps_completed >= 1 && self.steps_completed <= expected_steps,
            "contrastive_lora steps_completed out of bounds"
        );
        ensure!(
            self.tensors_merged > 0,
            "contrastive_lora must merge at least one tensor"
        );
        if let Some(sha) = &self.export_sha256 {
            ensure!(
                crate::is_digest(sha),
                "contrastive_lora export_sha256 must be a lowercase 64-hex digest"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const TUNE_SHA: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    fn valid_request() -> Request {
        serde_json::from_value(json!({
            "sha256": SHA,
            "set": "refusal-tune"
        }))
        .unwrap()
    }

    #[test]
    fn defaults_are_valid() {
        let req = valid_request();
        assert_eq!(req.rank, 16);
        assert_eq!(req.alpha, 32.0);
        assert_eq!(req.steps, 80);
        assert_eq!(req.learning_rate, 1e-4);
        assert_eq!(req.kl_beta, 0.1);
        assert_eq!(req.max_rows_per_side, 64);
        assert_eq!(req.target_modules, None);
        assert!(req.merge);
        assert!(req.validate().is_ok());
        assert_eq!(
            req.resolved_target_modules().len(),
            DEFAULT_TARGET_MODULES.len()
        );
    }

    #[test]
    fn rejects_invalid_sha256_and_set() {
        let mut req = valid_request();
        req.sha256 = "not-a-digest".into();
        assert!(req.validate().is_err());

        let mut req = valid_request();
        req.set = "../escape".into();
        assert!(req.validate().is_err());
    }

    #[test]
    fn rejects_out_of_bounds_hyperparameters() {
        for bad_rank in [0, 3, 65, 128] {
            let mut req = valid_request();
            req.rank = bad_rank;
            assert!(req.validate().is_err(), "rank {bad_rank} should fail");
        }
        for bad_alpha in [0.0, 0.99, 128.1, f64::NAN, f64::INFINITY] {
            let mut req = valid_request();
            req.alpha = bad_alpha;
            assert!(req.validate().is_err(), "alpha {bad_alpha} should fail");
        }
        for bad_steps in [0, 9, 501] {
            let mut req = valid_request();
            req.steps = bad_steps;
            assert!(req.validate().is_err(), "steps {bad_steps} should fail");
        }
        for bad_lr in [0.0, -1e-4, 0.011, f64::NAN, f64::INFINITY] {
            let mut req = valid_request();
            req.learning_rate = bad_lr;
            assert!(req.validate().is_err(), "lr {bad_lr} should fail");
        }
        for bad_kl in [0.0, 0.009, 10.01, f64::NAN, f64::NEG_INFINITY] {
            let mut req = valid_request();
            req.kl_beta = bad_kl;
            assert!(req.validate().is_err(), "kl_beta {bad_kl} should fail");
        }
        for bad_rows in [0, 7, 257] {
            let mut req = valid_request();
            req.max_rows_per_side = bad_rows;
            assert!(req.validate().is_err(), "rows {bad_rows} should fail");
        }
    }

    #[test]
    fn accepts_boundary_hyperparameters() {
        let low = Request {
            sha256: SHA.into(),
            set: "refusal-tune".into(),
            rank: 4,
            alpha: 1.0,
            steps: 10,
            learning_rate: 1e-7,
            kl_beta: 0.01,
            max_rows_per_side: 8,
            target_modules: Some(vec!["q_proj".into(), "o_proj".into()]),
            merge: true,
        };
        assert!(low.validate().is_ok());

        let high = Request {
            sha256: SHA.into(),
            set: "refusal-tune".into(),
            rank: 64,
            alpha: 128.0,
            steps: 500,
            learning_rate: 1e-2,
            kl_beta: 10.0,
            max_rows_per_side: 256,
            target_modules: Some(vec!["self_attn.q_proj".into()]),
            merge: false,
        };
        assert!(high.validate().is_ok());
    }

    #[test]
    fn validates_target_modules() {
        let mut req = valid_request();
        req.target_modules = Some(vec![]);
        assert!(req.validate().is_err());

        req.target_modules = Some(vec!["q_proj".into(), "q_proj".into()]);
        assert!(req.validate().is_err());

        req.target_modules = Some(vec!["bad module".into()]);
        assert!(req.validate().is_err());

        req.target_modules = Some(vec!["-leading-dash".into()]);
        assert!(req.validate().is_err());

        req.target_modules = Some(vec!["q_proj".into(), "down_proj".into()]);
        assert!(req.validate().is_ok());
    }

    #[test]
    fn options_enforce_fit_split_only() {
        let req = valid_request();
        let opts = Options::from_request("scr-1".into(), &req, TUNE_SHA.into()).unwrap();
        assert_eq!(opts.split, SPLIT_FIT);
        let mut val = serde_json::to_value(&opts).unwrap();
        assert!(Options::parse(&val).is_ok());

        for forbidden in ["screen", "final_gate", "held_out"] {
            val["split"] = json!(forbidden);
            assert!(
                Options::parse(&val).is_err(),
                "split {forbidden} must be rejected"
            );
        }
    }

    #[test]
    fn receipt_validation_checks_finiteness_and_bounds() {
        let ok = Receipt {
            final_loss: 0.42,
            mean_kl: 0.05,
            steps_completed: 80,
            tensors_merged: 14,
            export_sha256: Some(SHA.into()),
        };
        assert!(ok.validate(80).is_ok());

        let mut bad = ok.clone();
        bad.mean_kl = -0.01;
        assert!(bad.validate(80).is_err());

        let mut bad = ok.clone();
        bad.tensors_merged = 0;
        assert!(bad.validate(80).is_err());

        let mut bad = ok;
        bad.steps_completed = 81;
        assert!(bad.validate(80).is_err());
    }
}
