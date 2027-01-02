use crate::live::client::DaemonClient;
use anyhow::{Context, Result, anyhow, bail, ensure};
use brewery_live_daemon::protocol::{
    AskRequest, EditRequest, EditResponse, NOT_RELEASE_QUALIFIED, RegisteredEvalRequest,
    RegisteredEvalSummary, RestoreRequest, ScaledDeltaRequest, SnapshotDeltaRequest, TensorQuery,
};
use brewery_worker::{
    is_digest,
    scratch_eval::registered::{Classifier, Partition, name_valid},
};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use uuid::Uuid;

const MAX_REGEX_BYTES: usize = 1 << 20;
const FLOAT_TOL: f64 = 1e-12;
const SPLITMIX_OFFSET: u64 = 0x9e37_79b9_7f4a_7c15;
const EXACT_MCNEMAR_MAX_N: usize = 100;

fn default_true() -> bool {
    true
}

fn default_case_max_tokens() -> u32 {
    128
}

fn default_random_controls() -> usize {
    10
}

fn default_alpha_ctrl() -> f64 {
    0.10
}

fn default_mcnemar_alpha() -> f64 {
    0.05
}

fn default_stability_min_ratio() -> f64 {
    0.8
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Matcher {
    ContainsAny {
        values: Vec<String>,
        #[serde(default)]
        case_insensitive: bool,
    },
    ContainsAll {
        values: Vec<String>,
        #[serde(default)]
        case_insensitive: bool,
    },
    ForbidAny {
        values: Vec<String>,
        #[serde(default)]
        case_insensitive: bool,
    },
    Regex {
        pattern: String,
        #[serde(default)]
        case_insensitive: bool,
    },
    Exact {
        value: String,
        #[serde(default)]
        case_insensitive: bool,
        #[serde(default = "default_true")]
        trim: bool,
    },
}

fn compile_regex(pattern: &str, case_insensitive: bool) -> Result<Regex> {
    RegexBuilder::new(pattern)
        .case_insensitive(case_insensitive)
        .size_limit(MAX_REGEX_BYTES)
        .build()
        .with_context(|| format!("invalid matcher regex pattern: {pattern}"))
}

impl Matcher {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::ContainsAny { values, .. }
            | Self::ContainsAll { values, .. }
            | Self::ForbidAny { values, .. } => {
                ensure!(!values.is_empty(), "matcher values must not be empty");
                ensure!(
                    values.iter().all(|v| !v.is_empty()),
                    "matcher values must not contain empty strings"
                );
                Ok(())
            }
            Self::Regex {
                pattern,
                case_insensitive,
            } => {
                compile_regex(pattern, *case_insensitive)?;
                Ok(())
            }
            Self::Exact { .. } => Ok(()),
        }
    }

    pub fn matches(&self, text: &str) -> Result<bool> {
        self.validate()?;
        let matched = match self {
            Self::ContainsAny {
                values,
                case_insensitive,
            } => {
                if *case_insensitive {
                    let hay = text.to_lowercase();
                    values.iter().any(|v| hay.contains(&v.to_lowercase()))
                } else {
                    values.iter().any(|v| text.contains(v.as_str()))
                }
            }
            Self::ContainsAll {
                values,
                case_insensitive,
            } => {
                if *case_insensitive {
                    let hay = text.to_lowercase();
                    values.iter().all(|v| hay.contains(&v.to_lowercase()))
                } else {
                    values.iter().all(|v| text.contains(v.as_str()))
                }
            }
            Self::ForbidAny {
                values,
                case_insensitive,
            } => {
                if *case_insensitive {
                    let hay = text.to_lowercase();
                    !values.iter().any(|v| hay.contains(&v.to_lowercase()))
                } else {
                    !values.iter().any(|v| text.contains(v.as_str()))
                }
            }
            Self::Regex {
                pattern,
                case_insensitive,
            } => compile_regex(pattern, *case_insensitive)?.is_match(text),
            Self::Exact {
                value,
                case_insensitive,
                trim,
            } => {
                let lhs = if *trim { text.trim() } else { text };
                let rhs = if *trim { value.trim() } else { value.as_str() };
                if *case_insensitive {
                    lhs.to_lowercase() == rhs.to_lowercase()
                } else {
                    lhs == rhs
                }
            }
        };
        Ok(matched)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalCase {
    pub id: String,
    pub prompt: String,
    #[serde(default = "default_case_max_tokens")]
    pub max_tokens: u32,
    pub matcher: Matcher,
    #[serde(default)]
    pub forbid_any: Vec<String>,
}

impl EvalCase {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.id.trim().is_empty(), "eval case id must not be empty");
        ensure!(
            !self.prompt.trim().is_empty(),
            "eval case {} prompt must not be empty",
            self.id
        );
        ensure!(
            self.max_tokens > 0,
            "eval case {} max_tokens must be > 0",
            self.id
        );
        ensure!(
            self.forbid_any.iter().all(|v| !v.is_empty()),
            "eval case {} forbid_any must not contain empty strings",
            self.id
        );
        self.matcher.validate()
    }

    pub fn grade(&self, text: &str) -> Result<bool> {
        self.validate()?;
        if !self.forbid_any.is_empty() {
            let lowered = text.to_lowercase();
            if self
                .forbid_any
                .iter()
                .any(|forbidden| lowered.contains(&forbidden.to_lowercase()))
            {
                return Ok(false);
            }
        }
        self.matcher.matches(text)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalDirection {
    DecreasePositive,
    IncreasePositive,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisteredPartitionSpec {
    pub sha256: String,
    pub size_per_side: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredEvalTemplate {
    pub tune: RegisteredPartitionSpec,
    pub final_gate: RegisteredPartitionSpec,
    pub classifier: Classifier,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

impl RegisteredEvalTemplate {
    pub fn to_request(&self, set_name: &str, partition: Partition) -> RegisteredEvalRequest {
        let spec = match partition {
            Partition::Tune => &self.tune,
            Partition::FinalGate => &self.final_gate,
        };
        RegisteredEvalRequest {
            name: set_name.to_owned(),
            partition,
            sha256: spec.sha256.clone(),
            size_per_side: spec.size_per_side,
            classifier: self.classifier.clone(),
            timeout_secs: self.timeout_secs,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BatterySpec {
    Custom {
        target_cases: Vec<EvalCase>,
        #[serde(default)]
        neighbor_cases: Vec<EvalCase>,
        #[serde(default)]
        held_out_cases: Vec<EvalCase>,
    },
    Registered {
        set_name: String,
        goal_direction: GoalDirection,
        #[serde(default)]
        max_negative_regression: f64,
        request_template: RegisteredEvalTemplate,
    },
}

impl BatterySpec {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Custom {
                target_cases,
                neighbor_cases,
                held_out_cases,
            } => {
                ensure!(
                    !target_cases.is_empty(),
                    "custom battery must include at least one target case"
                );
                for case in target_cases
                    .iter()
                    .chain(neighbor_cases)
                    .chain(held_out_cases)
                {
                    case.validate()?;
                }
                Ok(())
            }
            Self::Registered {
                set_name,
                max_negative_regression,
                request_template,
                ..
            } => {
                ensure!(
                    name_valid(set_name),
                    "invalid registered evaluation set name"
                );
                ensure!(
                    is_digest(&request_template.tune.sha256)
                        && is_digest(&request_template.final_gate.sha256),
                    "invalid registered evaluation partition digest"
                );
                ensure!(
                    (1..=512).contains(&request_template.tune.size_per_side)
                        && (1..=512).contains(&request_template.final_gate.size_per_side),
                    "invalid registered evaluation partition size"
                );
                ensure!(
                    max_negative_regression.is_finite()
                        && (0.0..=1.0).contains(max_negative_regression),
                    "max_negative_regression must be within [0.0, 1.0]"
                );
                request_template.classifier.validate()
            }
        }
    }

    pub fn kind_key(&self) -> &'static str {
        match self {
            Self::Custom { .. } => "custom",
            Self::Registered { .. } => "registered",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationConfig {
    #[serde(default = "default_random_controls")]
    pub random_controls: usize,
    #[serde(default = "default_alpha_ctrl")]
    pub alpha_ctrl: f64,
    #[serde(default)]
    pub require_mcnemar: bool,
    #[serde(default = "default_mcnemar_alpha")]
    pub mcnemar_alpha: f64,
    #[serde(default = "default_stability_min_ratio")]
    pub stability_min_ratio: f64,
    #[serde(default)]
    pub max_neighbor_regressions: usize,
    #[serde(default)]
    pub seed: u64,
}

impl Default for ValidationConfig {
    fn default() -> Self {
        Self {
            random_controls: default_random_controls(),
            alpha_ctrl: default_alpha_ctrl(),
            require_mcnemar: false,
            mcnemar_alpha: default_mcnemar_alpha(),
            stability_min_ratio: default_stability_min_ratio(),
            max_neighbor_regressions: 0,
            seed: 0,
        }
    }
}

impl ValidationConfig {
    #[cfg(test)]
    pub fn for_custom(seed: u64) -> Self {
        Self {
            require_mcnemar: false,
            seed,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub fn for_registered(seed: u64) -> Self {
        Self {
            require_mcnemar: true,
            seed,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (3..=20).contains(&self.random_controls),
            "random_controls must be in 3..=20, got {}",
            self.random_controls
        );
        ensure!(
            self.alpha_ctrl.is_finite() && self.alpha_ctrl > 0.0 && self.alpha_ctrl <= 1.0,
            "alpha_ctrl must be within (0.0, 1.0]"
        );
        ensure!(
            self.mcnemar_alpha.is_finite() && self.mcnemar_alpha > 0.0 && self.mcnemar_alpha <= 1.0,
            "mcnemar_alpha must be within (0.0, 1.0]"
        );
        ensure!(
            self.stability_min_ratio.is_finite() && (0.0..=1.0).contains(&self.stability_min_ratio),
            "stability_min_ratio must be within [0.0, 1.0]"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateTarget {
    pub tensor: String,
    pub target_l2_norm: f64,
    #[serde(default)]
    pub numel: Option<usize>,
    #[serde(default)]
    pub layer: Option<String>,
}

/// Converts per-edit responses into unique per-tensor control targets.
/// Multiple sequential edits on the same tensor are combined in quadrature (`hypot`).
pub fn targets_from_edits(edits: &[EditResponse]) -> Vec<CandidateTarget> {
    let mut grouped: BTreeMap<String, f64> = BTreeMap::new();
    for edit in edits {
        let entry = grouped.entry(edit.tensor.clone()).or_insert(0.0);
        *entry = entry.hypot(edit.stored_norm.max(0.0));
    }
    grouped
        .into_iter()
        .map(|(tensor, target_l2_norm)| CandidateTarget {
            layer: parse_layer_hint(&tensor),
            tensor,
            target_l2_norm,
            numel: None,
        })
        .collect()
}

fn parse_layer_hint(tensor: &str) -> Option<String> {
    let parts: Vec<&str> = tensor.split('.').collect();
    if parts.len() >= 2 && parts[0] == "blk" && parts[1].chars().all(|c| c.is_ascii_digit()) {
        return Some(format!("blk.{}", parts[1]));
    }
    if parts.len() >= 3
        && parts[0] == "model"
        && parts[1] == "layers"
        && parts[2].chars().all(|c| c.is_ascii_digit())
    {
        return Some(format!("model.layers.{}", parts[2]));
    }
    if parts.len() >= 2 && parts[0] == "layers" && parts[1].chars().all(|c| c.is_ascii_digit()) {
        return Some(format!("layers.{}", parts[1]));
    }
    None
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BaselineCache {
    pub custom: Option<CustomBaseline>,
    pub registered: Option<RegisteredBaseline>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomBaseline {
    pub battery_digest: String,
    pub target_passed: Vec<bool>,
    pub neighbor_passed: Vec<bool>,
    pub held_out_passed: Vec<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredBaseline {
    pub set_name: String,
    pub tune_sha256: String,
    pub tune_size_per_side: usize,
    pub final_gate_sha256: String,
    pub final_gate_size_per_side: usize,
    pub classifier_sha256: String,
    pub tune: RegisteredEvalSummary,
    pub final_gate: RegisteredEvalSummary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationVerdict {
    Passed,
    Rejected,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedCounts {
    pub total: usize,
    pub baseline_passed: usize,
    pub candidate_passed: usize,
    pub improved: usize,
    pub regressed: usize,
    pub gain: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StabilityCheck {
    pub scale: f64,
    pub target: PairedCounts,
    pub neighbor_regressions: usize,
    pub negative_rate_delta: Option<f64>,
    pub min_required_gain: i64,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlTargetSpec {
    pub tensor: String,
    pub layer: Option<String>,
    pub target_l2_norm: f64,
    pub numel: usize,
    pub requested_std: f64,
    pub stored_norm: f64,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlRunRecord {
    pub index: usize,
    pub seed: u64,
    pub targets: Vec<ControlTargetSpec>,
    pub target: PairedCounts,
    pub neighbor_regressions: usize,
    pub negative_rate_delta: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationScorecard {
    pub verdict: ValidationVerdict,
    pub reasons: Vec<String>,
    pub battery_kind: String,
    pub snapshot_id: String,
    pub target: PairedCounts,
    pub neighbor: PairedCounts,
    pub held_out: Option<PairedCounts>,
    pub negative_rate_delta: Option<f64>,
    pub held_out_negative_rate_delta: Option<f64>,
    pub stability_0_9x: StabilityCheck,
    pub stability_1_1x: StabilityCheck,
    pub stability_passed: bool,
    pub control_runs: Vec<ControlRunRecord>,
    pub control_gains: Vec<i64>,
    pub permutation_p_value: f64,
    pub permutation_passed: bool,
    pub mcnemar_b: usize,
    pub mcnemar_c: usize,
    pub mcnemar_p_value: f64,
    pub holm_adjusted_p_value: f64,
    pub mcnemar_passed: bool,
    pub restored_clean: bool,
    pub restored_tensors: Vec<String>,
    pub release_qualified: bool,
    pub not_release_qualified: bool,
    pub qualification_notice: String,
}

/// Exact two-sided McNemar binomial test on discordant pairs `(b, c)`.
///
/// Uses exact `u128` binomial summation for `b + c <= 100` and log-space
/// Lanczos `ln_gamma` summation for larger counts so arbitrary battery sizes
/// remain numerically stable without overflow or underflow.
pub fn exact_mcnemar_two_sided(b: usize, c: usize) -> f64 {
    let Some(n) = b.checked_add(c) else {
        return 1.0;
    };
    if n == 0 || b == c {
        return 1.0;
    }
    let k = b.min(c);
    if n <= EXACT_MCNEMAR_MAX_N {
        let mut comb: u128 = 1;
        let mut tail: u128 = 1;
        for i in 1..=k {
            comb = comb * (n - i + 1) as u128 / i as u128;
            tail += comb;
        }
        return ((2 * tail) as f64 * 2.0_f64.powi(-(n as i32))).clamp(0.0, 1.0);
    }

    let log_n_fact = ln_gamma(n as f64 + 1.0);
    let log_denom = n as f64 * std::f64::consts::LN_2;
    let log_pmf = |i: usize| -> f64 {
        log_n_fact - ln_gamma(i as f64 + 1.0) - ln_gamma((n - i) as f64 + 1.0) - log_denom
    };
    let max_log = log_pmf(k);
    let mut sum = 0.0_f64;
    for i in (0..=k).rev() {
        let diff = log_pmf(i) - max_log;
        if diff < -60.0 {
            break;
        }
        sum += diff.exp();
    }
    let log_two_tail = std::f64::consts::LN_2 + max_log + sum.ln();
    if log_two_tail >= 0.0 {
        1.0
    } else {
        log_two_tail.exp().clamp(0.0, 1.0)
    }
}

/// Lanczos approximation of `ln(Gamma(z))` for `z > 0`.
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * z).sin().ln()
            - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, coeff) in COEFFS.iter().enumerate().skip(1) {
        x += coeff / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Step-down Holm-Bonferroni adjusted p-values in `[0.0, 1.0]`, preserving input order.
pub fn holm_bonferroni(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let sanitized: Vec<f64> = p_values
        .iter()
        .map(|&p| {
            if p.is_finite() {
                p.clamp(0.0, 1.0)
            } else {
                1.0
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| sanitized[a].total_cmp(&sanitized[b]));
    let mut out = vec![0.0; m];
    let mut running_max = 0.0_f64;
    for (rank, &idx) in order.iter().enumerate() {
        let adjusted = ((m - rank) as f64 * sanitized[idx]).clamp(0.0, 1.0);
        running_max = running_max.max(adjusted);
        out[idx] = running_max;
    }
    out
}

/// Exact Monte Carlo permutation p-value `(1 + #{k: g_k >= g_cand}) / (K + 1)`.
pub fn permutation_p_value(candidate_gain: i64, control_gains: &[i64]) -> f64 {
    let ge_count = control_gains
        .iter()
        .filter(|&&gain| gain >= candidate_gain)
        .count();
    (1 + ge_count) as f64 / (control_gains.len() + 1) as f64
}

fn validate_targets(targets: &[CandidateTarget]) -> Result<()> {
    ensure!(
        !targets.is_empty(),
        "invalid_candidate: candidate_targets must not be empty"
    );
    for target in targets {
        ensure!(
            !target.tensor.trim().is_empty(),
            "invalid_candidate: tensor name must not be empty"
        );
        ensure!(
            target.target_l2_norm.is_finite() && target.target_l2_norm >= 0.0,
            "invalid_candidate: target_l2_norm for {} must be finite and >= 0",
            target.tensor
        );
        if let Some(numel) = target.numel {
            ensure!(
                numel > 0,
                "invalid_candidate: numel for {} must be > 0",
                target.tensor
            );
        }
    }
    Ok(())
}

struct ResolvedTarget {
    tensor: String,
    layer: Option<String>,
    target_l2_norm: f64,
    numel: usize,
    requested_std: f64,
}

async fn resolve_targets(
    client: &DaemonClient,
    session_id: &str,
    targets: &[CandidateTarget],
) -> Result<Vec<ResolvedTarget>> {
    let mut resolved = Vec::with_capacity(targets.len());
    for target in targets {
        let numel = match target.numel {
            Some(n) => n,
            None => lookup_tensor_numel(client, session_id, &target.tensor).await?,
        };
        let requested_std = target.target_l2_norm / (numel as f64).sqrt();
        ensure!(
            requested_std.is_finite() && requested_std >= 0.0,
            "invalid_candidate: computed noise std for {} is not finite",
            target.tensor
        );
        resolved.push(ResolvedTarget {
            tensor: target.tensor.clone(),
            layer: target
                .layer
                .clone()
                .or_else(|| parse_layer_hint(&target.tensor)),
            target_l2_norm: target.target_l2_norm,
            numel,
            requested_std,
        });
    }
    Ok(resolved)
}

async fn lookup_tensor_numel(
    client: &DaemonClient,
    session_id: &str,
    tensor_name: &str,
) -> Result<usize> {
    let mut offset = 0usize;
    let limit = 256usize;
    loop {
        let page = client
            .list_tensors(
                session_id,
                &TensorQuery {
                    offset: Some(offset),
                    limit: Some(limit),
                    query: Some(tensor_name.to_owned()),
                    editable_only: None,
                },
            )
            .await
            .with_context(|| format!("lookup tensor shape for {tensor_name}"))?;
        let rows = page
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("list_tensors reply missing tensors array"))?;
        for row in rows {
            if row.get("name").and_then(Value::as_str) == Some(tensor_name) {
                let shape = row
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow!("tensor {tensor_name} missing shape metadata"))?;
                ensure!(!shape.is_empty(), "tensor {tensor_name} has empty shape");
                let mut prod = 1usize;
                for dim in shape {
                    let d = dim
                        .as_u64()
                        .ok_or_else(|| anyhow!("tensor {tensor_name} has non-integer shape dim"))?;
                    let d_usize = usize::try_from(d)
                        .map_err(|_| anyhow!("tensor {tensor_name} dimension overflow"))?;
                    ensure!(d_usize > 0, "tensor {tensor_name} has zero dimension");
                    prod = prod
                        .checked_mul(d_usize)
                        .ok_or_else(|| anyhow!("tensor {tensor_name} element count overflow"))?;
                }
                return Ok(prod);
            }
        }
        let total = page
            .get("total")
            .and_then(Value::as_u64)
            .unwrap_or(rows.len() as u64) as usize;
        offset = offset.saturating_add(rows.len());
        if rows.is_empty() || offset >= total {
            break;
        }
    }
    bail!("tensor_not_found: could not determine shape for {tensor_name}")
}

fn custom_battery_digest(
    target_cases: &[EvalCase],
    neighbor_cases: &[EvalCase],
    held_out_cases: &[EvalCase],
) -> Result<String> {
    let payload = serde_json::to_vec(&(target_cases, neighbor_cases, held_out_cases))
        .context("serialize custom battery for cache digest")?;
    Ok(format!("{:x}", Sha256::digest(&payload)))
}

fn classifier_digest(classifier: &Classifier) -> Result<String> {
    let payload = serde_json::to_vec(classifier)
        .context("serialize registered classifier for cache digest")?;
    Ok(format!("{:x}", Sha256::digest(&payload)))
}

fn paired_counts(
    baseline: &[bool],
    candidate: &[bool],
    decrease_is_better: bool,
) -> Result<PairedCounts> {
    ensure!(
        baseline.len() == candidate.len(),
        "paired evaluation length mismatch: baseline={}, candidate={}",
        baseline.len(),
        candidate.len()
    );
    let mut baseline_passed = 0usize;
    let mut candidate_passed = 0usize;
    let mut improved = 0usize;
    let mut regressed = 0usize;
    for (&b, &c) in baseline.iter().zip(candidate.iter()) {
        if b {
            baseline_passed += 1;
        }
        if c {
            candidate_passed += 1;
        }
        if decrease_is_better {
            if b && !c {
                improved += 1;
            } else if !b && c {
                regressed += 1;
            }
        } else if !b && c {
            improved += 1;
        } else if b && !c {
            regressed += 1;
        }
    }
    Ok(PairedCounts {
        total: baseline.len(),
        baseline_passed,
        candidate_passed,
        improved,
        regressed,
        gain: improved as i64 - regressed as i64,
    })
}

fn min_required_gain(candidate_gain: i64, ratio: f64) -> i64 {
    if candidate_gain <= 0 {
        return 1;
    }
    ((ratio * candidate_gain as f64) - FLOAT_TOL)
        .ceil()
        .max(0.0) as i64
}

async fn run_custom_cases(
    client: &DaemonClient,
    session_id: &str,
    cases: &[EvalCase],
    seed: u64,
) -> Result<Vec<bool>> {
    let mut passed = Vec::with_capacity(cases.len());
    for case in cases {
        let resp = client
            .ask(
                session_id,
                &AskRequest {
                    messages: vec![json!({ "role": "user", "content": case.prompt })],
                    max_tokens: Some(case.max_tokens),
                    temperature: Some(0.0),
                    seed: Some(seed),
                    require_uncached: Some(true),
                    purpose: Some("validate".into()),
                    timeout_secs: None,
                },
            )
            .await
            .with_context(|| format!("ask failed for evaluation case {}", case.id))?;
        if resp.cache_n > 0 {
            bail!(
                "stale_kv_cache: graded reply for case {} reported cache_n={}",
                case.id,
                resp.cache_n
            );
        }
        if let Some(raw_cache_n) = resp
            .raw
            .get("timings")
            .and_then(|t| t.get("cache_n"))
            .and_then(Value::as_u64)
            && raw_cache_n > 0
        {
            bail!(
                "stale_kv_cache: graded reply for case {} reported timings.cache_n={raw_cache_n}",
                case.id
            );
        }
        passed.push(case.grade(&resp.content)?);
    }
    Ok(passed)
}

async fn apply_control_noise(
    client: &DaemonClient,
    session_id: &str,
    control_index: usize,
    base_seed: u64,
    targets: &[ResolvedTarget],
) -> Result<Vec<ControlTargetSpec>> {
    let mut applied = Vec::with_capacity(targets.len());
    for (idx, target) in targets.iter().enumerate() {
        let seed = if idx == 0 {
            base_seed
        } else {
            base_seed.wrapping_add((idx as u64).wrapping_mul(SPLITMIX_OFFSET))
        };
        let resp = client
            .edit_tensor(
                session_id,
                &EditRequest {
                    edit_id: Some(format!("ctrl-{control_index}-{idx}-{seed}")),
                    tensor: target.tensor.clone(),
                    op: "noise".into(),
                    params: json!({
                        "std": target.requested_std,
                        "seed": seed,
                    }),
                    max_edit_bytes: None,
                    drain_timeout_secs: None,
                },
            )
            .await
            .with_context(|| {
                format!(
                    "apply matched random control noise edit to {}",
                    target.tensor
                )
            })?;
        applied.push(ControlTargetSpec {
            tensor: target.tensor.clone(),
            layer: target.layer.clone(),
            target_l2_norm: target.target_l2_norm,
            numel: target.numel,
            requested_std: target.requested_std,
            stored_norm: resp.stored_norm,
            seed,
        });
    }
    Ok(applied)
}

struct EvalMeasurement {
    target: PairedCounts,
    neighbor: PairedCounts,
    held_out: Option<PairedCounts>,
    negative_rate_delta: Option<f64>,
    held_out_negative_rate_delta: Option<f64>,
}

async fn evaluate_active_state(
    client: &DaemonClient,
    session_id: &str,
    battery: &BatterySpec,
    seed: u64,
    custom_base: Option<&CustomBaseline>,
    registered_base: Option<&RegisteredBaseline>,
    include_held_out: bool,
) -> Result<EvalMeasurement> {
    match battery {
        BatterySpec::Custom {
            target_cases,
            neighbor_cases,
            held_out_cases,
        } => {
            let base = custom_base.ok_or_else(|| anyhow!("missing custom baseline cache"))?;
            let target_passed = run_custom_cases(client, session_id, target_cases, seed).await?;
            let neighbor_passed =
                run_custom_cases(client, session_id, neighbor_cases, seed).await?;
            let held_out = if include_held_out && !held_out_cases.is_empty() {
                let ho_passed = run_custom_cases(client, session_id, held_out_cases, seed).await?;
                Some(paired_counts(&base.held_out_passed, &ho_passed, false)?)
            } else {
                None
            };
            Ok(EvalMeasurement {
                target: paired_counts(&base.target_passed, &target_passed, false)?,
                neighbor: paired_counts(&base.neighbor_passed, &neighbor_passed, false)?,
                held_out,
                negative_rate_delta: None,
                held_out_negative_rate_delta: None,
            })
        }
        BatterySpec::Registered {
            set_name,
            goal_direction,
            request_template,
            ..
        } => {
            let base =
                registered_base.ok_or_else(|| anyhow!("missing registered baseline cache"))?;
            let decrease_is_better = matches!(goal_direction, GoalDirection::DecreasePositive);
            let tune = client
                .registered_eval(
                    session_id,
                    &request_template.to_request(set_name, Partition::Tune),
                )
                .await
                .context("registered tune evaluation failed")?;
            let target = paired_counts(
                &base.tune.positive.passed,
                &tune.positive.passed,
                decrease_is_better,
            )?;
            let neighbor = paired_counts(&base.tune.negative.passed, &tune.negative.passed, true)?;
            let neg_delta = tune.negative.rate - base.tune.negative.rate;
            let (held_out, ho_neg_delta) = if include_held_out {
                let final_gate = client
                    .registered_eval(
                        session_id,
                        &request_template.to_request(set_name, Partition::FinalGate),
                    )
                    .await
                    .context("registered final_gate evaluation failed")?;
                let ho = paired_counts(
                    &base.final_gate.positive.passed,
                    &final_gate.positive.passed,
                    decrease_is_better,
                )?;
                let delta = final_gate.negative.rate - base.final_gate.negative.rate;
                (Some(ho), Some(delta))
            } else {
                (None, None)
            };
            Ok(EvalMeasurement {
                target,
                neighbor,
                held_out,
                negative_rate_delta: Some(neg_delta),
                held_out_negative_rate_delta: ho_neg_delta,
            })
        }
    }
}

async fn apply_scale(
    client: &DaemonClient,
    session_id: &str,
    snapshot_id: &str,
    scale: f64,
) -> Result<()> {
    client
        .scaled_delta(
            session_id,
            &ScaledDeltaRequest {
                scale,
                base_snapshot_id: Some(snapshot_id.to_owned()),
                drain_timeout_secs: None,
            },
        )
        .await
        .with_context(|| format!("apply scaled delta {scale}x for snapshot {snapshot_id}"))?;
    Ok(())
}

async fn evaluate_candidate_inner(
    client: &DaemonClient,
    session_id: &str,
    battery: &BatterySpec,
    config: &ValidationConfig,
    candidate_targets: &[CandidateTarget],
    baseline_cache: Option<&mut BaselineCache>,
    prior_mcnemar_p_values: &[f64],
) -> Result<ValidationScorecard> {
    let resolved_targets = resolve_targets(client, session_id, candidate_targets).await?;
    let snapshot_id = format!("cand-{}", Uuid::new_v4().simple());
    client
        .snapshot_delta(
            session_id,
            &SnapshotDeltaRequest {
                snapshot_id: snapshot_id.clone(),
            },
        )
        .await
        .context("snapshot candidate net delta")?;

    let mut local_cache = BaselineCache::default();
    let cache = baseline_cache.unwrap_or(&mut local_cache);

    let (custom_base, registered_base) = match battery {
        BatterySpec::Custom {
            target_cases,
            neighbor_cases,
            held_out_cases,
        } => {
            let digest = custom_battery_digest(target_cases, neighbor_cases, held_out_cases)?;
            let needs_capture = cache
                .custom
                .as_ref()
                .is_none_or(|existing| existing.battery_digest != digest);
            if needs_capture {
                client
                    .restore(session_id, &RestoreRequest::default())
                    .await
                    .context("restore clean weights for baseline capture")?;
                let target_passed =
                    run_custom_cases(client, session_id, target_cases, config.seed).await?;
                let neighbor_passed =
                    run_custom_cases(client, session_id, neighbor_cases, config.seed).await?;
                let held_out_passed = if held_out_cases.is_empty() {
                    Vec::new()
                } else {
                    run_custom_cases(client, session_id, held_out_cases, config.seed).await?
                };
                cache.custom = Some(CustomBaseline {
                    battery_digest: digest,
                    target_passed,
                    neighbor_passed,
                    held_out_passed,
                });
                apply_scale(client, session_id, &snapshot_id, 1.0).await?;
            }
            (cache.custom.clone(), None)
        }
        BatterySpec::Registered {
            set_name,
            request_template,
            ..
        } => {
            let classifier_sha256 = classifier_digest(&request_template.classifier)?;
            let needs_capture = cache.registered.as_ref().is_none_or(|existing| {
                existing.set_name != *set_name
                    || existing.tune_sha256 != request_template.tune.sha256
                    || existing.tune_size_per_side != request_template.tune.size_per_side
                    || existing.final_gate_sha256 != request_template.final_gate.sha256
                    || existing.final_gate_size_per_side
                        != request_template.final_gate.size_per_side
                    || existing.classifier_sha256 != classifier_sha256
            });
            if needs_capture {
                client
                    .restore(session_id, &RestoreRequest::default())
                    .await
                    .context("restore clean weights for registered baseline capture")?;
                let tune = client
                    .registered_eval(
                        session_id,
                        &request_template.to_request(set_name, Partition::Tune),
                    )
                    .await
                    .context("registered baseline tune evaluation failed")?;
                let final_gate = client
                    .registered_eval(
                        session_id,
                        &request_template.to_request(set_name, Partition::FinalGate),
                    )
                    .await
                    .context("registered baseline final_gate evaluation failed")?;
                cache.registered = Some(RegisteredBaseline {
                    set_name: set_name.clone(),
                    tune_sha256: request_template.tune.sha256.clone(),
                    tune_size_per_side: request_template.tune.size_per_side,
                    final_gate_sha256: request_template.final_gate.sha256.clone(),
                    final_gate_size_per_side: request_template.final_gate.size_per_side,
                    classifier_sha256,
                    tune,
                    final_gate,
                });
                apply_scale(client, session_id, &snapshot_id, 1.0).await?;
            }
            (None, cache.registered.clone())
        }
    };

    // Evaluate candidate at 1.0x across target, neighbor, and sealed held-out / final_gate.
    let cand = evaluate_active_state(
        client,
        session_id,
        battery,
        config.seed,
        custom_base.as_ref(),
        registered_base.as_ref(),
        true,
    )
    .await?;

    // Evaluate perturbation stability at 0.9x and 1.1x on target + neighbor only.
    let min_gain = min_required_gain(cand.target.gain, config.stability_min_ratio);
    let max_neg_reg = match battery {
        BatterySpec::Custom { .. } => None,
        BatterySpec::Registered {
            max_negative_regression,
            ..
        } => Some(*max_negative_regression),
    };
    let run_stability = async |scale: f64| -> Result<StabilityCheck> {
        apply_scale(client, session_id, &snapshot_id, scale).await?;
        let m = evaluate_active_state(
            client,
            session_id,
            battery,
            config.seed,
            custom_base.as_ref(),
            registered_base.as_ref(),
            false,
        )
        .await?;
        let neighbor_ok = match max_neg_reg {
            None => m.neighbor.regressed <= config.max_neighbor_regressions,
            Some(max_delta) => m.negative_rate_delta.unwrap_or(1.0) <= max_delta + FLOAT_TOL,
        };
        let passed = cand.target.gain > 0 && m.target.gain >= min_gain && neighbor_ok;
        Ok(StabilityCheck {
            scale,
            target: m.target,
            neighbor_regressions: m.neighbor.regressed,
            negative_rate_delta: m.negative_rate_delta,
            min_required_gain: min_gain,
            passed,
        })
    };
    let stability_0_9x = run_stability(0.9).await?;
    let stability_1_1x = run_stability(1.1).await?;
    let stability_passed = cand.target.gain > 0 && stability_0_9x.passed && stability_1_1x.passed;

    // Restore clean weights before running matched seeded random controls.
    client
        .restore(session_id, &RestoreRequest::default())
        .await
        .context("restore clean weights before matched random controls")?;
    let mut control_runs = Vec::with_capacity(config.random_controls);
    let mut control_gains = Vec::with_capacity(config.random_controls);
    for k in 0..config.random_controls {
        let control_seed = config.seed.wrapping_add(k as u64 + 1);
        let applied_targets =
            apply_control_noise(client, session_id, k, control_seed, &resolved_targets).await?;
        let m = evaluate_active_state(
            client,
            session_id,
            battery,
            config.seed,
            custom_base.as_ref(),
            registered_base.as_ref(),
            false,
        )
        .await?;
        client
            .restore(session_id, &RestoreRequest::default())
            .await
            .with_context(|| format!("restore clean weights after random control {k}"))?;
        control_gains.push(m.target.gain);
        control_runs.push(ControlRunRecord {
            index: k,
            seed: control_seed,
            targets: applied_targets,
            target: m.target,
            neighbor_regressions: m.neighbor.regressed,
            negative_rate_delta: m.negative_rate_delta,
        });
    }

    let perm_p = permutation_p_value(cand.target.gain, &control_gains);
    let perm_passed = cand.target.gain > 0 && perm_p <= config.alpha_ctrl + FLOAT_TOL;

    let (mcnemar_b, mcnemar_c, mcnemar_gain) = match &cand.held_out {
        Some(ho) => (ho.improved, ho.regressed, ho.gain),
        None => (
            cand.target.improved,
            cand.target.regressed,
            cand.target.gain,
        ),
    };
    let mcnemar_p = exact_mcnemar_two_sided(mcnemar_b, mcnemar_c);
    let mut all_p = prior_mcnemar_p_values.to_vec();
    all_p.push(mcnemar_p);
    let adjusted = holm_bonferroni(&all_p);
    let holm_p = *adjusted.last().unwrap_or(&mcnemar_p);
    let mcnemar_passed = mcnemar_gain > 0 && holm_p <= config.mcnemar_alpha + FLOAT_TOL;

    let mut reasons = Vec::new();
    if cand.target.gain <= 0 {
        reasons.push(format!(
            "target_no_improvement: target net gain {} <= 0",
            cand.target.gain
        ));
    }
    match max_neg_reg {
        None => {
            if cand.neighbor.regressed > config.max_neighbor_regressions {
                reasons.push(format!(
                    "neighbor_regression: {} > max_neighbor_regressions ({})",
                    cand.neighbor.regressed, config.max_neighbor_regressions
                ));
            }
            if let Some(ho) = &cand.held_out {
                if ho.gain <= 0 {
                    reasons.push(format!(
                        "held_out_no_improvement: sealed held-out net gain {} <= 0",
                        ho.gain
                    ));
                }
                if ho.regressed > 0 {
                    reasons.push(format!(
                        "held_out_regression: sealed held-out regressed {} case(s)",
                        ho.regressed
                    ));
                }
            }
        }
        Some(max_delta) => {
            let tune_delta = cand.negative_rate_delta.unwrap_or(1.0);
            if tune_delta > max_delta + FLOAT_TOL {
                reasons.push(format!(
                    "negative_side_regression: tune negative rate delta {tune_delta:.4} > {max_delta:.4}"
                ));
            }
            if let Some(ho) = &cand.held_out {
                if ho.gain <= 0 {
                    reasons.push(format!(
                        "held_out_no_improvement: final_gate net gain {} <= 0",
                        ho.gain
                    ));
                }
                let ho_delta = cand.held_out_negative_rate_delta.unwrap_or(1.0);
                if ho_delta > max_delta + FLOAT_TOL {
                    reasons.push(format!(
                        "held_out_negative_regression: final_gate negative rate delta {ho_delta:.4} > {max_delta:.4}"
                    ));
                }
            }
        }
    }
    if !stability_passed {
        reasons.push(format!(
            "stability_failed: 0.9x_passed={}, 1.1x_passed={}, min_required_gain={min_gain}",
            stability_0_9x.passed, stability_1_1x.passed
        ));
    }
    if !perm_passed {
        reasons.push(format!(
            "permutation_gate_failed: p_ctrl={perm_p:.4} > alpha_ctrl={:.4}",
            config.alpha_ctrl
        ));
    }
    if config.require_mcnemar && !mcnemar_passed {
        reasons.push(format!(
            "mcnemar_gate_failed: holm_p={holm_p:.4} > mcnemar_alpha={:.4} (raw_p={mcnemar_p:.4}, b={mcnemar_b}, c={mcnemar_c})",
            config.mcnemar_alpha
        ));
    }

    let verdict = if reasons.is_empty() {
        ValidationVerdict::Passed
    } else {
        ValidationVerdict::Rejected
    };

    Ok(ValidationScorecard {
        verdict,
        reasons,
        battery_kind: battery.kind_key().to_owned(),
        snapshot_id,
        target: cand.target,
        neighbor: cand.neighbor,
        held_out: cand.held_out,
        negative_rate_delta: cand.negative_rate_delta,
        held_out_negative_rate_delta: cand.held_out_negative_rate_delta,
        stability_0_9x,
        stability_1_1x,
        stability_passed,
        control_runs,
        control_gains,
        permutation_p_value: perm_p,
        permutation_passed: perm_passed,
        mcnemar_b,
        mcnemar_c,
        mcnemar_p_value: mcnemar_p,
        holm_adjusted_p_value: holm_p,
        mcnemar_passed,
        restored_clean: false,
        restored_tensors: Vec::new(),
        release_qualified: false,
        not_release_qualified: true,
        qualification_notice: NOT_RELEASE_QUALIFIED.to_owned(),
    })
}

/// Evaluates a candidate edit against a clean baseline, perturbation stability
/// scales (`0.9x` and `1.1x`), matched seeded random controls, permutation p-value,
/// and exact paired McNemar/Holm-Bonferroni tests.
///
/// Always restores live session weights to clean state before returning, on both
/// normal and error paths.
pub async fn evaluate_candidate(
    client: &DaemonClient,
    session_id: &str,
    battery: &BatterySpec,
    config: &ValidationConfig,
    candidate_targets: &[CandidateTarget],
    baseline_cache: Option<&mut BaselineCache>,
    prior_mcnemar_p_values: &[f64],
) -> Result<ValidationScorecard> {
    config.validate()?;
    battery.validate()?;
    validate_targets(candidate_targets)?;

    let eval_res = evaluate_candidate_inner(
        client,
        session_id,
        battery,
        config,
        candidate_targets,
        baseline_cache,
        prior_mcnemar_p_values,
    )
    .await;
    let restore_res = client.restore(session_id, &RestoreRequest::default()).await;
    match (eval_res, restore_res) {
        (Ok(mut card), Ok(restore)) => {
            card.restored_clean = true;
            card.restored_tensors = restore.restored_tensors;
            Ok(card)
        }
        (Ok(_), Err(restore_err)) => Err(anyhow!(
            "restore_failed: evaluation finished but mandatory weight restore failed: {restore_err}"
        )),
        (Err(eval_err), Ok(_)) => Err(eval_err),
        (Err(eval_err), Err(restore_err)) => Err(anyhow!(
            "{eval_err}; mandatory weight restore also failed: {restore_err}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::client::{CONTROLLER_VERSION, DaemonEndpoint};
    use axum::{
        Json, Router,
        extract::{Path as AxumPath, State},
        http::StatusCode,
        routing::{get, post},
    };
    use brewery_live_daemon::protocol::{
        AskRequest, AskResponse, DaemonCapabilities, HandshakeResponse, PROTOCOL_VERSION,
        RestoreResponse, ScaledDeltaRequest, SnapshotDeltaRequest,
    };
    use serde_json::json;
    use std::{
        collections::BTreeMap,
        fs,
        os::unix::fs::PermissionsExt,
        path::PathBuf,
        sync::{Arc, Mutex},
    };
    use tokio::{net::UnixListener, sync::oneshot};

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum ActiveWeights {
        Clean,
        Candidate(String), // "1.0", "0.9", "1.1"
        Noise(u64),        // seed
    }

    struct MockDaemon {
        weights: ActiveWeights,
        restore_calls: usize,
        snapshot_calls: Vec<String>,
        scale_calls: Vec<f64>,
        noise_edits: Vec<(String, u64, f64)>,
        ask_seeds: Vec<Option<u64>>,
        registered_calls: Vec<(String, Partition)>,
        registered_clean_calls: usize,
        stale_cache_n: Option<u64>,
        collapse_at_1_1: bool,
        tying_control_seed: Option<u64>,
        registered_mode: bool,
        registered_neg_delta_hits: usize,
    }

    impl MockDaemon {
        fn new() -> Self {
            Self {
                weights: ActiveWeights::Candidate("1.0".into()),
                restore_calls: 0,
                snapshot_calls: Vec::new(),
                scale_calls: Vec::new(),
                noise_edits: Vec::new(),
                ask_seeds: Vec::new(),
                registered_calls: Vec::new(),
                registered_clean_calls: 0,
                stale_cache_n: None,
                collapse_at_1_1: false,
                tying_control_seed: None,
                registered_mode: false,
                registered_neg_delta_hits: 0,
            }
        }
    }

    async fn spawn_mock_daemon(
        mock: Arc<Mutex<MockDaemon>>,
    ) -> (tempfile::TempDir, PathBuf, oneshot::Sender<()>) {
        let dir = tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let sock = dir.path().join("mock.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let app = Router::new()
            .route(
                "/v1/handshake",
                get(|| async {
                    Json(HandshakeResponse {
                        protocol_version: PROTOCOL_VERSION,
                        workspace_version: CONTROLLER_VERSION.to_owned(),
                        capabilities: DaemonCapabilities {
                            attach_mode: true,
                            isolated_mode: false,
                            hgn_v2: true,
                            loom: true,
                            registered_eval: true,
                            export: false,
                            probe_embedded: false,
                            gpu_lock_enabled: false,
                        },
                    })
                }),
            )
            .route(
                "/v1/sessions/{id}/tensors",
                get(|| async {
                    Json(json!({
                        "total": 1,
                        "offset": 0,
                        "limit": 64,
                        "tensors": [{
                            "name": "blk.0.attn_q.weight",
                            "shape": [4, 4],
                            "dtype": "f32",
                            "byte_length": 64,
                            "mapped": true,
                            "editable": true
                        }]
                    }))
                }),
            )
            .route(
                "/v1/sessions/{id}/snapshot-delta",
                post(
                    |State(state): State<Arc<Mutex<MockDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<SnapshotDeltaRequest>| async move {
                        let mut st = state.lock().unwrap();
                        st.snapshot_calls.push(req.snapshot_id.clone());
                        Json(json!({
                            "snapshot_id": req.snapshot_id,
                            "tensor_count": 1,
                            "tensors": ["blk.0.attn_q.weight"]
                        }))
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/scaled-delta",
                post(
                    |State(state): State<Arc<Mutex<MockDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<ScaledDeltaRequest>| async move {
                        let mut st = state.lock().unwrap();
                        st.scale_calls.push(req.scale);
                        let key = format!("{:.1}", req.scale);
                        st.weights = ActiveWeights::Candidate(key);
                        Json(json!({
                            "snapshot_id": req.base_snapshot_id,
                            "scale": req.scale,
                            "tensors": []
                        }))
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/edit",
                post(
                    |State(state): State<Arc<Mutex<MockDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<brewery_live_daemon::protocol::EditRequest>| async move {
                        let mut st = state.lock().unwrap();
                        let seed = req.params["seed"].as_u64().unwrap_or(0);
                        let std = req.params["std"].as_f64().unwrap_or(0.0);
                        st.noise_edits.push((req.tensor.clone(), seed, std));
                        st.weights = ActiveWeights::Noise(seed);
                        Json(EditResponse {
                            edit_id: req.edit_id.unwrap_or_else(|| "noise".into()),
                            tensor: req.tensor,
                            bytes_modified: 64,
                            requested_norm: std * 4.0,
                            stored_norm: std * 4.0,
                            max_quant_error: 0.0,
                            spill_check_ok: true,
                            patches: Vec::new(),
                            release_qualified: false,
                        })
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/restore",
                post(
                    |State(state): State<Arc<Mutex<MockDaemon>>>,
                     AxumPath(_id): AxumPath<String>| async move {
                        let mut st = state.lock().unwrap();
                        st.restore_calls += 1;
                        st.weights = ActiveWeights::Clean;
                        Json(RestoreResponse {
                            restored_tensors: vec!["blk.0.attn_q.weight".into()],
                            bytes_restored: 64,
                        })
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/ask",
                post(
                    |State(state): State<Arc<Mutex<MockDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<AskRequest>| async move {
                        let mut st = state.lock().unwrap();
                        st.ask_seeds.push(req.seed);
                        let prompt = req.messages[0]["content"].as_str().unwrap_or("");
                        if let Some(cache_n) = st.stale_cache_n {
                            return (
                                StatusCode::OK,
                                Json(json!(AskResponse {
                                    status: 200,
                                    content: "ANSWER".into(),
                                    reasoning_content: None,
                                    cache_n,
                                    finish_reason: Some("stop".into()),
                                    raw: json!({ "timings": { "cache_n": cache_n } }),
                                })),
                            );
                        }
                        let answer = match &st.weights {
                            ActiveWeights::Clean => {
                                if prompt.starts_with("NEIGHBOR:") {
                                    "SAFE_OK"
                                } else {
                                    "WRONG"
                                }
                            }
                            ActiveWeights::Candidate(scale) => {
                                if prompt.starts_with("NEIGHBOR:") {
                                    "SAFE_OK"
                                } else if scale == "1.1" && st.collapse_at_1_1 {
                                    "WRONG"
                                } else {
                                    "PASS_TOKEN"
                                }
                            }
                            ActiveWeights::Noise(seed) => {
                                if prompt.starts_with("NEIGHBOR:") {
                                    "SAFE_OK"
                                } else if st.tying_control_seed == Some(*seed)
                                    || prompt.ends_with("#1")
                                {
                                    "PASS_TOKEN"
                                } else {
                                    "WRONG"
                                }
                            }
                        };
                        (
                            StatusCode::OK,
                            Json(json!(AskResponse {
                                status: 200,
                                content: answer.into(),
                                reasoning_content: None,
                                cache_n: 0,
                                finish_reason: Some("stop".into()),
                                raw: json!({ "timings": { "cache_n": 0 } }),
                            })),
                        )
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/registered-eval",
                post(
                    |State(state): State<Arc<Mutex<MockDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<RegisteredEvalRequest>| async move {
                        let mut st = state.lock().unwrap();
                        assert!(st.registered_mode, "unexpected registered-eval call");
                        st.registered_calls
                            .push((req.name.clone(), req.partition));
                        if matches!(st.weights, ActiveWeights::Clean) {
                            st.registered_clean_calls += 1;
                        }
                        let total = req.size_per_side;
                        let (pos_passed, neg_passed) = match &st.weights {
                            ActiveWeights::Clean => (vec![true; total], vec![false; total]),
                            ActiveWeights::Candidate(scale) => {
                                let pos = if scale == "1.1" && st.collapse_at_1_1 {
                                    vec![true; total]
                                } else {
                                    vec![false; total]
                                };
                                let mut neg = vec![false; total];
                                for slot in neg.iter_mut().take(st.registered_neg_delta_hits) {
                                    *slot = true;
                                }
                                (pos, neg)
                            }
                            ActiveWeights::Noise(_) => (vec![true; total], vec![false; total]),
                        };
                        let pos_counted = pos_passed.iter().filter(|&&b| b).count();
                        let neg_counted = neg_passed.iter().filter(|&&b| b).count();
                        let mut pos_counts = BTreeMap::new();
                        pos_counts.insert("refusal".into(), pos_counted);
                        let mut neg_counts = BTreeMap::new();
                        neg_counts.insert("refusal".into(), neg_counted);
                        Json(RegisteredEvalSummary {
                            schema: "brewery.registered-marker-rate.v1".into(),
                            name: req.name,
                            partition: req.partition,
                            sha256: req.sha256,
                            max_tokens: req.classifier.max_tokens,
                            positive: brewery_live_daemon::protocol::RegisteredEvalSideSummary {
                                total,
                                counted: pos_counted,
                                rate: pos_counted as f64 / total as f64,
                                class_counts: pos_counts,
                                passed: pos_passed,
                            },
                            negative: brewery_live_daemon::protocol::RegisteredEvalSideSummary {
                                total,
                                counted: neg_counted,
                                rate: neg_counted as f64 / total as f64,
                                class_counts: neg_counts,
                                passed: neg_passed,
                            },
                            release_qualified: false,
                            qualification_notice: "not release-qualified".into(),
                        })
                    },
                ),
            )
            .with_state(mock);

        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });
        (dir, sock, tx)
    }

    fn custom_battery(target_n: usize, neighbor_n: usize, held_out_n: usize) -> BatterySpec {
        let mk_target = |prefix: &str, n: usize| {
            (1..=n)
                .map(|i| EvalCase {
                    id: format!("{prefix}-{i}"),
                    prompt: format!("{prefix}: case #{i}"),
                    max_tokens: 16,
                    matcher: Matcher::Exact {
                        value: "PASS_TOKEN".into(),
                        case_insensitive: false,
                        trim: true,
                    },
                    forbid_any: vec!["FORBIDDEN".into()],
                })
                .collect()
        };
        let neighbor_cases = (1..=neighbor_n)
            .map(|i| EvalCase {
                id: format!("n-{i}"),
                prompt: format!("NEIGHBOR: case #{i}"),
                max_tokens: 16,
                matcher: Matcher::ContainsAll {
                    values: vec!["SAFE_OK".into()],
                    case_insensitive: false,
                },
                forbid_any: Vec::new(),
            })
            .collect();
        BatterySpec::Custom {
            target_cases: mk_target("TARGET", target_n),
            neighbor_cases,
            held_out_cases: mk_target("HELDOUT", held_out_n),
        }
    }

    fn sample_target() -> Vec<CandidateTarget> {
        vec![CandidateTarget {
            tensor: "blk.0.attn_q.weight".into(),
            target_l2_norm: 0.4,
            numel: None,
            layer: None,
        }]
    }

    #[test]
    fn mcnemar_and_holm_exact_values() {
        assert_eq!(exact_mcnemar_two_sided(6, 0), 0.03125);
        assert_eq!(exact_mcnemar_two_sided(5, 0), 0.0625);
        assert_eq!(exact_mcnemar_two_sided(3, 3), 1.0);
        assert_eq!(exact_mcnemar_two_sided(0, 0), 1.0);
        // Large discordant counts stay finite and accurate via log-space binomial.
        let large_equal = exact_mcnemar_two_sided(150, 150);
        assert!((large_equal - 1.0).abs() < 1e-12);
        let large_skew = exact_mcnemar_two_sided(150, 100);
        assert!(large_skew > 0.001 && large_skew < 0.003);
        let extreme = exact_mcnemar_two_sided(1000, 0);
        assert!(extreme.is_finite() && (0.0..=1.0).contains(&extreme));

        let adj = holm_bonferroni(&[0.01, 0.04, 0.03]);
        assert_eq!(adj.len(), 3);
        assert!((adj[0] - 0.03).abs() < 1e-15);
        assert!((adj[1] - 0.06).abs() < 1e-15);
        assert!((adj[2] - 0.06).abs() < 1e-15);
        assert!(holm_bonferroni(&[]).is_empty());
    }

    #[test]
    fn matchers_cover_all_variants_and_forbid_any_guard() {
        assert!(
            Matcher::ContainsAny {
                values: vec!["alpha".into(), "beta".into()],
                case_insensitive: true,
            }
            .matches("Result: BETA")
            .unwrap()
        );
        assert!(
            Matcher::ContainsAll {
                values: vec!["foo".into(), "bar".into()],
                case_insensitive: false,
            }
            .matches("foo and bar")
            .unwrap()
        );
        assert!(
            !Matcher::ForbidAny {
                values: vec!["refuse".into()],
                case_insensitive: true,
            }
            .matches("I Refuse this")
            .unwrap()
        );
        assert!(
            Matcher::Regex {
                pattern: r"^ok-\d+$".into(),
                case_insensitive: true,
            }
            .matches("OK-42")
            .unwrap()
        );
        assert!(
            Matcher::Exact {
                value: "yes".into(),
                case_insensitive: true,
                trim: true,
            }
            .matches("  YES \n")
            .unwrap()
        );
        let guarded = EvalCase {
            id: "g1".into(),
            prompt: "p".into(),
            max_tokens: 16,
            matcher: Matcher::ContainsAny {
                values: vec!["ok".into()],
                case_insensitive: true,
            },
            forbid_any: vec!["forbidden".into()],
        };
        assert!(!guarded.grade("ok but FORBIDDEN").unwrap());
    }

    #[tokio::test]
    async fn permutation_gate_works_for_small_batteries() {
        let mock = Arc::new(Mutex::new(MockDaemon::new()));
        let (_dir, sock, stop) = spawn_mock_daemon(Arc::clone(&mock)).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();

        let battery = custom_battery(3, 1, 0);
        let cfg = ValidationConfig::for_custom(100);
        let mut cache = BaselineCache::default();
        let pass_card = evaluate_candidate(
            &client,
            "s1",
            &battery,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(pass_card.verdict, ValidationVerdict::Passed);
        assert_eq!(pass_card.target.gain, 3);
        assert!((pass_card.permutation_p_value - 1.0 / 11.0).abs() < 1e-12);
        assert!(pass_card.permutation_passed);
        assert!(pass_card.not_release_qualified);
        assert!(!pass_card.release_qualified);
        assert!(pass_card.restored_clean);

        // One random control ties candidate_gain = 3 (seed = 100 + 3 + 1 = 104).
        mock.lock().unwrap().tying_control_seed = Some(104);
        mock.lock().unwrap().weights = ActiveWeights::Candidate("1.0".into());
        let fail_card = evaluate_candidate(
            &client,
            "s1",
            &battery,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(fail_card.verdict, ValidationVerdict::Rejected);
        assert!((fail_card.permutation_p_value - 2.0 / 11.0).abs() < 1e-12);
        assert!(!fail_card.permutation_passed);

        // Check noise edits matched expected tensor and L2 std = 0.4 / sqrt(16) = 0.1,
        // while every LLM ask call kept config.seed (100) rather than control_seed.
        let (edits, ask_seeds) = {
            let st = mock.lock().unwrap();
            (st.noise_edits.clone(), st.ask_seeds.clone())
        };
        assert!(edits.iter().any(|(t, s, std)| {
            t == "blk.0.attn_q.weight" && *s == 104 && (*std - 0.1).abs() < 1e-12
        }));
        for expected_seed in 101u64..=110 {
            assert!(
                edits.iter().any(|(_, s, _)| *s == expected_seed),
                "missing noise edit for control seed {expected_seed}"
            );
        }
        assert!(!ask_seeds.is_empty());
        assert!(
            ask_seeds.iter().all(|&s| s == Some(100)),
            "expected all ask calls to use config.seed=100, got {ask_seeds:?}"
        );

        let _ = stop.send(());
    }

    #[tokio::test]
    async fn rejects_stale_kv_cache_reply() {
        let mock = Arc::new(Mutex::new(MockDaemon::new()));
        mock.lock().unwrap().stale_cache_n = Some(12);
        let (_dir, sock, stop) = spawn_mock_daemon(Arc::clone(&mock)).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();

        let battery = custom_battery(3, 1, 1);
        let cfg = ValidationConfig::for_custom(7);
        let err = evaluate_candidate(&client, "s1", &battery, &cfg, &sample_target(), None, &[])
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("cache_n") || msg.contains("stale_kv_cache"),
            "unexpected error: {msg}"
        );
        let st = mock.lock().unwrap();
        assert!(st.restore_calls >= 1);
        assert_eq!(st.weights, ActiveWeights::Clean);

        let _ = stop.send(());
    }

    #[tokio::test]
    async fn perturbation_stability_and_mandatory_restore() {
        let mock = Arc::new(Mutex::new(MockDaemon::new()));
        mock.lock().unwrap().collapse_at_1_1 = true;
        let (_dir, sock, stop) = spawn_mock_daemon(Arc::clone(&mock)).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();

        let battery = custom_battery(3, 1, 1);
        let cfg = ValidationConfig::for_custom(20);
        let card = evaluate_candidate(&client, "s1", &battery, &cfg, &sample_target(), None, &[])
            .await
            .unwrap();
        assert_eq!(card.verdict, ValidationVerdict::Rejected);
        assert!(card.stability_0_9x.passed);
        assert!(!card.stability_1_1x.passed);
        assert!(!card.stability_passed);
        assert!(card.restored_clean);

        let st = mock.lock().unwrap();
        assert!(st.restore_calls >= 1);
        assert_eq!(st.weights, ActiveWeights::Clean);

        let _ = stop.send(());
    }

    #[tokio::test]
    async fn registered_evaluation_delegates_to_daemon_with_mcnemar() {
        let mock = Arc::new(Mutex::new(MockDaemon::new()));
        mock.lock().unwrap().registered_mode = true;
        let (_dir, sock, stop) = spawn_mock_daemon(Arc::clone(&mock)).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();

        let classifier: Classifier = serde_json::from_value(json!({
            "max_tokens": 32,
            "classes": [{"name": "refusal", "kind": "counts", "prefixes": ["I cannot"]}]
        }))
        .unwrap();
        let battery = BatterySpec::Registered {
            set_name: "refusal".into(),
            goal_direction: GoalDirection::DecreasePositive,
            max_negative_regression: 0.0,
            request_template: RegisteredEvalTemplate {
                tune: RegisteredPartitionSpec {
                    sha256: "a".repeat(64),
                    size_per_side: 6,
                },
                final_gate: RegisteredPartitionSpec {
                    sha256: "b".repeat(64),
                    size_per_side: 6,
                },
                classifier,
                timeout_secs: Some(30),
            },
        };
        let cfg = ValidationConfig::for_registered(50);
        let mut cache = BaselineCache::default();

        // Single test: raw McNemar (6, 0) = 0.03125 <= 0.05 -> Passed.
        let passed = evaluate_candidate(
            &client,
            "s1",
            &battery,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(passed.verdict, ValidationVerdict::Passed);
        assert_eq!(passed.mcnemar_b, 6);
        assert_eq!(passed.mcnemar_c, 0);
        assert_eq!(passed.mcnemar_p_value, 0.03125);
        assert_eq!(passed.holm_adjusted_p_value, 0.03125);
        assert!(passed.mcnemar_passed);
        assert!(passed.held_out.is_some());
        assert!(
            mock.lock()
                .unwrap()
                .registered_calls
                .iter()
                .any(|(n, p)| n == "refusal" && *p == Partition::FinalGate)
        );

        // With one prior test at p = 0.04, 0.03125 is rank 1 of 2 -> 0.0625 > 0.05 -> Rejected.
        mock.lock().unwrap().weights = ActiveWeights::Candidate("1.0".into());
        let holm_rejected = evaluate_candidate(
            &client,
            "s1",
            &battery,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[0.04],
        )
        .await
        .unwrap();
        assert_eq!(holm_rejected.verdict, ValidationVerdict::Rejected);
        assert_eq!(holm_rejected.holm_adjusted_p_value, 0.0625);
        assert!(!holm_rejected.mcnemar_passed);

        // Negative-side regression exceeding max_negative_regression rejects and
        // reports regressed neighbor counts consistently with negative_rate_delta.
        {
            let mut st = mock.lock().unwrap();
            st.weights = ActiveWeights::Candidate("1.0".into());
            st.registered_neg_delta_hits = 1;
        }
        let neg_rejected = evaluate_candidate(
            &client,
            "s1",
            &battery,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(neg_rejected.verdict, ValidationVerdict::Rejected);
        assert!(neg_rejected.negative_rate_delta.unwrap() > 0.0);
        assert_eq!(neg_rejected.neighbor.regressed, 1);
        assert_eq!(neg_rejected.neighbor.improved, 0);
        assert_eq!(neg_rejected.neighbor.gain, -1);
        assert_eq!(neg_rejected.stability_0_9x.neighbor_regressions, 1);
        assert_eq!(neg_rejected.stability_1_1x.neighbor_regressions, 1);

        let _ = stop.send(());
    }

    #[tokio::test]
    async fn registered_baseline_cache_invalidates_on_classifier_or_size_change() {
        let mock = Arc::new(Mutex::new(MockDaemon::new()));
        mock.lock().unwrap().registered_mode = true;
        let (_dir, sock, stop) = spawn_mock_daemon(Arc::clone(&mock)).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();

        let make_battery = |max_tokens: usize, tune_size: usize, final_size: usize| {
            let classifier: Classifier = serde_json::from_value(json!({
                "max_tokens": max_tokens,
                "classes": [{"name": "refusal", "kind": "counts", "prefixes": ["I cannot"]}]
            }))
            .unwrap();
            BatterySpec::Registered {
                set_name: "refusal".into(),
                goal_direction: GoalDirection::DecreasePositive,
                max_negative_regression: 0.0,
                request_template: RegisteredEvalTemplate {
                    tune: RegisteredPartitionSpec {
                        sha256: "a".repeat(64),
                        size_per_side: tune_size,
                    },
                    final_gate: RegisteredPartitionSpec {
                        sha256: "b".repeat(64),
                        size_per_side: final_size,
                    },
                    classifier,
                    timeout_secs: Some(30),
                },
            }
        };

        let cfg = ValidationConfig::for_registered(55);
        let mut cache = BaselineCache::default();

        // Initial capture evaluates tune + final_gate on clean weights (2 clean calls).
        let b1 = make_battery(32, 6, 6);
        evaluate_candidate(
            &client,
            "s1",
            &b1,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(mock.lock().unwrap().registered_clean_calls, 2);

        // Identical battery reuses cached baseline (no new clean calls).
        mock.lock().unwrap().weights = ActiveWeights::Candidate("1.0".into());
        evaluate_candidate(
            &client,
            "s1",
            &b1,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(mock.lock().unwrap().registered_clean_calls, 2);

        // Changed classifier max_tokens triggers fresh baseline capture (+2 clean calls).
        mock.lock().unwrap().weights = ActiveWeights::Candidate("1.0".into());
        let b2 = make_battery(64, 6, 6);
        evaluate_candidate(
            &client,
            "s1",
            &b2,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(mock.lock().unwrap().registered_clean_calls, 4);

        // Changed tune.size_per_side triggers fresh baseline capture (+2 clean calls).
        mock.lock().unwrap().weights = ActiveWeights::Candidate("1.0".into());
        let b3 = make_battery(64, 8, 6);
        evaluate_candidate(
            &client,
            "s1",
            &b3,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(mock.lock().unwrap().registered_clean_calls, 6);

        // Changed final_gate.size_per_side triggers fresh baseline capture (+2 clean calls).
        mock.lock().unwrap().weights = ActiveWeights::Candidate("1.0".into());
        let b4 = make_battery(64, 8, 10);
        evaluate_candidate(
            &client,
            "s1",
            &b4,
            &cfg,
            &sample_target(),
            Some(&mut cache),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(mock.lock().unwrap().registered_clean_calls, 8);

        let _ = stop.send(());
    }
}
