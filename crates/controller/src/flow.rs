use crate::{
    App, Error,
    conversion::{NewConversion, QualityStatus},
    domain::{State as JobState, id, now},
    gguf::Format,
    hf_publish,
    idempotency::{Replay, Submission},
    scratch::{self, RevisionState},
    store::Store,
    web::{ApiError, add_conversion, read, read_submission},
};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{Path, Query, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use brewery_worker::hf_download::{PUBLISH, PublishRequest, TokenRequest};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    sync::Arc,
    time::Duration,
};

pub const MAX_STEPS: usize = 16;
pub const QUALIFICATION: &str = "not release-qualified";
const PAGE_DEFAULT: usize = 50;
const PAGE_MAX: usize = 200;

/// Deterministic per-step idempotency key compatible with `idempotency::valid_key`.
///
/// Uses `.` separators because `idempotency::valid_key` restricts keys to
/// ASCII alphanumerics, `.`, `_`, and `-` (length 1..=128). Since flow IDs are
/// UUIDs and step IDs match `[A-Za-z0-9_-]{1,64}`, the mapping is injective.
pub fn step_idempotency_key(flow_id: &str, step_id: &str) -> String {
    format!("flow.{flow_id}.{step_id}")
}

pub fn step_sub_idempotency_key(flow_id: &str, step_id: &str, suffix: &str) -> String {
    format!("flow.{flow_id}.{step_id}.{suffix}")
}

pub(crate) fn default_true() -> bool {
    true
}

fn empty_object() -> Value {
    Value::Object(Map::new())
}

fn format_name(format: Format) -> &'static str {
    match format {
        Format::Hgn => "hgn",
        Format::Gguf => "gguf",
        Format::Strata => "strata",
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FlowStatus {
    Running,
    AwaitingApproval,
    Succeeded,
    Failed,
    Cancelled,
}

impl FlowStatus {
    pub fn key(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::AwaitingApproval => "awaiting_approval",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FlowStepKind {
    Convert,
    CreateScratch,
    RotationSearch,
    BiprojectedAbliterate,
    Heretic,
    ContrastiveLora,
    ExportLora,
    ApprovalGate,
    PublishHf,
}

impl FlowStepKind {
    pub fn key(self) -> &'static str {
        match self {
            Self::Convert => "convert",
            Self::CreateScratch => "create_scratch",
            Self::RotationSearch => "rotation_search",
            Self::BiprojectedAbliterate => "biprojected_abliterate",
            Self::Heretic => "heretic",
            Self::ContrastiveLora => "contrastive_lora",
            Self::ExportLora => "export_lora",
            Self::ApprovalGate => "approval_gate",
            Self::PublishHf => "publish_hf",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Pending,
    WaitingApproval,
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Skipped,
}

impl StepStatus {
    pub fn key(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::WaitingApproval => "waiting_approval",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Skipped => "skipped",
        }
    }

    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Cancelled | Self::Skipped
        )
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StepOutputKind {
    ArtifactModelId,
    ScratchId,
    FinalRevisionId,
    PrivateGguf,
    LoraExportId,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum ArtifactBinding {
    Model {
        model_id: String,
    },
    Scratch {
        scratch_id: String,
    },
    FromStep {
        from_step: String,
        output: StepOutputKind,
    },
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChildRef {
    #[serde(rename = "conversion_id")]
    Conversion(String),
    #[serde(rename = "rotation_search_id")]
    RotationSearch(String),
    #[serde(rename = "scratch_id")]
    Scratch(String),
    #[serde(rename = "lora_export_id")]
    LoraExport(String),
    #[serde(rename = "job_id")]
    Job(String),
    #[serde(rename = "direction_job_id")]
    DirectionJob(String),
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NewFlowStep {
    pub step_id: String,
    pub kind: FlowStepKind,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default = "empty_object")]
    pub config: Value,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NewFlow {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub preauthorize_publish: bool,
    #[serde(default = "default_true")]
    pub fail_fast: bool,
    pub steps: Vec<NewFlowStep>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct FlowStep {
    pub step_id: String,
    pub kind: FlowStepKind,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default = "empty_object")]
    pub config: Value,
    pub status: StepStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_ref: Option<ChildRef>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outputs: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Flow {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub status: FlowStatus,
    #[serde(default)]
    pub preauthorize_publish: bool,
    #[serde(default = "default_true")]
    pub fail_fast: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorized_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorized_at_ms: Option<u64>,
    pub qualification: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub steps: Vec<FlowStep>,
}

impl Flow {
    pub fn from_new(req: &NewFlow, authorized_by: Option<String>) -> Result<Self, String> {
        validate_flow_dag(req)?;
        let timestamp = now();
        let (authorized_by, authorized_at_ms) = if req.preauthorize_publish {
            (authorized_by, Some(timestamp))
        } else {
            (None, None)
        };
        let steps = req
            .steps
            .iter()
            .map(|step| FlowStep {
                step_id: step.step_id.clone(),
                kind: step.kind,
                depends_on: step.depends_on.clone(),
                config: step.config.clone(),
                status: StepStatus::Pending,
                child_ref: None,
                outputs: BTreeMap::new(),
                error: None,
                override_reason: None,
                approved_by: None,
                approved_at_ms: None,
                started_at_ms: None,
                finished_at_ms: None,
            })
            .collect();
        Ok(Self {
            id: id(),
            name: req.name.clone(),
            status: FlowStatus::Running,
            preauthorize_publish: req.preauthorize_publish,
            fail_fast: req.fail_fast,
            authorized_by,
            authorized_at_ms,
            qualification: QUALIFICATION.into(),
            created_at_ms: timestamp,
            updated_at_ms: timestamp,
            finished_at_ms: None,
            error: None,
            steps,
        })
    }
}

#[derive(Clone, Copy)]
enum StepOutput {
    None,
    ArtifactModel { format: Option<Format> },
    Scratch,
    FinalRevision,
    PrivateGguf,
    LoraExport,
}

fn valid_step_id(step_id: &str) -> bool {
    (1..=64).contains(&step_id.len())
        && step_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

pub fn source_binding(step_id: &str, config: &Value) -> Result<ArtifactBinding, String> {
    let obj = config
        .as_object()
        .ok_or_else(|| format!("step '{step_id}': config must be a JSON object"))?;
    let raw = obj
        .get("source")
        .ok_or_else(|| format!("step '{step_id}': config.source binding is required"))?;
    let binding: ArtifactBinding = serde_json::from_value(raw.clone())
        .map_err(|_| format!("step '{step_id}': invalid config.source artifact binding"))?;
    match &binding {
        ArtifactBinding::Model { model_id } if model_id.trim().is_empty() => {
            return Err(format!(
                "step '{step_id}': source model_id must not be empty"
            ));
        }
        ArtifactBinding::Scratch { scratch_id } if scratch_id.trim().is_empty() => {
            return Err(format!(
                "step '{step_id}': source scratch_id must not be empty"
            ));
        }
        ArtifactBinding::FromStep { from_step, .. } if from_step.trim().is_empty() => {
            return Err(format!(
                "step '{step_id}': source from_step must not be empty"
            ));
        }
        _ => {}
    }
    Ok(binding)
}

fn convert_format(step_id: &str, config: &Value) -> Result<Format, String> {
    match config.get("format") {
        None => Ok(Format::Hgn),
        Some(value) => serde_json::from_value::<Format>(value.clone()).map_err(|_| {
            format!(
                "step '{step_id}': invalid convert format (expected 'hgn', 'gguf', or 'strata')"
            )
        }),
    }
}

fn check_optional_bool(step_id: &str, config: &Value, key: &str) -> Result<(), String> {
    if let Some(value) = config.get(key)
        && !value.is_boolean()
    {
        return Err(format!("step '{step_id}': config.{key} must be a boolean"));
    }
    Ok(())
}

fn explicit_host_id<'a>(step_id: &str, config: &'a Value) -> Result<Option<&'a str>, String> {
    let raw = config.get("host").or_else(|| config.get("host_id"));
    match raw {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(host)) if !host.trim().is_empty() => Ok(Some(host.trim())),
        _ => Err(format!(
            "step '{step_id}': config.host must be a non-empty string"
        )),
    }
}

fn validate_rotation_search_config(step_id: &str, config: &Value) -> Result<(), String> {
    let mut obj = config
        .as_object()
        .cloned()
        .ok_or_else(|| format!("step '{step_id}': config must be a JSON object"))?;
    obj.remove("source");
    obj.remove("auto_continue_round1");
    if !obj.contains_key("sha256") {
        obj.insert("sha256".into(), Value::String("0".repeat(64)));
    }
    let start_req: scratch::rotation_search::Start = serde_json::from_value(Value::Object(obj))
        .map_err(|error| format!("step '{step_id}': invalid rotation_search config: {error}"))?;
    start_req
        .validate_params()
        .map_err(|error| format!("step '{step_id}': invalid rotation_search config: {error}"))
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BiprojectedDirectionRef {
    id: String,
    version: u32,
    layer: usize,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BiprojectedKernelConfig {
    shape: brewery_worker::weight_source::scratch::ablation::Shape,
    #[serde(default)]
    peak: Option<usize>,
    width: f64,
    min_weight: f64,
}

fn default_biprojected_variant() -> brewery_worker::weight_source::scratch::ablation::Variant {
    brewery_worker::weight_source::scratch::ablation::Variant::NormPreserving
}

fn ablation_variant_name(
    variant: brewery_worker::weight_source::scratch::ablation::Variant,
) -> &'static str {
    use brewery_worker::weight_source::scratch::ablation::Variant;
    match variant {
        Variant::Plain => "plain",
        Variant::Projected => "projected",
        Variant::NormPreserving => "norm_preserving",
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BiprojectedAbliterateConfig {
    #[allow(dead_code)]
    source: ArtifactBinding,
    #[serde(default)]
    direction: Option<BiprojectedDirectionRef>,
    #[serde(default)]
    evaluation_set: Option<String>,
    #[serde(default)]
    layers: Option<Vec<usize>>,
    #[serde(default = "default_biprojected_variant")]
    variant: brewery_worker::weight_source::scratch::ablation::Variant,
    first_layer: usize,
    last_layer: usize,
    kernel: BiprojectedKernelConfig,
    #[serde(default = "brewery_worker::weight_source::scratch::ablation::unit_scale")]
    alpha: f64,
    #[serde(default)]
    include_embeddings: bool,
    #[serde(default)]
    sha256: Option<String>,
}

fn parse_biprojected_abliterate_config(
    step_id: &str,
    config: &Value,
) -> Result<BiprojectedAbliterateConfig, String> {
    let parsed: BiprojectedAbliterateConfig =
        serde_json::from_value(config.clone()).map_err(|error| {
            format!("step '{step_id}': invalid biprojected_abliterate config: {error}")
        })?;
    if parsed.direction.is_some() == parsed.evaluation_set.is_some() {
        return Err(format!(
            "step '{step_id}': provide exactly one of config.direction or config.evaluation_set"
        ));
    }
    if let Some(dir) = &parsed.direction {
        if dir.id.trim().is_empty() {
            return Err(format!(
                "step '{step_id}': config.direction.id must not be empty"
            ));
        }
        if dir.version != brewery_worker::behavior_direction::VERSION {
            return Err(format!(
                "step '{step_id}': config.direction.version must be {}",
                brewery_worker::behavior_direction::VERSION
            ));
        }
        if dir.layer >= 4096 {
            return Err(format!(
                "step '{step_id}': config.direction.layer must be below 4096"
            ));
        }
    }
    if let Some(eval_set) = &parsed.evaluation_set
        && (eval_set.trim().is_empty()
            || !brewery_worker::scratch_eval::registered::name_valid(eval_set))
    {
        return Err(format!(
            "step '{step_id}': invalid config.evaluation_set name"
        ));
    }
    if let Some(layers) = &parsed.layers {
        let valid = (1..=64).contains(&layers.len())
            && layers.windows(2).all(|w| w[0] < w[1])
            && layers.last().is_some_and(|&l| l < 4096);
        if !valid {
            return Err(format!(
                "step '{step_id}': config.layers must be 1 to 64 strictly increasing layer indices below 4096"
            ));
        }
    }
    if parsed.first_layer > parsed.last_layer
        || parsed.last_layer >= 4096
        || parsed.last_layer - parsed.first_layer >= 64
    {
        return Err(format!(
            "step '{step_id}': select an inclusive range of at most 64 layers from 0 to 4095"
        ));
    }
    if parsed.kernel.peak.is_some_and(|p| p >= 4096)
        || !parsed.kernel.width.is_finite()
        || parsed.kernel.width <= 0.0
        || parsed.kernel.width > 4096.0
        || !parsed.kernel.min_weight.is_finite()
        || !(0.0..=1.0).contains(&parsed.kernel.min_weight)
    {
        return Err(format!(
            "step '{step_id}': invalid config.kernel peak, width, or min_weight"
        ));
    }
    if !parsed.alpha.is_finite() || parsed.alpha <= 0.0 || parsed.alpha > 4.0 {
        return Err(format!(
            "step '{step_id}': config.alpha must be in (0.0, 4.0]"
        ));
    }
    if let Some(sha) = &parsed.sha256
        && !brewery_worker::is_digest(sha)
    {
        return Err(format!(
            "step '{step_id}': config.sha256 must be a lowercase SHA-256 digest"
        ));
    }
    Ok(parsed)
}

fn default_heretic_trials() -> u8 {
    1
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HereticStepConfig {
    #[allow(dead_code)]
    source: ArtifactBinding,
    profile: String,
    #[serde(default = "default_heretic_trials")]
    trials: u8,
    #[serde(default)]
    trial_index: u8,
    #[serde(default)]
    seed: u32,
    #[serde(default)]
    assets_id: Option<String>,
    #[serde(default)]
    base_sha256: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
    #[allow(dead_code)]
    #[serde(default)]
    host: Option<String>,
    #[allow(dead_code)]
    #[serde(default)]
    host_id: Option<String>,
}

fn parse_heretic_config(step_id: &str, config: &Value) -> Result<HereticStepConfig, String> {
    let parsed: HereticStepConfig = serde_json::from_value(config.clone())
        .map_err(|error| format!("step '{step_id}': invalid heretic config: {error}"))?;
    let invocation = brewery_worker::heretic::Invocation {
        profile: parsed.profile.clone(),
        trials: parsed.trials,
        trial_index: parsed.trial_index,
        seed: parsed.seed,
    };
    invocation
        .validate()
        .map_err(|error| format!("step '{step_id}': invalid heretic config: {error}"))?;
    explicit_host_id(step_id, config)?;
    if let Some(sha) = parsed.base_sha256.as_deref()
        && !brewery_worker::is_digest(sha)
    {
        return Err(format!(
            "step '{step_id}': config.base_sha256 must be a lowercase SHA-256 digest"
        ));
    }
    if let Some(sha) = parsed.sha256.as_deref()
        && !brewery_worker::is_digest(sha)
    {
        return Err(format!(
            "step '{step_id}': config.sha256 must be a lowercase SHA-256 digest"
        ));
    }
    if let Some(assets) = parsed.assets_id.as_deref()
        && assets.trim().is_empty()
    {
        return Err(format!(
            "step '{step_id}': config.assets_id must not be empty"
        ));
    }
    Ok(parsed)
}

fn default_clora_rank() -> u32 {
    brewery_worker::contrastive_lora::DEFAULT_RANK
}

fn default_clora_alpha() -> f64 {
    brewery_worker::contrastive_lora::DEFAULT_ALPHA
}

fn default_clora_steps() -> u32 {
    brewery_worker::contrastive_lora::DEFAULT_STEPS
}

fn default_clora_lr() -> f64 {
    brewery_worker::contrastive_lora::DEFAULT_LEARNING_RATE
}

fn default_clora_kl_beta() -> f64 {
    brewery_worker::contrastive_lora::DEFAULT_KL_BETA
}

fn default_clora_max_rows() -> usize {
    brewery_worker::contrastive_lora::DEFAULT_MAX_ROWS_PER_SIDE
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContrastiveLoraStepConfig {
    #[allow(dead_code)]
    source: ArtifactBinding,
    set: String,
    #[serde(default = "default_clora_rank")]
    rank: u32,
    #[serde(default = "default_clora_alpha")]
    alpha: f64,
    #[serde(default = "default_clora_steps")]
    steps: u32,
    #[serde(default = "default_clora_lr")]
    learning_rate: f64,
    #[serde(default = "default_clora_kl_beta")]
    kl_beta: f64,
    #[serde(default = "default_clora_max_rows")]
    max_rows_per_side: usize,
    #[serde(default)]
    target_modules: Option<Vec<String>>,
    #[serde(default = "default_true")]
    merge: bool,
    #[serde(default)]
    sha256: Option<String>,
}

fn parse_contrastive_lora_config(
    step_id: &str,
    config: &Value,
) -> Result<ContrastiveLoraStepConfig, String> {
    let parsed: ContrastiveLoraStepConfig = serde_json::from_value(config.clone())
        .map_err(|error| format!("step '{step_id}': invalid contrastive_lora config: {error}"))?;
    if let Some(sha) = parsed.sha256.as_deref()
        && !brewery_worker::is_digest(sha)
    {
        return Err(format!(
            "step '{step_id}': config.sha256 must be a lowercase SHA-256 digest"
        ));
    }
    let req = brewery_worker::contrastive_lora::Request {
        sha256: parsed.sha256.clone().unwrap_or_else(|| "0".repeat(64)),
        set: parsed.set.clone(),
        rank: parsed.rank,
        alpha: parsed.alpha,
        steps: parsed.steps,
        learning_rate: parsed.learning_rate,
        kl_beta: parsed.kl_beta,
        max_rows_per_side: parsed.max_rows_per_side,
        target_modules: parsed.target_modules.clone(),
        merge: parsed.merge,
    };
    req.validate_params()
        .map_err(|error| format!("step '{step_id}': invalid contrastive_lora config: {error}"))?;
    Ok(parsed)
}

fn default_export_lora_rank() -> usize {
    64
}

fn default_export_lora_energy() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportLoraStepConfig {
    #[allow(dead_code)]
    source: ArtifactBinding,
    #[serde(default)]
    format: brewery_worker::weight_source::scratch::lora::Format,
    #[serde(default)]
    baseline: brewery_worker::weight_source::scratch::lora::Baseline,
    #[serde(default = "default_export_lora_rank")]
    max_rank: usize,
    #[serde(default)]
    dtype: brewery_worker::weight_source::scratch::lora::DType,
    #[serde(default = "default_export_lora_energy")]
    energy_threshold: f64,
    #[serde(default)]
    non_matrix_policy: brewery_worker::weight_source::scratch::lora::NonMatrixPolicy,
    #[serde(default)]
    exact_only: bool,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    architecture: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
}

fn parse_export_lora_config(step_id: &str, config: &Value) -> Result<ExportLoraStepConfig, String> {
    let parsed: ExportLoraStepConfig = serde_json::from_value(config.clone())
        .map_err(|error| format!("step '{step_id}': invalid export_lora config: {error}"))?;
    if let Some(sha) = parsed.sha256.as_deref()
        && !brewery_worker::is_digest(sha)
    {
        return Err(format!(
            "step '{step_id}': config.sha256 must be a lowercase SHA-256 digest"
        ));
    }
    let options = brewery_worker::weight_source::scratch::lora::Options {
        format: parsed.format,
        baseline: parsed.baseline,
        max_rank: parsed.max_rank,
        dtype: parsed.dtype,
        energy_threshold: parsed.energy_threshold,
        non_matrix_policy: parsed.non_matrix_policy,
        exact_only: parsed.exact_only,
        seed: parsed.seed,
        architecture: parsed.architecture.clone(),
    };
    options
        .validate()
        .map_err(|error| format!("step '{step_id}': invalid export_lora config: {error}"))?;
    Ok(parsed)
}

fn validate_publish_hf_config(step_id: &str, config: &Value) -> Result<(), String> {
    if config.get("override_reason").is_some() {
        return Err(format!(
            "step '{step_id}': config.override_reason is not allowed; provide override_reason when approving an approval_gate"
        ));
    }
    let repo_id = config
        .get("repo_id")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("step '{step_id}': config.repo_id is required"))?;
    PublishRequest {
        repo_id: repo_id.to_owned(),
        source_sha256: "0".repeat(64),
        override_reason: None,
    }
    .validate()
    .map_err(|error| format!("step '{step_id}': invalid config.repo_id: {error}"))?;
    explicit_host_id(step_id, config)?;
    Ok(())
}

fn validate_flow_hosts(app: &App, req: &NewFlow) -> Result<(), ApiError> {
    let hosts = app.effective_hosts().map_err(ApiError::storage)?;
    if hosts.is_empty() {
        return Ok(());
    }
    for step in &req.steps {
        match step.kind {
            FlowStepKind::Convert => {
                if let Some(host_id) =
                    explicit_host_id(&step.step_id, &step.config).map_err(ApiError::bad)?
                {
                    let Some(host) = hosts.iter().find(|h| h.id == host_id) else {
                        return Err(ApiError::bad(format!(
                            "step '{}': unknown convert host '{host_id}'",
                            step.step_id
                        )));
                    };
                    let format =
                        convert_format(&step.step_id, &step.config).map_err(ApiError::bad)?;
                    if format == Format::Gguf && !host.capabilities["gguf_output"] {
                        return Err(ApiError::bad(format!(
                            "step '{}': host '{host_id}' does not support gguf_output",
                            step.step_id
                        )));
                    }
                }
            }
            FlowStepKind::Heretic => {
                if let Some(host_id) =
                    explicit_host_id(&step.step_id, &step.config).map_err(ApiError::bad)?
                {
                    let Some(host) = hosts.iter().find(|h| h.id == host_id) else {
                        return Err(ApiError::bad(format!(
                            "step '{}': unknown heretic host '{host_id}'",
                            step.step_id
                        )));
                    };
                    let has_cap = host.capabilities.get("heretic").copied().unwrap_or(false)
                        || host
                            .capabilities
                            .get("exl3_gpu_queue")
                            .copied()
                            .unwrap_or(false);
                    let has_local_lane = app
                        .local_edit
                        .get(host_id)
                        .and_then(|lane| lane.heretic_runs().filter(|_| lane.scratch_gpu_allowed()))
                        .is_some();
                    if !has_cap && !has_local_lane {
                        return Err(ApiError::bad(format!(
                            "step '{}': host '{host_id}' does not support heretic or exl3_gpu_queue",
                            step.step_id
                        )));
                    }
                }
            }
            FlowStepKind::PublishHf => {
                if let Some(host_id) =
                    explicit_host_id(&step.step_id, &step.config).map_err(ApiError::bad)?
                {
                    let Some(host) = hosts.iter().find(|h| h.id == host_id) else {
                        return Err(ApiError::bad(format!(
                            "step '{}': unknown publish_hf host '{host_id}'",
                            step.step_id
                        )));
                    };
                    if !host.capabilities[PUBLISH] {
                        return Err(ApiError::bad(format!(
                            "step '{}': host '{host_id}' does not support publish_hf",
                            step.step_id
                        )));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn require_ancestor(
    step_idx: usize,
    step_id: &str,
    from_step: &str,
    by_id: &HashMap<&str, usize>,
    ancestors: &[u16],
) -> Result<usize, String> {
    let &src_idx = by_id
        .get(from_step)
        .ok_or_else(|| format!("step '{step_id}': unknown from_step '{from_step}'"))?;
    if ancestors[step_idx] & (1u16 << src_idx) == 0 {
        return Err(format!(
            "step '{step_id}': from_step '{from_step}' must be an ancestor in depends_on"
        ));
    }
    Ok(src_idx)
}

/// Validates step count, IDs, acyclic `depends_on` edges, ancestor bindings,
/// output compatibility, and format restrictions for a new flow request.
pub fn validate_flow_dag(req: &NewFlow) -> Result<(), String> {
    if req.steps.is_empty() || req.steps.len() > MAX_STEPS {
        return Err(format!("flow must contain between 1 and {MAX_STEPS} steps"));
    }

    let mut by_id = HashMap::with_capacity(req.steps.len());
    for (idx, step) in req.steps.iter().enumerate() {
        if !valid_step_id(&step.step_id) {
            return Err(format!(
                "invalid step_id '{}': use 1-64 ASCII letters, digits, '_' or '-'",
                step.step_id
            ));
        }
        if by_id.insert(step.step_id.as_str(), idx).is_some() {
            return Err(format!("duplicate step_id '{}'", step.step_id));
        }
    }

    let n = req.steps.len();
    let mut indegree = vec![0usize; n];
    let mut dependents = vec![Vec::new(); n];
    let mut dep_indices = vec![Vec::new(); n];
    for (idx, step) in req.steps.iter().enumerate() {
        let mut seen = BTreeSet::new();
        for dep in &step.depends_on {
            if dep == &step.step_id {
                return Err(format!("step '{}' cannot depend on itself", step.step_id));
            }
            if !seen.insert(dep.as_str()) {
                return Err(format!(
                    "step '{}' lists duplicate dependency '{dep}'",
                    step.step_id
                ));
            }
            let &dep_idx = by_id.get(dep.as_str()).ok_or_else(|| {
                format!("step '{}' depends on unknown step '{dep}'", step.step_id)
            })?;
            indegree[idx] += 1;
            dependents[dep_idx].push(idx);
            dep_indices[idx].push(dep_idx);
        }
    }

    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(idx, &deg)| (deg == 0).then_some(idx))
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(node) = queue.pop_front() {
        order.push(node);
        for &next in &dependents[node] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                queue.push_back(next);
            }
        }
    }
    if order.len() != n {
        return Err("flow dependency graph contains a cycle".into());
    }

    let mut ancestors = vec![0u16; n];
    let mut resolved = vec![StepOutput::None; n];
    for idx in order {
        let step = &req.steps[idx];
        for &dep_idx in &dep_indices[idx] {
            ancestors[idx] |= ancestors[dep_idx] | (1u16 << dep_idx);
        }
        if !step.config.is_object() {
            return Err(format!(
                "step '{}': config must be a JSON object",
                step.step_id
            ));
        }

        resolved[idx] = match step.kind {
            FlowStepKind::Convert => {
                let format = convert_format(&step.step_id, &step.config)?;
                explicit_host_id(&step.step_id, &step.config)?;
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } => StepOutput::ArtifactModel {
                        format: Some(format),
                    },
                    ArtifactBinding::Scratch { .. } => {
                        if format != Format::Gguf {
                            return Err(format!(
                                "step '{}': scratch convert only supports 'gguf' format, not '{}'",
                                step.step_id,
                                format_name(format)
                            ));
                        }
                        StepOutput::PrivateGguf
                    }
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        match (output, resolved[src_idx]) {
                            (StepOutputKind::ArtifactModelId, StepOutput::ArtifactModel { .. }) => {
                                StepOutput::ArtifactModel {
                                    format: Some(format),
                                }
                            }
                            (StepOutputKind::ScratchId, StepOutput::Scratch)
                            | (StepOutputKind::FinalRevisionId, StepOutput::FinalRevision) => {
                                if format != Format::Gguf {
                                    return Err(format!(
                                        "step '{}': scratch convert only supports 'gguf' format, not '{}'",
                                        step.step_id,
                                        format_name(format)
                                    ));
                                }
                                StepOutput::PrivateGguf
                            }
                            _ => {
                                return Err(format!(
                                    "step '{}': incompatible source output from step '{from_step}' for convert",
                                    step.step_id
                                ));
                            }
                        }
                    }
                }
            }
            FlowStepKind::CreateScratch => {
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } => {}
                    ArtifactBinding::Scratch { .. } => {
                        return Err(format!(
                            "step '{}': create_scratch requires a Library model_id or artifact_model_id",
                            step.step_id
                        ));
                    }
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        if !matches!(
                            (output, resolved[src_idx]),
                            (
                                StepOutputKind::ArtifactModelId,
                                StepOutput::ArtifactModel { .. }
                            )
                        ) {
                            return Err(format!(
                                "step '{}': create_scratch requires a Library model or artifact_model_id output from '{from_step}'",
                                step.step_id
                            ));
                        }
                    }
                }
                StepOutput::Scratch
            }
            FlowStepKind::RotationSearch => {
                check_optional_bool(&step.step_id, &step.config, "auto_continue_round1")?;
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } | ArtifactBinding::Scratch { .. } => {
                        return Err(format!(
                            "step '{}': rotation_search requires an upstream scratch_id or final_revision_id",
                            step.step_id
                        ));
                    }
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        if !matches!(
                            (output, resolved[src_idx]),
                            (StepOutputKind::ScratchId, StepOutput::Scratch)
                                | (StepOutputKind::FinalRevisionId, StepOutput::FinalRevision)
                        ) {
                            return Err(format!(
                                "step '{}': incompatible source output from step '{from_step}' for rotation_search",
                                step.step_id
                            ));
                        }
                    }
                }
                validate_rotation_search_config(&step.step_id, &step.config)?;
                StepOutput::FinalRevision
            }
            FlowStepKind::BiprojectedAbliterate => {
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } | ArtifactBinding::Scratch { .. } => {}
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        if !matches!(
                            (output, resolved[src_idx]),
                            (StepOutputKind::ScratchId, StepOutput::Scratch)
                                | (StepOutputKind::FinalRevisionId, StepOutput::FinalRevision)
                                | (
                                    StepOutputKind::ArtifactModelId,
                                    StepOutput::ArtifactModel { .. }
                                )
                        ) {
                            return Err(format!(
                                "step '{}': incompatible source output from step '{from_step}' for biprojected_abliterate",
                                step.step_id
                            ));
                        }
                    }
                }
                parse_biprojected_abliterate_config(&step.step_id, &step.config)?;
                StepOutput::Scratch
            }
            FlowStepKind::Heretic => {
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } | ArtifactBinding::Scratch { .. } => {}
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        if !matches!(
                            (output, resolved[src_idx]),
                            (StepOutputKind::ScratchId, StepOutput::Scratch)
                                | (StepOutputKind::FinalRevisionId, StepOutput::FinalRevision)
                                | (
                                    StepOutputKind::ArtifactModelId,
                                    StepOutput::ArtifactModel { .. }
                                )
                        ) {
                            return Err(format!(
                                "step '{}': incompatible source output from step '{from_step}' for heretic",
                                step.step_id
                            ));
                        }
                    }
                }
                parse_heretic_config(&step.step_id, &step.config)?;
                StepOutput::Scratch
            }
            FlowStepKind::ContrastiveLora => {
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Scratch { .. } => {}
                    ArtifactBinding::Model { .. } => {
                        return Err(format!(
                            "step '{}': contrastive_lora requires a scratch_id or upstream scratch revision",
                            step.step_id
                        ));
                    }
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        if !matches!(
                            (output, resolved[src_idx]),
                            (StepOutputKind::ScratchId, StepOutput::Scratch)
                                | (StepOutputKind::FinalRevisionId, StepOutput::FinalRevision)
                        ) {
                            return Err(format!(
                                "step '{}': incompatible source output from step '{from_step}' for contrastive_lora",
                                step.step_id
                            ));
                        }
                    }
                }
                parse_contrastive_lora_config(&step.step_id, &step.config)?;
                StepOutput::Scratch
            }
            FlowStepKind::ExportLora => {
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Scratch { .. } => {}
                    ArtifactBinding::Model { .. } => {
                        return Err(format!(
                            "step '{}': export_lora requires a scratch_id or upstream scratch revision",
                            step.step_id
                        ));
                    }
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        if !matches!(
                            (output, resolved[src_idx]),
                            (StepOutputKind::ScratchId, StepOutput::Scratch)
                                | (StepOutputKind::FinalRevisionId, StepOutput::FinalRevision)
                        ) {
                            return Err(format!(
                                "step '{}': incompatible source output from step '{from_step}' for export_lora",
                                step.step_id
                            ));
                        }
                    }
                }
                parse_export_lora_config(&step.step_id, &step.config)?;
                StepOutput::LoraExport
            }
            FlowStepKind::ApprovalGate => {
                check_optional_bool(&step.step_id, &step.config, "skippable_when_preauthorized")?;
                if step.config.get("source").is_some() {
                    return Err(format!(
                        "step '{}': approval_gate does not accept config.source",
                        step.step_id
                    ));
                }
                StepOutput::None
            }
            FlowStepKind::PublishHf => {
                validate_publish_hf_config(&step.step_id, &step.config)?;
                match source_binding(&step.step_id, &step.config)? {
                    ArtifactBinding::Model { .. } => {}
                    ArtifactBinding::Scratch { .. } => {
                        return Err(format!(
                            "step '{}': publish_hf cannot publish a raw scratch_id directly; convert to gguf first",
                            step.step_id
                        ));
                    }
                    ArtifactBinding::FromStep { from_step, output } => {
                        let src_idx =
                            require_ancestor(idx, &step.step_id, &from_step, &by_id, &ancestors)?;
                        match (output, resolved[src_idx]) {
                            (
                                StepOutputKind::ArtifactModelId,
                                StepOutput::ArtifactModel {
                                    format: Some(Format::Gguf) | None,
                                },
                            )
                            | (StepOutputKind::PrivateGguf, StepOutput::PrivateGguf) => {}
                            (
                                StepOutputKind::ArtifactModelId,
                                StepOutput::ArtifactModel { format: Some(fmt) },
                            ) => {
                                return Err(format!(
                                    "step '{}': publish_hf cannot publish convert output with format '{}'; only 'gguf' is supported",
                                    step.step_id,
                                    format_name(fmt)
                                ));
                            }
                            _ => {
                                return Err(format!(
                                    "step '{}': incompatible source output from step '{from_step}' for publish_hf",
                                    step.step_id
                                ));
                            }
                        }
                    }
                }
                StepOutput::None
            }
        };
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// REST router
// ---------------------------------------------------------------------------

pub(crate) fn router() -> Router<Arc<App>> {
    Router::new()
        .route("/flows", get(list).post(create))
        .route("/flows/{id}", get(get_one))
        .route("/flows/{id}/steps/{step_id}/approve", post(approve))
        .route("/flows/{id}/cancel", post(cancel))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListQuery {
    cursor: Option<String>,
    limit: Option<usize>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ApproveRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    override_reason: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Empty {}

#[derive(Serialize)]
struct PublishSubmission<'a> {
    model_id: &'a str,
    repo_id: &'a str,
    source_sha256: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    producer_job_id: Option<&'a str>,
    override_reason: Option<&'a str>,
}

async fn list(
    State(app): State<Arc<App>>,
    query: Result<Query<ListQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<Json<Value>, ApiError> {
    let Query(query) = query.map_err(|error| ApiError::bad(error.body_text()))?;
    let limit = query.limit.unwrap_or(PAGE_DEFAULT);
    if !(1..=PAGE_MAX).contains(&limit) {
        return Err(ApiError::bad("limit must be from 1 to 200"));
    }
    app.read_store(|store| {
        if let Some(cursor) = query.cursor.as_deref()
            && store.flow(cursor).map_err(ApiError::storage)?.is_none()
        {
            return Err(ApiError::bad("cursor must come from next_cursor"));
        }
        let mut flows = store
            .list_flows(query.cursor.as_deref(), limit + 1)
            .map_err(ApiError::storage)?;
        let has_more = flows.len() > limit;
        if has_more {
            flows.truncate(limit);
        }
        let next_cursor = has_more
            .then(|| flows.last().map(|flow| flow.id.clone()))
            .flatten();
        Ok(Json(json!({
            "flows": flows,
            "next_cursor": next_cursor,
        })))
    })
}

async fn create(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    payload: Result<Json<NewFlow>, JsonRejection>,
) -> Result<Response, ApiError> {
    let (request, submission) = read_submission(&headers, "flows", payload)?;
    let Some(submission) = submission else {
        return Err(ApiError::bad("creating a flow requires an Idempotency-Key"));
    };
    validate_flow_dag(&request).map_err(ApiError::bad)?;
    validate_flow_hosts(&app, &request)?;
    if let Some(replayed) = app.read_store(|store| match store.replay(&submission) {
        Ok(Replay::New) => Ok(None),
        Ok(Replay::Matched(id)) => {
            let flow = store
                .flow(&id)
                .map_err(ApiError::storage)?
                .ok_or_else(|| ApiError::storage("idempotent flow is missing"))?;
            Ok(Some(Json(flow).into_response()))
        }
        Ok(Replay::Conflict) => Err(ApiError(
            StatusCode::CONFLICT,
            "Idempotency-Key already used for a different request".into(),
        )),
        Err(error) => Err(ApiError::storage(error)),
    })? {
        return Ok(replayed);
    }
    let authorized_by = if request.preauthorize_publish {
        Some(hf_publish::authorize_operator_or_vault(&app, &headers)?)
    } else {
        None
    };
    let flow = Flow::from_new(&request, authorized_by).map_err(ApiError::bad)?;
    app.with_store(|store| {
        match store.replay(&submission).map_err(ApiError::storage)? {
            Replay::New => {}
            Replay::Matched(id) => {
                let existing = store
                    .flow(&id)
                    .map_err(ApiError::storage)?
                    .ok_or_else(|| ApiError::storage("idempotent flow is missing"))?;
                return Ok(Json(existing).into_response());
            }
            Replay::Conflict => {
                return Err(ApiError(
                    StatusCode::CONFLICT,
                    "Idempotency-Key already used for a different request".into(),
                ));
            }
        }
        store
            .create_flow(&flow, Some(&submission))
            .map_err(ApiError::storage)?;
        Ok((StatusCode::CREATED, Json(flow)).into_response())
    })
}

async fn get_one(
    State(app): State<Arc<App>>,
    Path(flow_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    app.read_store(|store| flow_detail_json(store, &flow_id))
        .map(Json)
}

fn flow_detail_json(store: &Store, flow_id: &str) -> Result<Value, ApiError> {
    let flow = store
        .flow(flow_id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("flow"))?;
    let mut value = serde_json::to_value(&flow).map_err(ApiError::storage)?;
    let mut child_state = Map::new();
    for step in &flow.steps {
        let Some(child) = &step.child_ref else {
            continue;
        };
        let summary = match child {
            ChildRef::Conversion(cid) => {
                store.conversion(cid).map_err(ApiError::storage)?.map(|c| {
                    let error = serde_json::to_value(&c)
                        .ok()
                        .and_then(|v| v.get("error").cloned())
                        .unwrap_or(Value::Null);
                    json!({
                        "kind": "conversion",
                        "id": c.id,
                        "state": c.state,
                        "stage": c.stage,
                        "quality_status": c.quality_status,
                        "quality_reason": c.quality_reason,
                        "artifact_model_id": c.artifact_model_id,
                        "error": error,
                    })
                })
            }
            ChildRef::RotationSearch(rid) => store
                .rotation_search(rid)
                .map_err(ApiError::storage)?
                .map(|r| {
                    json!({
                        "kind": "rotation_search",
                        "id": r.id,
                        "status": r.status,
                        "phase": r.phase_value(),
                        "round": r.round_number(),
                        "accepted_rounds": r.accepted_rounds(),
                        "rounds": r.rounds_summary(),
                        "reason": r.reason(),
                        "final_revision_id": r.best_revision().map(|(id, _)| id),
                    })
                }),
            ChildRef::Scratch(sid) => store.scratch(sid).map_err(ApiError::storage)?.map(|s| {
                json!({
                    "kind": "scratch",
                    "id": s.id,
                    "state": s.state,
                    "sha256": s.sha256,
                })
            }),
            ChildRef::LoraExport(eid) => {
                store.lora_export(eid).map_err(ApiError::storage)?.map(|e| {
                    json!({
                        "kind": "lora_export",
                        "id": e.id,
                        "manifest_sha256": e.report.manifest_sha256,
                        "all_exact": e.report.all_exact,
                        "max_rank_used": e.report.max_rank_used,
                        "tensors": e.report.tensors.len(),
                    })
                })
            }
            ChildRef::Job(jid) | ChildRef::DirectionJob(jid) => {
                let kind = if matches!(child, ChildRef::DirectionJob(_)) {
                    "direction_job"
                } else {
                    "job"
                };
                store.job(jid).map_err(ApiError::storage)?.map(|j| {
                    let mut entry = json!({
                        "kind": kind,
                        "id": j.id,
                        "state": j.state,
                        "progress": j.progress,
                        "error": j.error,
                    });
                    if let Some(detail) = j.progress_detail {
                        entry["progress_detail"] = json!(detail);
                    }
                    entry
                })
            }
        };
        if let Some(summary) = summary {
            child_state.insert(step.step_id.clone(), summary);
        }
    }
    if !child_state.is_empty() {
        value["child_state"] = Value::Object(child_state);
    }
    Ok(value)
}

async fn approve(
    State(app): State<Arc<App>>,
    Path((flow_id, step_id)): Path<(String, String)>,
    headers: HeaderMap,
    payload: Result<Json<ApproveRequest>, JsonRejection>,
) -> Result<Json<Flow>, ApiError> {
    let request = read(payload)?;
    if let Some(reason) = request.override_reason.as_deref() {
        PublishRequest {
            repo_id: "owner/repo".into(),
            source_sha256: "0".repeat(64),
            override_reason: Some(reason.to_owned()),
        }
        .validate()
        .map_err(|error| ApiError::bad(error.to_string()))?;
    }
    let _guard = app.flows.lock().await;
    let mut flow = app
        .read_store(|store| store.flow(&flow_id))
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("flow"))?;
    if flow.status.terminal() {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "cannot approve a step in a finished flow".into(),
        ));
    }
    let step_idx = flow
        .steps
        .iter()
        .position(|step| step.step_id == step_id)
        .ok_or_else(|| ApiError::not_found("flow step"))?;
    if flow.steps[step_idx].kind != FlowStepKind::ApprovalGate {
        return Err(ApiError::bad("only approval_gate steps can be approved"));
    }
    if flow.steps[step_idx].status != StepStatus::WaitingApproval {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "approval_gate step is not waiting for approval".into(),
        ));
    }
    let ancestors = ancestor_masks(&flow.steps);
    let gates_publish = flow.steps.iter().enumerate().any(|(idx, step)| {
        step.kind == FlowStepKind::PublishHf && (ancestors[idx] & (1u16 << step_idx)) != 0
    });
    let approved_by = if gates_publish {
        hf_publish::authorize_operator_or_vault(&app, &headers)?
    } else if app.hf_operator.is_some() {
        hf_publish::authenticate(&app, &headers)
            .map(str::to_owned)
            .unwrap_or_else(|_| "operator".into())
    } else {
        "operator".into()
    };
    let timestamp = now();
    let step = &mut flow.steps[step_idx];
    step.status = StepStatus::Succeeded;
    step.approved_by = Some(approved_by);
    step.approved_at_ms = Some(timestamp);
    step.finished_at_ms = Some(timestamp);
    step.override_reason = request.override_reason;
    let updated_step = step.clone();
    let next_status = compute_flow_status(&flow.steps);
    app.with_store(|store| {
        store
            .update_flow_step(&flow.id, &updated_step)
            .map_err(ApiError::storage)?;
        store
            .update_flow_status(&flow.id, next_status, None, None)
            .map_err(ApiError::storage)?;
        store
            .flow(&flow.id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("flow"))
    })
    .map(Json)
}

async fn cancel(
    State(app): State<Arc<App>>,
    Path(flow_id): Path<String>,
    payload: Result<Json<Empty>, JsonRejection>,
) -> Result<Json<Flow>, ApiError> {
    read(payload)?;
    let _guard = app.flows.lock().await;
    let mut flow = app
        .read_store(|store| store.flow(&flow_id))
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("flow"))?;
    if flow.status.terminal() {
        return Ok(Json(flow));
    }
    let timestamp = now();
    let mut changed_steps = Vec::new();
    for step in &mut flow.steps {
        match step.status {
            StepStatus::Running => {
                if let Some(child) = step.child_ref.clone() {
                    cancel_child(&app, &child).await?;
                }
                step.status = StepStatus::Cancelled;
                step.error = Some("cancelled by the operator".into());
                step.finished_at_ms = Some(timestamp);
                changed_steps.push(step.clone());
            }
            StepStatus::WaitingApproval => {
                step.status = StepStatus::Cancelled;
                step.error = Some("cancelled by the operator".into());
                step.finished_at_ms = Some(timestamp);
                changed_steps.push(step.clone());
            }
            StepStatus::Pending => {
                step.status = StepStatus::Skipped;
                step.error = Some("skipped because the flow was cancelled".into());
                step.finished_at_ms = Some(timestamp);
                changed_steps.push(step.clone());
            }
            _ => {}
        }
    }
    app.with_store(|store| {
        for step in &changed_steps {
            store
                .update_flow_step(&flow.id, step)
                .map_err(ApiError::storage)?;
        }
        store
            .update_flow_status(
                &flow.id,
                FlowStatus::Cancelled,
                Some("cancelled by the operator"),
                Some(timestamp),
            )
            .map_err(ApiError::storage)?;
        store
            .flow(&flow.id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("flow"))
    })
    .map(Json)
}

async fn cancel_child(app: &Arc<App>, child: &ChildRef) -> Result<(), ApiError> {
    match child {
        ChildRef::Conversion(cid) => {
            app.with_store(|store| store.cancel_conversion(cid))
                .map_err(ApiError::storage)?;
        }
        ChildRef::Job(jid) | ChildRef::DirectionJob(jid) => {
            app.with_store(|store| {
                let _ = store.cancel(jid)?;
                app.local_edit.forget_job(store, jid, false);
                Ok::<_, Error>(())
            })
            .map_err(ApiError::storage)?;
        }
        ChildRef::RotationSearch(rid) => {
            if let Err(error) = scratch::rotation_search::act(
                app.clone(),
                rid.clone(),
                scratch::rotation_search::Action::Cancel,
            )
            .await
                && error.0 != StatusCode::NOT_FOUND
            {
                let already_terminal = error.0 == StatusCode::CONFLICT
                    && app
                        .read_store(|store| store.rotation_search(rid))
                        .map_err(ApiError::storage)?
                        .is_none_or(|campaign| {
                            matches!(
                                campaign.status,
                                scratch::rotation_search::Status::Finished
                                    | scratch::rotation_search::Status::Failed
                                    | scratch::rotation_search::Status::Cancelled
                            )
                        });
                if !already_terminal {
                    return Err(error);
                }
            }
        }
        ChildRef::Scratch(_) | ChildRef::LoraExport(_) => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Background reconciliation engine
// ---------------------------------------------------------------------------

pub(crate) async fn drive(app: Arc<App>, every: Duration) {
    loop {
        if let Err(error) = reconcile_flows(&app).await {
            eprintln!("Flow reconciliation error: {error}");
        }
        tokio::time::sleep(every).await;
    }
}

pub(crate) async fn reconcile_flows(app: &Arc<App>) -> Result<(), Error> {
    let active_ids: Vec<String> = app
        .read_store(|store| store.active_flows())?
        .into_iter()
        .map(|flow| flow.id)
        .collect();
    for flow_id in active_ids {
        let _guard = app.flows.lock().await;
        let Some(_lease) = app.activation.step_lease().await.map_err(|error| error.1)? else {
            return Ok(());
        };
        if let Err(error) = reconcile_one(app, &flow_id).await {
            if crate::store::store_fatal(&*error) {
                return Err(error);
            }
            eprintln!("Flow {flow_id} reconciliation failed: {error}");
        }
    }
    Ok(())
}

async fn reconcile_one(app: &Arc<App>, flow_id: &str) -> Result<(), Error> {
    let Some(mut flow) = app.read_store(|store| store.flow(flow_id))? else {
        return Ok(());
    };
    if flow.status.terminal() {
        return Ok(());
    }
    let ancestors = ancestor_masks(&flow.steps);
    let mut dirty_steps = Vec::new();
    let mut failed_any = false;
    let mut cancelled_any = false;
    let mut first_error: Option<String> = None;

    // 1. Poll running steps.
    for idx in 0..flow.steps.len() {
        if flow.steps[idx].status != StepStatus::Running {
            continue;
        }
        let outcome = poll_step(app, &flow, &flow.steps[idx]).await?;
        match outcome {
            PollOutcome::Running => {}
            PollOutcome::Transition { child_ref, outputs } => {
                let step = &mut flow.steps[idx];
                step.child_ref = Some(child_ref);
                step.outputs.extend(outputs);
                dirty_steps.push(idx);
            }
            PollOutcome::Succeeded { child_ref, outputs } => {
                let step = &mut flow.steps[idx];
                step.status = StepStatus::Succeeded;
                if let Some(child_ref) = child_ref {
                    step.child_ref = Some(child_ref);
                }
                step.outputs.extend(outputs);
                step.finished_at_ms = Some(now());
                dirty_steps.push(idx);
            }
            PollOutcome::Failed(reason) => {
                let step = &mut flow.steps[idx];
                step.status = StepStatus::Failed;
                step.error = Some(reason.clone());
                step.finished_at_ms = Some(now());
                dirty_steps.push(idx);
                failed_any = true;
                first_error.get_or_insert(reason);
            }
            PollOutcome::Cancelled(reason) => {
                let step = &mut flow.steps[idx];
                step.status = StepStatus::Cancelled;
                step.error = Some(reason.clone());
                step.finished_at_ms = Some(now());
                dirty_steps.push(idx);
                cancelled_any = true;
                first_error.get_or_insert(reason);
            }
        }
    }

    // 2. Propagate failures/cancellations before dispatching new steps.
    propagate_failures(
        app,
        &mut flow,
        &ancestors,
        &mut dirty_steps,
        &mut first_error,
    )
    .await?;

    // 3. Dispatch runnable pending steps (bounded loop so auto-approved gates
    //    and synchronous scratch creations immediately unblock downstream steps).
    if !(flow.fail_fast && (failed_any || cancelled_any || has_failure_or_cancel(&flow.steps))) {
        for _ in 0..flow.steps.len() {
            let mut progressed = false;
            let by_id: HashMap<&str, usize> = flow
                .steps
                .iter()
                .enumerate()
                .map(|(i, s)| (s.step_id.as_str(), i))
                .collect();
            let runnable: Vec<usize> = flow
                .steps
                .iter()
                .enumerate()
                .filter(|(_, step)| {
                    step.status == StepStatus::Pending
                        && step.depends_on.iter().all(|dep| {
                            flow.steps[by_id[dep.as_str()]].status == StepStatus::Succeeded
                        })
                })
                .map(|(idx, _)| idx)
                .collect();
            if runnable.is_empty() {
                break;
            }
            for idx in runnable {
                let result = dispatch_step(app, &flow, idx, &ancestors).await?;
                match result {
                    DispatchOutcome::Started { child_ref, outputs } => {
                        let step = &mut flow.steps[idx];
                        step.status = StepStatus::Running;
                        step.child_ref = Some(child_ref);
                        step.outputs.extend(outputs);
                        step.started_at_ms = Some(now());
                        dirty_steps.push(idx);
                    }
                    DispatchOutcome::WaitingApproval(reason) => {
                        let step = &mut flow.steps[idx];
                        step.status = StepStatus::WaitingApproval;
                        step.started_at_ms = Some(now());
                        if let Some(reason) = reason {
                            step.outputs
                                .insert("preauth_blocked_reason".into(), Value::String(reason));
                        }
                        dirty_steps.push(idx);
                    }
                    DispatchOutcome::Succeeded {
                        child_ref,
                        outputs,
                        approved_by,
                        approved_at_ms,
                    } => {
                        let ts = now();
                        let step = &mut flow.steps[idx];
                        step.status = StepStatus::Succeeded;
                        if let Some(child_ref) = child_ref {
                            step.child_ref = Some(child_ref);
                        }
                        step.outputs.extend(outputs);
                        if approved_by.is_some() {
                            step.approved_by = approved_by;
                        }
                        if approved_at_ms.is_some() {
                            step.approved_at_ms = approved_at_ms;
                        }
                        step.started_at_ms.get_or_insert(ts);
                        step.finished_at_ms = Some(ts);
                        dirty_steps.push(idx);
                        progressed = true;
                    }
                    DispatchOutcome::Failed(reason) => {
                        let ts = now();
                        let step = &mut flow.steps[idx];
                        step.status = StepStatus::Failed;
                        step.error = Some(reason.clone());
                        step.started_at_ms.get_or_insert(ts);
                        step.finished_at_ms = Some(ts);
                        dirty_steps.push(idx);
                        first_error.get_or_insert(reason);
                        propagate_failures(
                            app,
                            &mut flow,
                            &ancestors,
                            &mut dirty_steps,
                            &mut first_error,
                        )
                        .await?;
                        if flow.fail_fast {
                            progressed = false;
                            break;
                        }
                    }
                }
            }
            if !progressed || (flow.fail_fast && has_failure_or_cancel(&flow.steps)) {
                break;
            }
        }
    }

    let next_status = compute_flow_status(&flow.steps);
    let next_finished = next_status.terminal().then(now);
    let next_error = match next_status {
        FlowStatus::Failed | FlowStatus::Cancelled => first_error.or_else(|| {
            flow.steps
                .iter()
                .find(|s| matches!(s.status, StepStatus::Failed | StepStatus::Cancelled))
                .and_then(|s| s.error.clone())
        }),
        _ => None,
    };

    // Persist dirty steps first so child_ref/outputs are committed before status.
    dirty_steps.sort_unstable();
    dirty_steps.dedup();
    if !dirty_steps.is_empty() || next_status != flow.status || next_error != flow.error {
        app.with_store(|store| -> Result<(), Error> {
            for idx in dirty_steps {
                store.update_flow_step(&flow.id, &flow.steps[idx])?;
            }
            if next_status != flow.status || next_error != flow.error || next_finished.is_some() {
                store.update_flow_status(
                    &flow.id,
                    next_status,
                    next_error.as_deref(),
                    next_finished,
                )?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn has_failure_or_cancel(steps: &[FlowStep]) -> bool {
    steps
        .iter()
        .any(|step| matches!(step.status, StepStatus::Failed | StepStatus::Cancelled))
}

async fn propagate_failures(
    app: &Arc<App>,
    flow: &mut Flow,
    ancestors: &[u16],
    dirty_steps: &mut Vec<usize>,
    first_error: &mut Option<String>,
) -> Result<(), Error> {
    if !has_failure_or_cancel(&flow.steps) {
        return Ok(());
    }
    let timestamp = now();
    if flow.fail_fast {
        for idx in 0..flow.steps.len() {
            match flow.steps[idx].status {
                StepStatus::Running => {
                    let cancelled = match flow.steps[idx].child_ref.clone() {
                        Some(child) => match cancel_child(app, &child).await {
                            Ok(()) => true,
                            Err(error) => {
                                eprintln!(
                                    "Flow {} failed to cancel sibling step '{}': {}",
                                    flow.id, flow.steps[idx].step_id, error.1
                                );
                                false
                            }
                        },
                        None => true,
                    };
                    if cancelled {
                        let step = &mut flow.steps[idx];
                        step.status = StepStatus::Cancelled;
                        step.error
                            .get_or_insert_with(|| "cancelled due to fail_fast".into());
                        step.finished_at_ms = Some(timestamp);
                        dirty_steps.push(idx);
                    }
                }
                StepStatus::Pending | StepStatus::WaitingApproval => {
                    let step = &mut flow.steps[idx];
                    step.status = StepStatus::Skipped;
                    step.error = Some("skipped due to upstream failure or cancellation".into());
                    step.finished_at_ms = Some(timestamp);
                    dirty_steps.push(idx);
                }
                _ => {}
            }
        }
    } else {
        let failed_mask: u16 = flow
            .steps
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                matches!(
                    s.status,
                    StepStatus::Failed | StepStatus::Cancelled | StepStatus::Skipped
                )
            })
            .fold(0u16, |mask, (idx, _)| mask | (1u16 << idx));
        for (idx, &ancestor_mask) in ancestors.iter().enumerate() {
            if matches!(
                flow.steps[idx].status,
                StepStatus::Pending | StepStatus::WaitingApproval
            ) && (ancestor_mask & failed_mask) != 0
            {
                let step = &mut flow.steps[idx];
                step.status = StepStatus::Skipped;
                step.error =
                    Some("skipped because an upstream step failed or was cancelled".into());
                step.finished_at_ms = Some(timestamp);
                dirty_steps.push(idx);
            }
        }
    }
    if first_error.is_none() {
        *first_error = flow
            .steps
            .iter()
            .find(|s| matches!(s.status, StepStatus::Failed | StepStatus::Cancelled))
            .and_then(|s| s.error.clone());
    }
    Ok(())
}

fn compute_flow_status(steps: &[FlowStep]) -> FlowStatus {
    let all_terminal = steps.iter().all(|step| step.status.terminal());
    if all_terminal {
        if steps.iter().any(|step| step.status == StepStatus::Failed) {
            return FlowStatus::Failed;
        }
        if steps
            .iter()
            .any(|step| step.status == StepStatus::Cancelled)
        {
            return FlowStatus::Cancelled;
        }
        return FlowStatus::Succeeded;
    }
    if steps.iter().any(|step| step.status == StepStatus::Running) {
        return FlowStatus::Running;
    }
    if steps
        .iter()
        .any(|step| step.status == StepStatus::WaitingApproval)
    {
        return FlowStatus::AwaitingApproval;
    }
    FlowStatus::Running
}

fn ancestor_masks(steps: &[FlowStep]) -> Vec<u16> {
    let n = steps.len();
    let by_id: HashMap<&str, usize> = steps
        .iter()
        .enumerate()
        .map(|(i, s)| (s.step_id.as_str(), i))
        .collect();
    let mut indegree = vec![0usize; n];
    let mut dependents = vec![Vec::new(); n];
    let mut deps = vec![Vec::new(); n];
    for (idx, step) in steps.iter().enumerate() {
        for dep in &step.depends_on {
            if let Some(&dep_idx) = by_id.get(dep.as_str()) {
                indegree[idx] += 1;
                dependents[dep_idx].push(idx);
                deps[idx].push(dep_idx);
            }
        }
    }
    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    let mut masks = vec![0u16; n];
    while let Some(node) = queue.pop_front() {
        for &dep_idx in &deps[node] {
            masks[node] |= masks[dep_idx] | (1u16 << dep_idx);
        }
        for &next in &dependents[node] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                queue.push_back(next);
            }
        }
    }
    masks
}

enum PollOutcome {
    Running,
    Transition {
        child_ref: ChildRef,
        outputs: BTreeMap<String, Value>,
    },
    Succeeded {
        child_ref: Option<ChildRef>,
        outputs: BTreeMap<String, Value>,
    },
    Failed(String),
    Cancelled(String),
}

async fn poll_step(app: &Arc<App>, flow: &Flow, step: &FlowStep) -> Result<PollOutcome, Error> {
    let Some(child) = &step.child_ref else {
        return Ok(PollOutcome::Failed(
            "running step is missing child_ref".into(),
        ));
    };
    match child {
        ChildRef::Conversion(cid) => app.read_store(|store| poll_conversion(store, cid)),
        ChildRef::RotationSearch(rid) => poll_rotation_search(app, step, rid).await,
        ChildRef::Job(jid) => app.read_store(|store| poll_job(store, step, jid)),
        ChildRef::DirectionJob(jid) => poll_direction_job(app, flow, step, jid).await,
        ChildRef::Scratch(sid) => app.read_store(|store| {
            let Some(rev) = store.scratch(sid)? else {
                return Ok(PollOutcome::Failed(format!(
                    "scratch revision '{sid}' is missing"
                )));
            };
            Ok(PollOutcome::Succeeded {
                child_ref: None,
                outputs: BTreeMap::from([
                    ("scratch_id".into(), Value::String(rev.id)),
                    ("sha256".into(), Value::String(rev.sha256)),
                ]),
            })
        }),
        ChildRef::LoraExport(eid) => app.read_store(|store| {
            let Some(export) = store.lora_export(eid)? else {
                return Ok(PollOutcome::Failed(format!(
                    "LoRA export '{eid}' is missing"
                )));
            };
            Ok(PollOutcome::Succeeded {
                child_ref: None,
                outputs: lora_export_outputs(&export),
            })
        }),
    }
}

fn quality_status_key(status: Option<QualityStatus>) -> &'static str {
    match status {
        Some(QualityStatus::Passed) => "passed",
        Some(QualityStatus::Failed) => "failed",
        Some(QualityStatus::Pending) => "pending",
        Some(QualityStatus::NotChecked) | None => "not_checked",
    }
}

fn poll_conversion(store: &Store, cid: &str) -> Result<PollOutcome, Error> {
    let Some(conv) = store.conversion(cid)? else {
        return Ok(PollOutcome::Failed(format!(
            "conversion '{cid}' is missing"
        )));
    };
    let error_text = || {
        serde_json::to_value(&conv)
            .ok()
            .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_owned))
            .unwrap_or_else(|| "conversion failed".into())
    };
    match conv.state {
        JobState::Queued | JobState::Running => Ok(PollOutcome::Running),
        JobState::Cancelled => Ok(PollOutcome::Cancelled("conversion was cancelled".into())),
        JobState::Failed => Ok(PollOutcome::Failed(error_text())),
        JobState::Succeeded => {
            let mut outputs = BTreeMap::new();
            outputs.insert(
                "format".into(),
                Value::String(format_name(conv.format).into()),
            );
            outputs.insert(
                "quality_status".into(),
                Value::String(quality_status_key(conv.quality_status).into()),
            );
            if let Some(reason) = conv.quality_reason {
                outputs.insert("quality_reason".into(), Value::String(reason));
            }
            if let Some(producer) = conv.job_ids.get("convert") {
                outputs.insert("producer_job_id".into(), Value::String(producer.clone()));
            }
            if conv.indexed_editor.is_some() {
                let Some(scratch_id) = conv.input_ids.first() else {
                    return Ok(PollOutcome::Failed(
                        "indexed scratch conversion is missing input_ids".into(),
                    ));
                };
                let producer = conv
                    .job_ids
                    .get("convert")
                    .ok_or("indexed conversion is missing convert job")?;
                let result = store
                    .job_result(producer)?
                    .ok_or("indexed conversion result is missing")?;
                let Some(sha256) = result["artifact"]["sha256"].as_str() else {
                    return Ok(PollOutcome::Failed(
                        "indexed conversion result is missing artifact sha256".into(),
                    ));
                };
                outputs.insert("private_gguf".into(), Value::String(scratch_id.clone()));
                outputs.insert("scratch_id".into(), Value::String(scratch_id.clone()));
                outputs.insert("sha256".into(), Value::String(sha256.to_owned()));
            } else {
                let Some(model_id) = conv.artifact_model_id else {
                    return Ok(PollOutcome::Failed(
                        "conversion succeeded without artifact_model_id".into(),
                    ));
                };
                let model = store
                    .model(&model_id)?
                    .ok_or("conversion artifact model is missing")?;
                outputs.insert("artifact_model_id".into(), Value::String(model_id));
                if let Some(sha256) = model.sha256 {
                    outputs.insert("sha256".into(), Value::String(sha256));
                }
                if let Some(status) = model.quality_status {
                    outputs.insert(
                        "quality_status".into(),
                        Value::String(quality_status_key(Some(status)).into()),
                    );
                }
                if let Some(reason) = model.quality_reason {
                    outputs.insert("quality_reason".into(), Value::String(reason));
                }
            }
            Ok(PollOutcome::Succeeded {
                child_ref: None,
                outputs,
            })
        }
    }
}

async fn poll_rotation_search(
    app: &Arc<App>,
    step: &FlowStep,
    rid: &str,
) -> Result<PollOutcome, Error> {
    use scratch::rotation_search::{Action, Status};
    let Some(campaign) = app.read_store(|store| store.rotation_search(rid))? else {
        return Ok(PollOutcome::Failed(format!(
            "rotation_search '{rid}' is missing"
        )));
    };
    let auto_continue = step
        .config
        .get("auto_continue_round1")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    match campaign.status {
        Status::Running => Ok(PollOutcome::Running),
        Status::AwaitingReview => {
            if auto_continue
                && campaign.accepted_rounds() >= 1
                && let Err(error) =
                    scratch::rotation_search::act(app.clone(), rid.to_owned(), Action::Continue)
                        .await
            {
                return Ok(PollOutcome::Failed(format!(
                    "failed to auto-continue rotation_search: {}",
                    error.1
                )));
            }
            Ok(PollOutcome::Running)
        }
        Status::Cancelled => Ok(PollOutcome::Cancelled(
            campaign
                .reason()
                .unwrap_or("rotation_search was cancelled")
                .to_owned(),
        )),
        Status::Failed => Ok(PollOutcome::Failed(
            campaign
                .reason()
                .unwrap_or("rotation_search failed")
                .to_owned(),
        )),
        Status::Finished => {
            let accepted = campaign.accepted_rounds();
            if accepted == 0 {
                return Ok(PollOutcome::Failed(
                    "rotation_search accepted 0 rounds; refusing to advance unchanged start revision"
                        .into(),
                ));
            }
            let Some((rev_id, rev_sha)) = campaign.best_revision() else {
                return Ok(PollOutcome::Failed(
                    "rotation_search finished without a best revision".into(),
                ));
            };
            let mut outputs = BTreeMap::from([
                ("final_revision_id".into(), Value::String(rev_id.to_owned())),
                ("sha256".into(), Value::String(rev_sha.to_owned())),
                (
                    "rotation_search_id".into(),
                    Value::String(campaign.id.clone()),
                ),
                ("accepted_rounds".into(), json!(accepted)),
            ]);
            if let Some(reason) = campaign.reason() {
                outputs.insert("reason".into(), Value::String(reason.to_owned()));
            }
            Ok(PollOutcome::Succeeded {
                child_ref: None,
                outputs,
            })
        }
    }
}

fn poll_job(store: &Store, step: &FlowStep, jid: &str) -> Result<PollOutcome, Error> {
    let Some(job) = store.job(jid)? else {
        return Ok(PollOutcome::Failed(format!("job '{jid}' is missing")));
    };
    match job.state {
        JobState::Queued | JobState::Running => Ok(PollOutcome::Running),
        JobState::Cancelled => Ok(PollOutcome::Cancelled(
            job.error.unwrap_or_else(|| "job was cancelled".into()),
        )),
        JobState::Failed => Ok(PollOutcome::Failed(
            job.error.unwrap_or_else(|| "job failed".into()),
        )),
        JobState::Succeeded => {
            let result = store.job_result(jid)?.unwrap_or(Value::Null);
            match step.kind {
                FlowStepKind::CreateScratch => {
                    let Some(scratch_id) = result["scratch_id"].as_str() else {
                        return Ok(PollOutcome::Failed(
                            "create_scratch job succeeded without scratch_id".into(),
                        ));
                    };
                    let rev = store
                        .scratch(scratch_id)?
                        .ok_or("created scratch revision is missing")?;
                    Ok(PollOutcome::Succeeded {
                        child_ref: None,
                        outputs: BTreeMap::from([
                            ("scratch_id".into(), Value::String(rev.id)),
                            ("sha256".into(), Value::String(rev.sha256)),
                        ]),
                    })
                }
                FlowStepKind::BiprojectedAbliterate => {
                    let Some(scratch_id) = result["scratch_id"].as_str() else {
                        return Ok(PollOutcome::Failed(
                            "biprojected_abliterate job succeeded without scratch_id".into(),
                        ));
                    };
                    let rev = store
                        .scratch(scratch_id)?
                        .ok_or("biprojected_abliterate scratch revision is missing")?;
                    let mut outputs = BTreeMap::from([
                        ("scratch_id".into(), Value::String(rev.id)),
                        ("sha256".into(), Value::String(rev.sha256)),
                    ]);
                    if let Ok(cfg) =
                        parse_biprojected_abliterate_config(&step.step_id, &step.config)
                    {
                        outputs.insert(
                            "variant".into(),
                            Value::String(ablation_variant_name(cfg.variant).into()),
                        );
                        if let Some(dir) = cfg.direction {
                            outputs
                                .entry("direction_id".into())
                                .or_insert_with(|| Value::String(dir.id));
                            outputs
                                .entry("selected_layer".into())
                                .or_insert_with(|| json!(dir.layer));
                        }
                    }
                    Ok(PollOutcome::Succeeded {
                        child_ref: None,
                        outputs,
                    })
                }
                FlowStepKind::Heretic => {
                    let Some(scratch_id) = result["scratch_id"].as_str() else {
                        return Ok(PollOutcome::Failed(
                            "heretic job succeeded without scratch_id".into(),
                        ));
                    };
                    let rev = store
                        .scratch(scratch_id)?
                        .ok_or("heretic scratch revision is missing")?;
                    Ok(PollOutcome::Succeeded {
                        child_ref: None,
                        outputs: BTreeMap::from([
                            ("scratch_id".into(), Value::String(rev.id)),
                            ("sha256".into(), Value::String(rev.sha256)),
                            ("job_id".into(), Value::String(jid.into())),
                        ]),
                    })
                }
                FlowStepKind::ContrastiveLora => {
                    let Some(scratch_id) = result["scratch_id"].as_str() else {
                        return Ok(PollOutcome::Failed(
                            "contrastive_lora job succeeded without scratch_id".into(),
                        ));
                    };
                    let rev = store
                        .scratch(scratch_id)?
                        .ok_or("contrastive_lora scratch revision is missing")?;
                    let mut outputs = BTreeMap::from([
                        ("scratch_id".into(), Value::String(rev.id)),
                        ("sha256".into(), Value::String(rev.sha256)),
                        ("job_id".into(), Value::String(jid.into())),
                    ]);
                    if let Some(loss) = result.get("final_loss").filter(|v| v.is_number()) {
                        outputs.insert("final_loss".into(), loss.clone());
                    }
                    if let Some(kl) = result.get("mean_kl").filter(|v| v.is_number()) {
                        outputs.insert("mean_kl".into(), kl.clone());
                    }
                    Ok(PollOutcome::Succeeded {
                        child_ref: None,
                        outputs,
                    })
                }
                FlowStepKind::ExportLora => {
                    let export_id = result["export_id"].as_str().unwrap_or(jid);
                    let Some(export) = store.lora_export(export_id)? else {
                        return Ok(PollOutcome::Failed(format!(
                            "export_lora job succeeded without LoRA export '{export_id}'"
                        )));
                    };
                    let mut outputs = lora_export_outputs(&export);
                    outputs.insert("job_id".into(), Value::String(jid.into()));
                    Ok(PollOutcome::Succeeded {
                        child_ref: Some(ChildRef::LoraExport(export.id)),
                        outputs,
                    })
                }
                FlowStepKind::Convert => {
                    let Some(scratch_id) = job.input_ids.first() else {
                        return Ok(PollOutcome::Failed(
                            "scratch convert job is missing input scratch_id".into(),
                        ));
                    };
                    let Some(sha256) = result["gguf"]["sha256"].as_str() else {
                        return Ok(PollOutcome::Failed(
                            "scratch convert job succeeded without gguf sha256".into(),
                        ));
                    };
                    Ok(PollOutcome::Succeeded {
                        child_ref: None,
                        outputs: BTreeMap::from([
                            ("private_gguf".into(), Value::String(scratch_id.clone())),
                            ("scratch_id".into(), Value::String(scratch_id.clone())),
                            ("sha256".into(), Value::String(sha256.to_owned())),
                            ("format".into(), Value::String("gguf".into())),
                            ("quality_status".into(), Value::String("not_checked".into())),
                        ]),
                    })
                }
                FlowStepKind::PublishHf => {
                    let mut outputs =
                        BTreeMap::from([("job_id".into(), Value::String(jid.into()))]);
                    for key in ["repo_id", "source_sha256", "commit", "verified"] {
                        if let Some(value) = result.get(key) {
                            outputs.insert(key.into(), value.clone());
                        }
                    }
                    Ok(PollOutcome::Succeeded {
                        child_ref: None,
                        outputs,
                    })
                }
                _ => Ok(PollOutcome::Failed(
                    "unexpected job child_ref for step".into(),
                )),
            }
        }
    }
}

async fn poll_direction_job(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
    dir_job_id: &str,
) -> Result<PollOutcome, Error> {
    let dir_state = app.read_store(
        |store| -> Result<Result<Option<usize>, PollOutcome>, Error> {
            let Some(job) = store.job(dir_job_id)? else {
                return Ok(Err(PollOutcome::Failed(format!(
                    "direction job '{dir_job_id}' is missing"
                ))));
            };
            match job.state {
                JobState::Queued | JobState::Running => Ok(Err(PollOutcome::Running)),
                JobState::Cancelled => Ok(Err(PollOutcome::Cancelled(
                    job.error
                        .unwrap_or_else(|| "behavior_direction job was cancelled".into()),
                ))),
                JobState::Failed => {
                    Ok(Err(PollOutcome::Failed(job.error.unwrap_or_else(|| {
                        "behavior_direction job failed".into()
                    }))))
                }
                JobState::Succeeded => {
                    let result = match crate::directions::load(
                        store,
                        dir_job_id,
                        brewery_worker::behavior_direction::VERSION,
                    ) {
                        Ok(value) => value,
                        Err(err) => {
                            return Ok(Err(PollOutcome::Failed(format!(
                                "failed loading fitted direction '{dir_job_id}': {}",
                                err.1
                            ))));
                        }
                    };
                    let fit: brewery_worker::behavior_direction::Fit =
                        match serde_json::from_value(result["fit"].clone()) {
                            Ok(fit) => fit,
                            Err(err) => {
                                return Ok(Err(PollOutcome::Failed(format!(
                                    "invalid behavior_direction fit payload: {err}"
                                ))));
                            }
                        };
                    let selected_layer = fit.selected_layer.or_else(|| {
                        fit.layers
                            .iter()
                            .filter(|row| row.unit_vector.is_some())
                            .filter_map(|row| {
                                row.held_out_cohens_d
                                    .filter(|d| d.is_finite())
                                    .map(|d| (d, row.layer))
                            })
                            .max_by(|(a, _), (b, _)| a.total_cmp(b))
                            .map(|(_, layer)| layer)
                    });
                    Ok(Ok(selected_layer))
                }
            }
        },
    )?;
    let selected_layer = match dir_state {
        Err(outcome) => return Ok(outcome),
        Ok(Some(layer)) => layer,
        Ok(None) => {
            return Ok(PollOutcome::Failed(format!(
                "behavior_direction '{dir_job_id}' produced no nonzero selected layer"
            )));
        }
    };
    let cfg = match parse_biprojected_abliterate_config(&step.step_id, &step.config) {
        Ok(cfg) => cfg,
        Err(err) => return Ok(PollOutcome::Failed(err)),
    };
    let (target_id, sha256) = match resolve_abliteration_source(app, flow, step, cfg.sha256.clone())
    {
        Ok(resolved) => resolved,
        Err(DispatchError::Permanent(reason)) => return Ok(PollOutcome::Failed(reason)),
        Err(DispatchError::Transient(err)) => return Err(err),
    };
    match dispatch_ablate_direction(
        app,
        flow,
        step,
        &cfg,
        target_id,
        sha256,
        dir_job_id.to_owned(),
        brewery_worker::behavior_direction::VERSION,
        selected_layer,
    )
    .await
    {
        Ok(DispatchOutcome::Succeeded {
            child_ref, outputs, ..
        }) => Ok(PollOutcome::Succeeded { child_ref, outputs }),
        Ok(DispatchOutcome::Started { child_ref, outputs }) => {
            Ok(PollOutcome::Transition { child_ref, outputs })
        }
        Ok(DispatchOutcome::Failed(reason)) => Ok(PollOutcome::Failed(reason)),
        Ok(DispatchOutcome::WaitingApproval(_)) => Ok(PollOutcome::Failed(
            "unexpected approval state from ablate_direction".into(),
        )),
        Err(DispatchError::Permanent(reason)) => Ok(PollOutcome::Failed(reason)),
        Err(DispatchError::Transient(err)) => Err(err),
    }
}

enum DispatchOutcome {
    Started {
        child_ref: ChildRef,
        outputs: BTreeMap<String, Value>,
    },
    WaitingApproval(Option<String>),
    Succeeded {
        child_ref: Option<ChildRef>,
        outputs: BTreeMap<String, Value>,
        approved_by: Option<String>,
        approved_at_ms: Option<u64>,
    },
    Failed(String),
}

fn step_headers_with_key(idem_key: String) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        "idempotency-key",
        idem_key.parse().expect("valid flow step idempotency key"),
    );
    headers.insert(
        "brewery-allow-duplicate",
        "1".parse().expect("valid header"),
    );
    headers
}

fn step_headers(flow_id: &str, step_id: &str) -> HeaderMap {
    step_headers_with_key(step_idempotency_key(flow_id, step_id))
}

enum DispatchError {
    Permanent(String),
    Transient(Error),
}

impl DispatchError {
    fn permanent(message: impl Into<String>) -> Self {
        Self::Permanent(message.into())
    }

    fn transient(error: impl Into<Error>) -> Self {
        Self::Transient(error.into())
    }

    fn from_api(error: ApiError) -> Self {
        if error.0.is_server_error() {
            Self::Transient(error.1.into())
        } else {
            Self::Permanent(error.1)
        }
    }
}

async fn read_json_response(reply: Result<Response, ApiError>) -> Result<Value, DispatchError> {
    let reply = reply.map_err(DispatchError::from_api)?;
    let status = reply.status();
    let bytes = to_bytes(reply.into_body(), 4 << 20)
        .await
        .map_err(|error| {
            DispatchError::transient(format!("failed reading internal response: {error}"))
        })?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|error| {
        DispatchError::permanent(format!("invalid internal JSON response: {error}"))
    })?;
    if !status.is_success() {
        let message = value["error"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| value.to_string());
        if status.is_server_error() {
            return Err(DispatchError::transient(message));
        }
        return Err(DispatchError::permanent(message));
    }
    Ok(value)
}

fn step_by_id<'a>(flow: &'a Flow, step_id: &str) -> Result<&'a FlowStep, DispatchError> {
    flow.steps
        .iter()
        .find(|step| step.step_id == step_id)
        .ok_or_else(|| DispatchError::permanent(format!("upstream step '{step_id}' not found")))
}

struct ResolvedPublishSource {
    model_id: String,
    sha256: String,
    producer_job_id: Option<String>,
    quality_status: String,
}

fn resolve_publish_source(
    store: &Store,
    flow: &Flow,
    step: &FlowStep,
) -> Result<ResolvedPublishSource, DispatchError> {
    let binding = source_binding(&step.step_id, &step.config).map_err(DispatchError::permanent)?;
    let explicit_sha = step
        .config
        .get("source_sha256")
        .and_then(Value::as_str)
        .map(str::to_owned);
    match binding {
        ArtifactBinding::Model { model_id } => {
            let model = store
                .model(&model_id)
                .map_err(DispatchError::transient)?
                .ok_or_else(|| {
                    DispatchError::permanent(format!("Library model '{model_id}' not found"))
                })?;
            let sha256 = explicit_sha.or(model.sha256).ok_or_else(|| {
                DispatchError::permanent(format!(
                    "Library model '{model_id}' has no pinned SHA-256"
                ))
            })?;
            let quality_status = quality_status_key(model.quality_status).to_owned();
            Ok(ResolvedPublishSource {
                model_id,
                sha256,
                producer_job_id: None,
                quality_status,
            })
        }
        ArtifactBinding::Scratch { .. } => Err(DispatchError::permanent(format!(
            "step '{}': publish_hf cannot publish a raw scratch_id directly",
            step.step_id
        ))),
        ArtifactBinding::FromStep { from_step, output } => {
            let src = step_by_id(flow, &from_step)?;
            if src.status != StepStatus::Succeeded {
                return Err(DispatchError::permanent(format!(
                    "upstream step '{from_step}' has not succeeded"
                )));
            }
            let sha256 = explicit_sha
                .or_else(|| {
                    src.outputs
                        .get("sha256")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .ok_or_else(|| {
                    DispatchError::permanent(format!(
                        "upstream step '{from_step}' has no pinned SHA-256"
                    ))
                })?;
            let quality_status = src
                .outputs
                .get("quality_status")
                .and_then(Value::as_str)
                .unwrap_or("not_checked")
                .to_owned();
            match output {
                StepOutputKind::ArtifactModelId => {
                    let model_id = src
                        .outputs
                        .get("artifact_model_id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            DispatchError::permanent(format!(
                                "upstream step '{from_step}' has no artifact_model_id"
                            ))
                        })?
                        .to_owned();
                    Ok(ResolvedPublishSource {
                        model_id,
                        sha256,
                        producer_job_id: None,
                        quality_status,
                    })
                }
                StepOutputKind::PrivateGguf => {
                    let model_id = src
                        .outputs
                        .get("scratch_id")
                        .or_else(|| src.outputs.get("private_gguf"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            DispatchError::permanent(format!(
                                "upstream step '{from_step}' has no private_gguf scratch_id"
                            ))
                        })?
                        .to_owned();
                    let producer_job_id = src
                        .outputs
                        .get("producer_job_id")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    Ok(ResolvedPublishSource {
                        model_id,
                        sha256,
                        producer_job_id,
                        quality_status,
                    })
                }
                _ => Err(DispatchError::permanent(format!(
                    "incompatible output binding from step '{from_step}' for publish_hf"
                ))),
            }
        }
    }
}

fn verify_runtime_check_exists(
    store: &Store,
    source: &ResolvedPublishSource,
) -> Result<(), DispatchError> {
    if !brewery_worker::is_digest(&source.sha256) {
        return Err(DispatchError::permanent(
            "source SHA-256 is not a valid lowercase digest",
        ));
    }
    if let Some(model) = store
        .model(&source.model_id)
        .map_err(DispatchError::transient)?
    {
        if model.kind != "gguf" {
            return Err(DispatchError::permanent(format!(
                "model '{}' kind '{}' has no passing GGUF runtime check",
                model.id, model.kind
            )));
        }
        let Some(producer) = model.job_id.as_deref() else {
            return Err(DispatchError::permanent(format!(
                "model '{}' has no producer conversion runtime check",
                model.id
            )));
        };
        if store
            .gguf_runtime_evidence(producer, &model.id, &source.sha256)
            .map_err(DispatchError::transient)?
            .is_none()
        {
            return Err(DispatchError::permanent(format!(
                "model '{}' has no passing runtime check for SHA-256 {}",
                model.id, source.sha256
            )));
        }
        return Ok(());
    }
    let scratch_source = scratch::hf_publish_source(
        store,
        &source.model_id,
        &source.sha256,
        source.producer_job_id.as_deref(),
    )
    .map_err(DispatchError::from_api)?;
    if scratch_source.runtime_check.is_none() {
        return Err(DispatchError::permanent(format!(
            "private GGUF '{}' has no passing runtime check",
            source.model_id
        )));
    }
    Ok(())
}

fn check_rotation_search_ancestors(flow: &Flow, mask: u16) -> Result<(), DispatchError> {
    for (idx, step) in flow.steps.iter().enumerate() {
        if (mask & (1u16 << idx)) == 0 {
            continue;
        }
        match step.kind {
            FlowStepKind::RotationSearch => {
                if step.status != StepStatus::Succeeded {
                    return Err(DispatchError::permanent(format!(
                        "upstream rotation_search '{}' has not succeeded",
                        step.step_id
                    )));
                }
                let accepted = step
                    .outputs
                    .get("accepted_rounds")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if accepted == 0 {
                    return Err(DispatchError::permanent(format!(
                        "upstream rotation_search '{}' accepted 0 rounds",
                        step.step_id
                    )));
                }
            }
            FlowStepKind::BiprojectedAbliterate
            | FlowStepKind::Heretic
            | FlowStepKind::ContrastiveLora
                if step.status != StepStatus::Succeeded =>
            {
                return Err(DispatchError::permanent(format!(
                    "upstream {} '{}' has not succeeded",
                    step.kind.key(),
                    step.step_id
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

fn preauth_gate_check(
    store: &Store,
    flow: &Flow,
    gate_idx: usize,
    ancestors: &[u16],
) -> Result<(), DispatchError> {
    let gate_mask = ancestors[gate_idx];
    check_rotation_search_ancestors(flow, gate_mask)?;
    // Every convert ancestor of the gate must have quality_status == "passed".
    for (idx, step) in flow.steps.iter().enumerate() {
        if (gate_mask & (1u16 << idx)) == 0 || step.kind != FlowStepKind::Convert {
            continue;
        }
        if step.status != StepStatus::Succeeded {
            return Err(DispatchError::permanent(format!(
                "upstream convert '{}' has not succeeded",
                step.step_id
            )));
        }
        let status = step
            .outputs
            .get("quality_status")
            .and_then(Value::as_str)
            .unwrap_or("not_checked");
        if status != "passed" {
            return Err(DispatchError::permanent(format!(
                "upstream convert '{}' quality_status is '{status}', not 'passed'",
                step.step_id
            )));
        }
    }
    // Every downstream publish_hf step gated by this approval_gate must resolve
    // to a passed, verified artifact right now.
    for (pub_idx, pub_step) in flow.steps.iter().enumerate() {
        if pub_step.kind != FlowStepKind::PublishHf
            || (ancestors[pub_idx] & (1u16 << gate_idx)) == 0
        {
            continue;
        }
        check_rotation_search_ancestors(flow, ancestors[pub_idx])?;
        let source = resolve_publish_source(store, flow, pub_step)?;
        if source.quality_status != "passed" {
            return Err(DispatchError::permanent(format!(
                "downstream publish_hf '{}' source quality_status is '{}', not 'passed'",
                pub_step.step_id, source.quality_status
            )));
        }
        verify_runtime_check_exists(store, &source)?;
    }
    Ok(())
}

async fn dispatch_step(
    app: &Arc<App>,
    flow: &Flow,
    idx: usize,
    ancestors: &[u16],
) -> Result<DispatchOutcome, Error> {
    let step = &flow.steps[idx];
    let outcome = match step.kind {
        FlowStepKind::Convert => dispatch_convert(app, flow, step).await,
        FlowStepKind::CreateScratch => dispatch_create_scratch(app, flow, step).await,
        FlowStepKind::RotationSearch => dispatch_rotation_search(app, flow, step).await,
        FlowStepKind::BiprojectedAbliterate => {
            dispatch_biprojected_abliterate(app, flow, step).await
        }
        FlowStepKind::Heretic => dispatch_heretic(app, flow, step).await,
        FlowStepKind::ContrastiveLora => dispatch_contrastive_lora(app, flow, step).await,
        FlowStepKind::ExportLora => dispatch_export_lora(app, flow, step).await,
        FlowStepKind::ApprovalGate => dispatch_approval_gate(app, flow, idx, ancestors),
        FlowStepKind::PublishHf => dispatch_publish_hf(app, flow, idx, ancestors).await,
    };
    match outcome {
        Ok(outcome) => Ok(outcome),
        Err(DispatchError::Permanent(reason)) => Ok(DispatchOutcome::Failed(reason)),
        Err(DispatchError::Transient(error)) => Err(error),
    }
}

async fn dispatch_convert(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
) -> Result<DispatchOutcome, DispatchError> {
    let format: Format = match step.config.get("format") {
        None => Format::Hgn,
        Some(value) => serde_json::from_value(value.clone()).map_err(|_| {
            DispatchError::permanent(format!("step '{}': invalid convert format", step.step_id))
        })?,
    };
    let binding = source_binding(&step.step_id, &step.config).map_err(DispatchError::permanent)?;
    let headers = step_headers(&flow.id, &step.step_id);
    match binding {
        ArtifactBinding::Model { model_id } => {
            dispatch_library_conversion(app, step, format, model_id, headers).await
        }
        ArtifactBinding::Scratch { scratch_id } => {
            dispatch_scratch_conversion(app, step, scratch_id, headers).await
        }
        ArtifactBinding::FromStep { from_step, output } => {
            let src = step_by_id(flow, &from_step)?;
            match output {
                StepOutputKind::ArtifactModelId => {
                    let model_id = src
                        .outputs
                        .get("artifact_model_id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            DispatchError::permanent(format!(
                                "upstream step '{from_step}' missing artifact_model_id"
                            ))
                        })?
                        .to_owned();
                    dispatch_library_conversion(app, step, format, model_id, headers).await
                }
                StepOutputKind::ScratchId | StepOutputKind::FinalRevisionId => {
                    let key = if output == StepOutputKind::ScratchId {
                        "scratch_id"
                    } else {
                        "final_revision_id"
                    };
                    let scratch_id = src
                        .outputs
                        .get(key)
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            DispatchError::permanent(format!(
                                "upstream step '{from_step}' missing {key}"
                            ))
                        })?
                        .to_owned();
                    dispatch_scratch_conversion(app, step, scratch_id, headers).await
                }
                StepOutputKind::PrivateGguf | StepOutputKind::LoraExportId => {
                    Err(DispatchError::permanent(format!(
                        "step '{}': output cannot be used as convert input",
                        step.step_id
                    )))
                }
            }
        }
    }
}

async fn dispatch_scratch_conversion(
    app: &Arc<App>,
    step: &FlowStep,
    scratch_id: String,
    headers: HeaderMap,
) -> Result<DispatchOutcome, DispatchError> {
    let (is_indexed, sha256) =
        app.read_store(|store| -> Result<(bool, String), DispatchError> {
            let rev = store
                .scratch(&scratch_id)
                .map_err(DispatchError::transient)?
                .ok_or_else(|| {
                    DispatchError::permanent(format!("scratch revision '{scratch_id}' not found"))
                })?;
            if rev.state != RevisionState::Scratch {
                return Err(DispatchError::permanent(format!(
                    "scratch revision '{scratch_id}' is not in scratch state"
                )));
            }
            Ok((rev.is_indexed_hf(), rev.sha256))
        })?;
    if is_indexed {
        let mut options = step
            .config
            .get("options")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        options.insert("scratch_sha256".into(), Value::String(sha256));
        let req = NewConversion {
            format: Format::Gguf,
            host: step
                .config
                .get("host")
                .and_then(Value::as_str)
                .map(str::to_owned),
            input_ids: vec![scratch_id],
            options,
            decode_backend: None,
            profile_revision: None,
        };
        let reply =
            read_json_response(add_conversion(State(app.clone()), headers, Ok(Json(req))).await)
                .await?;
        let conv_id = reply["id"]
            .as_str()
            .ok_or_else(|| DispatchError::permanent("conversion reply missing id"))?
            .to_owned();
        Ok(DispatchOutcome::Started {
            child_ref: ChildRef::Conversion(conv_id),
            outputs: BTreeMap::new(),
        })
    } else {
        let assets_id = step
            .config
            .get("assets_id")
            .or_else(|| step.config.get("options").and_then(|o| o.get("assets_id")))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                DispatchError::permanent(format!(
                    "step '{}': standalone scratch GGUF convert requires assets_id",
                    step.step_id
                ))
            })?
            .to_owned();
        let req = scratch::jobs::Convert { sha256, assets_id };
        let reply = read_json_response(
            scratch::jobs::convert(State(app.clone()), Path(scratch_id), headers, Ok(Json(req)))
                .await,
        )
        .await?;
        let job_id = reply["id"]
            .as_str()
            .ok_or_else(|| DispatchError::permanent("scratch convert reply missing id"))?
            .to_owned();
        Ok(DispatchOutcome::Started {
            child_ref: ChildRef::Job(job_id),
            outputs: BTreeMap::new(),
        })
    }
}

async fn dispatch_library_conversion(
    app: &Arc<App>,
    step: &FlowStep,
    format: Format,
    model_id: String,
    headers: HeaderMap,
) -> Result<DispatchOutcome, DispatchError> {
    let options = step
        .config
        .get("options")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let req = NewConversion {
        format,
        host: step
            .config
            .get("host")
            .and_then(Value::as_str)
            .map(str::to_owned),
        input_ids: vec![model_id],
        options,
        decode_backend: step
            .config
            .get("decode_backend")
            .and_then(Value::as_str)
            .map(str::to_owned),
        profile_revision: step
            .config
            .get("profile_revision")
            .and_then(Value::as_str)
            .map(str::to_owned),
    };
    let reply =
        read_json_response(add_conversion(State(app.clone()), headers, Ok(Json(req))).await)
            .await?;
    let conv_id = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("conversion reply missing id"))?
        .to_owned();
    Ok(DispatchOutcome::Started {
        child_ref: ChildRef::Conversion(conv_id),
        outputs: BTreeMap::new(),
    })
}

async fn dispatch_create_scratch(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
) -> Result<DispatchOutcome, DispatchError> {
    let binding = source_binding(&step.step_id, &step.config).map_err(DispatchError::permanent)?;
    let (parent_id, upstream_sha) = match binding {
        ArtifactBinding::Model { model_id } => (model_id, None),
        ArtifactBinding::Scratch { .. } => {
            return Err(DispatchError::permanent(format!(
                "step '{}': create_scratch requires a Library model_id or artifact_model_id",
                step.step_id
            )));
        }
        ArtifactBinding::FromStep { from_step, output } => {
            if output != StepOutputKind::ArtifactModelId {
                return Err(DispatchError::permanent(format!(
                    "step '{}': create_scratch expects artifact_model_id",
                    step.step_id
                )));
            }
            let src = step_by_id(flow, &from_step)?;
            let model_id = src
                .outputs
                .get("artifact_model_id")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    DispatchError::permanent(format!(
                        "upstream step '{from_step}' missing artifact_model_id"
                    ))
                })?
                .to_owned();
            let sha = src
                .outputs
                .get("sha256")
                .and_then(Value::as_str)
                .map(str::to_owned);
            (model_id, sha)
        }
    };
    let parent_sha256 = match step
        .config
        .get("parent_sha256")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or(upstream_sha)
    {
        Some(sha) => sha,
        None => app
            .read_store(|store| store.model(&parent_id).map(|m| m.and_then(|m| m.sha256)))
            .map_err(DispatchError::transient)?
            .ok_or_else(|| {
                DispatchError::permanent(format!(
                    "source model '{parent_id}' has no pinned SHA-256"
                ))
            })?,
    };
    let headers = step_headers(&flow.id, &step.step_id);
    let req = scratch::Create {
        parent_id,
        parent_sha256,
    };
    let reply =
        read_json_response(scratch::create(State(app.clone()), headers, Ok(Json(req))).await)
            .await?;
    let resource_id = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("create_scratch reply missing id"))?
        .to_owned();
    let scratch_row = app
        .read_store(|store| store.scratch(&resource_id))
        .map_err(DispatchError::transient)?;
    if let Some(rev) = scratch_row {
        let sha256 = reply["sha256"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or(rev.sha256);
        Ok(DispatchOutcome::Succeeded {
            child_ref: Some(ChildRef::Scratch(resource_id.clone())),
            outputs: BTreeMap::from([
                ("scratch_id".into(), Value::String(resource_id)),
                ("sha256".into(), Value::String(sha256)),
            ]),
            approved_by: None,
            approved_at_ms: None,
        })
    } else {
        Ok(DispatchOutcome::Started {
            child_ref: ChildRef::Job(resource_id),
            outputs: BTreeMap::new(),
        })
    }
}

async fn dispatch_rotation_search(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
) -> Result<DispatchOutcome, DispatchError> {
    let binding = source_binding(&step.step_id, &step.config).map_err(DispatchError::permanent)?;
    let (scratch_id, upstream_sha) = match binding {
        ArtifactBinding::FromStep { from_step, output } => {
            let key = match output {
                StepOutputKind::ScratchId => "scratch_id",
                StepOutputKind::FinalRevisionId => "final_revision_id",
                _ => {
                    return Err(DispatchError::permanent(format!(
                        "step '{}': rotation_search expects scratch_id or final_revision_id",
                        step.step_id
                    )));
                }
            };
            let src = step_by_id(flow, &from_step)?;
            let sid = src
                .outputs
                .get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    DispatchError::permanent(format!("upstream step '{from_step}' missing {key}"))
                })?
                .to_owned();
            let sha = src
                .outputs
                .get("sha256")
                .and_then(Value::as_str)
                .map(str::to_owned);
            (sid, sha)
        }
        ArtifactBinding::Model { .. } | ArtifactBinding::Scratch { .. } => {
            return Err(DispatchError::permanent(format!(
                "step '{}': rotation_search requires an upstream scratch revision",
                step.step_id
            )));
        }
    };
    let mut obj = step.config.as_object().cloned().ok_or_else(|| {
        DispatchError::permanent(format!("step '{}': config must be an object", step.step_id))
    })?;
    obj.remove("source");
    obj.remove("auto_continue_round1");
    if !obj.contains_key("sha256") {
        let sha = match upstream_sha {
            Some(sha) => sha,
            None => app
                .read_store(|store| store.scratch(&scratch_id).map(|r| r.map(|r| r.sha256)))
                .map_err(DispatchError::transient)?
                .ok_or_else(|| {
                    DispatchError::permanent(format!(
                        "scratch revision '{scratch_id}' has no sha256"
                    ))
                })?,
        };
        obj.insert("sha256".into(), Value::String(sha));
    }
    let start_req: scratch::rotation_search::Start = serde_json::from_value(Value::Object(obj))
        .map_err(|error| {
            DispatchError::permanent(format!(
                "step '{}': invalid rotation_search config: {error}",
                step.step_id
            ))
        })?;
    let headers = step_headers(&flow.id, &step.step_id);
    let reply = read_json_response(
        scratch::rotation_search::start(
            State(app.clone()),
            Path(scratch_id),
            headers,
            Ok(Json(start_req)),
        )
        .await,
    )
    .await?;
    let rid = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("rotation_search reply missing id"))?
        .to_owned();
    Ok(DispatchOutcome::Started {
        child_ref: ChildRef::RotationSearch(rid),
        outputs: BTreeMap::new(),
    })
}

fn resolve_abliteration_source(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
    explicit_sha: Option<String>,
) -> Result<(String, String), DispatchError> {
    let binding = source_binding(&step.step_id, &step.config).map_err(DispatchError::permanent)?;
    let (target_id, upstream_sha) = match binding {
        ArtifactBinding::Model { model_id } => (model_id, None),
        ArtifactBinding::Scratch { scratch_id } => (scratch_id, None),
        ArtifactBinding::FromStep { from_step, output } => {
            let key = match output {
                StepOutputKind::ScratchId => "scratch_id",
                StepOutputKind::FinalRevisionId => "final_revision_id",
                StepOutputKind::ArtifactModelId => "artifact_model_id",
                StepOutputKind::PrivateGguf | StepOutputKind::LoraExportId => {
                    return Err(DispatchError::permanent(format!(
                        "step '{}': incompatible output binding from step '{from_step}'",
                        step.step_id
                    )));
                }
            };
            let src = step_by_id(flow, &from_step)?;
            let id = src
                .outputs
                .get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    DispatchError::permanent(format!("upstream step '{from_step}' missing {key}"))
                })?
                .to_owned();
            let sha = src
                .outputs
                .get("sha256")
                .and_then(Value::as_str)
                .map(str::to_owned);
            (id, sha)
        }
    };
    let sha256 = match explicit_sha.or(upstream_sha) {
        Some(sha) => sha,
        None => app.read_store(|store| -> Result<String, DispatchError> {
            if let Some(rev) = store
                .scratch(&target_id)
                .map_err(DispatchError::transient)?
            {
                if rev.state != RevisionState::Scratch {
                    return Err(DispatchError::permanent(format!(
                        "scratch revision '{target_id}' is not in scratch state"
                    )));
                }
                return Ok(rev.sha256);
            }
            store
                .model(&target_id)
                .map_err(DispatchError::transient)?
                .and_then(|m| m.sha256)
                .ok_or_else(|| {
                    DispatchError::permanent(format!(
                        "source '{target_id}' not found or has no pinned SHA-256"
                    ))
                })
        })?,
    };
    Ok((target_id, sha256))
}

async fn dispatch_biprojected_abliterate(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
) -> Result<DispatchOutcome, DispatchError> {
    let cfg = parse_biprojected_abliterate_config(&step.step_id, &step.config)
        .map_err(DispatchError::permanent)?;
    let (target_id, sha256) = resolve_abliteration_source(app, flow, step, cfg.sha256.clone())?;
    if let Some(dir) = &cfg.direction {
        return dispatch_ablate_direction(
            app,
            flow,
            step,
            &cfg,
            target_id,
            sha256,
            dir.id.clone(),
            dir.version,
            dir.layer,
        )
        .await;
    }
    let eval_set = cfg.evaluation_set.clone().ok_or_else(|| {
        DispatchError::permanent(format!(
            "step '{}': missing direction or evaluation_set",
            step.step_id
        ))
    })?;
    let layers = cfg.layers.clone().unwrap_or_else(|| (0..40).collect());
    let mut options = Map::new();
    options.insert("model_sha256".into(), Value::String(sha256));
    options.insert("layers".into(), json!(layers));
    options.insert("role".into(), Value::String("l_out".into()));
    options.insert("registered".into(), json!({ "name": eval_set }));
    let req = crate::domain::NewJob {
        kind: brewery_worker::behavior_direction::JOB.into(),
        host: None,
        input_ids: vec![target_id],
        options,
        prompt_id: None,
        prompt: None,
    };
    let headers = step_headers_with_key(step_sub_idempotency_key(&flow.id, &step.step_id, "dir"));
    let reply =
        read_json_response(crate::web::add_job(State(app.clone()), headers, Ok(Json(req))).await)
            .await?;
    let dir_job_id = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("behavior_direction reply missing id"))?
        .to_owned();
    Ok(DispatchOutcome::Started {
        child_ref: ChildRef::DirectionJob(dir_job_id),
        outputs: BTreeMap::new(),
    })
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_ablate_direction(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
    cfg: &BiprojectedAbliterateConfig,
    target_id: String,
    sha256: String,
    direction_id: String,
    direction_version: u32,
    selected_layer: usize,
) -> Result<DispatchOutcome, DispatchError> {
    let req = scratch::ablation::Request {
        sha256,
        direction: scratch::ablation::Source {
            id: direction_id.clone(),
            version: direction_version,
            layer: selected_layer,
        },
        first_layer: cfg.first_layer,
        last_layer: cfg.last_layer,
        kernel: brewery_worker::weight_source::scratch::ablation::Kernel {
            shape: cfg.kernel.shape,
            peak: cfg.kernel.peak.unwrap_or(selected_layer),
            width: cfg.kernel.width,
            min_weight: cfg.kernel.min_weight,
        },
        variant: cfg.variant,
        alpha: cfg.alpha,
        include_embeddings: cfg.include_embeddings,
    };
    let headers = step_headers(&flow.id, &step.step_id);
    let reply = read_json_response(
        scratch::ablation::model(State(app.clone()), Path(target_id), headers, Ok(Json(req))).await,
    )
    .await?;
    let resource_id = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("ablate_direction reply missing id"))?
        .to_owned();
    let variant_name = ablation_variant_name(cfg.variant).to_owned();
    let scratch_row = app
        .read_store(|store| store.scratch(&resource_id))
        .map_err(DispatchError::transient)?;
    if let Some(rev) = scratch_row {
        let sha256 = reply["sha256"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or(rev.sha256);
        Ok(DispatchOutcome::Succeeded {
            child_ref: Some(ChildRef::Scratch(resource_id.clone())),
            outputs: BTreeMap::from([
                ("scratch_id".into(), Value::String(resource_id)),
                ("sha256".into(), Value::String(sha256)),
                ("direction_id".into(), Value::String(direction_id)),
                ("selected_layer".into(), json!(selected_layer)),
                ("variant".into(), Value::String(variant_name)),
            ]),
            approved_by: None,
            approved_at_ms: None,
        })
    } else {
        Ok(DispatchOutcome::Started {
            child_ref: ChildRef::Job(resource_id),
            outputs: BTreeMap::from([
                ("direction_id".into(), Value::String(direction_id)),
                ("selected_layer".into(), json!(selected_layer)),
                ("variant".into(), Value::String(variant_name)),
            ]),
        })
    }
}

async fn dispatch_heretic(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
) -> Result<DispatchOutcome, DispatchError> {
    let cfg =
        parse_heretic_config(&step.step_id, &step.config).map_err(DispatchError::permanent)?;
    let explicit_sha = cfg.base_sha256.clone().or(cfg.sha256.clone());
    let (parent_id, base_sha256) = resolve_abliteration_source(app, flow, step, explicit_sha)?;
    let req = scratch::heretic::Run {
        parent_id,
        base_sha256,
        profile: cfg.profile,
        trials: cfg.trials,
        trial_index: cfg.trial_index,
        seed: cfg.seed,
        assets_id: cfg.assets_id,
    };
    let headers = step_headers(&flow.id, &step.step_id);
    let reply =
        read_json_response(scratch::heretic::run(State(app.clone()), headers, Ok(Json(req))).await)
            .await?;
    let job_id = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("heretic reply missing id"))?
        .to_owned();
    Ok(DispatchOutcome::Started {
        child_ref: ChildRef::Job(job_id),
        outputs: BTreeMap::new(),
    })
}

async fn dispatch_contrastive_lora(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
) -> Result<DispatchOutcome, DispatchError> {
    let cfg = parse_contrastive_lora_config(&step.step_id, &step.config)
        .map_err(DispatchError::permanent)?;
    let (scratch_id, sha256) = resolve_abliteration_source(app, flow, step, cfg.sha256.clone())?;
    let req = brewery_worker::contrastive_lora::Request {
        sha256,
        set: cfg.set,
        rank: cfg.rank,
        alpha: cfg.alpha,
        steps: cfg.steps,
        learning_rate: cfg.learning_rate,
        kl_beta: cfg.kl_beta,
        max_rows_per_side: cfg.max_rows_per_side,
        target_modules: cfg.target_modules,
        merge: cfg.merge,
    };
    let headers = step_headers(&flow.id, &step.step_id);
    let reply = read_json_response(
        scratch::contrastive_lora::submit(
            State(app.clone()),
            Path(scratch_id),
            headers,
            Ok(Json(req)),
        )
        .await,
    )
    .await?;
    let job_id = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("contrastive_lora reply missing id"))?
        .to_owned();
    Ok(DispatchOutcome::Started {
        child_ref: ChildRef::Job(job_id),
        outputs: BTreeMap::new(),
    })
}

fn lora_export_outputs(export: &scratch::lora::LoraExport) -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("lora_export_id".into(), Value::String(export.id.clone())),
        (
            "manifest_sha256".into(),
            Value::String(export.report.manifest_sha256.clone()),
        ),
        ("all_exact".into(), Value::Bool(export.report.all_exact)),
        ("max_rank_used".into(), json!(export.report.max_rank_used)),
        ("tensors".into(), json!(export.report.tensors.len())),
        (
            "total_parameters".into(),
            json!(export.report.total_parameters),
        ),
    ])
}

async fn dispatch_export_lora(
    app: &Arc<App>,
    flow: &Flow,
    step: &FlowStep,
) -> Result<DispatchOutcome, DispatchError> {
    let cfg =
        parse_export_lora_config(&step.step_id, &step.config).map_err(DispatchError::permanent)?;
    let (scratch_id, sha256) = resolve_abliteration_source(app, flow, step, cfg.sha256.clone())?;
    let req = scratch::lora::ScratchRequest {
        sha256,
        format: cfg.format,
        baseline: cfg.baseline,
        max_rank: cfg.max_rank,
        dtype: cfg.dtype,
        energy_threshold: cfg.energy_threshold,
        non_matrix_policy: cfg.non_matrix_policy,
        exact_only: cfg.exact_only,
        seed: cfg.seed,
        architecture: cfg.architecture,
    };
    let headers = step_headers(&flow.id, &step.step_id);
    let reply = read_json_response(
        scratch::lora::export_from_scratch(
            State(app.clone()),
            Path(scratch_id),
            headers,
            Ok(Json(req)),
        )
        .await,
    )
    .await?;
    let resource_id = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("export_lora reply missing id"))?
        .to_owned();
    let export_row = app
        .read_store(|store| store.lora_export(&resource_id))
        .map_err(DispatchError::transient)?;
    if let Some(export) = export_row {
        Ok(DispatchOutcome::Succeeded {
            child_ref: Some(ChildRef::LoraExport(export.id.clone())),
            outputs: lora_export_outputs(&export),
            approved_by: None,
            approved_at_ms: None,
        })
    } else {
        Ok(DispatchOutcome::Started {
            child_ref: ChildRef::Job(resource_id),
            outputs: BTreeMap::new(),
        })
    }
}

fn dispatch_approval_gate(
    app: &App,
    flow: &Flow,
    idx: usize,
    ancestors: &[u16],
) -> Result<DispatchOutcome, DispatchError> {
    let step = &flow.steps[idx];
    let skippable = step
        .config
        .get("skippable_when_preauthorized")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !(flow.preauthorize_publish && skippable) {
        return Ok(DispatchOutcome::WaitingApproval(None));
    }
    match app.read_store(|store| preauth_gate_check(store, flow, idx, ancestors)) {
        Ok(()) => Ok(DispatchOutcome::Succeeded {
            child_ref: None,
            outputs: BTreeMap::from([("auto_approved".into(), Value::Bool(true))]),
            approved_by: flow.authorized_by.clone(),
            approved_at_ms: Some(now()),
        }),
        Err(DispatchError::Permanent(reason)) => Ok(DispatchOutcome::WaitingApproval(Some(reason))),
        Err(DispatchError::Transient(error)) => Err(DispatchError::Transient(error)),
    }
}

fn resolve_publish_target_host(
    store: &Store,
    source: &ResolvedPublishSource,
) -> Result<String, DispatchError> {
    if let Some(model) = store
        .model(&source.model_id)
        .map_err(DispatchError::transient)?
    {
        return Ok(model.host);
    }
    let scratch_source = scratch::hf_publish_source(
        store,
        &source.model_id,
        &source.sha256,
        source.producer_job_id.as_deref(),
    )
    .map_err(DispatchError::from_api)?;
    Ok(scratch_source.model.host)
}

async fn ensure_publish_worker_token(
    app: &Arc<App>,
    target_host: &str,
) -> Result<(), DispatchError> {
    const STATUS_TIMEOUT: Duration = Duration::from_secs(10);
    let uses_worker_settings = app.hf_tokens.uses_worker_settings(target_host);
    let worker_configured = if uses_worker_settings {
        if !app.hf_tokens.worker_slot_allowed(target_host, false) {
            None
        } else {
            let status = tokio::time::timeout(
                STATUS_TIMEOUT,
                app.dispatcher.hf_token(target_host, TokenRequest::Status),
            )
            .await
            .map_err(|_| {
                DispatchError::transient(format!(
                    "timed out checking Hugging Face token status on '{target_host}'"
                ))
            })?
            .map_err(|_| {
                DispatchError::transient(format!(
                    "failed checking Hugging Face token status on '{target_host}'"
                ))
            })?;
            Some(status)
        }
    } else {
        app.hf_tokens.local_configured(target_host)
    };

    if worker_configured == Some(true) {
        return Ok(());
    }

    let Some(worker_configured) = worker_configured else {
        // Worker does not expose a managed token slot (e.g. external/mock worker).
        if app.hf_operator.is_none() {
            hf_publish::authorize_operator_or_vault(app, &HeaderMap::new())
                .map_err(DispatchError::from_api)?;
        }
        return Ok(());
    };
    debug_assert!(!worker_configured);

    let vault_record = app
        .read_store(|store| store.hf_token_vault_record())
        .map_err(DispatchError::transient)?;
    let Some(record) = vault_record else {
        if app.hf_operator.is_none() {
            return Err(DispatchError::permanent(format!(
                "worker '{target_host}' has no configured Hugging Face token and controller vault is empty"
            )));
        }
        return Ok(());
    };

    let vault = crate::hf_token_vault::HfTokenVault::open_existing(&app.data_dir)
        .map_err(|_| DispatchError::transient("Hugging Face token vault unavailable"))?;
    let mut token = vault
        .decrypt(&record)
        .map_err(|_| DispatchError::transient("Hugging Face token vault unavailable"))?;

    if uses_worker_settings {
        let reservation = {
            let store = app
                .store
                .lock()
                .map_err(|_| DispatchError::transient("store lock"))?;
            if store
                .host_has_jobs(target_host)
                .map_err(DispatchError::transient)?
            {
                crate::hf_token_vault::clear_string(&mut token);
                return Err(DispatchError::transient(format!(
                    "worker '{target_host}' has queued or running jobs; deferring HF token sync"
                )));
            }
            match app.hf_tokens.reserve(target_host, &store) {
                Some(reservation) => reservation,
                None => {
                    crate::hf_token_vault::clear_string(&mut token);
                    return Err(DispatchError::transient(format!(
                        "worker '{target_host}' token mutation already in progress"
                    )));
                }
            }
        };
        let payload = std::mem::take(&mut token);
        crate::hf_token_vault::clear_string(&mut token);
        let result = app
            .dispatcher
            .hf_token(target_host, TokenRequest::Set { token: payload })
            .await;
        drop(reservation);
        app.hosts_changed(target_host);
        result.map_err(|_| {
            DispatchError::transient(format!(
                "failed syncing Hugging Face token to worker '{target_host}'"
            ))
        })?;
        return Ok(());
    }

    if app.hf_tokens.local_token_path(target_host).is_some() {
        let set_result = {
            let store = app
                .store
                .lock()
                .map_err(|_| DispatchError::transient("store lock"))?;
            if store
                .host_has_jobs(target_host)
                .map_err(DispatchError::transient)?
            {
                crate::hf_token_vault::clear_string(&mut token);
                return Err(DispatchError::transient(format!(
                    "worker '{target_host}' has queued or running jobs; deferring HF token sync"
                )));
            }
            let Some(_reservation) = app.hf_tokens.reserve(target_host, &store) else {
                crate::hf_token_vault::clear_string(&mut token);
                return Err(DispatchError::transient(format!(
                    "worker '{target_host}' token mutation already in progress"
                )));
            };
            let res = app.hf_tokens.set(target_host, &token);
            crate::hf_token_vault::clear_string(&mut token);
            res
        };
        app.hosts_changed(target_host);
        set_result.map_err(|_| {
            DispatchError::transient(format!(
                "failed writing Hugging Face token to local worker '{target_host}'"
            ))
        })?;
        return Ok(());
    }

    crate::hf_token_vault::clear_string(&mut token);
    Ok(())
}

async fn dispatch_publish_hf(
    app: &Arc<App>,
    flow: &Flow,
    idx: usize,
    ancestors: &[u16],
) -> Result<DispatchOutcome, DispatchError> {
    let step = &flow.steps[idx];
    let repo_id = step
        .config
        .get("repo_id")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            DispatchError::permanent(format!(
                "step '{}': config.repo_id is required",
                step.step_id
            ))
        })?
        .to_owned();
    check_rotation_search_ancestors(flow, ancestors[idx])?;

    let manual_gates: Vec<&FlowStep> = flow
        .steps
        .iter()
        .enumerate()
        .filter(|(g_idx, g)| {
            (ancestors[idx] & (1u16 << g_idx)) != 0
                && g.kind == FlowStepKind::ApprovalGate
                && g.status == StepStatus::Succeeded
                && g.approved_at_ms.is_some()
                && g.outputs.get("auto_approved") != Some(&Value::Bool(true))
        })
        .map(|(_, g)| g)
        .collect();
    let manual_override = manual_gates
        .iter()
        .rev()
        .find_map(|g| g.override_reason.clone());

    let operator = if let Some(gate) = manual_gates.last() {
        gate.approved_by
            .clone()
            .or_else(|| flow.authorized_by.clone())
            .ok_or_else(|| DispatchError::permanent("approval_gate did not record an operator"))?
    } else if flow.preauthorize_publish {
        flow.authorized_by.clone().ok_or_else(|| {
            DispatchError::permanent("pre-authorized flow is missing authorized_by")
        })?
    } else {
        return Err(DispatchError::permanent(
            "publish_hf requires preauthorize_publish or a manually approved approval_gate",
        ));
    };

    let target_host = app.read_store(|store| -> Result<String, DispatchError> {
        let source = resolve_publish_source(store, flow, step)?;
        resolve_publish_target_host(store, &source)
    })?;
    ensure_publish_worker_token(app, &target_host).await?;

    let response = crate::blocking(|| -> Result<Response, DispatchError> {
        let store = app
            .store
            .lock()
            .map_err(|_| DispatchError::transient("store lock"))?;
        let source = resolve_publish_source(&store, flow, step)?;
        if flow.preauthorize_publish && manual_override.is_none() {
            if source.quality_status != "passed" {
                return Err(DispatchError::permanent(format!(
                    "pre-authorized publish_hf refused: quality_status is '{}' (requires manual approval with override_reason)",
                    source.quality_status
                )));
            }
            verify_runtime_check_exists(&store, &source)?;
        }
        let idem_key = step_idempotency_key(&flow.id, &step.step_id);
        let submission = Submission::new(
            PUBLISH,
            &idem_key,
            &PublishSubmission {
                model_id: &source.model_id,
                repo_id: &repo_id,
                source_sha256: &source.sha256,
                producer_job_id: source.producer_job_id.as_deref(),
                override_reason: manual_override.as_deref(),
            },
        )
        .map_err(|error| DispatchError::permanent(error.to_string()))?;
        let options = PublishRequest {
            repo_id,
            source_sha256: source.sha256,
            override_reason: manual_override,
        };
        hf_publish::enqueue_publish(
            app,
            &store,
            &operator,
            &source.model_id,
            options,
            source.producer_job_id.as_deref(),
            Some(&submission),
        )
        .map_err(DispatchError::from_api)
    })?;
    let reply = read_json_response(Ok(response)).await?;
    let job_id = reply["id"]
        .as_str()
        .ok_or_else(|| DispatchError::permanent("publish_hf enqueue reply missing id"))?
        .to_owned();
    Ok(DispatchOutcome::Started {
        child_ref: ChildRef::Job(job_id),
        outputs: BTreeMap::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::idempotency::{Replay, Submission};
    use crate::store::Store;
    use serde_json::json;
    use std::os::unix::fs::PermissionsExt as _;

    fn step(step_id: &str, kind: FlowStepKind, depends_on: &[&str], config: Value) -> NewFlowStep {
        NewFlowStep {
            step_id: step_id.into(),
            kind,
            depends_on: depends_on.iter().map(|s| (*s).into()).collect(),
            config,
        }
    }

    fn branching_stock_and_abliterated_req() -> NewFlow {
        NewFlow {
            name: Some("sample-release".into()),
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "stock_q8",
                    FlowStepKind::Convert,
                    &[],
                    json!({
                        "source": { "model_id": "lib-source-1" },
                        "format": "gguf",
                        "gguf_type": "Q8_0"
                    }),
                ),
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({
                        "source": { "model_id": "lib-source-1" }
                    }),
                ),
                step(
                    "rogue",
                    FlowStepKind::RotationSearch,
                    &["scratch"],
                    json!({
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "set": "refusal-screen",
                        "rows_per_side": 64,
                        "auto_continue_round1": false
                    }),
                ),
                step(
                    "ablit_q8",
                    FlowStepKind::Convert,
                    &["rogue"],
                    json!({
                        "source": { "from_step": "rogue", "output": "final_revision_id" },
                        "format": "gguf",
                        "gguf_type": "Q8_0"
                    }),
                ),
                step(
                    "gate",
                    FlowStepKind::ApprovalGate,
                    &["stock_q8", "ablit_q8"],
                    json!({
                        "skippable_when_preauthorized": true
                    }),
                ),
                step(
                    "upload_stock",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({
                        "source": { "from_step": "stock_q8", "output": "artifact_model_id" },
                        "repo_id": "example-org/model-q8"
                    }),
                ),
                step(
                    "upload_ablit",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({
                        "source": { "from_step": "ablit_q8", "output": "private_gguf" },
                        "repo_id": "example-org/model-ablit-q8"
                    }),
                ),
            ],
        }
    }

    #[test]
    fn accepts_branching_stock_and_abliterated_hf_dag() {
        let req = branching_stock_and_abliterated_req();
        assert_eq!(validate_flow_dag(&req), Ok(()));

        let flow = Flow::from_new(&req, None).expect("build flow");
        assert_eq!(flow.status, FlowStatus::Running);
        assert_eq!(flow.qualification, QUALIFICATION);
        assert_eq!(flow.authorized_by, None);
        assert_eq!(flow.authorized_at_ms, None);
        assert_eq!(flow.steps.len(), 7);
        assert!(flow.steps.iter().all(|s| s.status == StepStatus::Pending));

        let preauth = NewFlow {
            preauthorize_publish: true,
            ..req
        };
        let preauth_flow =
            Flow::from_new(&preauth, Some("operator-1".into())).expect("build preauth flow");
        assert!(preauth_flow.preauthorize_publish);
        assert_eq!(preauth_flow.authorized_by.as_deref(), Some("operator-1"));
        assert!(preauth_flow.authorized_at_ms.is_some());
    }

    #[test]
    fn rejects_cycle_unknown_dependency_and_over_16_steps() {
        let cycle = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step("a", FlowStepKind::ApprovalGate, &["b"], json!({})),
                step("b", FlowStepKind::ApprovalGate, &["a"], json!({})),
            ],
        };
        assert!(validate_flow_dag(&cycle).unwrap_err().contains("cycle"));

        let self_cycle = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step("a", FlowStepKind::ApprovalGate, &["a"], json!({}))],
        };
        assert!(validate_flow_dag(&self_cycle).is_err());

        let unknown_dep = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step(
                "a",
                FlowStepKind::ApprovalGate,
                &["missing"],
                json!({}),
            )],
        };
        assert!(
            validate_flow_dag(&unknown_dep)
                .unwrap_err()
                .contains("missing")
        );

        let too_many = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: (0..=MAX_STEPS)
                .map(|i| step(&format!("s{i}"), FlowStepKind::ApprovalGate, &[], json!({})))
                .collect(),
        };
        assert!(validate_flow_dag(&too_many).is_err());

        let empty = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![],
        };
        assert!(validate_flow_dag(&empty).is_err());
    }

    #[test]
    fn rejects_hgn_or_strata_to_publish_hf_and_scratch_to_hgn() {
        for fmt in ["hgn", "strata"] {
            let convert_to_publish = NewFlow {
                name: None,
                preauthorize_publish: false,
                fail_fast: true,
                steps: vec![
                    step(
                        "conv",
                        FlowStepKind::Convert,
                        &[],
                        json!({
                            "source": { "model_id": "lib-1" },
                            "format": fmt
                        }),
                    ),
                    step("gate", FlowStepKind::ApprovalGate, &["conv"], json!({})),
                    step(
                        "pub",
                        FlowStepKind::PublishHf,
                        &["gate"],
                        json!({
                            "source": { "from_step": "conv", "output": "artifact_model_id" },
                            "repo_id": "example-org/model"
                        }),
                    ),
                ],
            };
            let err = validate_flow_dag(&convert_to_publish).unwrap_err();
            assert!(err.contains(fmt), "expected {fmt} in error: {err}");

            let scratch_convert = NewFlow {
                name: None,
                preauthorize_publish: false,
                fail_fast: true,
                steps: vec![
                    step(
                        "scratch",
                        FlowStepKind::CreateScratch,
                        &[],
                        json!({ "source": { "model_id": "lib-1" } }),
                    ),
                    step(
                        "conv",
                        FlowStepKind::Convert,
                        &["scratch"],
                        json!({
                            "source": { "from_step": "scratch", "output": "scratch_id" },
                            "format": fmt
                        }),
                    ),
                ],
            };
            let err = validate_flow_dag(&scratch_convert).unwrap_err();
            assert!(err.contains("gguf"), "expected gguf in error: {err}");
        }

        // Omitted format defaults to hgn and must also be rejected for publish_hf and scratch convert.
        let omitted_to_publish = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["conv"],
                    json!({ "source": { "from_step": "conv", "output": "artifact_model_id" } }),
                ),
            ],
        };
        assert!(validate_flow_dag(&omitted_to_publish).is_err());

        let omitted_scratch_convert = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &["scratch"],
                    json!({ "source": { "from_step": "scratch", "output": "scratch_id" } }),
                ),
            ],
        };
        assert!(validate_flow_dag(&omitted_scratch_convert).is_err());
    }

    #[test]
    fn rejects_invalid_ids_non_ancestors_and_incompatible_bindings() {
        let dup_id = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step("s1", FlowStepKind::ApprovalGate, &[], json!({})),
                step("s1", FlowStepKind::ApprovalGate, &[], json!({})),
            ],
        };
        assert!(validate_flow_dag(&dup_id).is_err());

        let bad_id = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step("bad/id", FlowStepKind::ApprovalGate, &[], json!({}))],
        };
        assert!(validate_flow_dag(&bad_id).is_err());

        let dup_dep = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step("a", FlowStepKind::ApprovalGate, &[], json!({})),
                step("b", FlowStepKind::ApprovalGate, &["a", "a"], json!({})),
            ],
        };
        assert!(validate_flow_dag(&dup_dep).is_err());

        // `from_step` must be in transitive `depends_on` ancestry.
        let non_ancestor = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "rogue",
                    FlowStepKind::RotationSearch,
                    &[],
                    json!({ "source": { "from_step": "scratch", "output": "scratch_id" } }),
                ),
            ],
        };
        assert!(
            validate_flow_dag(&non_ancestor)
                .unwrap_err()
                .contains("depends_on")
        );

        // `publish_hf` cannot consume `scratch_id` directly.
        let raw_scratch_publish = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["scratch"],
                    json!({ "source": { "from_step": "scratch", "output": "scratch_id" } }),
                ),
            ],
        };
        assert!(validate_flow_dag(&raw_scratch_publish).is_err());

        // `rotation_search` cannot consume a Library `model_id`.
        let rotation_from_lib = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step(
                "rogue",
                FlowStepKind::RotationSearch,
                &[],
                json!({ "source": { "model_id": "lib-1" } }),
            )],
        };
        assert!(validate_flow_dag(&rotation_from_lib).is_err());

        // `from_step` cannot reference an `approval_gate`.
        let from_gate = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step("gate", FlowStepKind::ApprovalGate, &[], json!({})),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({ "source": { "from_step": "gate", "output": "artifact_model_id" } }),
                ),
            ],
        };
        assert!(validate_flow_dag(&from_gate).is_err());

        // Unknown fields on `ArtifactBinding` are rejected.
        assert!(
            serde_json::from_value::<ArtifactBinding>(json!({
                "model_id": "lib-1",
                "extra": true
            }))
            .is_err()
        );
    }

    #[test]
    fn flow_types_round_trip_serde_with_spec_names() {
        assert_eq!(
            serde_json::to_value(FlowStatus::AwaitingApproval).unwrap(),
            json!("awaiting_approval")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::CreateScratch).unwrap(),
            json!("create_scratch")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::RotationSearch).unwrap(),
            json!("rotation_search")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::ApprovalGate).unwrap(),
            json!("approval_gate")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::PublishHf).unwrap(),
            json!("publish_hf")
        );
        assert_eq!(
            serde_json::to_value(StepStatus::WaitingApproval).unwrap(),
            json!("waiting_approval")
        );
        assert!(!FlowStatus::Running.terminal());
        assert!(!FlowStatus::AwaitingApproval.terminal());
        assert!(FlowStatus::Succeeded.terminal());
        assert!(FlowStatus::Failed.terminal());
        assert!(FlowStatus::Cancelled.terminal());
        assert!(!StepStatus::Pending.terminal());
        assert!(!StepStatus::WaitingApproval.terminal());
        assert!(!StepStatus::Running.terminal());
        assert!(StepStatus::Succeeded.terminal());
        assert!(StepStatus::Failed.terminal());
        assert!(StepStatus::Cancelled.terminal());
        assert!(StepStatus::Skipped.terminal());
        let gate: NewFlowStep =
            serde_json::from_value(json!({ "step_id": "gate", "kind": "approval_gate" })).unwrap();
        assert_eq!(gate.config, json!({}));
        assert_eq!(
            serde_json::to_value(ChildRef::RotationSearch("rs-1".into())).unwrap(),
            json!({ "rotation_search_id": "rs-1" })
        );
        let binding: ArtifactBinding = serde_json::from_value(json!({
            "from_step": "ablit_q8",
            "output": "private_gguf"
        }))
        .unwrap();
        assert_eq!(
            binding,
            ArtifactBinding::FromStep {
                from_step: "ablit_q8".into(),
                output: StepOutputKind::PrivateGguf
            }
        );
    }

    #[test]
    fn store_persists_flows_steps_idempotency_and_emits_feed_events() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let mut store = Store::open(dir.path()).unwrap();
        let start_cursor = store.feed_cursor().unwrap();

        let req1 = branching_stock_and_abliterated_req();
        let flow1 = Flow::from_new(&req1, None).unwrap();
        let sub1 = Submission::new("flows", "key-1", &req1).unwrap();
        store.create_flow(&flow1, Some(&sub1)).unwrap();

        assert!(matches!(
            store.replay(&sub1).unwrap(),
            Replay::Matched(ref id) if id == &flow1.id
        ));
        let conflict = Submission::new(
            "flows",
            "key-1",
            &NewFlow {
                name: Some("different".into()),
                ..req1.clone()
            },
        )
        .unwrap();
        assert!(matches!(store.replay(&conflict).unwrap(), Replay::Conflict));

        let mut req2 = req1.clone();
        req2.name = Some("second-flow".into());
        let flow2 = Flow::from_new(&req2, None).unwrap();
        store.create_flow(&flow2, None).unwrap();

        // Reload and verify order and step persistence.
        let loaded = store.flow(&flow1.id).unwrap().expect("flow1 exists");
        assert_eq!(loaded, flow1);
        assert!(store.flow("nonexistent").unwrap().is_none());

        let page1 = store.list_flows(None, 1).unwrap();
        assert_eq!(page1.len(), 1);
        assert_eq!(page1[0].id, flow2.id);
        let page2 = store.list_flows(Some(&flow2.id), 10).unwrap();
        assert_eq!(page2.len(), 1);
        assert_eq!(page2[0].id, flow1.id);

        // Update a step twice (potentially within the same millisecond) and update flow status.
        let mut step0 = loaded.steps[0].clone();
        step0.status = StepStatus::Running;
        step0.child_ref = Some(ChildRef::Conversion("conv-1".into()));
        step0.started_at_ms = Some(1000);
        store.update_flow_step(&flow1.id, &step0).unwrap();

        step0.status = StepStatus::Succeeded;
        step0.finished_at_ms = Some(2000);
        step0
            .outputs
            .insert("artifact_model_id".into(), json!("model-out-1"));
        step0.outputs.insert("sha256".into(), json!("a".repeat(64)));
        store.update_flow_step(&flow1.id, &step0).unwrap();

        store
            .update_flow_status(&flow1.id, FlowStatus::AwaitingApproval, None, None)
            .unwrap();

        let reloaded = store.flow(&flow1.id).unwrap().unwrap();
        assert_eq!(reloaded.status, FlowStatus::AwaitingApproval);
        assert_eq!(reloaded.steps[0], step0);
        assert_eq!(reloaded.steps[1].status, StepStatus::Pending);

        // Missing flow / step errors.
        assert!(store.update_flow_step("missing", &step0).is_err());
        let mut missing_step = step0.clone();
        missing_step.step_id = "missing".into();
        assert!(store.update_flow_step(&flow1.id, &missing_step).is_err());

        // Verify change-feed events emitted: created(flow1), created(flow2), updated x3.
        let crate::feed::Batch::Changes(changes) = store.feed_batch(start_cursor).unwrap() else {
            panic!("expected change batch");
        };
        let encoded: Vec<Value> = changes
            .iter()
            .map(|c| serde_json::to_value(c).unwrap())
            .collect();
        let summary: Vec<(&str, &str, &str)> = encoded
            .iter()
            .map(|v| {
                (
                    v["kind"].as_str().unwrap(),
                    v["entity_id"].as_str().unwrap(),
                    v["state"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                ("flow.created", flow1.id.as_str(), "running"),
                ("flow.created", flow2.id.as_str(), "running"),
                ("flow.updated", flow1.id.as_str(), "running"),
                ("flow.updated", flow1.id.as_str(), "running"),
                ("flow.updated", flow1.id.as_str(), "awaiting_approval"),
            ]
        );
    }

    #[test]
    fn step_idempotency_key_is_valid_and_deterministic() {
        let key1 = step_idempotency_key("01234567-89ab-cdef-0123-456789abcdef", "stock_q8");
        let key2 = step_idempotency_key("01234567-89ab-cdef-0123-456789abcdef", "stock_q8");
        let key3 = step_idempotency_key("01234567-89ab-cdef-0123-456789abcdef", "ablit_q8");
        assert_eq!(key1, key2);
        assert_ne!(key1, key3);
        assert!(crate::idempotency::valid_key(&key1));
        assert!(crate::idempotency::valid_key(&step_idempotency_key(
            "01234567-89ab-cdef-0123-456789abcdef",
            &"s".repeat(64),
        )));
    }

    #[test]
    fn preauth_gate_check_rejects_not_checked_and_zero_accepted_rounds() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let store = Store::open(dir.path()).unwrap();

        let mut req = NewFlow {
            name: Some("gate-check".into()),
            preauthorize_publish: true,
            fail_fast: true,
            steps: vec![
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &[],
                    json!({
                        "source": { "model_id": "lib-1" },
                        "format": "gguf",
                        "options": { "preset": "Q8_0" }
                    }),
                ),
                step(
                    "gate",
                    FlowStepKind::ApprovalGate,
                    &["conv"],
                    json!({ "skippable_when_preauthorized": true }),
                ),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({
                        "source": { "from_step": "conv", "output": "artifact_model_id" },
                        "repo_id": "org/model"
                    }),
                ),
            ],
        };
        let mut flow = Flow::from_new(&req, Some("vault-operator".into())).unwrap();
        let ancestors = ancestor_masks(&flow.steps);
        flow.steps[0].status = StepStatus::Succeeded;
        flow.steps[0]
            .outputs
            .insert("artifact_model_id".into(), json!("m-1"));
        flow.steps[0]
            .outputs
            .insert("sha256".into(), json!("a".repeat(64)));
        flow.steps[0]
            .outputs
            .insert("quality_status".into(), json!("not_checked"));
        let err = match preauth_gate_check(&store, &flow, 1, &ancestors) {
            Err(DispatchError::Permanent(msg)) => msg,
            Err(DispatchError::Transient(err)) => panic!("unexpected transient error: {err}"),
            Ok(()) => panic!("expected preauth_gate_check to reject not_checked"),
        };
        assert!(err.contains("not_checked"), "{err}");

        // Zero accepted rounds on an upstream rotation_search must also block pre-auth skip.
        req.steps = vec![
            step(
                "scratch",
                FlowStepKind::CreateScratch,
                &[],
                json!({ "source": { "model_id": "lib-1" } }),
            ),
            step(
                "rogue",
                FlowStepKind::RotationSearch,
                &["scratch"],
                json!({
                    "source": { "from_step": "scratch", "output": "scratch_id" },
                    "set": "refusal-screen"
                }),
            ),
            step(
                "ablit",
                FlowStepKind::Convert,
                &["rogue"],
                json!({
                    "source": { "from_step": "rogue", "output": "final_revision_id" },
                    "format": "gguf"
                }),
            ),
            step(
                "gate",
                FlowStepKind::ApprovalGate,
                &["ablit"],
                json!({ "skippable_when_preauthorized": true }),
            ),
        ];
        let mut rogue_flow = Flow::from_new(&req, Some("vault-operator".into())).unwrap();
        let rogue_anc = ancestor_masks(&rogue_flow.steps);
        rogue_flow.steps[0].status = StepStatus::Succeeded;
        rogue_flow.steps[1].status = StepStatus::Succeeded;
        rogue_flow.steps[1]
            .outputs
            .insert("accepted_rounds".into(), json!(0));
        rogue_flow.steps[2].status = StepStatus::Succeeded;
        rogue_flow.steps[2]
            .outputs
            .insert("quality_status".into(), json!("passed"));
        let err = match preauth_gate_check(&store, &rogue_flow, 3, &rogue_anc) {
            Err(DispatchError::Permanent(msg)) => msg,
            Err(DispatchError::Transient(err)) => panic!("unexpected transient error: {err}"),
            Ok(()) => panic!("expected preauth_gate_check to reject 0 accepted rounds"),
        };
        assert!(err.contains("0 rounds"), "{err}");
    }

    #[test]
    fn accepts_biprojected_abliterate_and_heretic_dags_and_preauth_check() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = Store::open(dir.path()).unwrap();

        let biproj_dir_req = NewFlow {
            name: Some("biproj-dir".into()),
            preauthorize_publish: true,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "ablit",
                    FlowStepKind::BiprojectedAbliterate,
                    &["scratch"],
                    json!({
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "direction": { "id": "dir-1", "version": 2, "layer": 12 },
                        "variant": "norm_preserving",
                        "first_layer": 8,
                        "last_layer": 24,
                        "kernel": { "shape": "gaussian", "width": 4.0, "min_weight": 0.1 },
                        "alpha": 1.0
                    }),
                ),
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &["ablit"],
                    json!({
                        "source": { "from_step": "ablit", "output": "scratch_id" },
                        "format": "gguf"
                    }),
                ),
                step(
                    "gate",
                    FlowStepKind::ApprovalGate,
                    &["conv"],
                    json!({ "skippable_when_preauthorized": true }),
                ),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({
                        "source": { "from_step": "conv", "output": "private_gguf" },
                        "repo_id": "example-org/biproj-q8"
                    }),
                ),
            ],
        };
        assert_eq!(validate_flow_dag(&biproj_dir_req), Ok(()));

        // evaluation_set mode with default variant and custom layers
        let biproj_eval_req = NewFlow {
            name: Some("biproj-eval".into()),
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "ablit",
                    FlowStepKind::BiprojectedAbliterate,
                    &["scratch"],
                    json!({
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "evaluation_set": "refusal-screen",
                        "layers": [8, 12, 16, 20],
                        "first_layer": 8,
                        "last_layer": 20,
                        "kernel": { "shape": "triangle", "peak": 12, "width": 6.0, "min_weight": 0.0 },
                        "alpha": 1.25,
                        "include_embeddings": false
                    }),
                ),
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &["ablit"],
                    json!({
                        "source": { "from_step": "ablit", "output": "scratch_id" },
                        "format": "gguf"
                    }),
                ),
            ],
        };
        assert_eq!(validate_flow_dag(&biproj_eval_req), Ok(()));

        // Heretic DAG
        let heretic_req = NewFlow {
            name: Some("heretic-release".into()),
            preauthorize_publish: true,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "heretic_step",
                    FlowStepKind::Heretic,
                    &["scratch"],
                    json!({
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "profile": "default-profile",
                        "trials": 4,
                        "trial_index": 0,
                        "seed": 42
                    }),
                ),
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &["heretic_step"],
                    json!({
                        "source": { "from_step": "heretic_step", "output": "scratch_id" },
                        "format": "gguf"
                    }),
                ),
                step(
                    "gate",
                    FlowStepKind::ApprovalGate,
                    &["conv"],
                    json!({ "skippable_when_preauthorized": true }),
                ),
            ],
        };
        assert_eq!(validate_flow_dag(&heretic_req), Ok(()));

        // Pre-auth gate check passes for both biprojected_abliterate and heretic when
        // upstream steps succeeded and convert quality_status == "passed" (no accepted_rounds required).
        let mut h_flow = Flow::from_new(&heretic_req, Some("vault-operator".into())).unwrap();
        let h_anc = ancestor_masks(&h_flow.steps);
        h_flow.steps[0].status = StepStatus::Succeeded;
        h_flow.steps[1].status = StepStatus::Succeeded;
        h_flow.steps[2].status = StepStatus::Succeeded;
        h_flow.steps[2]
            .outputs
            .insert("quality_status".into(), json!("passed"));
        assert!(preauth_gate_check(&store, &h_flow, 3, &h_anc).is_ok());

        let mut b_req = biproj_dir_req.clone();
        b_req.steps.pop(); // drop publish_hf so preauth checks gate ancestors directly
        let mut b_flow = Flow::from_new(&b_req, Some("vault-operator".into())).unwrap();
        let b_anc = ancestor_masks(&b_flow.steps);
        b_flow.steps[0].status = StepStatus::Succeeded;
        b_flow.steps[1].status = StepStatus::Succeeded;
        b_flow.steps[2].status = StepStatus::Succeeded;
        b_flow.steps[2]
            .outputs
            .insert("quality_status".into(), json!("passed"));
        assert!(preauth_gate_check(&store, &b_flow, 3, &b_anc).is_ok());

        // Serde names check for new step kinds and ChildRef::DirectionJob
        assert_eq!(
            serde_json::to_value(FlowStepKind::BiprojectedAbliterate).unwrap(),
            json!("biprojected_abliterate")
        );
        assert_eq!(
            serde_json::to_value(FlowStepKind::Heretic).unwrap(),
            json!("heretic")
        );
        assert_eq!(
            serde_json::to_value(ChildRef::DirectionJob("dir-job-1".into())).unwrap(),
            json!({ "direction_job_id": "dir-job-1" })
        );
        let scratch_binding: ArtifactBinding =
            serde_json::from_value(json!({ "scratch_id": "scr-1" })).unwrap();
        assert_eq!(
            scratch_binding,
            ArtifactBinding::Scratch {
                scratch_id: "scr-1".into()
            }
        );
    }

    #[test]
    fn rejects_invalid_biprojected_abliterate_and_heretic_configs() {
        let wrap = |kind: FlowStepKind, config: Value| NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step("s1", kind, &[], config)],
        };

        let base_biproj = || {
            json!({
                "source": { "scratch_id": "scr-1" },
                "direction": { "id": "dir-1", "version": 2, "layer": 12 },
                "variant": "norm_preserving",
                "first_layer": 8,
                "last_layer": 24,
                "kernel": { "shape": "flat", "width": 4.0, "min_weight": 0.0 },
                "alpha": 1.0
            })
        };

        // Missing both direction and evaluation_set
        let mut cfg = base_biproj();
        cfg.as_object_mut().unwrap().remove("direction");
        assert!(validate_flow_dag(&wrap(FlowStepKind::BiprojectedAbliterate, cfg)).is_err());

        // Both direction and evaluation_set
        let mut cfg = base_biproj();
        cfg["evaluation_set"] = json!("refusal-screen");
        assert!(validate_flow_dag(&wrap(FlowStepKind::BiprojectedAbliterate, cfg)).is_err());

        // Wrong direction version
        let mut cfg = base_biproj();
        cfg["direction"]["version"] = json!(1);
        assert!(validate_flow_dag(&wrap(FlowStepKind::BiprojectedAbliterate, cfg)).is_err());

        // Invalid layer bounds: first > last, last >= 4096, span >= 64
        for (first, last) in [(20, 10), (4095, 4096), (0, 64)] {
            let mut cfg = base_biproj();
            cfg["first_layer"] = json!(first);
            cfg["last_layer"] = json!(last);
            assert!(
                validate_flow_dag(&wrap(FlowStepKind::BiprojectedAbliterate, cfg)).is_err(),
                "expected ({first}, {last}) to fail"
            );
        }

        // Invalid variant
        let mut cfg = base_biproj();
        cfg["variant"] = json!("bogus");
        assert!(validate_flow_dag(&wrap(FlowStepKind::BiprojectedAbliterate, cfg)).is_err());

        // Invalid kernel width and min_weight
        for (width, min_w) in [
            (0.0, 0.0),
            (-1.0, 0.0),
            (5000.0, 0.0),
            (2.0, -0.1),
            (2.0, 1.5),
        ] {
            let mut cfg = base_biproj();
            cfg["kernel"]["width"] = json!(width);
            cfg["kernel"]["min_weight"] = json!(min_w);
            assert!(
                validate_flow_dag(&wrap(FlowStepKind::BiprojectedAbliterate, cfg)).is_err(),
                "expected kernel ({width}, {min_w}) to fail"
            );
        }

        // Invalid alpha
        for alpha in [0.0, -0.5, 4.1] {
            let mut cfg = base_biproj();
            cfg["alpha"] = json!(alpha);
            assert!(
                validate_flow_dag(&wrap(FlowStepKind::BiprojectedAbliterate, cfg)).is_err(),
                "expected alpha {alpha} to fail"
            );
        }

        // Heretic: empty profile, invalid profile, bad trials/trial_index
        for bad_cfg in [
            json!({ "source": { "model_id": "m-1" }, "profile": "" }),
            json!({ "source": { "model_id": "m-1" }, "profile": "UPPERCASE" }),
            json!({ "source": { "model_id": "m-1" }, "profile": "good-prof", "trials": 0 }),
            json!({ "source": { "model_id": "m-1" }, "profile": "good-prof", "trials": 2, "trial_index": 2 }),
            json!({ "source": { "model_id": "m-1" }, "profile": "good-prof", "host": "" }),
        ] {
            assert!(
                validate_flow_dag(&wrap(FlowStepKind::Heretic, bad_cfg.clone())).is_err(),
                "expected heretic config {bad_cfg} to fail"
            );
        }

        // ContrastiveLora: serialization, valid DAG, and invalid configs
        assert_eq!(
            serde_json::to_value(FlowStepKind::ContrastiveLora).unwrap(),
            json!("contrastive_lora")
        );
        let valid_clora_dag = NewFlow {
            name: Some("clora-e2e".into()),
            fail_fast: true,
            preauthorize_publish: false,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "m-1" } }),
                ),
                step(
                    "clora",
                    FlowStepKind::ContrastiveLora,
                    &["scratch"],
                    json!({
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "set": "refusal-tune",
                        "rank": 16,
                        "alpha": 32.0,
                        "steps": 40,
                        "learning_rate": 0.0001,
                        "kl_beta": 0.1,
                        "max_rows_per_side": 32,
                        "merge": true
                    }),
                ),
                step(
                    "conv",
                    FlowStepKind::Convert,
                    &["clora"],
                    json!({
                        "source": { "from_step": "clora", "output": "scratch_id" },
                        "format": "gguf"
                    }),
                ),
                step("gate", FlowStepKind::ApprovalGate, &["conv"], json!({})),
                step(
                    "pub",
                    FlowStepKind::PublishHf,
                    &["gate"],
                    json!({
                        "source": { "from_step": "conv", "output": "private_gguf" },
                        "repo_id": "org/clora-q8"
                    }),
                ),
            ],
        };
        assert!(
            validate_flow_dag(&valid_clora_dag).is_ok(),
            "valid contrastive_lora DAG should pass"
        );

        for bad_cfg in [
            // model_id source rejected (must be scratch_id or upstream scratch)
            json!({ "source": { "model_id": "m-1" }, "set": "refusal-tune" }),
            // invalid set name
            json!({ "source": { "scratch_id": "scr-1" }, "set": "../escape" }),
            // rank out of [4, 64]
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "rank": 2 }),
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "rank": 128 }),
            // alpha out of [1, 128]
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "alpha": 0.5 }),
            // steps out of [10, 500]
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "steps": 5 }),
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "steps": 501 }),
            // learning_rate out of (0, 1e-2]
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "learning_rate": 0.0 }),
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "learning_rate": 0.05 }),
            // kl_beta out of [0.01, 10.0]
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "kl_beta": 0.001 }),
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "kl_beta": 11.0 }),
            // max_rows_per_side out of [8, 256]
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "max_rows_per_side": 4 }),
            // invalid target_modules
            json!({ "source": { "scratch_id": "scr-1" }, "set": "refusal-tune", "target_modules": [] }),
        ] {
            assert!(
                validate_flow_dag(&wrap(FlowStepKind::ContrastiveLora, bad_cfg.clone())).is_err(),
                "expected contrastive_lora config {bad_cfg} to fail"
            );
        }
    }

    #[test]
    fn dispatch_error_classifies_5xx_as_transient_and_4xx_as_permanent() {
        assert!(matches!(
            DispatchError::from_api(ApiError(
                StatusCode::SERVICE_UNAVAILABLE,
                "vault unavailable".into()
            )),
            DispatchError::Transient(_)
        ));
        assert!(matches!(
            DispatchError::from_api(ApiError(StatusCode::CONFLICT, "blocked".into())),
            DispatchError::Permanent(_)
        ));
        assert!(matches!(
            DispatchError::from_api(ApiError(StatusCode::FORBIDDEN, "denied".into())),
            DispatchError::Permanent(_)
        ));
    }

    #[test]
    fn validates_and_rejects_export_lora_steps() {
        let valid_from_rotation = NewFlow {
            name: Some("ablit-to-lora".into()),
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![
                step(
                    "scratch",
                    FlowStepKind::CreateScratch,
                    &[],
                    json!({ "source": { "model_id": "lib-1" } }),
                ),
                step(
                    "rot",
                    FlowStepKind::RotationSearch,
                    &["scratch"],
                    json!({
                        "source": { "from_step": "scratch", "output": "scratch_id" },
                        "set": "refusal-tune"
                    }),
                ),
                step(
                    "lora",
                    FlowStepKind::ExportLora,
                    &["rot"],
                    json!({
                        "source": { "from_step": "rot", "output": "final_revision_id" },
                        "format": "both",
                        "max_rank": 32,
                        "dtype": "bf16",
                        "exact_only": true
                    }),
                ),
            ],
        };
        assert_eq!(validate_flow_dag(&valid_from_rotation), Ok(()));

        let valid_from_direct_scratch = NewFlow {
            name: None,
            preauthorize_publish: false,
            fail_fast: true,
            steps: vec![step(
                "lora",
                FlowStepKind::ExportLora,
                &[],
                json!({
                    "source": { "scratch_id": "scr-1" },
                    "format": "peft",
                    "max_rank": 16
                }),
            )],
        };
        assert_eq!(validate_flow_dag(&valid_from_direct_scratch), Ok(()));

        for bad_cfg in [
            json!({ "source": { "model_id": "lib-1" } }),
            json!({ "source": { "scratch_id": "scr-1" }, "max_rank": 0 }),
            json!({ "source": { "scratch_id": "scr-1" }, "max_rank": 1024 }),
            json!({ "source": { "scratch_id": "scr-1" }, "sha256": "not-a-digest" }),
        ] {
            let req = NewFlow {
                name: None,
                preauthorize_publish: false,
                fail_fast: true,
                steps: vec![step("lora", FlowStepKind::ExportLora, &[], bad_cfg.clone())],
            };
            assert!(
                validate_flow_dag(&req).is_err(),
                "expected export_lora config {bad_cfg} to fail"
            );
        }
    }
}
