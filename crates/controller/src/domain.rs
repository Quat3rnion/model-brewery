use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path},
    time::{SystemTime, UNIX_EPOCH},
};

pub const KINDS: &[&str] = &[
    "compare",
    brewery_worker::trace::JOB,
    brewery_worker::sensitivity::JOB,
    brewery_worker::circuit::JOB,
    brewery_worker::damage::JOB,
    brewery_worker::behavior_direction::JOB,
    "inspect",
    "plan",
    "convert",
    "verify",
    "generate",
    "evaluate",
    "baseline",
    "benchmark",
    "transfer",
    "transfer_preview",
    "cache_cleanup",
    "hf_download",
    brewery_worker::hf_download::REGISTER,
    brewery_worker::hf_download::PUBLISH,
    "weight_inspect",
    "weight_propose",
    "weight_tune",
    "weight_apply",
    brewery_worker::portable_inspect::JOB,
    brewery_worker::exl3_layer::JOB,
    brewery_worker::qsa::JOB,
    brewery_worker::imatrix::JOB,
    brewery_worker::gguf_quality::JOB,
    brewery_worker::strata::INSPECT,
    brewery_worker::strata::VERIFY,
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub host: String,
    pub path: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub available: Option<bool>,
    #[serde(
        default = "unknown_availability_reason",
        skip_serializing_if = "Option::is_none"
    )]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qsa_provenance: Option<QsaProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_status: Option<crate::conversion::QualityStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QsaProvenance {
    pub training_job_id: String,
    pub teacher_model_id: String,
    pub teacher_sha256: String,
}

fn unknown_availability_reason() -> Option<String> {
    Some("The controller has not checked this path on the worker.".into())
}

impl Model {
    // Call only after the controller has accepted the producer's receipt.
    pub fn attest_output(&mut self, artifact: &Value) {
        if artifact["path"] == self.path
            && artifact["kind"] == self.kind
            && let Some(sha256) = artifact["sha256"]
                .as_str()
                .filter(|s| brewery_worker::is_digest(s))
            && let Some(bytes) = artifact["bytes"].as_u64().filter(|&n| n > 0)
        {
            self.sha256 = Some(sha256.into());
            self.bytes = Some(bytes);
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NewModel {
    pub name: Option<String>,
    pub host: String,
    pub path: String,
    pub kind: String,
}

impl NewModel {
    pub fn validate(self) -> Result<Model, String> {
        let kind = if self.kind == "bf16-checkpoint" {
            "hf".into()
        } else {
            self.kind
        };
        let path = Path::new(&self.path);
        if self.path.len() > 4096
            || self.path.chars().any(char::is_control)
            || !path.is_absolute()
            || path.components().any(|c| matches!(c, Component::ParentDir))
            || path.file_name().is_none()
        {
            return Err("path must be an absolute worker path without parent traversal or control characters".into());
        }
        if !matches!(
            kind.as_str(),
            "gguf"
                | "hf"
                | "safetensors"
                | "hgn"
                | brewery_worker::hgn_recipe::ARCHIVE
                | "brewery-bundle"
                | "hgn-v2"
                | "ht43"
                | "gsm8k-baseline"
                | "gsm8k-predictions"
                | "gsm8k-evaluation"
                | "assets"
                | "imatrix"
                | "weight-calibration"
                | brewery_worker::imatrix::CALIBRATION
                | "ngram"
                | "vision"
                | "mtp"
                | brewery_worker::qsa::CORPUS
                | brewery_worker::qsa::INDEXER
                | brewery_worker::strata::KIND
                | brewery_worker::portable_inspect::KIND
                | "lora"
                | "lora-gguf"
        ) {
            return Err("unknown model or input kind".into());
        }
        if kind == brewery_worker::strata::KIND && !brewery_worker::strata::source(&kind, path) {
            return Err("STRATA registration requires a .strata path".into());
        }
        let name = self
            .name
            .unwrap_or_else(|| path.file_name().unwrap().to_string_lossy().into_owned());
        check_name(&name)?;
        Ok(Model {
            id: id(),
            name,
            host: self.host,
            path: self.path,
            kind,
            sha256: None,
            bytes: None,
            available: None,
            reason: unknown_availability_reason(),
            job_id: None,
            qsa_provenance: None,
            quality_status: None,
            quality_reason: None,
        })
    }
}

#[derive(Serialize, Deserialize)]
pub struct Prompt {
    pub id: String,
    pub name: String,
    pub text: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NewPrompt {
    pub name: String,
    pub text: String,
}

impl NewPrompt {
    pub fn validate(self) -> Result<Prompt, String> {
        self.validate_with_id(id())
    }

    pub fn validate_with_id(self, id: String) -> Result<Prompt, String> {
        check_name(&self.name)?;
        check_prompt(&self.text)?;
        Ok(Prompt {
            id,
            name: self.name,
            text: self.text,
        })
    }
}

#[derive(Debug, Serialize, Deserialize, Copy, Clone, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl State {
    pub fn key(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
    pub fn terminal(self) -> bool {
        !matches!(self, Self::Queued | Self::Running)
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Job {
    #[serde(default, skip_serializing_if = "crate::gguf::Format::is_hgn")]
    pub format: crate::gguf::Format,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_revision: Option<String>,
    pub id: String,
    pub kind: String,
    pub host: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_host: Option<String>,
    #[serde(default)]
    pub pool_slot: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_slot: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "brewery_worker::resources::Limits::is_empty"
    )]
    pub dispatch_resources: brewery_worker::resources::Limits,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub local_edit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_editor: Option<uuid::Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directory_revision: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scratch_job: bool,
    pub state: State,
    pub progress: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress_detail: Option<ProgressDetail>,
    pub input_ids: Vec<String>,
    pub options: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_id: Option<String>,
    pub cancel_requested: bool,
    pub has_result: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The stable cause of a failed job, when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    pub created_at: u64,
    pub updated_at: u64,
    /// Time of the first dispatch. Null for a job that did not start, and for
    /// a job stored before the controller recorded it.
    #[serde(default)]
    pub started_at: Option<u64>,
    #[serde(default)]
    pub finished_at: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum ProgressUnit {
    Bytes,
    Items,
    Tokens,
    Questions,
    Suites,
    Files,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct ThreadActivity {
    slot: u8,
    task: String,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ProgressDetail {
    phase: String,
    unit: ProgressUnit,
    completed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    current_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    files_completed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    files_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_index: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    threads: Vec<ThreadActivity>,
    updated_at_ms: u64,
}

impl ProgressDetail {
    /// Ordered staging position. A later value shows that staging advanced.
    pub(crate) fn position(&self) -> (Option<u64>, Option<u64>, u64) {
        (self.input_index, self.files_completed, self.completed)
    }

    pub fn from_worker(raw: &serde_json::value::RawValue) -> Option<Self> {
        if raw.get().len() > 4096 {
            return None;
        }
        let detail: Self = serde_json::from_str(raw.get()).ok()?;
        let phase = detail.phase.as_bytes();
        (phase.len() <= 64
            && phase.first().is_some_and(u8::is_ascii_lowercase)
            && phase
                .iter()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
            && detail.updated_at_ms > 0
            && detail.threads.len() <= 16
            && detail.threads.windows(2).all(|rows| rows[0].slot < rows[1].slot)
            && detail.threads.iter().all(|row| (1..=64).contains(&row.slot)
                && !row.task.trim().is_empty() && row.task.len() <= 96
                && !matches!(row.task.as_str(), "." | "..")
                && !row.task.contains(['/', '\\'])
                && !row.task.chars().any(|c| c.is_control() || matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')))
            && detail.total.is_none_or(|total| detail.completed <= total)
            && detail
                .files_completed
                .zip(detail.files_total)
                .is_none_or(|(done, total)| done <= total)
            && detail.input_count != Some(0)
            && detail.input_index.is_none_or(|index| {
                index > 0 && detail.input_count.is_none_or(|count| index <= count)
            })
            && detail.current_file.as_deref().is_none_or(|name| {
                !name.trim().is_empty()
                    && name.len() <= 255
                    && !matches!(name, "." | "..")
                    && !name.contains(['/', '\\'])
                    && !name.chars().any(char::is_control)
            }))
        .then_some(detail)
    }

    pub fn same_measurement(&self, other: &Self) -> bool {
        self.phase == other.phase
            && self.unit == other.unit
            && self.completed == other.completed
            && self.total == other.total
            && self.current_file == other.current_file
            && self.files_completed == other.files_completed
            && self.files_total == other.files_total
            && self.input_index == other.input_index
            && self.input_count == other.input_count
            && self.threads == other.threads
    }
}

#[derive(Serialize, Deserialize)]
pub struct Envelope {
    pub kind: String,
    // Library metadata is not a worker input or an attestation of current data.
    #[serde(serialize_with = "serialize_worker_inputs")]
    pub inputs: Vec<Model>,
    pub options: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub scratch_pins: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heretic_runs: Option<std::path::PathBuf>,
    // Pin a previously verified HF publication without forwarding unrelated
    // Library metadata or letting job options supply the pin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qsa_teacher_sha256: Option<String>,
    // Library identity at registration admission, not a worker input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_register_input_sha256: Option<String>,
}

fn serialize_worker_inputs<S: serde::Serializer>(
    inputs: &[Model],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Input<'a> {
        id: &'a str,
        name: &'a str,
        host: &'a str,
        path: &'a str,
        kind: &'a str,
    }
    serializer.collect_seq(inputs.iter().map(|model| Input {
        id: &model.id,
        name: &model.name,
        host: &model.host,
        path: &model.path,
        kind: &model.kind,
    }))
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NewJob {
    pub kind: String,
    pub host: Option<String>,
    #[serde(default)]
    pub input_ids: Vec<String>,
    #[serde(default)]
    pub options: Map<String, Value>,
    pub prompt_id: Option<String>,
    pub prompt: Option<String>,
}

impl NewJob {
    pub(crate) fn with_options(mut self, options: Map<String, Value>) -> Self {
        self.options = options;
        self
    }
}

#[derive(Serialize, Deserialize)]
pub struct Event {
    pub at: u64,
    pub state: State,
    pub progress: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl From<&Job> for Event {
    fn from(job: &Job) -> Self {
        Self {
            at: job.updated_at,
            state: job.state,
            progress: job.progress.clone(),
            error: job.error.clone(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Host {
    #[serde(skip)]
    pub local_edit: bool,
    #[serde(skip)]
    pub remote_editor: Option<uuid::Uuid>,
    #[serde(skip)]
    pub(crate) provision_binding: Option<String>,
    #[serde(skip)]
    pub(crate) denied_job_kinds: BTreeSet<String>,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub gguf_quality_required: bool,
    #[serde(skip)]
    pub(crate) hf_generate_enabled: bool,
    pub capabilities: BTreeMap<String, bool>,
    #[serde(skip)]
    pub(crate) pending_capabilities: BTreeSet<String>,
    pub component_cpu_only: bool,
    pub reasons: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub runtime_engine_versions: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub capability_reasons: BTreeMap<String, Reason>,
    pub baseline_sources: Vec<BaselineSource>,
    pub benchmark_targets: Vec<BenchmarkChoice>,
    pub benchmarks: Vec<BenchmarkChoice>,
    pub quantization_pool: bool,
    pub quantization_backends: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub scheduling_paused: bool,
    /// What an answer check would run on now, `cpu` or `gpu: name`. Absent
    /// when the offline runtime probe has not said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_device: Option<String>,
    #[serde(default)]
    pub resource_bounds: Option<brewery_worker::resources::Bounds>,
    #[serde(default)]
    pub resources: brewery_worker::resources::Limits,
    /// Set when this worker's configuration or saved policy is unusable.
    /// An excluded worker receives no work; every other worker continues.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excluded_reason: Option<String>,
}

impl Host {
    pub(crate) fn exclude(&mut self, reason: String) {
        for (kind, enabled) in &mut self.capabilities {
            *enabled = false;
            self.reasons.insert(kind.clone(), reason.clone());
        }
        self.pending_capabilities.clear();
        self.runtime_engine_versions.clear();
        self.excluded_reason = Some(reason);
    }
}

/// Static routes under `/api/settings/` take these names. A host with one of
/// them could never save its settings.
pub(crate) fn reserved_host_id(id: &str) -> bool {
    matches!(id, "hf-tokens" | "hf-token" | "agent-provider")
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct Reason {
    pub text: String,
    pub fix_anchor: String,
}

impl Reason {
    pub fn link(text: &str, fix_anchor: &str) -> Self {
        Self {
            text: text.into(),
            fix_anchor: fix_anchor.into(),
        }
    }

    /// Name a control that exists. `section` is a key that the Settings page
    /// opens: "evaluation", "policy", "directories", "weights" or "runtimes".
    pub fn settings(host: &Host, section: &str, action: &str) -> Self {
        if section == "evaluation" {
            return Self {
                text: format!(
                    "{action} in Settings > Evaluation configuration for {}.",
                    host.name
                ),
                fix_anchor: format!("#/settings/evaluation?host={}", host.id),
            };
        }
        let control = |label| format!("Host controls > {} > {label}", host.name);
        let label = match section {
            "runtimes" => "Runtime enrollment".into(),
            "directories" => control("Model directories"),
            "weights" => control("Weight editing"),
            _ => control("Admission and resource limits"),
        };
        Self {
            text: format!("{action} in Settings > Infrastructure > {label}."),
            fix_anchor: Self::host_anchor(host, section),
        }
    }

    /// For a blocker that the workbench cannot repair: `text` states what is
    /// missing, and the link shows the host's controls.
    pub fn host_link(host: &Host, text: &str) -> Self {
        Self::link(text, &Self::host_anchor(host, "policy"))
    }

    fn host_anchor(host: &Host, section: &str) -> String {
        format!(
            "#/settings/infrastructure?host={}&section={section}",
            host.id
        )
    }
}

pub(crate) const GGUF_QUALITY_READY: &str = "gguf_quality_ready";
pub(crate) const INDEXED_GGUF_QUALITY_READY: &str = "indexed_gguf_quality_ready";
pub(crate) const INDEXED_HF_GENERATE: &str = "indexed_hf_generate";
pub(crate) const INDEXED_GGUF_GENERATE: &str = "indexed_gguf_generate";

pub(crate) fn quality_capability(indexed: bool) -> &'static str {
    if indexed {
        INDEXED_GGUF_QUALITY_READY
    } else {
        GGUF_QUALITY_READY
    }
}

pub(crate) fn offline_capability(kind: &str, indexed: bool) -> Option<&'static str> {
    if indexed {
        (kind == "hf").then_some(INDEXED_HF_GENERATE)
    } else {
        brewery_worker::runtime_eval::capability(kind)
    }
}

pub(crate) fn offline_route(job: &Job, envelope: &Envelope, host: &Host) -> Option<&'static str> {
    let input = envelope.inputs.first()?;
    let indexed = !envelope.scratch_pins.is_empty();
    let capability = offline_capability(&input.kind, indexed)?;
    (host.id == job.host
        && input.host == host.id
        && !host.scheduling_paused
        && !host.denied_job_kinds.contains(&job.kind)
        && (input.kind != "hf" || host.hf_generate_enabled)
        && host.capabilities.get(brewery_worker::hy4::CAPABILITY) != Some(&true)
        && host.capabilities.get(brewery_worker::hy4::ENCODE) != Some(&true)
        && (!indexed || job.remote_editor.is_some() && host.remote_editor == job.remote_editor))
        .then_some(capability)
}

impl Host {
    pub(crate) fn has_offline_inference(&self) -> bool {
        use brewery_worker::runtime_eval::{GGUF, HF};
        [GGUF, HF, INDEXED_HF_GENERATE]
            .iter()
            .any(|key| self.capabilities.get(*key) == Some(&true))
    }

    pub fn capability_reason(&self, kind: &str) -> Reason {
        let detail = self.reasons.get(kind);
        if let Some(reason) = self.capability_reasons.get(kind)
            && detail == Some(&reason.text)
        {
            return reason.clone();
        }
        let detail = detail.map(|detail| detail.trim_end_matches('.'));
        let prefixed = |mut reason: Reason| {
            if let Some(detail) = detail {
                reason.text = format!("{detail}. {}", reason.text);
            }
            reason
        };
        match detail {
            Some("Disabled by infrastructure job policy") => prefixed(Reason::settings(
                self,
                "policy",
                &format!("Allow {kind} jobs"),
            )),
            Some("Disabled by infrastructure administration") => prefixed(Reason::settings(
                self,
                "runtimes",
                &format!("Enable the {kind} runtime"),
            )),
            // The worker type cannot do this job. There is nothing to set.
            Some(detail) if detail.starts_with("Dedicated") => {
                Reason::host_link(self, &format!("{detail}."))
            }
            _ if kind.starts_with("weight_") => prefixed(Reason::settings(
                self,
                "weights",
                "Set up the weight editor",
            )),
            _ => {
                let missing = match kind {
                    "benchmark" if self.benchmark_targets.is_empty() => "a benchmark target".into(),
                    "benchmark" if self.benchmarks.is_empty() => "a benchmark suite".into(),
                    "generate" | "evaluate" => "the Halogen runtime".into(),
                    "baseline" => "the baseline runtime".into(),
                    _ => format!("the {kind} runtime"),
                };
                prefixed(Reason::host_link(
                    self,
                    &format!(
                        "{} needs {missing} on the worker and in the controller configuration. This page cannot add it.",
                        self.name
                    ),
                ))
            }
        }
    }

    pub fn refresh_capability_reasons(&mut self) {
        self.capability_reasons = self
            .capabilities
            .iter()
            .filter(|&(_, enabled)| !enabled)
            .map(|(kind, _)| (kind.clone(), self.capability_reason(kind)))
            .collect();
    }

    pub fn effective_resources(&self) -> brewery_worker::resources::Limits {
        brewery_worker::resources::Limits {
            concurrency: Some(if self.quantization_pool {
                self.resources.concurrency.unwrap_or(1)
            } else {
                1
            }),
            disk_reserve_bytes: if self.id == crate::backend_hf::ID {
                Some(16 << 30)
            } else {
                self.resources.disk_reserve_bytes
            },
            ..self.resources
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct BaselineSource {
    pub id: String,
    #[serde(default)]
    pub label: Option<String>,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkChoice {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

fn valid_benchmark_id(id: &str) -> bool {
    let alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    !id.is_empty()
        && id.len() <= 64
        && alnum(id.as_bytes()[0])
        && id.bytes().all(|b| alnum(b) || matches!(b, b'-' | b'_'))
}

fn benchmark_choices(config: &Value, key: &str) -> Result<Vec<BenchmarkChoice>, String> {
    let choices: Vec<BenchmarkChoice> = config
        .get(key)
        .map(|v| serde_json::from_value(v.clone()))
        .transpose()
        .map_err(|e| format!("invalid {key}: {e}"))?
        .unwrap_or_default();
    let mut ids = BTreeSet::new();
    for choice in &choices {
        if !valid_benchmark_id(&choice.id) || !ids.insert(&choice.id) {
            return Err(format!("invalid or duplicate ID in {key}"));
        }
        if let Some(label) = &choice.label {
            check_name(label)?;
        }
    }
    Ok(choices)
}

impl Host {
    pub fn from_config(id: &str, config: &Value) -> Result<Self, String> {
        if !valid_token(id)
            || id == "auto"
            || reserved_host_id(id)
            || id.contains(':')
            || !id.as_bytes()[0].is_ascii_alphanumeric()
            || !config.is_object()
        {
            return Err(format!("invalid dispatch host: {id}"));
        }
        let mut options: BTreeMap<String, bool> = config
            .get("capabilities")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| format!("invalid {id} capabilities: {e}"))?
            .unwrap_or_default();
        let mut reasons: BTreeMap<String, String> = config
            .get("reasons")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| format!("invalid {id} reasons: {e}"))?
            .unwrap_or_default();
        let benchmark_targets = benchmark_choices(config, "benchmark_targets")?;
        let benchmarks = benchmark_choices(config, "benchmarks")?;
        let benchmark_configured = !benchmark_targets.is_empty() && !benchmarks.is_empty();
        let mut capabilities = BTreeMap::<String, bool>::new();
        for (capability, reason) in [
            (
                brewery_worker::qwen4_direction::CAPABILITY,
                "Configure the pinned Qwen4 CPU runtime and reviewed contrast on the source worker",
            ),
            (
                "weight_visual",
                "Visual weight reads are not configured on this worker",
            ),
            (
                "weight_hgn",
                "Native HGN weight jobs are not configured on this worker",
            ),
            (
                brewery_worker::hgn_edit::JOB,
                "Private native HGN edits are not configured on this worker",
            ),
            (
                "weight_packed",
                "Packed weight jobs are not configured on this worker",
            ),
            (
                "weight_safetensors",
                "SafeTensors weight jobs are not configured on this worker",
            ),
        ] {
            let enabled = options.remove(capability).unwrap_or(false)
                && (capability != brewery_worker::hgn_edit::JOB
                    || (config["local"] != true && config["ssh"].as_str().is_some()));
            capabilities.insert(capability.into(), enabled);
            if !enabled {
                reasons
                    .entry(capability.into())
                    .or_insert_with(|| reason.into());
            }
        }
        for capability in [
            "gguf_output",
            "gguf_hf_output",
            crate::gguf::STANDALONE_CAPABILITY,
            crate::gguf::ROCMFPX_CAPABILITY,
            crate::gguf::LAYER_RECIPE_CAPABILITY,
        ] {
            let enabled = options.remove(capability).unwrap_or(false)
                && (capability == "gguf_output" || capabilities.get("gguf_output") == Some(&true));
            capabilities.insert(capability.into(), enabled);
            if !enabled {
                reasons.entry(capability.into()).or_insert_with(|| {
                    "GGUF output is not configured for this source on this worker".into()
                });
            }
        }
        for capability in [
            brewery_worker::runtime_eval::GGUF,
            brewery_worker::runtime_eval::HF,
        ] {
            let enabled = options.remove(capability).unwrap_or(false);
            capabilities.insert(capability.into(), enabled);
            if !enabled {
                reasons.entry(capability.into()).or_insert_with(|| {
                    "Configure the pinned CPU generation runtime on this worker".into()
                });
            }
        }
        let native = brewery_worker::hgn_recipe::CAPABILITY;
        let native_enabled = options.remove(native).unwrap_or(false) && config["local"] == true;
        capabilities.insert(native.into(), native_enabled);
        if !native_enabled {
            reasons.entry(native.into()).or_insert_with(|| {
                "Native HT3/HT4 layer recipes require a configured local source worker".into()
            });
        }
        let custom_profiles = options.remove("custom_profiles").unwrap_or(false);
        capabilities.insert("custom_profiles".into(), custom_profiles);
        if !custom_profiles {
            reasons
                .entry("custom_profiles".into())
                .or_insert_with(|| "Custom profiles are not configured on this worker".into());
        }
        let convert_components = options.remove("convert_components").unwrap_or(false);
        let component_cpu_only = config
            .get("component_cpu_only")
            .map(|value| value.as_bool().ok_or("component_cpu_only must be a bool"))
            .transpose()?
            .unwrap_or(false);
        capabilities.insert("convert_components".into(), convert_components);
        if !convert_components {
            reasons
                .entry("convert_components".into())
                .or_insert_with(|| {
                    "HF component overrides require a separately configured component worker".into()
                });
        }
        let strata_writer = options.remove("strata_writer").unwrap_or(false);
        capabilities.insert("strata_writer".into(), strata_writer);
        if !strata_writer {
            reasons.entry("strata_writer".into()).or_insert_with(|| {
                "STRATA conversion requires the pinned Balanced writer on this worker".into()
            });
        }
        for &kind in KINDS {
            let opt_in = matches!(
                kind,
                "generate"
                    | "evaluate"
                    | "baseline"
                    | "benchmark"
                    | "hf_download"
                    | brewery_worker::hf_download::REGISTER
                    | brewery_worker::hf_download::PUBLISH
                    | brewery_worker::trace::JOB
                    | brewery_worker::sensitivity::JOB
                    | brewery_worker::circuit::JOB
                    | brewery_worker::damage::JOB
                    | brewery_worker::behavior_direction::JOB
                    | brewery_worker::exl3_layer::JOB
                    | brewery_worker::qsa::JOB
                    | brewery_worker::imatrix::JOB
                    | brewery_worker::gguf_quality::JOB
                    | brewery_worker::strata::INSPECT
                    | brewery_worker::strata::VERIFY
                    | brewery_worker::portable_inspect::JOB
            ) || crate::weights::is_kind(kind);
            let enabled = options.remove(kind).unwrap_or(!opt_in)
                && (kind != "benchmark" || benchmark_configured);
            capabilities.insert(kind.into(), enabled);
            if !enabled {
                reasons.entry(kind.into()).or_insert_with(|| {
                    if kind == "benchmark" {
                        "Configure benchmark targets and suites and opt in on this worker"
                    } else if matches!(kind, "hf_download" | brewery_worker::hf_download::REGISTER | brewery_worker::hf_download::PUBLISH) {
                        "Configure Hugging Face jobs and opt in on this worker"
                    } else if kind == brewery_worker::trace::JOB {
                        "Configure a pinned CPU trace runtime and opt in on this worker"
                    } else if matches!(kind, brewery_worker::sensitivity::JOB | brewery_worker::damage::JOB) {
                        "Configure pinned Lanternfish sensitivity and opt in on this worker"
                    } else if kind == brewery_worker::circuit::JOB {
                        "Configure the pinned CPU Lanternfish gradient runtime and opt in on this worker"
                    } else if kind == brewery_worker::behavior_direction::JOB {
                        "Configure the verified contrast cache and a pinned CPU trace runtime"
                    } else if kind == brewery_worker::exl3_layer::JOB {
                        "Configure a native EXL3 helper and opt in on this worker"
                    } else if kind == brewery_worker::qsa::JOB {
                        "Configure and verify the QSA GPU runtime and opt in on this worker"
                    } else if kind == brewery_worker::imatrix::JOB {
                        "Configure the pinned CPU importance-matrix collector and opt in on this worker"
                    } else if kind == brewery_worker::gguf_quality::JOB {
                        "Configure pinned CPU llama-perplexity and a held-out corpus on this worker"
                    } else if brewery_worker::strata::job(kind) {
                        "Install the STRATA reader and opt in on the source worker"
                    } else if kind == brewery_worker::portable_inspect::JOB {
                        "Configure the portable weight inspector and opt in on the source worker"
                    } else if crate::weights::is_kind(kind) {
                        "Weight editing is not configured on this worker"
                    } else if opt_in {
                        "Enable this workflow after configuring its evaluator on the worker"
                    } else {
                        "Disabled by the controller configuration"
                    }
                    .into()
                });
            }
        }
        let gguf_quality_required = capabilities[brewery_worker::gguf_quality::JOB];
        for (capability, reason) in [
            (
                GGUF_QUALITY_READY,
                "The worker's GGUF quality runtime probe has not run",
            ),
            (INDEXED_GGUF_GENERATE, "No verified editor is active"),
            (INDEXED_HF_GENERATE, "No verified editor is active"),
            (INDEXED_GGUF_QUALITY_READY, "No verified editor is active"),
        ] {
            capabilities.insert(capability.into(), false);
            reasons.insert(capability.into(), reason.into());
        }
        let hy4 = options
            .remove(brewery_worker::hy4::CAPABILITY)
            .unwrap_or(false);
        let hy4_encode = options.remove(brewery_worker::hy4::ENCODE).unwrap_or(false);
        if hy4 && hy4_encode {
            return Err("Hy4 plan and encode require separate workers".into());
        }
        if hy4 || hy4_encode {
            for (capability, enabled) in &mut capabilities {
                if capability != if hy4 { "plan" } else { "convert" } {
                    *enabled = false;
                    reasons.insert(
                        capability.clone(),
                        "Dedicated Hy4 worker does not support this operation".into(),
                    );
                }
            }
        }
        let hf_generate_enabled = capabilities[brewery_worker::runtime_eval::HF];
        capabilities.insert(brewery_worker::hy4::CAPABILITY.into(), hy4);
        capabilities.insert(brewery_worker::hy4::ENCODE.into(), hy4_encode);
        if !hy4_encode {
            reasons
                .entry(brewery_worker::hy4::ENCODE.into())
                .or_insert_with(|| "Hy4 gate encoding is not configured on this worker".into());
        }
        if !hy4 {
            reasons
                .entry(brewery_worker::hy4::CAPABILITY.into())
                .or_insert_with(|| {
                    "Hy4 metadata-only planning is not configured on this worker".into()
                });
        }
        for capability in [brewery_worker::heretic::RUN, "exl3_gpu_queue"] {
            if let Some(enabled) = options.remove(capability) {
                capabilities.insert(capability.into(), enabled);
            }
        }
        let name = config
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or(id)
            .to_owned();
        check_name(&name)?;
        let baseline_sources: Vec<BaselineSource> = config
            .get("baseline_sources")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| format!("invalid {id} baseline_sources: {e}"))?
            .unwrap_or_default();
        for source in &baseline_sources {
            if !valid_token(&source.id) {
                return Err(format!("invalid {id} baseline source ID"));
            }
            if let Some(label) = &source.label {
                check_name(label)?;
            }
        }
        let quantization_pool = config
            .get("quantization_pool")
            .map(|v| v.as_bool().ok_or("quantization_pool must be a bool"))
            .transpose()?
            .unwrap_or(false);
        if hy4_encode && quantization_pool {
            return Err("Dedicated Hy4 encoding does not accept pool scheduling".into());
        }
        let resource_bounds = if id == crate::backend_hf::ID
            || config.get("resource_bounds").is_some_and(Value::is_null)
        {
            None
        } else {
            let mut bounds: brewery_worker::resources::Bounds = config
                .get("resource_bounds")
                .map(|value| serde_json::from_value(value.clone()))
                .transpose()
                .map_err(|e| format!("invalid {id} resource_bounds: {e}"))?
                .unwrap_or_else(|| brewery_worker::resources::Bounds::standard(quantization_pool));
            if !quantization_pool && bounds.concurrency.is_some() {
                return Err("concurrency control requires a quantization-pool host".into());
            }
            // Non-pool scheduling remains globally exclusive.
            if !quantization_pool {
                bounds.concurrency = None;
            }
            bounds
                .check_ranges()
                .map_err(|e| format!("invalid {id} resource_bounds: {e}"))?;
            Some(bounds)
        };
        let quantization_backends: BTreeMap<String, Vec<String>> = config
            .get("quantization_backends")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| format!("invalid {id} quantization_backends: {e}"))?
            .unwrap_or_default();
        for (key, values) in &quantization_backends {
            if !matches!(key.as_str(), "ht" | "i4r" | "q4cp")
                || values.iter().any(|s| !valid_token(s))
            {
                return Err(format!("invalid {id} quantization backend allowlist"));
            }
        }
        Ok(Self {
            local_edit: false,
            remote_editor: None,
            provision_binding: None,
            denied_job_kinds: BTreeSet::new(),
            id: id.into(),
            name,
            gguf_quality_required,
            hf_generate_enabled,
            capabilities,
            pending_capabilities: BTreeSet::new(),
            component_cpu_only,
            reasons,
            capability_reasons: BTreeMap::new(),
            runtime_engine_versions: BTreeMap::new(),
            baseline_sources,
            benchmark_targets,
            benchmarks,
            quantization_pool,
            quantization_backends,
            answer_device: None,
            scheduling_paused: false,
            resource_bounds,
            resources: Default::default(),
            excluded_reason: None,
        })
    }

    pub fn check_benchmark(&self, options: &Map<String, Value>) -> Result<(), String> {
        let target = options.get("benchmark_target").and_then(Value::as_str);
        let suites = options.get("benchmarks").and_then(Value::as_array);
        let (Some(target), Some(suites)) = (target, suites) else {
            return Err("benchmark options require benchmark_target and a benchmarks array".into());
        };
        if options.len() != 2 {
            return Err("benchmark options only accept benchmark_target and benchmarks".into());
        }
        if !valid_benchmark_id(target) || !(1..=8).contains(&suites.len()) {
            return Err("benchmark requires a lowercase target ID and 1–8 benchmark IDs".into());
        }
        if !self
            .benchmark_targets
            .iter()
            .any(|entry| entry.id == target)
        {
            return Err("benchmark_target is not configured on this host".into());
        }
        let mut selected = BTreeSet::new();
        for suite in suites {
            let Some(id) = suite.as_str().filter(|id| valid_benchmark_id(id)) else {
                return Err("benchmarks must contain lowercase benchmark IDs".into());
            };
            if !selected.insert(id) {
                return Err("benchmark IDs must be distinct".into());
            }
            if !self.benchmarks.iter().any(|entry| entry.id == id) {
                return Err("a benchmark ID is not configured on this host".into());
            }
        }
        Ok(())
    }

    fn conversion_backend_blocker(&self, options: &Map<String, Value>) -> Option<Reason> {
        self.quantization_backends
            .iter()
            .find_map(|(encoder, backends)| {
                // If the request omits the backend, the worker supplies its default.
                let backend = options.get(&format!("{encoder}_backend"))?.as_str();
                (!backends
                    .iter()
                    .any(|allowed| Some(allowed.as_str()) == backend))
                .then(|| {
                    let backend = backend.unwrap_or("requested");
                    Reason::link(
                        &format!(
                            "Select another backend for {encoder}. The controller configuration does not allow {backend} on {}.",
                            self.name
                        ),
                        "#/convert",
                    )
                })
            })
    }
}

pub fn input_blocker(job: &Job, envelope: &Envelope, hosts: &[Host]) -> Option<Reason> {
    hosts.iter().find_map(|host| {
        let source = envelope.inputs.iter().any(|input| input.host == host.id);
        if source && host.scheduling_paused {
            return Some(Reason::settings(
                host,
                "policy",
                "Resume job scheduling for the input worker",
            ));
        }
        if envelope.options.contains_key(brewery_worker::hy4::OPTION) {
            return None;
        }
        let hy4_encode = host.capabilities.get(brewery_worker::hy4::ENCODE) == Some(&true);
        let hy4_plan = host.capabilities.get(brewery_worker::hy4::CAPABILITY) == Some(&true);
        let remote_edit = crate::weights::is_kind(&job.kind)
            && host.id == job.host
            && job.remote_editor.is_some()
            && host.remote_editor == job.remote_editor;
        if (hy4_encode && (source || host.id == job.host)) || (source && hy4_plan && !remote_edit) {
            return Some(Reason::host_link(
                host,
                "Use a worker that is not dedicated to Hy4.",
            ));
        }
        None
    })
}

pub fn conversion_candidate_blocker(
    host: &Host,
    job: &Job,
    envelope: &Envelope,
    hosts: &[Host],
) -> Option<Reason> {
    let inputs = &envelope.inputs;
    let source = inputs.first();
    if job.host == "auto" {
        if hosts.iter().any(|host| host.quantization_pool) {
            if !host.quantization_pool {
                return Some(Reason::settings(
                    host,
                    "runtimes",
                    "Add this worker to the conversion pool (dispatch file, or pool membership)",
                ));
            }
        } else if source.is_none_or(|source| source.host != host.id) {
            return Some(Reason::link(
                "Select the source worker or configure a conversion pool in Settings.",
                "#/settings/infrastructure",
            ));
        }
        if host.capabilities.get(brewery_worker::hy4::ENCODE) == Some(&true) {
            return Some(Reason::host_link(
                host,
                "Use a worker that is not dedicated to Hy4.",
            ));
        }
    }
    if let Some(reason) = &host.excluded_reason {
        return Some(Reason::link(reason, "#/settings/infrastructure"));
    }
    if host.scheduling_paused {
        return Some(Reason::settings(host, "policy", "Resume job scheduling"));
    }
    if !host.capabilities["convert"] {
        return Some(host.capability_reason("convert"));
    }
    host.conversion_backend_blocker(&job.options)
        .or_else(|| conversion_input_blocker(host, job, envelope))
}

fn conversion_input_blocker(host: &Host, job: &Job, envelope: &Envelope) -> Option<Reason> {
    let inputs = &envelope.inputs;
    let source = inputs.first();
    let local = || inputs.iter().all(|input| input.host == host.id);
    let capability = |kind: &str| (!host.capabilities[kind]).then(|| host.capability_reason(kind));
    let local_inputs = || {
        (!local())
            .then(|| Reason::link("Select the worker that holds the input files.", "#/library"))
    };
    if envelope
        .options
        .get("output_format")
        .and_then(Value::as_str)
        == Some(brewery_worker::hgn_recipe::FORMAT)
    {
        return capability(brewery_worker::hgn_recipe::CAPABILITY).or_else(local_inputs);
    }
    if envelope
        .options
        .get("output_format")
        .and_then(Value::as_str)
        == Some(brewery_worker::strata::FORMAT)
    {
        return capability("strata_writer").or_else(local_inputs);
    }
    if !job.format.is_hgn() {
        return capability("gguf_output")
            .or_else(|| {
                envelope
                    .options
                    .contains_key("layer_recipe")
                    .then(|| capability(crate::gguf::LAYER_RECIPE_CAPABILITY).or_else(local_inputs))
                    .flatten()
            })
            .or_else(|| match envelope.options.get("encoder_family") {
                None => None,
                Some(family) if family == "rocmfpx" => capability(crate::gguf::ROCMFPX_CAPABILITY),
                Some(_) => Some(Reason::link(
                    "Select a supported GGUF encoder.",
                    "#/convert",
                )),
            })
            .or_else(|| match source.map(|source| source.kind.as_str()) {
                Some("hf") => capability("gguf_hf_output"),
                Some("safetensors") => {
                    capability(crate::gguf::STANDALONE_CAPABILITY).or_else(local_inputs)
                }
                Some("gguf") => None,
                _ => Some(Reason::link(
                    "Select a GGUF, HF or standalone SafeTensors source.",
                    "#/library",
                )),
            });
    }
    let needs_components = source.is_some_and(|source| source.kind == "hf")
        && match job.kind.as_str() {
            "inspect" | "plan" | "convert" => inputs.len() > 1,
            "verify" => inputs.len() > 2,
            _ => false,
        };
    if needs_components && let Some(reason) = capability("convert_components") {
        return Some(reason);
    }
    if job.profile_revision.is_some()
        && let Some(reason) = capability("custom_profiles")
    {
        return Some(reason);
    }
    (host.component_cpu_only
        && matches!(job.kind.as_str(), "inspect" | "plan" | "convert" | "verify")
        && [
            "ht_backend",
            "i4r_backend",
            "q4cp_backend",
            "decode_backend",
        ]
        .iter()
        .any(|key| job.options.get(*key).is_some_and(|v| v != "cpu")))
    .then(|| cpu_conversion_reason(host))
}

pub fn cpu_conversion_reason(host: &Host) -> Reason {
    Reason::link(
        &format!(
            "Select CPU backends or select another worker. {} uses CPU backends only.",
            host.name
        ),
        "#/convert",
    )
}

pub const SIMPLE_WORKFLOWS: &[&str] = &[
    "compare",
    "generate",
    "baseline",
    "evaluate",
    "benchmark",
    "transfer",
    "transfer_preview",
    brewery_worker::qsa::JOB,
    brewery_worker::strata::INSPECT,
    brewery_worker::strata::VERIFY,
];

pub fn standard_job_host_blocker(host: &Host, kind: &str) -> Option<Reason> {
    if !host.capabilities[kind] {
        Some(host.capability_reason(kind))
    } else if host.scheduling_paused {
        Some(Reason::settings(host, "policy", "Resume job scheduling"))
    } else if host.capabilities.get(brewery_worker::hy4::CAPABILITY) == Some(&true)
        || host.capabilities.get(brewery_worker::hy4::ENCODE) == Some(&true)
    {
        Some(Reason::host_link(
            host,
            "Use a worker that is not dedicated to Hy4.",
        ))
    } else {
        None
    }
}

pub fn manual_registration_blocker(host: &str, kind: &str) -> Option<Reason> {
    if kind == brewery_worker::hgn_recipe::ARCHIVE {
        Some(Reason::link(
            "Run a verified recipe to register a native HGN archive.",
            "#/convert",
        ))
    } else if kind == brewery_worker::qsa::INDEXER {
        Some(Reason::link(
            "Run a verified QSA training job to register a QSA indexer.",
            "#/calibration",
        ))
    } else if host == crate::backend_hf::ID {
        Some(Reason::link(
            "Select another worker in Library. Only verified jobs can register files on Backend downloads.",
            "#/library",
        ))
    } else {
        None
    }
}

// Prefer the source host if eligible, avoiding a transfer. Selection of an
// *idle* host occurs in the scheduler, not during POST.
pub fn candidates<'a>(job: &Job, envelope: &Envelope, hosts: &'a [Host]) -> Vec<&'a Host> {
    let mut eligible = eligible_hosts(job, envelope, hosts);
    eligible.retain(|host| host.excluded_reason.is_none());
    eligible
}

fn eligible_hosts<'a>(job: &Job, envelope: &Envelope, hosts: &'a [Host]) -> Vec<&'a Host> {
    if job.kind == crate::admin::worker_lanes::PREPARE {
        // A preparation only reads the source, on the host that has it.
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && !host.scheduling_paused
                    && (!job.local_edit || host.local_edit)
                    && job
                        .remote_editor
                        .is_none_or(|editor| host.remote_editor == Some(editor))
                    && host.capabilities.get("weight_inspect") == Some(&true)
                    && matches!(envelope.inputs.as_slice(), [input] if input.host == host.id
                        && crate::weights::is_safetensors(&input.kind))
            })
            .collect();
    }
    if matches!(envelope.inputs.as_slice(), [input] if brewery_worker::qwen4_direction::job(&job.kind, &input.kind))
    {
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && envelope.inputs[0].host == host.id
                    && !host.scheduling_paused
                    && !host.quantization_pool
                    && host.capabilities.get(brewery_worker::hy4::CAPABILITY) != Some(&true)
                    && host
                        .capabilities
                        .get(brewery_worker::qwen4_direction::CAPABILITY)
                        == Some(&true)
                    && (envelope.scratch_pins.is_empty()
                        || (job.remote_editor.is_some() && job.remote_editor == host.remote_editor))
            })
            .collect();
    }
    if job.kind == brewery_worker::hf_download::PUBLISH {
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && !host.scheduling_paused
                    && host.capabilities[&job.kind]
                    && job
                        .remote_editor
                        .is_none_or(|editor| host.remote_editor == Some(editor))
                    && matches!(envelope.inputs.as_slice(), [input] if input.host == host.id)
            })
            .collect();
    }
    if job.kind == brewery_worker::portable_inspect::JOB {
        // Read-only inspection never moves bytes: only the input's own host.
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && !host.scheduling_paused
                    && host.capabilities[&job.kind]
                    && matches!(envelope.inputs.as_slice(), [input] if input.host == host.id)
            })
            .collect();
    }
    if brewery_worker::runtime_eval::requested(&job.kind, &Value::Object(envelope.options.clone()))
    {
        return hosts
            .iter()
            .filter(|host| {
                offline_route(job, envelope, host)
                    .is_some_and(|capability| host.capabilities.get(capability) == Some(&true))
            })
            .collect();
    }
    use brewery_worker::gguf_quality::{JOB as QUALITY, STAGE as RUNTIME};
    if job.kind == RUNTIME || job.kind == QUALITY {
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && !host.scheduling_paused
                    && host.capabilities.get(QUALITY) == Some(&true)
                    && host
                        .capabilities
                        .get(quality_capability(job.remote_editor.is_some()))
                        == Some(&true)
                    && if job.remote_editor.is_some() {
                        host.remote_editor == job.remote_editor
                            && host
                                .capabilities
                                .get(crate::gguf::INDEXED_SCRATCH_CAPABILITY)
                                == Some(&true)
                            && envelope.inputs.iter().all(|input| input.host == host.id)
                    } else {
                        input_blocker(job, envelope, hosts).is_none()
                    }
            })
            .collect();
    }
    if job.remote_editor.is_some()
        && job.format == crate::gguf::Format::Gguf
        && matches!(job.kind.as_str(), "inspect" | "plan" | "convert" | "verify")
        && !envelope.scratch_pins.is_empty()
    {
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && host.remote_editor == job.remote_editor
                    && !host.scheduling_paused
                    && host
                        .capabilities
                        .get(crate::gguf::INDEXED_SCRATCH_CAPABILITY)
                        == Some(&true)
                    && envelope.inputs.iter().all(|input| input.host == host.id)
            })
            .collect();
    }
    if job.kind == brewery_worker::ablation_search::hgn::JOB {
        return hosts
            .iter()
            .filter(|host| {
                !host.scheduling_paused
                    && host.id == job.host
                    && !host.quantization_pool
                    && host.capabilities.get(brewery_worker::hy4::CAPABILITY) != Some(&true)
                    && host.capabilities.get(brewery_worker::trace::JOB) == Some(&true)
                    && host
                        .capabilities
                        .get(brewery_worker::behavior_direction::JOB)
                        == Some(&true)
                    && envelope.inputs.len() == 1
                    && envelope.inputs[0].host == host.id
                    && brewery_worker::trace::is_hgn(&envelope.inputs[0].kind)
            })
            .collect();
    }
    if matches!(
        job.kind.as_str(),
        brewery_worker::hgn_edit::JOB | brewery_worker::hgn_checks::JOB
    ) {
        return hosts
            .iter()
            .filter(|host| {
                job.scratch_job
                    && host.id == job.host
                    && !host.scheduling_paused
                    && !host.local_edit
                    && host.remote_editor.is_none()
                    && !host.quantization_pool
                    && host.capabilities.get(brewery_worker::hgn_edit::JOB) == Some(&true)
                    && (job.kind != brewery_worker::hgn_checks::JOB
                        || host.capabilities.get(brewery_worker::trace::JOB) == Some(&true))
                    && envelope.inputs.len() == 1
                    && envelope.inputs[0].host == host.id
                    && brewery_worker::hgn_edit::is_hgn(&envelope.inputs[0].kind)
            })
            .collect();
    }
    // An indexed revision: its GGUF files are on the editor that made them.
    if job.kind == brewery_worker::judge::JOB && job.remote_editor.is_some() {
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && host.remote_editor == job.remote_editor
                    && !host.scheduling_paused
                    && host
                        .capabilities
                        .get(crate::gguf::INDEXED_SCRATCH_CAPABILITY)
                        == Some(&true)
                    && envelope.inputs.iter().all(|input| input.host == host.id)
            })
            .collect();
    }
    if job.kind == brewery_worker::weight_source::scratch::indexed::JOB
        || job.kind == brewery_worker::weight_source::scratch::lora::JOB
    {
        return hosts
            .iter()
            .filter(|host| {
                job.scratch_job
                    && host.id == job.host
                    && !host.scheduling_paused
                    && job.remote_editor.is_some()
                    && job.remote_editor == host.remote_editor
                    && host.capabilities["weight_safetensors"]
                    && host.capabilities["weight_apply"]
                    && matches!(envelope.inputs.as_slice(), [input] if input.host == host.id && input.kind == "hf")
            })
            .collect();
    }
    if job.scratch_job || job.kind == brewery_worker::weight_spectra::JOB {
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && host.local_edit
                    && !host.scheduling_paused
                    && host.capabilities["weight_apply"]
                    && host.capabilities["weight_safetensors"]
                    && (!matches!(
                        job.kind.as_str(),
                        brewery_worker::trace::JOB | brewery_worker::sensitivity::JOB
                    ) || host.capabilities[&job.kind])
            })
            .collect();
    }
    if input_blocker(job, envelope, hosts).is_some() {
        return Vec::new();
    }
    let inputs = &envelope.inputs;
    if envelope.options.contains_key(brewery_worker::hy4::OPTION) {
        let Some(capability) =
            brewery_worker::hy4::capability(&job.kind, &Value::Object(envelope.options.clone()))
        else {
            return Vec::new();
        };
        if inputs.len() != 1 || inputs[0].kind != "hf" || !job.format.is_hgn() {
            return Vec::new();
        }
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && host.id == inputs[0].host
                    && !host.scheduling_paused
                    && host.capabilities.get(capability) == Some(&true)
                    && host.capabilities[&job.kind]
            })
            .collect();
    }
    if job.kind != "convert" {
        if SIMPLE_WORKFLOWS.contains(&job.kind.as_str()) {
            return hosts
                .iter()
                .filter(|host| {
                    host.id == job.host
                        && standard_job_host_blocker(host, &job.kind).is_none()
                        && (job.kind != "benchmark" || host.check_benchmark(&job.options).is_ok())
                })
                .collect();
        }
        let needs_hgn = crate::weights::is_kind(&job.kind)
            && inputs.first().is_some_and(|source| source.kind == "hgn");
        let needs_safetensors = crate::weights::is_kind(&job.kind)
            && inputs
                .first()
                .is_some_and(|source| crate::weights::is_safetensors(&source.kind));
        let needs_packed =
            crate::weights::is_kind(&job.kind) && crate::weights::is_packed(&envelope.options);
        return hosts
            .iter()
            .filter(|host| {
                host.id == job.host
                    && !host.scheduling_paused
                    && (!crate::weights::is_kind(&job.kind)
                        || (host.local_edit == job.local_edit
                            && host.remote_editor == job.remote_editor))
                    && host.capabilities[&job.kind]
                    && (host.capabilities.get(brewery_worker::hy4::CAPABILITY) != Some(&true)
                        || (crate::weights::is_kind(&job.kind) && job.remote_editor.is_some()))
                    && (!needs_hgn || host.capabilities["weight_hgn"])
                    && (!needs_safetensors || host.capabilities["weight_safetensors"])
                    && (!needs_packed || host.capabilities["weight_packed"])
                    && (job.kind != brewery_worker::exl3_layer::JOB
                        || (!host.local_edit
                            && host.remote_editor.is_none()
                            && (!host.component_cpu_only
                                || envelope.options.get("backend").is_some_and(|b| b == "cpu"))))
                    && (!crate::weights::needs_visual(&job.kind, &job.options)
                        || host.capabilities["weight_visual"])
                    && conversion_input_blocker(host, job, envelope).is_none()
            })
            .collect();
    }
    let source = inputs.first().map(|model| model.host.as_str());
    let mut eligible: Vec<_> = hosts
        .iter()
        .filter(|host| {
            (job.host == "auto" || job.host == host.id)
                && conversion_candidate_blocker(host, job, envelope, hosts).is_none()
        })
        .collect();
    if job.host == "auto" {
        eligible.sort_by_key(|host| Some(host.id.as_str()) != source);
    }
    eligible
}

impl NewJob {
    pub fn build(
        self,
        host: String,
        inputs: Vec<Model>,
        prompt: Option<String>,
    ) -> Result<(Job, Envelope), String> {
        self.build_for(host, inputs, prompt, crate::gguf::Format::Hgn)
    }

    pub(crate) fn build_for(
        self,
        host: String,
        inputs: Vec<Model>,
        prompt: Option<String>,
        format: crate::gguf::Format,
    ) -> Result<(Job, Envelope), String> {
        self.build_inner(host, inputs, prompt, format, false)
    }

    pub(crate) fn build_hgn_recipe(
        self,
        host: String,
        inputs: Vec<Model>,
    ) -> Result<(Job, Envelope), String> {
        self.build_inner(host, inputs, None, crate::gguf::Format::Hgn, true)
    }

    fn build_inner(
        self,
        host: String,
        inputs: Vec<Model>,
        prompt: Option<String>,
        format: crate::gguf::Format,
        hgn_recipe: bool,
    ) -> Result<(Job, Envelope), String> {
        if let Some(text) = &prompt {
            check_prompt(text)?;
            if self.kind == "compare" && text.len() > 8192 {
                return Err("comparison prompt cannot exceed 8192 bytes".into());
            }
        }
        let main = inputs.first().map_or("", |m| &m.kind);
        use brewery_worker::strata;
        if strata::job(&self.kind) {
            if prompt.is_some()
                || host == "auto"
                || !matches!(inputs.as_slice(), [input] if input.host == host
                    && strata::source(&input.kind, Path::new(&input.path)))
            {
                return Err("STRATA jobs need one registered .strata input on its source worker and no prompt".into());
            }
            strata::expected_sha256(&self.kind, &Value::Object(self.options.clone()))
                .map_err(|err| err.to_string())?;
            return Ok(self.records(host, inputs, prompt, format));
        }
        if self.kind == brewery_worker::portable_inspect::JOB {
            if prompt.is_some()
                || host == "auto"
                || !matches!(inputs.as_slice(), [input] if input.host == host
                    && brewery_worker::portable_inspect::eligible(&input.kind))
            {
                return Err("portable inspection needs one eligible registered input on its source worker and no prompt".into());
            }
            brewery_worker::portable_inspect::options(&Value::Object(self.options.clone()))
                .map_err(|err| err.to_string())?;
            return Ok(self.records(host, inputs, prompt, format));
        }
        if inputs.iter().any(|input| input.kind == strata::KIND)
            && format != crate::gguf::Format::Strata
        {
            return Err("STRATA inputs only support structural inspect and verify jobs".into());
        }
        if brewery_worker::runtime_eval::requested(&self.kind, &Value::Object(self.options.clone()))
        {
            use brewery_worker::runtime_eval;
            if inputs.len() != 1
                || inputs[0].host != host
                || runtime_eval::capability(main).is_none()
            {
                return Err(
                    "offline inference needs one GGUF or indexed HF input on its source worker"
                        .into(),
                );
            }
            runtime_eval::Options::parse(
                &self.kind,
                &Value::Object(self.options.clone()),
                prompt.as_deref(),
            )
            .map_err(|e| e.to_string())?;
            return Ok(self.records(host, inputs, prompt, format));
        }
        let second = inputs.get(1).map_or("", |m| &m.kind);
        let n = inputs.len();
        if self.kind != brewery_worker::qsa::JOB
            && !matches!(self.kind.as_str(), "transfer" | "transfer_preview")
            && inputs.iter().any(|input| {
                matches!(
                    input.kind.as_str(),
                    brewery_worker::qsa::CORPUS | brewery_worker::qsa::INDEXER
                )
            })
        {
            return Err("QSA artifacts and corpora are not conversion or inference inputs".into());
        }
        let hgn = |kind| matches!(kind, "hgn" | "brewery-bundle" | "hgn-v2" | "ht43");
        let reference = |kind| {
            matches!(
                kind,
                "gsm8k-predictions" | "gsm8k-baseline" | "gsm8k-evaluation"
            )
        };
        let weight_source = matches!(main, "gguf" | "hgn") || crate::weights::is_safetensors(main);
        let source = matches!(main, "hf" | "gguf" | "hgn");
        let baseline_source = self.options.contains_key("baseline_source");
        let valid = if hgn_recipe {
            matches!(
                self.kind.as_str(),
                "inspect" | "plan" | "convert" | "verify"
            ) && inputs.iter().all(|input| input.host == host)
                && brewery_worker::hgn_recipe::layout(
                    self.kind == "verify",
                    inputs
                        .iter()
                        .map(|input| (input.kind.as_str(), input.host.as_str())),
                )
        } else if format == crate::gguf::Format::Strata {
            // A STRATA conversion writes one pack from one edited BF16 source;
            // verify adds the converted pack as its second input.
            match self.kind.as_str() {
                "inspect" | "plan" | "convert" => n == 1 && main == "hf" && inputs[0].host == host,
                "verify" => {
                    n == 2
                        && main == "hf"
                        && second == strata::KIND
                        && inputs.iter().all(|input| input.host == host)
                }
                _ => false,
            }
        } else if !format.is_hgn() {
            if main == "safetensors" && host != "auto" && inputs[0].host != host {
                return Err("standalone SafeTensors GGUF must run on the source worker".into());
            }
            matches!(
                self.kind.as_str(),
                "inspect" | "plan" | "convert" | "verify"
            ) && crate::gguf::input_layout(&inputs, self.kind == "verify").is_ok()
        } else {
            match self.kind.as_str() {
                "compare" => n == 2 && main == "gguf" && second == "gguf" && prompt.is_some(),
                brewery_worker::damage::JOB => {
                    n == 2
                        && main == "gguf"
                        && second == "gguf"
                        && inputs.iter().all(|m| m.host == host)
                        && inputs[0].id != inputs[1].id
                        && prompt.is_none()
                }
                brewery_worker::trace::JOB => {
                    n == 1
                        && (main == "gguf" || brewery_worker::trace::is_hgn(main))
                        && host == inputs[0].host
                }
                brewery_worker::behavior_direction::JOB => {
                    n == 1
                        && (matches!(main, "gguf" | "hf") || brewery_worker::trace::is_hgn(main))
                        && host == inputs[0].host
                        && prompt.is_none()
                }
                brewery_worker::sensitivity::JOB | brewery_worker::circuit::JOB => {
                    n == 1 && main == "gguf" && host == inputs[0].host
                }
                "inspect" | "plan" | "convert" => (1..=5).contains(&n) && source,
                "verify" => (2..=6).contains(&n) && source && second == "hgn",
                "generate" => n == 1 && hgn(main) && prompt.is_some(),
                "evaluate" => {
                    hgn(main) && (n == 1 || (n == 2 && reference(second) && !baseline_source))
                }
                "baseline" => {
                    (n == 0 && baseline_source) || (n == 1 && !baseline_source && reference(main))
                }
                "transfer" | "transfer_preview" => (1..=32).contains(&n),
                "cache_cleanup" | "benchmark" | "hf_download" => n == 0,
                brewery_worker::hf_download::REGISTER => {
                    n == 1 && main == "hf" && inputs[0].host == host
                }
                brewery_worker::imatrix::JOB => {
                    n == 2
                        && main == "gguf"
                        && second == brewery_worker::imatrix::CALIBRATION
                        && inputs.iter().all(|m| m.host == host)
                }
                brewery_worker::gguf_quality::JOB => {
                    n == 2
                        && main == "gguf"
                        && second == "gguf"
                        && inputs.iter().all(|m| m.host == host)
                }
                "weight_inspect" | "weight_propose" | "weight_apply" => weight_source && n == 1,
                brewery_worker::exl3_layer::JOB => {
                    n == 1 && main == "safetensors" && host == inputs[0].host && host != "auto"
                }
                brewery_worker::qsa::JOB => {
                    brewery_worker::qsa::layout(inputs.iter().map(|input| {
                        (
                            input.kind.as_str(),
                            input.host.as_str(),
                            Path::new(&input.path),
                        )
                    })) && inputs[0].host == host
                }
                "weight_tune" => {
                    weight_source
                        && n == 3
                        && inputs[1..].iter().all(|m| m.kind == "weight-calibration")
                        && inputs[1].id != inputs[2].id
                        && inputs[1].path != inputs[2].path
                }
                _ => false,
            }
        };
        if !valid {
            return Err(format!(
                "invalid inputs or missing prompt/baseline source for {}",
                self.kind
            ));
        }
        if prompt.is_some()
            && !matches!(
                self.kind.as_str(),
                "compare" | "generate" | brewery_worker::trace::JOB
            )
        {
            return Err("this workflow does not accept a prompt".into());
        }
        if self.options.contains_key(brewery_worker::hy4::OPTION) {
            if !format.is_hgn()
                || brewery_worker::hy4::capability(&self.kind, &Value::Object(self.options.clone()))
                    .is_none()
                || n != 1
                || main != "hf"
                || inputs[0].host != host
                || prompt.is_some()
            {
                return Err("Hy4 jobs require one same-worker HF source and the exact operation-specific Q8_0 override".into());
            }
        } else if format.is_hgn() && !hgn_recipe {
            if self.kind == brewery_worker::exl3_layer::JOB {
                brewery_worker::exl3_layer::Spec::parse(&Value::Object(self.options.clone()))
                    .map_err(|e| format!("{e:#}"))?;
            } else if self.kind == brewery_worker::qsa::JOB {
                brewery_worker::qsa::Spec::parse(&Value::Object(self.options.clone()))
                    .map_err(|e| format!("{e:#}"))?;
            } else if self.kind == brewery_worker::imatrix::JOB {
                brewery_worker::imatrix::Options::parse(&Value::Object(self.options.clone()))
                    .map_err(|e| format!("{e:#}"))?;
            } else if self.kind == brewery_worker::gguf_quality::JOB {
                brewery_worker::gguf_quality::Options::parse(&Value::Object(self.options.clone()))
                    .map_err(|e| format!("{e:#}"))?;
            } else if crate::weights::is_kind(&self.kind) {
                if inputs.iter().any(|input| input.host != host) {
                    return Err(
                        "all weight inputs must be registered on the destination worker".into(),
                    );
                }
                crate::weights::options(&self.kind, main, &Value::Object(self.options.clone()))?;
                if crate::weights::is_safetensors(main) && crate::weights::is_packed(&self.options)
                {
                    return Err(
                        "packed weight jobs do not support SafeTensors or HF sources".into(),
                    );
                }
            } else {
                check_options(&self.kind, &self.options, &inputs)?;
            }
        }
        Ok(self.records(host, inputs, prompt, format))
    }

    pub(crate) fn records(
        self,
        host: String,
        inputs: Vec<Model>,
        prompt: Option<String>,
        format: crate::gguf::Format,
    ) -> (Job, Envelope) {
        let at = now();
        let envelope_kind = if self.kind == "cache_cleanup" {
            "cache-cleanup".into()
        } else {
            self.kind.clone()
        };
        let qsa_teacher_sha256 = if self.kind == brewery_worker::qsa::JOB {
            inputs.first().and_then(|input| input.sha256.clone())
        } else {
            None
        };
        let hf_register_input_sha256 = if self.kind == brewery_worker::hf_download::REGISTER {
            inputs.first().and_then(|input| input.sha256.clone())
        } else {
            None
        };
        let envelope = Envelope {
            kind: envelope_kind,
            inputs,
            options: self.options.clone(),
            prompt,
            scratch_pins: Default::default(),
            heretic_runs: None,
            qsa_teacher_sha256,
            hf_register_input_sha256,
        };
        let requested_host = (host == "auto").then(|| host.clone());
        let job = Job {
            format,
            profile_revision: None,
            id: id(),
            kind: self.kind,
            host,
            state: State::Queued,
            progress: "Waiting for the compute slot".into(),
            progress_detail: None,
            requested_host,
            pool_slot: false,
            host_slot: None,
            dispatch_resources: Default::default(),
            local_edit: false,
            remote_editor: None,
            directory_revision: None,
            scratch_job: false,
            input_ids: self.input_ids,
            options: self.options,
            prompt_id: self.prompt_id,
            cancel_requested: false,
            has_result: false,
            error: None,
            created_at: at,
            updated_at: at,
            started_at: None,
            finished_at: None,
            error_code: None,
        };
        (job, envelope)
    }
}

fn check_options(job: &str, options: &Map<String, Value>, inputs: &[Model]) -> Result<(), String> {
    // Benchmark options are validated as a whole against the selected host
    // before enqueue and again by the scheduler before dispatch.
    if matches!(job, "benchmark" | brewery_worker::trace::JOB) {
        return Ok(());
    }
    if job == brewery_worker::sensitivity::JOB {
        return brewery_worker::sensitivity::Request::parse(&Value::Object(options.clone()))
            .map(|_| ())
            .map_err(|err| format!("{err:#}"));
    }
    if job == brewery_worker::circuit::JOB {
        return brewery_worker::circuit::Request::parse(&Value::Object(options.clone()))
            .and_then(|req| {
                inputs
                    .first()
                    .and_then(|m| m.sha256.as_deref())
                    .map_or(Ok(()), |sha| req.check_model(sha))
            })
            .map_err(|err| format!("{err:#}"));
    }
    if job == brewery_worker::damage::JOB {
        let request = brewery_worker::damage::Request::parse(&Value::Object(options.clone()))
            .map_err(|err| format!("{err:#}"))?;
        if inputs
            .iter()
            .zip(request.hashes())
            .any(|(m, sha)| m.sha256.as_deref().is_some_and(|s| s != sha))
        {
            return Err("damage map input SHA-256 mismatch".into());
        }
        return Ok(());
    }
    if job == "hf_download" {
        return brewery_worker::hf_download::Spec::parse(&Value::Object(options.clone()))
            .map(|_| ())
            .map_err(|_| "invalid Hugging Face download options".into());
    }
    if job == brewery_worker::hf_download::REGISTER {
        return brewery_worker::hf_download::Spec::registration(&Value::Object(options.clone()))
            .map(|_| ())
            .map_err(|_| "Hugging Face registration requires a repository and full commit".into());
    }
    if job == brewery_worker::behavior_direction::JOB {
        let request =
            brewery_worker::behavior_direction::Request::parse(&Value::Object(options.clone()))
                .map_err(|e| format!("{e:#}"))?;
        request
            .check_input_kind(&inputs[0].kind)
            .map_err(|e| format!("{e:#}"))?;
        if inputs[0]
            .sha256
            .as_deref()
            .is_some_and(|sha| sha != request.model_sha256)
        {
            return Err("direction model SHA-256 does not match the Library model".into());
        }
        return Ok(());
    }
    for (key, value) in options {
        let key = key.as_str();
        let range = |min, max| value.as_u64().is_some_and(|n| (min..=max).contains(&n));
        let token = || value.as_str().is_some_and(valid_token);
        let valid = match (job, key) {
            ("compare", "n") => range(0, 128),
            ("compare", "labels") => range(0, 600),
            ("compare" | "plan" | "convert", "threads") => range(1, 64),
            ("compare", "raw" | "think") => value.is_boolean(),
            ("compare", "gpu_layers") => range(1, 4096) && options.contains_key("gpu_device"),
            ("compare", "gpu_device") => value.as_str().is_some_and(|device| {
                !device.is_empty()
                    && device.len() <= 64
                    && device
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            }),
            ("inspect" | "plan" | "convert", "profile") => {
                matches!(value.as_str(), Some("v2" | "ht43"))
            }
            ("inspect" | "plan" | "convert", "ht_backend" | "i4r_backend" | "q4cp_backend")
            | ("verify", "decode_backend") => {
                matches!(value.as_str(), Some("cpu" | "hip" | "cuda"))
            }
            ("plan" | "convert", "seed") => range(0, u64::MAX),
            ("plan" | "convert", "ht_beam") => range(1, 256),
            ("inspect" | "plan" | "convert" | "verify", "assets" | "ngram" | "vision" | "mtp") => {
                value
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|i| *i >= if job == "verify" { 2 } else { 1 })
                    .and_then(|i| inputs.get(i))
                    .is_some_and(|input| input.kind == key)
            }
            ("evaluate" | "baseline", "baseline_source") => token(),
            ("generate", "max_tokens") => range(1, 512),
            ("cache_cleanup", "bundle_sha256") => value.as_str().is_some_and(|s| {
                s.len() == 64
                    && s.bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            }),
            _ => false,
        };
        if !valid {
            return Err(format!("unsupported or invalid {job} option: {key}"));
        }
    }
    if matches!(job, "inspect" | "plan" | "convert" | "verify") {
        let first_extra = if job == "verify" { 2 } else { 1 };
        for (i, input) in inputs.iter().enumerate().skip(first_extra) {
            if !matches!(input.kind.as_str(), "assets" | "ngram" | "vision" | "mtp")
                || options.get(&input.kind).and_then(Value::as_u64) != Some(i as u64)
            {
                return Err(
                    "each auxiliary input must be selected by its zero-based option index".into(),
                );
            }
        }
    }
    Ok(())
}

fn valid_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':'))
}

fn check_name(name: &str) -> Result<(), String> {
    if name.trim().is_empty() || name.len() > 256 || name.chars().any(char::is_control) {
        Err("name must contain 1–256 bytes and no control characters".into())
    } else {
        Ok(())
    }
}

fn check_prompt(text: &str) -> Result<(), String> {
    if text.trim().is_empty() || text.len() > 65536 || text.contains('\0') {
        Err("prompt must contain 1–65536 bytes and no NUL".into())
    } else {
        Ok(())
    }
}

pub fn id() -> String {
    uuid::Uuid::new_v4().to_string()
}
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod reason_tests {
    use super::*;

    #[test]
    fn each_setup_reason_names_a_section_with_the_control_or_what_is_missing() {
        let mut host = Host::from_config("alpha", &serde_json::json!({"local":true})).unwrap();
        let mut reason = |kind: &str, detail: Option<&str>| {
            match detail {
                Some(detail) => host.reasons.insert(kind.into(), detail.into()),
                None => host.reasons.remove(kind),
            };
            host.capability_reason(kind)
        };
        let missing = reason("generate", None);
        assert!(
            missing.text.contains("controller configuration"),
            "{}",
            missing.text
        );
        assert!(missing.text.contains("cannot add"), "{}", missing.text);
        let restricted = reason("inspect", Some("Disabled by infrastructure job policy"));
        assert!(restricted.fix_anchor.ends_with("&section=policy"));
        assert!(
            restricted.text.contains("Infrastructure > Host controls"),
            "{}",
            restricted.text
        );
        let disabled = reason(
            "evaluate",
            Some("Disabled by infrastructure administration"),
        );
        assert!(
            disabled.fix_anchor.ends_with("&section=runtimes"),
            "{}",
            disabled.fix_anchor
        );
        assert!(
            disabled.text.contains("Runtime enrollment"),
            "{}",
            disabled.text
        );
        let editor = reason("weight_apply", None);
        assert!(
            editor.fix_anchor.ends_with("&section=weights"),
            "{}",
            editor.fix_anchor
        );
        for text in [missing.text, restricted.text, disabled.text, editor.text] {
            assert!(!text.contains("Settings > Hosts"), "{text}");
        }
    }
}
