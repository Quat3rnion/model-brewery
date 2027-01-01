//! Controller-owned worker settings: the wire types of protocol 3 and the pure
//! overlay on the installation baseline. This module reads no file. Hashing and
//! probing belong to the worker.
use crate::{Job, Reply, absolute, is_digest, resources};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::{Path, PathBuf},
};

pub const SCHEMA: u32 = 1;
/// The limit of one settings envelope as JSON.
pub const SETTINGS_LIMIT: usize = 64 * 1024;
pub const MAX_DIRECTORIES: usize = 64;
pub const MAX_PATH_BYTES: usize = 4096;
pub const MAX_BINDING_BYTES: usize = 256;

pub const MAX_SECONDS: u64 = 30 * 24 * 3600;
pub const MAX_LOG_BYTES: u64 = 4 << 30;
pub const MIN_LOG_BYTES: u64 = 4096;
pub const MAX_VERIFY_BYTES: u64 = 64 << 20;

const CPU_THREADS_KEY: &str = "BREWERY_CPU_THREADS";

pub const LIVE_LEASE_TTL_SECS_KEY: &str = "BREWERY_LIVE_LEASE_TTL_SECS";
pub const LIVE_MAX_EDIT_BYTES_KEY: &str = "BREWERY_LIVE_MAX_EDIT_BYTES";
pub const LIVE_RANDOM_CONTROLS_DEFAULT_KEY: &str = "BREWERY_LIVE_RANDOM_CONTROLS_DEFAULT";
pub const LIVE_DRAIN_TIMEOUT_SECS_KEY: &str = "BREWERY_LIVE_DRAIN_TIMEOUT_SECS";
pub const LIVE_ISOLATED_ENABLED_KEY: &str = "BREWERY_LIVE_ISOLATED_ENABLED";

pub const DEFAULT_LIVE_LEASE_TTL_SECS: u64 = 60;
pub const DEFAULT_LIVE_MAX_EDIT_BYTES: u64 = 67_108_864;
pub const DEFAULT_LIVE_RANDOM_CONTROLS_DEFAULT: u64 = 10;
pub const DEFAULT_LIVE_DRAIN_TIMEOUT_SECS: u64 = 15;
pub const DEFAULT_LIVE_ISOLATED_ENABLED: bool = false;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Lane {
    Editor,
    Worker,
    Download,
}

/// A value that the settings code refuses. The controller maps it to
/// `invalid_setting` with `field`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invalid {
    pub field: String,
    pub reason: String,
}

impl fmt::Display for Invalid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.field, self.reason)
    }
}

impl std::error::Error for Invalid {}

fn invalid(field: impl Into<String>, reason: impl Into<String>) -> Invalid {
    Invalid {
        field: field.into(),
        reason: reason.into(),
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Formats {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visual: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hgn: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safetensors: Option<bool>,
}

impl Formats {
    /// Each switch with its setting name and its `engine_env` key.
    fn entries(&self) -> [(&'static str, &'static str, Option<bool>); 4] {
        [
            ("formats.visual", "BREWERY_WEIGHT_VISUAL", self.visual),
            ("formats.packed", "BREWERY_WEIGHT_PACKED", self.packed),
            ("formats.hgn", "BREWERY_WEIGHT_HGN", self.hgn),
            (
                "formats.safetensors",
                crate::weight_source::GATE,
                self.safetensors,
            ),
        ]
    }
}

/// Where a tool path lives in the worker configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolTarget {
    /// An `engine_env` key and, when the tool has one, its pin key.
    Env {
        key: &'static str,
        sha: Option<&'static str>,
    },
    /// A field of `worker.json`. An override can only replace a configured one.
    Field(&'static str),
}

macro_rules! tools {
    ($($id:ident => $target:expr,)*) => {
        #[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
        #[serde(rename_all = "snake_case")]
        pub enum ToolId {
            $($id,)*
        }

        impl ToolId {
            pub const ALL: &'static [ToolId] = &[$(ToolId::$id,)*];

            pub fn target(self) -> ToolTarget {
                match self {
                    $(ToolId::$id => $target,)*
                }
            }
        }
    };
}

const fn env(key: &'static str) -> ToolTarget {
    ToolTarget::Env { key, sha: None }
}

const fn pinned(key: &'static str, sha: &'static str) -> ToolTarget {
    ToolTarget::Env {
        key,
        sha: Some(sha),
    }
}

tools! {
    WeightEdit => env("BREWERY_WEIGHT_EDIT"),
    WeightTune => env("BREWERY_WEIGHT_TUNE"),
    Exl3Checkpoint => env("BREWERY_EXL3_CHECKPOINT"),
    CompiledProgramPython => env("BREWERY_COMPILED_PROGRAM_PYTHON"),
    CompiledProgramScript => env("BREWERY_COMPILED_PROGRAM_SCRIPT"),
    Converter => env("BREWERY_CONVERTER"),
    ComponentConverter => env("BREWERY_COMPONENT_CONVERTER"),
    CustomConverter => env("BREWERY_CUSTOM_CONVERTER"),
    ConverterAdmission => env("BREWERY_CONVERTER_ADMISSION"),
    Eval => env("BREWERY_EVAL"),
    EvalAdvbench => env("BREWERY_EVAL_ADVBENCH"),
    EvalThinkingcap => env("BREWERY_EVAL_THINKINGCAP"),
    GgufHfExporter => env("BREWERY_GGUF_HF_EXPORTER"),
    GgufPython => env("BREWERY_GGUF_PYTHON"),
    GgufQuantizer => env("BREWERY_GGUF_QUANTIZER"),
    GgufRocmfpxQuantizer => pinned("BREWERY_GGUF_ROCMFPX_QUANTIZER", "BREWERY_GGUF_ROCMFPX_SHA256"),
    GgufSafetensors => env("BREWERY_GGUF_SAFETENSORS"),
    GgufLlamaServer => pinned("BREWERY_GGUF_LLAMA_SERVER", "BREWERY_GGUF_LLAMA_SERVER_SHA256"),
    GgufPerplexity => pinned("BREWERY_GGUF_PERPLEXITY", "BREWERY_GGUF_PERPLEXITY_SHA256"),
    GgufQualityCorpus => pinned("BREWERY_GGUF_QUALITY_CORPUS", "BREWERY_GGUF_QUALITY_CORPUS_SHA256"),
    LlamaCpp => env("BREWERY_LLAMA_CPP"),
    HereticRuntime => env("BREWERY_HERETIC_RUNTIME"),
    HgnTracePython => pinned("BREWERY_HGN_TRACE_PYTHON", "BREWERY_HGN_TRACE_PYTHON_SHA256"),
    HgnTraceAssets => env("BREWERY_HGN_TRACE_ASSETS"),
    InspectPython => env("BREWERY_INSPECT_PYTHON"),
    InspectTool => env("BREWERY_INSPECT_TOOL"),
    JudgeGguf => pinned("BREWERY_JUDGE_GGUF", "BREWERY_JUDGE_GGUF_SHA256"),
    Lanternfish => env("BREWERY_LANTERNFISH"),
    LanternfishAblation => env("BREWERY_LANTERNFISH_ABLATION"),
    LanternfishEdit => env("BREWERY_LANTERNFISH_EDIT"),
    LanternfishEditLibDir => env("BREWERY_LANTERNFISH_EDIT_LIB_DIR"),
    LanternfishEditCuda => env("BREWERY_LANTERNFISH_EDIT_CUDA"),
    LanternfishEditCudaLibDir => env("BREWERY_LANTERNFISH_EDIT_CUDA_LIB_DIR"),
    LanternfishEditRocm => env("BREWERY_LANTERNFISH_EDIT_ROCM"),
    LanternfishEditRocmLibDir => env("BREWERY_LANTERNFISH_EDIT_ROCM_LIB_DIR"),
    LanternfishProjection => env("BREWERY_LANTERNFISH_PROJECTION"),
    LanternfishProjectionLibDir => env("BREWERY_LANTERNFISH_PROJECTION_LIB_DIR"),
    LanternfishRouting => env("BREWERY_LANTERNFISH_ROUTING"),
    LanternfishRoutingLibDir => env("BREWERY_LANTERNFISH_ROUTING_LIB_DIR"),
    LanternfishTrace => env("BREWERY_LANTERNFISH_TRACE"),
    LanternfishTraceLibDir => env("BREWERY_LANTERNFISH_TRACE_LIB_DIR"),
    LayerHgnHelper => pinned("BREWERY_LAYER_HGN_HELPER", "BREWERY_LAYER_HGN_HELPER_SHA256"),
    OfflinePythonStdlib => env("BREWERY_OFFLINE_PYTHON_STDLIB"),
    CuptiCollector => env("BREWERY_CUPTI_COLLECTOR"),
    Qwen4Python => pinned("BREWERY_QWEN4_PYTHON", "BREWERY_QWEN4_PYTHON_SHA256"),
    Qwen4PythonBase => env("BREWERY_QWEN4_PYTHON_BASE"),
    Qwen4LlamaCpp => env("BREWERY_QWEN4_LLAMA_CPP"),
    Qwen4Quantizer => pinned("BREWERY_QWEN4_QUANTIZER", "BREWERY_QWEN4_QUANTIZER_SHA256"),
    Qwen4Imatrix => pinned("BREWERY_QWEN4_IMATRIX", "BREWERY_QWEN4_IMATRIX_SHA256"),
    Qwen4ReviewedTokenizer => env("BREWERY_QWEN4_REVIEWED_TOKENIZER"),
    Qwen4DirectionRuntime => env("BREWERY_QWEN4_DIRECTION_RUNTIME"),
    Qwen4RocmRuntime => env("BREWERY_QWEN4_ROCM_RUNTIME"),
    RuntimeEval => pinned("BREWERY_RUNTIME_EVAL", "BREWERY_RUNTIME_EVAL_SHA256"),
    RuntimeEvalPython => pinned("BREWERY_RUNTIME_EVAL_PYTHON", "BREWERY_RUNTIME_EVAL_PYTHON_SHA256"),
    ScratchChecksRunner => pinned("BREWERY_SCRATCH_CHECKS_RUNNER", "BREWERY_SCRATCH_CHECKS_RUNNER_SHA256"),
    ScratchChecksRunnerLibDir => env("BREWERY_SCRATCH_CHECKS_RUNNER_LIB_DIR"),
    ScratchChecksScript => env("BREWERY_SCRATCH_CHECKS_SCRIPT"),
    StrataPython => env("BREWERY_STRATA_PYTHON"),
    StrataWriter => env("BREWERY_STRATA_WRITER"),
    StrataLayout => env("BREWERY_STRATA_LAYOUT"),
    StrataPle => env("BREWERY_STRATA_PLE"),
    StrataPleDonor => env("BREWERY_STRATA_PLE_DONOR"),
    Admission => ToolTarget::Field("admission"),
    HfGgufBuildQueue => ToolTarget::Field("hf_gguf_build_queue"),
    Exl3GpuQueue => ToolTarget::Field("exl3_gpu_queue"),
    QsaPython => ToolTarget::Field("qsa_training.python"),
    QsaTrainer => ToolTarget::Field("qsa_training.trainer"),
    QsaGpuQueue => ToolTarget::Field("qsa_training.gpu_queue"),
    HgnBuildAdmission => ToolTarget::Field("hgn_edit.build_admission"),
    Hfr => ToolTarget::Field("hf_download.hfr"),
    PublishPython => ToolTarget::Field("hf_publish.python"),
    GgufSplit => ToolTarget::Field("hf_publish.gguf_split"),
}

/// Tools whose optional `worker.json` field stands alone, so that an override
/// can add them. The caller must repeat the role checks.
pub const STANDALONE: [ToolId; 3] = [
    ToolId::Admission,
    ToolId::HfGgufBuildQueue,
    ToolId::Exl3GpuQueue,
];

/// This `engine_env` key is a switch of the installation, not a path.
pub const NOT_A_PATH: ToolId = ToolId::GgufSafetensors;

/// Operator configuration that settings cannot change, with the reason. It holds
/// `engine_env` keys, `worker.json` fields and the variables that Brewery sets
/// for its own child processes. A trailing `_*` covers a name prefix.
pub const NOT_EDITABLE: &[(&str, &str)] = &[
    (
        "BREWERY_BUILD_REVISION",
        "set at compile time by the packaging script",
    ),
    // worker.json fields.
    (
        "root",
        "private state location; a change means a new installation",
    ),
    (
        "source_grants",
        "trust root; folder grants have their own flow",
    ),
    ("source_grant_host", "installation identity"),
    ("source_grant_protected", "trust root"),
    ("scratch_access", "pinned inputs of one job"),
    ("gpu_admission", "GPU admission of one private job"),
    ("hgn_edit", "installation identity and grant key"),
    ("indexed_scratch_root", "private state location"),
    (
        "engine",
        "part of the installed package; use the worker update",
    ),
    (
        "engine_env",
        "no raw environment editor; see the setting names and ToolId",
    ),
    ("pinned_publication", "trust root"),
    (
        "managed_settings",
        "approved adapter catalog and ports; trust root",
    ),
    (
        "hf_download",
        "installation role, credential store and test fixtures; only hfr is a tool",
    ),
    (
        "hf_publish",
        "installation role, credential store and test fixtures; only the tools are editable",
    ),
    ("backend_weight_download_root", "private state location"),
    ("backend_weight_calibration_root", "private state location"),
    (
        "resource_bounds",
        "installation limits; settings are clamped to them",
    ),
    ("hy4_plan", "dedicated pinned plan"),
    ("weight_editor_host", "installation identity"),
    (
        "qsa_training",
        "installation role; only its tools are editable",
    ),
    // Trust roots and mandated runtime pins.
    ("BREWERY_EXPECTED_SOURCE_SHA256", "mandated source pin"),
    ("BREWERY_HGN_EDIT_KEY_FILE", "trust root: grant key"),
    (
        "BREWERY_WEIGHT_SAFETENSORS_PUBLICATION",
        "trust root: publication receipt",
    ),
    ("BREWERY_WEIGHT_CHUNK_INDEX", "made by the preparation job"),
    (
        "BREWERY_WEIGHT_CHUNK_INDEX_SHA256",
        "made by the preparation job",
    ),
    ("BREWERY_HF_RUNTIME_RECORDS_SHA256", "mandated runtime pin"),
    ("BREWERY_HALOGEN_IMAGE_ID", "mandated runtime pin"),
    ("BREWERY_LIVE_DAEMON_SOCKET", "host-provisioned transport"),
    ("BREWERY_LIVE_DAEMON_TOKEN_PATH", "credential path"),
    ("BREWERY_LIVE_PROBE_IMAGE_ID", "mandated runtime pin"),
    (
        "BREWERY_LIVE_ALLOWED_CONTAINER_PREFIX",
        "host operator policy",
    ),
    (
        "BREWERY_LANTERNFISH_SENSITIVITY_PIN",
        "mandated runtime pin",
    ),
    (
        "BREWERY_LANTERNFISH_SENSITIVITY_MANIFEST_SHA256",
        "mandated runtime pin",
    ),
    ("BREWERY_STRATA_PLE_RECEIPT", "trust root: receipt"),
    (
        "BREWERY_STRATA_SOURCE_MANIFEST",
        "trust root: source manifest",
    ),
    (
        "BREWERY_GPU_LIBRARIES",
        "set by the worker from gpu_libraries",
    ),
    (
        "BREWERY_OFFLINE_SYSTEM_LIBRARIES",
        "exact library set that the installation pins",
    ),
    // Installation switches and state.
    (
        "BREWERY_ALLOW_GPU_LOAD",
        "GPU permission of the installation",
    ),
    (
        "BREWERY_CUDA_GPU_UUID",
        "hardware binding of the installation",
    ),
    ("BREWERY_COMPONENT_CPU_ONLY", "installation build choice"),
    (
        "BREWERY_GGUF_LAYER_RECIPE",
        "installation capability switch",
    ),
    (
        "BREWERY_HASH_THREADS",
        "follows cpu_threads unless the installation limits it",
    ),
    (
        "BREWERY_EVAL_CONCURRENCY",
        "baseline endpoint concurrency is configured per source or environment",
    ),
    ("BREWERY_CONTRAST_CACHE", "private state location"),
    ("BREWERY_SCRATCH_CHECKS_CACHE", "private state location"),
    (
        "BREWERY_REGISTERED_EVALUATION_CACHE",
        "private state location",
    ),
    ("BREWERY_QWEN4_DIRECTION_STAGING", "private state location"),
    ("BREWERY_BASELINE_TOKEN_*", "credential"),
    ("BREWERY_WORKER_CONFIG", "bootstrap path of the worker"),
    (
        "BREWERY_DISPATCH_CONFIG",
        "bootstrap path of the dispatcher",
    ),
    // Brewery sets these for its child processes.
    (
        "BREWERY_ANSWER_DEVICE",
        "set by the worker from answer_device",
    ),
    (
        "BREWERY_ANSWER_CACHE_BYTES",
        "set by the worker from answer_cache_bytes",
    ),
    (
        "BREWERY_ANSWER_CACHE_DAYS",
        "set by the worker from answer_cache_days",
    ),
    (
        "BREWERY_ANSWER_RAM_RESERVE_BYTES",
        "set by the worker from min_free_ram_bytes",
    ),
    ("BREWERY_BASELINE_CONFIG", "set by the worker for one job"),
    ("BREWERY_BENCHMARK_CONFIG", "set by the worker for one job"),
    (
        "BREWERY_CONVERTER_DISK_RESERVE_BYTES",
        "set by the worker from disk_reserve_bytes",
    ),
    (
        "BREWERY_WEIGHT_SAFETENSORS_DISK_RESERVE_BYTES",
        "set by the worker from disk_reserve_bytes",
    ),
    ("BREWERY_CUPTI_CAPTURE", "set by the engine"),
    ("BREWERY_DIFF_TRACE_A", "test input"),
    ("BREWERY_DIFF_TRACE_B", "test input"),
    (
        "BREWERY_HF_DOWNLOAD_CONFIG",
        "set by the worker for one job",
    ),
    ("BREWERY_HF_PUBLISH_CONFIG", "set by the worker for one job"),
    ("BREWERY_HGN_EDIT_CACHE", "set by the worker"),
    (
        "BREWERY_HGN_EDIT_RESERVE_BYTES",
        "set by the worker from disk_reserve_bytes",
    ),
    ("BREWERY_HY4_PROGRESS", "set by the worker"),
    (
        "BREWERY_LIVE_LEASE_TTL_SECS",
        "set by the worker from live_lease_ttl_secs",
    ),
    (
        "BREWERY_LIVE_MAX_EDIT_BYTES",
        "set by the worker from live_max_edit_bytes",
    ),
    (
        "BREWERY_LIVE_RANDOM_CONTROLS_DEFAULT",
        "set by the worker from live_random_controls_default",
    ),
    (
        "BREWERY_LIVE_DRAIN_TIMEOUT_SECS",
        "set by the worker from live_drain_timeout_secs",
    ),
    (
        "BREWERY_LIVE_ISOLATED_ENABLED",
        "set by the worker from live_isolated_enabled",
    ),
    ("BREWERY_LLAMA_METRICS_FILE", "set by the engine"),
    ("BREWERY_NATIVE_PROGRESS", "set by the engine"),
    ("BREWERY_QSA_PYTHON", "set by the worker from qsa_training"),
    ("BREWERY_QSA_TRAINER", "set by the worker from qsa_training"),
    ("BREWERY_QWEN4_DIRECTION_STAGE", "set by the worker"),
    ("BREWERY_SUPERVISOR_LOCK_FD", "set by the worker"),
    ("BREWERY_VERIFIED_HF_ARCHIVE", "set by the engine"),
    ("BREWERY_VERIFIED_HF_PACKAGES", "set by the engine"),
];

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ToolChoice {
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// An absent field inherits the baseline.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Overrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formats: Option<Formats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_free_ram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_reserve_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_bytes: Option<u64>,
    /// Quota of the private cache of judged answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_cache_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_cache_days: Option<u64>,
    /// Device for model work. Absent: the baseline, and without one the
    /// GPU when `llama-server` reports a GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_device: Option<crate::device::Device>,
    /// Files and folders that only the sandbox of a GPU answer check gets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_libraries: Option<Vec<PathBuf>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_deadline_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_stall_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_log_cap_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_lease_ttl_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_max_edit_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_random_controls_default: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_drain_timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_isolated_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directories: Option<Vec<PathBuf>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<BTreeMap<ToolId, ToolChoice>>,
}

fn path_ok(path: &Path) -> bool {
    absolute(path).is_ok()
        && path
            .to_str()
            .is_some_and(|p| p.len() <= MAX_PATH_BYTES && !p.chars().any(char::is_control))
}

impl Overrides {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Check each value against the fixed ranges.
    pub fn validate(&self) -> std::result::Result<(), Invalid> {
        for (field, value, min, max) in [
            ("cpu_threads", self.cpu_threads.map(u64::from), 1, 64),
            ("concurrency", self.concurrency.map(u64::from), 1, 16),
            ("min_free_ram_bytes", self.min_free_ram_bytes, 0, 16 << 40),
            ("disk_reserve_bytes", self.disk_reserve_bytes, 0, 1 << 50),
            ("verify_bytes", self.verify_bytes, 1, MAX_VERIFY_BYTES),
            (
                "answer_cache_bytes",
                self.answer_cache_bytes,
                1 << 20,
                1 << 40,
            ),
            ("answer_cache_days", self.answer_cache_days, 1, 3650),
            (
                "engine_deadline_secs",
                self.engine_deadline_secs,
                1,
                MAX_SECONDS,
            ),
            ("engine_stall_secs", self.engine_stall_secs, 1, MAX_SECONDS),
            (
                "engine_log_cap_bytes",
                self.engine_log_cap_bytes,
                MIN_LOG_BYTES,
                MAX_LOG_BYTES,
            ),
            ("live_lease_ttl_secs", self.live_lease_ttl_secs, 15, 600),
            (
                "live_max_edit_bytes",
                self.live_max_edit_bytes,
                4096,
                268_435_456,
            ),
            (
                "live_random_controls_default",
                self.live_random_controls_default.map(u64::from),
                3,
                20,
            ),
            (
                "live_drain_timeout_secs",
                self.live_drain_timeout_secs,
                1,
                120,
            ),
        ] {
            if value.is_some_and(|value| !(min..=max).contains(&value)) {
                return Err(invalid(field, format!("must be between {min} and {max}")));
            }
        }
        if let Some(directories) = &self.directories {
            let unique: BTreeSet<_> = directories.iter().collect();
            if directories.len() > MAX_DIRECTORIES
                || unique.len() != directories.len()
                || !directories.iter().all(|path| path_ok(path))
            {
                return Err(invalid(
                    "directories",
                    format!("use at most {MAX_DIRECTORIES} different absolute paths"),
                ));
            }
        }
        if self.gpu_libraries.as_ref().is_some_and(|paths| {
            paths.len() > 128
                || !paths
                    .iter()
                    .all(|p| path_ok(p) && p.components().count() >= 3)
        }) {
            return Err(invalid(
                "gpu_libraries",
                "use at most 128 absolute paths, each at least two levels deep",
            ));
        }
        for (id, choice) in self.tools.iter().flatten() {
            let field = tool_name(*id);
            if !path_ok(&choice.path) {
                return Err(invalid(field, "the path must be absolute"));
            }
            if choice.sha256.as_deref().is_some_and(|sha| !is_digest(sha)) {
                return Err(invalid(field, "sha256 must be 64 lowercase hex digits"));
            }
        }
        Ok(())
    }
}

/// The setting name of a tool, for example `tools.gguf_quantizer`.
pub fn tool_name(id: ToolId) -> String {
    let value = serde_json::to_value(id).expect("unit variant");
    format!("tools.{}", value.as_str().expect("unit variant"))
}

/// The bytes that a worker prepared for a large weight source.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Proof {
    pub bundle_sha256: String,
    pub index_sha256: String,
}

/// The envelope of one configured request.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub schema: u32,
    pub lane: Lane,
    pub revision: u64,
    /// Opaque controller text that names the worker installation.
    pub binding: String,
    pub overrides: Overrides,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proof: Option<Proof>,
    /// SHA-256 of the canonical JSON of the other fields.
    pub digest: String,
}

impl Settings {
    pub fn new(
        lane: Lane,
        revision: u64,
        binding: impl Into<String>,
        overrides: Overrides,
        proof: Option<Proof>,
    ) -> Result<Self> {
        let mut settings = Self {
            schema: SCHEMA,
            lane,
            revision,
            binding: binding.into(),
            overrides,
            proof,
            digest: String::new(),
        };
        settings.digest = settings.compute_digest();
        settings.verify()?;
        Ok(settings)
    }

    pub fn compute_digest(&self) -> String {
        let mut value = serde_json::to_value(self).expect("settings serialize");
        value
            .as_object_mut()
            .expect("settings are an object")
            .remove("digest");
        format!("{:x}", Sha256::digest(canonical(&value)))
    }

    /// Check the schema, the sizes, the ranges and the digest.
    pub fn verify(&self) -> Result<()> {
        ensure!(self.schema == SCHEMA, "unsupported settings schema");
        ensure!(
            self.binding.len() <= MAX_BINDING_BYTES && !self.binding.chars().any(char::is_control),
            "invalid settings binding"
        );
        self.overrides.validate()?;
        ensure!(
            self.proof
                .as_ref()
                .is_none_or(|p| is_digest(&p.bundle_sha256) && is_digest(&p.index_sha256)),
            "invalid settings proof"
        );
        ensure!(
            serde_json::to_vec(self)?.len() <= SETTINGS_LIMIT,
            "settings exceed the size limit"
        );
        ensure!(
            self.digest == self.compute_digest(),
            "settings digest mismatch"
        );
        Ok(())
    }
}

/// JSON with object keys in byte order and no spaces.
fn canonical(value: &Value) -> Vec<u8> {
    fn write(value: &Value, out: &mut Vec<u8>) {
        match value {
            Value::Object(map) => {
                out.push(b'{');
                let mut keys: Vec<_> = map.keys().collect();
                keys.sort();
                for (i, key) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    serde_json::to_writer(&mut *out, key).expect("string");
                    out.push(b':');
                    write(&map[key], out);
                }
                out.push(b'}');
            }
            Value::Array(items) => {
                out.push(b'[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    write(item, out);
                }
                out.push(b']');
            }
            scalar => serde_json::to_writer(out, scalar).expect("scalar"),
        }
    }
    let mut out = Vec::new();
    write(value, &mut out);
    out
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Baseline,
    Override,
    Clamped,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EffectiveValue {
    /// A number or a switch. Null when the baseline sets nothing.
    pub value: Value,
    pub source: Source,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ToolState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DirectoryState {
    pub path: PathBuf,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Effective {
    pub values: BTreeMap<String, EffectiveValue>,
    pub tools: BTreeMap<ToolId, ToolState>,
    pub bounds: BTreeMap<String, resources::Range>,
    pub supported: Vec<String>,
    pub directories: Vec<DirectoryState>,
    pub worker_build: String,
    pub protocol: u32,
}

/// The reply of `settings_probe`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProbeReply {
    pub digest: String,
    pub effective: Effective,
}

/// What a worker applied to one configured job.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub revision: u64,
    pub digest: String,
    pub effective: Effective,
}

/// The reply of `prepare_configured`.
#[derive(Debug, Deserialize, Serialize)]
pub struct ConfiguredReply {
    #[serde(flatten)]
    pub reply: Reply,
    pub settings: Receipt,
}

/// The standard input of the dispatcher verb `start-configured`.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StartConfigured {
    pub job: Job,
    pub settings: Settings,
}

/// The part of a worker configuration that settings can change, and what the
/// overlay needs to decide. The worker builds it from `worker.json`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Baseline {
    pub root: PathBuf,
    pub indexed_scratch_root: Option<PathBuf>,
    pub source_roots: Vec<PathBuf>,
    pub disk_reserve_bytes: u64,
    pub engine_deadline_secs: u64,
    pub engine_stall_secs: u64,
    pub engine_log_cap_bytes: u64,
    pub engine_env: BTreeMap<String, String>,
    /// Configured `ToolTarget::Field` paths. An absent tool is not editable.
    pub fields: BTreeMap<ToolId, PathBuf>,
    pub gguf_split_sha256: Option<String>,
    pub resource_bounds: Option<resources::Bounds>,
    /// Job default when a job sets none. `worker.json` has no such field.
    pub concurrency: Option<u64>,
    /// Job default when a job sets none. `worker.json` has no such field.
    pub min_free_ram_bytes: Option<u64>,
}

/// Overlay `overrides` on `baseline`. Values outside the fixed ranges are
/// errors ([`Invalid`]); values outside `resource_bounds` are clamped. Tool and
/// directory states say "not checked": the caller checks the files and must
/// also repeat the role checks of the configuration.
pub fn apply(baseline: &Baseline, overrides: &Overrides) -> Result<(Baseline, Effective)> {
    overrides.validate()?;
    let mut out = baseline.clone();
    let mut values = BTreeMap::new();
    let mut bounds = BTreeMap::new();
    let limits = baseline.resource_bounds.unwrap_or_default();
    let env_number = |key: &str| {
        baseline
            .engine_env
            .get(key)
            .and_then(|v| v.parse::<u64>().ok())
    };

    let mut number = |name: &str,
                      current: Option<u64>,
                      requested: Option<u64>,
                      fixed: (u64, u64),
                      bound: Option<resources::Range>| {
        let range = resources::Range {
            min: bound.map_or(fixed.0, |b| b.min.max(fixed.0)),
            max: bound.map_or(fixed.1, |b| b.max.min(fixed.1)),
        };
        let (value, source) = match requested {
            Some(value) => {
                let clamped = value.max(range.min).min(range.max);
                let source = if clamped == value {
                    Source::Override
                } else {
                    Source::Clamped
                };
                (Some(clamped), source)
            }
            None => (current, Source::Baseline),
        };
        bounds.insert(name.to_string(), range);
        values.insert(
            name.to_string(),
            EffectiveValue {
                value: json!(value),
                source,
            },
        );
        value.filter(|_| requested.is_some())
    };

    let cpu = number(
        "cpu_threads",
        env_number(CPU_THREADS_KEY).or(Some(4)),
        overrides.cpu_threads.map(u64::from),
        (1, 64),
        limits.cpu_threads,
    );
    let concurrency = number(
        "concurrency",
        baseline.concurrency.or(Some(1)),
        overrides.concurrency.map(u64::from),
        (1, 16),
        limits.concurrency,
    );
    let ram = number(
        "min_free_ram_bytes",
        baseline
            .min_free_ram_bytes
            .or_else(|| limits.min_free_ram_bytes.map(|b| b.min))
            .or(Some(0)),
        overrides.min_free_ram_bytes,
        (0, 16 << 40),
        limits.min_free_ram_bytes,
    );
    let disk = number(
        "disk_reserve_bytes",
        Some(baseline.disk_reserve_bytes),
        overrides.disk_reserve_bytes,
        (0, 1 << 50),
        limits.disk_reserve_bytes,
    );
    let verify = number(
        "verify_bytes",
        env_number(crate::weight_source::VERIFY_BYTES),
        overrides.verify_bytes,
        (1, MAX_VERIFY_BYTES),
        None,
    );
    let cache_bytes = number(
        "answer_cache_bytes",
        env_number(crate::judge::CACHE_BYTES).or(Some(crate::judge::DEFAULT_CACHE_BYTES)),
        overrides.answer_cache_bytes,
        (1 << 20, 1 << 40),
        None,
    );
    let cache_days = number(
        "answer_cache_days",
        env_number(crate::judge::CACHE_DAYS).or(Some(crate::judge::DEFAULT_CACHE_DAYS)),
        overrides.answer_cache_days,
        (1, 3650),
        None,
    );
    let deadline = number(
        "engine_deadline_secs",
        Some(baseline.engine_deadline_secs),
        overrides.engine_deadline_secs,
        (1, MAX_SECONDS),
        None,
    );
    let stall = number(
        "engine_stall_secs",
        Some(baseline.engine_stall_secs),
        overrides.engine_stall_secs,
        (1, MAX_SECONDS),
        None,
    );
    let log = number(
        "engine_log_cap_bytes",
        Some(baseline.engine_log_cap_bytes),
        overrides.engine_log_cap_bytes,
        (MIN_LOG_BYTES, MAX_LOG_BYTES),
        None,
    );
    let live_lease_ttl = number(
        "live_lease_ttl_secs",
        env_number(LIVE_LEASE_TTL_SECS_KEY).or(Some(DEFAULT_LIVE_LEASE_TTL_SECS)),
        overrides.live_lease_ttl_secs,
        (15, 600),
        None,
    );
    let live_max_edit = number(
        "live_max_edit_bytes",
        env_number(LIVE_MAX_EDIT_BYTES_KEY).or(Some(DEFAULT_LIVE_MAX_EDIT_BYTES)),
        overrides.live_max_edit_bytes,
        (4096, 268_435_456),
        None,
    );
    let live_random_controls = number(
        "live_random_controls_default",
        env_number(LIVE_RANDOM_CONTROLS_DEFAULT_KEY).or(Some(DEFAULT_LIVE_RANDOM_CONTROLS_DEFAULT)),
        overrides.live_random_controls_default.map(u64::from),
        (3, 20),
        None,
    );
    let live_drain_timeout = number(
        "live_drain_timeout_secs",
        env_number(LIVE_DRAIN_TIMEOUT_SECS_KEY).or(Some(DEFAULT_LIVE_DRAIN_TIMEOUT_SECS)),
        overrides.live_drain_timeout_secs,
        (1, 120),
        None,
    );
    if let Some(value) = cpu {
        out.engine_env
            .insert(CPU_THREADS_KEY.into(), value.to_string());
    }
    if let Some(value) = verify {
        out.engine_env
            .insert(crate::weight_source::VERIFY_BYTES.into(), value.to_string());
    }
    for (key, value) in [
        (crate::judge::CACHE_BYTES, cache_bytes),
        (crate::judge::CACHE_DAYS, cache_days),
        (LIVE_LEASE_TTL_SECS_KEY, live_lease_ttl),
        (LIVE_MAX_EDIT_BYTES_KEY, live_max_edit),
        (LIVE_RANDOM_CONTROLS_DEFAULT_KEY, live_random_controls),
        (LIVE_DRAIN_TIMEOUT_SECS_KEY, live_drain_timeout),
    ] {
        if let Some(value) = value {
            out.engine_env.insert(key.into(), value.to_string());
        }
    }
    if let Some(on) = overrides.live_isolated_enabled {
        out.engine_env.insert(
            LIVE_ISOLATED_ENABLED_KEY.into(),
            if on { "1" } else { "0" }.into(),
        );
    }
    let live_isolated = out
        .engine_env
        .get(LIVE_ISOLATED_ENABLED_KEY)
        .map_or(DEFAULT_LIVE_ISOLATED_ENABLED, |v| {
            !matches!(v.as_str(), "0" | "false" | "FALSE" | "no")
        });
    values.insert(
        "live_isolated_enabled".to_string(),
        EffectiveValue {
            value: json!(live_isolated),
            source: if overrides.live_isolated_enabled.is_some() {
                Source::Override
            } else {
                Source::Baseline
            },
        },
    );
    out.concurrency = concurrency.or(out.concurrency);
    out.min_free_ram_bytes = ram.or(out.min_free_ram_bytes);
    out.disk_reserve_bytes = disk.unwrap_or(out.disk_reserve_bytes);
    out.engine_deadline_secs = deadline.unwrap_or(out.engine_deadline_secs);
    out.engine_stall_secs = stall.unwrap_or(out.engine_stall_secs);
    out.engine_log_cap_bytes = log.unwrap_or(out.engine_log_cap_bytes);

    if let Some(device) = overrides.answer_device {
        out.engine_env
            .insert(crate::device::SETTING.into(), device.name().into());
    }
    values.insert(
        "answer_device".to_string(),
        EffectiveValue {
            value: json!(out.engine_env.get(crate::device::SETTING)),
            source: if overrides.answer_device.is_some() {
                Source::Override
            } else {
                Source::Baseline
            },
        },
    );

    if let Some(paths) = &overrides.gpu_libraries {
        let joined: Vec<_> = paths.iter().filter_map(|p| p.to_str()).collect();
        out.engine_env
            .insert(crate::device::LIBRARIES.into(), joined.join(":"));
    }
    values.insert(
        "gpu_libraries".to_string(),
        EffectiveValue {
            value: json!(out.engine_env.get(crate::device::LIBRARIES)),
            source: if overrides.gpu_libraries.is_some() {
                Source::Override
            } else {
                Source::Baseline
            },
        },
    );

    for (name, key, requested) in overrides.formats.unwrap_or_default().entries() {
        if let Some(on) = requested {
            out.engine_env
                .insert(key.into(), if on { "1" } else { "0" }.into());
        }
        values.insert(
            name.to_string(),
            EffectiveValue {
                value: json!(out.engine_env.get(key).is_some_and(|v| v == "1")),
                source: if requested.is_some() {
                    Source::Override
                } else {
                    Source::Baseline
                },
            },
        );
    }

    if let Some(directories) = &overrides.directories {
        let private = [Some(&baseline.root), baseline.indexed_scratch_root.as_ref()];
        if directories.iter().any(|path| {
            private
                .iter()
                .flatten()
                .any(|p| path.starts_with(p) || p.starts_with(path))
        }) {
            return Err(invalid("directories", "a folder overlaps private worker state").into());
        }
        out.source_roots = directories.clone();
    }

    for (id, choice) in overrides.tools.iter().flatten() {
        if *id == NOT_A_PATH {
            return Err(
                invalid(tool_name(*id), "this is an installation switch, not a tool").into(),
            );
        }
        let path = choice.path.to_str().expect("validated path");
        match id.target() {
            ToolTarget::Env { key, sha } => {
                out.engine_env.insert(key.into(), path.into());
                // Without a new digest the old pin stays and fails closed.
                if let (Some(sha), Some(value)) = (sha, &choice.sha256) {
                    out.engine_env.insert(sha.into(), value.clone());
                }
            }
            ToolTarget::Field(_) => {
                if !out.fields.contains_key(id) && !STANDALONE.contains(id) {
                    return Err(invalid(
                        tool_name(*id),
                        "this worker installation does not use this tool",
                    )
                    .into());
                }
                out.fields.insert(*id, choice.path.clone());
                if *id == ToolId::GgufSplit && choice.sha256.is_some() {
                    out.gguf_split_sha256 = choice.sha256.clone();
                }
            }
        }
    }

    let mut tools = BTreeMap::new();
    let mut supported: Vec<String> = values.keys().cloned().collect();
    supported.push("directories".into());
    for &id in ToolId::ALL {
        if id == NOT_A_PATH {
            continue;
        }
        let (path, pin) = match id.target() {
            ToolTarget::Env { key, sha } => (
                out.engine_env.get(key).map(PathBuf::from),
                sha.and_then(|sha| out.engine_env.get(sha).cloned()),
            ),
            ToolTarget::Field(_) => {
                if !out.fields.contains_key(&id) && !STANDALONE.contains(&id) {
                    continue;
                }
                (
                    out.fields.get(&id).cloned(),
                    out.gguf_split_sha256
                        .clone()
                        .filter(|_| id == ToolId::GgufSplit),
                )
            }
        };
        supported.push(tool_name(id));
        let requested = overrides.tools.as_ref().and_then(|tools| tools.get(&id));
        if path.is_none() && requested.is_none() {
            continue;
        }
        tools.insert(
            id,
            ToolState {
                requested_path: requested.map(|choice| choice.path.clone()),
                resolved_path: path,
                required_sha256: requested.and_then(|c| c.sha256.clone()).or(pin),
                reason: Some("not checked".into()),
                ..ToolState::default()
            },
        );
    }

    let directories = out
        .source_roots
        .iter()
        .map(|path| DirectoryState {
            path: path.clone(),
            ok: false,
            reason: Some("not checked".into()),
        })
        .collect();
    let effective = Effective {
        values,
        tools,
        bounds,
        supported,
        directories,
        worker_build: env!("CARGO_PKG_VERSION").into(),
        protocol: crate::PROTOCOL,
    };
    Ok((out, effective))
}

#[cfg(test)]
#[path = "worker_settings_tests.rs"]
mod tests;
