use brewery_worker::scratch_eval::registered::{Classifier, Partition};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub const PROTOCOL_VERSION: u32 = 1;
pub const DEFAULT_LEASE_TTL_SECS: u64 = 60;
pub const DEFAULT_DRAIN_TIMEOUT_SECS: u64 = 15;
pub const DEFAULT_ISOLATED_PORT: u16 = 28731;
pub const NOT_RELEASE_QUALIFIED: &str = "not release-qualified";

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Returns `(self_edit_allowed, cache_blocking_reason)`.
/// Fails closed unless `HALOGEN_PROMPT_CACHE` is explicitly `"0"` and
/// `HALOGEN_CACHE_DIR` is empty/unset.
pub fn cache_policy(prompt_cache_mode: &str, cache_dir_set: bool) -> (bool, Option<String>) {
    if prompt_cache_mode != "0" {
        return (
            false,
            Some(format!(
                "Prefix caching is not explicitly disabled (HALOGEN_PROMPT_CACHE={prompt_cache_mode}); restart with HALOGEN_PROMPT_CACHE=0 or launch isolated mode for self-editing and graded validation."
            )),
        );
    }
    if cache_dir_set {
        return (
            false,
            Some(
                "Disk prefix cache is configured (HALOGEN_CACHE_DIR is non-empty); unset HALOGEN_CACHE_DIR or launch isolated mode for self-editing and graded validation."
                    .into(),
            ),
        );
    }
    (true, None)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointFormat {
    Hgn,
    Loom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    Attach,
    Isolated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Active,
    Closing,
    Closed,
    Expired,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonCapabilities {
    pub attach_mode: bool,
    pub isolated_mode: bool,
    pub hgn_v2: bool,
    pub loom: bool,
    pub registered_eval: bool,
    pub export: bool,
    pub probe_embedded: bool,
    pub gpu_lock_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeResponse {
    pub protocol_version: u32,
    pub workspace_version: String,
    pub capabilities: DaemonCapabilities,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContainerInfo {
    pub id: String,
    pub name: String,
    pub image: String,
    pub status: String,
    pub engine_kind: String,
    pub checkpoint_path: String,
    pub checkpoint_format: CheckpointFormat,
    pub prompt_cache_mode: String,
    pub cache_dir_set: bool,
    pub api_port: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CreateSessionRequest {
    Attach(AttachRequest),
    Isolated(LaunchIsolatedRequest),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachRequest {
    pub container_id: String,
    #[serde(default)]
    pub lease_ttl_secs: Option<u64>,
    #[serde(default)]
    pub drain_timeout_secs: Option<u64>,
    #[serde(default)]
    pub probe_image_id: Option<String>,
    #[serde(default)]
    pub checkpoint_override: Option<String>,
    #[serde(default)]
    pub api_port_override: Option<u16>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchIsolatedRequest {
    pub checkpoint_path: String,
    pub checkpoint_format: CheckpointFormat,
    #[serde(default)]
    pub image_id: Option<String>,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub lookup_path: Option<String>,
    #[serde(default)]
    pub vision_path: Option<String>,
    #[serde(default)]
    pub tokenizer_dir: Option<String>,
    #[serde(default)]
    pub ctx_size: Option<u32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub lease_ttl_secs: Option<u64>,
    #[serde(default)]
    pub startup_timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionStatus {
    pub session_id: String,
    pub mode: SessionMode,
    pub state: SessionState,
    pub container_id: String,
    pub container_name: String,
    pub engine_kind: String,
    pub engine_pid: u32,
    pub engine_start_ticks: u64,
    pub checkpoint_path: String,
    pub checkpoint_format: CheckpointFormat,
    pub api_port: u16,
    pub self_edit_allowed: bool,
    pub cache_blocking_reason: Option<String>,
    pub prompt_cache_mode: String,
    pub cache_dir_set: bool,
    pub total_tensors: usize,
    pub mapped_tensors: usize,
    pub editable_tensors: usize,
    pub readonly_tensors: usize,
    pub modified_tensors: Vec<String>,
    pub lease_ttl_secs: u64,
    pub lease_expires_at_ms: u64,
    pub last_error: Option<String>,
    pub release_qualified: bool,
    pub qualification_notice: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatResponse {
    pub session_id: String,
    pub lease_expires_at_ms: u64,
    pub state: SessionState,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TensorQuery {
    #[serde(default)]
    pub offset: Option<usize>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub editable_only: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadRequest {
    pub tensor: String,
    #[serde(default)]
    pub row: Option<usize>,
    #[serde(default)]
    pub col: Option<usize>,
    #[serde(default)]
    pub count: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchRecord {
    pub source_file: String,
    pub source_offset: u64,
    pub bytes_b64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditRequest {
    #[serde(default)]
    pub edit_id: Option<String>,
    pub tensor: String,
    pub op: String,
    #[serde(default)]
    pub params: Value,
    #[serde(default)]
    pub max_edit_bytes: Option<u64>,
    #[serde(default)]
    pub drain_timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditResponse {
    pub edit_id: String,
    pub tensor: String,
    pub bytes_modified: u64,
    pub requested_norm: f64,
    pub stored_norm: f64,
    pub max_quant_error: f64,
    pub spill_check_ok: bool,
    pub patches: Vec<PatchRecord>,
    pub release_qualified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotDeltaRequest {
    pub snapshot_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScaledDeltaRequest {
    pub scale: f64,
    #[serde(default)]
    pub base_snapshot_id: Option<String>,
    #[serde(default)]
    pub drain_timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UndoRequest {
    #[serde(default)]
    pub edit_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RestoreRequest {
    #[serde(default)]
    pub tensor: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreResponse {
    pub restored_tensors: Vec<String>,
    pub bytes_restored: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckRestoreResponse {
    pub weights_clean: bool,
    pub modified_tensors: Vec<String>,
    pub unexpected_changes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AskRequest {
    pub messages: Vec<Value>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub require_uncached: Option<bool>,
    #[serde(default)]
    pub purpose: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AskResponse {
    pub status: u16,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub cache_n: u64,
    pub finish_reason: Option<String>,
    pub raw: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyChatRequest {
    pub payload: Value,
    #[serde(default)]
    pub require_uncached: Option<bool>,
    #[serde(default)]
    pub purpose: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredEvalRequest {
    pub name: String,
    pub partition: Partition,
    pub sha256: String,
    pub size_per_side: usize,
    pub classifier: Classifier,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredEvalSideSummary {
    pub total: usize,
    pub counted: usize,
    pub rate: f64,
    pub class_counts: BTreeMap<String, usize>,
    pub passed: Vec<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredEvalSummary {
    pub schema: String,
    pub name: String,
    pub partition: Partition,
    pub sha256: String,
    pub max_tokens: usize,
    pub positive: RegisteredEvalSideSummary,
    pub negative: RegisteredEvalSideSummary,
    pub release_qualified: bool,
    pub qualification_notice: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportRequest {
    pub output_path: String,
    #[serde(default)]
    pub patches: Option<Vec<PatchRecord>>,
    #[serde(default)]
    pub label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportResponse {
    pub output_path: String,
    pub checkpoint_format: CheckpointFormat,
    pub files_written: Vec<String>,
    pub files_linked: Vec<String>,
    pub patches_applied: usize,
    pub provenance_path: Option<String>,
    pub release_qualified: bool,
    pub qualification_notice: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportLoraRequest {
    pub output_path: String,
    #[serde(default)]
    pub patches: Option<Vec<PatchRecord>>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub options: brewery_worker::weight_source::scratch::lora::Options,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportLoraResponse {
    pub output_path: String,
    pub patches_applied: usize,
    pub provenance_path: Option<String>,
    pub report: brewery_worker::weight_source::scratch::lora::Report,
    pub release_qualified: bool,
    pub qualification_notice: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorBody {
    pub code: String,
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_policy_fails_closed_for_unset_nonzero_and_cache_dir() {
        assert_eq!(cache_policy("0", false), (true, None));
        assert!(!cache_policy("1", false).0);
        assert!(!cache_policy("unset", false).0);
        let (allowed, reason) = cache_policy("0", true);
        assert!(!allowed);
        assert!(reason.unwrap().contains("HALOGEN_CACHE_DIR"));
        assert!(now_ms() > 0);
    }
}
