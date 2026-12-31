pub mod client;
pub(crate) mod grader;
pub(crate) mod self_edit;

use brewery_live_daemon::protocol::{CheckpointFormat, PatchRecord, SessionMode};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const INTERRUPTED_SESSION_MESSAGE: &str =
    "The controller stopped before the live session completed.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveSessionStatus {
    Attaching,
    Ready,
    Editing,
    Restoring,
    Closed,
    Expired,
    Failed,
}

impl LiveSessionStatus {
    pub fn key(self) -> &'static str {
        match self {
            Self::Attaching => "attaching",
            Self::Ready => "ready",
            Self::Editing => "editing",
            Self::Restoring => "restoring",
            Self::Closed => "closed",
            Self::Expired => "expired",
            Self::Failed => "failed",
        }
    }

    pub fn is_active(self) -> bool {
        matches!(
            self,
            Self::Attaching | Self::Ready | Self::Editing | Self::Restoring
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveRunStatus {
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl LiveRunStatus {
    pub fn key(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Running)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSessionRecord {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub daemon_session_id: Option<String>,
    pub host_id: String,
    pub mode: SessionMode,
    pub status: LiveSessionStatus,
    pub container_id: String,
    pub container_name: String,
    pub checkpoint_path: String,
    pub checkpoint_format: CheckpointFormat,
    pub api_port: u16,
    pub self_edit_allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_blocking_reason: Option<String>,
    pub prompt_cache_mode: String,
    pub cache_dir_set: bool,
    pub total_tensors: usize,
    pub mapped_tensors: usize,
    pub editable_tensors: usize,
    pub readonly_tensors: usize,
    #[serde(default)]
    pub modified_tensors: Vec<String>,
    pub lease_ttl_secs: u64,
    pub lease_expires_at_ms: u64,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default)]
    pub release_qualified: bool,
    pub qualification_notice: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveEditRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<i64>,
    pub session_id: String,
    pub edit_id: String,
    pub tensor: String,
    pub op: String,
    #[serde(default)]
    pub params: Value,
    pub bytes_modified: u64,
    pub requested_norm: f64,
    pub stored_norm: f64,
    pub max_quant_error: f64,
    pub spill_check_ok: bool,
    #[serde(default)]
    pub patches: Vec<PatchRecord>,
    #[serde(default)]
    pub undone: bool,
    pub created_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveSelfEditSummary {
    pub id: String,
    pub session_id: String,
    pub status: LiveRunStatus,
    pub prompt_digest: String,
    #[serde(default)]
    pub edits_attempted: usize,
    #[serde(default)]
    pub edits_accepted: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registered_eval: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
    #[serde(default)]
    pub release_qualified: bool,
    pub qualification_notice: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveSelfEditRunRecord {
    pub id: String,
    pub session_id: String,
    pub status: LiveRunStatus,
    pub config: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<LiveSelfEditSummary>,
    #[serde(default)]
    pub steps: Vec<Value>,
    #[serde(default)]
    pub random_controls: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
    #[serde(default)]
    pub release_qualified: bool,
    pub qualification_notice: String,
}
