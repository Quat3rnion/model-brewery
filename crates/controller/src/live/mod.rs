pub mod client;
pub(crate) mod grader;
pub mod routes;
pub(crate) mod self_edit;

use brewery_live_daemon::protocol::{CheckpointFormat, PatchRecord, SessionMode};
use client::{DaemonClient, DaemonEndpoint, DaemonError, HeartbeatHandle};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    env,
    fs::OpenOptions,
    io::Read,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::Mutex,
};
use tokio::sync::{Mutex as AsyncMutex, watch};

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

#[derive(Debug, Clone)]
enum HostTransport {
    Local,
    Ssh { alias: String },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct SocketOverride {
    #[serde(default)]
    socket_path: Option<PathBuf>,
    #[serde(default)]
    remote_socket: Option<String>,
    #[serde(default)]
    ssh_alias: Option<String>,
    #[serde(default)]
    token_path: Option<PathBuf>,
}

struct ActiveRun {
    session_id: String,
    cancel_tx: watch::Sender<bool>,
}

pub(crate) struct Service {
    tunnel_dir: PathBuf,
    host_transports: BTreeMap<String, HostTransport>,
    overrides: BTreeMap<String, SocketOverride>,
    default_socket: Option<PathBuf>,
    default_token_path: Option<PathBuf>,
    clients: AsyncMutex<HashMap<String, DaemonClient>>,
    heartbeats: Mutex<HashMap<String, HeartbeatHandle>>,
    active_runs: Mutex<HashMap<String, ActiveRun>>,
}

impl Service {
    pub(crate) fn from_env(
        data_dir: &Path,
        config_value: Option<&Value>,
    ) -> Result<Self, crate::Error> {
        let mut host_transports = BTreeMap::new();
        if let Some(hosts) = config_value
            .and_then(|v| v.get("hosts"))
            .and_then(Value::as_object)
        {
            for (id, entry) in hosts {
                if entry.get("local").and_then(Value::as_bool) == Some(true) {
                    host_transports.insert(id.clone(), HostTransport::Local);
                } else if let Some(alias) = entry.get("ssh").and_then(Value::as_str) {
                    host_transports.insert(
                        id.clone(),
                        HostTransport::Ssh {
                            alias: alias.to_owned(),
                        },
                    );
                }
            }
        }
        let default_socket = env::var_os("BREWERY_LIVE_DAEMON_SOCKET")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let default_token_path = env::var_os("BREWERY_LIVE_DAEMON_TOKEN_PATH")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let overrides = match env::var("BREWERY_LIVE_DAEMON_SOCKETS_JSON") {
            Ok(raw) if !raw.trim().is_empty() => {
                let text = if raw.trim_start().starts_with('{') {
                    raw
                } else {
                    read_private_text(Path::new(raw.trim()), 64 * 1024)?
                };
                serde_json::from_str::<BTreeMap<String, SocketOverride>>(&text)
                    .map_err(|_| "invalid BREWERY_LIVE_DAEMON_SOCKETS_JSON")?
            }
            _ => BTreeMap::new(),
        };
        Ok(Self {
            tunnel_dir: data_dir.join("live-tunnels"),
            host_transports,
            overrides,
            default_socket,
            default_token_path,
            clients: AsyncMutex::new(HashMap::new()),
            heartbeats: Mutex::new(HashMap::new()),
            active_runs: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn has_active(&self) -> bool {
        !self.active_runs.lock().expect("live runs lock").is_empty()
    }

    pub(crate) fn session_has_active_run(&self, session_id: &str) -> bool {
        self.active_runs
            .lock()
            .expect("live runs lock")
            .values()
            .any(|run| run.session_id == session_id)
    }

    pub(crate) fn register_run(
        &self,
        run_id: String,
        session_id: String,
        cancel_tx: watch::Sender<bool>,
    ) {
        self.active_runs.lock().expect("live runs lock").insert(
            run_id,
            ActiveRun {
                session_id,
                cancel_tx,
            },
        );
    }

    pub(crate) fn finish_run(&self, run_id: &str) {
        self.active_runs
            .lock()
            .expect("live runs lock")
            .remove(run_id);
    }

    pub(crate) fn cancel_run(&self, run_id: &str) -> bool {
        if let Some(run) = self.active_runs.lock().expect("live runs lock").get(run_id) {
            let _ = run.cancel_tx.send(true);
            true
        } else {
            false
        }
    }

    pub(crate) fn store_heartbeat(&self, session_id: String, handle: HeartbeatHandle) {
        if let Some(old) = self
            .heartbeats
            .lock()
            .expect("live heartbeats lock")
            .insert(session_id, handle)
        {
            old.stop();
        }
    }

    pub(crate) fn stop_heartbeat(&self, session_id: &str) {
        if let Some(handle) = self
            .heartbeats
            .lock()
            .expect("live heartbeats lock")
            .remove(session_id)
        {
            handle.stop();
        }
    }

    pub(crate) fn heartbeat_error(&self, session_id: &str) -> Option<String> {
        self.heartbeats
            .lock()
            .expect("live heartbeats lock")
            .get(session_id)
            .and_then(HeartbeatHandle::last_error)
    }

    pub(crate) fn default_host(&self, hosts: &[crate::domain::Host]) -> Option<String> {
        if let Some((id, _)) = self
            .host_transports
            .iter()
            .find(|(_, t)| matches!(t, HostTransport::Local))
        {
            return Some(id.clone());
        }
        if let Some(id) = self.overrides.keys().next() {
            return Some(id.clone());
        }
        hosts.first().map(|h| h.id.clone())
    }

    pub(crate) fn host_known(&self, host_id: &str, hosts: &[crate::domain::Host]) -> bool {
        self.overrides.contains_key(host_id)
            || self.host_transports.contains_key(host_id)
            || hosts.iter().any(|h| h.id == host_id)
    }

    fn resolve_endpoint(
        &self,
        host_id: &str,
        ssh_registered: bool,
    ) -> Result<DaemonEndpoint, DaemonError> {
        if let Some(ov) = self.overrides.get(host_id) {
            let token_path = ov
                .token_path
                .as_deref()
                .or(self.default_token_path.as_deref())
                .ok_or_else(|| {
                    DaemonError::Transport("live daemon token path is not configured".into())
                })?;
            let token = read_private_token(token_path)?;
            if let Some(ref ssh_alias) = ov.ssh_alias {
                let remote_socket = ov
                    .remote_socket
                    .clone()
                    .or_else(|| {
                        self.default_socket
                            .as_ref()
                            .and_then(|p| p.to_str().map(str::to_owned))
                    })
                    .ok_or_else(|| {
                        DaemonError::Transport(format!(
                            "remote live daemon socket is not configured for host {host_id}"
                        ))
                    })?;
                return Ok(DaemonEndpoint::SshTunnel {
                    ssh_alias: ssh_alias.clone(),
                    remote_socket,
                    local_socket_dir: self.tunnel_dir.clone(),
                    token,
                });
            }
            let socket_path = ov
                .socket_path
                .clone()
                .or_else(|| self.default_socket.clone())
                .ok_or_else(|| {
                    DaemonError::Transport(format!(
                        "live daemon socket is not configured for host {host_id}"
                    ))
                })?;
            return Ok(DaemonEndpoint::Local { socket_path, token });
        }

        let token_path = self.default_token_path.as_deref().ok_or_else(|| {
            DaemonError::Transport("BREWERY_LIVE_DAEMON_TOKEN_PATH is not configured".into())
        })?;
        let socket_path = self.default_socket.as_deref().ok_or_else(|| {
            DaemonError::Transport("BREWERY_LIVE_DAEMON_SOCKET is not configured".into())
        })?;
        let token = read_private_token(token_path)?;
        match self.host_transports.get(host_id) {
            Some(HostTransport::Local) => Ok(DaemonEndpoint::Local {
                socket_path: socket_path.to_path_buf(),
                token,
            }),
            Some(HostTransport::Ssh { alias }) => {
                let remote_socket = socket_path
                    .to_str()
                    .ok_or_else(|| {
                        DaemonError::Transport("remote socket path must be valid UTF-8".into())
                    })?
                    .to_owned();
                Ok(DaemonEndpoint::SshTunnel {
                    ssh_alias: alias.clone(),
                    remote_socket,
                    local_socket_dir: self.tunnel_dir.clone(),
                    token,
                })
            }
            None if ssh_registered => {
                let remote_socket = socket_path
                    .to_str()
                    .ok_or_else(|| {
                        DaemonError::Transport("remote socket path must be valid UTF-8".into())
                    })?
                    .to_owned();
                Ok(DaemonEndpoint::SshTunnel {
                    ssh_alias: host_id.to_owned(),
                    remote_socket,
                    local_socket_dir: self.tunnel_dir.clone(),
                    token,
                })
            }
            None => Err(DaemonError::Transport(format!(
                "no live daemon transport configured for host {host_id}"
            ))),
        }
    }

    pub(crate) async fn client(
        &self,
        host_id: &str,
        ssh_registered: bool,
    ) -> Result<DaemonClient, DaemonError> {
        let mut clients = self.clients.lock().await;
        if let Some(existing) = clients.get(host_id) {
            return Ok(existing.clone());
        }
        let endpoint = self.resolve_endpoint(host_id, ssh_registered)?;
        let client = DaemonClient::connect(endpoint).await?;
        clients.insert(host_id.to_owned(), client.clone());
        Ok(client)
    }
}

fn read_private_text(path: &Path, max_bytes: u64) -> Result<String, crate::Error> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    // SAFETY: geteuid has no arguments and no memory or process side effects.
    let uid = unsafe { libc::geteuid() };
    if !meta.is_file() || meta.mode() & 0o077 != 0 || meta.uid() != uid || meta.len() > max_bytes {
        return Err("live daemon config/token file must be private, owned, and regular".into());
    }
    let mut raw = String::new();
    file.take(max_bytes + 1).read_to_string(&mut raw)?;
    if raw.len() as u64 > max_bytes {
        return Err("live daemon config/token file exceeds size limit".into());
    }
    Ok(raw)
}

fn read_private_token(path: &Path) -> Result<String, DaemonError> {
    let raw = read_private_text(path, 4096)
        .map_err(|e| DaemonError::Transport(format!("read daemon token file: {e}")))?;
    let token = raw.trim().to_owned();
    if token.is_empty() || token.contains(['\r', '\n', '\0']) {
        return Err(DaemonError::Transport("invalid daemon bearer token".into()));
    }
    Ok(token)
}
