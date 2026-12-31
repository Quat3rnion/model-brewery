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
    sync::{Arc, Mutex},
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum SessionOp {
    SelfEditStarting,
    SelfEditRunning(String),
    Deleting,
}

#[derive(Default)]
struct LiveRuntimeState {
    session_ops: HashMap<String, SessionOp>,
    active_runs: HashMap<String, watch::Sender<bool>>,
}

pub(crate) struct SessionOpGuard {
    service: Arc<Service>,
    session_id: String,
    run_id: Option<String>,
}

impl Drop for SessionOpGuard {
    fn drop(&mut self) {
        let mut state = self.service.state.lock().expect("live state lock");
        state.session_ops.remove(&self.session_id);
        if let Some(ref run_id) = self.run_id {
            state.active_runs.remove(run_id);
        }
    }
}

pub(crate) struct Service {
    tunnel_dir: PathBuf,
    host_transports: BTreeMap<String, HostTransport>,
    overrides: BTreeMap<String, SocketOverride>,
    default_socket: Option<PathBuf>,
    default_token_path: Option<PathBuf>,
    clients: AsyncMutex<HashMap<String, DaemonClient>>,
    heartbeats: Mutex<HashMap<String, HeartbeatHandle>>,
    state: Mutex<LiveRuntimeState>,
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
            state: Mutex::new(LiveRuntimeState::default()),
        })
    }

    pub(crate) fn has_active(&self) -> bool {
        let state = self.state.lock().expect("live state lock");
        !state.active_runs.is_empty() || !state.session_ops.is_empty()
    }

    pub(crate) fn try_reserve_self_edit(
        self: &Arc<Self>,
        session_id: &str,
    ) -> Result<SessionOpGuard, &'static str> {
        let mut state = self.state.lock().expect("live state lock");
        match state.session_ops.get(session_id) {
            Some(SessionOp::SelfEditStarting | SessionOp::SelfEditRunning(_)) => {
                return Err("a self-edit run is already active on this live session");
            }
            Some(SessionOp::Deleting) => {
                return Err("cannot start self-edit while live session is being deleted");
            }
            None => {}
        }
        state
            .session_ops
            .insert(session_id.to_owned(), SessionOp::SelfEditStarting);
        Ok(SessionOpGuard {
            service: Arc::clone(self),
            session_id: session_id.to_owned(),
            run_id: None,
        })
    }

    pub(crate) fn try_reserve_delete(
        self: &Arc<Self>,
        session_id: &str,
    ) -> Result<SessionOpGuard, &'static str> {
        let mut state = self.state.lock().expect("live state lock");
        match state.session_ops.get(session_id) {
            Some(SessionOp::SelfEditStarting | SessionOp::SelfEditRunning(_)) => {
                return Err("cannot delete live session while a self-edit run is active");
            }
            Some(SessionOp::Deleting) => {
                return Err("live session deletion is already in progress");
            }
            None => {}
        }
        state
            .session_ops
            .insert(session_id.to_owned(), SessionOp::Deleting);
        Ok(SessionOpGuard {
            service: Arc::clone(self),
            session_id: session_id.to_owned(),
            run_id: None,
        })
    }

    pub(crate) fn promote_self_edit(
        &self,
        guard: &mut SessionOpGuard,
        run_id: String,
        cancel_tx: watch::Sender<bool>,
    ) {
        let mut state = self.state.lock().expect("live state lock");
        state.session_ops.insert(
            guard.session_id.clone(),
            SessionOp::SelfEditRunning(run_id.clone()),
        );
        state.active_runs.insert(run_id.clone(), cancel_tx);
        guard.run_id = Some(run_id);
    }

    pub(crate) fn cancel_run(&self, run_id: &str) -> bool {
        if let Some(cancel_tx) = self
            .state
            .lock()
            .expect("live state lock")
            .active_runs
            .get(run_id)
        {
            let _ = cancel_tx.send(true);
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
        {
            let clients = self.clients.lock().await;
            if let Some(existing) = clients.get(host_id) {
                return Ok(existing.clone());
            }
        }
        let endpoint = self.resolve_endpoint(host_id, ssh_registered)?;
        let client = DaemonClient::connect(endpoint).await?;
        let mut clients = self.clients.lock().await;
        if let Some(existing) = clients.get(host_id) {
            let winner = existing.clone();
            drop(clients);
            client.close().await;
            return Ok(winner);
        }
        clients.insert(host_id.to_owned(), client.clone());
        Ok(client)
    }

    pub(crate) async fn evict_client(&self, host_id: &str) {
        let removed = self.clients.lock().await.remove(host_id);
        if let Some(client) = removed {
            client.close().await;
        }
    }

    pub(crate) async fn evict_if_stale(&self, host_id: &str, err: &DaemonError) {
        let stale = matches!(
            err,
            DaemonError::Transport(_)
                | DaemonError::Protocol(_)
                | DaemonError::VersionMismatch { .. }
                | DaemonError::ProtocolMismatch { .. }
                | DaemonError::Api {
                    status: 401 | 403,
                    ..
                }
        );
        if stale {
            self.evict_client(host_id).await;
        }
    }

    pub(crate) async fn evict_if_error_message(&self, host_id: &str, message: &str) {
        if message.contains("live daemon transport error:")
            || message.contains("live daemon protocol error:")
            || message.contains("live daemon version mismatch:")
            || message.contains("live daemon protocol mismatch:")
        {
            self.evict_client(host_id).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brewery_live_daemon::protocol::{DaemonCapabilities, HandshakeResponse, PROTOCOL_VERSION};
    use std::{fs, os::unix::fs::PermissionsExt};
    use tokio::net::UnixListener;

    #[test]
    fn session_op_reservations_prevent_overlap_and_release_on_drop() {
        let dir = tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let svc = Arc::new(Service::from_env(dir.path(), None).unwrap());
        assert!(!svc.has_active());

        let mut edit_guard = svc.try_reserve_self_edit("s-1").unwrap();
        assert!(svc.has_active());
        assert!(svc.try_reserve_self_edit("s-1").is_err());
        assert!(svc.try_reserve_delete("s-1").is_err());

        let (tx, rx) = watch::channel(false);
        svc.promote_self_edit(&mut edit_guard, "run-1".into(), tx);
        assert!(svc.cancel_run("run-1"));
        assert!(*rx.borrow());

        drop(edit_guard);
        assert!(!svc.has_active());
        assert!(!svc.cancel_run("run-1"));

        let del_guard = svc.try_reserve_delete("s-1").unwrap();
        assert!(svc.has_active());
        assert!(svc.try_reserve_self_edit("s-1").is_err());
        assert!(svc.try_reserve_delete("s-1").is_err());
        drop(del_guard);
        assert!(!svc.has_active());
    }

    #[tokio::test]
    async fn client_eviction_closes_and_reconnects() {
        let dir = tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let sock = dir.path().join("evict.sock");
        let token_path = dir.path().join("evict.token");
        fs::write(&token_path, "secret-token").unwrap();
        fs::set_permissions(&token_path, fs::Permissions::from_mode(0o600)).unwrap();

        let listener = UnixListener::bind(&sock).unwrap();
        let app = axum::Router::new().route(
            "/v1/handshake",
            axum::routing::get(|| async {
                axum::Json(HandshakeResponse {
                    protocol_version: PROTOCOL_VERSION,
                    workspace_version: client::CONTROLLER_VERSION.to_owned(),
                    capabilities: DaemonCapabilities {
                        attach_mode: true,
                        isolated_mode: false,
                        hgn_v2: true,
                        loom: true,
                        registered_eval: false,
                        export: false,
                        probe_embedded: false,
                        gpu_lock_enabled: false,
                    },
                })
            }),
        );
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });

        let mut host_transports = BTreeMap::new();
        host_transports.insert("local".into(), HostTransport::Local);
        let svc = Service {
            tunnel_dir: dir.path().join("tunnels"),
            host_transports,
            overrides: BTreeMap::new(),
            default_socket: Some(sock),
            default_token_path: Some(token_path),
            clients: AsyncMutex::new(HashMap::new()),
            heartbeats: Mutex::new(HashMap::new()),
            state: Mutex::new(LiveRuntimeState::default()),
        };

        let first = svc.client("local", false).await.unwrap();
        let cached = svc.client("local", false).await.unwrap();
        assert_eq!(format!("{first:?}"), format!("{cached:?}"));

        svc.evict_if_stale("local", &DaemonError::Transport("broken pipe".into()))
            .await;
        assert!(!svc.clients.lock().await.contains_key("local"));
        let reconnected = svc.client("local", false).await.unwrap();
        assert!(reconnected.handshake().await.is_ok());

        let _ = tx.send(());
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
