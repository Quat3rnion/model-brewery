#[cfg(test)]
use brewery_live_daemon::protocol::AttachRequest;
use brewery_live_daemon::protocol::{
    AskRequest, AskResponse, CheckRestoreResponse, ContainerInfo, CreateSessionRequest,
    EditRequest, EditResponse, ErrorBody, ExportLoraRequest, ExportLoraResponse, ExportRequest,
    ExportResponse, HandshakeResponse, HeartbeatResponse, PROTOCOL_VERSION, ProxyChatRequest,
    ReadRequest, RegisteredEvalRequest, RegisteredEvalSummary, RestoreRequest, RestoreResponse,
    ScaledDeltaRequest, SessionStatus, SnapshotDeltaRequest, TensorQuery, UndoRequest,
};
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{
    fmt,
    fs::DirBuilder,
    os::unix::{ffi::OsStrExt, fs::DirBuilderExt, fs::PermissionsExt},
    path::{Component, Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
    process::{Child, Command},
    sync::watch,
};
use uuid::Uuid;

pub const CONTROLLER_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_EXPORT_TIMEOUT: Duration = Duration::from_secs(300);
const SSH_READY_TIMEOUT: Duration = Duration::from_secs(10);
const SSH_POLL_INTERVAL: Duration = Duration::from_millis(50);
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_UNIX_PATH_BYTES: usize = 104;

#[derive(Debug)]
pub enum DaemonError {
    Api {
        status: u16,
        code: String,
        message: String,
    },
    VersionMismatch {
        expected: String,
        actual: String,
    },
    ProtocolMismatch {
        expected: u32,
        actual: u32,
    },
    Transport(String),
    Protocol(String),
}

impl fmt::Display for DaemonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api {
                status,
                code,
                message,
            } => write!(f, "{code}: {message} (HTTP {status})"),
            Self::VersionMismatch { expected, actual } => write!(
                f,
                "live daemon version mismatch: controller is {expected}, daemon is {actual}; upgrade controller and brewery-live-daemon together"
            ),
            Self::ProtocolMismatch { expected, actual } => write!(
                f,
                "live daemon protocol mismatch: expected {expected}, got {actual}; upgrade controller and brewery-live-daemon together"
            ),
            Self::Transport(msg) => write!(f, "live daemon transport error: {msg}"),
            Self::Protocol(msg) => write!(f, "live daemon protocol error: {msg}"),
        }
    }
}

impl std::error::Error for DaemonError {}

pub type Result<T> = std::result::Result<T, DaemonError>;

#[derive(Clone)]
pub enum DaemonEndpoint {
    Local {
        socket_path: PathBuf,
        token: String,
    },
    SshTunnel {
        ssh_alias: String,
        remote_socket: String,
        local_socket_dir: PathBuf,
        token: String,
    },
}

impl fmt::Debug for DaemonEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local { socket_path, .. } => f
                .debug_struct("Local")
                .field("socket_path", socket_path)
                .field("token", &"<redacted>")
                .finish(),
            Self::SshTunnel {
                ssh_alias,
                remote_socket,
                local_socket_dir,
                ..
            } => f
                .debug_struct("SshTunnel")
                .field("ssh_alias", ssh_alias)
                .field("remote_socket", remote_socket)
                .field("local_socket_dir", local_socket_dir)
                .field("token", &"<redacted>")
                .finish(),
        }
    }
}

fn validate_ssh_alias(alias: &str) -> Result<()> {
    if alias.is_empty()
        || alias.len() > 128
        || alias.starts_with('-')
        || !alias
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@'))
    {
        return Err(DaemonError::Transport("invalid SSH host alias".into()));
    }
    Ok(())
}

fn validate_remote_socket(remote_socket: &str) -> Result<()> {
    let path = Path::new(remote_socket);
    if remote_socket.is_empty()
        || !remote_socket.starts_with('/')
        || remote_socket.contains([':', '\r', '\n', '\0'])
        || remote_socket.bytes().any(|b| b.is_ascii_whitespace())
        || path.components().any(|c| matches!(c, Component::ParentDir))
    {
        return Err(DaemonError::Transport(
            "remote_socket must be an absolute path without '..', whitespace, or ':'".into(),
        ));
    }
    Ok(())
}

fn validate_local_socket_path(local_socket: &Path) -> Result<()> {
    let raw = local_socket
        .to_str()
        .ok_or_else(|| DaemonError::Transport("local socket path must be valid UTF-8".into()))?;
    if !local_socket.is_absolute()
        || raw.contains([':', '\r', '\n', '\0'])
        || local_socket
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(DaemonError::Transport(
            "local socket path must be absolute without '..' or ':'".into(),
        ));
    }
    if local_socket.as_os_str().as_bytes().len() >= MAX_UNIX_PATH_BYTES {
        return Err(DaemonError::Transport(
            "local socket path exceeds Unix domain socket length limit".into(),
        ));
    }
    Ok(())
}

fn validate_token(token: &str) -> Result<()> {
    if token.is_empty() || token.contains(['\r', '\n', '\0']) {
        return Err(DaemonError::Transport("invalid daemon bearer token".into()));
    }
    Ok(())
}

pub fn build_ssh_tunnel_args(
    ssh_alias: &str,
    remote_socket: &str,
    local_socket: &Path,
) -> Result<Vec<String>> {
    validate_ssh_alias(ssh_alias)?;
    validate_remote_socket(remote_socket)?;
    validate_local_socket_path(local_socket)?;
    Ok(vec![
        "-NT".into(),
        "-o".into(),
        "ExitOnForwardFailure=yes".into(),
        "-o".into(),
        "StrictHostKeyChecking=yes".into(),
        "-o".into(),
        "BatchMode=yes".into(),
        "-L".into(),
        format!("{}:{}", local_socket.display(), remote_socket),
        ssh_alias.into(),
    ])
}

const MAX_SSH_STDERR_BYTES: usize = 4096;
const SSH_STDERR_DRAIN_GRACE: Duration = Duration::from_millis(250);

struct StderrDrain {
    captured: Arc<Mutex<Vec<u8>>>,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl StderrDrain {
    fn spawn<R: tokio::io::AsyncRead + Unpin + Send + 'static>(mut reader: R) -> Self {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_task = Arc::clone(&captured);
        let task = tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut cap = captured_task.lock().unwrap();
                        let remaining = MAX_SSH_STDERR_BYTES.saturating_sub(cap.len());
                        if remaining > 0 {
                            let take = n.min(remaining);
                            cap.extend_from_slice(&buf[..take]);
                        }
                    }
                }
            }
        });
        Self {
            captured,
            task: Mutex::new(Some(task)),
        }
    }

    async fn take_detail(self, grace: Duration) -> String {
        let task = self.task.lock().unwrap().take();
        if let Some(mut task) = task
            && tokio::time::timeout(grace, &mut task).await.is_err()
        {
            task.abort();
        }
        let captured = self.captured.lock().unwrap();
        String::from_utf8_lossy(&captured).trim().to_owned()
    }

    fn abort(&self) {
        if let Some(task) = self.task.lock().unwrap().take() {
            task.abort();
        }
    }
}

impl Drop for StderrDrain {
    fn drop(&mut self) {
        self.abort();
    }
}

struct TunnelGuard {
    child: Mutex<Option<Child>>,
    stderr_drain: Mutex<Option<StderrDrain>>,
    local_socket: PathBuf,
}

impl TunnelGuard {
    async fn spawn(ssh_alias: &str, remote_socket: &str, local_socket_dir: &Path) -> Result<Self> {
        ensure_private_dir(local_socket_dir)?;
        let short_id = Uuid::new_v4().simple().to_string();
        let local_socket = local_socket_dir.join(format!("ld-{}.sock", &short_id[..12]));
        let args = build_ssh_tunnel_args(ssh_alias, remote_socket, &local_socket)?;
        let mut child = Command::new("ssh")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| DaemonError::Transport(format!("failed to spawn ssh tunnel: {e}")))?;
        let mut stderr_drain = child.stderr.take().map(StderrDrain::spawn);

        let deadline = tokio::time::Instant::now() + SSH_READY_TIMEOUT;
        loop {
            if local_socket.exists() {
                return Ok(Self {
                    child: Mutex::new(Some(child)),
                    stderr_drain: Mutex::new(stderr_drain),
                    local_socket,
                });
            }
            if let Some(status) = child
                .try_wait()
                .map_err(|e| DaemonError::Transport(format!("ssh tunnel wait failed: {e}")))?
            {
                let detail = match stderr_drain.take() {
                    Some(drain) => drain.take_detail(SSH_STDERR_DRAIN_GRACE).await,
                    None => String::new(),
                };
                let _ = std::fs::remove_file(&local_socket);
                return Err(DaemonError::Transport(if detail.is_empty() {
                    format!("ssh tunnel exited early with {status}")
                } else {
                    format!("ssh tunnel exited early with {status}: {detail}")
                }));
            }
            if tokio::time::Instant::now() >= deadline {
                let _ = child.start_kill();
                let _ = child.wait().await;
                if let Some(drain) = stderr_drain.take() {
                    drain.abort();
                }
                let _ = std::fs::remove_file(&local_socket);
                return Err(DaemonError::Transport(
                    "timed out waiting for SSH forwarded live-daemon socket".into(),
                ));
            }
            tokio::time::sleep(SSH_POLL_INTERVAL).await;
        }
    }

    async fn close(&self) {
        let child = self.child.lock().unwrap().take();
        if let Some(mut child) = child {
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
        if let Some(drain) = self.stderr_drain.lock().unwrap().take() {
            drain.abort();
        }
        let _ = std::fs::remove_file(&self.local_socket);
    }
}

impl Drop for TunnelGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.lock().unwrap().take() {
            let _ = child.start_kill();
        }
        if let Some(drain) = self.stderr_drain.lock().unwrap().take() {
            drain.abort();
        }
        let _ = std::fs::remove_file(&self.local_socket);
    }
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    if !dir.exists() {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| DaemonError::Transport(format!("create tunnel socket dir: {e}")))?;
    }
    let meta = std::fs::symlink_metadata(dir)
        .map_err(|e| DaemonError::Transport(format!("stat tunnel socket dir: {e}")))?;
    if !meta.is_dir() {
        return Err(DaemonError::Transport(
            "local_socket_dir must be a directory".into(),
        ));
    }
    if meta.permissions().mode() & 0o077 != 0 {
        return Err(DaemonError::Transport(
            "local_socket_dir must be private (mode 0700)".into(),
        ));
    }
    Ok(())
}

pub struct HeartbeatHandle {
    stop_tx: watch::Sender<bool>,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    last_error: Arc<Mutex<Option<String>>>,
}

impl HeartbeatHandle {
    pub fn stop(&self) {
        let _ = self.stop_tx.send(true);
        if let Some(task) = self.task.lock().unwrap().take() {
            task.abort();
        }
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().unwrap().clone()
    }
}

impl Drop for HeartbeatHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

struct DaemonClientInner {
    socket_path: PathBuf,
    token: String,
    tunnel: Option<TunnelGuard>,
}

#[derive(Clone)]
pub struct DaemonClient {
    inner: Arc<DaemonClientInner>,
}

impl fmt::Debug for DaemonClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaemonClient")
            .field("socket_path", &self.inner.socket_path)
            .field("tunneled", &self.inner.tunnel.is_some())
            .field("token", &"<redacted>")
            .finish()
    }
}

#[derive(Deserialize)]
struct ContainersEnvelope {
    containers: Vec<ContainerInfo>,
}

#[cfg(test)]
#[derive(Deserialize)]
struct SessionsEnvelope {
    sessions: Vec<SessionStatus>,
}

impl DaemonClient {
    pub async fn connect(endpoint: DaemonEndpoint) -> Result<Self> {
        let (socket_path, token, tunnel) = match endpoint {
            DaemonEndpoint::Local { socket_path, token } => {
                validate_token(&token)?;
                (socket_path, token, None)
            }
            DaemonEndpoint::SshTunnel {
                ssh_alias,
                remote_socket,
                local_socket_dir,
                token,
            } => {
                validate_token(&token)?;
                let guard =
                    TunnelGuard::spawn(&ssh_alias, &remote_socket, &local_socket_dir).await?;
                let sock = guard.local_socket.clone();
                (sock, token, Some(guard))
            }
        };
        let client = Self {
            inner: Arc::new(DaemonClientInner {
                socket_path,
                token,
                tunnel,
            }),
        };
        let hs = client.handshake().await?;
        if hs.protocol_version != PROTOCOL_VERSION {
            return Err(DaemonError::ProtocolMismatch {
                expected: PROTOCOL_VERSION,
                actual: hs.protocol_version,
            });
        }
        if hs.workspace_version != CONTROLLER_VERSION {
            return Err(DaemonError::VersionMismatch {
                expected: CONTROLLER_VERSION.to_owned(),
                actual: hs.workspace_version,
            });
        }
        Ok(client)
    }

    pub async fn close(&self) {
        if let Some(tunnel) = &self.inner.tunnel {
            tunnel.close().await;
        }
    }

    pub async fn handshake(&self) -> Result<HandshakeResponse> {
        self.get_json("/v1/handshake", DEFAULT_REQUEST_TIMEOUT)
            .await
    }

    pub async fn list_containers(&self) -> Result<Vec<ContainerInfo>> {
        let env: ContainersEnvelope = self
            .get_json("/v1/containers", DEFAULT_REQUEST_TIMEOUT)
            .await?;
        Ok(env.containers)
    }

    pub async fn create_session(&self, req: &CreateSessionRequest) -> Result<SessionStatus> {
        let timeout = match req {
            CreateSessionRequest::Attach(_) => Duration::from_secs(180),
            CreateSessionRequest::Isolated(iso) => {
                Duration::from_secs(iso.startup_timeout_secs.unwrap_or(180).saturating_add(60))
            }
        };
        self.post_json("/v1/sessions", req, timeout).await
    }

    #[cfg(test)]
    pub async fn attach_session(
        &self,
        req: brewery_live_daemon::protocol::AttachRequest,
    ) -> Result<SessionStatus> {
        self.create_session(&CreateSessionRequest::Attach(req))
            .await
    }

    #[cfg(test)]
    pub async fn list_sessions(&self) -> Result<Vec<SessionStatus>> {
        let env: SessionsEnvelope = self
            .get_json("/v1/sessions", DEFAULT_REQUEST_TIMEOUT)
            .await?;
        Ok(env.sessions)
    }

    pub async fn get_session(&self, id: &str) -> Result<SessionStatus> {
        let path = format!("/v1/sessions/{}", encode_segment(id));
        self.get_json(&path, DEFAULT_REQUEST_TIMEOUT).await
    }

    pub async fn delete_session(&self, id: &str) -> Result<SessionStatus> {
        let path = format!("/v1/sessions/{}", encode_segment(id));
        self.request_json::<(), _>("DELETE", &path, None, Duration::from_secs(60))
            .await
    }

    pub async fn heartbeat(&self, id: &str) -> Result<HeartbeatResponse> {
        let path = format!("/v1/sessions/{}/heartbeat", encode_segment(id));
        self.request_json::<(), _>("POST", &path, None, DEFAULT_REQUEST_TIMEOUT)
            .await
    }

    pub async fn list_tensors(&self, id: &str, query: &TensorQuery) -> Result<Value> {
        let mut params = Vec::new();
        if let Some(offset) = query.offset {
            params.push(format!("offset={offset}"));
        }
        if let Some(limit) = query.limit {
            params.push(format!("limit={limit}"));
        }
        if let Some(ref q) = query.query {
            params.push(format!("query={}", encode_segment(q)));
        }
        if let Some(editable_only) = query.editable_only {
            params.push(format!("editable_only={editable_only}"));
        }
        let path = if params.is_empty() {
            format!("/v1/sessions/{}/tensors", encode_segment(id))
        } else {
            format!(
                "/v1/sessions/{}/tensors?{}",
                encode_segment(id),
                params.join("&")
            )
        };
        self.get_json(&path, DEFAULT_REQUEST_TIMEOUT).await
    }

    pub async fn read_tensor(&self, id: &str, req: &ReadRequest) -> Result<Value> {
        let path = format!("/v1/sessions/{}/read", encode_segment(id));
        self.post_json(&path, req, DEFAULT_REQUEST_TIMEOUT).await
    }

    pub async fn edit_tensor(&self, id: &str, req: &EditRequest) -> Result<EditResponse> {
        let path = format!("/v1/sessions/{}/edit", encode_segment(id));
        let timeout = Duration::from_secs(req.drain_timeout_secs.unwrap_or(15).saturating_add(60));
        self.post_json(&path, req, timeout).await
    }

    pub async fn snapshot_delta(&self, id: &str, req: &SnapshotDeltaRequest) -> Result<Value> {
        let path = format!("/v1/sessions/{}/snapshot-delta", encode_segment(id));
        self.post_json(&path, req, Duration::from_secs(180)).await
    }

    pub async fn scaled_delta(&self, id: &str, req: &ScaledDeltaRequest) -> Result<Value> {
        let path = format!("/v1/sessions/{}/scaled-delta", encode_segment(id));
        let timeout = Duration::from_secs(req.drain_timeout_secs.unwrap_or(15).saturating_add(180));
        self.post_json(&path, req, timeout).await
    }

    pub async fn undo(&self, id: &str, req: &UndoRequest) -> Result<Value> {
        let path = format!("/v1/sessions/{}/undo", encode_segment(id));
        self.post_json(&path, req, DEFAULT_REQUEST_TIMEOUT).await
    }

    pub async fn restore(&self, id: &str, req: &RestoreRequest) -> Result<RestoreResponse> {
        let path = format!("/v1/sessions/{}/restore", encode_segment(id));
        self.post_json(&path, req, Duration::from_secs(180)).await
    }

    pub async fn check_restore(&self, id: &str) -> Result<CheckRestoreResponse> {
        let path = format!("/v1/sessions/{}/check-restore", encode_segment(id));
        self.request_json::<(), _>("POST", &path, None, DEFAULT_REQUEST_TIMEOUT)
            .await
    }

    pub async fn ask(&self, id: &str, req: &AskRequest) -> Result<AskResponse> {
        let path = format!("/v1/sessions/{}/ask", encode_segment(id));
        let timeout = Duration::from_secs(req.timeout_secs.unwrap_or(120).saturating_add(30));
        self.post_json(&path, req, timeout).await
    }

    pub async fn proxy_chat(&self, id: &str, req: &ProxyChatRequest) -> Result<Value> {
        let path = format!("/v1/sessions/{}/proxy-chat", encode_segment(id));
        let timeout = Duration::from_secs(req.timeout_secs.unwrap_or(180).saturating_add(30));
        self.post_json(&path, req, timeout).await
    }

    pub async fn registered_eval(
        &self,
        id: &str,
        req: &RegisteredEvalRequest,
    ) -> Result<RegisteredEvalSummary> {
        let path = format!("/v1/sessions/{}/registered-eval", encode_segment(id));
        let timeout =
            Duration::from_secs(req.timeout_secs.unwrap_or(120).saturating_mul(16).max(600));
        self.post_json(&path, req, timeout).await
    }

    pub async fn export(&self, id: &str, req: &ExportRequest) -> Result<ExportResponse> {
        let path = format!("/v1/sessions/{}/export", encode_segment(id));
        self.post_json(&path, req, DEFAULT_EXPORT_TIMEOUT).await
    }

    pub async fn export_lora(
        &self,
        id: &str,
        req: &ExportLoraRequest,
    ) -> Result<ExportLoraResponse> {
        let path = format!("/v1/sessions/{}/export-lora", encode_segment(id));
        self.post_json(&path, req, DEFAULT_EXPORT_TIMEOUT).await
    }

    pub async fn health(&self, id: &str) -> Result<Value> {
        let path = format!("/v1/sessions/{}/health", encode_segment(id));
        self.get_json(&path, DEFAULT_REQUEST_TIMEOUT).await
    }

    #[cfg(test)]
    pub async fn slots(&self, id: &str) -> Result<Value> {
        let path = format!("/v1/sessions/{}/slots", encode_segment(id));
        self.get_json(&path, DEFAULT_REQUEST_TIMEOUT).await
    }

    pub async fn models(&self, id: &str) -> Result<Value> {
        let path = format!("/v1/sessions/{}/models", encode_segment(id));
        self.get_json(&path, DEFAULT_REQUEST_TIMEOUT).await
    }

    pub fn spawn_heartbeat(&self, session_id: String, interval: Duration) -> HeartbeatHandle {
        let (stop_tx, mut stop_rx) = watch::channel(false);
        let last_error = Arc::new(Mutex::new(None));
        let last_error_task = Arc::clone(&last_error);
        let client = self.clone();
        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = stop_rx.changed() => {
                        if changed.is_err() || *stop_rx.borrow() {
                            break;
                        }
                    }
                    () = tokio::time::sleep(interval) => {
                        if *stop_rx.borrow() {
                            break;
                        }
                        let outcome = tokio::select! {
                            changed = stop_rx.changed() => {
                                if changed.is_err() || *stop_rx.borrow() {
                                    break;
                                }
                                continue;
                            }
                            res = client.heartbeat(&session_id) => res,
                        };
                        match outcome {
                            Ok(_) => {
                                *last_error_task.lock().unwrap() = None;
                            }
                            Err(err) => {
                                let terminal = matches!(
                                    err,
                                    DaemonError::Api {
                                        status: 404 | 409,
                                        ..
                                    }
                                );
                                *last_error_task.lock().unwrap() = Some(err.to_string());
                                if terminal {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        });
        HeartbeatHandle {
            stop_tx,
            task: Mutex::new(Some(task)),
            last_error,
        }
    }

    async fn get_json<Resp: DeserializeOwned>(
        &self,
        path: &str,
        timeout: Duration,
    ) -> Result<Resp> {
        self.request_json::<(), _>("GET", path, None, timeout).await
    }

    async fn post_json<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        path: &str,
        body: &Req,
        timeout: Duration,
    ) -> Result<Resp> {
        self.request_json("POST", path, Some(body), timeout).await
    }

    async fn request_json<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        method: &str,
        path: &str,
        body: Option<&Req>,
        timeout: Duration,
    ) -> Result<Resp> {
        if !path.starts_with('/') || path.contains(['\r', '\n', '\0']) {
            return Err(DaemonError::Protocol("invalid request path".into()));
        }
        let payload = match body {
            Some(value) => Some(
                serde_json::to_vec(value)
                    .map_err(|e| DaemonError::Protocol(format!("encode request JSON: {e}")))?,
            ),
            None => None,
        };
        let (status, resp_body) = tokio::time::timeout(
            timeout,
            unix_http_request(
                &self.inner.socket_path,
                &self.inner.token,
                method,
                path,
                payload.as_deref(),
            ),
        )
        .await
        .map_err(|_| DaemonError::Transport(format!("{method} {path} timed out")))??;

        if status >= 400 {
            if let Ok(err) = serde_json::from_slice::<ErrorBody>(&resp_body) {
                return Err(DaemonError::Api {
                    status,
                    code: err.code,
                    message: err.message,
                });
            }
            let message = String::from_utf8_lossy(&resp_body).trim().to_owned();
            return Err(DaemonError::Api {
                status,
                code: format!("http_{status}"),
                message,
            });
        }
        serde_json::from_slice(&resp_body)
            .map_err(|e| DaemonError::Protocol(format!("decode response JSON for {path}: {e}")))
    }
}

fn encode_segment(value: &str) -> String {
    utf8_percent_encode(value, NON_ALPHANUMERIC).to_string()
}

async fn unix_http_request(
    socket_path: &Path,
    token: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
) -> Result<(u16, Vec<u8>)> {
    let mut stream = UnixStream::connect(socket_path)
        .await
        .map_err(|e| DaemonError::Transport(format!("connect {}: {e}", socket_path.display())))?;

    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n"
    );
    if let Some(bytes) = body {
        head.push_str("Content-Type: application/json\r\n");
        head.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
    }
    head.push_str("\r\n");
    stream
        .write_all(head.as_bytes())
        .await
        .map_err(|e| DaemonError::Transport(format!("write request headers: {e}")))?;
    if let Some(bytes) = body {
        stream
            .write_all(bytes)
            .await
            .map_err(|e| DaemonError::Transport(format!("write request body: {e}")))?;
    }
    stream
        .flush()
        .await
        .map_err(|e| DaemonError::Transport(format!("flush request: {e}")))?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let status_bytes = read_bounded_line(&mut reader, &mut line, MAX_HEADER_BYTES).await?;
    if status_bytes == 0 {
        return Err(DaemonError::Protocol("empty HTTP response".into()));
    }
    let status = parse_status_line(&line)?;

    let mut header_bytes = status_bytes;
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        line.clear();
        let n = read_bounded_line(&mut reader, &mut line, MAX_HEADER_BYTES).await?;
        if n == 0 {
            return Err(DaemonError::Protocol(
                "EOF while reading HTTP response headers".into(),
            ));
        }
        header_bytes = header_bytes.saturating_add(n);
        if header_bytes > MAX_HEADER_BYTES {
            return Err(DaemonError::Protocol(
                "HTTP response headers exceed size limit".into(),
            ));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        let Some((name, value)) = trimmed.split_once(':') else {
            return Err(DaemonError::Protocol("malformed HTTP header line".into()));
        };
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            let parsed = value
                .parse::<usize>()
                .map_err(|e| DaemonError::Protocol(format!("invalid Content-Length: {e}")))?;
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding")
            && value
                .split(',')
                .any(|part| part.trim().eq_ignore_ascii_case("chunked"))
        {
            chunked = true;
        }
    }

    let resp_body = if matches!(status, 204 | 304) {
        Vec::new()
    } else if chunked {
        read_chunked_body(&mut reader, MAX_BODY_BYTES).await?
    } else if let Some(len) = content_length {
        if len > MAX_BODY_BYTES {
            return Err(DaemonError::Protocol(
                "HTTP response body exceeds size limit".into(),
            ));
        }
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .await
            .map_err(|e| DaemonError::Transport(format!("read response body: {e}")))?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .take((MAX_BODY_BYTES as u64) + 1)
            .read_to_end(&mut buf)
            .await
            .map_err(|e| DaemonError::Transport(format!("read response body: {e}")))?;
        if buf.len() > MAX_BODY_BYTES {
            return Err(DaemonError::Protocol(
                "HTTP response body exceeds size limit".into(),
            ));
        }
        buf
    };
    Ok((status, resp_body))
}

fn parse_status_line(line: &str) -> Result<u16> {
    let mut parts = line.trim_end_matches(['\r', '\n']).split_whitespace();
    let version = parts.next().unwrap_or("");
    if !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
        return Err(DaemonError::Protocol(format!(
            "unsupported HTTP version: {version:?}"
        )));
    }
    let code_str = parts
        .next()
        .ok_or_else(|| DaemonError::Protocol("missing HTTP status code".into()))?;
    if code_str.len() != 3 {
        return Err(DaemonError::Protocol(format!(
            "invalid HTTP status code: {code_str:?}"
        )));
    }
    code_str
        .parse::<u16>()
        .map_err(|e| DaemonError::Protocol(format!("invalid HTTP status code: {e}")))
}

async fn read_bounded_line(
    reader: &mut BufReader<UnixStream>,
    out: &mut String,
    limit: usize,
) -> Result<usize> {
    let mut bytes = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .await
            .map_err(|e| DaemonError::Transport(format!("read socket: {e}")))?;
        if available.is_empty() {
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if bytes.len().saturating_add(take) > limit {
                return Err(DaemonError::Protocol("HTTP line exceeds size limit".into()));
            }
            bytes.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        }
        let len = available.len();
        if bytes.len().saturating_add(len) > limit {
            return Err(DaemonError::Protocol("HTTP line exceeds size limit".into()));
        }
        bytes.extend_from_slice(available);
        reader.consume(len);
    }
    let count = bytes.len();
    let text = String::from_utf8(bytes)
        .map_err(|e| DaemonError::Protocol(format!("non-UTF-8 HTTP header line: {e}")))?;
    out.push_str(&text);
    Ok(count)
}

async fn read_chunked_body(
    reader: &mut BufReader<UnixStream>,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = read_bounded_line(reader, &mut line, MAX_HEADER_BYTES).await?;
        if n == 0 {
            return Err(DaemonError::Protocol("EOF inside chunked response".into()));
        }
        let size_token = line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_token, 16).map_err(|e| {
            DaemonError::Protocol(format!("invalid chunk size {size_token:?}: {e}"))
        })?;
        if chunk_len == 0 {
            loop {
                line.clear();
                let trailer = read_bounded_line(reader, &mut line, MAX_HEADER_BYTES).await?;
                if trailer == 0 || line == "\r\n" || line == "\n" {
                    return Ok(out);
                }
            }
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            return Err(DaemonError::Protocol(
                "HTTP chunked body exceeds size limit".into(),
            ));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut out[start..start + chunk_len])
            .await
            .map_err(|e| DaemonError::Transport(format!("read chunk body: {e}")))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .await
            .map_err(|e| DaemonError::Transport(format!("read chunk terminator: {e}")))?;
        if &crlf != b"\r\n" {
            return Err(DaemonError::Protocol("missing CRLF after chunk".into()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, routing::get};
    use brewery_live_daemon::{
        DaemonConfig, DaemonState, bind_unix_socket,
        docker::{
            BoxFuture, DockerRuntime, GpuLockHandle, HttpRawResponse, ProbeCallError,
            ProbeTransport,
        },
        protocol::{CheckpointFormat, DaemonCapabilities, LaunchIsolatedRequest, PROTOCOL_VERSION},
        router,
    };
    use serde_json::json;
    use std::{
        collections::BTreeMap,
        fs,
        sync::atomic::{AtomicUsize, Ordering},
    };
    use tokio::sync::oneshot;

    const TEST_TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const TEST_IMAGE_ID: &str =
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    struct FakeLock;
    impl GpuLockHandle for FakeLock {}

    struct FakeProbe {
        edited: Mutex<Vec<String>>,
    }

    impl FakeProbe {
        fn new() -> Self {
            Self {
                edited: Mutex::new(Vec::new()),
            }
        }
    }

    impl ProbeTransport for FakeProbe {
        fn call(
            &self,
            op: &str,
            params: Value,
        ) -> BoxFuture<'_, std::result::Result<Value, ProbeCallError>> {
            let op = op.to_owned();
            Box::pin(async move {
                match op.as_str() {
                    "discover" => Ok(json!({
                        "pid": 4242,
                        "start_ticks": 999,
                        "engine_kind": "flash_serve"
                    })),
                    "map" => Ok(json!({
                        "total_tensors": 10,
                        "mapped_tensors": 10,
                        "editable_tensors": 8,
                        "readonly_tensors": 2
                    })),
                    "list_tensors" => Ok(json!({
                        "tensors": [
                            { "name": "blk.0.attn_q.weight", "editable": true }
                        ],
                        "query": params.get("query")
                    })),
                    "read" => Ok(json!({
                        "tensor": params["tensor"],
                        "values": [0.1, 0.2]
                    })),
                    "edit" => {
                        let tensor = params["tensor"].as_str().unwrap_or("").to_owned();
                        self.edited.lock().unwrap().push(tensor.clone());
                        Ok(json!({
                            "tensor": tensor,
                            "bytes_modified": 16,
                            "requested_norm": 1.0,
                            "stored_norm": 0.99,
                            "max_quant_error": 0.01,
                            "spill_check_ok": true,
                            "patches": []
                        }))
                    }
                    "restore" => {
                        let mut edited = self.edited.lock().unwrap();
                        let restored = std::mem::take(&mut *edited);
                        Ok(json!({
                            "restored_tensors": restored,
                            "bytes_restored": 16
                        }))
                    }
                    "check_restore" => {
                        let modified = self.edited.lock().unwrap().clone();
                        Ok(json!({
                            "weights_clean": modified.is_empty(),
                            "modified_tensors": modified,
                            "unexpected_changes": []
                        }))
                    }
                    "undo" => {
                        self.edited.lock().unwrap().pop();
                        Ok(json!({ "undone": true }))
                    }
                    "snapshot_net_delta" => Ok(json!({
                        "snapshot_id": params["snapshot_id"]
                    })),
                    "apply_scaled_net_delta" => Ok(json!({
                        "scale": params["scale"],
                        "tensors": []
                    })),
                    other => Err(ProbeCallError {
                        code: "unsupported".into(),
                        message: format!("unexpected op: {other}"),
                    }),
                }
            })
        }

        fn close(&self) -> BoxFuture<'_, anyhow::Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    struct FakeRuntime {
        checkpoint_path: String,
    }

    impl DockerRuntime for FakeRuntime {
        fn list_halogen_containers(
            &self,
            _allowed_prefix: &str,
        ) -> BoxFuture<'_, anyhow::Result<Vec<ContainerInfo>>> {
            let cp = self.checkpoint_path.clone();
            Box::pin(async move {
                Ok(vec![ContainerInfo {
                    id: "cid-1".into(),
                    name: "halogen-test".into(),
                    image: TEST_IMAGE_ID.into(),
                    status: "running".into(),
                    engine_kind: "flash_serve".into(),
                    checkpoint_path: cp,
                    checkpoint_format: CheckpointFormat::Hgn,
                    prompt_cache_mode: "0".into(),
                    cache_dir_set: false,
                    api_port: 18080,
                }])
            })
        }

        fn inspect_container(
            &self,
            id: &str,
            allowed_prefix: &str,
        ) -> BoxFuture<'_, anyhow::Result<ContainerInfo>> {
            let id = id.to_owned();
            let prefix = allowed_prefix.to_owned();
            Box::pin(async move {
                let items = self.list_halogen_containers(&prefix).await?;
                items
                    .into_iter()
                    .find(|c| c.id == id)
                    .ok_or_else(|| anyhow::anyhow!("missing container {id}"))
            })
        }

        fn start_attach_probe(
            &self,
            _target: &ContainerInfo,
            _probe_image: &str,
        ) -> BoxFuture<'_, anyhow::Result<Arc<dyn ProbeTransport>>> {
            Box::pin(async { Ok(Arc::new(FakeProbe::new()) as Arc<dyn ProbeTransport>) })
        }

        fn create_and_start_isolated(
            &self,
            _req: &LaunchIsolatedRequest,
            _image_id: &str,
        ) -> BoxFuture<'_, anyhow::Result<(ContainerInfo, Arc<dyn ProbeTransport>)>> {
            Box::pin(async { anyhow::bail!("unused in test") })
        }

        fn remove_container(&self, _container_id: &str) -> BoxFuture<'_, anyhow::Result<()>> {
            Box::pin(async { Ok(()) })
        }

        fn acquire_gpu_lock(
            &self,
            _purpose: &str,
        ) -> BoxFuture<'_, anyhow::Result<Box<dyn GpuLockHandle>>> {
            Box::pin(async { Ok(Box::new(FakeLock) as Box<dyn GpuLockHandle>) })
        }

        fn check_ram_headroom(
            &self,
            _checkpoint_path: &Path,
        ) -> BoxFuture<'_, anyhow::Result<u64>> {
            Box::pin(async { Ok(16 * 1024 * 1024 * 1024) })
        }

        fn direct_http(
            &self,
            _port: u16,
            _method: &str,
            path: &str,
            _headers: &[(String, String)],
            _body: &[u8],
            _timeout: Duration,
        ) -> BoxFuture<'_, anyhow::Result<HttpRawResponse>> {
            let path = path.to_owned();
            Box::pin(async move {
                let body = match path.as_str() {
                    "/health" => json!({ "status": "ok" }),
                    "/slots" => json!([{ "id": 0, "is_processing": false }]),
                    "/v1/models" => json!({ "data": [{ "id": "test-model" }] }),
                    "/v1/chat/completions" => json!({
                        "choices": [{
                            "message": { "content": "live reply" },
                            "finish_reason": "stop"
                        }],
                        "timings": { "cache_n": 0 }
                    }),
                    _ => json!({}),
                };
                Ok(HttpRawResponse {
                    status: 200,
                    headers: BTreeMap::new(),
                    body: serde_json::to_vec(&body)?,
                })
            })
        }
    }

    async fn serve_router(app: Router) -> (tempfile::TempDir, PathBuf, oneshot::Sender<()>) {
        let dir = tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let sock = dir.path().join("daemon.sock");
        let listener = bind_unix_socket(&sock).unwrap();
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

    #[tokio::test]
    async fn unix_socket_handshake_and_typed_rpc_round_trip() {
        let cp_dir = tempfile::tempdir().unwrap();
        let cp_file = cp_dir.path().join("model.hgn");
        fs::write(&cp_file, b"stub").unwrap();
        let cfg = DaemonConfig {
            token: TEST_TOKEN.into(),
            halogen_image_id: Some(TEST_IMAGE_ID.into()),
            probe_image_id: Some(TEST_IMAGE_ID.into()),
            allowed_container_prefix: "halogen-".into(),
            approved_checkpoint_roots: vec![cp_dir.path().to_path_buf()],
            approved_export_root: cp_dir.path().to_path_buf(),
            registered_eval_cache: None,
            resource_queue_bin: None,
            isolated_enabled: false,
            default_lease_ttl: Duration::from_secs(60),
            default_drain_timeout: Duration::from_secs(5),
        };
        let state = DaemonState::new(
            cfg,
            Arc::new(FakeRuntime {
                checkpoint_path: cp_file.display().to_string(),
            }),
        );
        let (_dir, sock, stop) = serve_router(router(state)).await;

        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: TEST_TOKEN.into(),
        })
        .await
        .expect("connect should succeed");

        let hs = client.handshake().await.unwrap();
        assert_eq!(hs.protocol_version, PROTOCOL_VERSION);
        assert_eq!(hs.workspace_version, CONTROLLER_VERSION);

        let containers = client.list_containers().await.unwrap();
        assert_eq!(containers.len(), 1);
        assert_eq!(containers[0].id, "cid-1");

        let session = client
            .attach_session(AttachRequest {
                container_id: "cid-1".into(),
                lease_ttl_secs: Some(30),
                drain_timeout_secs: Some(5),
                probe_image_id: None,
                checkpoint_override: None,
                api_port_override: None,
            })
            .await
            .unwrap();
        let sid = session.session_id.clone();

        assert_eq!(client.list_sessions().await.unwrap().len(), 1);
        assert_eq!(client.get_session(&sid).await.unwrap().session_id, sid);

        let hb = client.heartbeat(&sid).await.unwrap();
        assert_eq!(hb.session_id, sid);

        let tensors = client
            .list_tensors(
                &sid,
                &TensorQuery {
                    offset: Some(0),
                    limit: Some(10),
                    query: Some("attn q".into()),
                    editable_only: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(tensors["query"], "attn q");

        let read = client
            .read_tensor(
                &sid,
                &ReadRequest {
                    tensor: "blk.0.attn_q.weight".into(),
                    row: Some(0),
                    col: Some(0),
                    count: Some(2),
                },
            )
            .await
            .unwrap();
        assert_eq!(read["tensor"], "blk.0.attn_q.weight");

        let edit = client
            .edit_tensor(
                &sid,
                &EditRequest {
                    edit_id: Some("e1".into()),
                    tensor: "blk.0.attn_q.weight".into(),
                    op: "add_rank1".into(),
                    params: json!({}),
                    max_edit_bytes: Some(1024),
                    drain_timeout_secs: Some(5),
                },
            )
            .await
            .unwrap();
        assert_eq!(edit.edit_id, "e1");
        assert!(edit.spill_check_ok);

        let ask = client
            .ask(
                &sid,
                &AskRequest {
                    messages: vec![json!({"role": "user", "content": "hi"})],
                    max_tokens: Some(16),
                    temperature: Some(0.0),
                    seed: None,
                    require_uncached: Some(true),
                    purpose: Some("self_edit".into()),
                    timeout_secs: Some(10),
                },
            )
            .await
            .unwrap();
        assert_eq!(ask.content, "live reply");
        assert_eq!(ask.cache_n, 0);

        let health = client.health(&sid).await.unwrap();
        assert_eq!(health["body"]["status"], "ok");
        let slots = client.slots(&sid).await.unwrap();
        assert_eq!(slots["status"], 200);
        let models = client.models(&sid).await.unwrap();
        assert_eq!(models["body"]["data"][0]["id"], "test-model");

        let undo = client
            .undo(
                &sid,
                &UndoRequest {
                    edit_id: Some("e1".into()),
                },
            )
            .await
            .unwrap();
        assert_eq!(undo["undone"], true);

        let restored = client
            .restore(&sid, &RestoreRequest { tensor: None })
            .await
            .unwrap();
        assert!(restored.restored_tensors.is_empty());

        let check = client.check_restore(&sid).await.unwrap();
        assert!(check.weights_clean);

        let closed = client.delete_session(&sid).await.unwrap();
        assert_eq!(closed.session_id, sid);

        let _ = stop.send(());
    }

    #[tokio::test]
    async fn handshake_refuses_mismatched_workspace_version_and_protocol() {
        let app = Router::new().route(
            "/v1/handshake",
            get(|| async {
                Json(HandshakeResponse {
                    protocol_version: PROTOCOL_VERSION,
                    workspace_version: "9.9.9".into(),
                    capabilities: DaemonCapabilities {
                        attach_mode: true,
                        isolated_mode: false,
                        hgn_v2: true,
                        loom: true,
                        registered_eval: false,
                        export: false,
                        probe_embedded: true,
                        gpu_lock_enabled: true,
                    },
                })
            }),
        );
        let (_dir, sock, stop) = serve_router(app).await;
        let err = match DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: TEST_TOKEN.into(),
        })
        .await
        {
            Ok(_) => panic!("expected version mismatch error"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(msg.contains("9.9.9"), "unexpected error: {msg}");
        assert!(msg.contains(CONTROLLER_VERSION), "unexpected error: {msg}");
        assert!(
            msg.to_lowercase().contains("upgrade"),
            "unexpected error: {msg}"
        );
        let _ = stop.send(());

        let bad_proto = Router::new().route(
            "/v1/handshake",
            get(|| async {
                Json(HandshakeResponse {
                    protocol_version: PROTOCOL_VERSION + 1,
                    workspace_version: CONTROLLER_VERSION.into(),
                    capabilities: DaemonCapabilities {
                        attach_mode: true,
                        isolated_mode: false,
                        hgn_v2: true,
                        loom: true,
                        registered_eval: false,
                        export: false,
                        probe_embedded: true,
                        gpu_lock_enabled: true,
                    },
                })
            }),
        );
        let (_dir, sock, stop) = serve_router(bad_proto).await;
        let err = match DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: TEST_TOKEN.into(),
        })
        .await
        {
            Ok(_) => panic!("expected protocol mismatch error"),
            Err(err) => err,
        };
        assert!(err.to_string().to_lowercase().contains("upgrade"));
        let _ = stop.send(());
    }

    #[tokio::test]
    async fn unix_socket_decodes_chunked_response_and_api_errors() {
        use axum::{body::Body, http::StatusCode, response::Response};
        let app = Router::new()
            .route(
                "/v1/handshake",
                get(|| async {
                    Json(HandshakeResponse {
                        protocol_version: PROTOCOL_VERSION,
                        workspace_version: CONTROLLER_VERSION.into(),
                        capabilities: DaemonCapabilities {
                            attach_mode: true,
                            isolated_mode: false,
                            hgn_v2: true,
                            loom: true,
                            registered_eval: false,
                            export: false,
                            probe_embedded: true,
                            gpu_lock_enabled: true,
                        },
                    })
                }),
            )
            .route(
                "/v1/containers",
                get(|| async {
                    let body = serde_json::to_vec(&json!({ "containers": [] })).unwrap();
                    let stream = futures_util::stream::iter(vec![
                        Ok::<_, std::io::Error>(axum::body::Bytes::from(body[..5].to_vec())),
                        Ok::<_, std::io::Error>(axum::body::Bytes::from(body[5..].to_vec())),
                    ]);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(Body::from_stream(stream))
                        .unwrap()
                }),
            )
            .route(
                "/v1/sessions/missing",
                get(|| async {
                    (
                        StatusCode::NOT_FOUND,
                        Json(json!({ "code": "not_found", "message": "gone" })),
                    )
                }),
            );
        let (_dir, sock, stop) = serve_router(app).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: TEST_TOKEN.into(),
        })
        .await
        .unwrap();
        assert!(client.list_containers().await.unwrap().is_empty());
        let err = client.get_session("missing").await.unwrap_err();
        assert!(matches!(
            err,
            DaemonError::Api {
                status: 404,
                ref code,
                ..
            } if code == "not_found"
        ));
        let _ = stop.send(());
    }

    #[tokio::test]
    async fn heartbeat_task_renews_and_stops_on_drop() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_for_route = Arc::clone(&hits);
        let app = Router::new()
            .route(
                "/v1/handshake",
                get(|| async {
                    Json(HandshakeResponse {
                        protocol_version: PROTOCOL_VERSION,
                        workspace_version: CONTROLLER_VERSION.into(),
                        capabilities: DaemonCapabilities {
                            attach_mode: true,
                            isolated_mode: false,
                            hgn_v2: true,
                            loom: true,
                            registered_eval: false,
                            export: false,
                            probe_embedded: true,
                            gpu_lock_enabled: true,
                        },
                    })
                }),
            )
            .route(
                "/v1/sessions/s1/heartbeat",
                axum::routing::post(move || {
                    let hits = Arc::clone(&hits_for_route);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        Json(HeartbeatResponse {
                            session_id: "s1".into(),
                            lease_expires_at_ms: 9999,
                            state: brewery_live_daemon::protocol::SessionState::Active,
                        })
                    }
                }),
            );
        let (_dir, sock, stop) = serve_router(app).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: TEST_TOKEN.into(),
        })
        .await
        .unwrap();
        let handle = client.spawn_heartbeat("s1".into(), Duration::from_millis(25));
        tokio::time::sleep(Duration::from_millis(90)).await;
        let count_before_drop = hits.load(Ordering::SeqCst);
        assert!(count_before_drop >= 2, "hits={count_before_drop}");
        drop(handle);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let count_after_drop = hits.load(Ordering::SeqCst);
        assert_eq!(count_before_drop, count_after_drop);
        let _ = stop.send(());
    }

    #[test]
    fn ssh_tunnel_args_are_strict_and_reject_injection() {
        let local = Path::new("/tmp/brewery-test/live.sock");
        let args = build_ssh_tunnel_args("worker-gpu-1", "/run/brewery/live.sock", local).unwrap();
        assert_eq!(
            args,
            vec![
                "-NT",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "BatchMode=yes",
                "-L",
                "/tmp/brewery-test/live.sock:/run/brewery/live.sock",
                "worker-gpu-1",
            ]
        );
        assert!(build_ssh_tunnel_args("-oProxyCommand=id", "/run/a.sock", local).is_err());
        assert!(build_ssh_tunnel_args("bad host", "/run/a.sock", local).is_err());
        assert!(build_ssh_tunnel_args("worker-1", "relative.sock", local).is_err());
        assert!(build_ssh_tunnel_args("worker-1", "/run/../a.sock", local).is_err());
        assert!(build_ssh_tunnel_args("worker-1", "/run/a:b.sock", local).is_err());
    }

    #[tokio::test]
    async fn heartbeat_task_cancels_in_flight_request_and_releases_client_on_drop() {
        let started = Arc::new(tokio::sync::Notify::new());
        let started_route = Arc::clone(&started);
        let app = Router::new()
            .route(
                "/v1/handshake",
                get(|| async {
                    Json(HandshakeResponse {
                        protocol_version: PROTOCOL_VERSION,
                        workspace_version: CONTROLLER_VERSION.into(),
                        capabilities: DaemonCapabilities {
                            attach_mode: true,
                            isolated_mode: false,
                            hgn_v2: true,
                            loom: true,
                            registered_eval: false,
                            export: false,
                            probe_embedded: true,
                            gpu_lock_enabled: true,
                        },
                    })
                }),
            )
            .route(
                "/v1/sessions/s1/heartbeat",
                axum::routing::post(move || {
                    let started = Arc::clone(&started_route);
                    async move {
                        started.notify_one();
                        tokio::time::sleep(Duration::from_secs(60)).await;
                        Json(HeartbeatResponse {
                            session_id: "s1".into(),
                            lease_expires_at_ms: 9999,
                            state: brewery_live_daemon::protocol::SessionState::Active,
                        })
                    }
                }),
            );
        let (_dir, sock, stop) = serve_router(app).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: TEST_TOKEN.into(),
        })
        .await
        .unwrap();
        let weak = Arc::downgrade(&client.inner);
        let handle = client.spawn_heartbeat("s1".into(), Duration::from_millis(10));
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .expect("heartbeat request should be in flight");

        let dropped_at = tokio::time::Instant::now();
        drop(handle);
        drop(client);
        tokio::time::timeout(Duration::from_secs(1), async {
            while weak.strong_count() > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("in-flight heartbeat must cancel and release DaemonClient promptly");
        assert!(dropped_at.elapsed() < Duration::from_secs(1));
        let _ = stop.send(());
    }

    #[tokio::test]
    async fn ssh_stderr_drain_caps_capture_drains_over_64k_and_bounds_open_pipe() {
        let (mut tx, rx) = tokio::net::unix::pipe::pipe().unwrap();
        let drain = StderrDrain::spawn(rx);
        let payload = vec![b'x'; 128 * 1024];
        tokio::time::timeout(Duration::from_secs(2), tx.write_all(&payload))
            .await
            .expect("drain task must prevent >64 KiB pipe stall")
            .unwrap();
        drop(tx);
        let detail = drain.take_detail(Duration::from_secs(2)).await;
        assert_eq!(detail.len(), MAX_SSH_STDERR_BYTES);
        assert!(detail.bytes().all(|b| b == b'x'));

        // Simulate a grandchild keeping stderr open after ssh exits.
        let (mut tx_open, rx_open) = tokio::net::unix::pipe::pipe().unwrap();
        let open_drain = StderrDrain::spawn(rx_open);
        tx_open.write_all(b"permission denied").await.unwrap();
        let started = tokio::time::Instant::now();
        let detail = open_drain.take_detail(Duration::from_millis(100)).await;
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(detail, "permission denied");
        drop(tx_open);
    }
}
