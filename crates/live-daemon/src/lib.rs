pub mod docker;
pub mod eval_local;
pub mod export;
pub mod protocol;
pub mod watchdog;

use crate::{
    docker::{DockerRuntime, GpuLockHandle, HttpRawResponse, ProbeCallError, ProbeTransport},
    eval_local::run_registered_eval,
    export::{export_checkpoint, export_lora},
    protocol::{
        AskRequest, AskResponse, AttachRequest, CheckRestoreResponse, CheckpointFormat,
        CreateSessionRequest, DaemonCapabilities, EditRequest, EditResponse, ErrorBody,
        ExportLoraRequest, ExportLoraResponse, ExportRequest, ExportResponse, HandshakeResponse,
        HeartbeatResponse, LaunchIsolatedRequest, NOT_RELEASE_QUALIFIED, PROTOCOL_VERSION,
        PatchRecord, ProxyChatRequest, ReadRequest, RegisteredEvalRequest, RestoreRequest,
        RestoreResponse, ScaledDeltaRequest, SessionMode, SessionState, SessionStatus,
        SnapshotDeltaRequest, TensorQuery, UndoRequest, cache_policy,
    },
    watchdog::{SessionLease, spawn_watchdog},
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use axum::{
    Json, Router,
    extract::{Path as AxumPath, Query, Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    os::unix::fs::PermissionsExt,
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use subtle::ConstantTimeEq;
use tokio::{net::UnixListener, sync::watch};
use uuid::Uuid;

#[derive(Clone)]
pub struct DaemonConfig {
    pub token: String,
    pub halogen_image_id: Option<String>,
    pub probe_image_id: Option<String>,
    pub allowed_container_prefix: String,
    pub approved_checkpoint_roots: Vec<PathBuf>,
    pub approved_export_root: PathBuf,
    pub registered_eval_cache: Option<PathBuf>,
    pub resource_queue_bin: Option<PathBuf>,
    pub isolated_enabled: bool,
    pub default_lease_ttl: Duration,
    pub default_drain_timeout: Duration,
}

#[derive(Clone)]
pub struct DaemonState {
    inner: Arc<DaemonInner>,
}

struct SessionRegistry {
    active: BTreeMap<String, Arc<ActiveSession>>,
    creating: bool,
}

struct DaemonInner {
    config: DaemonConfig,
    runtime: Arc<dyn DockerRuntime>,
    registry: Mutex<SessionRegistry>,
    history: Mutex<BTreeMap<String, SessionRecord>>,
    inflight_isolated: Mutex<Vec<String>>,
    inflight_cleanups: Mutex<usize>,
    cleanups_done: tokio::sync::Notify,
    shutdown_tx: watch::Sender<bool>,
}

struct SessionSlotGuard {
    state: DaemonState,
    armed: bool,
}

impl Drop for SessionSlotGuard {
    fn drop(&mut self) {
        if self.armed {
            self.state.inner.registry.lock().unwrap().creating = false;
        }
    }
}

struct CleanupGuard {
    state: DaemonState,
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        let mut count = self.state.inner.inflight_cleanups.lock().unwrap();
        *count = count.saturating_sub(1);
        if *count == 0 {
            drop(count);
            self.state.inner.cleanups_done.notify_waiters();
        }
    }
}

struct SessionRecord {
    status: SessionStatus,
    patches: Vec<PatchRecord>,
    patches_stale: bool,
}

struct UndoLogEntry {
    edit_id: String,
    tensor: String,
    patches: Vec<PatchRecord>,
}

struct ActiveSession {
    id: String,
    mode: SessionMode,
    container_id: String,
    checkpoint_path: PathBuf,
    checkpoint_format: CheckpointFormat,
    api_port: u16,
    self_edit_allowed: bool,
    probe: Arc<dyn ProbeTransport>,
    lease: SessionLease,
    write_lock: tokio::sync::RwLock<()>,
    meta: Mutex<SessionMeta>,
    gpu_lock: Mutex<Option<Box<dyn GpuLockHandle>>>,
    cleaned: AtomicBool,
}

struct SessionMeta {
    status: SessionStatus,
    undo_log: Vec<UndoLogEntry>,
    patches_stale: bool,
    undo_stale: bool,
}

impl ActiveSession {
    fn snapshot_status(&self) -> SessionStatus {
        let mut st = self.meta.lock().unwrap().status.clone();
        st.lease_expires_at_ms = self.lease.expires_at_ms();
        st
    }

    fn active_patches(&self) -> Vec<PatchRecord> {
        self.meta
            .lock()
            .unwrap()
            .undo_log
            .iter()
            .flat_map(|e| e.patches.iter().cloned())
            .collect()
    }

    fn require_active(&self) -> Result<(), AppError> {
        let st = self.meta.lock().unwrap().status.state;
        if st != SessionState::Active || self.cleaned.load(Ordering::SeqCst) {
            return Err(AppError::conflict(
                "session_inactive",
                format!("session is no longer active (state={st:?})"),
            ));
        }
        Ok(())
    }

    fn require_restorable(&self) -> Result<(), AppError> {
        let st = self.meta.lock().unwrap().status.state;
        if self.cleaned.load(Ordering::SeqCst)
            || !matches!(st, SessionState::Active | SessionState::Failed)
        {
            return Err(AppError::conflict(
                "session_inactive",
                format!("session is no longer active (state={st:?})"),
            ));
        }
        Ok(())
    }
}

struct AppError {
    status: StatusCode,
    code: String,
    message: String,
}

impl AppError {
    fn new(status: StatusCode, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
        }
    }

    fn bad_request(code: &str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, code, message)
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", message)
    }

    fn conflict(code: &str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, code, message)
    }

    fn bad_gateway(code: &str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_GATEWAY, code, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", message)
    }

    fn from_probe(err: ProbeCallError) -> Self {
        let status = match err.code.as_str() {
            "spill_detected" | "spill_locked" | "engine_restarted" | "undo_mismatch" => {
                StatusCode::CONFLICT
            }
            "tensor_not_found" | "snapshot_not_found" => StatusCode::NOT_FOUND,
            "invalid_params"
            | "out_of_range"
            | "shape_mismatch"
            | "tensor_readonly"
            | "tensor_unmapped"
            | "unsupported_dtype"
            | "max_edit_bytes_exceeded"
            | "zero_scale"
            | "zero_vector"
            | "path_traversal" => StatusCode::BAD_REQUEST,
            "relay_error" | "probe_exited" => StatusCode::BAD_GATEWAY,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self::new(status, err.code, err.message)
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorBody {
                code: self.code,
                message: self.message,
            }),
        )
            .into_response()
    }
}

impl DaemonState {
    pub fn new(config: DaemonConfig, runtime: Arc<dyn DockerRuntime>) -> Self {
        let (shutdown_tx, _) = watch::channel(false);
        Self {
            inner: Arc::new(DaemonInner {
                config,
                runtime,
                registry: Mutex::new(SessionRegistry {
                    active: BTreeMap::new(),
                    creating: false,
                }),
                history: Mutex::new(BTreeMap::new()),
                inflight_isolated: Mutex::new(Vec::new()),
                inflight_cleanups: Mutex::new(0),
                cleanups_done: tokio::sync::Notify::new(),
                shutdown_tx,
            }),
        }
    }

    pub async fn shutdown_all(&self) {
        let _ = self.inner.shutdown_tx.send(true);
        let ids: Vec<String> = self
            .inner
            .registry
            .lock()
            .unwrap()
            .active
            .keys()
            .cloned()
            .collect();
        for id in ids {
            let _ = self.cleanup_session(&id, SessionState::Closed).await;
        }
        let inflight: Vec<String> = {
            let mut list = self.inner.inflight_isolated.lock().unwrap();
            std::mem::take(&mut *list)
        };
        for cid in inflight {
            let _ = self.inner.runtime.remove_container(&cid).await;
        }
        loop {
            let notified = self.inner.cleanups_done.notified();
            if *self.inner.inflight_cleanups.lock().unwrap() == 0 {
                break;
            }
            notified.await;
        }
    }

    fn get_active(&self, id: &str) -> Result<Arc<ActiveSession>, AppError> {
        self.inner
            .registry
            .lock()
            .unwrap()
            .active
            .get(id)
            .cloned()
            .ok_or_else(|| AppError::not_found(format!("active session not found: {id}")))
    }

    fn reserve_session_slot(&self) -> Result<SessionSlotGuard, AppError> {
        let mut reg = self.inner.registry.lock().unwrap();
        let has_active = reg
            .active
            .values()
            .any(|sess| sess.meta.lock().unwrap().status.state == SessionState::Active);
        if has_active || reg.creating {
            return Err(AppError::conflict(
                "session_already_active",
                "another live-weight session is already active or starting on this GPU host",
            ));
        }
        reg.creating = true;
        Ok(SessionSlotGuard {
            state: self.clone(),
            armed: true,
        })
    }

    async fn cleanup_session(
        &self,
        id: &str,
        final_state: SessionState,
    ) -> Result<SessionStatus, AppError> {
        let (sess, _cleanup_guard) = {
            let mut reg = self.inner.registry.lock().unwrap();
            let sess = reg.active.remove(id);
            let guard = if sess.is_some() {
                *self.inner.inflight_cleanups.lock().unwrap() += 1;
                Some(CleanupGuard {
                    state: self.clone(),
                })
            } else {
                None
            };
            (sess, guard)
        };
        let Some(sess) = sess else {
            // Wait if another caller (e.g., watchdog) is already cleaning up this session.
            loop {
                let notified = self.inner.cleanups_done.notified();
                if *self.inner.inflight_cleanups.lock().unwrap() == 0 {
                    break;
                }
                if self.inner.history.lock().unwrap().contains_key(id) {
                    break;
                }
                notified.await;
            }
            if let Some(rec) = self.inner.history.lock().unwrap().get(id) {
                return Ok(rec.status.clone());
            }
            return Err(AppError::not_found(format!("session not found: {id}")));
        };
        sess.lease.cancel();
        if sess.cleaned.swap(true, Ordering::SeqCst) {
            return Ok(sess.snapshot_status());
        }
        {
            let mut meta = sess.meta.lock().unwrap();
            if meta.status.state == SessionState::Active {
                meta.status.state = SessionState::Closing;
            }
        }
        // Serialize cleanup with in-flight reads/writes after flipping state to Closing so no
        // queued write can run after restore or probe teardown.
        let _write_guard = sess.write_lock.write().await;
        let mut cleanup_err: Option<String> = None;
        match sess.mode {
            SessionMode::Attach => {
                if let Err(err) = sess.probe.call("restore", json!({})).await {
                    cleanup_err = Some(format!("restore failed during cleanup: {err}"));
                }
                let _ = sess.probe.close().await;
            }
            SessionMode::Isolated => {
                let _ = sess.probe.close().await;
                if let Err(err) = self
                    .inner
                    .runtime
                    .remove_container(&sess.container_id)
                    .await
                {
                    cleanup_err = Some(format!("container removal failed: {err}"));
                }
            }
        }
        drop(sess.gpu_lock.lock().unwrap().take());

        let patches = sess.active_patches();
        let (status, patches_stale) = {
            let mut meta = sess.meta.lock().unwrap();
            if cleanup_err.is_some() {
                meta.status.last_error = cleanup_err;
            }
            meta.status.state = if meta.status.state == SessionState::Failed {
                SessionState::Failed
            } else {
                final_state
            };
            if sess.mode == SessionMode::Attach && meta.status.last_error.is_none() {
                meta.status.modified_tensors.clear();
            }
            meta.status.lease_expires_at_ms = sess.lease.expires_at_ms();
            (meta.status.clone(), meta.patches_stale)
        };
        self.inner.history.lock().unwrap().insert(
            id.to_owned(),
            SessionRecord {
                status: status.clone(),
                patches,
                patches_stale,
            },
        );
        Ok(status)
    }

    async fn proxy_http(
        &self,
        sess: &ActiveSession,
        method: &str,
        path: &str,
        headers: &[(String, String)],
        body: &[u8],
        timeout: Duration,
    ) -> Result<HttpRawResponse, AppError> {
        match sess.mode {
            SessionMode::Attach => self
                .inner
                .runtime
                .direct_http(sess.api_port, method, path, headers, body, timeout)
                .await
                .map_err(|e| AppError::bad_gateway("proxy_error", e.to_string())),
            SessionMode::Isolated => {
                let mut hdr_map = serde_json::Map::new();
                for (k, v) in headers {
                    hdr_map.insert(k.clone(), Value::String(v.clone()));
                }
                let raw = sess
                    .probe
                    .call(
                        "http_relay",
                        json!({
                            "method": method,
                            "path": path,
                            "headers": hdr_map,
                            "body_b64": B64.encode(body),
                            "port": sess.api_port,
                            "timeout_s": timeout.as_secs_f64(),
                        }),
                    )
                    .await
                    .map_err(AppError::from_probe)?;
                let status = raw
                    .get("status")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| AppError::bad_gateway("relay_error", "missing status"))?
                    as u16;
                let mut resp_headers = BTreeMap::new();
                if let Some(obj) = raw.get("headers").and_then(Value::as_object) {
                    for (k, v) in obj {
                        if let Some(s) = v.as_str() {
                            resp_headers.insert(k.clone(), s.to_owned());
                        }
                    }
                }
                let b64 = raw.get("body_b64").and_then(Value::as_str).unwrap_or("");
                let resp_body = B64
                    .decode(b64.as_bytes())
                    .map_err(|e| AppError::bad_gateway("relay_error", e.to_string()))?;
                Ok(HttpRawResponse {
                    status,
                    headers: resp_headers,
                    body: resp_body,
                })
            }
        }
    }

    async fn drain_slots(&self, sess: &ActiveSession, timeout: Duration) -> Result<(), AppError> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            sess.require_active()?;
            let resp = self
                .proxy_http(sess, "GET", "/slots", &[], &[], Duration::from_secs(5))
                .await?;
            if resp.status != 200 {
                return Err(AppError::conflict(
                    "slots_unavailable",
                    format!("Halogen /slots returned HTTP {}", resp.status),
                ));
            }
            let body: Value = serde_json::from_slice(&resp.body).map_err(|e| {
                AppError::bad_gateway("slots_parse_error", format!("invalid /slots JSON: {e}"))
            })?;
            let busy = match body {
                Value::Array(slots) => slots.iter().any(|s| {
                    s.get("is_processing")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                }),
                Value::Object(ref obj) => obj
                    .get("slots")
                    .and_then(Value::as_array)
                    .map(|slots| {
                        slots.iter().any(|s| {
                            s.get("is_processing")
                                .and_then(Value::as_bool)
                                .unwrap_or(false)
                        })
                    })
                    .unwrap_or(false),
                _ => false,
            };
            if !busy {
                return Ok(());
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(AppError::conflict(
                    "slots_busy",
                    "Halogen container is actively serving another request; refusing live write",
                ));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn verify_engine_identity(&self, sess: &ActiveSession) -> Result<(), AppError> {
        let discovered = sess
            .probe
            .call("discover", json!({}))
            .await
            .map_err(AppError::from_probe)?;
        let pid = discovered.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32;
        let ticks = discovered
            .get("start_ticks")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let (expected_pid, expected_ticks) = {
            let meta = sess.meta.lock().unwrap();
            (meta.status.engine_pid, meta.status.engine_start_ticks)
        };
        if pid != expected_pid || ticks != expected_ticks {
            let mut meta = sess.meta.lock().unwrap();
            meta.status.state = SessionState::Failed;
            meta.status.last_error = Some(format!(
                "engine restarted (expected pid={expected_pid}/ticks={expected_ticks}, got pid={pid}/ticks={ticks})"
            ));
            return Err(AppError::conflict(
                "engine_restarted",
                "Halogen engine identity changed; refusing stale-address write",
            ));
        }
        Ok(())
    }

    fn approved_root_strings(&self, checkpoint_path: &Path) -> Vec<String> {
        let mut roots: Vec<String> = self
            .inner
            .config
            .approved_checkpoint_roots
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        if roots.is_empty()
            && let Some(parent) = checkpoint_path.parent()
        {
            roots.push(parent.display().to_string());
        }
        roots
    }

    fn validate_checkpoint_path(&self, raw: &str) -> Result<PathBuf, AppError> {
        let path = PathBuf::from(raw);
        if !path.is_absolute() || path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(AppError::bad_request(
                "path_traversal",
                "checkpoint_path must be an absolute path without '..'",
            ));
        }
        let canon = path.canonicalize().map_err(|e| {
            AppError::bad_request("invalid_checkpoint", format!("checkpoint unavailable: {e}"))
        })?;
        if !self.inner.config.approved_checkpoint_roots.is_empty() {
            let ok = self
                .inner
                .config
                .approved_checkpoint_roots
                .iter()
                .filter_map(|r| r.canonicalize().ok())
                .any(|root| canon.starts_with(&root));
            if !ok {
                return Err(AppError::bad_request(
                    "path_traversal",
                    "checkpoint_path is outside approved checkpoint roots",
                ));
            }
        }
        Ok(canon)
    }

    fn format_str(fmt: CheckpointFormat) -> &'static str {
        match fmt {
            CheckpointFormat::Hgn => "hgn",
            CheckpointFormat::Loom => "loom",
        }
    }

    async fn discover_and_map(
        &self,
        probe: &Arc<dyn ProbeTransport>,
        probe_checkpoint_path: &Path,
        probe_approved_roots: Vec<String>,
        checkpoint_format: CheckpointFormat,
        startup_timeout: Duration,
        wait_ready_port: Option<u16>,
    ) -> Result<(u32, u64, String, usize, usize, usize, usize), AppError> {
        let deadline = tokio::time::Instant::now() + startup_timeout;
        if let Some(port) = wait_ready_port {
            loop {
                match probe
                    .call(
                        "http_relay",
                        json!({
                            "method": "GET",
                            "path": "/v1/models",
                            "headers": {},
                            "body_b64": "",
                            "port": port,
                            "timeout_s": 5.0,
                        }),
                    )
                    .await
                {
                    Ok(val) if val.get("status").and_then(Value::as_u64) == Some(200) => break,
                    Err(err) if err.code == "probe_exited" || err.code == "probe_io" => {
                        return Err(AppError::from_probe(err));
                    }
                    Ok(_) | Err(_) if tokio::time::Instant::now() < deadline => {
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                    Ok(val) => {
                        let status = val.get("status").and_then(Value::as_u64).unwrap_or(0);
                        return Err(AppError::bad_gateway(
                            "engine_startup_timeout",
                            format!(
                                "isolated Halogen /v1/models returned HTTP {status} before startup timeout"
                            ),
                        ));
                    }
                    Err(err) => {
                        return Err(AppError::bad_gateway(
                            "engine_startup_timeout",
                            format!("isolated Halogen /v1/models never became ready: {err}"),
                        ));
                    }
                }
            }
        }
        let discovered = loop {
            match probe.call("discover", json!({})).await {
                Ok(val) => break val,
                Err(err)
                    if err.code == "engine_not_found" && tokio::time::Instant::now() < deadline =>
                {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
                Err(err) => return Err(AppError::from_probe(err)),
            }
        };
        let pid = discovered
            .get("pid")
            .and_then(Value::as_u64)
            .ok_or_else(|| AppError::internal("discover missing pid"))? as u32;
        let start_ticks = discovered
            .get("start_ticks")
            .and_then(Value::as_u64)
            .ok_or_else(|| AppError::internal("discover missing start_ticks"))?;
        let engine_kind = discovered
            .get("engine_kind")
            .and_then(Value::as_str)
            .unwrap_or("flash_serve")
            .to_owned();
        let mut mapped = probe
            .call(
                "map",
                json!({
                    "checkpoint_path": probe_checkpoint_path.display().to_string(),
                    "checkpoint_format": Self::format_str(checkpoint_format),
                    "approved_roots": probe_approved_roots,
                    "pid": pid,
                    "start_ticks": start_ticks,
                }),
            )
            .await
            .map_err(AppError::from_probe)?;
        // Isolated Loom containers can answer /v1/models before flash_serve-loom has
        // finished loading parameter shards into GPU BOs. Warm up with a 1-token request
        // and re-map once when the initial scan sees zero mapped tensors.
        if mapped
            .get("mapped_tensors")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            == 0
            && let Some(port) = wait_ready_port
            && tokio::time::Instant::now() < deadline
        {
            let rem_secs = deadline
                .saturating_duration_since(tokio::time::Instant::now())
                .as_secs_f64()
                .clamp(5.0, 180.0);
            let warmup_body = B64.encode(
                serde_json::to_vec(&json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                }))
                .unwrap_or_default(),
            );
            let _ = probe
                .call(
                    "http_relay",
                    json!({
                        "method": "POST",
                        "path": "/v1/chat/completions",
                        "headers": {"content-type": "application/json"},
                        "body_b64": warmup_body,
                        "port": port,
                        "timeout_s": rem_secs,
                    }),
                )
                .await;
            mapped = probe
                .call(
                    "map",
                    json!({
                        "checkpoint_path": probe_checkpoint_path.display().to_string(),
                        "checkpoint_format": Self::format_str(checkpoint_format),
                        "approved_roots": probe_approved_roots,
                        "pid": pid,
                        "start_ticks": start_ticks,
                    }),
                )
                .await
                .map_err(AppError::from_probe)?;
        }
        let total = mapped
            .get("total_tensors")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let mapped_count = mapped
            .get("mapped_tensors")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let editable = mapped
            .get("editable_tensors")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let readonly = mapped
            .get("readonly_tensors")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        Ok((
            pid,
            start_ticks,
            engine_kind,
            total,
            mapped_count,
            editable,
            readonly,
        ))
    }

    fn register_session(
        &self,
        sess: Arc<ActiveSession>,
        mut slot_guard: SessionSlotGuard,
    ) -> SessionStatus {
        let id = sess.id.clone();
        let status = sess.snapshot_status();
        {
            let mut reg = self.inner.registry.lock().unwrap();
            reg.active.insert(id.clone(), Arc::clone(&sess));
            reg.creating = false;
            slot_guard.armed = false;
        }
        let state = self.clone();
        let shutdown_rx = self.inner.shutdown_tx.subscribe();
        spawn_watchdog(sess.lease.clone(), shutdown_rx, move |reason| async move {
            let _ = state.cleanup_session(&id, reason).await;
        });
        status
    }
}

async fn auth_middleware(
    State(state): State<DaemonState>,
    request: Request,
    next: Next,
) -> Response {
    let presented = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let expected = state.inner.config.token.as_bytes();
    let authorized = presented
        .map(|tok| tok.as_bytes().ct_eq(expected).into())
        .unwrap_or(false);
    if !authorized {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorBody {
                code: "unauthorized".into(),
                message: "missing or invalid bearer token".into(),
            }),
        )
            .into_response();
    }
    next.run(request).await
}

pub fn router(state: DaemonState) -> Router {
    let auth_state = state.clone();
    Router::new()
        .route("/v1/handshake", get(handshake))
        .route("/v1/containers", get(list_containers))
        .route("/v1/sessions", post(create_session).get(list_sessions))
        .route("/v1/sessions/{id}", get(get_session).delete(delete_session))
        .route("/v1/sessions/{id}/heartbeat", post(heartbeat))
        .route("/v1/sessions/{id}/tensors", get(list_tensors))
        .route("/v1/sessions/{id}/read", post(read_tensor))
        .route("/v1/sessions/{id}/edit", post(edit_tensor))
        .route("/v1/sessions/{id}/snapshot-delta", post(snapshot_delta))
        .route("/v1/sessions/{id}/scaled-delta", post(scaled_delta))
        .route("/v1/sessions/{id}/undo", post(undo_edit))
        .route("/v1/sessions/{id}/restore", post(restore_tensors))
        .route("/v1/sessions/{id}/check-restore", post(check_restore))
        .route("/v1/sessions/{id}/ask", post(ask_model))
        .route("/v1/sessions/{id}/proxy-chat", post(proxy_chat))
        .route("/v1/sessions/{id}/registered-eval", post(registered_eval))
        .route("/v1/sessions/{id}/export", post(export_session))
        .route("/v1/sessions/{id}/export-lora", post(export_session_lora))
        .route("/v1/sessions/{id}/health", get(proxy_health))
        .route("/v1/sessions/{id}/slots", get(proxy_slots))
        .route("/v1/sessions/{id}/models", get(proxy_models))
        .layer(middleware::from_fn_with_state(auth_state, auth_middleware))
        .with_state(state)
}

async fn handshake(State(state): State<DaemonState>) -> Json<HandshakeResponse> {
    Json(HandshakeResponse {
        protocol_version: PROTOCOL_VERSION,
        workspace_version: env!("CARGO_PKG_VERSION").to_owned(),
        capabilities: DaemonCapabilities {
            attach_mode: true,
            isolated_mode: state.inner.config.isolated_enabled,
            hgn_v2: true,
            loom: true,
            registered_eval: true,
            export: true,
            probe_embedded: true,
            gpu_lock_enabled: state.inner.runtime.gpu_lock_enabled(),
        },
    })
}

async fn list_containers(State(state): State<DaemonState>) -> Result<Json<Value>, AppError> {
    let items = state
        .inner
        .runtime
        .list_halogen_containers(&state.inner.config.allowed_container_prefix)
        .await
        .map_err(|e| AppError::internal(e.to_string()))?;
    Ok(Json(json!({ "containers": items })))
}

async fn create_session(
    State(state): State<DaemonState>,
    Json(req): Json<CreateSessionRequest>,
) -> Result<Json<SessionStatus>, AppError> {
    let slot_guard = state.reserve_session_slot()?;
    match req {
        CreateSessionRequest::Attach(attach) => {
            create_attach_session(state, attach, slot_guard).await
        }
        CreateSessionRequest::Isolated(iso) => {
            create_isolated_session(state, iso, slot_guard).await
        }
    }
}

async fn create_attach_session(
    state: DaemonState,
    req: AttachRequest,
    slot_guard: SessionSlotGuard,
) -> Result<Json<SessionStatus>, AppError> {
    let daemon_probe_pin = state
        .inner
        .config
        .probe_image_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let req_probe = req
        .probe_image_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let probe_image = match (daemon_probe_pin, req_probe) {
        (Some(pinned), Some(chosen)) if chosen != pinned => {
            return Err(AppError::new(
                StatusCode::FORBIDDEN,
                "image_pin_mismatch",
                "probe_image_id does not match daemon-pinned BREWERY_LIVE_PROBE_IMAGE_ID",
            ));
        }
        (Some(pinned), _) => pinned.to_owned(),
        (None, Some(chosen)) => chosen.to_owned(),
        (None, None) => state
            .inner
            .config
            .halogen_image_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| {
                AppError::bad_request(
                    "missing_probe_image",
                    "configure BREWERY_LIVE_PROBE_IMAGE_ID or pass probe_image_id",
                )
            })?,
    };
    let mut info = state
        .inner
        .runtime
        .inspect_container(
            &req.container_id,
            &state.inner.config.allowed_container_prefix,
        )
        .await
        .map_err(|e| AppError::not_found(e.to_string()))?;
    if let Some(cp_override) = req.checkpoint_override {
        info.checkpoint_path = cp_override;
    }
    if let Some(port) = req.api_port_override {
        info.api_port = port;
    }
    let cp_path = state.validate_checkpoint_path(&info.checkpoint_path)?;
    // Use canonicalized checkpoint path when bind-mounting into the probe sidecar.
    info.checkpoint_path = cp_path.display().to_string();
    let (self_edit_allowed, cache_blocking_reason) =
        cache_policy(&info.prompt_cache_mode, info.cache_dir_set);
    let probe = state
        .inner
        .runtime
        .start_attach_probe(&info, &probe_image)
        .await
        .map_err(|e| AppError::bad_gateway("probe_start_failed", e.to_string()))?;
    let (pid, start_ticks, engine_kind, total, mapped, editable, readonly) = match state
        .discover_and_map(
            &probe,
            &cp_path,
            state.approved_root_strings(&cp_path),
            info.checkpoint_format,
            Duration::from_secs(10),
            None,
        )
        .await
    {
        Ok(res) => res,
        Err(err) => {
            let _ = probe.close().await;
            return Err(err);
        }
    };
    let ttl = req
        .lease_ttl_secs
        .map(Duration::from_secs)
        .unwrap_or(state.inner.config.default_lease_ttl);
    let lease = SessionLease::new(ttl);
    let session_id = Uuid::new_v4().to_string();
    let status = SessionStatus {
        session_id: session_id.clone(),
        mode: SessionMode::Attach,
        state: SessionState::Active,
        container_id: info.id.clone(),
        container_name: info.name.clone(),
        engine_kind,
        engine_pid: pid,
        engine_start_ticks: start_ticks,
        checkpoint_path: cp_path.display().to_string(),
        checkpoint_format: info.checkpoint_format,
        api_port: info.api_port,
        self_edit_allowed,
        cache_blocking_reason,
        prompt_cache_mode: info.prompt_cache_mode,
        cache_dir_set: info.cache_dir_set,
        total_tensors: total,
        mapped_tensors: mapped,
        editable_tensors: editable,
        readonly_tensors: readonly,
        modified_tensors: Vec::new(),
        lease_ttl_secs: lease.ttl_secs(),
        lease_expires_at_ms: lease.expires_at_ms(),
        last_error: None,
        release_qualified: false,
        qualification_notice: NOT_RELEASE_QUALIFIED.into(),
    };
    let sess = Arc::new(ActiveSession {
        id: session_id,
        mode: SessionMode::Attach,
        container_id: info.id,
        checkpoint_path: cp_path,
        checkpoint_format: info.checkpoint_format,
        api_port: info.api_port,
        self_edit_allowed,
        probe,
        lease,
        write_lock: tokio::sync::RwLock::new(()),
        meta: Mutex::new(SessionMeta {
            status,
            undo_log: Vec::new(),
            patches_stale: false,
            undo_stale: false,
        }),
        gpu_lock: Mutex::new(None),
        cleaned: AtomicBool::new(false),
    });
    Ok(Json(state.register_session(sess, slot_guard)))
}

async fn create_isolated_session(
    state: DaemonState,
    mut req: LaunchIsolatedRequest,
    slot_guard: SessionSlotGuard,
) -> Result<Json<SessionStatus>, AppError> {
    if !state.inner.config.isolated_enabled {
        return Err(AppError::conflict(
            "isolated_disabled",
            "isolated Halogen container launch is disabled on this daemon",
        ));
    }
    let daemon_iso_pin = state
        .inner
        .config
        .halogen_image_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let req_iso = req
        .image_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let image_id = match (daemon_iso_pin, req_iso) {
        (Some(pinned), Some(chosen)) if chosen != pinned => {
            return Err(AppError::new(
                StatusCode::FORBIDDEN,
                "image_pin_mismatch",
                "image_id does not match daemon-pinned BREWERY_HALOGEN_IMAGE_ID",
            ));
        }
        (Some(pinned), _) => pinned.to_owned(),
        (None, Some(chosen)) => chosen.to_owned(),
        (None, None) => {
            return Err(AppError::bad_request(
                "missing_image_id",
                "configure BREWERY_HALOGEN_IMAGE_ID or pass pinned image_id",
            ));
        }
    };
    // Validate and canonicalize every host path mount against approved_checkpoint_roots.
    let cp_path = state.validate_checkpoint_path(&req.checkpoint_path)?;
    req.checkpoint_path = cp_path.display().to_string();
    if let Some(lookup) = req.lookup_path.clone() {
        req.lookup_path = Some(
            state
                .validate_checkpoint_path(&lookup)?
                .display()
                .to_string(),
        );
    }
    if let Some(vision) = req.vision_path.clone() {
        req.vision_path = Some(
            state
                .validate_checkpoint_path(&vision)?
                .display()
                .to_string(),
        );
    }
    if let Some(tok_dir) = req.tokenizer_dir.clone() {
        req.tokenizer_dir = Some(
            state
                .validate_checkpoint_path(&tok_dir)?
                .display()
                .to_string(),
        );
    }
    // Strictly acquire exclusive GPU lock FIRST; never stop another container.
    let gpu_lock = state
        .inner
        .runtime
        .acquire_gpu_lock("brewery-live-isolated")
        .await
        .map_err(|e| AppError::conflict("gpu_busy", e.to_string()))?;
    // Strictly check free RAM headroom SECOND (gpu_lock drops automatically on error).
    if let Err(err) = state.inner.runtime.check_ram_headroom(&cp_path).await {
        drop(gpu_lock);
        return Err(AppError::conflict("insufficient_ram", err.to_string()));
    }
    let (info, probe) = match state
        .inner
        .runtime
        .create_and_start_isolated(&req, &image_id)
        .await
    {
        Ok(res) => res,
        Err(err) => {
            drop(gpu_lock);
            return Err(AppError::bad_gateway(
                "isolated_launch_failed",
                err.to_string(),
            ));
        }
    };
    state
        .inner
        .inflight_isolated
        .lock()
        .unwrap()
        .push(info.id.clone());
    let (container_cp, container_roots) = match req.checkpoint_format {
        CheckpointFormat::Hgn => (
            PathBuf::from("/brewery-checkpoint.hgn"),
            vec!["/brewery-checkpoint.hgn".into()],
        ),
        CheckpointFormat::Loom => (PathBuf::from("/model"), vec!["/model".into()]),
    };
    let startup_timeout = Duration::from_secs(req.startup_timeout_secs.unwrap_or(180));
    let (pid, start_ticks, engine_kind, total, mapped, editable, readonly) = match state
        .discover_and_map(
            &probe,
            &container_cp,
            container_roots,
            req.checkpoint_format,
            startup_timeout,
            Some(info.api_port),
        )
        .await
    {
        Ok(res) => {
            state
                .inner
                .inflight_isolated
                .lock()
                .unwrap()
                .retain(|c| c != &info.id);
            res
        }
        Err(err) => {
            state
                .inner
                .inflight_isolated
                .lock()
                .unwrap()
                .retain(|c| c != &info.id);
            let _ = probe.close().await;
            let _ = state.inner.runtime.remove_container(&info.id).await;
            drop(gpu_lock);
            return Err(err);
        }
    };
    let ttl = req
        .lease_ttl_secs
        .map(Duration::from_secs)
        .unwrap_or(state.inner.config.default_lease_ttl);
    let lease = SessionLease::new(ttl);
    let session_id = Uuid::new_v4().to_string();
    let status = SessionStatus {
        session_id: session_id.clone(),
        mode: SessionMode::Isolated,
        state: SessionState::Active,
        container_id: info.id.clone(),
        container_name: info.name,
        engine_kind,
        engine_pid: pid,
        engine_start_ticks: start_ticks,
        checkpoint_path: cp_path.display().to_string(),
        checkpoint_format: req.checkpoint_format,
        api_port: info.api_port,
        self_edit_allowed: true,
        cache_blocking_reason: None,
        prompt_cache_mode: "0".into(),
        cache_dir_set: false,
        total_tensors: total,
        mapped_tensors: mapped,
        editable_tensors: editable,
        readonly_tensors: readonly,
        modified_tensors: Vec::new(),
        lease_ttl_secs: lease.ttl_secs(),
        lease_expires_at_ms: lease.expires_at_ms(),
        last_error: None,
        release_qualified: false,
        qualification_notice: NOT_RELEASE_QUALIFIED.into(),
    };
    let sess = Arc::new(ActiveSession {
        id: session_id,
        mode: SessionMode::Isolated,
        container_id: info.id,
        checkpoint_path: cp_path,
        checkpoint_format: req.checkpoint_format,
        api_port: info.api_port,
        self_edit_allowed: true,
        probe,
        lease,
        write_lock: tokio::sync::RwLock::new(()),
        meta: Mutex::new(SessionMeta {
            status,
            undo_log: Vec::new(),
            patches_stale: false,
            undo_stale: false,
        }),
        gpu_lock: Mutex::new(Some(gpu_lock)),
        cleaned: AtomicBool::new(false),
    });
    Ok(Json(state.register_session(sess, slot_guard)))
}

async fn list_sessions(State(state): State<DaemonState>) -> Json<Value> {
    let mut items: Vec<SessionStatus> = state
        .inner
        .registry
        .lock()
        .unwrap()
        .active
        .values()
        .map(|s| s.snapshot_status())
        .collect();
    items.extend(
        state
            .inner
            .history
            .lock()
            .unwrap()
            .values()
            .map(|r| r.status.clone()),
    );
    Json(json!({ "sessions": items }))
}

async fn get_session(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<SessionStatus>, AppError> {
    if let Some(sess) = state
        .inner
        .registry
        .lock()
        .unwrap()
        .active
        .get(&id)
        .cloned()
    {
        return Ok(Json(sess.snapshot_status()));
    }
    if let Some(rec) = state.inner.history.lock().unwrap().get(&id) {
        return Ok(Json(rec.status.clone()));
    }
    Err(AppError::not_found(format!("session not found: {id}")))
}

async fn delete_session(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<SessionStatus>, AppError> {
    Ok(Json(
        state.cleanup_session(&id, SessionState::Closed).await?,
    ))
}

async fn heartbeat(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<HeartbeatResponse>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    let lease_expires_at_ms = sess.lease.renew();
    Ok(Json(HeartbeatResponse {
        session_id: id,
        lease_expires_at_ms,
        state: sess.snapshot_status().state,
    }))
}

async fn list_tensors(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<TensorQuery>,
) -> Result<Json<Value>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    let res = sess
        .probe
        .call(
            "list_tensors",
            json!({
                "offset": query.offset.unwrap_or(0),
                "limit": query.limit.unwrap_or(128),
                "query": query.query,
                "editable_only": query.editable_only.unwrap_or(false),
            }),
        )
        .await
        .map_err(AppError::from_probe)?;
    Ok(Json(res))
}

async fn read_tensor(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ReadRequest>,
) -> Result<Json<Value>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    let res = sess
        .probe
        .call(
            "read",
            json!({
                "tensor": req.tensor,
                "row": req.row.unwrap_or(0),
                "col": req.col.unwrap_or(0),
                "count": req.count.unwrap_or(16),
            }),
        )
        .await
        .map_err(AppError::from_probe)?;
    Ok(Json(res))
}

async fn edit_tensor(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<EditRequest>,
) -> Result<Json<EditResponse>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    let _write_guard = sess.write_lock.write().await;
    sess.require_active()?;
    state.verify_engine_identity(&sess).await?;

    let _attach_lock = if sess.mode == SessionMode::Attach {
        Some(
            state
                .inner
                .runtime
                .acquire_gpu_lock("brewery-live-write")
                .await
                .map_err(|e| AppError::conflict("gpu_busy", e.to_string()))?,
        )
    } else {
        None
    };
    let drain_timeout = req
        .drain_timeout_secs
        .map(Duration::from_secs)
        .unwrap_or(state.inner.config.default_drain_timeout);
    state.drain_slots(&sess, drain_timeout).await?;
    sess.require_active()?;

    let edit_id = req
        .edit_id
        .clone()
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let raw = match sess
        .probe
        .call(
            "edit",
            json!({
                "edit_id": edit_id,
                "tensor": req.tensor,
                "op": req.op,
                "params": req.params,
                "max_edit_bytes": req.max_edit_bytes,
            }),
        )
        .await
    {
        Ok(val) => val,
        Err(err) => {
            if matches!(err.code.as_str(), "spill_detected" | "spill_locked") {
                let mut meta = sess.meta.lock().unwrap();
                meta.status.state = SessionState::Failed;
                meta.status.last_error = Some(err.message.clone());
            }
            return Err(AppError::from_probe(err));
        }
    };
    let patches: Vec<PatchRecord> =
        serde_json::from_value(raw.get("patches").cloned().unwrap_or_else(|| json!([])))
            .map_err(|e| AppError::internal(format!("invalid probe patches: {e}")))?;
    let tensor_name = raw
        .get("tensor")
        .and_then(Value::as_str)
        .unwrap_or(&req.tensor)
        .to_owned();
    {
        let mut meta = sess.meta.lock().unwrap();
        if !meta.status.modified_tensors.contains(&tensor_name) {
            meta.status.modified_tensors.push(tensor_name.clone());
        }
        meta.undo_log.push(UndoLogEntry {
            edit_id: edit_id.clone(),
            tensor: tensor_name.clone(),
            patches: patches.clone(),
        });
    }
    Ok(Json(EditResponse {
        edit_id,
        tensor: tensor_name,
        bytes_modified: raw
            .get("bytes_modified")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        requested_norm: raw
            .get("requested_norm")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        stored_norm: raw
            .get("stored_norm")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        max_quant_error: raw
            .get("max_quant_error")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        spill_check_ok: raw
            .get("spill_check_ok")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        patches,
        release_qualified: false,
    }))
}

async fn snapshot_delta(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<SnapshotDeltaRequest>,
) -> Result<Json<Value>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    let res = sess
        .probe
        .call(
            "snapshot_net_delta",
            json!({ "snapshot_id": req.snapshot_id }),
        )
        .await
        .map_err(AppError::from_probe)?;
    Ok(Json(res))
}

async fn scaled_delta(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ScaledDeltaRequest>,
) -> Result<Json<Value>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    let _write_guard = sess.write_lock.write().await;
    sess.require_active()?;
    state.verify_engine_identity(&sess).await?;
    let _attach_lock = if sess.mode == SessionMode::Attach {
        Some(
            state
                .inner
                .runtime
                .acquire_gpu_lock("brewery-live-scaled-delta")
                .await
                .map_err(|e| AppError::conflict("gpu_busy", e.to_string()))?,
        )
    } else {
        None
    };
    let drain_timeout = req
        .drain_timeout_secs
        .map(Duration::from_secs)
        .unwrap_or(state.inner.config.default_drain_timeout);
    state.drain_slots(&sess, drain_timeout).await?;
    sess.require_active()?;
    let res = match sess
        .probe
        .call(
            "apply_scaled_net_delta",
            json!({
                "scale": req.scale,
                "base_snapshot_id": req.base_snapshot_id,
            }),
        )
        .await
    {
        Ok(val) => val,
        Err(err) => {
            if matches!(err.code.as_str(), "spill_detected" | "spill_locked") {
                let mut meta = sess.meta.lock().unwrap();
                meta.status.state = SessionState::Failed;
                meta.status.last_error = Some(err.message.clone());
            }
            return Err(AppError::from_probe(err));
        }
    };
    {
        let mut meta = sess.meta.lock().unwrap();
        // `apply_scaled_net_delta` does not return byte patches and pushes per-tensor
        // entries onto the probe undo stack, so mark both patch and undo state stale
        // until a full restore.
        meta.patches_stale = true;
        meta.undo_log.clear();
        meta.undo_stale = true;
        if let Some(tensors) = res.get("tensors").and_then(Value::as_array) {
            for t in tensors {
                if let Some(name) = t.get("tensor").and_then(Value::as_str)
                    && !meta.status.modified_tensors.contains(&name.to_owned())
                {
                    meta.status.modified_tensors.push(name.to_owned());
                }
            }
        }
    }
    Ok(Json(res))
}

async fn undo_edit(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<UndoRequest>,
) -> Result<Json<Value>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    let _write_guard = sess.write_lock.write().await;
    sess.require_active()?;
    {
        let meta = sess.meta.lock().unwrap();
        if meta.undo_stale {
            return Err(AppError::conflict(
                "undo_stale_after_scaled_delta",
                "undo log is stale after scaled-delta; run a full restore before undoing further edits",
            ));
        }
        if let Some(ref requested) = req.edit_id {
            match meta.undo_log.last() {
                Some(top) if &top.edit_id == requested => {}
                Some(top) => {
                    return Err(AppError::conflict(
                        "undo_mismatch",
                        format!("top edit is {}, requested {requested}", top.edit_id),
                    ));
                }
                None => {
                    return Err(AppError::conflict("nothing_to_undo", "undo log is empty"));
                }
            }
        }
    }
    sess.require_active()?;
    let res = sess
        .probe
        .call("undo", json!({ "edit_id": req.edit_id }))
        .await
        .map_err(AppError::from_probe)?;
    {
        let mut meta = sess.meta.lock().unwrap();
        meta.undo_log.pop();
        let remaining: Vec<String> = meta.undo_log.iter().map(|e| e.tensor.clone()).collect();
        meta.status
            .modified_tensors
            .retain(|t| remaining.contains(t));
    }
    Ok(Json(res))
}

async fn restore_tensors(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<RestoreRequest>,
) -> Result<Json<RestoreResponse>, AppError> {
    let sess = state.get_active(&id)?;
    let _write_guard = sess.write_lock.write().await;
    sess.require_restorable()?;
    let raw = sess
        .probe
        .call("restore", json!({ "tensor": req.tensor }))
        .await
        .map_err(AppError::from_probe)?;
    let resp: RestoreResponse = serde_json::from_value(raw)
        .map_err(|e| AppError::internal(format!("invalid restore reply: {e}")))?;
    {
        let mut meta = sess.meta.lock().unwrap();
        if let Some(tensor) = &req.tensor {
            meta.undo_log.retain(|e| &e.tensor != tensor);
            meta.status.modified_tensors.retain(|t| t != tensor);
        } else {
            meta.undo_log.clear();
            meta.status.modified_tensors.clear();
            meta.patches_stale = false;
            meta.undo_stale = false;
        }
    }
    Ok(Json(resp))
}

async fn check_restore(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<CheckRestoreResponse>, AppError> {
    let sess = state.get_active(&id)?;
    let raw = sess
        .probe
        .call("check_restore", json!({}))
        .await
        .map_err(AppError::from_probe)?;
    let resp: CheckRestoreResponse = serde_json::from_value(raw)
        .map_err(|e| AppError::internal(format!("invalid check_restore reply: {e}")))?;
    sess.meta.lock().unwrap().status.modified_tensors = resp.modified_tensors.clone();
    Ok(Json(resp))
}

fn check_purpose_allowed(sess: &ActiveSession, purpose: Option<&str>) -> Result<(), AppError> {
    if matches!(purpose, Some("self_edit" | "validate")) && !sess.self_edit_allowed {
        let reason = sess
            .meta
            .lock()
            .unwrap()
            .status
            .cache_blocking_reason
            .clone()
            .unwrap_or_else(|| "prefix caching blocks self-editing and validation".into());
        return Err(AppError::conflict("prefix_cache_enabled", reason));
    }
    Ok(())
}

fn extract_cache_n(val: &Value) -> Option<u64> {
    val.get("timings")?.get("cache_n")?.as_u64()
}

fn check_cache_metrics(
    raw: &Value,
    require_uncached: bool,
    allow_missing_cache_n: bool,
) -> Result<u64, AppError> {
    let cache_n = extract_cache_n(raw);
    if require_uncached {
        match cache_n {
            None if allow_missing_cache_n => {}
            None => {
                return Err(AppError::conflict(
                    "missing_cache_metrics",
                    "reply missing integer timings.cache_n; failing closed for uncached request",
                ));
            }
            Some(0) => {}
            Some(n) => {
                return Err(AppError::conflict(
                    "stale_kv_cache",
                    format!("graded reply reported timings.cache_n={n}"),
                ));
            }
        }
    }
    Ok(cache_n.unwrap_or(0))
}

async fn ask_model(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<AskRequest>,
) -> Result<Json<AskResponse>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    check_purpose_allowed(&sess, req.purpose.as_deref())?;
    let mut payload = json!({
        "messages": req.messages,
        "temperature": req.temperature.unwrap_or(0.0),
        "max_tokens": req.max_tokens.unwrap_or(128),
        "stream": false,
    });
    if let Some(seed) = req.seed {
        payload["seed"] = json!(seed);
    }
    let body = serde_json::to_vec(&payload).map_err(|e| AppError::internal(e.to_string()))?;
    let _read_guard = sess.write_lock.read().await;
    sess.require_active()?;
    let resp = state
        .proxy_http(
            &sess,
            "POST",
            "/v1/chat/completions",
            &[("content-type".into(), "application/json".into())],
            &body,
            Duration::from_secs(req.timeout_secs.unwrap_or(120)),
        )
        .await?;
    drop(_read_guard);
    let raw: Value = serde_json::from_slice(&resp.body)
        .map_err(|e| AppError::bad_gateway("invalid_chat_reply", e.to_string()))?;
    let allow_missing =
        sess.mode == SessionMode::Isolated && sess.checkpoint_format == CheckpointFormat::Loom;
    let cache_n = check_cache_metrics(&raw, req.require_uncached.unwrap_or(true), allow_missing)?;
    let choice = raw
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first());
    let msg = choice.and_then(|c| c.get("message"));
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let reasoning_content = msg
        .and_then(|m| m.get("reasoning_content"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    Ok(Json(AskResponse {
        status: resp.status,
        content,
        reasoning_content,
        cache_n,
        finish_reason,
        raw,
    }))
}

async fn proxy_chat(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ProxyChatRequest>,
) -> Result<Json<Value>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    check_purpose_allowed(&sess, req.purpose.as_deref())?;
    let body = serde_json::to_vec(&req.payload).map_err(|e| AppError::internal(e.to_string()))?;
    let _read_guard = sess.write_lock.read().await;
    sess.require_active()?;
    let resp = state
        .proxy_http(
            &sess,
            "POST",
            "/v1/chat/completions",
            &[("content-type".into(), "application/json".into())],
            &body,
            Duration::from_secs(req.timeout_secs.unwrap_or(180)),
        )
        .await?;
    drop(_read_guard);
    let raw: Value = serde_json::from_slice(&resp.body)
        .map_err(|e| AppError::bad_gateway("invalid_chat_reply", e.to_string()))?;
    let default_uncached = matches!(req.purpose.as_deref(), Some("self_edit" | "validate"));
    let allow_missing =
        sess.mode == SessionMode::Isolated && sess.checkpoint_format == CheckpointFormat::Loom;
    check_cache_metrics(
        &raw,
        req.require_uncached.unwrap_or(default_uncached),
        allow_missing,
    )?;
    Ok(Json(json!({ "status": resp.status, "body": raw })))
}

async fn registered_eval(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<RegisteredEvalRequest>,
) -> Result<Json<Value>, AppError> {
    let sess = state.get_active(&id)?;
    sess.require_active()?;
    check_purpose_allowed(&sess, Some("validate"))?;
    let _eval_guard = sess.write_lock.read().await;
    sess.require_active()?;
    let cache_dir = state
        .inner
        .config
        .registered_eval_cache
        .clone()
        .ok_or_else(|| {
            AppError::conflict(
                "registered_eval_unconfigured",
                "BREWERY_REGISTERED_EVALUATION_CACHE is not configured on this daemon",
            )
        })?;
    let timeout = Duration::from_secs(req.timeout_secs.unwrap_or(120));
    let summary = run_registered_eval(&cache_dir, &req, |system, user, max_tokens| {
        let state = state.clone();
        let sess = Arc::clone(&sess);
        async move {
            let body = serde_json::to_vec(&json!({
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": false,
            }))?;
            let resp = state
                .proxy_http(
                    &sess,
                    "POST",
                    "/v1/chat/completions",
                    &[("content-type".into(), "application/json".into())],
                    &body,
                    timeout,
                )
                .await
                .map_err(|e| anyhow!("{}: {}", e.code, e.message))?;
            ensure!(
                resp.status == 200,
                "registered evaluation request returned HTTP {}",
                resp.status
            );
            let raw: Value = serde_json::from_slice(&resp.body)?;
            let cache_n = extract_cache_n(&raw).or_else(|| {
                (sess.mode == SessionMode::Isolated
                    && sess.checkpoint_format == CheckpointFormat::Loom)
                    .then_some(0)
            });
            let text = raw
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            Ok((text, cache_n))
        }
    })
    .await
    .map_err(|e| {
        let msg = e.to_string();
        if msg.contains("stale_kv_cache") {
            AppError::conflict("stale_kv_cache", msg)
        } else if msg.contains("missing_cache_metrics") {
            AppError::conflict("missing_cache_metrics", msg)
        } else {
            AppError::bad_request("registered_eval_failed", msg)
        }
    })?;
    Ok(Json(
        serde_json::to_value(summary).map_err(|e| AppError::internal(e.to_string()))?,
    ))
}

fn self_history(
    state: &DaemonState,
    id: &str,
) -> Option<(PathBuf, CheckpointFormat, Vec<PatchRecord>, bool)> {
    state.inner.history.lock().unwrap().get(id).map(|rec| {
        (
            PathBuf::from(&rec.status.checkpoint_path),
            rec.status.checkpoint_format,
            rec.patches.clone(),
            rec.patches_stale,
        )
    })
}

async fn export_session(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ExportRequest>,
) -> Result<Json<ExportResponse>, AppError> {
    let (cp_path, fmt, session_patches, patches_stale) = if let Some(sess) = state
        .inner
        .registry
        .lock()
        .unwrap()
        .active
        .get(&id)
        .cloned()
    {
        (
            sess.checkpoint_path.clone(),
            sess.checkpoint_format,
            sess.active_patches(),
            sess.meta.lock().unwrap().patches_stale,
        )
    } else if let Some(rec) = self_history(&state, &id) {
        rec
    } else {
        return Err(AppError::not_found(format!("session not found: {id}")));
    };
    if req.patches.is_none() && patches_stale {
        return Err(AppError::conflict(
            "session_patches_stale",
            "session patch history is stale after scaled-delta; supply explicit patches or restore and re-apply edits before exporting",
        ));
    }
    let output = PathBuf::from(&req.output_path);
    let root = state.inner.config.approved_export_root.clone();
    let resp = tokio::task::spawn_blocking(move || {
        export_checkpoint(&cp_path, fmt, &output, &root, &req, &session_patches)
    })
    .await
    .map_err(|e| AppError::internal(e.to_string()))?
    .map_err(|e| AppError::bad_request("export_failed", e.to_string()))?;
    Ok(Json(resp))
}

async fn export_session_lora(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ExportLoraRequest>,
) -> Result<Json<ExportLoraResponse>, AppError> {
    let (cp_path, fmt, session_patches, patches_stale) = if let Some(sess) = state
        .inner
        .registry
        .lock()
        .unwrap()
        .active
        .get(&id)
        .cloned()
    {
        (
            sess.checkpoint_path.clone(),
            sess.checkpoint_format,
            sess.active_patches(),
            sess.meta.lock().unwrap().patches_stale,
        )
    } else if let Some(rec) = self_history(&state, &id) {
        rec
    } else {
        return Err(AppError::not_found(format!("session not found: {id}")));
    };
    if req.patches.is_none() && patches_stale {
        return Err(AppError::conflict(
            "session_patches_stale",
            "session patch history is stale after scaled-delta; supply explicit patches or restore and re-apply edits before exporting",
        ));
    }
    let output = PathBuf::from(&req.output_path);
    let root = state.inner.config.approved_export_root.clone();
    let resp = tokio::task::spawn_blocking(move || {
        export_lora(&cp_path, fmt, &output, &root, &req, &session_patches)
    })
    .await
    .map_err(|e| AppError::internal(e.to_string()))?
    .map_err(|e| AppError::bad_request("export_lora_failed", e.to_string()))?;
    Ok(Json(resp))
}

async fn proxy_get_json(
    state: DaemonState,
    id: String,
    path: &str,
) -> Result<Json<Value>, AppError> {
    let sess = state.get_active(&id)?;
    let resp = state
        .proxy_http(&sess, "GET", path, &[], &[], Duration::from_secs(10))
        .await?;
    let val: Value = serde_json::from_slice(&resp.body).unwrap_or(Value::Null);
    Ok(Json(json!({ "status": resp.status, "body": val })))
}

async fn proxy_health(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, AppError> {
    proxy_get_json(state, id, "/health").await
}

async fn proxy_slots(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, AppError> {
    proxy_get_json(state, id, "/slots").await
}

async fn proxy_models(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, AppError> {
    proxy_get_json(state, id, "/v1/models").await
}

/// Load a mode-0600 bearer token file or generate one atomically with mode 0600.
pub fn write_or_load_token(path: &Path) -> Result<String> {
    docker::ensure_private_parent(path)?;
    if path.exists() {
        let meta = fs::symlink_metadata(path)?;
        ensure!(meta.is_file(), "token path must be a regular file");
        let mode = meta.permissions().mode() & 0o777;
        ensure!(
            mode & 0o077 == 0,
            "token file must not be group/world accessible"
        );
        let token = fs::read_to_string(path)?.trim().to_owned();
        ensure!(token.len() >= 32, "token file is too short");
        return Ok(token);
    }
    let mut entropy = [0u8; 32];
    fs::File::open("/dev/urandom")
        .context("open /dev/urandom")?
        .read_exact(&mut entropy)?;
    let mut token = String::with_capacity(64);
    for b in entropy {
        token.push_str(&format!("{b:02x}"));
    }
    let parent = path.parent().context("token path missing parent")?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(token.as_bytes())?;
    tmp.write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    tmp.as_file()
        .set_permissions(fs::Permissions::from_mode(0o600))?;
    tmp.persist_noclobber(path)
        .map_err(|e| anyhow!("persist token file: {}", e.error))?;
    Ok(token)
}

/// Bind a Unix domain socket with mode 0600 (parent directory mode 0700).
pub fn bind_unix_socket(path: &Path) -> Result<UnixListener> {
    docker::ensure_private_parent(path)?;
    if path.exists() {
        let meta = fs::symlink_metadata(path)?;
        if meta.file_type().is_dir() {
            bail!("socket path is a directory: {}", path.display());
        }
        fs::remove_file(path)?;
    }
    let listener = UnixListener::bind(path).context("bind Unix socket")?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok(listener)
}
