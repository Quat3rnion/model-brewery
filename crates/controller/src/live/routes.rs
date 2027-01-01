use crate::{
    App,
    live::{
        LiveEditRecord, LiveRunStatus, LiveSelfEditRunRecord, LiveSelfEditSummary,
        LiveSessionRecord, LiveSessionStatus,
        client::{DEFAULT_HEARTBEAT_INTERVAL, DaemonClient, DaemonError},
        grader::{self, BatterySpec, CandidateTarget, ValidationConfig},
        self_edit::{self, SelfEditStartRequest, StoreDirectionResolver},
    },
    web::{ApiError, read, single},
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, Query, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode, header::AUTHORIZATION},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use brewery_live_daemon::protocol::{
    AskRequest, AttachRequest, CheckpointFormat, CreateSessionRequest, EditRequest,
    ExportLoraRequest, ExportRequest, LaunchIsolatedRequest, NOT_RELEASE_QUALIFIED, PatchRecord,
    ReadRequest, RestoreRequest, SessionState, SessionStatus, TensorQuery, UndoRequest, now_ms,
};
use brewery_worker::weight_source::scratch::lora as worker_lora;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Component, Path as StdPath},
    sync::Arc,
};
use tokio::sync::watch;
use uuid::Uuid;

pub fn router() -> Router<Arc<App>> {
    Router::new()
        .route("/live/containers", get(list_containers))
        .route("/live/sessions", get(list_sessions).post(create_session))
        .route(
            "/live/sessions/{id}",
            get(get_session).delete(delete_session),
        )
        .route("/live/sessions/{id}/tensors", get(list_tensors))
        .route("/live/sessions/{id}/read", post(read_tensor))
        .route("/live/sessions/{id}/edit", post(edit_tensor))
        .route("/live/sessions/{id}/undo", post(undo_edit))
        .route("/live/sessions/{id}/restore", post(restore_weights))
        .route("/live/sessions/{id}/check-restore", post(check_restore))
        .route("/live/sessions/{id}/ask", post(ask_model))
        .route(
            "/live/sessions/{id}/validate",
            post(validate_candidate).layer(DefaultBodyLimit::max(512 * 1024)),
        )
        .route("/live/sessions/{id}/export", post(export_checkpoint))
        .route("/live/sessions/{id}/export-lora", post(export_lora))
        .route(
            "/live/sessions/{id}/self-edit",
            post(start_self_edit).layer(DefaultBodyLimit::max(512 * 1024)),
        )
        .route("/live/self-edit/{run_id}", get(get_self_edit_run))
        .route(
            "/live/self-edit/{run_id}/cancel",
            post(cancel_self_edit_run),
        )
}

#[derive(Deserialize)]
struct HostQuery {
    #[serde(default)]
    host: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateLiveSessionBody {
    #[serde(default, alias = "host")]
    host_id: Option<String>,
    mode: String,
    #[serde(default)]
    container_id: Option<String>,
    #[serde(default)]
    lease_ttl_secs: Option<u64>,
    #[serde(default)]
    drain_timeout_secs: Option<u64>,
    #[serde(default)]
    probe_image_id: Option<String>,
    #[serde(default)]
    checkpoint_override: Option<String>,
    #[serde(default)]
    api_port_override: Option<u16>,
    #[serde(default)]
    checkpoint_path: Option<String>,
    #[serde(default)]
    checkpoint_format: Option<CheckpointFormat>,
    #[serde(default)]
    image_id: Option<String>,
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    lookup_path: Option<String>,
    #[serde(default)]
    vision_path: Option<String>,
    #[serde(default)]
    tokenizer_dir: Option<String>,
    #[serde(default)]
    ctx_size: Option<u32>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    startup_timeout_secs: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LiveEditBody {
    tensor: String,
    op: String,
    #[serde(default)]
    params: Value,
    #[serde(default)]
    edit_id: Option<String>,
    #[serde(default)]
    direction_id: Option<String>,
    #[serde(default)]
    layer: Option<usize>,
    #[serde(default)]
    hypothesis: Option<String>,
    #[serde(default)]
    forecast: Option<String>,
    #[serde(default)]
    max_edit_bytes: Option<u64>,
    #[serde(default)]
    drain_timeout_secs: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LiveAskBody {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    messages: Option<Vec<Value>>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    require_uncached: Option<bool>,
    #[serde(default)]
    purpose: Option<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LiveValidateBody {
    battery: BatterySpec,
    #[serde(default)]
    validation: ValidationConfig,
    #[serde(default)]
    candidate_targets: Option<Vec<CandidateTarget>>,
    #[serde(default)]
    prior_mcnemar_p_values: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LiveExportBody {
    output_path: String,
    #[serde(default)]
    run_id: Option<String>,
    #[serde(default)]
    patches: Option<Vec<PatchRecord>>,
    #[serde(default)]
    label: Option<String>,
}

fn default_lora_rank() -> usize {
    64
}

fn default_lora_energy() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LiveLoraExportBody {
    output_path: String,
    #[serde(default)]
    run_id: Option<String>,
    #[serde(default)]
    patches: Option<Vec<PatchRecord>>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    format: worker_lora::Format,
    #[serde(default = "default_lora_rank")]
    max_rank: usize,
    #[serde(default)]
    dtype: worker_lora::DType,
    #[serde(default = "default_lora_energy")]
    energy_threshold: f64,
    #[serde(default)]
    non_matrix_policy: worker_lora::NonMatrixPolicy,
    #[serde(default)]
    exact_only: bool,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    architecture: Option<String>,
}

#[derive(Serialize)]
struct LiveSessionDetail {
    session: LiveSessionRecord,
    edits: Vec<LiveEditRecord>,
    runs: Vec<LiveSelfEditSummary>,
}

fn daemon_api_error(err: DaemonError) -> ApiError {
    match err {
        DaemonError::Api {
            status,
            code,
            message,
        } => {
            let mapped = match status {
                400 => StatusCode::BAD_REQUEST,
                404 => StatusCode::NOT_FOUND,
                409 => StatusCode::CONFLICT,
                503 => StatusCode::SERVICE_UNAVAILABLE,
                _ => StatusCode::BAD_GATEWAY,
            };
            ApiError(mapped, format!("{code}: {message}"))
        }
        DaemonError::VersionMismatch { .. }
        | DaemonError::ProtocolMismatch { .. }
        | DaemonError::Transport(_)
        | DaemonError::Protocol(_) => ApiError(StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn daemon_error_response(app: &App, host_id: &str, err: DaemonError) -> Response {
    app.live.evict_if_stale(host_id, &err).await;
    daemon_api_error(err).into_response()
}

fn map_session_state(state: SessionState) -> LiveSessionStatus {
    match state {
        SessionState::Active => LiveSessionStatus::Ready,
        SessionState::Closing => LiveSessionStatus::Restoring,
        SessionState::Closed => LiveSessionStatus::Closed,
        SessionState::Expired => LiveSessionStatus::Expired,
        SessionState::Failed => LiveSessionStatus::Failed,
    }
}

fn record_from_daemon_status(
    id: String,
    host_id: String,
    status: &SessionStatus,
) -> LiveSessionRecord {
    let ts = now_ms();
    LiveSessionRecord {
        id,
        daemon_session_id: Some(status.session_id.clone()),
        host_id,
        mode: status.mode,
        status: map_session_state(status.state),
        container_id: status.container_id.clone(),
        container_name: status.container_name.clone(),
        checkpoint_path: status.checkpoint_path.clone(),
        checkpoint_format: status.checkpoint_format,
        api_port: status.api_port,
        self_edit_allowed: status.self_edit_allowed,
        cache_blocking_reason: status.cache_blocking_reason.clone(),
        prompt_cache_mode: status.prompt_cache_mode.clone(),
        cache_dir_set: status.cache_dir_set,
        total_tensors: status.total_tensors,
        mapped_tensors: status.mapped_tensors,
        editable_tensors: status.editable_tensors,
        readonly_tensors: status.readonly_tensors,
        modified_tensors: status.modified_tensors.clone(),
        lease_ttl_secs: status.lease_ttl_secs,
        lease_expires_at_ms: status.lease_expires_at_ms,
        created_at_ms: ts,
        updated_at_ms: ts,
        message: None,
        last_error: status.last_error.clone(),
        release_qualified: false,
        qualification_notice: NOT_RELEASE_QUALIFIED.to_owned(),
    }
}

fn resolve_host(app: &App, requested: Option<&str>) -> Result<(String, bool), ApiError> {
    let hosts = app.effective_hosts().map_err(ApiError::storage)?;
    let host_id = match requested.map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => id.to_owned(),
        None => app
            .live
            .default_host(&hosts)
            .ok_or_else(|| ApiError::bad("no worker host is configured for live sessions"))?,
    };
    if !app.live.host_known(&host_id, &hosts) {
        return Err(ApiError::bad("unknown worker host"));
    }
    let ssh_registered = app
        .ssh_hosts
        .defined_hosts()
        .map(|list| list.iter().any(|h| h.id == host_id))
        .unwrap_or(false);
    Ok((host_id, ssh_registered))
}

async fn daemon_client(app: &App, host_id: &str) -> Result<DaemonClient, ApiError> {
    let ssh_registered = crate::blocking(|| {
        app.ssh_hosts
            .defined_hosts()
            .map(|list| list.iter().any(|h| h.id == host_id))
            .unwrap_or(false)
    });
    app.live
        .client(host_id, ssh_registered)
        .await
        .map_err(daemon_api_error)
}

fn load_session(app: &App, id: &str) -> Result<LiveSessionRecord, ApiError> {
    app.read_store(|store| store.live_session(id))
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("live session"))
}

fn load_active_session(app: &App, id: &str) -> Result<(LiveSessionRecord, String), ApiError> {
    let session = load_session(app, id)?;
    if !session.status.is_active() {
        return Err(ApiError(
            StatusCode::CONFLICT,
            format!(
                "live session is not active (status: {})",
                session.status.key()
            ),
        ));
    }
    let daemon_sid = session
        .daemon_session_id
        .clone()
        .unwrap_or_else(|| session.id.clone());
    Ok((session, daemon_sid))
}

fn run_summary(run: &LiveSelfEditRunRecord) -> LiveSelfEditSummary {
    if let Some(ref summary) = run.summary {
        return summary.clone();
    }
    let prompt_digest = run
        .config
        .get("prompt_digest")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    LiveSelfEditSummary {
        id: run.id.clone(),
        session_id: run.session_id.clone(),
        status: run.status,
        prompt_digest,
        edits_attempted: 0,
        edits_accepted: 0,
        best_scale: None,
        registered_eval: None,
        message: run.message.clone(),
        created_at_ms: run.created_at_ms,
        updated_at_ms: run.updated_at_ms,
        finished_at_ms: run.finished_at_ms,
        release_qualified: false,
        qualification_notice: NOT_RELEASE_QUALIFIED.to_owned(),
    }
}

fn check_export_auth(app: &App, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(ref op) = app.live_export_operator else {
        return Ok(());
    };
    let auth = single(headers, AUTHORIZATION.as_str()).map_err(|_| {
        ApiError(
            StatusCode::UNAUTHORIZED,
            "export requires a single Authorization Bearer header".into(),
        )
    })?;
    let Some(header_val) = auth else {
        return Err(ApiError(
            StatusCode::UNAUTHORIZED,
            "export requires operator bearer authentication".into(),
        ));
    };
    if !header_val.starts_with("Bearer ") {
        return Err(ApiError(
            StatusCode::UNAUTHORIZED,
            "export requires Authorization: Bearer token".into(),
        ));
    }
    if op.authenticate(headers).is_none() {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "invalid export operator token".into(),
        ));
    }
    Ok(())
}

fn validate_export_path(path: &str) -> Result<(), ApiError> {
    let p = StdPath::new(path);
    if path.trim().is_empty()
        || path.len() > 4096
        || path.chars().any(char::is_control)
        || !p.is_absolute()
        || p.components().any(|c| matches!(c, Component::ParentDir))
    {
        return Err(ApiError::bad(
            "output_path must be an absolute path without '..' or control characters",
        ));
    }
    Ok(())
}

async fn refresh_session_modified(
    app: &App,
    mut session: LiveSessionRecord,
    client: &DaemonClient,
    daemon_sid: &str,
) {
    if let Ok(status) = client.get_session(daemon_sid).await {
        session.modified_tensors = status.modified_tensors;
        session.lease_expires_at_ms = status.lease_expires_at_ms;
        session.updated_at_ms = now_ms();
        let _ = app.with_store(|store| store.update_live_session(&session));
    }
}

fn derive_candidate_targets(edits: &[LiveEditRecord]) -> Vec<CandidateTarget> {
    let mut active: Vec<(&str, &str, f64)> = Vec::new();
    for edit in edits {
        match edit.op.as_str() {
            "restore" => {
                if let Some(tensor) = edit.params.get("tensor").and_then(Value::as_str) {
                    active.retain(|(_, t, _)| *t != tensor);
                } else {
                    active.clear();
                }
            }
            "undo" => {
                let target = edit
                    .params
                    .get("undone_edit_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty());
                if let Some(target_id) = target {
                    if let Some(pos) = active.iter().rposition(|(id, _, _)| *id == target_id) {
                        active.remove(pos);
                    }
                } else {
                    active.pop();
                }
            }
            "auto_rollback" => {
                if let Some(target_id) = edit
                    .params
                    .get("rolled_back_edit_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    && let Some(pos) = active.iter().rposition(|(id, _, _)| *id == target_id)
                {
                    active.remove(pos);
                }
            }
            _ if !edit.undone => {
                active.push((&edit.edit_id, &edit.tensor, edit.stored_norm.max(0.0)));
            }
            _ => {}
        }
    }
    let mut grouped: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    for (_, tensor, norm) in active {
        let entry = grouped.entry(tensor.to_owned()).or_insert(0.0);
        *entry = entry.hypot(norm);
    }
    grouped
        .into_iter()
        .map(|(tensor, target_l2_norm)| CandidateTarget {
            tensor,
            target_l2_norm,
            numel: None,
            layer: None,
        })
        .collect()
}

async fn list_containers(State(app): State<Arc<App>>, Query(query): Query<HostQuery>) -> Response {
    let (host_id, ssh_registered) =
        match crate::blocking(|| resolve_host(&app, query.host.as_deref())) {
            Ok(pair) => pair,
            Err(err) => return err.into_response(),
        };
    let client = match app.live.client(&host_id, ssh_registered).await {
        Ok(c) => c,
        Err(err) => return daemon_error_response(&app, &host_id, err).await,
    };
    match client.list_containers().await {
        Ok(containers) => {
            Json(json!({ "host_id": host_id, "containers": containers })).into_response()
        }
        Err(err) => daemon_error_response(&app, &host_id, err).await,
    }
}

async fn create_session(
    State(app): State<Arc<App>>,
    payload: Result<Json<CreateLiveSessionBody>, JsonRejection>,
) -> Response {
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    let (host_id, ssh_registered) =
        match crate::blocking(|| resolve_host(&app, body.host_id.as_deref())) {
            Ok(pair) => pair,
            Err(err) => return err.into_response(),
        };
    let create_req = match body.mode.as_str() {
        "attach" => {
            let Some(container_id) = body.container_id.filter(|s| !s.trim().is_empty()) else {
                return ApiError::bad("attach mode requires container_id").into_response();
            };
            CreateSessionRequest::Attach(AttachRequest {
                container_id,
                lease_ttl_secs: body.lease_ttl_secs,
                drain_timeout_secs: body.drain_timeout_secs,
                probe_image_id: body.probe_image_id,
                checkpoint_override: body.checkpoint_override,
                api_port_override: body.api_port_override,
            })
        }
        "isolated" => {
            let Some(checkpoint_path) = body.checkpoint_path.filter(|s| !s.trim().is_empty())
            else {
                return ApiError::bad("isolated mode requires checkpoint_path").into_response();
            };
            let Some(checkpoint_format) = body.checkpoint_format else {
                return ApiError::bad("isolated mode requires checkpoint_format").into_response();
            };
            CreateSessionRequest::Isolated(LaunchIsolatedRequest {
                checkpoint_path,
                checkpoint_format,
                image_id: body.image_id,
                preset: body.preset,
                lookup_path: body.lookup_path,
                vision_path: body.vision_path,
                tokenizer_dir: body.tokenizer_dir,
                ctx_size: body.ctx_size,
                max_tokens: body.max_tokens,
                lease_ttl_secs: body.lease_ttl_secs,
                startup_timeout_secs: body.startup_timeout_secs,
            })
        }
        _ => return ApiError::bad("mode must be 'attach' or 'isolated'").into_response(),
    };

    let client = match app.live.client(&host_id, ssh_registered).await {
        Ok(c) => c,
        Err(err) => return daemon_error_response(&app, &host_id, err).await,
    };
    let status = match client.create_session(&create_req).await {
        Ok(s) => s,
        Err(err) => return daemon_error_response(&app, &host_id, err).await,
    };
    let id = Uuid::new_v4().hyphenated().to_string();
    let record = record_from_daemon_status(id.clone(), host_id, &status);
    if let Err(err) = app.with_store(|store| store.add_live_session(&record)) {
        let _ = client.delete_session(&status.session_id).await;
        return ApiError::storage(err).into_response();
    }
    let hb = client.spawn_heartbeat(status.session_id, DEFAULT_HEARTBEAT_INTERVAL);
    app.live.store_heartbeat(id, hb);
    (StatusCode::CREATED, Json(record)).into_response()
}

async fn list_sessions(State(app): State<Arc<App>>) -> Response {
    match app.read_store(|store| store.live_sessions()) {
        Ok(sessions) => Json(json!({ "sessions": sessions })).into_response(),
        Err(err) => ApiError::storage(err).into_response(),
    }
}

async fn get_session(State(app): State<Arc<App>>, Path(id): Path<String>) -> Response {
    let detail = app.read_store(|store| {
        let Some(session) = store.live_session(&id)? else {
            return Ok::<_, crate::Error>(None);
        };
        let edits = store.live_edits(&id)?;
        let runs = store
            .live_self_edit_runs(Some(&id))?
            .iter()
            .map(run_summary)
            .collect();
        Ok(Some(LiveSessionDetail {
            session,
            edits,
            runs,
        }))
    });
    match detail {
        Ok(Some(mut d)) => {
            if d.session.last_error.is_none() {
                d.session.last_error = app.live.heartbeat_error(&id);
            }
            Json(d).into_response()
        }
        Ok(None) => ApiError::not_found("live session").into_response(),
        Err(err) => ApiError::storage(err).into_response(),
    }
}

async fn delete_session(State(app): State<Arc<App>>, Path(id): Path<String>) -> Response {
    let _op_guard = match app.live.try_reserve_delete(&id) {
        Ok(guard) => guard,
        Err(msg) => return ApiError(StatusCode::CONFLICT, msg.into()).into_response(),
    };
    let mut session = match load_session(&app, &id) {
        Ok(s) => s,
        Err(err) => return err.into_response(),
    };
    if session.status.is_active()
        && let Some(ref daemon_sid) = session.daemon_session_id
    {
        let client = match daemon_client(&app, &session.host_id).await {
            Ok(c) => c,
            Err(err) => return err.into_response(),
        };
        match client.delete_session(daemon_sid).await {
            Ok(status) => {
                session.status = map_session_state(status.state);
                session.modified_tensors = status.modified_tensors;
                session.lease_expires_at_ms = status.lease_expires_at_ms;
                session.last_error = status.last_error;
            }
            Err(DaemonError::Api { status: 404, .. }) => {
                session.status = LiveSessionStatus::Closed;
            }
            Err(err) => return daemon_error_response(&app, &session.host_id, err).await,
        }
    } else if session.status.is_active() {
        session.status = LiveSessionStatus::Closed;
    }
    if session.status.is_active() {
        session.status = LiveSessionStatus::Closed;
    }
    app.live.stop_heartbeat(&id);
    session.updated_at_ms = now_ms();
    if let Err(err) = app.with_store(|store| store.update_live_session(&session)) {
        return ApiError::storage(err).into_response();
    }
    Json(session).into_response()
}

async fn list_tensors(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    Query(query): Query<TensorQuery>,
) -> Response {
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    match client.list_tensors(&daemon_sid, &query).await {
        Ok(val) => Json(val).into_response(),
        Err(err) => daemon_error_response(&app, &session.host_id, err).await,
    }
}

async fn read_tensor(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    payload: Result<Json<ReadRequest>, JsonRejection>,
) -> Response {
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    if body.tensor.trim().is_empty() {
        return ApiError::bad("tensor must not be empty").into_response();
    }
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    match client.read_tensor(&daemon_sid, &body).await {
        Ok(val) => Json(val).into_response(),
        Err(err) => daemon_error_response(&app, &session.host_id, err).await,
    }
}

async fn edit_tensor(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    payload: Result<Json<LiveEditBody>, JsonRejection>,
) -> Response {
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    if body.tensor.trim().is_empty() || body.op.trim().is_empty() {
        return ApiError::bad("tensor and op must not be empty").into_response();
    }
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };

    let mut raw_params = if body.params.is_null() {
        json!({})
    } else {
        body.params
    };
    if let Some(dir_id) = body.direction_id.filter(|s| !s.trim().is_empty()) {
        let Some(layer) = body.layer else {
            return ApiError::bad("direction_id requires layer").into_response();
        };
        let Some(obj) = raw_params.as_object_mut() else {
            return ApiError::bad("params must be an object").into_response();
        };
        if obj.contains_key("vector") || obj.contains_key("direction") {
            return ApiError::bad(
                "provide direction_id at top level or inside params.vector, not both",
            )
            .into_response();
        }
        obj.insert(
            "vector".into(),
            json!({ "direction_id": dir_id, "layer": layer }),
        );
    }

    let resolver = StoreDirectionResolver::new(&app.store);
    let (daemon_params, mut stored_params) = match self_edit::resolve_edit_params(
        &client,
        &daemon_sid,
        &resolver,
        &body.tensor,
        &body.op,
        &raw_params,
    )
    .await
    {
        Ok(pair) => pair,
        Err(err) => return ApiError::bad(err.to_string()).into_response(),
    };

    let resp = match client
        .edit_tensor(
            &daemon_sid,
            &EditRequest {
                edit_id: body.edit_id,
                tensor: body.tensor.clone(),
                op: body.op.clone(),
                params: daemon_params,
                max_edit_bytes: body.max_edit_bytes,
                drain_timeout_secs: body.drain_timeout_secs,
            },
        )
        .await
    {
        Ok(r) => r,
        Err(err) => return daemon_error_response(&app, &session.host_id, err).await,
    };

    if let Some(obj) = stored_params.as_object_mut() {
        if let Some(h) = body.hypothesis {
            obj.insert("hypothesis".into(), json!(h));
        }
        if let Some(f) = body.forecast {
            obj.insert("forecast".into(), json!(f));
        }
    }
    let record = LiveEditRecord {
        seq: None,
        session_id: session.id.clone(),
        edit_id: resp.edit_id.clone(),
        tensor: resp.tensor.clone(),
        op: body.op,
        params: stored_params,
        bytes_modified: resp.bytes_modified,
        requested_norm: resp.requested_norm,
        stored_norm: resp.stored_norm,
        max_quant_error: resp.max_quant_error,
        spill_check_ok: resp.spill_check_ok,
        patches: resp.patches.clone(),
        undone: false,
        created_at_ms: now_ms(),
    };
    if let Err(err) = app.with_store(|store| {
        store.add_live_edit(&record)?;
        let mut updated = session;
        if !updated.modified_tensors.contains(&resp.tensor) {
            updated.modified_tensors.push(resp.tensor.clone());
        }
        updated.updated_at_ms = now_ms();
        store.update_live_session(&updated)
    }) {
        return ApiError::storage(err).into_response();
    }
    Json(resp).into_response()
}

async fn undo_edit(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    payload: Result<Json<UndoRequest>, JsonRejection>,
) -> Response {
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    let reply = match client.undo(&daemon_sid, &body).await {
        Ok(v) => v,
        Err(err) => return daemon_error_response(&app, &session.host_id, err).await,
    };
    if reply.get("undone") == Some(&Value::Bool(true)) {
        let undone_id = reply
            .get("edit_id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .or_else(|| body.edit_id.as_deref().filter(|s| !s.trim().is_empty()));
        let undone_param = match undone_id {
            Some(id) => Value::String(id.to_owned()),
            None => Value::Null,
        };
        let record = LiveEditRecord {
            seq: None,
            session_id: session.id.clone(),
            edit_id: format!("undo-{}", &Uuid::new_v4().simple().to_string()[..12]),
            tensor: String::new(),
            op: "undo".into(),
            params: json!({ "undone_edit_id": undone_param }),
            bytes_modified: 0,
            requested_norm: 0.0,
            stored_norm: 0.0,
            max_quant_error: 0.0,
            spill_check_ok: true,
            patches: Vec::new(),
            undone: true,
            created_at_ms: now_ms(),
        };
        if let Err(err) = app.with_store(|store| store.add_live_edit(&record)) {
            return ApiError::storage(err).into_response();
        }
        refresh_session_modified(&app, session, &client, &daemon_sid).await;
    }
    Json(reply).into_response()
}

async fn restore_weights(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    payload: Result<Json<RestoreRequest>, JsonRejection>,
) -> Response {
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    let resp = match client.restore(&daemon_sid, &body).await {
        Ok(r) => r,
        Err(err) => return daemon_error_response(&app, &session.host_id, err).await,
    };
    let record = LiveEditRecord {
        seq: None,
        session_id: session.id.clone(),
        edit_id: format!("restore-{}", &Uuid::new_v4().simple().to_string()[..12]),
        tensor: body.tensor.clone().unwrap_or_default(),
        op: "restore".into(),
        params: json!({ "tensor": body.tensor, "restored_tensors": resp.restored_tensors }),
        bytes_modified: resp.bytes_restored,
        requested_norm: 0.0,
        stored_norm: 0.0,
        max_quant_error: 0.0,
        spill_check_ok: true,
        patches: Vec::new(),
        undone: true,
        created_at_ms: now_ms(),
    };
    if let Err(err) = app.with_store(|store| store.add_live_edit(&record)) {
        return ApiError::storage(err).into_response();
    }
    refresh_session_modified(&app, session, &client, &daemon_sid).await;
    Json(resp).into_response()
}

async fn check_restore(State(app): State<Arc<App>>, Path(id): Path<String>) -> Response {
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    match client.check_restore(&daemon_sid).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => daemon_error_response(&app, &session.host_id, err).await,
    }
}

async fn ask_model(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    payload: Result<Json<LiveAskBody>, JsonRejection>,
) -> Response {
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    let messages = match (body.messages, body.prompt) {
        (Some(msgs), _) if !msgs.is_empty() => msgs,
        (_, Some(prompt)) if !prompt.trim().is_empty() => {
            vec![json!({ "role": "user", "content": prompt })]
        }
        _ => return ApiError::bad("provide non-empty prompt or messages").into_response(),
    };
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    let req = AskRequest {
        messages,
        max_tokens: body.max_tokens,
        temperature: body.temperature,
        seed: body.seed,
        require_uncached: Some(body.require_uncached.unwrap_or(true)),
        purpose: body.purpose,
        timeout_secs: body.timeout_secs,
    };
    match client.ask(&daemon_sid, &req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => daemon_error_response(&app, &session.host_id, err).await,
    }
}

fn validate_error_status(err: &anyhow::Error) -> StatusCode {
    let msg = err.to_string();
    if msg.starts_with("invalid_candidate:") {
        return StatusCode::BAD_REQUEST;
    }
    if msg.starts_with("tensor_not_found:") {
        return StatusCode::NOT_FOUND;
    }
    if let Some(DaemonError::Api { status, code, .. }) = err
        .chain()
        .find_map(|cause| cause.downcast_ref::<DaemonError>())
    {
        if *status == 409
            || matches!(
                code.as_str(),
                "prefix_cache_enabled" | "stale_kv_cache" | "slots_busy" | "cache_hit_detected"
            )
        {
            return StatusCode::CONFLICT;
        }
        if *status == 404 {
            return StatusCode::NOT_FOUND;
        }
        if *status == 400 {
            return StatusCode::BAD_REQUEST;
        }
    }
    if msg.contains("prefix_cache_enabled")
        || msg.contains("stale_kv_cache")
        || msg.contains("slots_busy")
        || msg.contains("cache_hit_detected")
        || msg.contains("(HTTP 409)")
    {
        return StatusCode::CONFLICT;
    }
    StatusCode::BAD_GATEWAY
}

async fn validate_candidate(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    payload: Result<Json<LiveValidateBody>, JsonRejection>,
) -> Response {
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    if let Err(err) = body.battery.validate() {
        return ApiError::bad(err.to_string()).into_response();
    }
    if let Err(err) = body.validation.validate() {
        return ApiError::bad(err.to_string()).into_response();
    }
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let targets = match body.candidate_targets {
        Some(t) if !t.is_empty() => t,
        _ => {
            let edits = match app.read_store(|store| store.live_edits(&session.id)) {
                Ok(e) => e,
                Err(err) => return ApiError::storage(err).into_response(),
            };
            let derived = derive_candidate_targets(&edits);
            if derived.is_empty() {
                return ApiError::bad(
                    "no active edits; supply candidate_targets or apply an edit first",
                )
                .into_response();
            }
            derived
        }
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    let res = grader::evaluate_candidate(
        &client,
        &daemon_sid,
        &body.battery,
        &body.validation,
        &targets,
        None,
        &body.prior_mcnemar_p_values,
    )
    .await;
    let host_id = session.host_id.clone();
    refresh_session_modified(&app, session, &client, &daemon_sid).await;
    match res {
        Ok(card) => Json(card).into_response(),
        Err(err) => {
            let msg = err.to_string();
            app.live.evict_if_error_message(&host_id, &msg).await;
            ApiError(validate_error_status(&err), msg).into_response()
        }
    }
}

fn resolve_export_patches(
    app: &App,
    session: &LiveSessionRecord,
    run_id: Option<&str>,
    explicit_patches: Option<Vec<PatchRecord>>,
) -> Result<Option<Vec<PatchRecord>>, ApiError> {
    if let Some(run_id) = run_id {
        let run = app
            .read_store(|store| store.live_self_edit_run(run_id))
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("live self-edit run"))?;
        if run.session_id != session.id {
            return Err(ApiError(
                StatusCode::CONFLICT,
                "self-edit run does not belong to this live session".into(),
            ));
        }
        let Some(raw_patches) = run
            .summary
            .as_ref()
            .and_then(|s| s.registered_eval.as_ref())
            .and_then(|ev| ev.get("patches"))
            .cloned()
        else {
            return Err(ApiError(
                StatusCode::CONFLICT,
                "self-edit run has no winning patches to export".into(),
            ));
        };
        match serde_json::from_value::<Vec<PatchRecord>>(raw_patches) {
            Ok(list) if !list.is_empty() => Ok(Some(list)),
            Ok(_) => Err(ApiError(
                StatusCode::CONFLICT,
                "self-edit run has empty winning patch list".into(),
            )),
            Err(err) => Err(ApiError::storage(format!("decode winning patches: {err}"))),
        }
    } else {
        Ok(explicit_patches)
    }
}

async fn export_checkpoint(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    payload: Result<Json<LiveExportBody>, JsonRejection>,
) -> Response {
    if let Err(err) = check_export_auth(&app, &headers) {
        return err.into_response();
    }
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    if let Err(err) = validate_export_path(&body.output_path) {
        return err.into_response();
    }
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let patches = match resolve_export_patches(&app, &session, body.run_id.as_deref(), body.patches)
    {
        Ok(list) => list,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    match client
        .export(
            &daemon_sid,
            &ExportRequest {
                output_path: body.output_path,
                patches,
                label: body.label,
            },
        )
        .await
    {
        Ok(mut resp) => {
            resp.release_qualified = false;
            resp.qualification_notice = NOT_RELEASE_QUALIFIED.to_owned();
            Json(resp).into_response()
        }
        Err(err) => daemon_error_response(&app, &session.host_id, err).await,
    }
}

async fn export_lora(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    payload: Result<Json<LiveLoraExportBody>, JsonRejection>,
) -> Response {
    if let Err(err) = check_export_auth(&app, &headers) {
        return err.into_response();
    }
    let body = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    if let Err(err) = validate_export_path(&body.output_path) {
        return err.into_response();
    }
    let options = worker_lora::Options {
        format: body.format,
        baseline: worker_lora::Baseline::Root,
        max_rank: body.max_rank,
        dtype: body.dtype,
        energy_threshold: body.energy_threshold,
        non_matrix_policy: body.non_matrix_policy,
        exact_only: body.exact_only,
        seed: body.seed,
        architecture: body.architecture,
    };
    if let Err(err) = options.validate() {
        return ApiError::bad(err.to_string()).into_response();
    }
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let count = match app.read_store(|store| store.lora_export_count()) {
        Ok(n) => n,
        Err(err) => return ApiError::storage(err).into_response(),
    };
    if count >= crate::scratch::lora::MAX_EXPORTS {
        return ApiError(StatusCode::CONFLICT, "LoRA export limit reached".into()).into_response();
    }
    let patches = match resolve_export_patches(&app, &session, body.run_id.as_deref(), body.patches)
    {
        Ok(list) => list,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    let resp = match client
        .export_lora(
            &daemon_sid,
            &ExportLoraRequest {
                output_path: body.output_path,
                patches,
                label: body.label,
                options,
            },
        )
        .await
    {
        Ok(resp) => resp,
        Err(err) => return daemon_error_response(&app, &session.host_id, err).await,
    };

    let base_model_id = app
        .read_store(|store| store.models())
        .ok()
        .and_then(|models| {
            models
                .into_iter()
                .find(|m| m.host == session.host_id && m.path == session.checkpoint_path)
                .map(|m| m.id)
        })
        .unwrap_or_else(|| session.id.clone());

    let export = crate::scratch::lora::LoraExport {
        id: crate::domain::id(),
        schema: worker_lora::SCHEMA.into(),
        qualification: NOT_RELEASE_QUALIFIED.into(),
        source_kind: "live_session".into(),
        scratch_id: None,
        rotation_list_id: None,
        live_session_id: Some(session.id.clone()),
        live_run_id: body.run_id,
        base_model_id,
        host: session.host_id.clone(),
        created_at_ms: now_ms(),
        job_id: None,
        library_model_ids: std::collections::BTreeMap::new(),
        report: resp.report.clone(),
    };

    if let Err(err) = app.with_store(|store| {
        let tx = store.submission_transaction()?;
        crate::store::Store::insert_lora_export_tx(&tx, &export, &resp.output_path)?;
        tx.commit()?;
        Ok::<_, crate::Error>(())
    }) {
        return ApiError::storage(err).into_response();
    }

    Json(json!({
        "output_path": resp.output_path,
        "patches_applied": resp.patches_applied,
        "provenance_path": resp.provenance_path,
        "report": resp.report,
        "lora_export": export,
        "release_qualified": false,
        "qualification_notice": NOT_RELEASE_QUALIFIED,
    }))
    .into_response()
}

async fn start_self_edit(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    payload: Result<Json<SelfEditStartRequest>, JsonRejection>,
) -> Response {
    let req = match read(payload) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    if let Err(err) = req.validate() {
        return ApiError::bad(err.to_string()).into_response();
    }
    let mut op_guard = match app.live.try_reserve_self_edit(&id) {
        Ok(guard) => guard,
        Err(msg) => return ApiError(StatusCode::CONFLICT, msg.into()).into_response(),
    };
    let (session, daemon_sid) = match load_active_session(&app, &id) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };
    let client = match daemon_client(&app, &session.host_id).await {
        Ok(c) => c,
        Err(err) => return err.into_response(),
    };
    let model_id = match self_edit::preflight_check(&client, &session, &daemon_sid).await {
        Ok(model_id) => model_id,
        Err(err) => {
            let msg = err.to_string();
            app.live
                .evict_if_error_message(&session.host_id, &msg)
                .await;
            let status = if msg.starts_with("prefix_cache_enabled:")
                || msg.starts_with("tools_unsupported:")
                || msg.starts_with("health_unhealthy:")
                || msg.starts_with("models_unhealthy:")
            {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_GATEWAY
            };
            return ApiError(status, msg).into_response();
        }
    };

    let run_id = Uuid::new_v4().hyphenated().to_string();
    let run = self_edit::initial_run_record(&session.id, run_id.clone(), &req, now_ms());
    if let Err(err) = app.with_store(|store| store.add_live_self_edit_run(&run)) {
        return ApiError::storage(err).into_response();
    }
    let (cancel_tx, cancel_rx) = watch::channel(false);
    app.live
        .promote_self_edit(&mut op_guard, run_id.clone(), cancel_tx);

    let app_task = app.clone();
    let run_task = run.clone();
    let run_id_task = run_id.clone();
    tokio::spawn(async move {
        let _op_guard = op_guard;
        let resolver = StoreDirectionResolver::new(&app_task.store);
        let outcome = self_edit::run_self_edit_persisted(
            &client,
            &app_task.store,
            &resolver,
            &session,
            run_task,
            model_id,
            req,
            cancel_rx,
        )
        .await;
        if let Err(err) = outcome {
            let msg = err.to_string();
            app_task
                .live
                .evict_if_error_message(&session.host_id, &msg)
                .await;
            app_task.with_store(|store| {
                if let Ok(Some(mut current)) = store.live_self_edit_run(&run_id_task)
                    && !current.status.is_terminal()
                {
                    let ts = now_ms();
                    current.status = LiveRunStatus::Failed;
                    current.message = Some(msg.clone());
                    current.updated_at_ms = ts;
                    current.finished_at_ms = Some(ts);
                    let _ = store.update_live_self_edit_run(&current);
                }
            });
        }
    });

    (StatusCode::ACCEPTED, Json(run)).into_response()
}

async fn get_self_edit_run(State(app): State<Arc<App>>, Path(run_id): Path<String>) -> Response {
    match app.read_store(|store| store.live_self_edit_run(&run_id)) {
        Ok(Some(run)) => Json(run).into_response(),
        Ok(None) => ApiError::not_found("live self-edit run").into_response(),
        Err(err) => ApiError::storage(err).into_response(),
    }
}

async fn cancel_self_edit_run(State(app): State<Arc<App>>, Path(run_id): Path<String>) -> Response {
    let mut run = match app.read_store(|store| store.live_self_edit_run(&run_id)) {
        Ok(Some(r)) => r,
        Ok(None) => return ApiError::not_found("live self-edit run").into_response(),
        Err(err) => return ApiError::storage(err).into_response(),
    };
    if !run.status.is_terminal() && app.live.cancel_run(&run_id) {
        run.message = Some("Cancellation requested.".into());
    }
    Json(run).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daemon_api_error_maps_auth_and_unexpected_statuses_to_bad_gateway() {
        for status in [401u16, 403, 418, 500, 302] {
            let err = daemon_api_error(DaemonError::Api {
                status,
                code: "backend_err".into(),
                message: "nope".into(),
            });
            assert_eq!(err.0, StatusCode::BAD_GATEWAY, "status {status}");
        }
        assert_eq!(
            daemon_api_error(DaemonError::Api {
                status: 400,
                code: "bad".into(),
                message: "m".into(),
            })
            .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            daemon_api_error(DaemonError::Api {
                status: 404,
                code: "missing".into(),
                message: "m".into(),
            })
            .0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            daemon_api_error(DaemonError::Api {
                status: 409,
                code: "conflict".into(),
                message: "m".into(),
            })
            .0,
            StatusCode::CONFLICT
        );
        assert_eq!(
            daemon_api_error(DaemonError::Api {
                status: 503,
                code: "busy".into(),
                message: "m".into(),
            })
            .0,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn derive_candidate_targets_pops_on_null_or_empty_undone_edit_id() {
        let mk = |edit_id: &str, op: &str, tensor: &str, norm: f64, params: Value, undone: bool| {
            LiveEditRecord {
                seq: None,
                session_id: "s".into(),
                edit_id: edit_id.into(),
                tensor: tensor.into(),
                op: op.into(),
                params,
                bytes_modified: 16,
                requested_norm: norm,
                stored_norm: norm,
                max_quant_error: 0.0,
                spill_check_ok: true,
                patches: Vec::new(),
                undone,
                created_at_ms: 0,
            }
        };
        let edits = vec![
            mk("e1", "add_scalar", "t1", 0.3, json!({}), false),
            mk("e2", "add_scalar", "t2", 0.4, json!({}), false),
            mk("u1", "undo", "", 0.0, json!({ "undone_edit_id": "" }), true),
            mk(
                "u2",
                "undo",
                "",
                0.0,
                json!({ "undone_edit_id": null }),
                true,
            ),
        ];
        assert!(derive_candidate_targets(&edits).is_empty());

        let one_left = vec![
            mk("e1", "add_scalar", "t1", 0.3, json!({}), false),
            mk("e2", "add_scalar", "t2", 0.4, json!({}), false),
            mk("u1", "undo", "", 0.0, json!({ "undone_edit_id": "" }), true),
        ];
        let targets = derive_candidate_targets(&one_left);
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].tensor, "t1");
    }

    #[test]
    fn validate_error_status_maps_conflicts_to_409() {
        for msg in [
            "prefix_cache_enabled: caching active",
            "stale_kv_cache: cache_n=4",
            "slots_busy: serving another request",
            "cache_hit_detected: unexpected hit",
            "restore failed: session_inactive: closing (HTTP 409)",
        ] {
            let err = anyhow::anyhow!("{msg}");
            assert_eq!(
                validate_error_status(&err),
                StatusCode::CONFLICT,
                "expected 409 for {msg}"
            );
        }
        let wrapped = anyhow::Error::new(DaemonError::Api {
            status: 409,
            code: "slots_busy".into(),
            message: "busy".into(),
        })
        .context("apply scaled delta");
        assert_eq!(validate_error_status(&wrapped), StatusCode::CONFLICT);
        assert_eq!(
            validate_error_status(&anyhow::anyhow!("invalid_candidate: bad norm")),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_error_status(&anyhow::anyhow!("tensor_not_found: missing")),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            validate_error_status(&anyhow::anyhow!("transport dropped")),
            StatusCode::BAD_GATEWAY
        );
    }
}
