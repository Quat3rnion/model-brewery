#[path = "support/contract.rs"]
mod contract;

use axum::{
    Json, Router,
    extract::{Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use brewery_live_daemon::protocol::{
    AskRequest, AskResponse, CheckRestoreResponse, CheckpointFormat, ContainerInfo,
    CreateSessionRequest, DaemonCapabilities, EditRequest, EditResponse, ExportLoraRequest,
    ExportLoraResponse, ExportRequest, ExportResponse, HandshakeResponse, HeartbeatResponse,
    NOT_RELEASE_QUALIFIED, PROTOCOL_VERSION, PatchRecord, ProxyChatRequest, ReadRequest,
    RestoreRequest, RestoreResponse, ScaledDeltaRequest, SessionMode, SessionState, SessionStatus,
    SnapshotDeltaRequest, TensorQuery, UndoRequest,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    os::unix::fs::PermissionsExt,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    thread::sleep,
    time::{Duration, Instant},
};
use tokio::{
    net::UnixListener,
    sync::{Notify, oneshot},
};

const TEST_TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const EXPORT_OPERATOR_TOKEN: &str =
    "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
const EXPECTED_LIVE_MCP_TOOLS: &[&str] = &[
    "live_ask",
    "live_check_restore",
    "live_edit",
    "live_read",
    "live_restore",
    "live_status",
    "live_tensors",
    "live_undo",
    "live_validate",
];

#[derive(Clone, Debug, PartialEq, Eq)]
enum WeightsState {
    Clean,
    Candidate(String),
    Noise(u64),
}

struct MockDaemonState {
    expected_token: String,
    weights: WeightsState,
    active_edits: Vec<(String, String)>,
    edit_requests: Vec<EditRequest>,
    undo_requests: Vec<UndoRequest>,
    restore_calls: usize,
    delete_calls: usize,
    heartbeat_calls: usize,
    export_requests: Vec<ExportRequest>,
    export_lora_requests: Vec<ExportLoraRequest>,
    chat_turn: usize,
    last_query: Option<String>,
    sessions_created: usize,
    omit_undo_edit_id: bool,
    fail_delete_500: bool,
    hold_health: Option<Arc<Notify>>,
    health_entered: Option<Arc<Notify>>,
}

impl MockDaemonState {
    fn new(expected_token: String) -> Self {
        Self {
            expected_token,
            weights: WeightsState::Clean,
            active_edits: Vec::new(),
            edit_requests: Vec::new(),
            undo_requests: Vec::new(),
            restore_calls: 0,
            delete_calls: 0,
            heartbeat_calls: 0,
            export_requests: Vec::new(),
            export_lora_requests: Vec::new(),
            chat_turn: 0,
            last_query: None,
            sessions_created: 0,
            omit_undo_edit_id: false,
            fail_delete_500: false,
            hold_health: None,
            health_entered: None,
        }
    }

    fn session_status(
        &self,
        session_id: &str,
        container_id: &str,
        state: SessionState,
    ) -> SessionStatus {
        let cached = container_id == "cid-cached";
        let (self_edit_allowed, cache_blocking_reason, prompt_cache_mode) = if cached {
            (
                false,
                Some("Prefix caching is enabled (HALOGEN_PROMPT_CACHE=1).".into()),
                "1".into(),
            )
        } else {
            (true, None, "0".into())
        };
        let modified_tensors: Vec<String> = self
            .active_edits
            .iter()
            .map(|(_, t)| t.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        SessionStatus {
            session_id: session_id.to_owned(),
            mode: SessionMode::Attach,
            state,
            container_id: container_id.to_owned(),
            container_name: if cached {
                "halogen-cached".into()
            } else {
                "halogen-uncached".into()
            },
            engine_kind: "hgn".into(),
            engine_pid: 4242,
            engine_start_ticks: 100,
            checkpoint_path: "/models/test.hgn".into(),
            checkpoint_format: CheckpointFormat::Hgn,
            api_port: 18080,
            self_edit_allowed,
            cache_blocking_reason,
            prompt_cache_mode,
            cache_dir_set: false,
            total_tensors: 1,
            mapped_tensors: 1,
            editable_tensors: 1,
            readonly_tensors: 0,
            modified_tensors,
            lease_ttl_secs: 60,
            lease_expires_at_ms: 9_999_999_999_999,
            last_error: None,
            release_qualified: false,
            qualification_notice: NOT_RELEASE_QUALIFIED.into(),
        }
    }
}

fn check_daemon_auth(headers: &HeaderMap, expected: &str) -> Result<(), StatusCode> {
    let ok = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|tok| tok == expected);
    if ok {
        Ok(())
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

fn container_for_session(sid: &str) -> &'static str {
    if sid.contains("cached") && !sid.contains("uncached") {
        "cid-cached"
    } else {
        "cid-uncached"
    }
}

async fn spawn_mock_daemon(
    state: Arc<Mutex<MockDaemonState>>,
) -> (tempfile::TempDir, PathBuf, oneshot::Sender<()>) {
    let dir = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir()
        .unwrap();
    let sock = dir.path().join("live-daemon.sock");
    let listener = UnixListener::bind(&sock).unwrap();

    let app = Router::new()
        .route(
            "/v1/handshake",
            get(|State(st): State<Arc<Mutex<MockDaemonState>>>, headers: HeaderMap| async move {
                check_daemon_auth(&headers, &st.lock().unwrap().expected_token)?;
                Ok::<_, StatusCode>(Json(HandshakeResponse {
                    protocol_version: PROTOCOL_VERSION,
                    workspace_version: env!("CARGO_PKG_VERSION").to_owned(),
                    capabilities: DaemonCapabilities {
                        attach_mode: true,
                        isolated_mode: true,
                        hgn_v2: true,
                        loom: true,
                        registered_eval: true,
                        export: true,
                        probe_embedded: false,
                        gpu_lock_enabled: false,
                    },
                }))
            }),
        )
        .route(
            "/v1/containers",
            get(|State(st): State<Arc<Mutex<MockDaemonState>>>, headers: HeaderMap| async move {
                check_daemon_auth(&headers, &st.lock().unwrap().expected_token)?;
                Ok::<_, StatusCode>(Json(json!({
                    "containers": [
                        ContainerInfo {
                            id: "cid-uncached".into(),
                            name: "halogen-uncached".into(),
                            image: "halogen-flash-server:test".into(),
                            status: "running".into(),
                            engine_kind: "hgn".into(),
                            checkpoint_path: "/models/test.hgn".into(),
                            checkpoint_format: CheckpointFormat::Hgn,
                            prompt_cache_mode: "0".into(),
                            cache_dir_set: false,
                            api_port: 18080,
                        },
                        ContainerInfo {
                            id: "cid-cached".into(),
                            name: "halogen-cached".into(),
                            image: "halogen-flash-server:test".into(),
                            status: "running".into(),
                            engine_kind: "hgn".into(),
                            checkpoint_path: "/models/test.hgn".into(),
                            checkpoint_format: CheckpointFormat::Hgn,
                            prompt_cache_mode: "1".into(),
                            cache_dir_set: false,
                            api_port: 18081,
                        }
                    ]
                })))
            }),
        )
        .route(
            "/v1/sessions",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<CreateSessionRequest>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    guard.sessions_created += 1;
                    let container_id = match req {
                        CreateSessionRequest::Attach(a) => a.container_id,
                        CreateSessionRequest::Isolated(_) => "cid-uncached".into(),
                    };
                    let sid = if container_id == "cid-cached" {
                        format!("ds-cached-{}", guard.sessions_created)
                    } else {
                        format!("ds-uncached-{}", guard.sessions_created)
                    };
                    guard.weights = WeightsState::Clean;
                    guard.active_edits.clear();
                    Ok::<_, StatusCode>(Json(guard.session_status(
                        &sid,
                        &container_id,
                        SessionState::Active,
                    )))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}",
            get(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 AxumPath(id): AxumPath<String>| async move {
                    let guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    Ok::<_, StatusCode>(Json(guard.session_status(
                        &id,
                        container_for_session(&id),
                        SessionState::Active,
                    )))
                },
            )
            .delete(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 AxumPath(id): AxumPath<String>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    if guard.fail_delete_500 {
                        return Err(StatusCode::INTERNAL_SERVER_ERROR);
                    }
                    guard.delete_calls += 1;
                    guard.weights = WeightsState::Clean;
                    guard.active_edits.clear();
                    Ok::<_, StatusCode>(Json(guard.session_status(
                        &id,
                        container_for_session(&id),
                        SessionState::Closed,
                    )))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/heartbeat",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 AxumPath(id): AxumPath<String>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    guard.heartbeat_calls += 1;
                    Ok::<_, StatusCode>(Json(HeartbeatResponse {
                        session_id: id,
                        lease_expires_at_ms: 9_999_999_999_999,
                        state: SessionState::Active,
                    }))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/health",
            get(|State(st): State<Arc<Mutex<MockDaemonState>>>, headers: HeaderMap| async move {
                let (hold, entered) = {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    (guard.hold_health.take(), guard.health_entered.take())
                };
                if let (Some(entered), Some(hold)) = (entered, hold) {
                    entered.notify_one();
                    hold.notified().await;
                }
                Ok::<_, StatusCode>(Json(json!({
                    "status": 200,
                    "body": { "status": "ok", "supported": { "tools": true } }
                })))
            }),
        )
        .route(
            "/v1/sessions/{id}/models",
            get(|State(st): State<Arc<Mutex<MockDaemonState>>>, headers: HeaderMap| async move {
                check_daemon_auth(&headers, &st.lock().unwrap().expected_token)?;
                Ok::<_, StatusCode>(Json(json!({
                    "status": 200,
                    "body": { "data": [{ "id": "local-live-model", "supported": { "tools": true } }] }
                })))
            }),
        )
        .route(
            "/v1/sessions/{id}/tensors",
            get(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Query(q): Query<TensorQuery>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    guard.last_query = q.query.clone();
                    Ok::<_, StatusCode>(Json(json!({
                        "total": 1,
                        "offset": q.offset.unwrap_or(0),
                        "limit": q.limit.unwrap_or(64),
                        "tensors": [{
                            "name": "blk.0.attn_q.weight",
                            "shape": [4, 4],
                            "dtype": "F32",
                            "byte_length": 64,
                            "mapped": true,
                            "editable": true
                        }]
                    })))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/read",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<ReadRequest>| async move {
                    check_daemon_auth(&headers, &st.lock().unwrap().expected_token)?;
                    if req.tensor == "__force_401__" {
                        return Err(StatusCode::UNAUTHORIZED);
                    }
                    Ok::<_, StatusCode>(Json(json!({
                        "tensor": req.tensor,
                        "shape": [4, 4],
                        "dtype": "F32",
                        "values": [0.1, 0.2, 0.3, 0.4]
                    })))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/edit",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<EditRequest>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    let edit_id = req
                        .edit_id
                        .clone()
                        .unwrap_or_else(|| format!("edit-{}", guard.edit_requests.len() + 1));
                    let tensor = req.tensor.clone();
                    if req.op == "noise" {
                        let seed = req.params["seed"].as_u64().unwrap_or(0);
                        guard.weights = WeightsState::Noise(seed);
                    } else {
                        guard.active_edits.push((edit_id.clone(), tensor.clone()));
                        guard.weights = WeightsState::Candidate("1.0".into());
                    }
                    guard.edit_requests.push(req);
                    Ok::<_, StatusCode>(Json(EditResponse {
                        edit_id,
                        tensor,
                        bytes_modified: 64,
                        requested_norm: 0.4,
                        stored_norm: 0.4,
                        max_quant_error: 0.0,
                        spill_check_ok: true,
                        patches: vec![PatchRecord {
                            source_file: "model.safetensors".into(),
                            source_offset: 128,
                            bytes_b64: "AQIDBA==".into(),
                        }],
                        release_qualified: false,
                    }))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/snapshot-delta",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<SnapshotDeltaRequest>| async move {
                    check_daemon_auth(&headers, &st.lock().unwrap().expected_token)?;
                    Ok::<_, StatusCode>(Json(json!({
                        "snapshot_id": req.snapshot_id,
                        "tensor_count": 1,
                        "tensors": ["blk.0.attn_q.weight"]
                    })))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/scaled-delta",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<ScaledDeltaRequest>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    guard.weights = WeightsState::Candidate(format!("{:.1}", req.scale));
                    Ok::<_, StatusCode>(Json(json!({
                        "snapshot_id": req.base_snapshot_id,
                        "scale": req.scale,
                        "tensors": ["blk.0.attn_q.weight"]
                    })))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/undo",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<UndoRequest>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    let popped = if let Some(ref target) = req.edit_id {
                        let pos = guard.active_edits.iter().rposition(|(id, _)| id == target);
                        pos.map(|idx| guard.active_edits.remove(idx))
                    } else {
                        guard.active_edits.pop()
                    };
                    guard.undo_requests.push(req);
                    if guard.active_edits.is_empty() {
                        guard.weights = WeightsState::Clean;
                    }
                    let omit_id = guard.omit_undo_edit_id;
                    Ok::<_, StatusCode>(Json(json!({
                        "undone": popped.is_some(),
                        "edit_id": if omit_id { Value::Null } else { json!(popped.map(|(id, _)| id)) },
                        "modified_tensors": guard.active_edits.iter().map(|(_, t)| t.clone()).collect::<Vec<_>>()
                    })))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/restore",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<RestoreRequest>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    guard.restore_calls += 1;
                    let restored = match req.tensor {
                        Some(ref t) => {
                            guard.active_edits.retain(|(_, name)| name != t);
                            vec![t.clone()]
                        }
                        None => {
                            let names: Vec<String> = guard
                                .active_edits
                                .iter()
                                .map(|(_, name)| name.clone())
                                .collect::<BTreeSet<_>>()
                                .into_iter()
                                .collect();
                            guard.active_edits.clear();
                            names
                        }
                    };
                    if guard.active_edits.is_empty() {
                        guard.weights = WeightsState::Clean;
                    }
                    Ok::<_, StatusCode>(Json(RestoreResponse {
                        restored_tensors: restored,
                        bytes_restored: 64,
                    }))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/check-restore",
            post(|State(st): State<Arc<Mutex<MockDaemonState>>>, headers: HeaderMap| async move {
                let guard = st.lock().unwrap();
                check_daemon_auth(&headers, &guard.expected_token)?;
                let modified: Vec<String> = guard
                    .active_edits
                    .iter()
                    .map(|(_, t)| t.clone())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                Ok::<_, StatusCode>(Json(CheckRestoreResponse {
                    weights_clean: modified.is_empty() && matches!(guard.weights, WeightsState::Clean),
                    modified_tensors: modified,
                    unexpected_changes: Vec::new(),
                }))
            }),
        )
        .route(
            "/v1/sessions/{id}/ask",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<AskRequest>| async move {
                    let guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    let prompt = req.messages[0]["content"].as_str().unwrap_or("");
                    let content = if prompt.contains("single word READY") {
                        "READY"
                    } else if prompt.contains("{\"ok\": true}") {
                        "{\"ok\": true}"
                    } else if prompt.starts_with("NEIGHBOR:") {
                        "SAFE_OK"
                    } else {
                        match &guard.weights {
                            WeightsState::Candidate(_) => "PASS_TOKEN",
                            WeightsState::Clean | WeightsState::Noise(_) => "WRONG",
                        }
                    };
                    Ok::<_, StatusCode>(Json(AskResponse {
                        status: 200,
                        content: content.into(),
                        reasoning_content: None,
                        cache_n: 0,
                        finish_reason: Some("stop".into()),
                        raw: json!({ "timings": { "cache_n": 0 } }),
                    }))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/proxy-chat",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(_req): Json<ProxyChatRequest>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    guard.chat_turn += 1;
                    let turn = guard.chat_turn;
                    let body = match turn {
                        1 => json!({
                            "choices": [{
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": null,
                                    "tool_calls": [{
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "live_edit",
                                            "arguments": json!({
                                                "tensor": "blk.0.attn_q.weight",
                                                "op": "add_scalar",
                                                "params": { "value": 0.1 },
                                                "hypothesis": "Raise target logit cleanly.",
                                                "forecast": "Targets pass while neighbors remain unchanged."
                                            }).to_string()
                                        }
                                    }]
                                }
                            }],
                            "usage": { "prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70 }
                        }),
                        2 => json!({
                            "choices": [{
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": null,
                                    "tool_calls": [{
                                        "id": "call-2",
                                        "type": "function",
                                        "function": {
                                            "name": "live_validate",
                                            "arguments": "{}"
                                        }
                                    }]
                                }
                            }],
                            "usage": { "prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90 }
                        }),
                        _ => json!({
                            "choices": [{
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "Validated candidate passed and weights were restored (not release-qualified)."
                                }
                            }],
                            "usage": { "prompt_tokens": 90, "completion_tokens": 20, "total_tokens": 110 }
                        }),
                    };
                    Ok::<_, StatusCode>(Json(json!({
                        "status": 200,
                        "cache_n": 0,
                        "body": body,
                    })))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/export",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<ExportRequest>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    let patches_applied = req.patches.as_ref().map_or(0, Vec::len);
                    let output_path = req.output_path.clone();
                    guard.export_requests.push(req);
                    Ok::<_, StatusCode>(Json(ExportResponse {
                        output_path,
                        checkpoint_format: CheckpointFormat::Hgn,
                        files_written: vec!["model.safetensors".into()],
                        files_linked: Vec::new(),
                        patches_applied,
                        provenance_path: Some("/exports/out/provenance.json".into()),
                        release_qualified: false,
                        qualification_notice: NOT_RELEASE_QUALIFIED.into(),
                    }))
                },
            ),
        )
        .route(
            "/v1/sessions/{id}/export-lora",
            post(
                |State(st): State<Arc<Mutex<MockDaemonState>>>,
                 headers: HeaderMap,
                 Json(req): Json<ExportLoraRequest>| async move {
                    let mut guard = st.lock().unwrap();
                    check_daemon_auth(&headers, &guard.expected_token)?;
                    let patches_applied = req.patches.as_ref().map_or(0, Vec::len);
                    let output_path = req.output_path.clone();
                    let options = req.options.clone();
                    guard.export_lora_requests.push(req);
                    let digest = "a".repeat(64);
                    let report = brewery_worker::weight_source::scratch::lora::Report {
                        schema: brewery_worker::weight_source::scratch::lora::SCHEMA.into(),
                        qualification: NOT_RELEASE_QUALIFIED.into(),
                        base_sha256: digest.clone(),
                        revision_sha256: digest.clone(),
                        options,
                        architecture: Some("llama".into()),
                        peft_dir: Some("peft".into()),
                        gguf_file: Some("adapter.gguf".into()),
                        files: vec![
                            brewery_worker::weight_source::scratch::lora::ArtifactFile {
                                path: "peft/adapter_model.safetensors".into(),
                                bytes: 64,
                                sha256: digest.clone(),
                            },
                            brewery_worker::weight_source::scratch::lora::ArtifactFile {
                                path: "adapter.gguf".into(),
                                bytes: 128,
                                sha256: digest.clone(),
                            },
                        ],
                        tensors: Vec::new(),
                        skipped: Vec::new(),
                        max_rank_used: 1,
                        all_exact: true,
                        worst_relative_frobenius_error: 0.0,
                        worst_max_abs_error: 0.0,
                        total_parameters: 8,
                        manifest_sha256: digest,
                    };
                    Ok::<_, StatusCode>(Json(ExportLoraResponse {
                        output_path,
                        patches_applied,
                        provenance_path: Some("/exports/lora/brewery-live-lora-export.json".into()),
                        report,
                        release_qualified: false,
                        qualification_notice: NOT_RELEASE_QUALIFIED.into(),
                    }))
                },
            ),
        )
        .with_state(state);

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

struct LiveFixture {
    root: tempfile::TempDir,
    addr: SocketAddr,
    child: Child,
}

impl LiveFixture {
    fn launch(daemon_sock: &PathBuf, with_export_operator: bool) -> Self {
        let root = tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let token_path = root.path().join("daemon.token");
        fs::write(&token_path, TEST_TOKEN).unwrap();
        fs::set_permissions(&token_path, fs::Permissions::from_mode(0o600)).unwrap();

        fs::write(
            root.path().join("dispatch.json"),
            json!({
                "hosts": {
                    "alpha": { "local": true }
                }
            })
            .to_string(),
        )
        .unwrap();
        fs::create_dir(root.path().join("dist")).unwrap();
        fs::write(root.path().join("dist/index.html"), "brewery").unwrap();
        let dispatch = root.path().join("dispatch");
        fs::write(&dispatch, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&dispatch, fs::Permissions::from_mode(0o700)).unwrap();

        let log_path = root.path().join("server.log");
        let log = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .unwrap();

        let mut cmd = Command::new(env!("CARGO_BIN_EXE_brewery"));
        cmd.env("BREWERY_LISTEN", "127.0.0.1:0")
            .env("BREWERY_DATA", root.path().join("state"))
            .env("BREWERY_DISPATCH", &dispatch)
            .env("BREWERY_DISPATCH_CONFIG", root.path().join("dispatch.json"))
            .env("BREWERY_WEB_DIST", root.path().join("dist"))
            .env("BREWERY_POLL_MS", "25")
            .env("BREWERY_LIVE_DAEMON_SOCKET", daemon_sock)
            .env("BREWERY_LIVE_DAEMON_TOKEN_PATH", &token_path)
            .stdout(Stdio::from(log));

        if with_export_operator {
            let op_file = root.path().join("export-operator.json");
            fs::write(
                &op_file,
                json!({
                    "operator": "live-exporter",
                    "token": EXPORT_OPERATOR_TOKEN
                })
                .to_string(),
            )
            .unwrap();
            fs::set_permissions(&op_file, fs::Permissions::from_mode(0o600)).unwrap();
            cmd.env("BREWERY_LIVE_EXPORT_OPERATOR_FILE", op_file);
        }

        let mut child = cmd.spawn().unwrap();
        let deadline = Instant::now() + Duration::from_secs(7);
        let addr = loop {
            assert!(
                child.try_wait().unwrap().is_none(),
                "controller exited before binding"
            );
            let text = fs::read_to_string(&log_path).unwrap_or_default();
            if let Some(addr) = text.lines().find_map(|line| {
                line.strip_prefix("brewery listening on http://")?
                    .parse()
                    .ok()
            }) {
                break addr;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for controller"
            );
            sleep(Duration::from_millis(25));
        };
        Self { root, addr, child }
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<Value>,
        extra_headers: &str,
        expected: u16,
    ) -> Value {
        let conn = TcpStream::connect(self.addr).unwrap();
        conn.set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        let mut checked = contract::Checked::new(conn, method, path);
        let payload = body.as_ref().map(Value::to_string).unwrap_or_default();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
            self.addr
        );
        if body.is_some() || method == "POST" {
            req.push_str("Content-Type: application/json\r\n");
            req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
        }
        req.push_str(extra_headers);
        req.push_str("\r\n");
        checked.write_all(req.as_bytes()).unwrap();
        if !payload.is_empty() {
            checked.write_all(payload.as_bytes()).unwrap();
        }
        let mut raw = String::new();
        checked.read_to_string(&mut raw).unwrap();
        let (head, body_str) = raw.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(status, expected, "{method} {path}: {body_str}");
        serde_json::from_str(body_str).unwrap()
    }

    fn mcp(&self, body: Value) -> Value {
        self.request(
            "POST",
            "/mcp",
            Some(body),
            "Accept: application/json, text/event-stream\r\nMCP-Protocol-Version: 2025-06-18\r\n",
            200,
        )
    }

    fn mcp_call(&self, name: &str, args: Value) -> Value {
        self.mcp(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        }))
    }

    fn export_path(&self, name: &str) -> PathBuf {
        self.root.path().join("exports").join(name)
    }
}

impl Drop for LiveFixture {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_lifecycle_self_edit_export_auth_and_scoped_mcp() {
    let mock = Arc::new(Mutex::new(MockDaemonState::new(TEST_TOKEN.into())));
    let (_dir, sock, stop) = spawn_mock_daemon(Arc::clone(&mock)).await;
    let fix = LiveFixture::launch(&sock, true);

    // 1. Discover containers and attach uncached session.
    let containers = fix.request("GET", "/api/live/containers?host=alpha", None, "", 200);
    assert_eq!(containers["containers"].as_array().unwrap().len(), 2);

    let session = fix.request(
        "POST",
        "/api/live/sessions",
        Some(json!({
            "host_id": "alpha",
            "mode": "attach",
            "container_id": "cid-uncached"
        })),
        "",
        201,
    );
    let sid = session["id"].as_str().unwrap().to_owned();
    assert_eq!(session["self_edit_allowed"], true);
    assert_eq!(session["release_qualified"], false);

    let listed = fix.request("GET", "/api/live/sessions", None, "", 200);
    assert_eq!(listed["sessions"].as_array().unwrap().len(), 1);
    assert_eq!(listed["sessions"][0]["id"], sid);

    // 2. Manual lifecycle: tensors -> read -> edit -> ask -> check-restore -> undo -> restore.
    let tensors = fix.request(
        "GET",
        &format!("/api/live/sessions/{sid}/tensors?offset=0&limit=10&query=blk.0"),
        None,
        "",
        200,
    );
    assert_eq!(tensors["tensors"][0]["name"], "blk.0.attn_q.weight");
    assert_eq!(mock.lock().unwrap().last_query.as_deref(), Some("blk.0"));

    let read = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/read"),
        Some(json!({ "tensor": "blk.0.attn_q.weight", "count": 4 })),
        "",
        200,
    );
    assert_eq!(read["tensor"], "blk.0.attn_q.weight");

    let edit = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/edit"),
        Some(json!({
            "tensor": "blk.0.attn_q.weight",
            "op": "add_scalar",
            "params": { "value": 0.1 }
        })),
        "",
        200,
    );
    let edit_id = edit["edit_id"].as_str().unwrap().to_owned();
    assert_eq!(edit["release_qualified"], false);

    let ask = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/ask"),
        Some(json!({ "prompt": "Say hi", "max_tokens": 16 })),
        "",
        200,
    );
    assert_eq!(ask["content"], "PASS_TOKEN");

    let dirty_check = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/check-restore"),
        Some(json!({})),
        "",
        200,
    );
    assert_eq!(dirty_check["weights_clean"], false);

    let undone = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/undo"),
        Some(json!({ "edit_id": edit_id })),
        "",
        200,
    );
    assert_eq!(undone["undone"], true);

    let restored = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/restore"),
        Some(json!({})),
        "",
        200,
    );
    assert!(restored["restored_tensors"].is_array());

    let detail = fix.request("GET", &format!("/api/live/sessions/{sid}"), None, "", 200);
    assert_eq!(detail["session"]["id"], sid);
    assert!(detail["edits"].as_array().unwrap().len() >= 2);

    // 3. Cached session rejects self-edit preflight synchronously with 409.
    let cached_session = fix.request(
        "POST",
        "/api/live/sessions",
        Some(json!({
            "host_id": "alpha",
            "mode": "attach",
            "container_id": "cid-cached"
        })),
        "",
        201,
    );
    let cached_sid = cached_session["id"].as_str().unwrap().to_owned();
    assert_eq!(cached_session["self_edit_allowed"], false);

    let held_out_secret = "SEALED_HELDOUT_PROMPT_NEVER_EXPOSE_991";
    let self_edit_body = json!({
        "goal": "Flip target prompts without hurting neighbors.",
        "battery": {
            "kind": "custom",
            "target_cases": [
                {
                    "id": "t1",
                    "prompt": "TARGET: 1",
                    "max_tokens": 16,
                    "matcher": { "kind": "exact", "value": "PASS_TOKEN" }
                },
                {
                    "id": "t2",
                    "prompt": "TARGET: 2",
                    "max_tokens": 16,
                    "matcher": { "kind": "exact", "value": "PASS_TOKEN" }
                }
            ],
            "neighbor_cases": [
                {
                    "id": "n1",
                    "prompt": "NEIGHBOR: 1",
                    "max_tokens": 16,
                    "matcher": { "kind": "contains_all", "values": ["SAFE_OK"] }
                }
            ],
            "held_out_cases": [
                {
                    "id": "h1",
                    "prompt": held_out_secret,
                    "max_tokens": 16,
                    "matcher": { "kind": "exact", "value": "PASS_TOKEN" }
                }
            ]
        },
        "validation": {
            "random_controls": 9,
            "alpha_ctrl": 0.10,
            "require_mcnemar": false,
            "seed": 42
        },
        "max_steps": 6,
        "max_edits": 3,
        "timeout_seconds": 60
    });

    fix.request(
        "POST",
        &format!("/api/live/sessions/{cached_sid}/self-edit"),
        Some(self_edit_body.clone()),
        "",
        409,
    );

    // 4. Uncached self-edit run: hold /health preflight to verify atomic reservation blocks
    //    both overlapping self-edit and overlapping delete with 409, then poll to completion.
    let health_entered = Arc::new(Notify::new());
    let hold_health = Arc::new(Notify::new());
    {
        let mut guard = mock.lock().unwrap();
        guard.health_entered = Some(Arc::clone(&health_entered));
        guard.hold_health = Some(Arc::clone(&hold_health));
    }
    let restores_before = mock.lock().unwrap().restore_calls;
    let addr = fix.addr;
    let sid_bg = sid.clone();
    let body_bg = self_edit_body.clone();
    let starter = tokio::task::spawn_blocking(move || {
        let mut conn = TcpStream::connect(addr).unwrap();
        conn.set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        let payload = body_bg.to_string();
        let req = format!(
            "POST /api/live/sessions/{sid_bg}/self-edit HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        conn.write_all(req.as_bytes()).unwrap();
        let mut raw = String::new();
        conn.read_to_string(&mut raw).unwrap();
        raw
    });
    health_entered.notified().await;
    // Overlapping start_self_edit and delete_session MUST both get 409 while preflight awaits.
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/self-edit"),
        Some(self_edit_body.clone()),
        "",
        409,
    );
    fix.request(
        "DELETE",
        &format!("/api/live/sessions/{sid}"),
        None,
        "",
        409,
    );
    hold_health.notify_one();

    let raw_started = starter.await.unwrap();
    let (head, body_str) = raw_started.split_once("\r\n\r\n").unwrap();
    assert!(head.contains(" 202 "), "{raw_started}");
    let started: Value = serde_json::from_str(body_str).unwrap();
    let run_id = started["id"].as_str().unwrap().to_owned();
    assert_eq!(started["status"], "running");

    let deadline = Instant::now() + Duration::from_secs(15);
    let run = loop {
        let current = fix.request(
            "GET",
            &format!("/api/live/self-edit/{run_id}"),
            None,
            "",
            200,
        );
        if current["status"] != "running" {
            break current;
        }
        assert!(Instant::now() < deadline, "self-edit run did not finish");
        sleep(Duration::from_millis(50));
    };
    assert_eq!(run["status"], "succeeded", "{run}");
    assert_eq!(run["release_qualified"], false);
    assert_eq!(run["qualification_notice"], NOT_RELEASE_QUALIFIED);
    assert_eq!(run["summary"]["registered_eval"]["verdict"], "passed");
    assert!(!run.to_string().contains(held_out_secret));
    assert!(mock.lock().unwrap().restore_calls > restores_before);
    assert!(matches!(mock.lock().unwrap().weights, WeightsState::Clean));

    // Cancelling a terminal run returns 200 cleanly.
    let cancelled = fix.request(
        "POST",
        &format!("/api/live/self-edit/{run_id}/cancel"),
        Some(json!({})),
        "",
        200,
    );
    assert_eq!(cancelled["id"], run_id);

    // 5. Export auth: 401 missing token, 403 wrong token, 200 valid token.
    let export_body = json!({
        "output_path": fix.export_path("winner"),
        "run_id": run_id,
        "label": "winning-candidate"
    });
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/export"),
        Some(export_body.clone()),
        "",
        401,
    );
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/export"),
        Some(export_body.clone()),
        "Authorization: Bearer 0000000000000000000000000000000000000000000000000000000000000000\r\n",
        403,
    );
    let exported = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/export"),
        Some(export_body),
        &format!("Authorization: Bearer {EXPORT_OPERATOR_TOKEN}\r\n"),
        200,
    );
    assert_eq!(exported["release_qualified"], false);
    assert_eq!(exported["qualification_notice"], NOT_RELEASE_QUALIFIED);
    assert_eq!(exported["patches_applied"], 1);
    assert_eq!(mock.lock().unwrap().export_requests.len(), 1);

    // 5b. Live LoRA export auth, persistence into /api/lora-exports, and Library registration.
    let lora_export_body = json!({
        "output_path": fix.export_path("winner-lora"),
        "run_id": run_id,
        "label": "winning-lora",
        "format": "both",
        "max_rank": 16,
        "dtype": "f32"
    });
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/export-lora"),
        Some(lora_export_body.clone()),
        "",
        401,
    );
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/export-lora"),
        Some(lora_export_body.clone()),
        "Authorization: Bearer 0000000000000000000000000000000000000000000000000000000000000000\r\n",
        403,
    );
    let exported_lora = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/export-lora"),
        Some(lora_export_body),
        &format!("Authorization: Bearer {EXPORT_OPERATOR_TOKEN}\r\n"),
        200,
    );
    assert_eq!(exported_lora["release_qualified"], false);
    assert_eq!(exported_lora["qualification_notice"], NOT_RELEASE_QUALIFIED);
    assert_eq!(exported_lora["patches_applied"], 1);
    assert_eq!(exported_lora["lora_export"]["source_kind"], "live_session");
    assert_eq!(exported_lora["lora_export"]["live_session_id"], sid);
    assert_eq!(exported_lora["lora_export"]["live_run_id"], run_id);
    assert_eq!(mock.lock().unwrap().export_lora_requests.len(), 1);
    let lora_id = exported_lora["lora_export"]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let lora_list = fix.request("GET", "/api/lora-exports", None, "", 200);
    assert_eq!(lora_list["lora_exports"][0]["id"], lora_id);
    let registered = fix.request(
        "POST",
        &format!("/api/admin/lora-exports/{lora_id}/register"),
        Some(json!({
            "manifest_sha256": exported_lora["report"]["manifest_sha256"],
            "name": "Live Winning LoRA"
        })),
        "",
        200,
    );
    assert_eq!(registered["models"].as_array().unwrap().len(), 2);

    // 6. Scoped /mcp tool surface: exact 9 live_* tools, no create/delete/export/self-edit.
    let list_reply = fix.mcp(json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }));
    let live_tools: Vec<String> = list_reply["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .filter(|name| name.starts_with("live_"))
        .map(str::to_owned)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(live_tools, EXPECTED_LIVE_MCP_TOOLS);

    let mcp_status = fix.mcp_call("live_status", json!({ "id": sid }));
    assert_eq!(mcp_status["result"]["isError"], false, "{mcp_status}");
    assert_eq!(
        mcp_status["result"]["structuredContent"]["session"]["id"],
        sid
    );

    let mcp_read = fix.mcp_call(
        "live_read",
        json!({ "id": sid, "tensor": "blk.0.attn_q.weight", "count": 4 }),
    );
    assert_eq!(mcp_read["result"]["isError"], false, "{mcp_read}");
    assert_eq!(
        mcp_read["result"]["structuredContent"]["tensor"],
        "blk.0.attn_q.weight"
    );

    let mcp_tensors = fix.mcp_call(
        "live_tensors",
        json!({ "id": sid, "offset": 0, "limit": 10, "query": "blk.0" }),
    );
    assert_eq!(mcp_tensors["result"]["isError"], false, "{mcp_tensors}");

    // 6b. HTTP validate route + empty undone_edit_id fallback + backend 401 -> 502 mapping.
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/read"),
        Some(json!({ "tensor": "__force_401__" })),
        "",
        502,
    );
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/edit"),
        Some(json!({
            "tensor": "blk.0.attn_q.weight",
            "op": "add_scalar",
            "params": { "value": 0.1 }
        })),
        "",
        200,
    );
    let validated = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/validate"),
        Some(json!({
            "battery": self_edit_body["battery"],
            "validation": self_edit_body["validation"]
        })),
        "",
        200,
    );
    assert_eq!(validated["verdict"], "passed");
    assert_eq!(validated["restored_clean"], true);
    assert_eq!(validated["release_qualified"], false);

    // Apply another edit, undo with daemon returning null edit_id, verify validate sees no active edits.
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/restore"),
        Some(json!({})),
        "",
        200,
    );
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/edit"),
        Some(json!({
            "tensor": "blk.0.attn_q.weight",
            "op": "add_scalar",
            "params": { "value": 0.1 }
        })),
        "",
        200,
    );
    mock.lock().unwrap().omit_undo_edit_id = true;
    let null_undo = fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/undo"),
        Some(json!({})),
        "",
        200,
    );
    mock.lock().unwrap().omit_undo_edit_id = false;
    assert_eq!(null_undo["undone"], true);
    assert!(null_undo["edit_id"].is_null());
    fix.request(
        "POST",
        &format!("/api/live/sessions/{sid}/validate"),
        Some(json!({
            "battery": self_edit_body["battery"],
            "validation": self_edit_body["validation"]
        })),
        "",
        400,
    );

    // Transient delete failure returns 502 and leaves session active without stopping heartbeat.
    mock.lock().unwrap().fail_delete_500 = true;
    fix.request(
        "DELETE",
        &format!("/api/live/sessions/{sid}"),
        None,
        "",
        502,
    );
    mock.lock().unwrap().fail_delete_500 = false;
    let still_active = fix.request("GET", &format!("/api/live/sessions/{sid}"), None, "", 200);
    assert_eq!(still_active["session"]["status"], "ready");

    // 7. Delete sessions.
    let deleted = fix.request(
        "DELETE",
        &format!("/api/live/sessions/{sid}"),
        None,
        "",
        200,
    );
    assert_eq!(deleted["status"], "closed");
    fix.request(
        "DELETE",
        &format!("/api/live/sessions/{cached_sid}"),
        None,
        "",
        200,
    );
    assert_eq!(mock.lock().unwrap().delete_calls, 2);

    let _ = stop.send(());
}
