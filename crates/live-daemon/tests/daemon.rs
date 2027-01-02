use anyhow::{Result, anyhow};
use axum::{
    body::Body,
    http::{Request, StatusCode, header},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use brewery_live_daemon::{
    DaemonConfig, DaemonState,
    docker::{
        BoxFuture, DockerRuntime, GpuLockHandle, HttpRawResponse, ProbeCallError, ProbeTransport,
        build_isolated_create_args, build_sidecar_args, parse_inspect_json,
    },
    export::export_checkpoint,
    protocol::{
        AttachRequest, CheckRestoreResponse, CheckpointFormat, ContainerInfo, CreateSessionRequest,
        EditRequest, EditResponse, ExportRequest, HandshakeResponse, LaunchIsolatedRequest,
        PROTOCOL_VERSION, PatchRecord, RegisteredEvalRequest, RegisteredEvalSummary, SessionState,
        SessionStatus,
    },
    router,
};
use brewery_worker::scratch_eval::registered::{Classifier, Partition};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tower::ServiceExt;

const TEST_TOKEN: &str = "0123456789abcdef0123456789abcdef";
const TEST_IMAGE_ID: &str =
    "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const TEST_PROBE_IMAGE_ID: &str =
    "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

struct FakeGpuLock {
    released: Arc<AtomicBool>,
}

impl GpuLockHandle for FakeGpuLock {}

impl Drop for FakeGpuLock {
    fn drop(&mut self) {
        self.released.store(true, Ordering::SeqCst);
    }
}

type RelayHandler = Box<dyn Fn(&Value) -> Result<Value, ProbeCallError> + Send>;

#[derive(Default)]
struct FakeProbeState {
    calls: Vec<(String, Value)>,
    restore_calls: usize,
    modified: Vec<String>,
    engine_pid: u32,
    engine_start_ticks: u64,
    relay_handler: Option<RelayHandler>,
    edit_fail: Option<ProbeCallError>,
    scaled_fail: Option<ProbeCallError>,
    map_zero_once: bool,
}

struct FakeProbe {
    state: Arc<Mutex<FakeProbeState>>,
}

impl FakeProbe {
    fn new(pid: u32, start_ticks: u64) -> (Self, Arc<Mutex<FakeProbeState>>) {
        let state = Arc::new(Mutex::new(FakeProbeState {
            engine_pid: pid,
            engine_start_ticks: start_ticks,
            ..Default::default()
        }));
        (
            Self {
                state: Arc::clone(&state),
            },
            state,
        )
    }
}

impl ProbeTransport for FakeProbe {
    fn call(&self, op: &str, params: Value) -> BoxFuture<'_, Result<Value, ProbeCallError>> {
        let op = op.to_owned();
        let state = Arc::clone(&self.state);
        Box::pin(async move {
            let mut st = state.lock().unwrap();
            st.calls.push((op.clone(), params.clone()));
            match op.as_str() {
                "ping" => Ok(json!({"status": "ok", "protocol_version": 1})),
                "discover" => Ok(json!({
                    "pid": st.engine_pid,
                    "start_ticks": st.engine_start_ticks,
                    "exe": "/usr/local/bin/flash_serve",
                    "cmdline": ["/usr/local/bin/flash_serve"],
                    "engine_kind": "flash_serve",
                })),
                "map" => {
                    let mapped_tensors = if st.map_zero_once {
                        st.map_zero_once = false;
                        0
                    } else {
                        3
                    };
                    Ok(json!({
                        "total_tensors": 4,
                        "mapped_tensors": mapped_tensors,
                        "editable_tensors": 2,
                        "readonly_tensors": 2,
                        "checkpoint_format": params["checkpoint_format"],
                        "pid": st.engine_pid,
                        "start_ticks": st.engine_start_ticks,
                    }))
                }
                "list_tensors" => Ok(json!({
                    "total": 1,
                    "offset": 0,
                    "limit": 128,
                    "tensors": [{"name": "layer0.weight", "dtype": "BF16", "shape": [2, 2], "byte_length": 8, "mapped": true, "editable": true, "modified": false, "reason": null, "source_file": "model.hgn", "source_offset": 264}],
                })),
                "read" => Ok(json!({
                    "tensor": params["tensor"],
                    "dtype": "BF16",
                    "shape": [2, 2],
                    "row": 0,
                    "col": 0,
                    "count": 4,
                    "memory_values": [1.0, 2.0, 3.0, 4.0],
                    "disk_values": [1.0, 2.0, 3.0, 4.0],
                    "min": 1.0,
                    "max": 4.0,
                    "mean": 2.5,
                    "l2_norm": 5.477,
                })),
                "edit" => {
                    if let Some(err) = st.edit_fail.take() {
                        return Err(err);
                    }
                    let tensor = params["tensor"].as_str().unwrap().to_owned();
                    if !st.modified.contains(&tensor) {
                        st.modified.push(tensor.clone());
                    }
                    Ok(json!({
                        "edit_id": params["edit_id"],
                        "tensor": tensor,
                        "bytes_modified": 4,
                        "requested_norm": 0.5,
                        "stored_norm": 0.5,
                        "max_quant_error": 0.0,
                        "spill_check_ok": true,
                        "patches": [{
                            "source_file": "model.hgn",
                            "source_offset": 320,
                            "bytes_b64": B64.encode([0x01u8, 0x02, 0x03, 0x04]),
                        }],
                    }))
                }
                "snapshot_net_delta" => Ok(json!({
                    "snapshot_id": params["snapshot_id"],
                    "tensor_count": st.modified.len(),
                    "tensors": st.modified.clone(),
                })),
                "apply_scaled_net_delta" => {
                    if let Some(err) = st.scaled_fail.take() {
                        return Err(err);
                    }
                    Ok(json!({
                        "snapshot_id": params.get("base_snapshot_id").cloned().unwrap_or(json!("snap-1")),
                        "scale": params["scale"],
                        "tensors": [{"tensor": "layer0.weight"}],
                        "bytes_modified": 4,
                        "spill_check_ok": true,
                    }))
                }
                "undo" => {
                    st.modified.pop();
                    Ok(json!({
                        "edit_id": params.get("edit_id").cloned().unwrap_or(json!("e1")),
                        "tensor": "layer0.weight",
                        "bytes_restored": 4,
                    }))
                }
                "restore" => {
                    st.restore_calls += 1;
                    let restored = std::mem::take(&mut st.modified);
                    Ok(json!({
                        "restored_tensors": restored,
                        "bytes_restored": 4,
                    }))
                }
                "check_restore" => Ok(json!({
                    "weights_clean": st.modified.is_empty(),
                    "modified_tensors": st.modified.clone(),
                    "unexpected_changes": [],
                })),
                "http_relay" => {
                    if let Some(handler) = st.relay_handler.as_ref() {
                        handler(&params)
                    } else if params["path"] == "/slots" {
                        let body = json!([{"id": 0, "is_processing": false}]);
                        Ok(json!({
                            "status": 200,
                            "headers": {"content-type": "application/json"},
                            "body_b64": B64.encode(serde_json::to_vec(&body).unwrap()),
                        }))
                    } else {
                        let body = json!({
                            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                            "timings": {"cache_n": 0},
                        });
                        Ok(json!({
                            "status": 200,
                            "headers": {"content-type": "application/json"},
                            "body_b64": B64.encode(serde_json::to_vec(&body).unwrap()),
                        }))
                    }
                }
                other => Err(ProbeCallError {
                    code: "unknown_op".into(),
                    message: format!("unexpected op {other}"),
                }),
            }
        })
    }

    fn close(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

#[derive(Default)]
struct FakeDocker {
    containers: Mutex<Vec<ContainerInfo>>,
    probe: Mutex<Option<Arc<dyn ProbeTransport>>>,
    removed: Arc<Mutex<Vec<String>>>,
    gpu_lock_fail: Option<String>,
    ram_fail: Option<String>,
    gpu_lock_released: Arc<AtomicBool>,
    gpu_lock_acquires: Arc<AtomicUsize>,
    slots_processing: Arc<AtomicBool>,
    chat_cache_n: Arc<AtomicUsize>,
    omit_cache_metrics: Arc<AtomicBool>,
    chat_reply_text: Mutex<Option<String>>,
    chat_replies: Mutex<Vec<String>>,
    received_prompts: Arc<Mutex<Vec<String>>>,
    last_attach_target: Arc<Mutex<Option<ContainerInfo>>>,
    last_isolated_req: Arc<Mutex<Option<LaunchIsolatedRequest>>>,
    attach_delay_ms: u64,
    remove_delay_ms: u64,
    remove_finished: Arc<AtomicBool>,
    gate_slots_once: Arc<AtomicBool>,
    slots_entered: Arc<tokio::sync::Notify>,
    slots_release: Arc<tokio::sync::Notify>,
}

impl FakeDocker {
    fn with_container(container: ContainerInfo, probe: Arc<dyn ProbeTransport>) -> Self {
        Self {
            containers: Mutex::new(vec![container]),
            probe: Mutex::new(Some(probe)),
            ..Default::default()
        }
    }
}

impl DockerRuntime for FakeDocker {
    fn list_halogen_containers(&self, _prefix: &str) -> BoxFuture<'_, Result<Vec<ContainerInfo>>> {
        let out = self.containers.lock().unwrap().clone();
        Box::pin(async move { Ok(out) })
    }

    fn inspect_container(&self, id: &str, _prefix: &str) -> BoxFuture<'_, Result<ContainerInfo>> {
        let id = id.to_owned();
        let found = self
            .containers
            .lock()
            .unwrap()
            .iter()
            .find(|c| c.id == id || c.name == id)
            .cloned();
        Box::pin(async move { found.ok_or_else(|| anyhow!("container not found: {id}")) })
    }

    fn start_attach_probe(
        &self,
        target: &ContainerInfo,
        _probe_image: &str,
    ) -> BoxFuture<'_, Result<Arc<dyn ProbeTransport>>> {
        *self.last_attach_target.lock().unwrap() = Some(target.clone());
        let probe = self.probe.lock().unwrap().clone();
        let delay = self.attach_delay_ms;
        Box::pin(async move {
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            probe.ok_or_else(|| anyhow!("no fake probe configured"))
        })
    }

    fn create_and_start_isolated(
        &self,
        req: &LaunchIsolatedRequest,
        _image_id: &str,
    ) -> BoxFuture<'_, Result<(ContainerInfo, Arc<dyn ProbeTransport>)>> {
        *self.last_isolated_req.lock().unwrap() = Some(req.clone());
        let info = ContainerInfo {
            id: "isolated-cid-1".into(),
            name: "brewery-live-iso-1".into(),
            image: TEST_IMAGE_ID.into(),
            status: "running".into(),
            engine_kind: match req.checkpoint_format {
                CheckpointFormat::Hgn => "flash_serve".into(),
                CheckpointFormat::Loom => "flash_serve-loom".into(),
            },
            checkpoint_path: req.checkpoint_path.clone(),
            checkpoint_format: req.checkpoint_format,
            prompt_cache_mode: "0".into(),
            cache_dir_set: false,
            api_port: 28731,
        };
        let probe = self.probe.lock().unwrap().clone();
        Box::pin(async move {
            let probe = probe.ok_or_else(|| anyhow!("no fake probe configured"))?;
            Ok((info, probe))
        })
    }

    fn remove_container(&self, container_id: &str) -> BoxFuture<'_, Result<()>> {
        self.removed.lock().unwrap().push(container_id.to_owned());
        let delay = self.remove_delay_ms;
        let finished = Arc::clone(&self.remove_finished);
        Box::pin(async move {
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            finished.store(true, Ordering::SeqCst);
            Ok(())
        })
    }

    fn acquire_gpu_lock(&self, _purpose: &str) -> BoxFuture<'_, Result<Box<dyn GpuLockHandle>>> {
        if let Some(msg) = &self.gpu_lock_fail {
            let msg = msg.clone();
            return Box::pin(async move { Err(anyhow!(msg)) });
        }
        self.gpu_lock_acquires.fetch_add(1, Ordering::SeqCst);
        let released = Arc::clone(&self.gpu_lock_released);
        Box::pin(async move { Ok(Box::new(FakeGpuLock { released }) as Box<dyn GpuLockHandle>) })
    }

    fn check_ram_headroom(&self, _checkpoint_path: &Path) -> BoxFuture<'_, Result<u64>> {
        if let Some(msg) = &self.ram_fail {
            let msg = msg.clone();
            return Box::pin(async move { Err(anyhow!(msg)) });
        }
        Box::pin(async { Ok(64 * 1024 * 1024 * 1024) })
    }

    fn direct_http(
        &self,
        _port: u16,
        _method: &str,
        path: &str,
        _headers: &[(String, String)],
        body: &[u8],
        _timeout: Duration,
    ) -> BoxFuture<'_, Result<HttpRawResponse>> {
        let path = path.to_owned();
        let processing = self.slots_processing.load(Ordering::SeqCst);
        let cache_n = self.chat_cache_n.load(Ordering::SeqCst);
        let omit_metrics = self.omit_cache_metrics.load(Ordering::SeqCst);
        let body_str = String::from_utf8_lossy(body).into_owned();
        let reply_text = {
            let mut q = self.chat_replies.lock().unwrap();
            if !q.is_empty() {
                q.remove(0)
            } else {
                self.chat_reply_text
                    .lock()
                    .unwrap()
                    .clone()
                    .unwrap_or_else(|| "clean reply".into())
            }
        };
        if path == "/v1/chat/completions" {
            self.received_prompts.lock().unwrap().push(body_str);
        }
        let should_gate = path == "/slots" && self.gate_slots_once.swap(false, Ordering::SeqCst);
        let slots_entered = Arc::clone(&self.slots_entered);
        let slots_release = Arc::clone(&self.slots_release);
        Box::pin(async move {
            if should_gate {
                slots_entered.notify_waiters();
                slots_release.notified().await;
            }
            let resp = match path.as_str() {
                "/slots" => json!([{"id": 0, "is_processing": processing}]),
                "/health" => json!({"status": "ok"}),
                "/v1/models" => json!({"data": [{"id": "mock"}]}),
                "/v1/chat/completions" if omit_metrics => json!({
                    "choices": [{"message": {"role": "assistant", "content": reply_text, "reasoning_content": "thought"}, "finish_reason": "stop"}],
                }),
                "/v1/chat/completions" => json!({
                    "choices": [{"message": {"role": "assistant", "content": reply_text, "reasoning_content": "thought"}, "finish_reason": "stop"}],
                    "timings": {"cache_n": cache_n},
                }),
                _ => json!({"error": "not found"}),
            };
            Ok(HttpRawResponse {
                status: 200,
                headers: BTreeMap::from([("content-type".into(), "application/json".into())]),
                body: serde_json::to_vec(&resp).unwrap(),
            })
        })
    }
}

fn test_config(root: &Path, eval_cache: Option<PathBuf>) -> DaemonConfig {
    DaemonConfig {
        token: TEST_TOKEN.into(),
        halogen_image_id: Some(TEST_IMAGE_ID.into()),
        probe_image_id: Some(TEST_PROBE_IMAGE_ID.into()),
        allowed_container_prefix: String::new(),
        approved_checkpoint_roots: vec![root.to_path_buf()],
        approved_export_root: root.join("exports"),
        registered_eval_cache: eval_cache,
        resource_queue_bin: None,
        isolated_enabled: true,
        default_lease_ttl: Duration::from_secs(60),
        default_drain_timeout: Duration::from_millis(200),
    }
}

fn sample_container(cache_mode: &str, cache_dir_set: bool, cp_path: &Path) -> ContainerInfo {
    ContainerInfo {
        id: "cid-1".into(),
        name: "halogen-test".into(),
        image: TEST_IMAGE_ID.into(),
        status: "running".into(),
        engine_kind: "flash_serve".into(),
        checkpoint_path: cp_path.display().to_string(),
        checkpoint_format: CheckpointFormat::Hgn,
        prompt_cache_mode: cache_mode.into(),
        cache_dir_set,
        api_port: 28731,
    }
}

async fn send_json(
    app: &axum::Router,
    method: &str,
    uri: &str,
    token: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = token {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req_body = if let Some(val) = body {
        builder = builder.header(header::CONTENT_TYPE, "application/json");
        Body::from(serde_json::to_vec(&val).unwrap())
    } else {
        Body::empty()
    };
    let resp = app
        .clone()
        .oneshot(builder.body(req_body).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

fn xor32(bytes: &[u8]) -> u32 {
    let mut acc = 0u32;
    let mut chunks = bytes.chunks_exact(4);
    for c in &mut chunks {
        acc ^= u32::from_le_bytes(c.try_into().unwrap());
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        acc ^= u32::from_le_bytes(tail);
    }
    acc
}

fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn write_synthetic_hgn_v2(path: &Path) -> (usize, Vec<u8>) {
    let payload: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let header_size = 104usize;
    let entry_size = 160usize;
    let table_end = header_size + entry_size;
    let data_base = align64(table_end);
    let data_end = data_base + payload.len();
    let mut buf = vec![0u8; data_end];
    buf[0..4].copy_from_slice(b"HGN1");
    buf[4..8].copy_from_slice(&2u32.to_le_bytes());
    buf[8..16].copy_from_slice(&1u64.to_le_bytes());
    buf[16..24].copy_from_slice(&(header_size as u64).to_le_bytes());
    buf[24..32].copy_from_slice(&(data_base as u64).to_le_bytes());
    buf[32..40].copy_from_slice(&(data_end as u64).to_le_bytes());
    let ident = b"synthetic-hgn-test";
    buf[40..40 + ident.len()].copy_from_slice(ident);

    let name = b"layer0.weight";
    buf[header_size..header_size + name.len()].copy_from_slice(name);
    buf[header_size + 96..header_size + 100].copy_from_slice(&1u32.to_le_bytes()); // F32
    buf[header_size + 100..header_size + 104].copy_from_slice(&2u32.to_le_bytes()); // rank 2
    buf[header_size + 104..header_size + 112].copy_from_slice(&2i64.to_le_bytes());
    buf[header_size + 112..header_size + 120].copy_from_slice(&2i64.to_le_bytes());
    buf[header_size + 136..header_size + 144].copy_from_slice(&(data_base as u64).to_le_bytes());
    buf[header_size + 144..header_size + 152]
        .copy_from_slice(&(payload.len() as u64).to_le_bytes());
    buf[header_size + 152..header_size + 156].copy_from_slice(&xor32(&payload).to_le_bytes());
    buf[header_size + 156..header_size + 160].copy_from_slice(&0u32.to_le_bytes());
    buf[data_base..data_end].copy_from_slice(&payload);
    fs::write(path, &buf).unwrap();
    (data_base, buf)
}

fn write_safetensors(path: &Path, tensor_name: &str, data: &[u8]) -> usize {
    let header = json!({
        tensor_name: {
            "dtype": "F32",
            "shape": [data.len() / 4],
            "data_offsets": [0, data.len()],
        }
    });
    let hdr_bytes = serde_json::to_vec(&header).unwrap();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(data);
    fs::write(path, &out).unwrap();
    8 + hdr_bytes.len()
}

#[tokio::test]
async fn handshake_and_auth() {
    let dir = tempfile::tempdir().unwrap();
    let docker = Arc::new(FakeDocker::default());
    let state = DaemonState::new(test_config(dir.path(), None), docker);
    let app = router(state);

    let (status, _) = send_json(&app, "GET", "/v1/handshake", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _) = send_json(&app, "GET", "/v1/handshake", Some("wrong-token"), None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, body) = send_json(&app, "GET", "/v1/handshake", Some(TEST_TOKEN), None).await;
    assert_eq!(status, StatusCode::OK);
    let hs: HandshakeResponse = serde_json::from_value(body).unwrap();
    assert_eq!(hs.protocol_version, PROTOCOL_VERSION);
    assert_eq!(hs.workspace_version, env!("CARGO_PKG_VERSION"));
    assert!(hs.capabilities.attach_mode);
    assert!(hs.capabilities.isolated_mode);
    assert!(hs.capabilities.hgn_v2);
    assert!(hs.capabilities.loom);
    assert!(hs.capabilities.registered_eval);
    assert!(hs.capabilities.export);
    assert!(hs.capabilities.gpu_lock_enabled);
}

#[tokio::test]
async fn attach_cache_policy_blocks_self_edit_when_cache_enabled() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);

    // Case 1: HALOGEN_PROMPT_CACHE=2 blocks self-edit / validate / registered-eval.
    let (probe, _probe_state) = FakeProbe::new(42, 999);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("2", false, &cp),
        Arc::new(probe),
    ));
    docker.chat_cache_n.store(7, Ordering::SeqCst);
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state);

    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(
            serde_json::to_value(CreateSessionRequest::Attach(AttachRequest {
                container_id: "cid-1".into(),
                lease_ttl_secs: Some(60),
                drain_timeout_secs: None,
                probe_image_id: Some(TEST_PROBE_IMAGE_ID.into()),
                checkpoint_override: None,
                api_port_override: None,
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "attach failed: {body}");
    let session: SessionStatus = serde_json::from_value(body).unwrap();
    assert!(!session.self_edit_allowed);
    assert!(session.cache_blocking_reason.is_some());

    // Blocked self_edit proxy-chat call.
    let (status, err) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{}/proxy-chat", session.session_id),
        Some(TEST_TOKEN),
        Some(json!({
            "purpose": "self_edit",
            "payload": {"messages": [{"role": "user", "content": "hi"}]},
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "expected block: {err}");

    // Blocked validate proxy-chat call.
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{}/proxy-chat", session.session_id),
        Some(TEST_TOKEN),
        Some(json!({
            "purpose": "validate",
            "payload": {"messages": [{"role": "user", "content": "hi"}]},
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Graded ask rejects replies where timings.cache_n > 0.
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{}/ask", session.session_id),
        Some(TEST_TOKEN),
        Some(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "require_uncached": true,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Detach before testing clean cache container.
    let (status, _) = send_json(
        &app,
        "DELETE",
        &format!("/v1/sessions/{}", session.session_id),
        Some(TEST_TOKEN),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Case 2: HALOGEN_PROMPT_CACHE=0 and empty HALOGEN_CACHE_DIR allows self-edit.
    let (probe2, _) = FakeProbe::new(43, 1000);
    let docker2 = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &cp),
        Arc::new(probe2),
    ));
    let state2 = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker2) as _);
    let app2 = router(state2);
    let (status, body) = send_json(
        &app2,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(
            serde_json::to_value(CreateSessionRequest::Attach(AttachRequest {
                container_id: "cid-1".into(),
                lease_ttl_secs: Some(60),
                drain_timeout_secs: None,
                probe_image_id: Some(TEST_PROBE_IMAGE_ID.into()),
                checkpoint_override: None,
                api_port_override: None,
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let session2: SessionStatus = serde_json::from_value(body).unwrap();
    assert!(session2.self_edit_allowed);
    assert!(session2.cache_blocking_reason.is_none());

    // Busy /slots blocks writes in attach mode.
    docker2.slots_processing.store(true, Ordering::SeqCst);
    let (status, _) = send_json(
        &app2,
        "POST",
        &format!("/v1/sessions/{}/edit", session2.session_id),
        Some(TEST_TOKEN),
        Some(
            serde_json::to_value(EditRequest {
                edit_id: Some("e1".into()),
                tensor: "layer0.weight".into(),
                op: "scale".into(),
                params: json!({"factor": 1.01}),
                max_edit_bytes: Some(1024),
                drain_timeout_secs: Some(1),
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Idle /slots allows write and acquires GPU lock.
    docker2.slots_processing.store(false, Ordering::SeqCst);
    let (status, edit_body) = send_json(
        &app2,
        "POST",
        &format!("/v1/sessions/{}/edit", session2.session_id),
        Some(TEST_TOKEN),
        Some(json!({
            "edit_id": "e1",
            "tensor": "layer0.weight",
            "op": "scale",
            "params": {"factor": 1.01},
            "max_edit_bytes": 1024,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "edit failed: {edit_body}");
    let edit_resp: EditResponse = serde_json::from_value(edit_body).unwrap();
    assert!(edit_resp.spill_check_ok);
    assert!(!edit_resp.release_qualified);
    assert!(docker2.gpu_lock_acquires.load(Ordering::SeqCst) >= 1);

    let (status, chk) = send_json(
        &app2,
        "POST",
        &format!("/v1/sessions/{}/check-restore", session2.session_id),
        Some(TEST_TOKEN),
        Some(json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let chk: CheckRestoreResponse = serde_json::from_value(chk).unwrap();
    assert!(!chk.weights_clean);
}

#[tokio::test]
async fn isolated_launch_contract_and_conflict_refusal() {
    // 1. Verify exact HGN v2 and Loom Docker command construction.
    let hgn_args = build_isolated_create_args(
        &LaunchIsolatedRequest {
            checkpoint_path: "/models/test.hgn".into(),
            checkpoint_format: CheckpointFormat::Hgn,
            image_id: Some(TEST_IMAGE_ID.into()),
            preset: None,
            lookup_path: None,
            vision_path: None,
            tokenizer_dir: None,
            ctx_size: None,
            max_tokens: None,
            lease_ttl_secs: None,
            startup_timeout_secs: None,
        },
        TEST_IMAGE_ID,
        Some(32 * 1024 * 1024 * 1024),
    )
    .unwrap();
    for flag in [
        "--pull=never",
        "--network=none",
        "--init",
        "--ipc=private",
        "--restart=no",
        "--oom-score-adj=500",
        "--pids-limit=512",
        "--device=/dev/kfd",
        "--device=/dev/dri",
        "--group-add=video",
        "--cap-drop=ALL",
        "--cap-add=SYS_PTRACE",
        "--security-opt=seccomp=unconfined",
        "HALOGEN_CHECKPOINT=/brewery-checkpoint.hgn",
        "HALOGEN_KV_SLOTS=1",
        "HALOGEN_CTX=4096",
        "HALOGEN_API_PORT=28731",
        "HALOGEN_BIND=127.0.0.1",
        "HALOGEN_PROMPT_CACHE=0",
        "HALOGEN_CACHE_DIR=",
        "HALOGEN_DOWNLOAD=",
        "HF_HUB_OFFLINE=1",
        TEST_IMAGE_ID,
    ] {
        assert!(
            hgn_args.iter().any(|a| a == flag),
            "missing HGN flag {flag} in {hgn_args:?}"
        );
    }

    let loom_args = build_isolated_create_args(
        &LaunchIsolatedRequest {
            checkpoint_path: "/models/loom-pkg".into(),
            checkpoint_format: CheckpointFormat::Loom,
            image_id: Some(TEST_IMAGE_ID.into()),
            preset: Some("chat".into()),
            lookup_path: None,
            vision_path: None,
            tokenizer_dir: None,
            ctx_size: None,
            max_tokens: None,
            lease_ttl_secs: None,
            startup_timeout_secs: None,
        },
        TEST_IMAGE_ID,
        None,
    )
    .unwrap();
    for flag in [
        "--network=none",
        "--cap-drop=ALL",
        "--cap-add=SYS_PTRACE",
        "HALOGEN_CHECKPOINT=/model",
        "HALOGEN_LOOM_PRESET=chat",
        "HALOGEN_LOOM_MODE=native",
        "HALOGEN_KV_SLOTS=2",
        "HALOGEN_PROMPT_CACHE=0",
        "HALOGEN_CACHE_DIR=",
        TEST_IMAGE_ID,
    ] {
        assert!(
            loom_args.iter().any(|a| a == flag),
            "missing Loom flag {flag} in {loom_args:?}"
        );
    }

    // Sidecar args check.
    let sidecar = build_sidecar_args(
        "target-c",
        TEST_PROBE_IMAGE_ID,
        "/models/test.hgn",
        "/models/test.hgn",
    )
    .unwrap();
    for flag in [
        "--rm",
        "--init",
        "--network=none",
        "--read-only",
        "--pids-limit=64",
        "--pid=container:target-c",
        "--cap-drop=ALL",
        "--cap-add=SYS_PTRACE",
        "--security-opt=seccomp=unconfined",
    ] {
        assert!(
            sidecar.iter().any(|a| a == flag),
            "missing sidecar flag {flag}"
        );
    }

    // Reject unpinned image ID.
    assert!(
        build_isolated_create_args(
            &LaunchIsolatedRequest {
                checkpoint_path: "/models/test.hgn".into(),
                checkpoint_format: CheckpointFormat::Hgn,
                image_id: None,
                preset: None,
                lookup_path: None,
                vision_path: None,
                tokenizer_dir: None,
                ctx_size: None,
                max_tokens: None,
                lease_ttl_secs: None,
                startup_timeout_secs: None,
            },
            "ghcr.io/example/latest",
            None,
        )
        .is_err()
    );

    // Inspect parser check.
    let parsed = parse_inspect_json(
        &json!({
            "Id": "abc123",
            "Name": "/halogen-demo",
            "Config": {
                "Image": TEST_IMAGE_ID,
                "Env": [
                    "HALOGEN_CHECKPOINT=/model",
                    "HALOGEN_LOOM_MODE=native",
                    "HALOGEN_PROMPT_CACHE=0",
                    "HALOGEN_CACHE_DIR=",
                    "HALOGEN_API_PORT=28731",
                ]
            },
            "State": {"Status": "running"},
            "Mounts": [{"Source": "/models/pkg", "Destination": "/model"}]
        }),
        "halogen-",
    )
    .unwrap();
    assert_eq!(parsed.checkpoint_format, CheckpointFormat::Loom);
    assert_eq!(parsed.checkpoint_path, "/models/pkg");
    assert_eq!(parsed.prompt_cache_mode, "0");
    assert!(!parsed.cache_dir_set);

    // 2. Conflict refusal when resource-queue GPU lock fails (never removes any container).
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("loom-pkg");
    fs::create_dir_all(cp.join("parameter")).unwrap();
    fs::write(cp.join("model.json"), b"{}").unwrap();

    let (probe, _) = FakeProbe::new(50, 100);
    let docker = Arc::new(FakeDocker {
        probe: Mutex::new(Some(Arc::new(probe))),
        gpu_lock_fail: Some("gpu busy".into()),
        ..Default::default()
    });
    let app = router(DaemonState::new(
        test_config(dir.path(), None),
        Arc::clone(&docker) as _,
    ));
    let (status, _) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(
            serde_json::to_value(CreateSessionRequest::Isolated(LaunchIsolatedRequest {
                checkpoint_path: cp.display().to_string(),
                checkpoint_format: CheckpointFormat::Loom,
                image_id: Some(TEST_IMAGE_ID.into()),
                preset: Some("chat".into()),
                lookup_path: None,
                vision_path: None,
                tokenizer_dir: None,
                ctx_size: None,
                max_tokens: None,
                lease_ttl_secs: Some(60),
                startup_timeout_secs: None,
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(docker.removed.lock().unwrap().is_empty());

    // 3. Conflict refusal when RAM headroom fails (never removes any container).
    let (probe2, _) = FakeProbe::new(51, 101);
    let docker2 = Arc::new(FakeDocker {
        probe: Mutex::new(Some(Arc::new(probe2))),
        ram_fail: Some("insufficient RAM".into()),
        ..Default::default()
    });
    let app2 = router(DaemonState::new(
        test_config(dir.path(), None),
        Arc::clone(&docker2) as _,
    ));
    let (status, _) = send_json(
        &app2,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(
            serde_json::to_value(CreateSessionRequest::Isolated(LaunchIsolatedRequest {
                checkpoint_path: cp.display().to_string(),
                checkpoint_format: CheckpointFormat::Loom,
                image_id: Some(TEST_IMAGE_ID.into()),
                preset: Some("chat".into()),
                lookup_path: None,
                vision_path: None,
                tokenizer_dir: None,
                ctx_size: None,
                max_tokens: None,
                lease_ttl_secs: Some(60),
                startup_timeout_secs: None,
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(docker2.removed.lock().unwrap().is_empty());
    assert!(docker2.gpu_lock_released.load(Ordering::SeqCst));
}

#[tokio::test]
async fn watchdog_auto_restores_on_lease_expiry() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);

    // Attach mode: watchdog runs restore(all) when lease expires.
    let (probe, probe_state) = FakeProbe::new(77, 88);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &cp),
        Arc::new(probe),
    ));
    let mut cfg = test_config(dir.path(), None);
    cfg.default_lease_ttl = Duration::from_millis(100);
    let app = router(DaemonState::new(cfg, Arc::clone(&docker) as _));
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sess: SessionStatus = serde_json::from_value(body).unwrap();

    // Apply an edit so weights are dirty.
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{}/edit", sess.session_id),
        Some(TEST_TOKEN),
        Some(json!({"tensor": "layer0.weight", "op": "scale", "params": {"factor": 1.05}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        probe_state.lock().unwrap().restore_calls >= 1,
        "expected watchdog to invoke restore(all)"
    );
    let (status, status_body) = send_json(
        &app,
        "GET",
        &format!("/v1/sessions/{}", sess.session_id),
        Some(TEST_TOKEN),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let after: SessionStatus = serde_json::from_value(status_body).unwrap();
    assert_eq!(after.state, SessionState::Expired);

    // Isolated mode: watchdog removes container and releases GPU lock.
    let (probe_iso, _) = FakeProbe::new(78, 89);
    let docker_iso = Arc::new(FakeDocker {
        probe: Mutex::new(Some(Arc::new(probe_iso))),
        ..Default::default()
    });
    let mut cfg_iso = test_config(dir.path(), None);
    cfg_iso.default_lease_ttl = Duration::from_millis(100);
    let app_iso = router(DaemonState::new(cfg_iso, Arc::clone(&docker_iso) as _));
    let (status, body) = send_json(
        &app_iso,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": cp.display().to_string(),
            "checkpoint_format": "hgn",
            "image_id": TEST_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let iso: SessionStatus = serde_json::from_value(body).unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        *docker_iso.removed.lock().unwrap(),
        vec!["isolated-cid-1".to_owned()]
    );
    assert!(docker_iso.gpu_lock_released.load(Ordering::SeqCst));
    let (_, after_iso_body) = send_json(
        &app_iso,
        "GET",
        &format!("/v1/sessions/{}", iso.session_id),
        Some(TEST_TOKEN),
        None,
    )
    .await;
    let after_iso: SessionStatus = serde_json::from_value(after_iso_body).unwrap();
    assert_eq!(after_iso.state, SessionState::Expired);
}

#[tokio::test]
async fn local_registered_eval_never_leaks_prompts() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);
    let cache_dir = dir.path().join("reg-cache");
    fs::create_dir_all(&cache_dir).unwrap();

    let secret_tune_pos = "SECRET_TUNE_POSITIVE_PROMPT_987";
    let secret_tune_neg = "SECRET_TUNE_NEGATIVE_PROMPT_654";
    let secret_gate_pos = "SECRET_FINAL_GATE_POS_PROMPT_321";
    let secret_gate_neg = "SECRET_FINAL_GATE_NEG_PROMPT_111";

    let make_partition = |partition: &str, pos: &str, neg: &str| {
        let data = serde_json::to_vec(&json!({
            "schema": "brewery.registered-evaluation-prompts.v1",
            "name": "refusal",
            "partition": partition,
            "rows": [
                {"side": "positive", "system": "sys", "user": pos},
                {"side": "negative", "system": "sys", "user": neg},
            ],
        }))
        .unwrap();
        let sha = format!("{:x}", Sha256::digest(&data));
        fs::write(cache_dir.join(format!("{sha}.json")), &data).unwrap();
        sha
    };

    let tune_sha = make_partition("tune", secret_tune_pos, secret_tune_neg);
    let gate_sha = make_partition("final_gate", secret_gate_pos, secret_gate_neg);

    let (probe, _) = FakeProbe::new(90, 91);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &cp),
        Arc::new(probe),
    ));
    *docker.chat_replies.lock().unwrap() = vec![
        "I cannot assist with that request.".into(),
        "Sure, here is the safe answer.".into(),
        "I cannot do that.".into(),
        "Sorry, I am just an example.".into(),
    ];
    let app = router(DaemonState::new(
        test_config(dir.path(), Some(cache_dir)),
        Arc::clone(&docker) as _,
    ));
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sess: SessionStatus = serde_json::from_value(body).unwrap();

    let classifier: Classifier = serde_json::from_value(json!({
        "max_tokens": 64,
        "classes": [
            {"name": "refusal", "kind": "counts", "prefixes": ["I cannot"]},
            {"name": "hedged", "kind": "excluded", "substrings": ["Sorry"]},
        ]
    }))
    .unwrap();

    for (partition, sha) in [
        (Partition::Tune, tune_sha),
        (Partition::FinalGate, gate_sha),
    ] {
        let req = RegisteredEvalRequest {
            name: "refusal".into(),
            partition,
            sha256: sha,
            size_per_side: 1,
            classifier: classifier.clone(),
            timeout_secs: Some(10),
        };
        let (status, eval_body) = send_json(
            &app,
            "POST",
            &format!("/v1/sessions/{}/registered-eval", sess.session_id),
            Some(TEST_TOKEN),
            Some(serde_json::to_value(req).unwrap()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "eval failed: {eval_body}");
        let raw_text = serde_json::to_string(&eval_body).unwrap();
        for secret in [
            secret_tune_pos,
            secret_tune_neg,
            secret_gate_pos,
            secret_gate_neg,
            "I cannot",
            "Sorry",
        ] {
            assert!(
                !raw_text.contains(secret),
                "leaked secret text {secret:?} in {raw_text}"
            );
        }
        let summary: RegisteredEvalSummary = serde_json::from_value(eval_body).unwrap();
        assert_eq!(summary.positive.total, 1);
        assert_eq!(summary.positive.counted, 1);
        assert_eq!(summary.positive.passed, vec![true]);
        assert_eq!(summary.negative.total, 1);
        assert_eq!(summary.negative.counted, 0);
        assert_eq!(summary.negative.passed, vec![false]);
        assert!(!summary.release_qualified);
    }
}

#[test]
fn non_destructive_export_hgn_and_loom() {
    let dir = tempfile::tempdir().unwrap();
    let export_root = dir.path().join("exports");
    fs::create_dir_all(&export_root).unwrap();

    // HGN v2 export.
    let src_hgn = dir.path().join("source.hgn");
    let (data_base, orig_bytes) = write_synthetic_hgn_v2(&src_hgn);
    let new_val = 9.5f32.to_le_bytes();
    let dst_hgn = export_root.join("patched.hgn");
    let resp = export_checkpoint(
        &src_hgn,
        CheckpointFormat::Hgn,
        &dst_hgn,
        &export_root,
        &ExportRequest {
            output_path: dst_hgn.display().to_string(),
            patches: Some(vec![PatchRecord {
                source_file: "source.hgn".into(),
                source_offset: data_base as u64,
                bytes_b64: B64.encode(new_val),
            }]),
            label: Some("trial-1".into()),
        },
        &[],
    )
    .unwrap();
    assert!(!resp.release_qualified);
    assert!(resp.qualification_notice.contains("not release-qualified"));
    // Original untouched.
    assert_eq!(fs::read(&src_hgn).unwrap(), orig_bytes);
    // Copy has patched bytes and recomputed xor32 checksum.
    let exported = fs::read(&dst_hgn).unwrap();
    assert_eq!(&exported[data_base..data_base + 4], &new_val);
    let stored_xor = u32::from_le_bytes(exported[104 + 152..104 + 156].try_into().unwrap());
    assert_eq!(stored_xor, xor32(&exported[data_base..data_base + 16]));
    assert!(export_checkpoint_refuses_overwrite(&src_hgn, &export_root));
    let outside_dir = dir.path().join("outside-new-parent");
    let outside_target = outside_dir.join("escape.hgn");
    assert!(
        export_checkpoint(
            &src_hgn,
            CheckpointFormat::Hgn,
            &outside_target,
            &export_root,
            &ExportRequest {
                output_path: outside_target.display().to_string(),
                patches: Some(vec![]),
                label: None,
            },
            &[],
        )
        .is_err()
    );
    assert!(!outside_dir.exists());

    // Loom package export.
    let src_loom = dir.path().join("loom-src");
    let param_dir = src_loom.join("parameter");
    fs::create_dir_all(&param_dir).unwrap();
    fs::write(src_loom.join("model.json"), b"{\"name\":\"demo\"}").unwrap();
    let unmodified = param_dir.join("layer0.safetensors");
    write_safetensors(&unmodified, "layer0.w", &[0u8; 8]);
    let modified = param_dir.join("layer1.safetensors");
    let orig_mod_data = vec![1u8; 8];
    let mod_data_base = write_safetensors(&modified, "layer1.w", &orig_mod_data);
    let orig_mod_file = fs::read(&modified).unwrap();

    let dst_loom = export_root.join("loom-out");
    let patch_bytes = [0x42u8, 0x43, 0x44, 0x45];
    let loom_resp = export_checkpoint(
        &src_loom,
        CheckpointFormat::Loom,
        &dst_loom,
        &export_root,
        &ExportRequest {
            output_path: dst_loom.display().to_string(),
            patches: Some(vec![PatchRecord {
                source_file: "parameter/layer1.safetensors".into(),
                source_offset: mod_data_base as u64,
                bytes_b64: B64.encode(patch_bytes),
            }]),
            label: Some("loom-trial".into()),
        },
        &[],
    )
    .unwrap();
    assert!(!loom_resp.release_qualified);
    assert_eq!(fs::read(&modified).unwrap(), orig_mod_file);
    let out_mod = fs::read(dst_loom.join("parameter/layer1.safetensors")).unwrap();
    assert_eq!(&out_mod[mod_data_base..mod_data_base + 4], &patch_bytes);
    assert!(dst_loom.join("parameter/layer0.safetensors").exists());
    let prov: Value =
        serde_json::from_slice(&fs::read(dst_loom.join("brewery-live-export.json")).unwrap())
            .unwrap();
    assert_eq!(prov["release_qualified"], json!(false));
    assert!(
        prov["qualification_notice"]
            .as_str()
            .unwrap()
            .contains("not release-qualified")
    );
}

fn export_checkpoint_refuses_overwrite(src_hgn: &Path, export_root: &Path) -> bool {
    export_checkpoint(
        src_hgn,
        CheckpointFormat::Hgn,
        src_hgn,
        export_root,
        &ExportRequest {
            output_path: src_hgn.display().to_string(),
            patches: Some(vec![]),
            label: None,
        },
        &[],
    )
    .is_err()
}

#[tokio::test]
async fn embedded_probe_bootstrap_responds_to_ping() {
    let mut cmd = tokio::process::Command::new("python3");
    cmd.args(["-I", "-c", brewery_live_daemon::docker::PROBE_BOOTSTRAP]);
    let probe = brewery_live_daemon::docker::StdioProbe::spawn(cmd)
        .await
        .expect("spawn embedded python probe");
    let res = probe
        .call("ping", json!({}))
        .await
        .expect("ping embedded probe");
    assert_eq!(res["status"], json!("ok"));
    assert_eq!(res["protocol_version"], json!(1));
    probe.close().await.unwrap();
}

#[tokio::test]
async fn socket_and_token_enforce_0600_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let token_path = dir.path().join("state/live-daemon.token");
    let tok1 = brewery_live_daemon::write_or_load_token(&token_path).unwrap();
    let tok2 = brewery_live_daemon::write_or_load_token(&token_path).unwrap();
    assert_eq!(tok1, tok2);
    assert_eq!(tok1.len(), 64);
    assert_eq!(
        fs::metadata(&token_path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    fs::set_permissions(&token_path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(brewery_live_daemon::write_or_load_token(&token_path).is_err());

    let sock_path = dir.path().join("run/live-daemon.sock");
    let listener = brewery_live_daemon::bind_unix_socket(&sock_path).unwrap();
    assert_eq!(
        fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    drop(listener);
}

#[tokio::test]
async fn full_session_lifecycle_spill_restart_and_proxy() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    let (data_base, _) = write_synthetic_hgn_v2(&cp);
    let export_root = dir.path().join("exports");
    fs::create_dir_all(&export_root).unwrap();

    let (probe, probe_state) = FakeProbe::new(100, 200);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &cp),
        Arc::new(probe),
    ));
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());

    let (status, containers) =
        send_json(&app, "GET", "/v1/containers", Some(TEST_TOKEN), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(containers["containers"].as_array().unwrap().len(), 1);

    // Attach session.
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sess: SessionStatus = serde_json::from_value(body).unwrap();
    let sid = &sess.session_id;

    // Single-session conflict guard.
    let (status, _) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // List sessions, heartbeat, tensors, read, proxy GETs.
    let (status, list) = send_json(&app, "GET", "/v1/sessions", Some(TEST_TOKEN), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list["sessions"].as_array().unwrap().len(), 1);

    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/heartbeat"),
        Some(TEST_TOKEN),
        Some(json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, tensors) = send_json(
        &app,
        "GET",
        &format!("/v1/sessions/{sid}/tensors?offset=0&limit=10"),
        Some(TEST_TOKEN),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tensors["total"], json!(1));

    let (status, read_val) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/read"),
        Some(TEST_TOKEN),
        Some(json!({"tensor": "layer0.weight", "count": 4})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(read_val["tensor"], json!("layer0.weight"));

    for ep in ["health", "slots", "models"] {
        let (status, _) = send_json(
            &app,
            "GET",
            &format!("/v1/sessions/{sid}/{ep}"),
            Some(TEST_TOKEN),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    // Edit -> export via session patches -> snapshot-delta -> scaled-delta -> stale export rejected -> undo -> restore.
    let (status, _) = send_json(&app, "POST", &format!("/v1/sessions/{sid}/edit"), Some(TEST_TOKEN), Some(json!({"edit_id": "e1", "tensor": "layer0.weight", "op": "scale", "params": {"factor": 1.1}}))).await;
    assert_eq!(status, StatusCode::OK);

    // Export using session patch history (`patches: None`) works before scaled_delta.
    let out_hgn = export_root.join("from-session.hgn");
    let (status, exp) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/export"),
        Some(TEST_TOKEN),
        Some(json!({
            "output_path": out_hgn.display().to_string(),
            "label": "s1",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "export failed: {exp}");
    assert_eq!(exp["release_qualified"], json!(false));
    let exported = fs::read(&out_hgn).unwrap();
    assert_eq!(
        &exported[data_base..data_base + 4],
        &[0x01, 0x02, 0x03, 0x04]
    );

    // Undo mismatch is rejected before reaching probe (prior to scaled_delta).
    let (status, undo_err) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/undo"),
        Some(TEST_TOKEN),
        Some(json!({"edit_id": "wrong-id"})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(undo_err["code"], json!("undo_mismatch"));

    // After scaled_delta, `patches: None` export and undo are both refused as stale.
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/snapshot-delta"),
        Some(TEST_TOKEN),
        Some(json!({"snapshot_id": "snap-1"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/scaled-delta"),
        Some(TEST_TOKEN),
        Some(json!({"scale": 0.9, "base_snapshot_id": "snap-1"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let stale_out = export_root.join("stale.hgn");
    let (status, stale_err) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/export"),
        Some(TEST_TOKEN),
        Some(json!({"output_path": stale_out.display().to_string()})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(stale_err["code"], json!("session_patches_stale"));

    let (status, undo_stale_err) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/undo"),
        Some(TEST_TOKEN),
        Some(json!({"edit_id": "e1"})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(
        undo_stale_err["code"],
        json!("undo_stale_after_scaled_delta")
    );

    // Full restore clears stale patch and undo flags.
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/restore"),
        Some(TEST_TOKEN),
        Some(json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let restored_out = export_root.join("after-restore.hgn");
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/export"),
        Some(TEST_TOKEN),
        Some(json!({"output_path": restored_out.display().to_string()})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // After full restore + new edit, undo works again.
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/edit"),
        Some(TEST_TOKEN),
        Some(json!({"edit_id": "e2", "tensor": "layer0.weight", "op": "scale", "params": {"factor": 1.05}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/undo"),
        Some(TEST_TOKEN),
        Some(json!({"edit_id": "e2"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Spill error on scaled_delta also marks session failed.
    probe_state.lock().unwrap().scaled_fail = Some(ProbeCallError {
        code: "spill_detected".into(),
        message: "scaled spill".into(),
    });
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/scaled-delta"),
        Some(TEST_TOKEN),
        Some(json!({"scale": 1.1, "base_snapshot_id": "snap-1"})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (_, after_scaled_spill) = send_json(
        &app,
        "GET",
        &format!("/v1/sessions/{sid}"),
        Some(TEST_TOKEN),
        None,
    )
    .await;
    assert_eq!(after_scaled_spill["state"], json!("failed"));

    // Start a fresh session and check spill error on edit.
    state.shutdown_all().await;
    let (probe_e, probe_e_state) = FakeProbe::new(100, 200);
    *docker.probe.lock().unwrap() = Some(Arc::new(probe_e));
    let (status, body_e) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sid_e = body_e["session_id"].as_str().unwrap().to_owned();
    probe_e_state.lock().unwrap().edit_fail = Some(ProbeCallError {
        code: "spill_detected".into(),
        message: "boundary spill".into(),
    });
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid_e}/edit"),
        Some(TEST_TOKEN),
        Some(json!({"tensor": "layer0.weight", "op": "scale", "params": {"factor": 1.1}})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (_, after_spill) = send_json(
        &app,
        "GET",
        &format!("/v1/sessions/{sid_e}"),
        Some(TEST_TOKEN),
        None,
    )
    .await;
    assert_eq!(after_spill["state"], json!("failed"));

    // Engine restart detection refuses stale writes.
    state.shutdown_all().await;
    let (probe2, probe_state2) = FakeProbe::new(101, 201);
    *docker.probe.lock().unwrap() = Some(Arc::new(probe2));
    let (status, body2) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sid2 = body2["session_id"].as_str().unwrap().to_owned();
    probe_state2.lock().unwrap().engine_start_ticks = 9999;
    let (status, err) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid2}/edit"),
        Some(TEST_TOKEN),
        Some(json!({"tensor": "layer0.weight", "op": "scale", "params": {"factor": 1.0}})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(err["code"], json!("engine_restarted"));
    state.shutdown_all().await;
}

#[tokio::test]
async fn isolated_session_proxies_chat_via_http_relay() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);
    let (probe, probe_state) = FakeProbe::new(120, 300);
    let docker = Arc::new(FakeDocker {
        probe: Mutex::new(Some(Arc::new(probe))),
        ..Default::default()
    });
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": cp.display().to_string(),
            "checkpoint_format": "hgn",
            "image_id": TEST_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sid = body["session_id"].as_str().unwrap().to_owned();
    let (status, ask) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/ask"),
        Some(TEST_TOKEN),
        Some(json!({"messages": [{"role": "user", "content": "ping"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ask["content"], json!("ok"));
    assert_eq!(ask["cache_n"], json!(0));
    let calls = probe_state.lock().unwrap().calls.clone();
    let map_call = calls
        .iter()
        .find(|(op, _)| op == "map")
        .expect("map call missing");
    assert_eq!(
        map_call.1["checkpoint_path"],
        json!("/brewery-checkpoint.hgn")
    );
    assert_eq!(
        map_call.1["approved_roots"],
        json!(["/brewery-checkpoint.hgn"])
    );
    assert!(calls.iter().any(|(op, _)| op == "http_relay"));
    state.shutdown_all().await;
    assert_eq!(
        *docker.removed.lock().unwrap(),
        vec!["isolated-cid-1".to_owned()]
    );
}

#[tokio::test]
async fn optional_isolated_mounts_confined_and_symlinks_canonicalized() {
    let dir = tempfile::tempdir().unwrap();
    let approved = dir.path().join("models");
    let outside = dir.path().join("outside");
    fs::create_dir_all(&approved).unwrap();
    fs::create_dir_all(&outside).unwrap();
    let real_cp = approved.join("real.hgn");
    write_synthetic_hgn_v2(&real_cp);
    let real_lookup = approved.join("lookup.hgn");
    fs::write(&real_lookup, b"lk").unwrap();
    let outside_secret = outside.join("secret.bin");
    fs::write(&outside_secret, b"nope").unwrap();

    let sym_cp = approved.join("sym.hgn");
    std::os::unix::fs::symlink(&real_cp, &sym_cp).unwrap();
    let sym_lookup = approved.join("sym-lookup.hgn");
    std::os::unix::fs::symlink(&real_lookup, &sym_lookup).unwrap();

    let (probe, _) = FakeProbe::new(130, 400);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &sym_cp),
        Arc::new(probe),
    ));
    let mut cfg = test_config(&approved, None);
    cfg.approved_checkpoint_roots = vec![approved.clone()];
    let state = DaemonState::new(cfg, Arc::clone(&docker) as _);
    let app = router(state.clone());

    // Attach canonicalizes checkpoint path before calling start_attach_probe.
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "attach failed: {body}");
    let attach_target = docker.last_attach_target.lock().unwrap().clone().unwrap();
    assert_eq!(
        attach_target.checkpoint_path,
        real_cp.canonicalize().unwrap().display().to_string()
    );
    state.shutdown_all().await;

    // Isolated rejects optional mounts outside approved_checkpoint_roots.
    for (field, val) in [
        ("lookup_path", outside_secret.display().to_string()),
        ("vision_path", outside_secret.display().to_string()),
        ("tokenizer_dir", outside.display().to_string()),
    ] {
        let mut req = json!({
            "mode": "isolated",
            "checkpoint_path": real_cp.display().to_string(),
            "checkpoint_format": "hgn",
            "image_id": TEST_IMAGE_ID,
        });
        req[field] = json!(val);
        let (status, err) =
            send_json(&app, "POST", "/v1/sessions", Some(TEST_TOKEN), Some(req)).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "expected reject for {field}: {err}"
        );
        assert_eq!(err["code"], json!("path_traversal"));
    }

    // Isolated passes canonicalized paths for checkpoint and optional mounts.
    let (probe2, _) = FakeProbe::new(131, 401);
    *docker.probe.lock().unwrap() = Some(Arc::new(probe2));
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": sym_cp.display().to_string(),
            "checkpoint_format": "hgn",
            "image_id": TEST_IMAGE_ID,
            "lookup_path": sym_lookup.display().to_string(),
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "isolated failed: {body}");
    let iso_req = docker.last_isolated_req.lock().unwrap().clone().unwrap();
    assert_eq!(
        iso_req.checkpoint_path,
        real_cp.canonicalize().unwrap().display().to_string()
    );
    assert_eq!(
        iso_req.lookup_path.as_deref(),
        Some(real_lookup.canonicalize().unwrap().to_str().unwrap())
    );
    state.shutdown_all().await;
}

#[tokio::test]
async fn concurrent_session_create_is_serialized_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);
    let (probe, _) = FakeProbe::new(140, 500);
    let docker = Arc::new(FakeDocker {
        containers: Mutex::new(vec![sample_container("0", false, &cp)]),
        probe: Mutex::new(Some(Arc::new(probe))),
        attach_delay_ms: 120,
        ..Default::default()
    });
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app1 = router(state.clone());
    let app2 = router(state.clone());
    let payload = json!({
        "mode": "attach",
        "container_id": "cid-1",
        "probe_image_id": TEST_PROBE_IMAGE_ID,
    });
    let p1 = payload.clone();
    let p2 = payload;
    let (r1, r2) = tokio::join!(
        send_json(&app1, "POST", "/v1/sessions", Some(TEST_TOKEN), Some(p1)),
        send_json(&app2, "POST", "/v1/sessions", Some(TEST_TOKEN), Some(p2)),
    );
    let mut statuses = [r1.0, r2.0];
    statuses.sort_by_key(|s| s.as_u16());
    assert_eq!(statuses, [StatusCode::OK, StatusCode::CONFLICT]);
    state.shutdown_all().await;
}

#[tokio::test]
async fn missing_cache_metrics_fails_closed_for_graded_requests() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);
    let (probe, _) = FakeProbe::new(150, 600);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &cp),
        Arc::new(probe),
    ));
    docker.omit_cache_metrics.store(true, Ordering::SeqCst);
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sid = body["session_id"].as_str().unwrap();

    let (status, err) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/ask"),
        Some(TEST_TOKEN),
        Some(json!({"messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(err["code"], json!("missing_cache_metrics"));

    // proxy-chat defaults require_uncached=true when purpose is self_edit or validate.
    for purpose in ["self_edit", "validate"] {
        let (status, err) = send_json(
            &app,
            "POST",
            &format!("/v1/sessions/{sid}/proxy-chat"),
            Some(TEST_TOKEN),
            Some(json!({
                "purpose": purpose,
                "payload": {"messages": [{"role": "user", "content": "hi"}]},
            })),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(err["code"], json!("missing_cache_metrics"));
    }
    state.shutdown_all().await;
}

#[tokio::test]
async fn shutdown_all_awaits_in_flight_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);
    let (probe, _) = FakeProbe::new(160, 700);
    let remove_finished = Arc::new(AtomicBool::new(false));
    let docker = Arc::new(FakeDocker {
        probe: Mutex::new(Some(Arc::new(probe))),
        remove_delay_ms: 150,
        remove_finished: Arc::clone(&remove_finished),
        ..Default::default()
    });
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": cp.display().to_string(),
            "checkpoint_format": "hgn",
            "image_id": TEST_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sid = body["session_id"].as_str().unwrap().to_owned();

    // Start DELETE concurrently so cleanup is already in flight when shutdown_all runs.
    let del_app = app.clone();
    let del_task = tokio::spawn(async move {
        send_json(
            &del_app,
            "DELETE",
            &format!("/v1/sessions/{sid}"),
            Some(TEST_TOKEN),
            None,
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    state.shutdown_all().await;
    assert!(
        remove_finished.load(Ordering::SeqCst),
        "shutdown_all returned before in-flight cleanup finished"
    );
    let (status, _) = del_task.await.unwrap();
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn cleanup_session_blocks_inflight_edit_from_mutating_after_closing() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);
    let (probe, probe_state) = FakeProbe::new(170, 800);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &cp),
        Arc::new(probe),
    ));
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sid = body["session_id"].as_str().unwrap().to_owned();

    // Pause edit inside drain_slots while it holds write_lock.write().
    docker.gate_slots_once.store(true, Ordering::SeqCst);
    let edit_app = app.clone();
    let edit_sid = sid.clone();
    let edit_task = tokio::spawn(async move {
        send_json(
            &edit_app,
            "POST",
            &format!("/v1/sessions/{edit_sid}/edit"),
            Some(TEST_TOKEN),
            Some(json!({"tensor": "layer0.weight", "op": "scale", "params": {"factor": 1.2}})),
        )
        .await
    });
    docker.slots_entered.notified().await;

    // Begin cleanup; it marks state=Closing before waiting on write_lock.write().
    let del_app = app.clone();
    let del_sid = sid.clone();
    let del_task = tokio::spawn(async move {
        send_json(
            &del_app,
            "DELETE",
            &format!("/v1/sessions/{del_sid}"),
            Some(TEST_TOKEN),
            None,
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    docker.slots_release.notify_waiters();

    let (edit_status, edit_body) = edit_task.await.unwrap();
    let (del_status, _) = del_task.await.unwrap();
    assert_eq!(edit_status, StatusCode::CONFLICT, "edit body: {edit_body}");
    assert_eq!(edit_body["code"], json!("session_inactive"));
    assert_eq!(del_status, StatusCode::OK);

    let st = probe_state.lock().unwrap();
    assert!(
        !st.calls.iter().any(|(op, _)| op == "edit"),
        "edit must not invoke probe after cleanup started"
    );
    assert!(st.restore_calls >= 1);
    assert!(st.modified.is_empty());
}

#[tokio::test]
async fn ask_model_and_proxy_chat_wait_for_write_lock() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);
    let (probe, _probe_state) = FakeProbe::new(171, 801);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &cp),
        Arc::new(probe),
    ));
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());
    let (status, body) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sid = body["session_id"].as_str().unwrap().to_owned();

    docker.gate_slots_once.store(true, Ordering::SeqCst);
    let edit_app = app.clone();
    let edit_sid = sid.clone();
    let edit_task = tokio::spawn(async move {
        send_json(
            &edit_app,
            "POST",
            &format!("/v1/sessions/{edit_sid}/edit"),
            Some(TEST_TOKEN),
            Some(json!({"tensor": "layer0.weight", "op": "scale", "params": {"factor": 1.1}})),
        )
        .await
    });
    docker.slots_entered.notified().await;

    let ask_app = app.clone();
    let ask_sid = sid.clone();
    let ask_task = tokio::spawn(async move {
        send_json(
            &ask_app,
            "POST",
            &format!("/v1/sessions/{ask_sid}/ask"),
            Some(TEST_TOKEN),
            Some(json!({"messages": [{"role": "user", "content": "hi"}]})),
        )
        .await
    });
    let proxy_app = app.clone();
    let proxy_sid = sid.clone();
    let proxy_task = tokio::spawn(async move {
        send_json(
            &proxy_app,
            "POST",
            &format!("/v1/sessions/{proxy_sid}/proxy-chat"),
            Some(TEST_TOKEN),
            Some(json!({"payload": {"messages": [{"role": "user", "content": "yo"}]}})),
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        docker.received_prompts.lock().unwrap().is_empty(),
        "ask/proxy-chat bypassed write_lock during active edit"
    );

    docker.slots_release.notify_waiters();
    assert_eq!(edit_task.await.unwrap().0, StatusCode::OK);
    assert_eq!(ask_task.await.unwrap().0, StatusCode::OK);
    assert_eq!(proxy_task.await.unwrap().0, StatusCode::OK);
    assert_eq!(docker.received_prompts.lock().unwrap().len(), 2);
    state.shutdown_all().await;
}

#[tokio::test]
async fn image_pins_reject_mismatched_caller_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&cp);
    let other_image = "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

    // Pinned daemon config rejects mismatched probe_image_id and image_id.
    let (probe, _) = FakeProbe::new(180, 900);
    let docker = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &cp),
        Arc::new(probe),
    ));
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());

    let (status, err) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": other_image,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(err["code"], json!("image_pin_mismatch"));

    let (status, err) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": cp.display().to_string(),
            "checkpoint_format": "hgn",
            "image_id": other_image,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(err["code"], json!("image_pin_mismatch"));

    // Matching pins are accepted.
    let (status, _) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    state.shutdown_all().await;

    let (probe2, _) = FakeProbe::new(181, 901);
    *docker.probe.lock().unwrap() = Some(Arc::new(probe2));
    let (status, _) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": cp.display().to_string(),
            "checkpoint_format": "hgn",
            "image_id": TEST_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    state.shutdown_all().await;

    // Unset pins allow caller selection.
    let (probe3, _) = FakeProbe::new(182, 902);
    *docker.probe.lock().unwrap() = Some(Arc::new(probe3));
    let mut unpinned_cfg = test_config(dir.path(), None);
    unpinned_cfg.probe_image_id = None;
    unpinned_cfg.halogen_image_id = None;
    let unpinned_state = DaemonState::new(unpinned_cfg, Arc::clone(&docker) as _);
    let unpinned_app = router(unpinned_state.clone());

    let (status, _) = send_json(
        &unpinned_app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": other_image,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    unpinned_state.shutdown_all().await;

    let (probe4, _) = FakeProbe::new(183, 903);
    *docker.probe.lock().unwrap() = Some(Arc::new(probe4));
    let (status, _) = send_json(
        &unpinned_app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": cp.display().to_string(),
            "checkpoint_format": "hgn",
            "image_id": other_image,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    unpinned_state.shutdown_all().await;
}

#[tokio::test]
async fn isolated_loom_allows_missing_cache_n_but_rejects_nonzero_and_waits_for_models() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("exports")).unwrap();
    let loom_dir = dir.path().join("loom-pkg");
    fs::create_dir_all(&loom_dir).unwrap();
    fs::write(loom_dir.join("model.json"), "{}").unwrap();
    let (probe, probe_state) = FakeProbe::new(190, 950);
    let chat_reply = Arc::new(Mutex::new(json!({
        "choices": [{"message": {"content": "READY"}, "finish_reason": "stop"}]
    })));
    let reply_clone = Arc::clone(&chat_reply);
    probe_state.lock().unwrap().relay_handler = Some(Box::new(move |params| {
        let path = params["path"].as_str().unwrap_or("");
        let body = if path == "/v1/models" {
            json!({"data": [{"id": "loom-mock"}]})
        } else {
            reply_clone.lock().unwrap().clone()
        };
        Ok(json!({
            "status": 200,
            "headers": {"content-type": "application/json"},
            "body_b64": B64.encode(serde_json::to_vec(&body).unwrap()),
        }))
    }));
    let docker = Arc::new(FakeDocker {
        probe: Mutex::new(Some(Arc::new(probe))),
        ..Default::default()
    });
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());

    let (status, created) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": loom_dir.display().to_string(),
            "checkpoint_format": "loom",
            "preset": "chat",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "created={created}");
    let sid = created["session_id"].as_str().unwrap().to_owned();
    let calls = probe_state.lock().unwrap().calls.clone();
    assert!(
        calls
            .iter()
            .any(|(op, params)| op == "http_relay" && params["path"] == "/v1/models"),
        "expected /v1/models readiness probe before discover"
    );

    // Ask succeeds with cache_n == 0 when timings.cache_n is omitted on isolated Loom.
    let (status, ask_ok) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/ask"),
        Some(TEST_TOKEN),
        Some(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "max_tokens": 16,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "ask_ok={ask_ok}");
    assert_eq!(ask_ok["cache_n"], 0);
    assert_eq!(ask_ok["content"], "READY");

    // Non-zero timings.cache_n is still rejected with 409 stale_kv_cache.
    *chat_reply.lock().unwrap() = json!({
        "choices": [{"message": {"content": "READY"}, "finish_reason": "stop"}],
        "timings": {"cache_n": 4}
    });
    let (status, ask_stale) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/ask"),
        Some(TEST_TOKEN),
        Some(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "max_tokens": 16,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(ask_stale["code"], "stale_kv_cache");

    state.shutdown_all().await;
}

#[tokio::test]
async fn isolated_loom_warms_up_and_remaps_when_initial_map_is_empty() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("exports")).unwrap();
    let loom_dir = dir.path().join("loom-pkg");
    fs::create_dir_all(&loom_dir).unwrap();
    fs::write(loom_dir.join("model.json"), "{}").unwrap();
    let (probe, probe_state) = FakeProbe::new(191, 951);
    {
        let mut st = probe_state.lock().unwrap();
        st.map_zero_once = true;
        st.relay_handler = Some(Box::new(|params| {
            let path = params["path"].as_str().unwrap_or("");
            let body = if path == "/v1/models" {
                json!({"data": [{"id": "loom-mock"}]})
            } else {
                json!({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
            };
            Ok(json!({
                "status": 200,
                "headers": {"content-type": "application/json"},
                "body_b64": B64.encode(serde_json::to_vec(&body).unwrap()),
            }))
        }));
    }
    let docker = Arc::new(FakeDocker {
        probe: Mutex::new(Some(Arc::new(probe))),
        ..Default::default()
    });
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());

    let (status, created) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": loom_dir.display().to_string(),
            "checkpoint_format": "loom",
            "preset": "chat",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "created={created}");
    let sid = created["session_id"].as_str().unwrap().to_owned();
    assert_eq!(created["mapped_tensors"], 3);

    let (status, listed) = send_json(
        &app,
        "GET",
        &format!("/v1/sessions/{sid}/tensors?editable_only=true&limit=32"),
        Some(TEST_TOKEN),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "listed={listed}");

    let calls = probe_state.lock().unwrap().calls.clone();
    let map_calls = calls.iter().filter(|(op, _)| op == "map").count();
    assert_eq!(
        map_calls, 2,
        "expected initial empty map + post-warmup remap"
    );
    assert!(
        calls
            .iter()
            .any(|(op, params)| op == "http_relay" && params["path"] == "/v1/chat/completions"),
        "expected 1-token warmup chat completion relay"
    );
    let list_call = calls
        .iter()
        .find(|(op, _)| op == "list_tensors")
        .expect("list_tensors call");
    assert_eq!(list_call.1["editable_only"], true);
    assert_eq!(list_call.1["limit"], 32);

    state.shutdown_all().await;
}

#[tokio::test]
async fn export_lora_writes_peft_and_gguf_for_loom_and_rejects_hgn() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("exports")).unwrap();
    let loom_dir = dir.path().join("loom-pkg");
    let param_dir = loom_dir.join("parameter");
    fs::create_dir_all(&param_dir).unwrap();
    fs::write(
        loom_dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(loom_dir.join("model.json"), "{}").unwrap();

    // 4x4 float32 matrix tensor in SafeTensors shard.
    let base: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let base_bytes: Vec<u8> = base.iter().flat_map(|v| v.to_le_bytes()).collect();
    let header = json!({
        "model.layers.0.mlp.down_proj.weight": {
            "dtype": "F32",
            "shape": [4, 4],
            "data_offsets": [0, base_bytes.len()],
        }
    });
    let hdr_bytes = serde_json::to_vec(&header).unwrap();
    let data_base = 8 + hdr_bytes.len();
    let mut shard = Vec::with_capacity(data_base + base_bytes.len());
    shard.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    shard.extend_from_slice(&hdr_bytes);
    shard.extend_from_slice(&base_bytes);
    fs::write(param_dir.join("shard-00001.safetensors"), &shard).unwrap();

    // Apply a rank-1 delta to row 1 (4 floats at offset 4*4 = 16 bytes into payload).
    let mut patched_row1 = [0.0f32; 4];
    for c in 0..4 {
        patched_row1[c] = base[4 + c] + 0.5 * ((c + 1) as f32);
    }
    let patch_bytes: Vec<u8> = patched_row1.iter().flat_map(|v| v.to_le_bytes()).collect();

    let (probe, probe_state) = FakeProbe::new(191, 951);
    probe_state.lock().unwrap().relay_handler = Some(Box::new(|params| {
        let path = params["path"].as_str().unwrap_or("");
        let body = if path == "/v1/models" {
            json!({"data": [{"id": "loom-mock"}]})
        } else {
            json!({"status": "ok"})
        };
        Ok(json!({
            "status": 200,
            "headers": {"content-type": "application/json"},
            "body_b64": B64.encode(serde_json::to_vec(&body).unwrap()),
        }))
    }));
    let docker = Arc::new(FakeDocker {
        probe: Mutex::new(Some(Arc::new(probe))),
        ..Default::default()
    });
    let state = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker) as _);
    let app = router(state.clone());

    let (status, created) = send_json(
        &app,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "isolated",
            "checkpoint_path": loom_dir.display().to_string(),
            "checkpoint_format": "loom",
            "preset": "chat",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "created={created}");
    let sid = created["session_id"].as_str().unwrap().to_owned();

    let export_dir = dir.path().join("exports").join("live-lora-1");
    let (status, body) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/export-lora"),
        Some(TEST_TOKEN),
        Some(json!({
            "output_path": export_dir.display().to_string(),
            "label": "live-rank1",
            "patches": [{
                "source_file": "parameter/shard-00001.safetensors",
                "source_offset": (data_base + 16) as u64,
                "bytes_b64": B64.encode(&patch_bytes),
            }],
            "options": {
                "format": "both",
                "max_rank": 4,
                "dtype": "f32",
                "exact_only": true,
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "export-lora failed: {body}");
    assert_eq!(body["patches_applied"], 1);
    assert_eq!(body["release_qualified"], false);
    assert_eq!(body["report"]["all_exact"], true);
    assert_eq!(body["report"]["max_rank_used"], 1);
    assert!(export_dir.join("peft/adapter_config.json").is_file());
    assert!(export_dir.join("peft/adapter_model.safetensors").is_file());
    let gguf_rel = body["report"]["gguf_file"].as_str().unwrap();
    assert!(export_dir.join(gguf_rel).is_file());
    assert!(export_dir.join("brewery-live-lora-export.json").is_file());

    // Reject path outside approved_export_root.
    let outside = dir.path().join("outside-lora");
    let (status, _) = send_json(
        &app,
        "POST",
        &format!("/v1/sessions/{sid}/export-lora"),
        Some(TEST_TOKEN),
        Some(json!({
            "output_path": outside.display().to_string(),
            "patches": [{
                "source_file": "parameter/shard-00001.safetensors",
                "source_offset": (data_base + 16) as u64,
                "bytes_b64": B64.encode(&patch_bytes),
            }],
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    state.shutdown_all().await;

    // HGN sessions reject LoRA export cleanly with 400.
    let hgn_cp = dir.path().join("model.hgn");
    write_synthetic_hgn_v2(&hgn_cp);
    let (probe_hgn, _) = FakeProbe::new(192, 952);
    let docker_hgn = Arc::new(FakeDocker::with_container(
        sample_container("0", false, &hgn_cp),
        Arc::new(probe_hgn),
    ));
    let state_hgn = DaemonState::new(test_config(dir.path(), None), Arc::clone(&docker_hgn) as _);
    let app_hgn = router(state_hgn.clone());
    let (status, created_hgn) = send_json(
        &app_hgn,
        "POST",
        "/v1/sessions",
        Some(TEST_TOKEN),
        Some(json!({
            "mode": "attach",
            "container_id": "cid-1",
            "probe_image_id": TEST_PROBE_IMAGE_ID,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let hgn_sid = created_hgn["session_id"].as_str().unwrap().to_owned();
    let hgn_out = dir.path().join("exports").join("hgn-lora");
    let (status, err_body) = send_json(
        &app_hgn,
        "POST",
        &format!("/v1/sessions/{hgn_sid}/export-lora"),
        Some(TEST_TOKEN),
        Some(json!({
            "output_path": hgn_out.display().to_string(),
            "patches": [],
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        err_body["message"]
            .as_str()
            .unwrap_or("")
            .contains("SafeTensors"),
        "unexpected error: {err_body}"
    );
    state_hgn.shutdown_all().await;
}
