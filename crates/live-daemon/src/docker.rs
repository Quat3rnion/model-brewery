use crate::protocol::{
    CheckpointFormat, ContainerInfo, DEFAULT_ISOLATED_PORT, LaunchIsolatedRequest,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    future::Future,
    io::ErrorKind,
    path::{Component, Path},
    pin::Pin,
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex,
};
use uuid::Uuid;

pub const EMBEDDED_PROBE: &str = include_str!("../../../tools/live_probe.py");
const DOCKER_BIN: &str = "/usr/bin/docker";
const GIB: u64 = 1024 * 1024 * 1024;
pub const PROBE_BOOTSTRAP: &str = "import base64,sys;sys.argv=['live_probe.py','--stdio'];src=base64.b64decode(sys.stdin.readline().strip()).decode('utf-8');exec(compile(src,'live_probe.py','exec'),{'__name__':'__main__'})";
const KNOWN_ENGINES: &[&str] = &[
    "flash_serve",
    "flash_serve-dense27",
    "flash_serve-qwen4a3",
    "flash_serve-loom",
];

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone)]
pub struct ProbeCallError {
    pub code: String,
    pub message: String,
}

impl std::fmt::Display for ProbeCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ProbeCallError {}

#[derive(Debug, Clone)]
pub struct HttpRawResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

pub trait GpuLockHandle: Send + Sync {}

pub trait ProbeTransport: Send + Sync {
    fn call(&self, op: &str, params: Value) -> BoxFuture<'_, Result<Value, ProbeCallError>>;
    fn close(&self) -> BoxFuture<'_, Result<()>>;
}

pub trait DockerRuntime: Send + Sync {
    fn gpu_lock_enabled(&self) -> bool {
        true
    }
    fn list_halogen_containers(
        &self,
        allowed_prefix: &str,
    ) -> BoxFuture<'_, Result<Vec<ContainerInfo>>>;
    fn inspect_container(
        &self,
        id: &str,
        allowed_prefix: &str,
    ) -> BoxFuture<'_, Result<ContainerInfo>>;
    fn start_attach_probe(
        &self,
        target: &ContainerInfo,
        probe_image: &str,
    ) -> BoxFuture<'_, Result<Arc<dyn ProbeTransport>>>;
    fn create_and_start_isolated(
        &self,
        req: &LaunchIsolatedRequest,
        image_id: &str,
    ) -> BoxFuture<'_, Result<(ContainerInfo, Arc<dyn ProbeTransport>)>>;
    fn remove_container(&self, container_id: &str) -> BoxFuture<'_, Result<()>>;
    fn acquire_gpu_lock(&self, purpose: &str) -> BoxFuture<'_, Result<Box<dyn GpuLockHandle>>>;
    fn check_ram_headroom(&self, checkpoint_path: &Path) -> BoxFuture<'_, Result<u64>>;
    fn direct_http(
        &self,
        port: u16,
        method: &str,
        path: &str,
        headers: &[(String, String)],
        body: &[u8],
        timeout: Duration,
    ) -> BoxFuture<'_, Result<HttpRawResponse>>;
}

pub fn is_pinned_image_id(image: &str) -> bool {
    let Some(hex) = image.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn validate_bind_source(path: &str) -> Result<()> {
    ensure!(
        !path.is_empty()
            && !path.contains([',', '"', '\r', '\n', '\0'])
            && Path::new(path).is_absolute()
            && !Path::new(path)
                .components()
                .any(|c| matches!(c, Component::ParentDir)),
        "invalid Docker bind source path"
    );
    Ok(())
}

fn validate_container_ref(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && name.len() <= 128
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
        "invalid container identifier"
    );
    Ok(())
}

/// Build arguments for the tightly scoped read-only attach probe sidecar.
pub fn build_sidecar_args(
    target_container: &str,
    probe_image: &str,
    checkpoint_host_path: &str,
    checkpoint_mount_dst: &str,
) -> Result<Vec<String>> {
    validate_container_ref(target_container)?;
    ensure!(
        is_pinned_image_id(probe_image),
        "probe image must be a pinned sha256:<64 lowercase hex> image ID"
    );
    validate_bind_source(checkpoint_host_path)?;
    validate_bind_source(checkpoint_mount_dst)?;
    Ok(vec![
        "run".into(),
        "-i".into(),
        "--rm".into(),
        "--init".into(),
        "--network=none".into(),
        "--read-only".into(),
        "--pids-limit=64".into(),
        format!("--pid=container:{target_container}"),
        "--cap-drop=ALL".into(),
        "--cap-add=SYS_PTRACE".into(),
        "--security-opt=seccomp=unconfined".into(),
        "--mount".into(),
        format!("type=bind,src={checkpoint_host_path},dst={checkpoint_mount_dst},readonly"),
        "--entrypoint=python3".into(),
        probe_image.into(),
        "-I".into(),
        "-c".into(),
        PROBE_BOOTSTRAP.into(),
    ])
}

/// Build `docker create` arguments for an isolated, network-none Halogen container.
pub fn build_isolated_create_args(
    req: &LaunchIsolatedRequest,
    image_id: &str,
    mem_limit_bytes: Option<u64>,
) -> Result<Vec<String>> {
    ensure!(
        is_pinned_image_id(image_id),
        "BREWERY_HALOGEN_IMAGE_ID must be a pinned sha256:<64 lowercase hex> image ID"
    );
    validate_bind_source(&req.checkpoint_path)?;
    let mut args = vec![
        "create".into(),
        "--pull=never".into(),
        "--network=none".into(),
        "--init".into(),
        "--ipc=private".into(),
        "--restart=no".into(),
        "--oom-score-adj=500".into(),
        "--pids-limit=512".into(),
        "--device=/dev/kfd".into(),
        "--device=/dev/dri".into(),
        "--group-add=video".into(),
        "--cap-drop=ALL".into(),
        "--cap-add=SYS_PTRACE".into(),
        "--security-opt=seccomp=unconfined".into(),
    ];

    for env in [
        "HALOGEN_PROMPT_CACHE=0",
        "HALOGEN_CACHE_DIR=",
        "HALOGEN_DOWNLOAD=",
        "HF_HUB_OFFLINE=1",
        "HALOGEN_BIND=127.0.0.1",
    ] {
        args.push("--env".into());
        args.push(env.into());
    }
    args.push("--env".into());
    args.push(format!("HALOGEN_API_PORT={DEFAULT_ISOLATED_PORT}"));

    match req.checkpoint_format {
        CheckpointFormat::Hgn => {
            let ctx = req.ctx_size.unwrap_or(4096);
            ensure!((128..=131_072).contains(&ctx), "ctx_size out of range");
            args.push("--env".into());
            args.push("HALOGEN_CHECKPOINT=/brewery-checkpoint.hgn".into());
            args.push("--env".into());
            args.push("HALOGEN_KV_SLOTS=1".into());
            args.push("--env".into());
            args.push(format!("HALOGEN_CTX={ctx}"));
            args.push("--mount".into());
            args.push(format!(
                "type=bind,src={},dst=/brewery-checkpoint.hgn,readonly",
                req.checkpoint_path
            ));
            if let Some(lookup) = &req.lookup_path {
                validate_bind_source(lookup)?;
                args.push("--env".into());
                args.push("HALOGEN_NGRAM_TABLE=/brewery-lookup.hgn".into());
                args.push("--mount".into());
                args.push(format!(
                    "type=bind,src={lookup},dst=/brewery-lookup.hgn,readonly"
                ));
            }
            if let Some(vision) = &req.vision_path {
                validate_bind_source(vision)?;
                args.push("--env".into());
                args.push("HALOGEN_VISION_TOWER=/brewery-vision.hgn".into());
                args.push("--mount".into());
                args.push(format!(
                    "type=bind,src={vision},dst=/brewery-vision.hgn,readonly"
                ));
            }
            if let Some(tok_dir) = &req.tokenizer_dir {
                validate_bind_source(tok_dir)?;
                args.push("--env".into());
                args.push("HALOGEN_TOKENIZER=/brewery-tokenizer".into());
                args.push("--mount".into());
                args.push(format!(
                    "type=bind,src={tok_dir},dst=/brewery-tokenizer,readonly"
                ));
            }
            if let Some(max_tok) = req.max_tokens {
                ensure!((1..=32_768).contains(&max_tok), "max_tokens out of range");
                args.push("--env".into());
                args.push(format!("HALOGEN_MAX_TOK={max_tok}"));
            }
        }
        CheckpointFormat::Loom => {
            let preset = req.preset.as_deref().unwrap_or("chat");
            ensure!(
                !preset.is_empty()
                    && preset.len() <= 64
                    && preset
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
                "invalid Loom preset name"
            );
            args.push("--env".into());
            args.push("HALOGEN_CHECKPOINT=/model".into());
            args.push("--env".into());
            args.push(format!("HALOGEN_LOOM_PRESET={preset}"));
            args.push("--env".into());
            args.push("HALOGEN_LOOM_MODE=native".into());
            args.push("--env".into());
            args.push("HALOGEN_KV_SLOTS=2".into());
            args.push("--mount".into());
            args.push(format!(
                "type=bind,src={},dst=/model,readonly",
                req.checkpoint_path
            ));
        }
    }

    if let Some(limit) = mem_limit_bytes {
        args.push("--memory".into());
        args.push(limit.to_string());
        args.push("--memory-swap".into());
        args.push(limit.to_string());
    }
    args.push(image_id.into());
    Ok(args)
}

/// Parse one element of `docker inspect` JSON into `ContainerInfo` if it matches
/// a Halogen container and optional `allowed_prefix`.
pub fn parse_inspect_json(value: &Value, allowed_prefix: &str) -> Option<ContainerInfo> {
    let id = value.get("Id")?.as_str()?.to_owned();
    let raw_name = value.get("Name")?.as_str()?;
    let name = raw_name.strip_prefix('/').unwrap_or(raw_name).to_owned();
    if !allowed_prefix.is_empty() && !name.starts_with(allowed_prefix) {
        return None;
    }
    let image = value
        .get("Config")
        .and_then(|c| c.get("Image"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();
    let status = value
        .get("State")
        .and_then(|s| s.get("Status"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_owned();

    let mut env_map = BTreeMap::new();
    if let Some(envs) = value
        .get("Config")
        .and_then(|c| c.get("Env"))
        .and_then(|v| v.as_array())
    {
        for entry in envs {
            if let Some(s) = entry.as_str()
                && let Some((k, v)) = s.split_once('=')
            {
                env_map.insert(k.to_owned(), v.to_owned());
            }
        }
    }

    let container_cp = env_map.get("HALOGEN_CHECKPOINT").map(String::as_str);
    let looks_halogen = container_cp.is_some()
        || image.to_lowercase().contains("halogen")
        || name.to_lowercase().contains("halogen")
        || KNOWN_ENGINES.iter().any(|e| name.contains(e));
    if !looks_halogen {
        return None;
    }

    let mut host_cp = container_cp.unwrap_or("").to_owned();
    if let Some(cp_dst) = container_cp
        && let Some(mounts) = value.get("Mounts").and_then(|m| m.as_array())
    {
        let mut best: Option<(usize, String)> = None;
        for mount in mounts {
            let Some(dst) = mount.get("Destination").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(src) = mount.get("Source").and_then(|v| v.as_str()) else {
                continue;
            };
            let exact = cp_dst == dst;
            let prefix = cp_dst
                .strip_prefix(dst)
                .is_some_and(|rest| rest.starts_with('/'));
            if exact || prefix {
                let score = dst.len();
                if best.as_ref().is_none_or(|(b, _)| score > *b) {
                    let mapped = if exact {
                        src.to_owned()
                    } else {
                        let suffix = cp_dst.strip_prefix(dst).unwrap_or("");
                        format!("{}{}", src.trim_end_matches('/'), suffix)
                    };
                    best = Some((score, mapped));
                }
            }
        }
        if let Some((_, mapped)) = best {
            host_cp = mapped;
        }
    }

    let is_loom = env_map.contains_key("HALOGEN_LOOM_MODE")
        || env_map.contains_key("HALOGEN_LOOM_PRESET")
        || container_cp == Some("/model")
        || (!host_cp.is_empty() && !host_cp.ends_with(".hgn") && !host_cp.ends_with(".gguf"));
    let checkpoint_format = if is_loom {
        CheckpointFormat::Loom
    } else {
        CheckpointFormat::Hgn
    };
    let engine_kind = if is_loom {
        "flash_serve-loom".into()
    } else {
        "flash_serve".into()
    };

    let prompt_cache_mode = env_map
        .get("HALOGEN_PROMPT_CACHE")
        .cloned()
        .unwrap_or_else(|| "unset".into());
    let cache_dir_set = env_map
        .get("HALOGEN_CACHE_DIR")
        .is_some_and(|v| !v.trim().is_empty());
    let api_port = env_map
        .get("HALOGEN_API_PORT")
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(DEFAULT_ISOLATED_PORT);

    Some(ContainerInfo {
        id,
        name,
        image,
        status,
        engine_kind,
        checkpoint_path: host_cp,
        checkpoint_format,
        prompt_cache_mode,
        cache_dir_set,
        api_port,
    })
}

struct StdioInner {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

pub struct StdioProbe {
    inner: Mutex<StdioInner>,
}

impl StdioProbe {
    pub async fn spawn(mut cmd: Command) -> Result<Self> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("spawn live probe subprocess")?;
        let mut stdin = child.stdin.take().context("missing probe stdin")?;
        let stdout = child.stdout.take().context("missing probe stdout")?;
        let encoded = B64.encode(EMBEDDED_PROBE.as_bytes());
        stdin.write_all(encoded.as_bytes()).await?;
        stdin.write_all(b"\n").await?;
        stdin.flush().await?;
        Ok(Self {
            inner: Mutex::new(StdioInner {
                child,
                stdin,
                stdout: BufReader::new(stdout),
                next_id: 1,
            }),
        })
    }
}

impl ProbeTransport for StdioProbe {
    fn call(&self, op: &str, params: Value) -> BoxFuture<'_, Result<Value, ProbeCallError>> {
        let op = op.to_owned();
        Box::pin(async move {
            const MAX_STALE_REPLIES: usize = 32;
            let mut inner = self.inner.lock().await;
            let req_num = inner.next_id;
            let id = format!("r{req_num}");
            inner.next_id += 1;
            let req_line = serde_json::to_string(&json!({
                "id": id,
                "op": op,
                "params": params,
            }))
            .map_err(|e| ProbeCallError {
                code: "serialize_error".into(),
                message: e.to_string(),
            })?;
            inner
                .stdin
                .write_all(req_line.as_bytes())
                .await
                .map_err(|e| ProbeCallError {
                    code: "probe_io".into(),
                    message: e.to_string(),
                })?;
            inner
                .stdin
                .write_all(b"\n")
                .await
                .map_err(|e| ProbeCallError {
                    code: "probe_io".into(),
                    message: e.to_string(),
                })?;
            inner.stdin.flush().await.map_err(|e| ProbeCallError {
                code: "probe_io".into(),
                message: e.to_string(),
            })?;
            let mut skipped = 0usize;
            let resp: Value =
                loop {
                    let mut resp_line = String::new();
                    let n = inner.stdout.read_line(&mut resp_line).await.map_err(|e| {
                        ProbeCallError {
                            code: "probe_io".into(),
                            message: e.to_string(),
                        }
                    })?;
                    if n == 0 {
                        return Err(ProbeCallError {
                            code: "probe_exited".into(),
                            message: "live probe exited before replying".into(),
                        });
                    }
                    let parsed: Value =
                        serde_json::from_str(&resp_line).map_err(|e| ProbeCallError {
                            code: "invalid_probe_reply".into(),
                            message: e.to_string(),
                        })?;
                    let resp_id = parsed.get("id").and_then(Value::as_str);
                    if resp_id == Some(id.as_str()) {
                        break parsed;
                    }
                    // Discard stale replies left in the stdout pipe by a previously timed-out or
                    // cancelled request (strictly older `r<k>` IDs) instead of desyncing framing.
                    let is_older = resp_id
                        .and_then(|s| s.strip_prefix('r'))
                        .and_then(|s| s.parse::<u64>().ok())
                        .is_some_and(|k| k < req_num);
                    if is_older && skipped < MAX_STALE_REPLIES {
                        skipped += 1;
                        continue;
                    }
                    return Err(ProbeCallError {
                        code: "invalid_probe_reply".into(),
                        message: format!(
                            "probe reply id mismatch: expected {id}, got {}",
                            resp_id.unwrap_or("<missing>")
                        ),
                    });
                };
            if resp.get("ok").and_then(Value::as_bool) == Some(true) {
                Ok(resp.get("result").cloned().unwrap_or(Value::Null))
            } else {
                let err = resp.get("error");
                Err(ProbeCallError {
                    code: err
                        .and_then(|e| e.get("code"))
                        .and_then(Value::as_str)
                        .unwrap_or("probe_error")
                        .to_owned(),
                    message: err
                        .and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .unwrap_or("probe operation failed")
                        .to_owned(),
                })
            }
        })
    }

    fn close(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            let mut inner = self.inner.lock().await;
            let _ = inner.stdin.shutdown().await;
            let _ = tokio::time::timeout(Duration::from_secs(2), inner.child.wait()).await;
            let _ = inner.child.kill().await;
            let _ = inner.child.wait().await;
            Ok(())
        })
    }
}

struct ResourceQueueLock {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
}

impl GpuLockHandle for ResourceQueueLock {}

impl Drop for ResourceQueueLock {
    fn drop(&mut self) {
        // Close stdin first so `cat` exits on EOF and resource-queue releases cleanly.
        drop(self.stdin.take());
        let Some(mut child) = self.child.take() else {
            return;
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
        // Only escalate if EOF exit did not finish within the grace window, then reap.
        let _ = child.start_kill();
        let kill_deadline = std::time::Instant::now() + Duration::from_millis(500);
        while std::time::Instant::now() < kill_deadline {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}

pub struct SystemDockerRuntime {
    resource_queue_bin: Option<std::path::PathBuf>,
    http: reqwest::Client,
}

impl SystemDockerRuntime {
    pub fn new(resource_queue_bin: Option<std::path::PathBuf>) -> Result<Self> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .context("build loopback HTTP client")?;
        Ok(Self {
            resource_queue_bin,
            http,
        })
    }

    fn docker_cmd() -> Command {
        let mut cmd = Command::new(DOCKER_BIN);
        cmd.env_clear()
            .args(["--host", "unix:///var/run/docker.sock"]);
        cmd
    }

    async fn docker_output(args: &[String], timeout: Duration) -> Result<String> {
        let mut cmd = Self::docker_cmd();
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let output = tokio::time::timeout(timeout, cmd.output())
            .await
            .context("docker command timed out")??;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "docker {} failed ({}): {}",
                args.first().map(String::as_str).unwrap_or(""),
                output.status,
                stderr.trim()
            );
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }
}

fn dir_size(path: &Path) -> Result<u64> {
    let meta = fs::symlink_metadata(path)?;
    if meta.is_file() {
        return Ok(meta.len());
    }
    if meta.is_dir() {
        let mut total = 0u64;
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let sub = entry.path();
            if fs::symlink_metadata(&sub)?.file_type().is_symlink() {
                continue;
            }
            total = total
                .checked_add(dir_size(&sub)?)
                .context("checkpoint size overflow")?;
        }
        return Ok(total);
    }
    Ok(0)
}

impl DockerRuntime for SystemDockerRuntime {
    fn gpu_lock_enabled(&self) -> bool {
        self.resource_queue_bin.is_some()
    }

    fn list_halogen_containers(
        &self,
        allowed_prefix: &str,
    ) -> BoxFuture<'_, Result<Vec<ContainerInfo>>> {
        let prefix = allowed_prefix.to_owned();
        Box::pin(async move {
            let ps =
                Self::docker_output(&["ps".into(), "-q".into()], Duration::from_secs(10)).await?;
            let ids: Vec<String> = ps
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if ids.is_empty() {
                return Ok(Vec::new());
            }
            let mut args = vec!["inspect".into()];
            args.extend(ids);
            let raw = Self::docker_output(&args, Duration::from_secs(15)).await?;
            let list: Vec<Value> = serde_json::from_str(&raw)?;
            Ok(list
                .iter()
                .filter_map(|item| parse_inspect_json(item, &prefix))
                .collect())
        })
    }

    fn inspect_container(
        &self,
        id: &str,
        allowed_prefix: &str,
    ) -> BoxFuture<'_, Result<ContainerInfo>> {
        let id = id.to_owned();
        let prefix = allowed_prefix.to_owned();
        Box::pin(async move {
            validate_container_ref(&id)?;
            let raw = Self::docker_output(&["inspect".into(), id.clone()], Duration::from_secs(10))
                .await?;
            let list: Vec<Value> = serde_json::from_str(&raw)?;
            let first = list.first().context("empty docker inspect output")?;
            parse_inspect_json(first, &prefix)
                .ok_or_else(|| anyhow!("container {id} is not an allowed Halogen container"))
        })
    }

    fn start_attach_probe(
        &self,
        target: &ContainerInfo,
        probe_image: &str,
    ) -> BoxFuture<'_, Result<Arc<dyn ProbeTransport>>> {
        let target_id = target.id.clone();
        let cp = target.checkpoint_path.clone();
        let probe_image = probe_image.to_owned();
        Box::pin(async move {
            let args = build_sidecar_args(&target_id, &probe_image, &cp, &cp)?;
            let mut cmd = Self::docker_cmd();
            cmd.args(args);
            let probe = StdioProbe::spawn(cmd).await?;
            Ok(Arc::new(probe) as Arc<dyn ProbeTransport>)
        })
    }

    fn create_and_start_isolated(
        &self,
        req: &LaunchIsolatedRequest,
        image_id: &str,
    ) -> BoxFuture<'_, Result<(ContainerInfo, Arc<dyn ProbeTransport>)>> {
        let req = req.clone();
        let image_id = image_id.to_owned();
        Box::pin(async move {
            let available = self
                .check_ram_headroom(Path::new(&req.checkpoint_path))
                .await?;
            let limit = available.saturating_sub(8 * GIB);
            let create_args = build_isolated_create_args(&req, &image_id, Some(limit))?;
            let created = Self::docker_output(&create_args, Duration::from_secs(20)).await?;
            let cid = created.trim().to_owned();
            if let Err(err) =
                Self::docker_output(&["start".into(), cid.clone()], Duration::from_secs(20)).await
            {
                let _ =
                    Self::docker_output(&["rm".into(), "-f".into(), cid], Duration::from_secs(15))
                        .await;
                return Err(err);
            }
            let mut cmd = Self::docker_cmd();
            cmd.args(["exec", "-i", &cid, "python3", "-I", "-c", PROBE_BOOTSTRAP]);
            let probe = match StdioProbe::spawn(cmd).await {
                Ok(p) => p,
                Err(err) => {
                    let _ = Self::docker_output(
                        &["rm".into(), "-f".into(), cid],
                        Duration::from_secs(15),
                    )
                    .await;
                    return Err(err);
                }
            };
            let info = ContainerInfo {
                id: cid.clone(),
                name: format!("brewery-live-{}", &cid[..cid.len().min(12)]),
                image: image_id,
                status: "running".into(),
                engine_kind: match req.checkpoint_format {
                    CheckpointFormat::Hgn => "flash_serve".into(),
                    CheckpointFormat::Loom => "flash_serve-loom".into(),
                },
                checkpoint_path: req.checkpoint_path,
                checkpoint_format: req.checkpoint_format,
                prompt_cache_mode: "0".into(),
                cache_dir_set: false,
                api_port: DEFAULT_ISOLATED_PORT,
            };
            Ok((info, Arc::new(probe) as Arc<dyn ProbeTransport>))
        })
    }

    fn remove_container(&self, container_id: &str) -> BoxFuture<'_, Result<()>> {
        let cid = container_id.to_owned();
        Box::pin(async move {
            validate_container_ref(&cid)?;
            let _ = Self::docker_output(&["rm".into(), "-f".into(), cid], Duration::from_secs(30))
                .await?;
            Ok(())
        })
    }

    fn acquire_gpu_lock(&self, purpose: &str) -> BoxFuture<'_, Result<Box<dyn GpuLockHandle>>> {
        let rq = self.resource_queue_bin.clone();
        let purpose = purpose.to_owned();
        Box::pin(async move {
            let Some(bin) = rq else {
                bail!(
                    "gpu_lock_unconfigured: configure BREWERY_RESOURCE_QUEUE_BIN before live writes or isolated launches"
                );
            };
            let holder = format!("brewery-live-{}", Uuid::new_v4().simple());
            let mut cmd = Command::new(&bin);
            cmd.args([
                "run",
                "--resource",
                "gpu",
                "--holder",
                &holder,
                "--flock",
                "gpu",
                "--exclusive",
                "--max-hold",
                "3600",
                "--wait",
                "10",
                "--purpose",
                &purpose,
                "--",
                "sh",
                "-c",
                "echo READY; cat",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
            let mut child = cmd.spawn().context("spawn resource-queue")?;
            let stdin = child.stdin.take().context("missing resource-queue stdin")?;
            let stdout = child
                .stdout
                .take()
                .context("missing resource-queue stdout")?;
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            let got =
                tokio::time::timeout(Duration::from_secs(15), reader.read_line(&mut line)).await;
            match got {
                Ok(Ok(n)) if n > 0 && line.trim() == "READY" => Ok(Box::new(ResourceQueueLock {
                    child: Some(child),
                    stdin: Some(stdin),
                })
                    as Box<dyn GpuLockHandle>),
                _ => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    bail!("gpu_busy: failed to acquire exclusive resource-queue GPU lock");
                }
            }
        })
    }

    fn check_ram_headroom(&self, checkpoint_path: &Path) -> BoxFuture<'_, Result<u64>> {
        let cp = checkpoint_path.to_path_buf();
        Box::pin(async move {
            let info = fs::read_to_string("/proc/meminfo").context("read /proc/meminfo")?;
            let available = info
                .lines()
                .find_map(|line| line.strip_prefix("MemAvailable:"))
                .and_then(|line| line.split_whitespace().next())
                .context("cannot determine host MemAvailable")?
                .parse::<u64>()?
                .checked_mul(1024)
                .context("invalid MemAvailable")?;
            let cp_bytes = dir_size(&cp)?;
            let required = cp_bytes
                .checked_add(12 * GIB)
                .context("RAM requirement overflow")?;
            ensure!(
                available >= required,
                "insufficient_ram: {available} bytes available, need at least {required}"
            );
            Ok(available)
        })
    }

    fn direct_http(
        &self,
        port: u16,
        method: &str,
        path: &str,
        headers: &[(String, String)],
        body: &[u8],
        timeout: Duration,
    ) -> BoxFuture<'_, Result<HttpRawResponse>> {
        let http = self.http.clone();
        let method = method.to_owned();
        let path = path.to_owned();
        let headers = headers.to_vec();
        let body = body.to_vec();
        Box::pin(async move {
            ensure!(path.starts_with('/'), "proxy path must start with '/'");
            let verb =
                reqwest::Method::from_bytes(method.as_bytes()).context("invalid HTTP method")?;
            let url = format!("http://127.0.0.1:{port}{path}");
            let mut req = http.request(verb, url).timeout(timeout);
            for (k, v) in headers {
                req = req.header(k, v);
            }
            if !body.is_empty() {
                req = req.body(body);
            }
            let resp = req
                .send()
                .await
                .context("loopback Halogen HTTP request failed")?;
            let status = resp.status().as_u16();
            let mut out_headers = BTreeMap::new();
            for (k, v) in resp.headers() {
                if let Ok(val) = v.to_str() {
                    out_headers.insert(k.as_str().to_owned(), val.to_owned());
                }
            }
            let resp_bytes = resp.bytes().await?.to_vec();
            Ok(HttpRawResponse {
                status,
                headers: out_headers,
                body: resp_bytes,
            })
        })
    }
}

pub fn ensure_private_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        match fs::create_dir_all(parent) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn validates_image_ids_bind_sources_and_hgn_optional_mounts() {
        let valid_img = "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
        assert!(is_pinned_image_id(valid_img));
        assert!(!is_pinned_image_id("sha256:CCCC"));
        assert!(!is_pinned_image_id("latest"));
        assert!(validate_bind_source("relative/path").is_err());
        assert!(validate_bind_source("/models/bad,comma").is_err());
        assert!(validate_bind_source("/models/../escape").is_err());
        assert!(build_sidecar_args("bad name", valid_img, "/m", "/m").is_err());
        assert!(build_sidecar_args("ok", "unpinned", "/m", "/m").is_err());

        let args = build_isolated_create_args(
            &LaunchIsolatedRequest {
                checkpoint_path: "/models/m.hgn".into(),
                checkpoint_format: CheckpointFormat::Hgn,
                image_id: Some(valid_img.into()),
                preset: None,
                lookup_path: Some("/models/lookup.hgn".into()),
                vision_path: Some("/models/vision.hgn".into()),
                tokenizer_dir: Some("/models/tok".into()),
                ctx_size: Some(8192),
                max_tokens: Some(512),
                lease_ttl_secs: None,
                startup_timeout_secs: None,
            },
            valid_img,
            Some(16 * GIB),
        )
        .unwrap();
        for flag in [
            "HALOGEN_NGRAM_TABLE=/brewery-lookup.hgn",
            "HALOGEN_VISION_TOWER=/brewery-vision.hgn",
            "HALOGEN_TOKENIZER=/brewery-tokenizer",
            "HALOGEN_MAX_TOK=512",
            "HALOGEN_CTX=8192",
            "--memory",
            "--memory-swap",
        ] {
            assert!(args.iter().any(|a| a == flag), "missing {flag}");
        }
    }

    #[test]
    fn parse_inspect_filters_prefix_and_maps_nested_mount() {
        let non_halogen = json!({
            "Id": "1",
            "Name": "/redis",
            "Config": {"Image": "redis:7", "Env": []},
            "State": {"Status": "running"},
            "Mounts": []
        });
        assert!(parse_inspect_json(&non_halogen, "").is_none());

        let nested = json!({
            "Id": "2",
            "Name": "/halogen-prod",
            "Config": {
                "Image": "halogen:test",
                "Env": ["HALOGEN_CHECKPOINT=/data/sub/model.hgn", "HALOGEN_CACHE_DIR=/cache"]
            },
            "State": {"Status": "running"},
            "Mounts": [{"Source": "/srv/models", "Destination": "/data"}]
        });
        assert!(parse_inspect_json(&nested, "other-").is_none());
        let parsed = parse_inspect_json(&nested, "halogen-").unwrap();
        assert_eq!(parsed.checkpoint_path, "/srv/models/sub/model.hgn");
        assert_eq!(parsed.checkpoint_format, CheckpointFormat::Hgn);
        assert_eq!(parsed.prompt_cache_mode, "unset");
        assert!(parsed.cache_dir_set);
    }

    #[tokio::test]
    async fn system_runtime_ram_headroom_gpu_lock_and_direct_http() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("tiny.hgn");
        fs::write(&file, [0u8; 64]).unwrap();
        assert_eq!(dir_size(dir.path()).unwrap(), 64);

        let rt = SystemDockerRuntime::new(None).unwrap();
        assert!(!rt.gpu_lock_enabled());
        assert!(rt.acquire_gpu_lock("test").await.is_err());
        match rt.check_ram_headroom(&file).await {
            Ok(avail) => assert!(avail > 0),
            Err(err) => assert!(
                err.to_string().contains("insufficient_ram"),
                "unexpected ram headroom error: {err}"
            ),
        }

        // Fake resource-queue script returning READY and writing a marker on clean EOF.
        let marker = dir.path().join("rq-clean-eof");
        let ok_rq = dir.path().join("rq-ok.sh");
        fs::write(
            &ok_rq,
            format!(
                "#!/bin/sh\necho READY\ncat >/dev/null\ntouch {}\n",
                marker.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&ok_rq, fs::Permissions::from_mode(0o755)).unwrap();
        let rt_ok = SystemDockerRuntime::new(Some(ok_rq)).unwrap();
        assert!(rt_ok.gpu_lock_enabled());
        let lock = rt_ok.acquire_gpu_lock("unit-test").await.unwrap();
        drop(lock);
        assert!(
            marker.exists(),
            "expected clean EOF exit before drop returned"
        );

        // Fake resource-queue script failing to acquire.
        let fail_rq = dir.path().join("rq-fail.sh");
        fs::write(&fail_rq, "#!/bin/sh\nexit 1\n").unwrap();
        fs::set_permissions(&fail_rq, fs::Permissions::from_mode(0o755)).unwrap();
        let rt_fail = SystemDockerRuntime::new(Some(fail_rq)).unwrap();
        assert!(rt_fail.acquire_gpu_lock("unit-test").await.is_err());

        // Loopback HTTP server for direct_http.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await.unwrap();
            sock.write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 15\r\nconnection: close\r\n\r\n{\"status\":\"ok\"}",
            )
            .await
            .unwrap();
        });
        let resp = rt
            .direct_http(
                port,
                "GET",
                "/health",
                &[("x-test".into(), "1".into())],
                &[],
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        srv.await.unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, br#"{"status":"ok"}"#);
        assert!(
            rt.direct_http(port, "GET", "no-slash", &[], &[], Duration::from_secs(1))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn stdio_probe_surfaces_structured_errors_and_exit() {
        let mut cmd = Command::new("python3");
        cmd.args(["-I", "-c", PROBE_BOOTSTRAP]);
        let probe = StdioProbe::spawn(cmd).await.unwrap();
        let err = probe.call("nonexistent_op", json!({})).await.unwrap_err();
        assert_eq!(err.code, "unknown_op");
        probe.close().await.unwrap();
    }

    #[tokio::test]
    async fn stdio_probe_skips_stale_reply_ids_until_matching_id() {
        let script = r#"import json, sys
sys.stdin.readline()
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"id": "r0", "ok": True, "result": {"stale": True}}), flush=True)
    print(json.dumps({"id": req["id"], "ok": True, "result": {"matched": req["id"]}}), flush=True)
"#;
        let mut cmd = Command::new("python3");
        cmd.args(["-I", "-c", script]);
        let probe = StdioProbe::spawn(cmd).await.unwrap();
        let res = probe.call("ping", json!({})).await.unwrap();
        assert_eq!(res["matched"], "r1");
        probe.close().await.unwrap();
    }

    #[tokio::test]
    async fn stdio_probe_rejects_mismatched_reply_id_invalid_json_and_eof() {
        let mismatch_script = r#"import json, sys
sys.stdin.readline()
for line in sys.stdin:
    print(json.dumps({"id": "r99", "ok": True, "result": {}}), flush=True)
"#;
        let mut cmd = Command::new("python3");
        cmd.args(["-I", "-c", mismatch_script]);
        let probe = StdioProbe::spawn(cmd).await.unwrap();
        let err = probe.call("ping", json!({})).await.unwrap_err();
        assert_eq!(err.code, "invalid_probe_reply");
        assert!(err.message.contains("probe reply id mismatch"));
        probe.close().await.unwrap();

        let bad_json_script = r#"import sys
sys.stdin.readline()
for line in sys.stdin:
    print("not-json", flush=True)
"#;
        let mut cmd = Command::new("python3");
        cmd.args(["-I", "-c", bad_json_script]);
        let probe = StdioProbe::spawn(cmd).await.unwrap();
        let err = probe.call("ping", json!({})).await.unwrap_err();
        assert_eq!(err.code, "invalid_probe_reply");
        probe.close().await.unwrap();

        let eof_script = r#"import sys
sys.stdin.readline()
sys.stdin.readline()
"#;
        let mut cmd = Command::new("python3");
        cmd.args(["-I", "-c", eof_script]);
        let probe = StdioProbe::spawn(cmd).await.unwrap();
        let err = probe.call("ping", json!({})).await.unwrap_err();
        assert_eq!(err.code, "probe_exited");
        probe.close().await.unwrap();
    }
}
