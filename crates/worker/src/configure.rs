//! Controller settings on top of this installation: build the configuration of
//! one configured request and check its tools and folders on this host.
use super::*;
use brewery_worker::worker_settings::{
    self, Baseline, Effective, Invalid, Lane, NOT_A_PATH, Overrides, Settings, ToolChoice, ToolId,
    ToolState, ToolTarget,
};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

/// A refused override points here, so that the work that needs it fails and
/// never falls back to the installed value.
const UNAVAILABLE: &str = "/dev/null/brewery-unavailable";
const TOOL_LIMIT: u64 = 4 << 30;
const VERSION_TIME: Duration = Duration::from_secs(3);
/// All version probes of one request. The controller waits 30 s.
const VERSION_BUDGET: Duration = Duration::from_secs(12);
const CPU_THREADS: &str = "BREWERY_CPU_THREADS";

/// What a configured job record keeps.
#[derive(Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub settings: Settings,
    pub effective: Effective,
}

pub struct Applied {
    pub snapshot: Snapshot,
    /// The installation limits, and the machine where it sets none.
    pub limits: resources::Bounds,
}

impl Applied {
    /// A number that the settings set. A baseline value gives nothing.
    pub fn value(&self, name: &str) -> Option<u64> {
        self.snapshot
            .effective
            .values
            .get(name)
            .filter(|v| v.source != worker_settings::Source::Baseline)
            .and_then(|v| v.value.as_u64())
    }

    /// An override that this host refused.
    pub fn unavailable(&self) -> bool {
        let overrides = &self.snapshot.settings.overrides;
        let effective = &self.snapshot.effective;
        overrides
            .tools
            .iter()
            .flatten()
            .any(|(id, _)| effective.tools.get(id).is_some_and(|t| !t.ok))
            || overrides.directories.as_ref().is_some_and(|requested| {
                effective
                    .directories
                    .iter()
                    .any(|d| !d.ok && requested.contains(&d.path))
            })
    }
}

fn machine(cfg: &Config) -> resources::Bounds {
    let cpus = std::thread::available_parallelism().map_or(1, usize::from) as u64;
    let ram = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("MemTotal:"))?
                .split_ascii_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .map_or(16 << 40, |kib| kib.saturating_mul(1024).min(16 << 40));
    let disk = cfg
        .root
        .ancestors()
        .find_map(|path| fs2::total_space(path).ok())
        .map_or(1 << 50, |bytes| bytes.min(1 << 50));
    let installed = cfg.resource_bounds.unwrap_or_default();
    let range = |max| Some(resources::Range { min: 0, max });
    resources::Bounds {
        concurrency: installed
            .concurrency
            .or(Some(resources::Range { min: 1, max: 16 })),
        cpu_threads: installed.cpu_threads.or(Some(resources::Range {
            min: 1,
            max: cpus.min(64),
        })),
        min_free_ram_bytes: installed.min_free_ram_bytes.or(range(ram)),
        disk_reserve_bytes: installed.disk_reserve_bytes.or(range(disk)),
    }
}

fn baseline(cfg: &Config, limits: resources::Bounds) -> Baseline {
    let mut fields = BTreeMap::new();
    let mut field = |id, path: Option<&PathBuf>| {
        if let Some(path) = path {
            fields.insert(id, path.clone());
        }
    };
    let qsa = cfg.qsa_training.as_ref();
    let publish = cfg.hf_publish.as_ref();
    field(ToolId::Admission, cfg.admission.as_ref());
    field(ToolId::HfGgufBuildQueue, cfg.hf_gguf_build_queue.as_ref());
    field(ToolId::Exl3GpuQueue, cfg.exl3_gpu_queue.as_ref());
    field(ToolId::QsaPython, qsa.map(|q| &q.python));
    field(ToolId::QsaTrainer, qsa.map(|q| &q.trainer));
    field(ToolId::QsaGpuQueue, qsa.map(|q| &q.gpu_queue));
    field(
        ToolId::HgnBuildAdmission,
        cfg.hgn_edit.as_ref().map(|e| &e.build_admission),
    );
    field(ToolId::Hfr, cfg.hf_download.as_ref().map(|d| &d.hfr));
    field(ToolId::PublishPython, publish.map(|p| &p.python));
    field(
        ToolId::GgufSplit,
        publish.and_then(|p| p.gguf_split.as_ref()),
    );
    Baseline {
        root: cfg.root.clone(),
        indexed_scratch_root: cfg.indexed_scratch_root.clone(),
        source_roots: cfg.source_roots.clone(),
        disk_reserve_bytes: cfg.disk_reserve_bytes,
        engine_deadline_secs: cfg.engine_deadline_secs,
        engine_stall_secs: cfg.engine_stall_secs,
        engine_log_cap_bytes: cfg.engine_log_cap_bytes,
        engine_env: cfg.engine_env.clone(),
        fields,
        gguf_split_sha256: publish.and_then(|p| p.gguf_split_sha256.clone()),
        resource_bounds: Some(limits),
        concurrency: None,
        min_free_ram_bytes: None,
    }
}

/// Copy an overlay back. `resource_bounds` stays the installation's.
fn overlay(cfg: &mut Config, out: &Baseline) {
    cfg.source_roots.clone_from(&out.source_roots);
    cfg.disk_reserve_bytes = out.disk_reserve_bytes;
    cfg.engine_deadline_secs = out.engine_deadline_secs;
    cfg.engine_stall_secs = out.engine_stall_secs;
    cfg.engine_log_cap_bytes = out.engine_log_cap_bytes;
    cfg.engine_env.clone_from(&out.engine_env);
    for (&id, path) in &out.fields {
        set_field(cfg, id, path.clone());
    }
    if let Some(publish) = cfg.hf_publish.as_mut() {
        publish.gguf_split_sha256.clone_from(&out.gguf_split_sha256);
    }
}

fn set_field(cfg: &mut Config, id: ToolId, path: PathBuf) {
    match id {
        ToolId::Admission => cfg.admission = Some(path),
        ToolId::HfGgufBuildQueue => cfg.hf_gguf_build_queue = Some(path),
        ToolId::Exl3GpuQueue => cfg.exl3_gpu_queue = Some(path),
        ToolId::QsaPython => cfg
            .qsa_training
            .iter_mut()
            .for_each(|q| q.python = path.clone()),
        ToolId::QsaTrainer => cfg
            .qsa_training
            .iter_mut()
            .for_each(|q| q.trainer = path.clone()),
        ToolId::QsaGpuQueue => cfg
            .qsa_training
            .iter_mut()
            .for_each(|q| q.gpu_queue = path.clone()),
        ToolId::HgnBuildAdmission => cfg
            .hgn_edit
            .iter_mut()
            .for_each(|e| e.build_admission = path.clone()),
        ToolId::Hfr => cfg
            .hf_download
            .iter_mut()
            .for_each(|d| d.hfr = path.clone()),
        ToolId::PublishPython => cfg
            .hf_publish
            .iter_mut()
            .for_each(|p| p.python = path.clone()),
        ToolId::GgufSplit => cfg
            .hf_publish
            .iter_mut()
            .for_each(|p| p.gguf_split = Some(path.clone())),
        _ => unreachable!("an engine_env tool"),
    }
}

fn overlaps(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

fn private_state(cfg: &Config) -> Vec<PathBuf> {
    [
        Some(&cfg.root),
        cfg.indexed_scratch_root.as_ref(),
        cfg.backend_weight_download_root.as_ref(),
        cfg.backend_weight_calibration_root.as_ref(),
        cfg.hf_publish
            .as_ref()
            .and_then(|p| p.scratch_root.as_ref()),
    ]
    .into_iter()
    .flatten()
    .cloned()
    .collect()
}

/// Paths that no model folder can contain or be part of.
fn protected(cfg: &Config, config_path: &Path) -> Vec<PathBuf> {
    let mut paths = private_state(cfg);
    paths.extend(cfg.source_grant_protected.iter().cloned());
    paths.push(cfg.engine.clone());
    paths.push(config_path.into());
    paths.extend(cfg.hgn_edit.as_ref().map(|e| e.grant_key_file.clone()));
    paths.extend(
        cfg.hf_token_path()
            .and_then(Path::parent)
            .map(Path::to_path_buf),
    );
    paths
}

fn check_directory(path: &Path, protected: &[PathBuf]) -> Result<(), &'static str> {
    if !path.canonicalize().is_ok_and(|p| p == path) {
        return Err("the folder does not exist or is not a canonical path");
    }
    if hgn_edit::private_path(path)
        || weight_source::scratch::indexed::private_path(path)
        || protected.iter().any(|p| overlaps(path, p))
    {
        return Err("the folder overlaps private worker state or a protected path");
    }
    fs::read_dir(path)
        .map(|_| ())
        .map_err(|_| "the worker cannot read this folder")
}

fn is_folder_tool(id: ToolId) -> bool {
    use ToolId::*;
    matches!(
        id,
        LlamaCpp
            | Qwen4LlamaCpp
            | Qwen4PythonBase
            | OfflinePythonStdlib
            | HereticRuntime
            | Qwen4ReviewedTokenizer
    ) || worker_settings::tool_name(id).ends_with("_lib_dir")
}

/// Tools that the worker or the engine starts directly.
fn is_program(id: ToolId) -> bool {
    use ToolId::*;
    matches!(
        id,
        WeightEdit
            | WeightTune
            | Converter
            | ComponentConverter
            | CustomConverter
            | ConverterAdmission
            | CompiledProgramPython
            | GgufPython
            | GgufQuantizer
            | GgufRocmfpxQuantizer
            | GgufLlamaServer
            | GgufPerplexity
            | HgnTracePython
            | InspectPython
            | Qwen4Python
            | Qwen4Quantizer
            | Qwen4Imatrix
            | RuntimeEvalPython
            | ScratchChecksRunner
            | StrataPython
            | Admission
            | HfGgufBuildQueue
            | Exl3GpuQueue
            | QsaPython
            | QsaGpuQueue
            | HgnBuildAdmission
            | Hfr
            | PublishPython
            | GgufSplit
    )
}

/// How much validation and hashing `configure::build` performs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildMode {
    /// Full probe: check every tool, capture `--version`, hash `/proc/self/exe`.
    Probe,
    /// Job admission/launch: check overridden tools/directories, hash `/proc/self/exe`.
    Job,
    /// Pre-launch re-verification: re-hash overridden tools without using the in-process cache.
    Recheck,
    /// Pure staging/transfer RPCs (`Plan`, `Write`, `Seal`, `Start`): apply and
    /// validate settings without re-hashing tool binaries or `/proc/self/exe`.
    Staging,
}

type FileCacheKey = (PathBuf, u64, u64, u64, i64, i64, i64, i64);

fn hash_cache() -> &'static Mutex<HashMap<FileCacheKey, String>> {
    static CACHE: OnceLock<Mutex<HashMap<FileCacheKey, String>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn file_sha256_uncached(path: &Path) -> Result<(String, FileCacheKey)> {
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() <= TOOL_LIMIT,
        "not a regular file of at most 4 GiB"
    );
    let mut sha = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let n = match file.read(&mut buffer) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        sha.update(&buffer[..n]);
    }
    let key = (
        path.to_path_buf(),
        meta.dev(),
        meta.ino(),
        meta.len(),
        meta.mtime(),
        meta.mtime_nsec(),
        meta.ctime(),
        meta.ctime_nsec(),
    );
    Ok((format!("{:x}", sha.finalize()), key))
}

fn file_sha256(path: &Path, fresh: bool) -> Result<String> {
    if !fresh
        && let Ok(meta) = fs::metadata(path)
        && meta.is_file()
        && meta.len() <= TOOL_LIMIT
    {
        let key = (
            path.to_path_buf(),
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.mtime(),
            meta.mtime_nsec(),
            meta.ctime(),
            meta.ctime_nsec(),
        );
        if let Some(hit) = hash_cache().lock().unwrap().get(&key).cloned() {
            return Ok(hit);
        }
    }
    let (digest, key) = file_sha256_uncached(path)?;
    hash_cache().lock().unwrap().insert(key, digest.clone());
    Ok(digest)
}

/// Wrappers and queues run their arguments, so a probe never starts them.
fn runs_arguments(id: ToolId) -> bool {
    use ToolId::*;
    matches!(
        id,
        Admission
            | ConverterAdmission
            | Exl3GpuQueue
            | HfGgufBuildQueue
            | QsaGpuQueue
            | HgnBuildAdmission
    )
}

/// `--version` only: no shell, no operator arguments and no visible GPU. A
/// program that does not know it has no version.
fn version(path: &Path, deadline: Instant) -> Option<String> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return None;
    }
    let mut command = Command::new(path);
    command
        .arg("--version")
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HIP_VISIBLE_DEVICES", "")
        .env("ROCR_VISIBLE_DEVICES", "")
        .env("NVIDIA_VISIBLE_DEVICES", "none")
        .current_dir("/")
        .stdin(Stdio::null());
    let done = supervised::capture(
        &mut command,
        supervised::Limits {
            deadline: left.min(VERSION_TIME),
            stall: None,
            stdout: 4096,
        },
    )
    .ok()?;
    if !done.status.success() {
        return None;
    }
    let output = if done.stdout.is_empty() {
        done.stderr
    } else {
        done.stdout
    };
    let line: String = String::from_utf8_lossy(&output)
        .lines()
        .next()?
        .chars()
        .filter(|c| !c.is_control())
        .take(200)
        .collect();
    (!line.is_empty()).then_some(line)
}

fn check_tool(id: ToolId, state: &mut ToolState, forbidden: &[PathBuf], fresh: bool) {
    let result = (|| -> std::result::Result<(), &'static str> {
        let configured = state.resolved_path.clone().ok_or("no path is configured")?;
        let path = configured
            .canonicalize()
            .map_err(|_| "the file does not exist or cannot be read")?;
        if forbidden
            .iter()
            .any(|p| configured.starts_with(p) || path.starts_with(p))
        {
            return Err("the tool is inside private worker state or a model folder");
        }
        state.resolved_path = Some(path.clone());
        let meta = fs::metadata(&path).map_err(|_| "the file cannot be read")?;
        if is_folder_tool(id) {
            return if meta.is_dir() {
                fs::read_dir(&path)
                    .map(|_| ())
                    .map_err(|_| "the worker cannot read this folder")
            } else {
                Err("expected a folder")
            };
        }
        if meta.is_dir() {
            return if is_program(id) {
                Err("expected a file")
            } else {
                Ok(())
            };
        }
        if is_program(id) && meta.mode() & 0o111 == 0 {
            return Err("the file is not executable");
        }
        let sha =
            file_sha256(&path, fresh).map_err(|_| "the file cannot be read or is too large")?;
        state.sha256 = Some(sha.clone());
        if state
            .required_sha256
            .as_ref()
            .is_some_and(|pin| *pin != sha)
        {
            return Err("SHA-256 differs from the required pin");
        }
        Ok(())
    })();
    state.ok = result.is_ok();
    state.reason = result.err().map(str::to_owned);
}

/// The fields that `overrides` sets, by their setting names.
fn requested(overrides: &Overrides) -> Result<Vec<String>> {
    let mut names = Vec::new();
    if let Value::Object(map) = to_value(overrides)? {
        for (key, value) in map {
            match value {
                Value::Object(inner) if matches!(key.as_str(), "formats" | "tools") => {
                    names.extend(inner.keys().map(|name| format!("{key}.{name}")))
                }
                _ => names.push(key),
            }
        }
    }
    Ok(names)
}

/// An override of only the field `name`, with a value that every role accepts
/// if it accepts the field at all.
fn sample(name: &str) -> Result<Overrides> {
    Ok(match name.split_once('.') {
        Some(("tools", tool)) => Overrides {
            tools: Some(BTreeMap::from([(
                serde_json::from_value(json!(tool))?,
                ToolChoice {
                    path: UNAVAILABLE.into(),
                    sha256: None,
                },
            )])),
            ..Overrides::default()
        },
        Some((group, format)) => serde_json::from_value(json!({group:{format:true}}))?,
        None if name == "directories" => Overrides {
            directories: Some(vec!["/brewery-probe".into()]),
            ..Overrides::default()
        },
        None if name == "answer_device" => serde_json::from_value(json!({name:"cpu"}))?,
        None if name == "gpu_libraries" => {
            serde_json::from_value(json!({name:["/brewery-probe/library"]}))?
        }
        // The smallest value of its range.
        None if name == "answer_cache_bytes" => serde_json::from_value(json!({name:1 << 20}))?,
        None if name == "engine_log_cap_bytes" => {
            serde_json::from_value(json!({name:worker_settings::MIN_LOG_BYTES}))?
        }
        None if name == "live_lease_ttl_secs" => {
            serde_json::from_value(json!({name:worker_settings::DEFAULT_LIVE_LEASE_TTL_SECS}))?
        }
        None if name == "live_max_edit_bytes" => {
            serde_json::from_value(json!({name:worker_settings::DEFAULT_LIVE_MAX_EDIT_BYTES}))?
        }
        None if name == "live_random_controls_default" => serde_json::from_value(
            json!({name:worker_settings::DEFAULT_LIVE_RANDOM_CONTROLS_DEFAULT}),
        )?,
        None if name == "live_drain_timeout_secs" => {
            serde_json::from_value(json!({name:worker_settings::DEFAULT_LIVE_DRAIN_TIMEOUT_SECS}))?
        }
        None if name == "live_isolated_enabled" => {
            serde_json::from_value(json!({name:worker_settings::DEFAULT_LIVE_ISOLATED_ENABLED}))?
        }
        None => serde_json::from_value(json!({name:1}))?,
    })
}

/// Whether something in this role reads the field. The role checks cannot say
/// this for the two limits that are not part of the configuration.
fn role_uses(name: &str, lane: Lane, cfg: &Config) -> bool {
    let downloader = lane == Lane::Download
        || cfg
            .hf_download
            .as_ref()
            .is_some_and(|d| !d.allow_other_jobs);
    match name {
        // Only conversions wait for a slot.
        "concurrency" => {
            lane == Lane::Worker
                && cfg.resource_enabled()
                && cfg.weight_editor_host.is_none()
                && cfg.hy4_plan.is_none()
        }
        "min_free_ram_bytes"
        | "live_lease_ttl_secs"
        | "live_max_edit_bytes"
        | "live_random_controls_default"
        | "live_drain_timeout_secs"
        | "live_isolated_enabled" => !downloader,
        _ => true,
    }
}

/// Whether this installation role uses the field and accepts a change of it,
/// using an already loaded baseline configuration without re-reading disk.
fn supports_with(cfg: &Config, path: &Path, base: &Baseline, name: &str, lane: Lane) -> bool {
    if !role_uses(name, lane, cfg) {
        return false;
    }
    // A tool that is part of a role object is already what the role uses.
    if name
        .strip_prefix("tools.")
        .and_then(|tool| serde_json::from_value::<ToolId>(json!(tool)).ok())
        .is_some_and(|id| base.fields.contains_key(&id))
    {
        return true;
    }
    sample(name)
        .and_then(|sample| worker_settings::apply(base, &sample))
        .and_then(|(out, _)| {
            let mut trial = cfg.clone();
            overlay(&mut trial, &out);
            trial.validate(path, name == "directories")
        })
        .is_ok()
}

/// Whether the configured path must stay: a virtual environment finds its
/// packages through the link to its interpreter.
fn virtual_environment(path: &Path) -> bool {
    path.parent()
        .and_then(Path::parent)
        .is_some_and(|root| root.join("pyvenv.cfg").is_file())
}

/// The configuration of one request. A probe checks all tools and reports
/// their versions; a job checks only what the settings replace; staging skips
/// tool and executable hashing.
pub fn build(
    settings: &Settings,
    mode: BuildMode,
    source: Option<&Path>,
) -> Result<(Config, PathBuf, Applied)> {
    let probe = mode == BuildMode::Probe;
    let staging = mode == BuildMode::Staging;
    let fresh = mode == BuildMode::Recheck;
    settings.verify()?;
    let (mut cfg, path) = Config::load()?;
    let limits = machine(&cfg);
    let base = baseline(&cfg, limits);
    let overrides = &settings.overrides;
    for name in requested(overrides)? {
        if !supports_with(&cfg, &path, &base, &name, settings.lane) {
            return Err(Invalid {
                field: name,
                reason: "this worker role does not use this setting".into(),
            }
            .into());
        }
    }
    let (mut out, mut effective) = worker_settings::apply(&base, overrides)?;
    if overrides.cpu_threads.is_some()
        && let Some(threads) = out.engine_env.get(CPU_THREADS).cloned()
    {
        // Generated configurations fix these too.
        for &key in brewery_hash_pool::CPU_ENV {
            out.engine_env.insert(key.into(), threads.clone());
        }
    }
    let base_cfg = probe.then(|| cfg.clone());
    overlay(&mut cfg, &out);
    let mut private = private_state(&cfg);
    private.extend(out.source_roots.iter().cloned());
    // A job checks its libraries only when it runs on the GPU.
    for library in overrides.gpu_libraries.iter().flatten().filter(|_| probe) {
        let refused = |reason: String| Invalid {
            field: "gpu_libraries".into(),
            reason,
        };
        brewery_worker::device::trusted(library).map_err(|e| refused(e.to_string()))?;
        if private
            .iter()
            .any(|p| library.starts_with(p) || p.starts_with(library))
        {
            return Err(
                refused("a path overlaps private worker state or a model folder".into()).into(),
            );
        }
    }
    cfg.validate(&path, overrides.directories.is_some())
        .context("settings are not valid for this worker installation")?;

    if !staging {
        let requested_directories = overrides.directories.as_deref().unwrap_or_default();
        let guarded = protected(&cfg, &path);
        for state in &mut effective.directories {
            let checked = check_directory(&state.path, &guarded);
            state.ok = checked.is_ok();
            state.reason = checked.err().map(str::to_owned);
            if !state.ok && requested_directories.contains(&state.path) {
                cfg.source_roots.retain(|root| *root != state.path);
            }
        }

        let mut forbidden = private_state(&cfg);
        forbidden.extend(out.source_roots.iter().cloned());
        let deadline = Instant::now() + VERSION_BUDGET;
        let choices = overrides.tools.clone().unwrap_or_default();
        effective
            .tools
            .retain(|id, _| probe || choices.contains_key(id));
        for (&id, state) in &mut effective.tools {
            let choice = choices.get(&id);
            let installed = match id.target() {
                ToolTarget::Env { key, .. } => base.engine_env.get(key).map(PathBuf::from),
                ToolTarget::Field(_) => base.fields.get(&id).cloned(),
            };
            // A probe measures the hash of a new tool; the caller saves both.
            if probe
                && choice
                    .is_some_and(|c| c.sha256.is_none() && installed.as_deref() != Some(&c.path))
            {
                state.required_sha256 = None;
            }
            check_tool(
                id,
                state,
                if choice.is_some() { &forbidden } else { &[] },
                fresh,
            );
            // The configured path can be a link that selects the behaviour.
            let started = choice.map(|c| c.path.as_path()).or(installed.as_deref());
            if state.ok && probe && is_program(id) && !runs_arguments(id) {
                state.version = started.and_then(|path| version(path, deadline));
            }
            // A chosen tool runs by the path that was checked.
            let run = match (choice, &state.resolved_path) {
                (Some(_), _) if !state.ok => Some(PathBuf::from(UNAVAILABLE)),
                (Some(choice), Some(canonical)) if !virtual_environment(&choice.path) => {
                    Some(canonical.clone())
                }
                _ => None,
            };
            if let Some(path) = run {
                match (id.target(), path.to_str()) {
                    (ToolTarget::Env { key, .. }, Some(path)) => {
                        cfg.engine_env.insert(key.into(), path.into());
                    }
                    (ToolTarget::Env { key, .. }, None) => {
                        cfg.engine_env.insert(key.into(), UNAVAILABLE.into());
                    }
                    (ToolTarget::Field(_), _) => set_field(&mut cfg, id, path),
                }
            }
        }
        if probe {
            let base_cfg = base_cfg.as_ref().expect("probe keeps base config");
            effective
                .supported
                .retain(|name| supports_with(base_cfg, &path, &base, name, settings.lane));
            // A value that nothing reads is not reported as applied.
            effective
                .values
                .retain(|name, _| effective.supported.contains(name));
        }
        debug_assert!(!choices.contains_key(&NOT_A_PATH));
        effective.worker_build = file_sha256(Path::new("/proc/self/exe"), false)?;
    }
    if let (Some(proof), Some(source)) = (&settings.proof, source) {
        let index = weight_source::prepare::index_path(&cfg.root, proof, source);
        cfg.engine_env.insert(
            weight_source::CHUNK_INDEX.into(),
            index
                .to_str()
                .context("worker root is not UTF-8")?
                .to_owned(),
        );
        cfg.engine_env.insert(
            weight_source::CHUNK_INDEX_SHA256.into(),
            proof.index_sha256.clone(),
        );
    }
    let applied = Applied {
        snapshot: Snapshot {
            settings: settings.clone(),
            effective,
        },
        limits,
    };
    Ok((cfg, path, applied))
}
