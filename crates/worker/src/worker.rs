mod cache;
mod configure;
mod progress;
mod publication;
mod stat;
mod suggestions;

use anyhow::{Context, Result, bail, ensure};
use brewery_worker::*;
use cache::Cache;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, to_value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::{self, File},
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    root: PathBuf,
    #[serde(default)]
    source_roots: Vec<PathBuf>,
    #[serde(default)]
    source_grants: Vec<source_grants::SourceGrant>,
    source_grant_host: Option<String>,
    #[serde(default)]
    source_grant_protected: Vec<PathBuf>,
    scratch_access: Option<ScratchAccess>,
    /// The GPU admission of one private answer check or score. It is apart
    /// from `admission`, which needs the GPU permission of weight edits.
    gpu_admission: Option<GpuAdmission>,
    hgn_edit: Option<hgn_edit::Config>,
    indexed_scratch_root: Option<PathBuf>,
    engine: PathBuf,
    admission: Option<PathBuf>,
    hf_gguf_build_queue: Option<PathBuf>,
    exl3_gpu_queue: Option<PathBuf>,
    #[serde(default = "reserve")]
    disk_reserve_bytes: u64,
    #[serde(default)]
    engine_env: BTreeMap<String, String>,
    pinned_publication: Option<publication::Pin>,
    managed_settings: Option<operational::Policy>,
    hf_download: Option<hf_download::Config>,
    hf_publish: Option<hf_download::PublishConfig>,
    backend_weight_download_root: Option<PathBuf>,
    backend_weight_calibration_root: Option<PathBuf>,
    resource_bounds: Option<resources::Bounds>,
    hy4_plan: Option<Hy4Plan>,
    weight_editor_host: Option<String>,
    qsa_training: Option<QsaTraining>,
    /// The longest time one engine job can run.
    #[serde(default = "engine_deadline")]
    engine_deadline_secs: u64,
    /// The longest time an engine process tree can do no work.
    #[serde(default = "engine_stall")]
    engine_stall_secs: u64,
    #[serde(default = "engine_log_cap")]
    engine_log_cap_bytes: u64,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct GpuAdmission {
    /// As `exl3_gpu_queue`.
    queue: Option<PathBuf>,
    /// As `hf_gguf_build_queue`.
    build_queue: Option<PathBuf>,
    /// As `admission`.
    wrapper: Option<PathBuf>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct QsaTraining {
    python: PathBuf,
    trainer: PathBuf,
    gpu_queue: PathBuf,
}

impl QsaTraining {
    fn command(&self, holder: &str, purpose: &str, wait: &str, lease: &str) -> Command {
        let mut command = Command::new(&self.gpu_queue);
        command
            .args(["run", "--resource", "gpu", "--exclusive", "--flock", "gpu"])
            .args([
                "--holder",
                holder,
                "--purpose",
                purpose,
                "--wait",
                wait,
                "--max-hold",
                lease,
                "--",
            ]);
        command
    }

    fn configure(&self, command: &mut Command) {
        command
            .env(qsa::PYTHON, &self.python)
            .env(qsa::TRAINER, &self.trainer);
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScratchAccess {
    job_id: String,
    paths: BTreeMap<PathBuf, String>,
}

impl ScratchAccess {
    fn permits(&self, action: &str, job: &Job) -> bool {
        if action != "start" {
            return false;
        }
        let kinds = || job.inputs.iter().map(|i| i.kind.as_str());
        let pinned = match job.kind.as_str() {
            scratch_eval::GGUF
                if job.prompt.is_none()
                    && scratch_eval::gguf_options(&job.options)
                    && kinds().eq(["safetensors", "assets"]) =>
            {
                &job.inputs[..1]
            }
            scratch_eval::CHECKS
                if job.prompt.is_none()
                    && scratch_eval::check_options(&job.options).is_ok()
                    && kinds().eq(scratch_eval::CHECK_INPUTS) =>
            {
                &job.inputs[..]
            }
            brewery_worker::judge::JOB
                if job.prompt.is_none()
                    && brewery_worker::judge::Options::parse(&job.options).is_ok()
                    && kinds().eq(["gguf", "gguf"]) =>
            {
                &job.inputs[..]
            }
            neuron_score::JOB
                if job.prompt.is_none()
                    && neuron_score::Options::parse(&job.options).is_ok()
                    && kinds().eq(["safetensors", "assets"]) =>
            {
                &job.inputs[..1]
            }
            trace::JOB if kinds().eq(["gguf"]) => &job.inputs[..],
            crate::circuit::JOB
                if job.prompt.is_none()
                    && kinds().eq(["gguf"])
                    && crate::circuit::Request::parse(&job.options).is_ok_and(|req| {
                        self.paths.get(&job.inputs[0].path) == Some(&req.model_sha256)
                    }) =>
            {
                &job.inputs[..]
            }
            sensitivity::JOB
                if job.prompt.is_none()
                    && job.options.get(sensitivity::REVISION_PIN).is_some()
                    && sensitivity::Request::resolved(&job.options).is_ok()
                    && kinds().eq(["gguf"]) =>
            {
                &job.inputs[..]
            }
            ablation_search::SCREEN
                if job.prompt.is_none()
                    && kinds().eq(["gguf"])
                    && ablation_search::ScreenRequest::parse(&job.options).is_ok() =>
            {
                &job.inputs[..]
            }
            locate_edit::JOB
                if job.prompt.is_none()
                    && locate_edit::Request::parse(&job.options).is_ok()
                    && kinds().eq(locate_edit::INPUTS) =>
            {
                &job.inputs[..]
            }
            contrastive_lora::JOB
                if job.prompt.is_none()
                    && contrastive_lora::Options::parse(&job.options).is_ok()
                    && (kinds().eq(["safetensors"]) || kinds().eq(["hf"])) =>
            {
                &job.inputs[..1]
            }
            kind if heretic::job(kind)
                && job.prompt.is_none()
                && (kinds().eq(["safetensors"])
                    || kinds().eq(["safetensors", "assets"])
                    || (kind == heretic::RUN && kinds().eq(["hf"])))
                && heretic::Options::parse(kind, &job.options).is_ok() =>
            {
                &job.inputs[..1]
            }
            _ => return false,
        };
        job.inputs.iter().all(|i| i.host == pinned[0].host)
            && self
                .paths
                .keys()
                .all(|p| pinned.iter().any(|i| i.path == *p))
            && pinned.iter().all(|i| self.paths.contains_key(&i.path))
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Hy4Plan {
    host: String,
    source: PathBuf,
    halo_tools: PathBuf,
    encode: Option<Hy4Encode>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Hy4Encode {
    control: PathBuf,
    preflight: PathBuf,
    quantizer: PathBuf,
}

impl Hy4Plan {
    fn validate(&self, action: &str, job: &Job) -> bool {
        action == "start"
            && hy4::capability(&job.kind, &job.options)
                == Some(if self.encode.is_some() {
                    hy4::ENCODE
                } else {
                    hy4::CAPABILITY
                })
            && job.prompt.is_none()
            && matches!(job.inputs.as_slice(), [i] if i.kind == "hf" && i.host == self.host
                && i.path.as_os_str() == self.source.as_os_str())
    }
}
fn reserve() -> u64 {
    1024 * 1024 * 1024
}

// These limits stop hung engines. Long conversions must never reach them.
fn engine_deadline() -> u64 {
    7 * 24 * 3600
}
fn engine_stall() -> u64 {
    6 * 3600
}
fn engine_log_cap() -> u64 {
    64 * 1024 * 1024
}

fn standalone_gguf(job: &Job) -> bool {
    job.options["output_format"] == "gguf"
        && job
            .inputs
            .first()
            .is_some_and(|input| input.kind == "safetensors")
}

/// Remove one file or directory below `root`, when each part below the root is
/// ours and no link. Return its bytes; 0 when it is already gone.
fn remove_owned(root: &Path, path: &Path) -> Result<u64> {
    let owner = unsafe { libc::geteuid() };
    let mut part = root.to_path_buf();
    for name in path.strip_prefix(root)?.components() {
        part.push(name);
        let meta = match fs::symlink_metadata(&part) {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(error) => return Err(error.into()),
        };
        ensure!(
            !meta.file_type().is_symlink() && meta.uid() == owner,
            "a link or a file of another owner is in the path"
        );
    }
    let bytes = private_bytes(path, owner)?;
    if fs::symlink_metadata(path)?.is_dir() {
        fs::remove_dir_all(path)?;
    } else {
        fs::remove_file(path)?;
    }
    Ok(bytes)
}

/// The bytes of a tree that holds only our own files and directories.
fn private_bytes(path: &Path, owner: u32) -> Result<u64> {
    let meta = fs::symlink_metadata(path)?;
    ensure!(
        !meta.file_type().is_symlink() && meta.uid() == owner,
        "a link or a file of another owner is in the files"
    );
    if !meta.is_dir() {
        return Ok(meta.len());
    }
    fs::read_dir(path)?.try_fold(0, |sum, entry| {
        Ok(sum + private_bytes(&entry?.path(), owner)?)
    })
}

fn indexed_gguf_source(input: &Input) -> bool {
    input
        .extra
        .contains_key(weight_source::scratch::indexed::GGUF_SOURCE)
}

impl Config {
    fn configured_source_root(&self, path: &Path) -> Option<&Path> {
        self.source_roots
            .iter()
            .filter(|root| {
                root.is_absolute()
                    && !root.starts_with(&self.root)
                    && !self.root.starts_with(root)
                    && path.starts_with(root)
            })
            .max_by_key(|root| root.components().count())
            .map(PathBuf::as_path)
    }

    fn strata_allowed(&self, action: &str, job: &Job) -> bool {
        action == "start"
            && job.prompt.is_none()
            && self.pinned_publication.is_none()
            && !self
                .engine_env
                .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
            && env::var_os("BREWERY_EXPECTED_SOURCE_SHA256").is_none()
            && self.scratch_access.is_none()
            && self.hy4_plan.is_none()
            && self.weight_editor_host.is_none()
            && self.backend_weight_download_root.is_none()
            && self
                .hf_download
                .as_ref()
                .is_none_or(|config| config.allow_other_jobs)
            && matches!(job.inputs.as_slice(), [input] if strata::source(&input.kind, &input.path))
            && strata::expected_sha256(&job.kind, &job.options).is_ok()
    }

    fn strata_source_allowed(&self, input: &Input) -> bool {
        self.configured_source_root(&input.path).is_some()
            && !hgn_edit::private_path(&input.path)
            && !weight_source::scratch::indexed::private_path(&input.path)
    }

    fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    fn cache_source_root(&self, path: &Path) -> Option<PathBuf> {
        let cache = self.cache_dir();
        let mut parts = path.strip_prefix(&cache).ok()?.components();
        let digest = parts.next()?.as_os_str().to_str()?;
        (self.backend_weight_download_root.is_none()
            && is_digest(digest)
            && parts.next()?.as_os_str() == "data")
            .then(|| cache.join(digest).join("data"))
    }

    fn load() -> Result<(Self, PathBuf)> {
        let path = env::var_os("BREWERY_WORKER_CONFIG")
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("HOME")
                    .map(|h| PathBuf::from(h).join(".config/model-brewery/worker.json"))
            })
            .context("set BREWERY_WORKER_CONFIG")?
            .canonicalize()?;
        let cfg: Config = load(&path)?;
        cfg.validate(&path, false)?;
        Ok((cfg, path))
    }

    /// The role and safety checks of a configuration. Settings repeat them on
    /// their result, and `listed` says that they replaced the model folders.
    fn validate(&self, path: &Path, listed: bool) -> Result<()> {
        let cfg = self;
        if let Some(queue) = &cfg.hf_gguf_build_queue {
            absolute(queue)?;
        }
        if let Some(root) = &cfg.indexed_scratch_root {
            absolute(root)?;
            ensure!(
                cfg.weight_editor_host.is_some()
                    && weight_source::scratch::indexed::private_path(root)
                    && cfg
                        .source_roots
                        .iter()
                        .all(|source| !root.starts_with(source) && !source.starts_with(root)),
                "indexed scratch needs private storage disjoint from approved source roots"
            );
            operational::private_root(root)?;
        }
        if let Some(edit) = &cfg.hgn_edit {
            token(&edit.host)?;
            let md = fs::symlink_metadata(path)?;
            let state = fs::symlink_metadata(&cfg.root)?;
            ensure!(
                md.uid() == unsafe { libc::geteuid() }
                    && md.mode() & 0o077 == 0
                    && state.is_dir()
                    && state.uid() == unsafe { libc::geteuid() }
                    && state.mode() & 0o7777 == 0o700
                    && cfg.scratch_access.is_none()
                    && cfg.hy4_plan.is_none()
                    && cfg.admission.is_none()
                    && cfg.weight_editor_host.is_none()
                    && cfg.pinned_publication.is_none()
                    && cfg.hf_download.is_none()
                    && cfg.backend_weight_download_root.is_none()
                    && cfg.backend_weight_calibration_root.is_none()
                    && cfg.source_grants.is_empty()
                    && !cfg
                        .source_roots
                        .iter()
                        .any(|root| edit.grant_key_file.starts_with(root)),
                "HGN editing requires a dedicated private worker state and configuration"
            );
            absolute(&edit.build_admission)?;
            ensure!(
                edit.build_admission.canonicalize()? == edit.build_admission
                    && fs::metadata(&edit.build_admission)?.is_file(),
                "invalid HGN build wrapper"
            );
            hgn_edit::read_key(&edit.grant_key_file)?;
        }
        if let Some(gpu) = &cfg.gpu_admission {
            ensure!(
                cfg.scratch_access.is_some(),
                "gpu_admission belongs to one private job"
            );
            for path in [&gpu.queue, &gpu.build_queue, &gpu.wrapper]
                .into_iter()
                .flatten()
            {
                absolute(path)?;
            }
        }
        if let Some(access) = &cfg.scratch_access {
            token(&access.job_id)?;
            let md = fs::symlink_metadata(path)?;
            ensure!(
                md.is_file()
                    && md.uid() == unsafe { libc::geteuid() }
                    && md.mode() & 0o077 == 0
                    && (1..=4).contains(&access.paths.len())
                    && cfg.source_grants.is_empty()
                    && (cfg.admission.is_none()
                        || cfg
                            .engine_env
                            .get(locate_edit::GPU_GATE)
                            .is_some_and(|v| v == "1"))
                    && cfg.pinned_publication.is_none()
                    && cfg.managed_settings.is_none()
                    && cfg.hf_download.is_none()
                    && cfg.backend_weight_download_root.is_none()
                    && cfg.backend_weight_calibration_root.is_none()
                    && cfg.hy4_plan.is_none()
                    && cfg.weight_editor_host.is_none(),
                "Scratch access requires a private local worker config without other execution policies"
            );
            for (input, digest) in &access.paths {
                absolute(input)?;
                ensure!(
                    is_digest(digest)
                        && !input.starts_with(&cfg.root)
                        && input != path
                        && input != &cfg.engine,
                    "Invalid scratch input pin"
                );
                let name = input
                    .file_name()
                    .and_then(|n| n.to_str())
                    .context("Invalid scratch input pin")?;
                ensure!(
                    cache::split_gguf(name).is_none(),
                    "Scratch inputs must be single files"
                );
            }
        }
        if !cfg.source_grants.is_empty() {
            let host = cfg
                .source_grant_host
                .as_deref()
                .context("Missing source grant host")?;
            token(host)?;
            let md = fs::symlink_metadata(path)?;
            ensure!(
                md.is_file()
                    && md.uid() == unsafe { libc::geteuid() }
                    && md.mode() & 0o022 == 0
                    && cfg.source_grants.len() <= 128
                    && cfg.source_grants.iter().all(|grant| grant.host == host)
                    && cfg.admission.is_none()
                    && cfg.pinned_publication.is_none()
                    && cfg.managed_settings.is_none()
                    && cfg.hf_download.is_none()
                    && cfg.backend_weight_download_root.is_none()
                    && cfg.backend_weight_calibration_root.is_none()
                    && !cfg
                        .engine_env
                        .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
                    && env::var_os("BREWERY_EXPECTED_SOURCE_SHA256").is_none(),
                "Source grants require a trusted local editor config without other execution policies"
            );
        }
        ensure!(
            cfg.engine_deadline_secs > 0
                && cfg.engine_stall_secs > 0
                && cfg.engine_log_cap_bytes >= 4096,
            "invalid engine supervision limits"
        );
        if let Some(bounds) = &cfg.resource_bounds {
            bounds.check_ranges()?;
        }
        absolute(&cfg.root)?;
        absolute(&cfg.engine)?;
        if let Some(qsa) = &cfg.qsa_training {
            let metadata = fs::symlink_metadata(path)?;
            ensure!(
                metadata.is_file()
                    && metadata.uid() == unsafe { libc::geteuid() }
                    && metadata.mode() & 0o022 == 0,
                "QSA runtime requires a worker-owned configuration without public write access"
            );
            for path in [&qsa.python, &qsa.trainer, &qsa.gpu_queue] {
                absolute(path)?;
                ensure!(
                    !path.starts_with(&cfg.root)
                        && !cfg.source_roots.iter().any(|root| path.starts_with(root)),
                    "QSA runtime must be outside worker state and input roots"
                );
            }
            ensure!(
                cfg.source_grants.is_empty()
                    && cfg.pinned_publication.is_none()
                    && cfg.hy4_plan.is_none()
                    && cfg.hf_download.is_none()
                    && cfg.backend_weight_download_root.is_none()
                    && cfg.weight_editor_host.is_none(),
                "QSA training requires a regular worker with direct input roots"
            );
        }
        if let Some(host) = &cfg.weight_editor_host {
            token(host)?;
            ensure!(
                // The installation has one directory; settings can list more.
                (cfg.source_roots.len() == 1 || listed && !cfg.source_roots.is_empty())
                    && cfg.source_grants.is_empty()
                    && cfg.admission.is_none()
                    && cfg.hy4_plan.is_none()
                    && cfg.pinned_publication.is_none()
                    && cfg.managed_settings.is_none()
                    && cfg.hf_download.is_none()
                    && cfg.backend_weight_download_root.is_none()
                    && cfg.backend_weight_calibration_root.is_none(),
                "Remote weight editor requires a dedicated worker and one model directory"
            );
        }
        if let Some(p) = &cfg.admission {
            absolute(p)?;
        }
        if let Some(p) = &cfg.exl3_gpu_queue {
            absolute(p)?;
        }
        if let Some(plan) = &cfg.hy4_plan {
            token(&plan.host)?;
            absolute(&plan.source)?;
            absolute(&plan.halo_tools)?;
            if let Some(encode) = &plan.encode {
                for path in [
                    &encode.control,
                    &encode.preflight,
                    &encode.quantizer,
                    &cfg.engine,
                ] {
                    absolute(path)?;
                    ensure!(
                        !path.starts_with(&cfg.root),
                        "Hy4 encoder pins must be outside worker state"
                    );
                }
            }
            ensure!(
                cfg.source_roots.is_empty()
                    && cfg.source_grants.is_empty()
                    && cfg.admission.is_none()
                    && cfg.pinned_publication.is_none()
                    && cfg.managed_settings.is_none()
                    && cfg.hf_download.is_none()
                    && cfg.backend_weight_download_root.is_none()
                    && cfg.backend_weight_calibration_root.is_none()
                    && cfg.engine_env.is_empty()
                    && !cfg.root.starts_with(&plan.source)
                    && !plan.source.starts_with(&cfg.root),
                "Hy4 planning requires a dedicated worker and separate state root"
            );
        }
        if let Some(download) = &cfg.hf_download {
            download.validate()?;
            ensure!(
                download.allow_other_jobs
                    || (cfg.pinned_publication.is_none()
                        && cfg.admission.is_none()
                        && cfg.managed_settings.is_none()
                        && cfg.source_roots.is_empty()
                        && cfg.engine_env.is_empty()
                        && cfg.hf_publish.is_none()),
                "Hugging Face downloads require a dedicated worker"
            );
        }
        if let Some(publish) = &cfg.hf_publish {
            publish.validate()?;
            ensure!(
                cfg.hf_download.as_ref().is_none_or(
                    |download| download.token_file.as_ref() == Some(&publish.token_file)
                ) && cfg.scratch_access.is_none()
                    && cfg.hy4_plan.is_none()
                    && cfg.backend_weight_download_root.is_none(),
                "Hugging Face jobs must share one per-worker credential store"
            );
            if let Some(root) = &publish.scratch_root {
                operational::private_root(root)?;
                let cache = cfg.cache_dir();
                ensure!(
                    [&cfg.root, &cache]
                        .into_iter()
                        .chain(cfg.source_roots.iter())
                        .chain(cfg.source_grants.iter().map(|grant| &grant.path))
                        .all(|other| !root.starts_with(other) && !other.starts_with(root)),
                    "Private publication scratch must be outside ordinary source and worker roots"
                );
            }
        }
        if let Some(path) = cfg.hf_token_path() {
            let parent = path
                .parent()
                .context("invalid Hugging Face credential path")?;
            let cache = cfg.cache_dir();
            let paths = [&cfg.root, &cache]
                .into_iter()
                .chain(cfg.source_roots.iter())
                .chain(cfg.source_grants.iter().map(|grant| &grant.path))
                .chain(cfg.indexed_scratch_root.iter())
                .chain(
                    cfg.hf_publish
                        .iter()
                        .flat_map(|publish| publish.scratch_root.iter()),
                );
            ensure!(
                paths
                    .into_iter()
                    .all(|root| !parent.starts_with(root) && !root.starts_with(parent)),
                "Hugging Face credentials must stay outside worker state and source roots"
            );
        }
        if let Some(root) = &cfg.backend_weight_download_root {
            operational::private_root(root)?;
            ensure!(
                cfg.hf_download.is_none()
                    && cfg.source_roots.is_empty()
                    && cfg.admission.is_none()
                    && cfg.pinned_publication.is_none()
                    && cfg.managed_settings.is_none()
                    && !root.starts_with(&cfg.root)
                    && !cfg.root.starts_with(root),
                "invalid dedicated backend editor configuration"
            );
        }
        if let Some(root) = &cfg.backend_weight_calibration_root {
            operational::private_root(root)?;
            ensure!(
                cfg.backend_weight_download_root
                    .as_ref()
                    .is_some_and(
                        |downloads| !root.starts_with(downloads) && !downloads.starts_with(root)
                    )
                    && !root.starts_with(&cfg.root)
                    && !cfg.root.starts_with(root),
                "invalid backend calibration root"
            );
        }
        Ok(())
    }

    /// Whether jobs of this role take resource limits.
    fn resource_enabled(&self) -> bool {
        self.pinned_publication.is_none()
            && !self
                .engine_env
                .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
            && env::var_os("BREWERY_EXPECTED_SOURCE_SHA256").is_none()
            && self.hf_download.is_none()
            && self.backend_weight_download_root.is_none()
    }

    fn hf_token_path(&self) -> Option<&Path> {
        self.hf_publish
            .as_ref()
            .map(|cfg| cfg.token_file.as_path())
            .or_else(|| self.hf_download.as_ref()?.token_file.as_deref())
    }
}

fn gguf_eligibility(job: Job) -> Result<Value> {
    let worker = Worker::open()?;
    ensure!(
        worker.cfg.hy4_plan.is_none()
            && worker.cfg.scratch_access.is_none()
            && worker.cfg.weight_editor_host.is_none()
            && worker.cfg.pinned_publication.is_none()
            && job.kind == "inspect"
            && job.prompt.is_none()
            && job.options["output_format"] == "gguf"
            && job.options.get("layer_recipe").is_none()
            && (1..=3).contains(&job.inputs.len()),
        "not a direct Library GGUF eligibility check"
    );
    for input in &job.inputs {
        ensure!(
            input
                .extra
                .keys()
                .all(|key| matches!(key.as_str(), "id" | "name")),
            "unexpected eligibility input metadata"
        );
        ensure!(
            worker.source(&input.path)?.0 == input.path,
            "eligibility input is not a direct source"
        );
    }
    let temp = tempfile::tempdir_in(&worker.cfg.root)?;
    let request = temp.path().join("request.json");
    fs::write(&request, serde_json::to_vec(&job)?)?;
    let mut command = Command::new(&worker.cfg.engine);
    command
        .arg("--gguf-eligibility")
        .current_dir(temp.path())
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .envs(&worker.cfg.engine_env)
        .stdin(File::open(request)?);
    // The controller waits 30 s for this call.
    let output = supervised::capture(
        &mut command,
        supervised::Limits {
            deadline: std::time::Duration::from_secs(25),
            stall: None,
            stdout: 2048,
        },
    )?;
    if !output.status.success() {
        let tail = String::from_utf8_lossy(&output.stderr);
        let tail = tail.trim();
        if !tail.is_empty() {
            eprintln!("GGUF eligibility check failed ({}): {tail}", output.status);
        }
        bail!("GGUF eligibility check failed");
    }
    decode_limited(output.stdout.as_slice(), 2048)
}

fn receipt(snapshot: &configure::Snapshot) -> worker_settings::Receipt {
    worker_settings::Receipt {
        revision: snapshot.settings.revision,
        digest: snapshot.settings.digest.clone(),
        effective: snapshot.effective.clone(),
    }
}

struct Worker {
    cfg: Config,
    cfg_path: PathBuf,
    jobs: PathBuf,
    cache: Cache,
    /// The settings of a configured request. `cfg` already holds them.
    applied: Option<configure::Applied>,
}

#[derive(Serialize, Deserialize)]
struct Record {
    job: Option<Job>,
    action: String,
    reply: Reply,
    cancel: bool,
    inputs: BTreeMap<usize, Input>,
    pins: BTreeSet<String>,
    #[serde(default)]
    boot: Option<String>,
    #[serde(default)]
    started: Option<u64>,
    #[serde(default)]
    started_ms: Option<u64>,
    /// A supervisor was launched. It holds its lock for as long as it lives.
    #[serde(default)]
    supervised: bool,
    /// The CPU set of this job when it runs with a thread cap.
    #[serde(default)]
    cpu_slot: Option<u64>,
    /// The settings of a configured job. All its later steps use them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot: Option<Box<configure::Snapshot>>,
}

impl Record {
    fn live(&self) -> bool {
        matches!(self.reply.state.as_str(), "queued" | "running")
    }
}

const SUPERVISOR_LOCK: &str = "supervisor.lock";
const TERMINAL_MARKER: &str = ".terminal";
const DIGEST_LOCKS: &str = "digest-locks";
const WAITING_FOR_SLOT: &str = "waiting for a conversion slot";

/// Lightweight header for scanning `jobs/` without allocating `Job`, `Input`
/// lists, or `Value` results for finished historical records.
#[derive(Deserialize)]
struct RecordHead {
    reply: ReplyHead,
}

#[derive(Deserialize)]
struct ReplyHead {
    state: String,
}

impl RecordHead {
    fn live(&self) -> bool {
        matches!(self.reply.state.as_str(), "queued" | "running")
    }
}

fn looks_like_filesystem_path(word: &str) -> bool {
    let trimmed = word.trim_start_matches(['(', '"', '\'', '`', '[']);
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return false;
    }
    trimmed.starts_with('/') && !trimmed.starts_with("//")
}

// Only static messages may enter the externally visible error of a job. An
// error whose text names a filesystem path gets a general message.
fn public_error(error: &anyhow::Error) -> String {
    let text = error.to_string();
    if text.split_whitespace().any(looks_like_filesystem_path) {
        "Worker could not admit this job; check source access and worker configuration".into()
    } else {
        text
    }
}

fn boot_id() -> Result<String> {
    Ok(fs::read_to_string("/proc/sys/kernel/random/boot_id")?)
}

impl Worker {
    fn resource_enabled(&self) -> bool {
        self.cfg.resource_enabled()
    }

    fn resource_bounds(&self) -> resources::Bounds {
        match &self.applied {
            Some(applied) => applied.limits,
            None => self
                .cfg
                .resource_bounds
                .unwrap_or(resources::Bounds::standard(true)),
        }
    }

    /// A number that the settings of this request set.
    fn setting(&self, name: &str) -> Option<u64> {
        self.applied.as_ref()?.value(name)
    }

    /// The same worker with the settings of one job.
    fn configured(&self, settings: &worker_settings::Settings, job: Option<&Job>) -> Result<Self> {
        self.configured_with(settings, configure::BuildMode::Job, job)
    }

    fn configured_with(
        &self,
        settings: &worker_settings::Settings,
        mode: configure::BuildMode,
        job: Option<&Job>,
    ) -> Result<Self> {
        let source = job
            .and_then(|job| job.inputs.first())
            .map(|input| input.path.as_path());
        let (cfg, cfg_path, applied) = configure::build(settings, mode, source)?;
        Ok(Self {
            cache: Cache {
                complete: self.cache.complete.clone(),
                partial: self.cache.partial.clone(),
                reserve: cfg.disk_reserve_bytes,
            },
            cfg,
            cfg_path,
            jobs: self.jobs.clone(),
            applied: Some(applied),
        })
    }

    fn supports_resources(&self, action: &str, job: &Job) -> bool {
        let req = job.resources;
        if req.is_empty() {
            return true;
        }
        let supported = self.resource_bounds();
        self.resource_enabled()
            && req.for_job(&job.kind) == req
            && matches!(action, "start" | "transfer" | "preview_transfer")
            && resources::Bounds::MAX.validate(&req).is_ok()
            && req
                .concurrency
                .is_none_or(|n| supported.concurrency.is_some_and(|bound| n <= bound.max))
            && (req.cpu_threads.is_none() || supported.cpu_threads.is_some())
            && (req.min_free_ram_bytes.is_none() || supported.min_free_ram_bytes.is_some())
            && (req.disk_reserve_bytes.is_none() || supported.disk_reserve_bytes.is_some())
    }

    fn resource_floor(&self, r: &Record) -> u64 {
        let requested = r.job.as_ref().and_then(|j| j.resources.disk_reserve_bytes);
        self.disk_floor(requested)
    }

    fn disk_floor(&self, requested: Option<u64>) -> u64 {
        let floor = if self.resource_enabled() {
            self.cfg
                .resource_bounds
                .and_then(|b| b.disk_reserve_bytes)
                .map_or(0, |b| b.min)
        } else {
            0
        };
        self.cfg
            .disk_reserve_bytes
            .max(floor)
            .max(requested.unwrap_or(0))
    }

    fn cache_for(&self, r: &Record) -> Cache {
        Cache {
            reserve: self.resource_floor(r),
            complete: self.cache.complete.clone(),
            partial: self.cache.partial.clone(),
        }
    }

    fn conversion_slot(&self, job: &Job) -> Result<bool> {
        if !matches!(job.kind.as_str(), "convert" | scratch_eval::GGUF) || !self.resource_enabled()
        {
            return Ok(true);
        }
        let ceiling = self.resource_bounds().concurrency.map_or(1, |r| r.max);
        let cap = job
            .resources
            .concurrency
            .or_else(|| self.setting("concurrency"))
            .unwrap_or(1)
            .min(ceiling);
        let active = self.active_records()?;
        Ok((active.iter().filter(|r| r.reply.state == "running").count() as u64) < cap)
    }

    /// True when `dir/.terminal` proves `state.json` was written in a terminal
    /// state by `Worker::put()` and has not changed since.
    fn is_terminal_cached(&self, dir: &Path) -> bool {
        let Ok(marker) = fs::read_to_string(dir.join(TERMINAL_MARKER)) else {
            return false;
        };
        let mut parts = marker.split_ascii_whitespace();
        let (Some(ino), Some(len), None) = (parts.next(), parts.next(), parts.next()) else {
            return false;
        };
        let (Ok(ino), Ok(len)) = (ino.parse::<u64>(), len.parse::<u64>()) else {
            return false;
        };
        fs::metadata(dir.join("state.json"))
            .is_ok_and(|meta| meta.ino() == ino && meta.len() == len)
    }

    /// Queued and running jobs. A record that cannot be read counts only while
    /// its supervisor lives, so that one bad file does not stop all other jobs.
    fn active_records(&self) -> Result<Vec<Record>> {
        let mut active = Vec::new();
        for entry in fs::read_dir(&self.jobs)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(id) = name.to_str().filter(|id| token(id).is_ok()) else {
                continue;
            };
            let dir = entry.path();
            if self.is_terminal_cached(&dir) {
                continue;
            }
            let state_path = dir.join("state.json");
            if !state_path.exists() {
                continue;
            }
            match load::<RecordHead>(&state_path) {
                Ok(head) if !head.live() => continue,
                Ok(_) => {}
                Err(error) => {
                    eprintln!("Unreadable worker job record {id}: {error:#}");
                    ensure!(
                        !self.supervisor_alive(id)?,
                        "cannot read the record of a supervised job"
                    );
                    continue;
                }
            }
            match self.get(id) {
                Ok(Some(r)) if r.live() => active.push(r),
                Ok(_) => {}
                Err(error) => {
                    eprintln!("Unreadable worker job record {id}: {error:#}");
                    ensure!(
                        !self.supervisor_alive(id)?,
                        "cannot read the record of a supervised job"
                    );
                }
            }
        }
        Ok(active)
    }

    fn supervisor_alive(&self, id: &str) -> Result<bool> {
        let file = match File::open(self.directory(id)?.join(SUPERVISOR_LOCK)) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        match fs2::FileExt::try_lock_shared(&file) {
            Ok(()) => Ok(false),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(true),
            Err(e) => Err(e.into()),
        }
    }

    /// Take the supervisor lock of a job, or nothing when a supervisor has it.
    fn claim_supervisor(&self, id: &str) -> Result<Option<File>> {
        let file = supervised::lock_file(&self.directory(id)?.join(SUPERVISOR_LOCK))?;
        // A liveness check holds a shared lock for a very short time.
        for _ in 0..40 {
            match fs2::FileExt::try_lock_exclusive(&file) {
                Ok(()) => return Ok(Some(file)),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(5))
                }
                Err(e) => return Err(e.into()),
            }
        }
        Ok(None)
    }

    fn active_input(r: &Record) -> Option<(usize, usize)> {
        let count = r.job.as_ref()?.inputs.len();
        (0..count)
            .find(|i| !r.inputs.contains_key(i))
            .map(|i| (i, count))
    }

    fn open() -> Result<Self> {
        let (cfg, path) = Config::load()?;
        fs::create_dir_all(&cfg.root)?;
        let md = fs::symlink_metadata(&cfg.root)?;
        ensure!(
            cfg.root.canonicalize()? == cfg.root
                && md.is_dir()
                && md.uid() == unsafe { libc::geteuid() }
                && md.mode() & 0o077 == 0,
            "worker root must be canonical, private and owned by the worker"
        );
        for r in &cfg.source_roots {
            ensure!(
                r.is_dir() && r.canonicalize()? == *r && r.is_absolute(),
                "invalid source root"
            );
            ensure!(
                !cfg.root.starts_with(r) && !r.starts_with(&cfg.root),
                "source roots must be disjoint from worker state"
            );
        }
        let jobs = cfg.root.join("jobs");
        let cache = Cache {
            complete: cfg.cache_dir(),
            partial: cfg.root.join("partial"),
            reserve: cfg.disk_reserve_bytes,
        };
        for p in [&jobs, &cache.complete, &cache.partial] {
            fs::create_dir_all(p)?;
            ensure!(
                p.canonicalize()? == *p && p.is_dir(),
                "unsafe state subdirectory"
            );
        }
        Ok(Self {
            cfg,
            cfg_path: path,
            jobs,
            cache,
            applied: None,
        })
    }

    fn directory(&self, id: &str) -> Result<PathBuf> {
        token(id)?;
        Ok(self.jobs.join(id))
    }
    fn state_lock(&self) -> Result<File> {
        lock(&self.cfg.root.join("state.lock"))
    }
    fn progress_callback(&self, id: &str) -> Result<impl FnMut(&ProgressDetail) -> Result<()>> {
        let base = self.directory(id)?;
        Ok(move |detail: &ProgressDetail| {
            ensure!(!base.join("cancelled").exists(), "cancel requested");
            ensure!(
                !process::stop_requested(),
                "worker supervisor was asked to stop"
            );
            // An unavailable progress sidecar must not change job results.
            let _ = progress::publish(&base.join("worker-progress.json"), detail);
            Ok(())
        })
    }
    fn record(&self, id: &str) -> Result<Option<Record>> {
        let p = self.directory(id)?.join("state.json");
        if !p.exists() {
            return Ok(None);
        }
        Ok(Some(load(&p)?))
    }
    /// The record with the verdict for a job that lost its supervisor. All
    /// readers use this, so the stored state of such a job does not matter.
    fn get(&self, id: &str) -> Result<Option<Record>> {
        let Some(mut r) = self.record(id)? else {
            return Ok(None);
        };
        let rebooted = |r: &Record| -> Result<bool> {
            Ok(match &r.boot {
                Some(boot) if r.reply.state == "running" => *boot != boot_id()?,
                _ => false,
            })
        };
        let orphaned = r.live() && r.supervised && !self.supervisor_alive(id)?;
        if orphaned {
            // A supervisor writes its last state before it releases the lock.
            r = self.record(id)?.context("job is missing")?;
        }
        let rebooted = rebooted(&r)?;
        if r.live() && (orphaned || rebooted) {
            r.reply = if r.cancel {
                Reply::new("cancelled", "cancelled")
            } else if rebooted {
                Reply::error("compute host rebooted; job will not be restarted")
            } else {
                Reply::error(
                    "worker supervisor exited before the job finished; job will not be restarted",
                )
            };
        }
        Ok(Some(r))
    }
    fn require(&self, id: &str) -> Result<Record> {
        self.get(id)?.context("job is missing")
    }
    fn put(&self, id: &str, r: &Record) -> Result<()> {
        let p = self.directory(id)?;
        if !p.exists() {
            fs::create_dir(&p)?;
            File::open(&self.jobs)?.sync_all()?;
        }
        // `load` refuses a larger file, so never write one.
        if serde_json::to_vec(r)?.len() as u64 >= LIMIT {
            let message = "worker job record exceeds its 16 MiB limit";
            atomic(
                &p.join("state.json"),
                &Record {
                    job: None,
                    action: r.action.clone(),
                    reply: Reply::error(message),
                    cancel: r.cancel,
                    inputs: BTreeMap::new(),
                    pins: BTreeSet::new(),
                    boot: None,
                    started: None,
                    started_ms: None,
                    supervised: r.supervised,
                    cpu_slot: None,
                    snapshot: r.snapshot.clone(),
                },
            )?;
            self.sync_terminal_marker(&p, false);
            bail!("{message}");
        }
        atomic(&p.join("state.json"), r)?;
        self.sync_terminal_marker(&p, r.live());
        Ok(())
    }

    fn sync_terminal_marker(&self, dir: &Path, live: bool) {
        let marker = dir.join(TERMINAL_MARKER);
        if live {
            let _ = fs::remove_file(marker);
        } else if let Ok(meta) = fs::metadata(dir.join("state.json")) {
            let _ = fs::write(marker, format!("{} {}\n", meta.ino(), meta.len()));
        }
    }

    fn source(&self, p: &Path) -> Result<(PathBuf, PathBuf)> {
        ensure!(
            !hgn_edit::private_path(p) && !weight_source::scratch::indexed::private_path(p),
            "private scratch is not published"
        );
        ensure!(
            self.cfg.backend_weight_download_root.is_none(),
            "backend editing requires an exact verified publication"
        );
        ensure!(
            !self.cfg.scratch_access.as_ref().is_some_and(|access| {
                access
                    .paths
                    .keys()
                    .any(|pin| pin.starts_with(p) || p.starts_with(pin))
            }),
            "scratch input requires a job-scoped grant"
        );
        if let Some(root) = self.cfg.configured_source_root(p) {
            cache::no_symlink_open(p, libc::O_PATH)?;
            return Ok((p.to_path_buf(), root.to_path_buf()));
        }
        if let Some(root) = self.cfg.cache_source_root(p) {
            cache::no_symlink_open(p, libc::O_PATH)?;
            return Ok((p.to_path_buf(), root));
        }
        // Stat only reports the exact artifact published by a prior job.
        // A job can also consume other files inside a successful job's work directory.
        if let Ok(rel) = p.strip_prefix(&self.jobs) {
            let id = rel
                .components()
                .next()
                .and_then(|p| p.as_os_str().to_str())
                .context("invalid source")?;
            let r = self.require(id)?;
            ensure!(
                r.reply.state == "succeeded"
                    && r.action == "start"
                    && r.job.as_ref().is_none_or(|job| !matches!(
                        job.kind.as_str(),
                        sensitivity::JOB | circuit::JOB | damage::JOB | qwen4_direction::SCREEN
                    ) && !scratch_eval::private_output(
                        &job.kind
                    ) && !job
                        .inputs
                        .first()
                        .is_some_and(|input| indexed_gguf_source(input)
                            || qwen4_direction::job(&job.kind, &input.kind)))
                    && !r.inputs.values().any(scratch_eval::granted),
                "job output is not published"
            );
            let work = self.jobs.join(id).join("work");
            let root = if r.job.is_some_and(|job| job.kind == "hf_download") {
                work.join("download")
            } else {
                work
            };
            return Ok((cache::authorized(p, std::slice::from_ref(&root))?, root));
        }
        bail!("input outside allowed source roots")
    }

    fn hgn_parent(&self, input: &Input, req: &hgn_edit::Request) -> Result<PathBuf> {
        self.hgn_source(input, req.producer.as_deref(), &req.parent_sha256)
    }

    fn indexed_parent(
        &self,
        input: &Input,
        req: &weight_source::scratch::indexed::Request,
    ) -> Result<(PathBuf, Option<weight_source::scratch::indexed::Report>)> {
        use weight_source::scratch::indexed;
        if let Some(id) = &req.producer {
            let record = self.require(id)?;
            let job = record.job.context("indexed scratch producer is missing")?;
            let root = job
                .inputs
                .first()
                .context("indexed scratch root is missing")?;
            ensure!(
                record.reply.state == "succeeded"
                    && !record.cancel
                    && record.action == "start"
                    && job.kind == indexed::JOB
                    && root.kind == "hf"
                    && root.host == input.host
                    && root.path == input.path
                    && root.extra["id"] == input.extra["id"],
                "indexed scratch parent does not match its producer"
            );
            let result = record
                .reply
                .result
                .context("indexed scratch receipt is missing")?;
            let report: indexed::Report = serde_json::from_value(result["report"].clone())?;
            ensure!(
                report.revision_sha256 == req.parent_sha256,
                "indexed scratch parent tree hash does not match its producer"
            );
            Ok((self.indexed_work(id)?.join(indexed::PRIVATE), Some(report)))
        } else {
            ensure!(
                self.cfg.configured_source_root(&input.path).is_some(),
                "indexed HF Library source is outside approved roots"
            );
            let (path, _) = self.source(&input.path)?;
            Ok((path, None))
        }
    }

    fn storage(&self, request: storage::Request) -> Result<storage::Reply> {
        Ok(match request {
            storage::Request::Free => {
                let trees = self.cfg.indexed_scratch_root.as_ref().unwrap_or(&self.jobs);
                let device = |path: &Path| -> Result<u64> { Ok(fs::metadata(path)?.dev()) };
                let reserve = self
                    .cfg
                    .engine_env
                    .get(brewery_worker::disk::CONVERTER_RESERVE)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                storage::Reply::Free {
                    tree_free_bytes: crate::available(trees)?,
                    job_free_bytes: crate::available(&self.jobs)?,
                    one_filesystem: device(trees)? == device(&self.jobs)?,
                    // A job gets the disk floor of the worker as its reserve.
                    converter_reserve_bytes: self.disk_floor(None).max(reserve),
                }
            }
            storage::Request::Purge { id, kind } => match self.purge(&id, kind) {
                Ok(bytes) => storage::Reply::Purged { bytes },
                Err(error) => storage::Reply::Refused {
                    reason: format!("{error:#}"),
                },
            },
        })
    }

    /// Remove the output of one finished job of this editor. Return its bytes.
    fn purge(&self, id: &str, kind: storage::Kind) -> Result<u64> {
        use weight_source::scratch::indexed;
        let _state = self.state_lock()?;
        let record = self.require(id)?;
        ensure!(
            record.reply.state == "succeeded" && !record.cancel && record.action == "start",
            "the job did not finish"
        );
        let job = record.job.context("the job record has no job")?;
        let first = job.inputs.first().context("the job has no input")?;
        ensure!(
            self.cfg.weight_editor_host.as_ref() == Some(&first.host),
            "the job is not one of this editor"
        );
        let (root, paths) = match kind {
            storage::Kind::Tree => {
                ensure!(job.kind == indexed::JOB, "the job made no private tree");
                let work = self.indexed_work(id)?;
                let root = self.cfg.indexed_scratch_root.as_ref().unwrap_or(&self.jobs);
                // The delta holds the original bytes of each changed tensor.
                let paths = vec![work.join(indexed::PRIVATE), work.join(indexed::DELTA)];
                (root.clone(), paths)
            }
            storage::Kind::Gguf => {
                ensure!(
                    job.kind == "convert" && indexed_gguf_source(first),
                    "the job made no private GGUF"
                );
                let path = self.directory(id)?.join("work/converted.gguf");
                (self.jobs.clone(), vec![path])
            }
        };
        for other in self.active_records()? {
            let reads = other.job.is_some_and(|job| {
                // An edit, copy, revert or LoRA export names its private parent here.
                job.options.get("producer") == Some(&json!(id))
                    || job.options.get("base_producer") == Some(&json!(id))
                    || job.options.get("revision_producer") == Some(&json!(id))
                    || job.inputs.iter().any(|input| {
                        paths.iter().any(|path| input.path.starts_with(path))
                            || input.extra.get("id") == Some(&json!(id))
                    })
            });
            ensure!(!reads, "a queued or running job reads these files");
        }
        paths
            .iter()
            .try_fold(0, |sum, path| Ok(sum + remove_owned(&root, path)?))
    }

    fn lora_sources(
        &self,
        input: &Input,
        req: &weight_source::scratch::lora::Request,
    ) -> Result<(PathBuf, Option<PathBuf>)> {
        use weight_source::scratch::indexed;
        let resolve_side = |producer: Option<&str>, sha: &str| -> Result<PathBuf> {
            let probe = indexed::Request {
                parent_sha256: sha.to_owned(),
                producer: producer.map(str::to_owned),
                edit: None,
                rotation: None,
                revert: false,
            };
            Ok(self.indexed_parent(input, &probe)?.0)
        };
        let base = resolve_side(req.base_producer.as_deref(), &req.base_sha256)?;
        let rev = if req.rotation.is_some() {
            None
        } else {
            Some(resolve_side(
                req.revision_producer.as_deref(),
                &req.revision_sha256,
            )?)
        };
        Ok((base, rev))
    }

    fn lora_work(&self, id: &str) -> Result<PathBuf> {
        token(id)?;
        let parent = self.cfg.root.join("lora-exports");
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&parent)?;
        Ok(parent.join(id))
    }

    fn indexed_work(&self, id: &str) -> Result<PathBuf> {
        token(id)?;
        match &self.cfg.indexed_scratch_root {
            Some(root) => Ok(root.join(id)),
            None => Ok(self.directory(id)?.join("work")),
        }
    }

    fn indexed_revision_input(&self, input: &Input, pin_field: &str) -> Result<Input> {
        use weight_source::scratch::indexed;
        let id = input.extra["id"]
            .as_str()
            .context("missing indexed scratch ID")?;
        let pin = input.extra[pin_field]
            .as_str()
            .filter(|sha| is_digest(sha))
            .context("missing indexed scratch SHA-256")?;
        let row = self.require(id)?;
        let root = row
            .job
            .as_ref()
            .filter(|job| job.kind == indexed::JOB)
            .and_then(|job| job.inputs.first())
            .context("missing indexed scratch producer")?;
        ensure!(
            row.reply.state == "succeeded"
                && !row.cancel
                && row.action == "start"
                && input.kind == "hf"
                && root.kind == "hf"
                && root.host == input.host
                && root.path == input.path,
            "indexed scratch source does not match its producer"
        );
        let receipt: indexed::Report = serde_json::from_value(
            row.reply
                .result
                .context("missing indexed scratch receipt")?["report"]
                .clone(),
        )?;
        let bundle = Bundle {
            entry: ".".into(),
            digest: receipt.revision_sha256,
            files: receipt.child,
        };
        bundle.validate()?;
        ensure!(
            bundle.digest == pin,
            "indexed scratch SHA-256 does not match its producer"
        );
        let path = self.indexed_work(id)?.join(indexed::PRIVATE);
        cache::no_symlink_open(&path, libc::O_PATH)?;
        let mut resolved = input.clone();
        resolved.path = path;
        resolved.extra.clear();
        resolved.extra.insert("id".into(), json!(id));
        resolved.extra.insert("sha256".into(), json!(pin));
        resolved.extra.insert("bundle_sha256".into(), json!(pin));
        resolved.extra.insert("files".into(), json!(bundle.files));
        Ok(resolved)
    }

    fn indexed_gguf_input(&self, input: &Input) -> Result<Input> {
        self.indexed_revision_input(input, weight_source::scratch::indexed::GGUF_SOURCE)
    }

    /// One input of an answer check on a remote editor: the verified output of
    /// this editor's own conversion of the named indexed revision.
    fn indexed_answer_input(&self, input: &Input) -> Result<Input> {
        let pin = input.extra["sha256"]
            .as_str()
            .filter(|sha| is_digest(sha))
            .context("missing private GGUF SHA-256")?;
        ensure!(
            input.kind == "gguf" && self.cfg.weight_editor_host.as_ref() == Some(&input.host),
            "answer checks of indexed scratch run on its editor"
        );
        let producer = input
            .path
            .strip_prefix(&self.jobs)?
            .components()
            .next()
            .and_then(|p| p.as_os_str().to_str())
            .context("missing GGUF producer")?;
        let path = self.directory(producer)?.join("work/converted.gguf");
        let row = self.require(producer)?;
        let source = row
            .job
            .as_ref()
            .filter(|job| job.kind == "convert")
            .and_then(|job| job.inputs.first())
            .context("missing private GGUF source")?;
        let receipt = row
            .reply
            .result
            .as_ref()
            .context("missing private GGUF conversion receipt")?;
        let artifact = &receipt["artifact"];
        ensure!(
            row.reply.state == "succeeded"
                && !row.cancel
                && row.action == "start"
                && indexed_gguf_source(source)
                && source.extra["id"] == input.extra["id"]
                && input.path == path
                && receipt["file_verification"]["status"] == "passed"
                && artifact["kind"] == "gguf"
                && artifact["path"].as_str().map(Path::new) == Some(&path)
                && artifact["sha256"] == pin,
            "private GGUF receipt does not match the selected revision and hash"
        );
        cache::no_symlink_open(&path, libc::O_RDONLY)?;
        Ok(input.clone())
    }

    fn qwen4_direction_input(&self, input: &Input, options: &Value) -> Result<Input> {
        let pin = qwen4_direction::model_sha256(options)?;
        if input.extra.contains_key(qwen4_direction::SCRATCH_PIN) {
            ensure!(
                self.cfg.weight_editor_host.as_ref() == Some(&input.host)
                    && input.extra[qwen4_direction::SCRATCH_PIN] == pin,
                "indexed Qwen4 scratch needs the original editor and tree hash"
            );
            return self.indexed_revision_input(input, qwen4_direction::SCRATCH_PIN);
        }
        ensure!(
            self.cfg.configured_source_root(&input.path).is_some()
                && !weight_source::scratch::indexed::private_path(&input.path),
            "indexed Qwen4 source must be a Library checkpoint under an approved root"
        );
        let (path, _) = self.source(&input.path)?;
        ensure!(
            !weight_source::scratch::indexed::private_path(&path),
            "private Qwen4 input needs its indexed producer"
        );
        let mut resolved = input.clone();
        resolved.path = path;
        resolved.extra.insert("sha256".into(), json!(pin));
        Ok(resolved)
    }

    fn indexed_gguf_output(&self, input: &Input, source: &Input) -> Result<Input> {
        let producer = input
            .path
            .strip_prefix(&self.jobs)?
            .components()
            .next()
            .and_then(|p| p.as_os_str().to_str())
            .context("missing GGUF producer")?;
        let path = self.directory(producer)?.join("work/converted.gguf");
        let row = self.require(producer)?;
        ensure!(
            row.reply.state == "succeeded"
                && !row.cancel
                && row.action == "start"
                && row.job.as_ref().is_some_and(|job| job.kind == "convert"
                    && job
                        .inputs
                        .first()
                        .is_some_and(|first| to_value(first).ok() == to_value(source).ok()))
                && input.kind == "gguf"
                && input.path == path,
            "private GGUF verification must use this revision's converted output"
        );
        let result = row
            .reply
            .result
            .context("missing private GGUF conversion receipt")?;
        let a = &result["artifact"];
        ensure!(
            result["file_verification"]["status"] == "passed"
                && a["kind"] == "gguf"
                && a["path"].as_str().map(Path::new) == Some(&path)
                && a["bytes"].as_u64().is_some_and(|bytes| bytes > 0)
                && a["sha256"].as_str().is_some_and(is_digest),
            "invalid private GGUF conversion receipt"
        );
        let mut resolved = input.clone();
        resolved.extra.clear();
        resolved
            .extra
            .insert("id".into(), input.extra["id"].clone());
        resolved.extra.insert("sha256".into(), a["sha256"].clone());
        Ok(resolved)
    }

    fn hf_publish_source(&self, input: &Input, spec: &hf_download::PublishSpec) -> Result<PathBuf> {
        if let Some(producer) = &spec.producer {
            if input.kind == "hf" {
                ensure!(
                    input.extra["id"] == *producer,
                    "HF scratch producer changed"
                );
                let mut pinned = input.clone();
                pinned.extra.insert(
                    weight_source::scratch::indexed::GGUF_SOURCE.into(),
                    json!(spec.source_sha256),
                );
                return Ok(self.indexed_gguf_input(&pinned)?.path);
            }
            ensure!(input.kind == "gguf", "invalid scratch publication kind");
            let row = self.require(producer)?;
            let a = row
                .reply
                .result
                .as_ref()
                .context("missing private GGUF receipt")?;
            let root = row
                .job
                .as_ref()
                .filter(|job| job.kind == "convert")
                .and_then(|job| job.inputs.first())
                .context("missing private GGUF source")?;
            let path = self.directory(producer)?.join("work/converted.gguf");
            ensure!(
                row.reply.state == "succeeded"
                    && !row.cancel
                    && row.action == "start"
                    && root.extra["id"] == input.extra["id"]
                    && indexed_gguf_source(root)
                    && a["file_verification"]["status"] == "passed"
                    && a["artifact"]["kind"] == "gguf"
                    && a["artifact"]["path"].as_str().map(Path::new) == Some(&path)
                    && a["artifact"]["sha256"] == spec.source_sha256,
                "private GGUF receipt does not match the selected revision and hash"
            );
            cache::no_symlink_open(&path, libc::O_RDONLY)?;
            return Ok(path);
        }
        let scratch_root = self
            .cfg
            .hf_publish
            .as_ref()
            .and_then(|cfg| cfg.scratch_root.as_ref())
            .filter(|root| input.path.starts_with(root));
        let Some(scratch_root) = scratch_root else {
            return Ok(self.source(&input.path)?.0);
        };
        let id = input.extra["id"].as_str().context("missing scratch ID")?;
        token(id)?;
        let name = match input.kind.as_str() {
            "gguf" => "model.gguf",
            "safetensors" => weight_source::scratch::MODEL,
            _ => bail!("invalid local scratch publication kind"),
        };
        ensure!(
            input.path == scratch_root.join(id).join(name),
            "invalid local scratch publication path"
        );
        cache::no_symlink_open(&input.path, libc::O_RDONLY)?;
        Ok(input.path.clone())
    }

    fn hgn_source(&self, input: &Input, producer: Option<&str>, hash: &str) -> Result<PathBuf> {
        let path = if let Some(producer) = producer {
            let row = self.require(producer)?;
            let job = row
                .job
                .as_ref()
                .context("HGN scratch producer is unavailable")?;
            let first = job
                .inputs
                .first()
                .context("HGN scratch producer has no root input")?;
            ensure!(
                row.reply.state == "succeeded"
                    && !row.cancel
                    && row.action == "start"
                    && job.kind == hgn_edit::JOB
                    && input.host == first.host
                    && input.path == first.path
                    && input.extra["id"] == first.extra["id"]
                    && row
                        .reply
                        .result
                        .as_ref()
                        .is_some_and(|r| r["report"]["revision_sha256"] == hash),
                "HGN scratch producer does not match the grant"
            );
            self.directory(producer)?
                .join("work")
                .join(hgn_edit::PRIVATE)
                .join(hgn_edit::MODEL)
        } else {
            ensure!(
                !hgn_edit::private_path(&input.path)
                    && self.cfg.configured_source_root(&input.path).is_some(),
                "HGN Library source is outside approved roots"
            );
            input.path.clone()
        };
        ensure!(
            path.extension().is_some_and(|ext| ext == "hgn"),
            "expected a standalone HGN file"
        );
        cache::no_symlink_open(&path, libc::O_PATH)?;
        weight_source::open_regular(&path)?;
        Ok(path)
    }

    fn hgn_check_sources(&self, input: &Input, req: &hgn_checks::Request) -> Result<[PathBuf; 2]> {
        Ok([
            self.hgn_source(input, req.parent_producer.as_deref(), &req.parent_sha256)?,
            self.hgn_source(input, Some(&req.child_producer), &req.revision_sha256)?,
        ])
    }

    fn scratch_pin(&self, id: &str, job: &Job, index: usize) -> Option<&str> {
        let access = self
            .cfg
            .scratch_access
            .as_ref()
            .filter(|a| a.job_id == id)?;
        if matches!(job.kind.as_str(), scratch_eval::GGUF | neuron_score::JOB) && index != 0 {
            return None;
        }
        access
            .paths
            .get(&job.inputs.get(index)?.path)
            .map(String::as_str)
    }

    fn scratch_bundle(
        &self,
        path: &Path,
        pin: &str,
        progress: &mut progress::Notify<'_>,
    ) -> Result<Bundle> {
        let p = path.canonicalize().context("Scratch input unavailable")?;
        ensure!(
            p.as_os_str() == path.as_os_str(),
            "Scratch input must be canonical"
        );
        let d = cache::describe_exact_file(path, progress).context("Scratch input unavailable")?;
        ensure!(
            d.bundle.files[0].sha256 == pin,
            "scratch input SHA-256 mismatch"
        );
        Ok(d.bundle)
    }

    // Grants are separate from regular roots on purpose. Do not let Describe,
    // Read, suggestions, staging or secondary inputs consult this list.
    fn editor_grant(
        &self,
        action: &str,
        job: &Job,
        index: usize,
        input: &Input,
    ) -> Result<Option<(&Path, File)>> {
        let grant = self
            .cfg
            .source_grants
            .iter()
            .filter(|grant| input.path.starts_with(&grant.path))
            .max_by_key(|grant| grant.path.components().count());
        let Some(grant) = grant else {
            return Ok(None);
        };
        let host = self
            .cfg
            .source_grant_host
            .as_deref()
            .context("Missing source grant host")?;
        ensure!(
            action == "start"
                && index == 0
                && (weight_source::job(&job.kind) || job.kind == weight_source::PREPARE)
                && input.host == host,
            "Source input unavailable"
        );
        let mut protected = self.cfg.source_grant_protected.clone();
        protected.extend([
            self.cfg.root.clone(),
            self.cfg.engine.clone(),
            self.cfg_path.clone(),
        ]);
        protected.extend(
            self.cfg
                .engine_env
                .values()
                .map(PathBuf::from)
                .filter(|p| p.is_absolute()),
        );
        let dir = source_grants::editor_input(host, grant, &input.path, &input.kind, &protected)
            .map_err(|_| {
                anyhow::anyhow!("Source input unavailable; check the model directory grant")
            })?;
        Ok(Some((&grant.path, dir)))
    }

    // The backend editor cannot read arbitrary paths through ordinary source
    // RPCs. An approved input names exactly one successful job publication.
    fn backend_weight_source(&self, input: &Input) -> Result<(PathBuf, String)> {
        let invalid = "backend input is not a verified publication";
        ensure!(input.host == "backend-hf", "{invalid}");
        if input.kind == "weight-calibration" {
            let root = self
                .cfg
                .backend_weight_calibration_root
                .as_ref()
                .context(invalid)?;
            let digest = input
                .path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| is_digest(s))
                .context(invalid)?;
            ensure!(
                input.path.as_os_str() == root.join(format!("{digest}.json")).as_os_str(),
                "{invalid}"
            );
            let path = cache::authorized(&input.path, std::slice::from_ref(root))?;
            let meta = fs::symlink_metadata(&path)?;
            use std::os::unix::fs::MetadataExt;
            ensure!(
                meta.is_file()
                    && meta.uid() == unsafe { libc::geteuid() }
                    && meta.nlink() == 1
                    && meta.mode() & 0o7777 == 0o400,
                "{invalid}"
            );
            return Ok((path, digest.into()));
        }
        let download_jobs = self
            .cfg
            .backend_weight_download_root
            .as_ref()
            .context(invalid)?
            .join("jobs");
        let (record_root, expected_kind, rel) =
            if let Ok(rel) = input.path.strip_prefix(&download_jobs) {
                ensure!(
                    weight_source::supports(&input.kind) || input.kind == "gguf",
                    "{invalid}"
                );
                (&download_jobs, "hf_download", rel)
            } else {
                let rel = input.path.strip_prefix(&self.jobs).context(invalid)?;
                let expected = match input.kind.as_str() {
                    "hf" | "safetensors" | "gguf" => "weight_apply",
                    "weight-edit-proposal" => "proposal",
                    _ => bail!("{invalid}"),
                };
                (&self.jobs, expected, rel)
            };
        let mut components = rel.components();
        let producer = components
            .next()
            .and_then(|p| p.as_os_str().to_str())
            .context(invalid)?;
        token(producer)?;
        ensure!(
            components.next().is_some_and(|p| p.as_os_str() == "work"),
            "{invalid}"
        );
        let work = record_root.join(producer).join("work");
        let receipt: Record = decode(cache::regular(
            &record_root.join(producer).join("state.json"),
        )?)?;
        let producer_kind = receipt
            .job
            .as_ref()
            .map(|j| j.kind.as_str())
            .context(invalid)?;
        ensure!(
            receipt.action == "start"
                && receipt.reply.state == "succeeded"
                && !receipt.cancel
                && (producer_kind == expected_kind
                    || (expected_kind == "proposal"
                        && matches!(producer_kind, "weight_propose" | "weight_tune"))),
            "{invalid}"
        );
        let result = receipt.reply.result.as_ref().context(invalid)?;
        let artifact = &result["artifact"];
        ensure!(
            (expected_kind == "proposal" || result["verified"] == true)
                && result["kind"] == producer_kind
                && artifact["kind"] == input.kind
                && artifact["path"].as_str().map(Path::new) == Some(input.path.as_path()),
            "{invalid}"
        );
        let leaf = match (expected_kind, input.kind.as_str()) {
            ("hf_download", "hf") => work.join("download"),
            ("hf_download", "safetensors" | "gguf") => {
                let spec = hf_download::Spec::parse(&json!({
                    "repo_id":result["repo_id"],"revision":result["revision"],"filename":result["filename"]
                }))?;
                work.join("download").join(spec.filename.context(invalid)?)
            }
            ("weight_apply", "hf") => work.join("edited.hf"),
            ("weight_apply", "safetensors") => work.join("edited.safetensors"),
            ("weight_apply", "gguf") => work.join("edited.gguf"),
            ("proposal", "weight-edit-proposal") => work.join("weight-proposal.json"),
            _ => bail!("{invalid}"),
        };
        ensure!(leaf.as_os_str() == input.path.as_os_str(), "{invalid}");
        let digest = artifact["sha256"]
            .as_str()
            .filter(|s| is_digest(s))
            .context(invalid)?;
        Ok((cache::authorized(&input.path, &[leaf])?, digest.into()))
    }

    /// Authorize the source of a preparation like a weight_inspect source.
    /// Returns the publication digest that the source must have, if one pins it.
    fn prepare_source(&self, job: &Job, input: &Input) -> Result<(Option<String>, Option<File>)> {
        let (expected, guard) = if self.cfg.backend_weight_download_root.is_some() {
            (Some(self.backend_weight_source(input)?.1), None)
        } else if self.source(&input.path).is_ok() {
            (None, None)
        } else {
            let (_, guard) = self
                .editor_grant("start", job, 0, input)?
                .context("Source input unavailable")?;
            (None, Some(guard))
        };
        weight_source::inventory(&input.path, &input.kind)?;
        Ok((expected, guard))
    }

    fn prepare(&self, id: &str, action: String, job: Job) -> Result<Reply> {
        token(&job.kind)?;
        ensure!(
            matches!(
                action.as_str(),
                "start" | "transfer" | "preview_transfer" | "cleanup"
            ),
            "invalid action"
        );
        ensure!(
            job.options.is_object() && job.inputs.len() <= 128,
            "invalid job envelope"
        );
        ensure!(
            self.cfg
                .scratch_access
                .as_ref()
                .is_none_or(|access| access.job_id == id),
            "scratch worker config is scoped to one job"
        );
        if strata::job(&job.kind) {
            if let Some(reply) = self.prepared(id, &action, &job)? {
                return Ok(reply);
            }
            let reply = if !self.cfg.strata_allowed(&action, &job)
                || !job
                    .inputs
                    .iter()
                    .all(|input| token(&input.host).is_ok() && absolute(&input.path).is_ok())
            {
                Reply::error(
                    "STRATA jobs require one direct .strata input and valid options on a standard worker",
                )
            } else if !self.supports_resources(&action, &job) {
                Reply::error("Worker does not support requested resource controls")
            } else {
                Reply::new("queued", "resolving inputs")
            };
            return self.record_prepare(id, action, job, reply);
        }
        for input in &job.inputs {
            token(&input.host)?;
            token(&input.kind)?;
            absolute(&input.path)?;
        }
        if let Some(reply) = self.prepared(id, &action, &job)? {
            return Ok(reply);
        }
        // A request that its grant does not authorize is not recorded, so the
        // grant holder can still use the ID.
        if let Some(edit) = &self.cfg.hgn_edit {
            if job.kind == hgn_edit::JOB {
                edit.authorize(id, &action, &job)?;
            } else if job.kind == hgn_checks::JOB {
                hgn_checks::authorize(edit, id, &action, &job)?;
            }
        }
        // Each other denial is a recorded result: the same request can never
        // start later, so a retry must not be needed.
        let reply = self
            .admit(id, &action, &job)
            .unwrap_or_else(|error| Reply::error(public_error(&error)));
        self.record_prepare(id, action, job, reply)
    }

    fn prepared(&self, id: &str, action: &str, job: &Job) -> Result<Option<Reply>> {
        let Some(r) = self.get(id)? else {
            return Ok(None);
        };
        if let Some(old) = &r.job {
            ensure!(
                r.action == action
                    && to_value(old)? == to_value(job)?
                    && r.snapshot.as_ref().map(|s| &s.settings.digest)
                        == self.applied.as_ref().map(|a| &a.snapshot.settings.digest),
                "job ID already has a different request"
            );
        }
        Ok(Some(r.reply))
    }

    /// Accept the converted pack of a STRATA conversion as the second input of
    /// its own verify stage. Every other stage refuses a STRATA input.
    fn strata_verify_stage(&self, job: &Job) -> Result<()> {
        let refused = "STRATA inputs only support structural inspect and verify jobs";
        ensure!(
            job.kind == "verify"
                && strata::conversion(&job.options)
                && job.inputs.len() == 2
                && job.inputs[0].kind != strata::KIND
                && job.inputs[1].kind == strata::KIND
                && job.inputs[0].host == job.inputs[1].host,
            "{refused}"
        );
        let pack = &job.inputs[1].path;
        let producer = pack
            .strip_prefix(&self.jobs)
            .ok()
            .and_then(|p| p.components().next())
            .and_then(|p| p.as_os_str().to_str())
            .context(refused)?;
        ensure!(
            pack.as_os_str()
                == self
                    .directory(producer)?
                    .join("work/converted.strata")
                    .as_os_str(),
            "{refused}"
        );
        let row = self.get(producer)?.context(refused)?;
        ensure!(
            row.reply.state == "succeeded"
                && !row.cancel
                && row.action == "start"
                && row.job.as_ref().is_some_and(|convert| {
                    convert.kind == "convert" && strata::conversion(&convert.options)
                })
                && row.reply.result.as_ref().is_some_and(|result| {
                    result["artifact"]["kind"] == strata::KIND
                        && result["artifact"]["path"].as_str().map(Path::new) == Some(pack)
                }),
            "{refused}"
        );
        Ok(())
    }

    fn admit(&self, id: &str, action: &str, job: &Job) -> Result<Reply> {
        if job.inputs.iter().any(|input| input.kind == strata::KIND) {
            self.strata_verify_stage(job)?;
        }
        let indexed_gguf = job.inputs.first().is_some_and(indexed_gguf_source);
        let offline_eval = runtime_eval::requested(&job.kind, &job.options);
        if offline_eval {
            let valid = action == "start"
                && runtime_eval::Options::parse(&job.kind, &job.options, job.prompt.as_deref())
                    .is_ok()
                && job.inputs.len() == 1
                && runtime_eval::capability(&job.inputs[0].kind).is_some()
                && self.cfg.pinned_publication.is_none();
            if !valid {
                return Ok(Reply::error(
                    "Offline inference requires one direct model and the pinned CPU runner",
                ));
            }
            if let Err(reason) = runtime_eval::configured(&job.inputs[0].kind, &self.cfg.engine_env)
            {
                return Ok(Reply::error(reason.to_string()));
            }
        }
        if matches!(job.kind.as_str(), gguf_quality::JOB | gguf_quality::STAGE) {
            let configured = action == "start"
                && job.prompt.is_none()
                && self.cfg.pinned_publication.is_none()
                && [gguf_quality::TOOL, gguf_quality::CORPUS]
                    .iter()
                    .all(|key| {
                        self.cfg
                            .engine_env
                            .get(*key)
                            .is_some_and(|path| Path::new(path).is_absolute())
                    })
                && [gguf_quality::TOOL_PIN, gguf_quality::CORPUS_PIN]
                    .iter()
                    .all(|key| {
                        self.cfg
                            .engine_env
                            .get(*key)
                            .is_some_and(|pin| is_digest(pin))
                    });
            let valid = if job.kind == gguf_quality::JOB {
                gguf_quality::Options::parse(&job.options).is_ok()
                    && job.inputs.len() == 2
                    && job.inputs.iter().all(|i| i.kind == "gguf")
                    && job.inputs[0].host == job.inputs[1].host
            } else {
                gguf_quality::Gate::parse(&job.options).is_ok()
                    && job.inputs.get(1).is_some_and(|i| i.kind == "gguf")
            };
            if !configured || !valid {
                return Ok(Reply::error(
                    "GGUF quality requires pinned inputs, an offline tool and a pinned corpus",
                ));
            }
            if let Err(reason) = runtime_eval::system_libraries(&self.cfg.engine_env) {
                return Ok(Reply::error(format!(
                    "GGUF quality is unavailable: {reason}"
                )));
            }
        }
        if job.kind == imatrix::JOB {
            ensure!(
                action == "start"
                    && job.prompt.is_none()
                    && job.inputs.len() == 2
                    && job.inputs[0].kind == "gguf"
                    && job.inputs[1].kind == imatrix::CALIBRATION
                    && job.inputs[0].host == job.inputs[1].host
                    && self.cfg.pinned_publication.is_none()
                    && self
                        .cfg
                        .engine_env
                        .get(imatrix::TOOL)
                        .is_some_and(|p| Path::new(p).is_absolute())
                    && self
                        .cfg
                        .engine_env
                        .get(imatrix::PIN)
                        .is_some_and(|p| is_digest(p)),
                "imatrix needs the pinned collector and two direct inputs"
            );
            imatrix::Options::parse(&job.options)?;
        }
        if indexed_gguf && offline_eval {
            ensure!(
                self.cfg.weight_editor_host.is_some() && job.inputs[0].kind == "hf",
                "indexed HF inference requires the configured editor"
            );
            self.indexed_gguf_input(&job.inputs[0])?;
        } else if indexed_gguf {
            ensure!(
                self.cfg.weight_editor_host.is_some()
                    && self
                        .cfg
                        .engine_env
                        .contains_key("BREWERY_QWEN4_QUANTIZER_SHA256")
                    && self.cfg.pinned_publication.is_none()
                    && (job.options["output_format"] == "gguf" || job.kind == gguf_quality::STAGE)
                    && job.options.get("layer_recipe").is_none()
                    && job.options.get("imatrix").is_none()
                    && matches!(
                        job.kind.as_str(),
                        "inspect" | "plan" | "convert" | "verify" | gguf_quality::STAGE
                    )
                    && job.inputs.len()
                        == 1 + usize::from(matches!(
                            job.kind.as_str(),
                            "verify" | gguf_quality::STAGE
                        ))
                    && (job.inputs.len() == 1 || job.inputs[1].kind == "gguf"),
                "indexed scratch GGUF requires the configured direct editor"
            );
            self.indexed_gguf_input(&job.inputs[0])?;
        }
        if job.kind == weight_source::PREPARE {
            ensure!(
                action == "start"
                    && job.prompt.is_none()
                    && job.options == object()
                    && job.inputs.len() == 1
                    && weight_source::supports(&job.inputs[0].kind)
                    && self.cfg.pinned_publication.is_none()
                    && !self
                        .cfg
                        .engine_env
                        .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
                    && env::var_os("BREWERY_EXPECTED_SOURCE_SHA256").is_none(),
                "weight preparation needs one direct hf or safetensors source and no options"
            );
            if self
                .cfg
                .engine_env
                .get(weight_source::GATE)
                .is_none_or(|v| v != "1")
            {
                return Ok(Reply::error(
                    "SafeTensors weight editing is not configured on this worker",
                ));
            }
        }
        if let Some(host) = &self.cfg.weight_editor_host {
            let indexed_publish = job.kind == hf_download::PUBLISH
                && self.cfg.hf_publish.is_some()
                && matches!(job.inputs.as_slice(), [input] if matches!(input.kind.as_str(), "hf" | "gguf"))
                && hf_download::PublishSpec::parse(&job.options)
                    .is_ok_and(|spec| spec.producer.is_some());
            ensure!(
                action == "start"
                    && (job.prompt.is_none() || indexed_gguf && offline_eval)
                    && (indexed_gguf
                        || indexed_publish
                        || job.kind == judge::JOB
                        || job
                            .inputs
                            .first()
                            .is_some_and(|i| qwen4_direction::job(&job.kind, &i.kind))
                        || matches!(
                            job.kind.as_str(),
                            "weight_inspect"
                                | "weight_propose"
                                | "weight_tune"
                                | "weight_apply"
                                | weight_source::PREPARE
                                | weight_source::scratch::indexed::JOB
                                | weight_source::scratch::lora::JOB
                        ))
                    && job.inputs.iter().all(|input| &input.host == host),
                "Remote editor allows only direct weight jobs on its own host"
            );
        }
        if self.cfg.hy4_plan.as_ref().map_or_else(
            || job.options.get(hy4::OPTION).is_some(),
            |plan| !plan.validate(action, job),
        ) {
            return Ok(Reply::error(
                "Only the configured direct Hy4 metadata plan is allowed",
            ));
        }
        let access = self
            .cfg
            .scratch_access
            .as_ref()
            .filter(|access| access.job_id == id);
        if job.kind == weight_source::scratch::indexed::JOB {
            use weight_source::scratch::indexed;
            ensure!(
                action == "start"
                    && access.is_none()
                    && job.prompt.is_none()
                    && job.inputs.len() == 1
                    && job.inputs[0].kind == "hf"
                    && self.cfg.weight_editor_host.as_ref() == Some(&job.inputs[0].host)
                    && job.resources.is_empty(),
                "indexed scratch needs the configured same-host editor"
            );
            let req: indexed::Request = serde_json::from_value(job.options.clone())?;
            req.plan()?;
            self.indexed_parent(&job.inputs[0], &req)?;
        } else if job.kind == weight_source::scratch::lora::JOB {
            use weight_source::scratch::lora;
            ensure!(
                action == "start"
                    && access.is_none()
                    && job.prompt.is_none()
                    && job.inputs.len() == 1
                    && job.inputs[0].kind == "hf"
                    && self.cfg.weight_editor_host.as_ref() == Some(&job.inputs[0].host)
                    && job.resources.is_empty(),
                "indexed LoRA export needs the configured same-host editor"
            );
            let req: lora::Request = serde_json::from_value(job.options.clone())?;
            req.validate()?;
            self.lora_sources(&job.inputs[0], &req)?;
        } else if job.kind == hgn_edit::JOB {
            ensure!(access.is_none(), "invalid HGN worker configuration");
            let req = self
                .cfg
                .hgn_edit
                .as_ref()
                .context("private HGN edits are not configured")?
                .authorize(id, action, job)?;
            if self.hgn_parent(&job.inputs[0], &req).is_err() {
                return Ok(Reply::error(
                    "Pinned private HGN parent is unavailable on the source worker",
                ));
            }
        } else if job.kind == hgn_checks::JOB {
            ensure!(access.is_none(), "invalid HGN worker configuration");
            let edit = self
                .cfg
                .hgn_edit
                .as_ref()
                .context("private HGN checks are not configured")?;
            let req = hgn_checks::authorize(edit, id, action, job)?;
            let env = &self.cfg.engine_env;
            if ![trace::HGN_PYTHON, trace::HGN_ASSETS]
                .iter()
                .all(|key| env.get(*key).is_some_and(|p| Path::new(p).is_absolute()))
                || !env
                    .get(trace::HGN_PYTHON_SHA256)
                    .is_some_and(|s| is_digest(s))
                || self.hgn_check_sources(&job.inputs[0], &req).is_err()
            {
                return Ok(Reply::error(
                    "Pinned HGN check inputs or CPU trace runtime unavailable on the source worker",
                ));
            }
        } else if job.kind == judge::JOB && self.cfg.weight_editor_host.is_some() {
            ensure!(
                action == "start"
                    && access.is_none()
                    && job.prompt.is_none()
                    && judge::Options::parse(&job.options).is_ok()
                    && job.inputs.len() == 2,
                "invalid answer check job"
            );
            for input in &job.inputs {
                self.indexed_answer_input(input)?;
            }
            if let Err(reason) = judge_configured(job, &self.cfg.engine_env) {
                return Ok(Reply::error(reason.to_string()));
            }
        } else if job.kind == neuron_score::JOB
            && self.cfg.weight_editor_host.is_some()
            && access.is_none()
        {
            ensure!(
                job.inputs.len() == 1 && job.inputs[0].kind == "hf",
                "a remote editor scores indexed revisions only"
            );
        } else if scratch_eval::private_output(&job.kind) || access.is_some() {
            let valid = access.is_some_and(|access| access.permits(action, job))
                && (job.kind != scratch_eval::CHECKS
                    || [
                        scratch_eval::SCRIPT,
                        scratch_eval::RUNNER,
                        scratch_eval::CACHE,
                    ]
                    .iter()
                    .all(|key| {
                        self.cfg
                            .engine_env
                            .get(*key)
                            .is_some_and(|p| Path::new(p).is_absolute())
                    }) && self
                        .cfg
                        .engine_env
                        .get(scratch_eval::RUNNER_SHA)
                        .is_some_and(|sha| is_digest(sha)));
            if !valid {
                return Ok(Reply::error(
                    "Invalid scratch access, job, or worker check configuration",
                ));
            }
            if job.kind == scratch_eval::CHECKS
                && !self
                    .cfg
                    .engine_env
                    .get(scratch_eval::RUNNER_LIB_DIR)
                    .is_some_and(|p| Path::new(p).is_absolute())
            {
                return Ok(Reply::error(
                    "BREWERY_SCRATCH_CHECKS_RUNNER_LIB_DIR must be an absolute path",
                ));
            }
            if job.kind == scratch_eval::CHECKS {
                let options = scratch_eval::check_options(&job.options)?;
                for (requested, key) in [
                    (
                        options.behavior_direction.is_some(),
                        scratch_eval::CONTRAST_CACHE,
                    ),
                    (
                        options.registered_marker.is_some(),
                        scratch_eval::registered::CACHE,
                    ),
                ] {
                    if requested
                        && !self
                            .cfg
                            .engine_env
                            .get(key)
                            .is_some_and(|p| Path::new(p).is_absolute())
                    {
                        return Ok(Reply::error(format!(
                            "{key} must be an absolute path for behavior checks"
                        )));
                    }
                }
            }
            if job.kind == neuron_score::JOB
                && let Err(reason) = neuron_score_configured(&self.cfg.engine_env)
            {
                return Ok(Reply::error(reason.to_string()));
            }
            if job.kind == judge::JOB
                && let Err(reason) = judge_configured(job, &self.cfg.engine_env)
            {
                return Ok(Reply::error(reason.to_string()));
            }
            if job.kind == locate_edit::JOB {
                let backend = locate_edit::Request::parse(&job.options)?.edit.backend;
                let pin = backend.pin();
                let error = if ![pin.executable, pin.lib_dir].iter().all(|key| {
                    self.cfg
                        .engine_env
                        .get(*key)
                        .is_some_and(|path| Path::new(path).is_absolute())
                }) {
                    Some(format!(
                        "Pinned Lanternfish {} editor is not configured",
                        backend.label()
                    ))
                } else if backend.is_gpu()
                    && (self.cfg.admission.is_none()
                        || self
                            .cfg
                            .engine_env
                            .get(locate_edit::GPU_GATE)
                            .is_none_or(|v| v != "1"))
                {
                    Some(format!(
                        "{} edit requires GPU load permission and a GPU admission wrapper",
                        backend.label()
                    ))
                } else {
                    None
                };
                if let Some(error) = error {
                    return Ok(Reply::error(error));
                }
            }
            if heretic::job(&job.kind)
                && (self.cfg.admission.is_none()
                    || self
                        .cfg
                        .engine_env
                        .get(locate_edit::GPU_GATE)
                        .is_none_or(|v| v != "1")
                    || self
                        .cfg
                        .engine_env
                        .get(heretic::RUNTIME)
                        .is_none_or(|p| !Path::new(p).is_absolute()))
            {
                return Ok(Reply::error(
                    "Heretic requires a pinned runtime and GPU admission",
                ));
            }
        }
        if !self.supports_resources(action, job) {
            return Ok(Reply::error(
                "Worker does not support requested resource controls",
            ));
        }
        if self.cfg.backend_weight_download_root.is_some()
            && !(action == "start"
                && job.prompt.is_none()
                && job
                    .inputs
                    .first()
                    .is_some_and(|i| weight_source::supports(&i.kind) || i.kind == "gguf")
                && match job.kind.as_str() {
                    "weight_inspect" | "weight_propose" | weight_source::PREPARE => {
                        job.inputs.len() == 1
                    }
                    "weight_tune" => {
                        self.cfg.backend_weight_calibration_root.is_some()
                            && job.inputs.len() == 3
                            && job.inputs[1..]
                                .iter()
                                .all(|i| i.kind == "weight-calibration")
                            && job.inputs[1].path != job.inputs[2].path
                    }
                    "weight_apply" => {
                        job.inputs.len() == 2 && job.inputs[1].kind == "weight-edit-proposal"
                    }
                    _ => false,
                })
        {
            return Ok(Reply::error("unsupported backend weight job"));
        }
        if job.kind == hf_download::REGISTER {
            let reply = if self
                .cfg
                .hf_download
                .as_ref()
                .is_some_and(|config| config.allow_other_jobs)
                && action == "start"
                && job.prompt.is_none()
                && matches!(job.inputs.as_slice(), [input] if input.kind == "hf")
                && hf_download::Spec::registration(&job.options).is_ok()
            {
                Reply::new("queued", "waiting for snapshot verification")
            } else {
                Reply::error(
                    "Hugging Face registration requires a configured worker, one HF input and a full commit",
                )
            };
            return Ok(reply);
        }
        if job.kind == hf_download::PUBLISH {
            let reply = if self.cfg.hf_publish.is_some()
                && action == "start"
                && job.prompt.is_none()
                && matches!(job.inputs.as_slice(), [input] if matches!(input.kind.as_str(), "hf" | "safetensors" | "gguf"))
                && hf_download::PublishSpec::parse(&job.options).is_ok()
            {
                Reply::new("queued", "waiting to publish to Hugging Face")
            } else {
                Reply::error(
                    "Hugging Face publication needs an enabled worker, one artifact, and verified admission",
                )
            };
            return Ok(reply);
        }
        if job.kind == "hf_download" {
            let reply = if self.cfg.hf_download.is_none() {
                Reply::error("Hugging Face downloads are not configured on this worker")
            } else if action != "start" || !job.inputs.is_empty() || job.prompt.is_some() {
                Reply::error("Hugging Face downloads do not accept inputs or prompts")
            } else if hf_download::Spec::parse(&job.options).is_err() {
                Reply::error("Invalid Hugging Face download options")
            } else {
                Reply::new("queued", "waiting for download worker")
            };
            return Ok(reply);
        }
        if self
            .cfg
            .hf_download
            .as_ref()
            .is_some_and(|config| !config.allow_other_jobs)
        {
            return Ok(Reply::error(
                "This worker only runs Hugging Face download jobs",
            ));
        }
        if job
            .inputs
            .first()
            .is_some_and(|i| qwen4_direction::job(&job.kind, &i.kind))
        {
            if job.kind == neuron_score::JOB {
                ensure!(
                    action == "start" && job.inputs.len() == 1 && job.prompt.is_none(),
                    "neuron scores need one direct indexed source"
                );
                neuron_score::Options::parse(&job.options)?;
                neuron_score_configured(&self.cfg.engine_env)?;
                self.qwen4_direction_input(&job.inputs[0], &job.options)?;
            } else {
                let cache = self
                    .cfg
                    .engine_env
                    .get(scratch_eval::registered::CACHE)
                    .map(Path::new)
                    .context("registered contrast cache is not configured")?;
                let cache_md = fs::symlink_metadata(cache)?;
                ensure!(
                    action == "start"
                        && job.inputs.len() == 1
                        && job.prompt.is_none()
                        && self
                            .cfg
                            .engine_env
                            .get(qwen4_direction::RUNTIME_ENV)
                            .is_some_and(|p| Path::new(p).is_absolute())
                        && cache.is_absolute()
                        && cache.canonicalize()? == cache
                        && cache_md.is_dir()
                        && cache_md.uid() == unsafe { libc::geteuid() }
                        && cache_md.mode() & 0o077 == 0
                        && !self.cfg.source_roots.iter().any(|p| cache.starts_with(p)),
                    "Qwen4 directions need a direct source, pinned CPU runtime and private registered cache"
                );
                if job.kind == behavior_direction::JOB {
                    behavior_direction::Request::parse(&job.options)?.check_input_kind("hf")?;
                } else {
                    qwen4_direction::Screen::parse(&job.options)?;
                }
                self.qwen4_direction_input(&job.inputs[0], &job.options)?;
            }
        } else if job.kind == behavior_direction::JOB {
            let absolute = |key| {
                self.cfg
                    .engine_env
                    .get(key)
                    .is_some_and(|p| Path::new(p).is_absolute())
            };
            let allowed = action == "start"
                && job.prompt.is_none()
                && job.inputs.len() == 1
                && absolute(behavior_direction::CACHE)
                && behavior_direction::Request::parse(&job.options)
                    .and_then(|req| req.check_input_kind(&job.inputs[0].kind))
                    .is_ok()
                && if trace::is_hgn(&job.inputs[0].kind) {
                    Path::new(&job.inputs[0].path)
                        .extension()
                        .is_some_and(|ext| ext == "hgn")
                        && absolute(trace::HGN_PYTHON)
                        && absolute(trace::HGN_ASSETS)
                        && self
                            .cfg
                            .engine_env
                            .get(trace::HGN_PYTHON_SHA256)
                            .is_some_and(|s| is_digest(s))
                } else {
                    absolute(trace::EXECUTABLE) && absolute(trace::LIB_DIR)
                };
            if !allowed {
                return Ok(Reply::error(
                    "Invalid direction request or unavailable CPU trace runtime or cache",
                ));
            }
        }
        if job.kind == ablation_search::SCREEN
            && ![
                ablation_search::EXECUTABLE,
                trace::PROJECTION_LIB_DIR,
                behavior_direction::CACHE,
            ]
            .iter()
            .all(|key| {
                self.cfg
                    .engine_env
                    .get(*key)
                    .is_some_and(|p| Path::new(p).is_absolute())
            })
        {
            return Ok(Reply::error(
                "Configure the pinned CPU ablation runtime and contrast cache",
            ));
        }
        if job.kind == ablation_search::hgn::JOB {
            let absolute = |key| {
                self.cfg
                    .engine_env
                    .get(key)
                    .is_some_and(|p| Path::new(p).is_absolute())
            };
            let allowed = action == "start"
                && access.is_none()
                && job.prompt.is_none()
                && job.inputs.len() == 1
                && trace::is_hgn(&job.inputs[0].kind)
                && job.inputs[0].path.extension().is_some_and(|e| e == "hgn")
                && ablation_search::hgn::Request::parse(&job.options).is_ok()
                && absolute(trace::HGN_PYTHON)
                && absolute(trace::HGN_ASSETS)
                && absolute(behavior_direction::CACHE)
                && self
                    .cfg
                    .engine_env
                    .get(trace::HGN_PYTHON_SHA256)
                    .is_some_and(|s| is_digest(s));
            if !allowed {
                return Ok(Reply::error(
                    "Invalid HGN screen request or unavailable pinned CPU trace runtime or cache",
                ));
            }
        }
        if job.kind == trace::JOB {
            let absolute = |var| {
                self.cfg
                    .engine_env
                    .get(var)
                    .is_some_and(|p| Path::new(p).is_absolute())
            };
            let request = trace::Request::worker(&job.options, job.prompt.as_deref());
            let allowed = action == "start"
                && job.inputs.len() == 1
                && request
                    .as_ref()
                    .is_ok_and(|request| match job.inputs[0].kind.as_str() {
                        "gguf" => request.lanternfish_runtime().is_ok_and(|runtime| {
                            let (executable, lib_dir, _, _) = runtime.pins();
                            absolute(executable) && absolute(lib_dir)
                        }),
                        kind if trace::is_hgn(kind) => {
                            Path::new(&job.inputs[0].path)
                                .extension()
                                .is_some_and(|e| e == "hgn")
                                && absolute(trace::HGN_PYTHON)
                                && absolute(trace::HGN_ASSETS)
                                && self
                                    .cfg
                                    .engine_env
                                    .get(trace::HGN_PYTHON_SHA256)
                                    .is_some_and(|s| is_digest(s))
                                && request.interventions.is_empty()
                                && request.gguf_projection.is_none()
                        }
                        _ => false,
                    });
            if !allowed {
                return Ok(Reply::error(
                    "Invalid trace request or unavailable pinned CPU trace runtime",
                ));
            }
        }
        if job.kind == sensitivity::JOB {
            let allowed = action == "start"
                && job.prompt.is_none()
                && job.inputs.len() == 1
                && job.inputs[0].kind == "gguf"
                && (job.options.get(sensitivity::REVISION_PIN).is_some() == access.is_some())
                && sensitivity::Request::resolved(&job.options).is_ok_and(|(req, _)| {
                    sensitivity::configured(
                        &self.cfg.engine_env,
                        req.backend,
                        self.cfg.admission.as_deref(),
                    )
                });
            if !allowed {
                return Ok(Reply::error(
                    "Invalid sensitivity request or unavailable pinned backend",
                ));
            }
        }
        if job.kind == circuit::JOB {
            let allowed = action == "start"
                && job.prompt.is_none()
                && job.inputs.len() == 1
                && job.inputs[0].kind == "gguf"
                && circuit::Request::parse(&job.options).is_ok()
                && sensitivity::configured(&self.cfg.engine_env, locate_edit::Backend::Cpu, None);
            if !allowed {
                return Ok(Reply::error(
                    "Invalid circuit request or unavailable pinned CPU runtime",
                ));
            }
        }
        if job.kind == damage::JOB {
            let allowed = action == "start"
                && job.prompt.is_none()
                && access.is_none()
                && job.inputs.len() == 2
                && job.inputs.iter().all(|i| i.kind == "gguf")
                && damage::Request::parse(&job.options).is_ok_and(|req| {
                    damage::configured(&self.cfg.engine_env, &req, self.cfg.admission.as_deref())
                });
            if !allowed {
                return Ok(Reply::error(
                    "Invalid damage map request or unavailable pinned backend",
                ));
            }
        }
        if job.kind == qsa::JOB
            && (self.cfg.qsa_training.is_none()
                || action != "start"
                || job.prompt.is_some()
                || qsa::Spec::parse(&job.options).is_err()
                || !qsa::layout(
                    job.inputs
                        .iter()
                        .map(|i| (i.kind.as_str(), i.host.as_str(), i.path.as_path())),
                ))
        {
            return Ok(Reply::error(
                "QSA training requires the configured runtime and direct teacher, training and held-out inputs",
            ));
        }
        if job.kind != qsa::JOB
            && !matches!(action, "transfer" | "preview_transfer")
            && job
                .inputs
                .iter()
                .any(|i| matches!(i.kind.as_str(), qsa::CORPUS | qsa::INDEXER))
        {
            return Ok(Reply::error(
                "QSA artifacts and corpora are not conversion or inference inputs",
            ));
        }
        if job.options["output_format"] == hgn_recipe::FORMAT {
            if self.cfg.pinned_publication.is_some()
                || self
                    .cfg
                    .engine_env
                    .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
                || env::var_os("BREWERY_EXPECTED_SOURCE_SHA256").is_some()
            {
                return Ok(Reply::error(
                    "Native HT3/HT4 layer recipes cannot run on a source-pinned worker",
                ));
            }
            let configured = self.cfg.backend_weight_download_root.is_none()
                && self.cfg.weight_editor_host.is_none()
                && self
                    .cfg
                    .engine_env
                    .get(hgn_recipe::HELPER)
                    .is_some_and(|p| Path::new(p).is_absolute())
                && self
                    .cfg
                    .engine_env
                    .get(hgn_recipe::HELPER_SHA)
                    .is_some_and(|sha| is_digest(sha));
            if !configured
                || action != "start"
                || job.prompt.is_some()
                || !hgn_recipe::options(&job.kind, &job.options)
                || !hgn_recipe::layout(
                    job.kind == "verify",
                    job.inputs
                        .iter()
                        .map(|i| (i.kind.as_str(), i.host.as_str())),
                )
            {
                return Ok(Reply::error(
                    "Native HT3/HT4 layer recipes require a pinned helper and direct local inputs",
                ));
            }
        }
        if job.options.get("encoder_family").is_some()
            || job.options.get("encoder_revision").is_some()
        {
            let valid = action == "start"
                && matches!(job.kind.as_str(), "inspect" | "plan" | "convert" | "verify")
                && job.options["output_format"] == "gguf"
                && job.options["encoder_family"] == "rocmfpx"
                && job.options["encoder_revision"] == ROCMFPX_REVISION
                && job.prompt.is_none()
                && self.cfg.pinned_publication.is_none()
                && !self
                    .cfg
                    .engine_env
                    .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
                && self
                    .cfg
                    .engine_env
                    .get("BREWERY_GGUF_ROCMFPX_QUANTIZER")
                    .is_some_and(|path| {
                        Path::new(path).is_absolute()
                            && self.cfg.engine_env.get("BREWERY_GGUF_QUANTIZER") != Some(path)
                    })
                && self
                    .cfg
                    .engine_env
                    .get("BREWERY_GGUF_ROCMFPX_SHA256")
                    .is_some_and(|sha| is_digest(sha));
            if !valid {
                return Ok(Reply::error(
                    "Worker does not support the pinned ROCmFPX GGUF encoder",
                ));
            }
        }
        if standalone_gguf(job) {
            let source = &job.inputs[0];
            let assets = if job.kind == "verify" { 2 } else { 1 };
            let matrix = assets + 1;
            let has_matrix = job.options.get("imatrix").is_some();
            let denial = if self.cfg.pinned_publication.is_some()
                || self
                    .cfg
                    .engine_env
                    .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
                || self
                    .cfg
                    .engine_env
                    .get("BREWERY_GGUF_SAFETENSORS")
                    .map(String::as_str)
                    != Some("1")
                || !["BREWERY_GGUF_QUANTIZER", "BREWERY_GGUF_HF_EXPORTER"]
                    .iter()
                    .all(|key| {
                        self.cfg
                            .engine_env
                            .get(*key)
                            .is_some_and(|path| Path::new(path).is_absolute())
                    }) {
                Some("standalone SafeTensors GGUF is not configured on this worker")
            } else if action != "start"
                || !matches!(
                    job.kind.as_str(),
                    "inspect" | "plan" | "convert" | "verify" | scratch_eval::GGUF
                )
                || job.prompt.is_some()
                || job.inputs.len() != matrix + usize::from(has_matrix)
                || job.inputs[assets].kind != "assets"
                || (assets == 2 && job.inputs[1].kind != "gguf")
                || (has_matrix
                    && (job.options["imatrix"].as_u64() != Some(matrix as u64)
                        || job.inputs[matrix].kind != "imatrix"))
                || job.inputs.iter().any(|input| input.host != source.host)
            {
                Some(
                    "standalone SafeTensors GGUF requires direct weights, registered assets and optional imatrix",
                )
            } else {
                None
            };
            if let Some(error) = denial {
                return Ok(Reply::error(error));
            }
        }
        if job.kind == brewery_worker::exl3_layer::JOB {
            use brewery_worker::exl3_layer::{Backend, HELPER, Spec};
            let reply = if action != "start"
                || job.prompt.is_some()
                || job.inputs.len() != 1
                || job.inputs[0].kind != "safetensors"
            {
                Some("EXL3 requires one direct standalone SafeTensors input and no prompt")
            } else if self.cfg.pinned_publication.is_some()
                || self
                    .cfg
                    .engine_env
                    .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
                || !self
                    .cfg
                    .engine_env
                    .get(weight_source::GATE)
                    .is_some_and(|v| v == "1")
                || !self
                    .cfg
                    .engine_env
                    .get(HELPER)
                    .is_some_and(|v| Path::new(v).is_absolute())
                || weight_source::verify_limit(
                    self.cfg
                        .engine_env
                        .get(weight_source::VERIFY_BYTES)
                        .map(String::as_str),
                )
                .is_err()
            {
                Some("bounded EXL3 layer encoding is not configured on this worker")
            } else {
                match Spec::parse(&job.options) {
                    Ok(spec)
                        if spec.backend != Backend::Cpu && self.cfg.exl3_gpu_queue.is_none() =>
                    {
                        Some("EXL3 GPU admission is not configured on this worker")
                    }
                    Ok(_) => None,
                    Err(_) => Some("invalid EXL3 layer options"),
                }
            };
            if let Some(error) = reply {
                return Ok(Reply::error(error));
            }
        }
        if matches!(
            job.kind.as_str(),
            "weight_inspect" | "weight_propose" | "weight_tune" | "weight_apply"
        ) {
            let key = if job.kind == "weight_tune" {
                "BREWERY_WEIGHT_TUNE"
            } else {
                "BREWERY_WEIGHT_EDIT"
            };
            ensure!(
                action == "start"
                    && self.cfg.pinned_publication.is_none()
                    && !self
                        .cfg
                        .engine_env
                        .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
                    && self
                        .cfg
                        .engine_env
                        .get(key)
                        .is_some_and(|path| Path::new(path).is_absolute()),
                "weight editing is not configured on this worker"
            );
            if job
                .inputs
                .first()
                .is_some_and(|i| weight_source::supports(&i.kind))
            {
                let denial = if !self
                    .cfg
                    .engine_env
                    .get(weight_source::GATE)
                    .is_some_and(|v| v == "1")
                {
                    Some("SafeTensors weight editing is not configured on this worker")
                } else if job.options.get("packed").is_some() {
                    Some("packed weight editing is not supported for SafeTensors sources")
                } else {
                    None
                };
                if let Some(error) = denial {
                    return Ok(Reply::error(error));
                }
            }
            if let Some(packed) = job.options.get("packed") {
                ensure!(packed == true, "packed must be true when supplied");
                if self
                    .cfg
                    .engine_env
                    .get("BREWERY_WEIGHT_PACKED")
                    .map(String::as_str)
                    != Some("1")
                {
                    // Persist this denial so status can distinguish it from
                    // a Prepare request that never reached the worker.
                    return Ok(Reply::error(
                        "packed weight editing is not configured on this worker",
                    ));
                }
            }
            if job.inputs.first().is_some_and(|input| input.kind == "hgn") {
                ensure!(
                    self.cfg
                        .engine_env
                        .get("BREWERY_WEIGHT_HGN")
                        .is_some_and(|v| v == "1"),
                    "HGN weight editing is not configured on this worker"
                );
            }
            if (job.kind == "weight_inspect" && job.options.get("mode").is_some())
                || (matches!(job.kind.as_str(), "weight_propose" | "weight_tune")
                    && job.options.get("source_sha256").is_some())
            {
                ensure!(
                    self.cfg
                        .engine_env
                        .get("BREWERY_WEIGHT_VISUAL")
                        .is_some_and(|v| v == "1"),
                    "visual weight inspection is not configured on this worker"
                );
            }
        }
        Ok(Reply::new("queued", "resolving inputs"))
    }

    fn record_prepare(
        &self,
        id: &str,
        action: String,
        job: Job,
        mut reply: Reply,
    ) -> Result<Reply> {
        reply.resources_enforced = reply.state == "queued" && !job.resources.is_empty();
        if reply.state == "failed"
            && reply.error_code.is_none()
            && self.applied.as_ref().is_some_and(|a| a.unavailable())
        {
            reply.error_code = Some("setting_unavailable".into());
        }
        self.put(
            id,
            &Record {
                job: Some(job),
                action,
                reply: reply.clone(),
                cancel: false,
                inputs: BTreeMap::new(),
                pins: BTreeSet::new(),
                boot: None,
                started: None,
                started_ms: None,
                supervised: false,
                cpu_slot: None,
                snapshot: self
                    .applied
                    .as_ref()
                    .map(|applied| Box::new(applied.snapshot.clone())),
            },
        )?;
        Ok(reply)
    }

    fn pending(&self, id: &str) -> Result<Record> {
        let r = self.require(id)?;
        ensure!(r.reply.state == "queued", "job is {}", r.reply.state);
        Ok(r)
    }

    fn cancel(&self, id: &str) -> Result<Reply> {
        let cancelled = Reply::new("cancelled", "cancelled");
        let mut r = self.get(id)?.unwrap_or(Record {
            job: None,
            action: String::new(),
            reply: cancelled.clone(),
            cancel: true,
            inputs: BTreeMap::new(),
            pins: BTreeSet::new(),
            boot: None,
            started: None,
            started_ms: None,
            supervised: false,
            cpu_slot: None,
            snapshot: None,
        });
        match r.reply.state.as_str() {
            "queued" => {
                r.cancel = true;
                r.reply = cancelled;
            }
            "running" => {
                r.cancel = true;
                r.reply.progress = "cancelling; waiting for process tree".into();
            }
            // EXL3 cancellation only changes queued/running records. A late
            // cancel returns the already durable outcome and its receipt.
            _ if r
                .job
                .as_ref()
                .is_some_and(|job| job.kind == brewery_worker::exl3_layer::JOB) =>
            {
                return Ok(r.reply);
            }
            _ => {}
        }
        self.put(id, &r)?;
        if r.cancel {
            File::create(self.directory(id)?.join("cancelled"))?;
        }
        Ok(r.reply)
    }

    fn resolve(
        &self,
        id: &str,
        index: usize,
        mut input: Input,
        provided: Option<Bundle>,
        guard: File,
    ) -> Result<Value> {
        let mut guard = Some(guard);
        ensure!(
            self.cfg
                .scratch_access
                .as_ref()
                .is_none_or(|access| access.job_id == id),
            "scratch worker config is scoped to one job"
        );
        let mut r = self.pending(id)?;
        let original = r
            .job
            .as_ref()
            .and_then(|j| j.inputs.get(index))
            .context("unknown input index")?
            .clone();
        ensure!(input.kind == original.kind, "resolved input kind changed");
        let job = r.job.as_ref().unwrap();
        if strata::job(&job.kind) {
            ensure!(
                index == 0
                    && r.action == "start"
                    && provided.is_none()
                    && to_value(&input)? == to_value(&original)?,
                "STRATA jobs require an unchanged direct input"
            );
            ensure!(
                self.cfg.strata_allowed(&r.action, job) && self.cfg.strata_source_allowed(&input),
                "Source input unavailable: STRATA needs an approved source root"
            );
            let file = weight_source::open_regular(&input.path)
                .context("Source input unavailable: STRATA needs a regular file without links")?;
            input.extra.clear();
            input.extra.insert(
                strata::STAMP.into(),
                to_value(strata::Stamp::new(&file.metadata()?))?,
            );
            ensure!(
                r.inputs
                    .get(&index)
                    .is_none_or(|prior| prior.extra == input.extra),
                "STRATA source changed while resolving"
            );
            r.inputs.insert(index, input.clone());
            self.put(id, &r)?;
            return Ok(to_value(input)?);
        }
        if job.kind == weight_source::PREPARE {
            ensure!(
                index == 0
                    && r.action == "start"
                    && provided.is_none()
                    && to_value(&input)? == to_value(&original)?,
                "preparation requires an unchanged direct input"
            );
            self.prepare_source(job, &input)?;
            r.inputs.insert(index, input.clone());
            self.put(id, &r)?;
            return Ok(to_value(input)?);
        }
        if qwen4_direction::job(&job.kind, &original.kind) {
            ensure!(
                index == 0
                    && r.action == "start"
                    && provided.is_none()
                    && to_value(&input)? == to_value(&original)?,
                "Qwen4 directions require an unchanged direct input"
            );
            let resolved = self.qwen4_direction_input(&original, &job.options)?;
            r.inputs.insert(index, resolved);
            self.put(id, &r)?;
            return Ok(to_value(original)?);
        }
        if job.kind == hf_download::REGISTER {
            ensure!(
                index == 0
                    && provided.is_none()
                    && r.action == "start"
                    && to_value(&input)? == to_value(&original)?
                    && self.source(&input.path).is_ok(),
                "registration requires an unchanged, authorized direct input"
            );
            r.inputs.insert(index, original.clone());
            self.put(id, &r)?;
            return Ok(to_value(original)?);
        }
        if job.kind == hf_download::PUBLISH {
            ensure!(
                index == 0
                    && provided.is_none()
                    && r.action == "start"
                    && to_value(&input)? == to_value(&original)?,
                "publication requires an unchanged direct input"
            );
            let spec = hf_download::PublishSpec::parse(&job.options)?;
            input.path = self.hf_publish_source(&input, &spec)?;
            r.inputs.insert(index, input);
            self.put(id, &r)?;
            return Ok(to_value(original)?);
        }
        if job.kind == judge::JOB && self.cfg.weight_editor_host.is_some() {
            ensure!(
                provided.is_none()
                    && r.action == "start"
                    && to_value(&input)? == to_value(&original)?,
                "answer checks require an unchanged direct input"
            );
            r.inputs
                .insert(index, self.indexed_answer_input(&original)?);
            self.put(id, &r)?;
            return Ok(to_value(original)?);
        }
        if job.inputs.first().is_some_and(indexed_gguf_source) {
            ensure!(
                provided.is_none()
                    && r.action == "start"
                    && to_value(&input)? == to_value(&original)?,
                "indexed GGUF requires an unchanged direct input"
            );
            let resolved = if index == 0 {
                self.indexed_gguf_input(&original)?
            } else {
                self.indexed_gguf_output(&original, &job.inputs[0])?
            };
            r.inputs.insert(index, resolved);
            self.put(id, &r)?;
            // The dispatcher must not receive the private path.
            return Ok(to_value(original)?);
        }
        if job.kind == weight_source::scratch::indexed::JOB
            || job.kind == weight_source::scratch::lora::JOB
        {
            ensure!(
                index == 0 && provided.is_none() && to_value(&input)? == to_value(&original)?,
                "indexed scratch requires an unchanged direct input"
            );
            r.inputs.insert(index, original.clone());
            self.put(id, &r)?;
            return Ok(to_value(original)?);
        }
        if matches!(job.kind.as_str(), hgn_edit::JOB | hgn_checks::JOB) {
            ensure!(
                index == 0
                    && provided.is_none()
                    && input.host == original.host
                    && input.path == original.path
                    && input.extra["id"] == original.extra["id"],
                "private HGN jobs require an unchanged direct input"
            );
            let config = self
                .cfg
                .hgn_edit
                .as_ref()
                .context("private HGN jobs are not configured")?;
            input = original.clone();
            if job.kind == hgn_edit::JOB {
                let req = config.authorize(id, &r.action, job)?;
                input.path = self.hgn_parent(&input, &req)?;
            } else {
                let req = hgn_checks::authorize(config, id, &r.action, job)?;
                self.hgn_check_sources(&input, &req)
                    .map_err(|_| anyhow::anyhow!("pinned HGN check inputs are unavailable"))?;
            }
            r.inputs.insert(index, input);
            self.put(id, &r)?;
            return Ok(to_value(original)?);
        }
        let scratch_pin = self.scratch_pin(id, job, index);
        let private_job = scratch_eval::private_output(&job.kind) || scratch_pin.is_some();
        ensure!(
            !private_job || provided.is_none(),
            "Scratch jobs do not accept staged inputs"
        );
        ensure!(
            !private_job
                || self
                    .cfg
                    .scratch_access
                    .as_ref()
                    .is_some_and(|access| access.job_id == id && access.permits(&r.action, job)),
            "Scratch access does not match the job"
        );
        if index == 0 && heretic::indexed(&job.kind, &input.kind) {
            let options = heretic::Options::parse(&job.kind, &job.options)?;
            ensure!(
                provided.is_none()
                    && r.action == "start"
                    && to_value(&input)? == to_value(&original)?
                    && scratch_pin == Some(options.base_sha256.as_str()),
                "indexed Heretic requires a pinned direct input"
            );
            cache::no_symlink_open(&input.path, libc::O_PATH)?;
            input.extra.clear();
            input
                .extra
                .insert("sha256".into(), json!(options.base_sha256));
            input.extra.insert(scratch_eval::GRANT.into(), json!(true));
            r.inputs.insert(index, input.clone());
            self.put(id, &r)?;
            return Ok(to_value(input)?);
        }
        if let Some(plan) = &self.cfg.hy4_plan {
            ensure!(
                plan.validate(&r.action, job)
                    && index == 0
                    && provided.is_none()
                    && input.host == original.host
                    && input.path.as_os_str() == original.path.as_os_str(),
                "Hy4 planning does not accept staged or substituted inputs"
            );
            input.extra.clear();
            input
                .extra
                .insert("integrity_basis".into(), json!("hy4_metadata_only"));
            r.inputs.insert(index, input.clone());
            self.put(id, &r)?;
            return Ok(to_value(input)?);
        }
        let standalone = standalone_gguf(job);
        let native_hgn = job.options["output_format"] == hgn_recipe::FORMAT;
        let qsa_job = job.kind == qsa::JOB;
        ensure!(
            !qsa_job || provided.is_none(),
            "QSA training requires direct inputs"
        );
        if qsa_job {
            ensure!(
                input.path == original.path && input.host == original.host && r.action == "start",
                "invalid direct QSA input"
            );
            if let Some(pinned) = r.inputs.get(&index) {
                return Ok(to_value(pinned)?);
            }
        }
        ensure!(
            !standalone || provided.is_none(),
            "standalone SafeTensors GGUF requires direct inputs"
        );
        ensure!(
            !native_hgn || provided.is_none(),
            "native HGN layer recipes require direct inputs"
        );
        let exl3 = job.kind == brewery_worker::exl3_layer::JOB;
        let native_safe = index == 0
            && (weight_source::job(&job.kind) || exl3)
            && weight_source::supports(&input.kind);
        ensure!(
            !native_safe || provided.is_none(),
            "SafeTensors weight jobs require a direct local source"
        );
        ensure!(
            self.cfg.backend_weight_download_root.is_none() || provided.is_none(),
            "backend weight jobs do not accept staged inputs"
        );
        let mut pinned = false;
        ensure!(
            !matches!(
                job.kind.as_str(),
                sensitivity::JOB | circuit::JOB | damage::JOB
            ) || (provided.is_none() && input.host == original.host),
            "sensitivity, circuit and damage map jobs require direct sources"
        );
        let (bundle, cached) = if let Some(b) = provided {
            b.validate()?;
            ensure!(
                r.action == "preview_transfer" || r.pins.contains(&b.digest),
                "bundle not planned by job"
            );
            let ready = self.cache.ready(&b.digest);
            if ready.exists() {
                let existing: Bundle = load(&ready.join("manifest.json"))?;
                ensure!(b.files == existing.files, "resolved manifest mismatch");
            } else {
                ensure!(r.action == "preview_transfer", "cache not published");
            }
            input.path = ready.join("data");
            if b.entry != "." {
                input.path.push(&b.entry);
            }
            (b, ready.exists())
        } else {
            ensure!(
                input.path == original.path && input.host == original.host && r.action == "start",
                "invalid direct input"
            );
            let job = r.job.as_ref().unwrap();
            let weight_hgn = index == 0
                && input.kind == "hgn"
                && matches!(
                    job.kind.as_str(),
                    "weight_inspect" | "weight_propose" | "weight_tune" | "weight_apply"
                );
            let pin = self.cfg.pinned_publication.as_ref().filter(|pin| {
                index == 0
                    && input.kind == "hf"
                    && matches!(job.kind.as_str(), "inspect" | "plan" | "convert" | "verify")
                    && original.path.as_os_str() == pin.source.as_os_str()
            });
            let count = job.inputs.len();
            // Static roots retain their original policy, including where they
            // overlap a managed grant. Only consult grants as a fallback.
            let static_source = if self.cfg.backend_weight_download_root.is_none()
                && pin.is_none()
                && scratch_pin.is_none()
            {
                self.source(&input.path).ok()
            } else {
                None
            };
            let grant = if static_source.is_none()
                && self.cfg.backend_weight_download_root.is_none()
                && pin.is_none()
                && scratch_pin.is_none()
            {
                self.editor_grant(&r.action, job, index, &input)?
            } else {
                None
            };
            let bundle = if let Some(pin) = scratch_pin {
                drop(guard.take());
                let mut emit = self.progress_callback(id)?;
                let bundle = self.scratch_bundle(
                    &input.path,
                    pin,
                    &mut progress::Reporter::new(&mut emit, Some((index, count))),
                )?;
                ensure!(
                    input.path.extension().and_then(|ext| ext.to_str())
                        == Some(input.kind.as_str()),
                    "Scratch file extension does not match input kind"
                );
                bundle
            } else if let Some(pin) = pin {
                ensure!(
                    input.path.as_os_str() == pin.source.as_os_str(),
                    "invalid direct pinned input path"
                );
                drop(guard.take());
                let mut emit = self.progress_callback(id)?;
                let bundle = pin
                    .manifest(
                        &self.cfg.source_roots,
                        &mut progress::Reporter::new(&mut emit, Some((index, count))),
                    )
                    .context("Pinned publication manifest unavailable")?;
                pinned = true;
                bundle
            } else {
                let (p, boundary, expected) = if self.cfg.backend_weight_download_root.is_some() {
                    let (p, digest) = self.backend_weight_source(&input)?;
                    let boundary = if input.kind == "hf" {
                        p.clone()
                    } else {
                        p.parent().context("backend input has no parent")?.into()
                    };
                    (p, boundary, Some(digest))
                } else if let Some((p, boundary)) = static_source {
                    (p, boundary, None)
                } else if let Some((boundary, _)) = &grant {
                    (input.path.clone(), boundary.to_path_buf(), None)
                } else {
                    bail!("Source input unavailable");
                };
                if qsa_job {
                    let metadata = fs::symlink_metadata(&p)?;
                    ensure!(
                        if index == 0 {
                            metadata.is_dir()
                        } else {
                            metadata.is_file() && (1..=qsa::CORPUS_LIMIT).contains(&metadata.len())
                        },
                        "QSA training requires an HF directory and bounded regular corpus files"
                    );
                }
                if weight_hgn {
                    ensure!(
                        fs::symlink_metadata(&p)?.is_file()
                            && p.extension().is_some_and(|ext| ext == "hgn"),
                        "HGN weight jobs require a regular .hgn file, not a bundle"
                    );
                }
                if standalone {
                    let metadata = fs::symlink_metadata(&p)?;
                    ensure!(
                        if input.kind == "assets" {
                            metadata.is_dir()
                        } else {
                            metadata.is_file()
                                && (index != 0
                                    || p.extension().is_some_and(|ext| ext == "safetensors"))
                        },
                        "standalone SafeTensors GGUF requires regular files and an assets directory"
                    );
                }
                if native_hgn {
                    let metadata = fs::symlink_metadata(&p)?;
                    ensure!(
                        if input.kind == "safetensors" {
                            metadata.is_file()
                                && p.extension().is_some_and(|ext| ext == "safetensors")
                        } else {
                            metadata.is_dir()
                        },
                        "native HGN recipes require an indexed HF directory or standalone SafeTensors and an assets directory"
                    );
                }
                // A concurrent cache cleanup may not delete a direct source in use.
                if let Ok(rel) = p.strip_prefix(&self.cache.complete) {
                    r.pins.insert(
                        rel.components()
                            .next()
                            .unwrap()
                            .as_os_str()
                            .to_string_lossy()
                            .into_owned(),
                    );
                    self.put(id, &r)?;
                }
                drop(guard.take());
                let mut emit = self.progress_callback(id)?;
                let mut progress = progress::Reporter::new(
                    &mut emit as &mut dyn FnMut(&ProgressDetail) -> Result<()>,
                    Some((index, count)),
                );
                let proof = if native_safe && !exl3 {
                    if let Some(prepared) = self
                        .applied
                        .as_ref()
                        .and_then(|a| a.snapshot.settings.proof.as_ref())
                    {
                        weight_source::prepare::check(&self.cfg.root, prepared, &p, &input.kind)?;
                    }
                    weight_source::proof(&p, &input.kind, |key| {
                        self.cfg.engine_env.get(key).map(std::ffi::OsString::from)
                    })
                    .context("SafeTensors immutable publication invalid")?
                } else {
                    None
                };
                if let Some(proof) = proof {
                    let bundle = proof.bundle();
                    let digest = if bundle.entry == "." {
                        &bundle.digest
                    } else {
                        &bundle.files[0].sha256
                    };
                    ensure!(
                        expected.as_ref().is_none_or(|pin| pin == digest),
                        "SafeTensors proof does not match the registered publication digest"
                    );
                    bundle.clone()
                } else {
                    let max_bytes = if job.kind == imatrix::JOB && index == 1 {
                        ensure!(
                            fs::symlink_metadata(&p)?.is_file(),
                            "imatrix calibration must be one file"
                        );
                        imatrix::CALIBRATION_LIMIT
                    } else if native_safe {
                        let configured = self
                            .cfg
                            .engine_env
                            .get(weight_source::VERIFY_BYTES)
                            .map(String::as_str);
                        let limit = match configured {
                            Some(_) => weight_source::verify_limit(configured)?,
                            None => 0,
                        };
                        let members = weight_source::inventory(&p, &input.kind)?;
                        ensure!(
                            members
                                .iter()
                                .fold(0u64, |n, (_, m)| n.saturating_add(m.len()))
                                <= limit,
                            "{}: this SafeTensors source needs a preparation record or a valid immutable publication",
                            weight_source::PREPARE_REQUIRED
                        );
                        limit
                    } else if native_hgn {
                        if input.kind == hgn_recipe::ARCHIVE {
                            128 << 20
                        } else {
                            64 << 20
                        }
                    } else if qsa_job && index != 0 {
                        qsa::CORPUS_LIMIT
                    } else if expected.is_some() {
                        match input.kind.as_str() {
                            "weight-calibration" => 256 << 10,
                            "gguf" => 32 << 20,
                            _ => 4 << 20,
                        }
                    } else {
                        u64::MAX
                    };
                    // An exact backend download is one file, including if
                    // its name resembles a split GGUF; never open siblings.
                    let describe_kind = if expected.is_some() && input.kind == "gguf" {
                        "safetensors"
                    } else if native_safe && input.kind == "hf" {
                        cache::WEIGHT_MEMBERS
                    } else {
                        &input.kind
                    };
                    let d = cache::describe_bounded(
                        &p,
                        describe_kind,
                        &boundary,
                        "hash_input",
                        &mut progress,
                        max_bytes,
                    )?;
                    ensure!(
                        d.root.starts_with(&boundary),
                        "bundle outside the configured source root"
                    );
                    if let Some(expected) = expected {
                        let digest = if d.bundle.entry == "." {
                            &d.bundle.digest
                        } else {
                            &d.bundle
                                .files
                                .iter()
                                .find(|f| f.path == d.bundle.entry)
                                .context("backend publication member missing")?
                                .sha256
                        };
                        ensure!(*digest == expected, "backend publication hash changed");
                    }
                    d.bundle
                }
            };
            if grant.is_some() {
                // The hashing and optional immutable proof must not turn a
                // changed directory into a newly approved source.
                self.editor_grant(&r.action, job, index, &input)?;
            }
            guard = Some(self.state_lock()?);
            r = self.pending(id)?;
            (bundle, true)
        };
        if exl3 {
            let spec = brewery_worker::exl3_layer::Spec::parse(&r.job.as_ref().unwrap().options)?;
            ensure!(
                bundle.files.len() == 1
                    && bundle.files[0].path == bundle.entry
                    && bundle.files[0].sha256 == spec.source_sha256,
                "EXL3 source SHA-256 does not match the selected fingerprint"
            );
        }
        if qsa_job && index == 0 {
            qsa::check_teacher_digest(&original, &bundle.digest)?;
        }
        if qsa_job && index != 0 {
            ensure!(
                bundle.files.len() == 1 && bundle.files[0].bytes != 0,
                "QSA corpus is not a regular nonempty file"
            );
            let other = if index == 1 { 2 } else { 1 };
            ensure!(
                r.inputs
                    .get(&other)
                    .is_none_or(|input| input.extra["sha256"] != bundle.files[0].sha256),
                "QSA training and held-out corpus must have different content"
            );
        }
        if qsa_job && let Some(pinned) = r.inputs.get(&index) {
            ensure!(
                pinned.extra["bundle_sha256"] == bundle.digest,
                "QSA source changed while resolving"
            );
            return Ok(to_value(pinned)?);
        }
        input.extra = original.extra.clone();
        for k in [
            "sha256",
            "bundle_sha256",
            "bytes",
            "files",
            "cached",
            "source_host",
            "integrity_basis",
            scratch_eval::GRANT,
        ] {
            input.extra.remove(k);
        }
        if let Some(f) = bundle.files.iter().find(|f| f.path == bundle.entry) {
            input.extra.insert("sha256".into(), json!(f.sha256));
        } else if qsa_job && index == 0 {
            input.extra.insert("sha256".into(), json!(bundle.digest));
        }
        let job = r.job.as_ref().unwrap();
        if job.kind == trace::JOB {
            trace::check_model_revision(
                &job.options,
                input.extra["sha256"].as_str().unwrap_or_default(),
            )?;
        }
        if job.kind == sensitivity::JOB {
            sensitivity::Request::resolved(&job.options)?
                .0
                .check_model(input.extra["sha256"].as_str().unwrap_or_default())?;
        }
        if job.kind == circuit::JOB {
            circuit::Request::parse(&job.options)?
                .check_model(input.extra["sha256"].as_str().unwrap_or_default())?;
        }
        if job.kind == damage::JOB {
            let req = damage::Request::parse(&job.options)?;
            ensure!(
                req.hashes().get(index).copied() == input.extra["sha256"].as_str(),
                "damage map source SHA-256 mismatch"
            );
        }
        if job.kind == behavior_direction::JOB {
            let request = behavior_direction::Request::parse(&job.options)?;
            ensure!(
                input.extra["sha256"] == request.model_sha256,
                "direction model SHA-256 mismatch"
            );
        }
        input.extra.extend([
            ("bundle_sha256".into(), json!(bundle.digest)),
            ("bytes".into(), json!(bundle.bytes()?)),
            ("files".into(), json!(bundle.files)),
            ("cached".into(), json!(cached)),
            ("source_host".into(), json!(original.host)),
        ]);
        if pinned {
            input
                .extra
                .insert("integrity_basis".into(), json!("pinned_publication"));
        }
        if scratch_pin.is_some() {
            input.extra.insert(scratch_eval::GRANT.into(), json!(true));
        }
        r.inputs.insert(index, input.clone());
        self.put(id, &r)?;
        drop(guard);
        Ok(to_value(input)?)
    }

    /// Remove unpinned cache bundles and, for a full cleanup, the work
    /// directories of failed and cancelled jobs. Items move to a trash
    /// directory under the state lock and are deleted after its release.
    fn cleanup(&self, id: &str, state: File) -> Result<Reply> {
        let mut r = self.require(id)?;
        if r.reply.state != "queued" {
            return Ok(r.reply);
        }
        ensure!(r.action == "cleanup", "not a cleanup job");
        let options = r.job.as_ref().unwrap().options.as_object().unwrap();
        ensure!(
            options.keys().all(|k| k == "bundle_sha256"),
            "unknown cleanup option"
        );
        let selected = options
            .get("bundle_sha256")
            .map(|v| {
                v.as_str()
                    .filter(|s| is_digest(s))
                    .context("invalid cleanup digest")
            })
            .transpose()?
            .map(str::to_owned);
        let mut pinned = BTreeSet::new();
        let mut ended = Vec::new();
        for f in fs::read_dir(&self.jobs)? {
            let f = f?;
            let name = f.file_name();
            let Some(job_id) = name.to_str().filter(|id| token(id).is_ok()) else {
                continue;
            };
            match self.get(job_id) {
                Ok(Some(other)) if other.live() => pinned.extend(other.pins),
                Ok(Some(other)) if matches!(other.reply.state.as_str(), "failed" | "cancelled") => {
                    ended.push((job_id.to_owned(), other.job));
                }
                Ok(_) => {}
                Err(error) => {
                    // Its pins are unknown, so no bundle is safe to remove.
                    eprintln!("Unreadable worker job record {job_id}: {error:#}");
                    r.reply = Reply::error(format!(
                        "cleanup removed nothing: the record of job {job_id} cannot be read"
                    ));
                    self.put(id, &r)?;
                    return Ok(r.reply);
                }
            }
        }
        let trash = self.cfg.root.join("trash");
        fs::create_dir_all(&trash)?;
        let mut removed = BTreeSet::new();
        let mut skipped = BTreeSet::new();
        for dir in [&self.cache.complete, &self.cache.partial] {
            for f in fs::read_dir(dir)? {
                let f = f?;
                let digest = f.file_name().to_string_lossy().into_owned();
                if !is_digest(&digest)
                    || selected.as_ref().is_some_and(|s| *s != digest)
                    || !f.file_type()?.is_dir()
                {
                    continue;
                }
                if pinned.contains(&digest) {
                    skipped.insert(digest);
                } else {
                    let place = dir.file_name().unwrap_or_default().to_string_lossy();
                    fs::rename(f.path(), trash.join(format!("{place}-{digest}-{id}")))?;
                    removed.insert(digest);
                }
            }
            File::open(dir)?.sync_all()?;
        }
        let mut swept = BTreeSet::new();
        let mut indexed = Vec::new();
        if selected.is_none() {
            for (job_id, job) in ended {
                let work = self.directory(&job_id)?.join("work");
                if fs::symlink_metadata(&work).is_ok_and(|m| m.is_dir()) {
                    fs::rename(&work, trash.join(format!("work-{job_id}-{id}")))?;
                    swept.insert(job_id.clone());
                }
                // Indexed scratch can be on another filesystem. An ended job
                // never starts again, so it can be removed without a rename.
                if job.is_some_and(|job| job.kind == weight_source::scratch::indexed::JOB) {
                    let private = self.indexed_work(&job_id)?;
                    if private != work && fs::symlink_metadata(&private).is_ok_and(|m| m.is_dir()) {
                        indexed.push(private);
                        swept.insert(job_id);
                    }
                }
            }
        }
        drop(state);
        for entry in fs::read_dir(&trash)? {
            fs::remove_dir_all(entry?.path())?;
        }
        for private in indexed {
            fs::remove_dir_all(private)?;
        }
        // The cache lock is exclusive, so no digest lock is in use.
        let locks = self.cfg.root.join(DIGEST_LOCKS);
        if locks.is_dir() {
            fs::remove_dir_all(locks)?;
        }
        let _state = self.state_lock()?;
        r = self.require(id)?;
        if r.reply.state == "queued" {
            r.reply = Reply::success(json!({"removed":removed,"skipped":skipped,"swept":swept}));
            self.put(id, &r)?;
        }
        Ok(r.reply)
    }

    /// Transfers of one digest serialize; different digests do not. Cleanup
    /// takes the same file exclusively, so it sees no transfer.
    fn cache_lock(&self, digest: &str) -> Result<(File, File)> {
        ensure!(is_digest(digest), "invalid cache digest");
        let all = supervised::lock_file(&self.cfg.root.join("cache.lock"))?;
        fs2::FileExt::lock_shared(&all)?;
        let locks = self.cfg.root.join(DIGEST_LOCKS);
        fs::create_dir_all(&locks)?;
        Ok((all, lock(&locks.join(digest))?))
    }

    /// Shared digest lock for chunk writes so sibling files in the same bundle
    /// write in parallel while still serializing against `Plan`, `Seal`, and
    /// `Cleanup`. Per-file exclusion happens inside `Cache::write`.
    fn cache_write_lock(&self, digest: &str) -> Result<(File, File)> {
        ensure!(is_digest(digest), "invalid cache digest");
        let all = supervised::lock_file(&self.cfg.root.join("cache.lock"))?;
        fs2::FileExt::lock_shared(&all)?;
        let locks = self.cfg.root.join(DIGEST_LOCKS);
        fs::create_dir_all(&locks)?;
        let entry = supervised::lock_file(&locks.join(digest))?;
        fs2::FileExt::lock_shared(&entry)?;
        Ok((all, entry))
    }

    fn prepare_configured(
        &self,
        id: &str,
        action: String,
        job: Job,
        settings: &worker_settings::Settings,
    ) -> Result<worker_settings::ConfiguredReply> {
        settings.verify()?;
        // A retry gets the recorded answer, also when a tool changed since.
        if let Some(record) = self.get(id)?
            && let (Some(old), Some(snapshot)) = (&record.job, &record.snapshot)
        {
            ensure!(
                record.action == action
                    && to_value(old)? == to_value(&job)?
                    && snapshot.settings.digest == settings.digest,
                "job ID already has a different request"
            );
            return Ok(worker_settings::ConfiguredReply {
                reply: record.reply,
                settings: receipt(snapshot),
            });
        }
        let configured = self.configured(settings, None)?;
        let _state = self.state_lock()?;
        let reply = configured.prepare(id, action, job)?;
        let snapshot = &configured.applied.as_ref().expect("configured").snapshot;
        Ok(worker_settings::ConfiguredReply {
            reply,
            settings: receipt(snapshot),
        })
    }

    fn handle(&self, request: Rpc) -> Result<Value> {
        // The later steps of a configured job use its recorded settings. A
        // failure report needs none, so that a job can always end. Pure staging
        // and launch RPCs skip redundant tool and executable hashing.
        if self.applied.is_none()
            && let Rpc::Resolve { id, .. }
            | Rpc::Start { id }
            | Rpc::Plan { id, .. }
            | Rpc::Write { id, .. }
            | Rpc::Seal { id, .. } = &request
            && let Some(record) = self.record(id)?
            && let Some(snapshot) = record.snapshot
        {
            let mode = match &request {
                Rpc::Resolve { .. } => configure::BuildMode::Job,
                _ => configure::BuildMode::Staging,
            };
            return self
                .configured_with(&snapshot.settings, mode, record.job.as_ref())?
                .handle(request);
        }
        ensure!(
            self.cfg.scratch_access.is_none()
                || matches!(
                    &request,
                    Rpc::Prepare { .. }
                        | Rpc::PrepareConfigured { .. }
                        | Rpc::Resolve { .. }
                        | Rpc::Start { .. }
                        | Rpc::Status { .. }
                        | Rpc::Cancel { .. }
                        | Rpc::Finish { .. }
                        | Rpc::TraceRead { .. }
                ),
            "scratch worker config does not allow source or cache RPCs"
        );
        ensure!(
            self.cfg.weight_editor_host.is_none()
                || !matches!(
                    &request,
                    Rpc::Plan { .. }
                        | Rpc::Seal { .. }
                        | Rpc::Write { .. }
                        | Rpc::Cleanup { .. }
                        | Rpc::Read { .. }
                        | Rpc::Describe { .. }
                        | Rpc::TraceRead { .. }
                ),
            "Remote editor does not permit transfer or cache operations"
        );
        ensure!(
            self.cfg.hy4_plan.is_none()
                || matches!(
                    &request,
                    Rpc::Prepare { .. }
                        | Rpc::PrepareConfigured { .. }
                        | Rpc::Resolve { .. }
                        | Rpc::Start { .. }
                        | Rpc::Status { .. }
                        | Rpc::Cancel { .. }
                        | Rpc::Finish { .. }
                ),
            "Hy4 metadata worker does not support this operation"
        );
        // Reads/description may hash large files; they never mutate durable state.
        let request = match request {
            Rpc::PrepareConfigured {
                id,
                action,
                job,
                settings,
            } => {
                return Ok(to_value(
                    self.prepare_configured(&id, action, job, &settings)?,
                )?);
            }
            Rpc::TraceRead { id, slice } => {
                let root = self.cfg.root.join("trace-results");
                let Some(result) = self.get(&id)?.and_then(|record| {
                    (record.reply.state == "succeeded"
                        && record.job.is_some_and(|job| job.kind == trace::JOB))
                    .then_some(record.reply.result)
                    .flatten()
                }) else {
                    return Ok(to_value(trace::ReadReply::Missing)?);
                };
                let _trace = lock(&self.cfg.root.join("trace.lock"))?;
                let dir = root.join(&id);
                if !root.exists() || !dir.exists() {
                    return Ok(to_value(trace::ReadReply::Missing)?);
                }
                ensure!(fs::symlink_metadata(root)?.is_dir(), "invalid trace store");
                return Ok(to_value(trace::read(&dir, &slice, &result)?)?);
            }
            Rpc::Answers { request } => {
                return Ok(to_value(answer_cache::handle(&self.cfg.root, request)?)?);
            }
            Rpc::Storage { request } => return Ok(to_value(self.storage(request)?)?),
            Rpc::Describe { input } => {
                ensure!(
                    input.kind != strata::KIND,
                    "STRATA jobs do not accept staged inputs"
                );
                let (p, root) = self
                    .source(&input.path)
                    .context("Source input unavailable")?;
                let d = cache::describe(
                    &p,
                    &input.kind,
                    &root,
                    "hash_input",
                    &mut progress::Reporter::new(&mut |_: &ProgressDetail| Ok(()), None),
                )?;
                ensure!(
                    d.root.starts_with(root),
                    "bundle outside the configured source root"
                );
                return Ok(to_value(d)?);
            }
            Rpc::Read {
                root,
                entry,
                offset,
                max,
            } => {
                let (_, boundary) = self
                    .source(&root.join(&entry.path))
                    .context("Source input unavailable")?;
                return Ok(json!(cache::read(&root, &[boundary], &entry, offset, max)?));
            }
            request => request,
        };
        // Only cache mutations serialize against cache publication/cleanup.
        // Status and cancellation do not wait for full-file transfer hashing.
        if let Rpc::StageProgress { id, detail } = &request {
            let base = self.directory(id)?;
            ensure!(
                base.is_dir() && !base.join("cancelled").exists(),
                "job unavailable or cancelled"
            );
            ensure!(
                detail.valid()
                    && matches!(
                        (detail.phase.as_str(), detail.unit),
                        ("inventory_input", ProgressUnit::Files)
                            | ("hash_input", ProgressUnit::Bytes)
                            | ("copy_input", ProgressUnit::Bytes)
                    )
                    && detail.input_index.is_some_and(|i| i <= 128)
                    && detail.input_count.is_some_and(|n| n <= 128),
                "invalid staging progress"
            );
            let record = self.pending(id)?;
            ensure!(
                Self::active_input(&record)
                    .is_some_and(|(i, n)| detail.input_index == Some(i as u64 + 1)
                        && detail.input_count == Some(n as u64)),
                "obsolete staging progress"
            );
            let mut detail = detail.clone();
            detail.updated_at_ms = progress::now_ms();
            let file = if detail.phase == "copy_input" {
                "relay-progress.json"
            } else {
                "worker-progress.json"
            };
            let _ = progress::publish(&base.join(file), &detail);
            return Ok(Value::Null);
        }
        if let Rpc::Status { id } = &request {
            // State files are published by atomic rename. No lock is needed
            // for status, even while another command writes/syncs a chunk.
            let Some(mut r) = self.get(id)? else {
                return Ok(to_value(Reply::new("missing", "not found"))?);
            };
            let base = self.directory(id)?;
            // A live supervisor owns the job. Report it as running, so that no
            // caller launches it again and hashes its inputs a second time.
            if r.reply.state == "queued" && r.supervised {
                r.reply.state = "running".into();
                if r.reply.progress != WAITING_FOR_SLOT {
                    r.reply.progress = "launching on worker".into();
                }
                return Ok(to_value(r.reply)?);
            }
            if r.reply.state == "running"
                && !r.cancel
                && let (Some(started), Some(job)) = (r.started, r.job.as_ref())
            {
                let admission = if strata::job(&job.kind) || job.kind == weight_source::PREPARE {
                    false
                } else if job.kind == exl3_layer::JOB {
                    exl3_layer::Spec::parse(&job.options)
                        .is_ok_and(|spec| spec.backend != exl3_layer::Backend::Cpu)
                } else if job.kind == locate_edit::JOB {
                    locate_edit::Request::parse(&job.options)
                        .is_ok_and(|request| request.edit.backend.is_gpu())
                } else if job.kind == sensitivity::JOB {
                    sensitivity::Request::resolved(&job.options)
                        .is_ok_and(|(request, _)| request.backend.is_gpu())
                } else if job.kind == damage::JOB {
                    damage::Request::parse(&job.options)
                        .is_ok_and(|request| request.backend.is_gpu())
                } else if heretic::job(&job.kind) {
                    true
                } else if matches!(
                    job.kind.as_str(),
                    trace::JOB | circuit::JOB | behavior_direction::JOB
                ) || scratch_eval::private_output(&job.kind)
                {
                    false
                } else {
                    self.cfg.admission.is_some()
                };
                r.reply.progress = report::live(&base, &job.kind, admission, started);
            }
            if !r.cancel {
                let detail = match r.reply.state.as_str() {
                    "queued" => {
                        let local = progress::read(&base.join("worker-progress.json"), 0);
                        let relay = progress::read(&base.join("relay-progress.json"), 0);
                        let detail = match (local, relay) {
                            (Some(mut local), Some(relay))
                                if local.input_index == relay.input_index
                                    && local.phase == "copy_input"
                                    && local.completed >= relay.completed =>
                            {
                                local.threads = relay.threads;
                                Some(bound_progress(local, 0))
                            }
                            (Some(local), Some(relay))
                                if relay.updated_at_ms >= local.updated_at_ms
                                    && matches!(
                                        local.phase.as_str(),
                                        "plan_transfer" | "copy_input"
                                    ) =>
                            {
                                Some(relay)
                            }
                            (Some(local), _) => Some(local),
                            (None, relay) => relay,
                        };
                        detail.filter(|p| {
                            p.input_count.is_none_or(|n| {
                                r.job.as_ref().is_some_and(|j| j.inputs.len() as u64 == n)
                            }) && p
                                .input_index
                                .is_none_or(|i| !r.inputs.contains_key(&(i as usize - 1)))
                        })
                    }
                    "running" => r.started_ms.and_then(|started| {
                        if self
                            .cfg
                            .hy4_plan
                            .as_ref()
                            .is_some_and(|p| p.encode.is_some())
                        {
                            progress::hy4_encode(&base, started)
                        } else {
                            progress::read(&base.join("worker-progress.json"), started)
                                .filter(|p| {
                                    matches!(p.phase.as_str(), "inventory_output" | "verify_output")
                                        || p.phase == "hash_input"
                                            && r.job
                                                .as_ref()
                                                .is_some_and(|j| j.kind == weight_source::PREPARE)
                                })
                                .or_else(|| progress::engine(&base, started))
                        }
                    }),
                    _ => None,
                };
                if let Some(detail) = detail {
                    progress::apply(&mut r.reply, detail);
                }
            }
            return Ok(to_value(r.reply)?);
        }
        let _digest = match &request {
            Rpc::Plan { bundle, .. } => Some(self.cache_lock(&bundle.digest)?),
            Rpc::Write { digest, .. } => Some(self.cache_write_lock(digest)?),
            Rpc::Seal { digest, .. } => Some(self.cache_lock(digest)?),
            _ => None,
        };
        let _cleanup = if matches!(&request, Rpc::Cleanup { .. }) {
            Some(lock(&self.cfg.root.join("cache.lock"))?)
        } else {
            None
        };
        let state = self.state_lock()?;
        match request {
            Rpc::HfToken(request) => {
                use hf_download::TokenRequest::*;
                let path = self
                    .cfg
                    .hf_token_path()
                    .context("Hugging Face settings are unavailable")?;
                let private = private_file::PrivateFile::open(path)
                    .map_err(|_| anyhow::anyhow!("Hugging Face token storage unavailable"))?;
                if matches!(request, Slot) {
                    return Ok(json!(private.slot_id().map_err(|_| anyhow::anyhow!(
                        "Hugging Face token storage unavailable"
                    ))?));
                }
                if !matches!(request, Status | Generation) {
                    ensure!(
                        self.active_records()?.is_empty(),
                        "worker has queued or running jobs"
                    );
                }
                let result = match request {
                    Status => private.configured(),
                    Set { token } => {
                        ensure!(
                            hf_download::valid_token(&token),
                            "invalid Hugging Face token format"
                        );
                        private.change(Some(&token))
                    }
                    Remove { generation } => {
                        ensure!(is_digest(&generation), "invalid credential generation");
                        private.remove_generation(&generation)
                    }
                    Generation => {
                        return Ok(json!(private.generation().map_err(|_| {
                            anyhow::anyhow!("Hugging Face token storage unavailable")
                        })?));
                    }
                    Slot => unreachable!(),
                };
                Ok(json!(result.map_err(|_| anyhow::anyhow!(
                    "Hugging Face token storage unavailable"
                ))?))
            }
            Rpc::Prepare { id, action, job } => Ok(to_value(self.prepare(&id, action, job)?)?),
            Rpc::Status { .. } => unreachable!(),
            Rpc::Cancel { id } => Ok(to_value(self.cancel(&id)?)?),
            Rpc::Plan {
                id,
                bundle,
                preview,
            } => {
                let mut r = self.pending(&id)?;
                ensure!(
                    r.job.as_ref().is_none_or(|job| !matches!(
                        job.kind.as_str(),
                        hgn_edit::JOB
                            | hgn_checks::JOB
                            | weight_source::scratch::indexed::JOB
                            | weight_source::scratch::lora::JOB
                            | strata::INSPECT
                            | strata::VERIFY
                    )),
                    "direct-input jobs do not accept staged inputs"
                );
                ensure!(
                    preview == (r.action == "preview_transfer") && r.action != "cleanup",
                    "plan action mismatch"
                );
                bundle.validate()?;
                if !preview {
                    r.pins.insert(bundle.digest.clone());
                    self.put(&id, &r)?;
                }
                drop(state);
                let active = Self::active_input(&r);
                let mut emit = self.progress_callback(&id)?;
                let plan = self.cache_for(&r).plan(
                    &bundle,
                    preview,
                    &mut progress::Reporter::new(&mut emit, active),
                )?;
                Ok(to_value(plan)?)
            }
            Rpc::Write {
                id,
                digest,
                entry,
                offset,
                data,
            } => {
                let r = self.pending(&id)?;
                ensure!(r.pins.contains(&digest), "unplanned digest");
                let active = Self::active_input(&r);
                drop(state);
                let base = self.directory(&id)?;
                let recent =
                    progress::read(&base.join("worker-progress.json"), 0).is_some_and(|p| {
                        p.phase == "copy_input"
                            && progress::now_ms().saturating_sub(p.updated_at_ms)
                                < progress::INTERVAL.as_millis() as u64
                    });
                let mut emit = self.progress_callback(&id)?;
                let mut reporter = progress::Reporter::new(
                    &mut emit as &mut dyn FnMut(&ProgressDetail) -> Result<()>,
                    active,
                );
                let (next, _) = self.cache_for(&r).write(
                    &digest,
                    &entry,
                    offset,
                    data,
                    (!recent).then_some(&mut reporter),
                )?;
                Ok(json!(next))
            }
            Rpc::Seal { id, digest } => {
                let r = self.pending(&id)?;
                ensure!(r.pins.contains(&digest), "unplanned digest");
                drop(state);
                let active = Self::active_input(&r);
                let mut emit = self.progress_callback(&id)?;
                self.cache
                    .seal(&digest, &mut progress::Reporter::new(&mut emit, active))?;
                Ok(Value::Null)
            }
            Rpc::Resolve {
                id,
                index,
                input,
                bundle,
            } => self.resolve(&id, index, input, bundle, state),
            Rpc::Finish {
                id,
                failure,
                result,
            } => {
                let mut r = self.require(&id)?;
                if r.reply.state == "queued" {
                    if let Some(err) = failure {
                        r.reply = Reply::error(staging_error(&err));
                    } else {
                        ensure!(
                            matches!(r.action.as_str(), "preview_transfer" | "transfer")
                                && r.inputs.len() == r.job.as_ref().unwrap().inputs.len(),
                            "transfer inputs unresolved"
                        );
                        let mut result = result
                            .filter(Value::is_object)
                            .context("invalid transfer result")?;
                        result["inputs"] = to_value(r.inputs.values().collect::<Vec<_>>())?;
                        r.reply = Reply::success(result);
                    }
                    self.put(&id, &r)?;
                }
                Ok(to_value(r.reply)?)
            }
            Rpc::Cleanup { id } => Ok(to_value(self.cleanup(&id, state)?)?),
            Rpc::Start { id } => {
                let mut r = self.require(&id)?;
                // A queued record with a supervisor is already launched.
                if r.reply.state != "queued" || r.supervised {
                    return Ok(to_value(r.reply)?);
                }
                ensure!(
                    r.action == "start" && r.inputs.len() == r.job.as_ref().unwrap().inputs.len(),
                    "job inputs unresolved"
                );
                let base = self.directory(&id)?;
                let Some(claim) = self.claim_supervisor(&id)? else {
                    return Ok(to_value(r.reply)?);
                };
                // The new process inherits the lock, so no reader can see a
                // launched job without one.
                r.supervised = true;
                self.put(&id, &r)?;
                if let Err(error) = process::detach(&self.cfg_path, &base, &id, &claim) {
                    eprintln!("Cannot launch the worker supervisor: {error:#}");
                    r.reply = Reply::error("cannot launch the worker supervisor");
                    self.put(&id, &r)?;
                    return Ok(to_value(r.reply)?);
                }
                Ok(to_value(Reply::new("queued", "launch submitted"))?)
            }
            Rpc::Describe { .. }
            | Rpc::Read { .. }
            | Rpc::SuggestPaths(_)
            | Rpc::TraceRead { .. }
            | Rpc::Answers { .. }
            | Rpc::Storage { .. }
            | Rpc::Stat(_)
            | Rpc::GgufEligibility(_)
            | Rpc::DirectionModel(_)
            | Rpc::OfflineInferenceProbe { .. }
            | Rpc::QsaProbe
            | Rpc::Protocol
            | Rpc::SettingsProbe { .. }
            | Rpc::PrepareConfigured { .. }
            | Rpc::DescribeProgress { .. }
            | Rpc::StageProgress { .. } => unreachable!(),
        }
    }
}

mod process;
mod report;

fn offline_inference_probe(kind: &str, timeout_secs: Option<u64>) -> Result<Value> {
    let pin = match kind {
        "gguf" => runtime_eval::LLAMA_PIN,
        "hf" => runtime_eval::HF_RECORDS_PIN,
        "quality" => gguf_quality::TOOL_PIN,
        _ => bail!("invalid offline runtime kind"),
    };
    let worker = Worker::open()?;
    let cfg = &worker.cfg;
    let work = tempfile::Builder::new()
        .prefix(".offline-probe-")
        .tempdir_in(&cfg.root)?;
    let mut command = Command::new(&cfg.engine);
    let mut out = tempfile::tempfile_in(work.path())?;
    let mut err = tempfile::tempfile_in(work.path())?;
    command
        .current_dir(work.path())
        .env_clear()
        .envs(&cfg.engine_env)
        .env(
            "BREWERY_CONVERTER_DISK_RESERVE_BYTES",
            worker.disk_floor(None).to_string(),
        )
        .args(["--offline-inference-probe", kind])
        .stdin(Stdio::null())
        .stderr(err.try_clone()?);
    // The transport can time out before the worker's engine responds.
    // Do not leave the engine running if this RPC is killed.
    supervised::isolate(&mut command);
    let timeout = timeout_secs.unwrap_or(if kind == "hf" { 120 } else { 30 });
    ensure!(
        (1..=if kind == "hf" { 600 } else { 30 }).contains(&timeout),
        "invalid offline runtime probe timeout"
    );
    let mut child = command.stdout(out.try_clone()?).spawn()?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout);
    loop {
        if let Some(status) = child.try_wait()? {
            if !status.success() {
                use std::io::{Seek, SeekFrom};
                let len = err.metadata().map_or(0, |m| m.len());
                let start = len.saturating_sub(4096);
                let mut tail = Vec::new();
                if err.seek(SeekFrom::Start(start)).is_ok() {
                    let _ = (&err).take(4096).read_to_end(&mut tail);
                }
                let text = String::from_utf8_lossy(&tail);
                let text = text.trim();
                if !text.is_empty() {
                    eprintln!("offline runtime probe ({kind}) failed ({status}): {text}");
                }
                bail!("offline runtime probe failed");
            }
            use std::io::Seek;
            out.rewind()?;
            let mut reply: Value = decode_limited(out, 4096)?;
            let object = reply
                .as_object_mut()
                .context("invalid offline runtime probe reply")?;
            // The configured pin is independent of the engine's receipt.
            // Never accept an expected pin supplied by the engine.
            object.remove("expected_sha256");
            object.insert("protocol".into(), json!(PROTOCOL));
            if object.get("ready") == Some(&Value::Bool(true))
                && let Some(expected) = cfg.engine_env.get(pin).filter(|s| is_digest(s))
            {
                object.insert("expected_sha256".into(), json!(expected));
            }
            return Ok(reply);
        }
        if out.metadata()?.len() > 4096 {
            supervised::signal_group(child.id(), libc::SIGKILL);
            let _ = child.wait();
            bail!("offline runtime probe output exceeded its limit");
        }
        if std::time::Instant::now() >= deadline {
            supervised::signal_group(child.id(), libc::SIGKILL);
            let _ = child.wait();
            return Ok(
                json!({"ready":false,"protocol":PROTOCOL,"reason":if kind == "hf" {
                    format!("HF runtime probe timed out after {timeout} s")
                } else {
                    "Pinned offline runtime probe timed out".into()
                }}),
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

fn main() {
    if env::args().skip(1).eq(["--version"]) {
        println!("{}", brewery_worker::version_line("brewery-worker"));
        return;
    }
    unsafe {
        libc::umask(0o077);
    }
    let result = (|| -> Result<Option<Value>> {
        let args: Vec<_> = env::args().skip(1).collect();
        match args.as_slice() {
            [op, supervisor, marker, engine @ ..] if op == "admitted" => {
                process::admitted(supervisor.parse()?, Path::new(marker), engine)
            }
            [op] if op == "rpc" => {
                // Only a transfer chunk can be larger than other requests.
                let mut body = Vec::new();
                std::io::stdin()
                    .lock()
                    .take(CHUNK_LIMIT + 1)
                    .read_to_end(&mut body)?;
                let length = body.len() as u64;
                ensure!(length <= CHUNK_LIMIT, "JSON exceeds limit");
                let request: Rpc = serde_json::from_slice(&body)?;
                ensure!(
                    length <= LIMIT || matches!(request, Rpc::Write { .. }),
                    "JSON exceeds limit"
                );
                let value = match request {
                    Rpc::Protocol => json!({"protocol": PROTOCOL}),
                    // Read-only: it creates no state and starts no job.
                    Rpc::SettingsProbe { settings } => {
                        let (cfg, _, mut applied) =
                            configure::build(&settings, configure::BuildMode::Probe, None)?;
                        process::resolve_device(&cfg, &mut applied.snapshot.effective);
                        to_value(worker_settings::ProbeReply {
                            digest: settings.digest.clone(),
                            effective: applied.snapshot.effective,
                        })?
                    }
                    Rpc::OfflineInferenceProbe { kind, timeout_secs } => {
                        offline_inference_probe(&kind, timeout_secs)?
                    }
                    // Do not initialize or lock worker state for this read-only RPC.
                    Rpc::QsaProbe => {
                        let (cfg, _) = Config::load()?;
                        let qsa = cfg
                            .qsa_training
                            .as_ref()
                            .context("QSA runtime is not configured")?;
                        let mut command = qsa.command(
                            &format!("brewery-qsa-probe-{}", std::process::id()),
                            "QSA runtime readiness",
                            "1",
                            "18",
                        );
                        command
                            .arg(&cfg.engine)
                            .arg("--qsa-probe")
                            .envs(&cfg.engine_env)
                            .stdin(Stdio::null());
                        qsa.configure(&mut command);
                        // The controller waits 30 s for this call.
                        let output = supervised::capture(
                            &mut command,
                            supervised::Limits {
                                deadline: std::time::Duration::from_secs(25),
                                stall: None,
                                stdout: 4096,
                            },
                        )?;
                        let receipt: Value = decode_limited(output.stdout.as_slice(), 4096)?;
                        ensure!(
                            output.status.success() && qsa::probe_receipt(&receipt),
                            "QSA GPU runtime probe did not pass"
                        );
                        receipt
                    }
                    Rpc::SuggestPaths(SuggestRequest { prefix }) => {
                        to_value(suggestions::run(prefix)?)?
                    }
                    Rpc::Stat(StatRequest { path }) => {
                        let reply = suggestions::within_limit(move || stat::get(&path))?
                            .context("worker path check timed out")?;
                        to_value(reply)?
                    }
                    Rpc::GgufEligibility(job) => gguf_eligibility(job)?,
                    Rpc::DirectionModel(request) => {
                        let worker = Worker::open()?;
                        let inspected = (|| -> Result<_> {
                            ensure!(worker.cfg.hy4_plan.is_none(), "not a Library source worker");
                            request.check()?;
                            let (path, _) = worker.source(&request.path)?;
                            if request.kind == "hf" {
                                ensure!(path == request.path, "unexpected HF source path");
                                return direction_model::inspect_indexed(&request);
                            }
                            direction_model::inspect(
                                cache::no_symlink_open(&path, libc::O_RDONLY)?,
                                &request,
                            )
                        })();
                        if let Err(err) = &inspected {
                            eprintln!("cannot inspect direction model: {err}");
                        }
                        to_value(inspected.ok())?
                    }
                    Rpc::DescribeProgress {
                        input,
                        index,
                        count,
                    } => {
                        ensure!(index < count && count <= 128, "invalid input index");
                        let w = Worker::open()?;
                        ensure!(
                            w.cfg.hy4_plan.is_none(),
                            "Hy4 metadata worker does not describe bundles"
                        );
                        ensure!(
                            w.cfg.scratch_access.is_none(),
                            "scratch worker config does not describe bundles"
                        );
                        ensure!(
                            w.cfg.weight_editor_host.is_none(),
                            "Remote editor does not permit transfer or cache operations"
                        );
                        let (p, root) =
                            w.source(&input.path).context("Source input unavailable")?;
                        let mut emit = |detail: &ProgressDetail| -> Result<()> {
                            let mut out = std::io::stdout().lock();
                            serde_json::to_writer(&mut out, &json!({"progress":detail}))?;
                            writeln!(out)?;
                            out.flush()?;
                            Ok(())
                        };
                        ensure!(
                            input.kind != strata::KIND,
                            "STRATA jobs do not accept staged inputs"
                        );
                        to_value(cache::describe(
                            &p,
                            &input.kind,
                            &root,
                            "hash_input",
                            &mut progress::Reporter::new(&mut emit, Some((index, count))),
                        )?)?
                    }
                    request => Worker::open()?.handle(request)?,
                };
                Ok(Some(value))
            }
            [op, id] if op == "supervise" => {
                process::supervise(&Worker::open()?, id)?;
                Ok(None)
            }
            [op, receipt, tree, output] if op == "build-weight-chunk-index" => {
                let sha256 =
                    weight_source::build_chunk_index(Path::new(receipt), tree, Path::new(output))?;
                Ok(Some(json!({"sha256": sha256})))
            }
            _ => bail!("usage: brewery-worker rpc"),
        }
    })();
    match result {
        Ok(Some(value)) => {
            println!("{}", json!({"ok":value}));
        }
        Ok(None) => {}
        Err(e) => {
            if env::args().nth(1).as_deref() == Some("rpc") {
                println!("{}", json!({"error":format!("{e:#}")}));
            } else {
                let _ = writeln!(std::io::stderr(), "{e:#}");
                std::process::exit(1);
            }
        }
    }
}

fn neuron_score_configured(env: &BTreeMap<String, String>) -> Result<()> {
    ensure!(
        [
            qwen4_direction::RUNTIME_ENV,
            qwen4_direction::ROCM_RUNTIME_ENV
        ]
        .iter()
        .any(|key| env.get(*key).is_some_and(|p| Path::new(p).is_absolute())),
        "neuron scores need the pinned runtime: set {} for this worker",
        qwen4_direction::RUNTIME_ENV
    );
    Ok(())
}

/// The files that a judged answer check needs before it starts.
fn judge_configured(job: &Job, env: &BTreeMap<String, String>) -> Result<()> {
    let options = judge::Options::parse(&job.options)?;
    runtime_eval::configured("gguf", env)?;
    ensure!(
        env.get(scratch_eval::registered::CACHE)
            .is_some_and(|p| Path::new(p).is_absolute()),
        "{} must be an absolute path for judged answer checks",
        scratch_eval::registered::CACHE
    );
    ensure!(
        options.judge != judge::JudgeKind::Local
            || env
                .get(judge::JUDGE)
                .is_some_and(|p| Path::new(p).is_absolute())
                && env.get(judge::JUDGE_PIN).is_some_and(|p| is_digest(p)),
        "no local judge: set {} and {} for this worker",
        judge::JUDGE,
        judge::JUDGE_PIN
    );
    Ok(())
}

#[cfg(test)]
mod worker_tests {
    use super::*;

    #[test]
    fn public_error_redacts_filesystem_paths_but_preserves_urls_and_labels() {
        let generic =
            "Worker could not admit this job; check source access and worker configuration";
        assert_eq!(
            public_error(&anyhow::anyhow!("open /private/model.gguf failed")),
            generic
        );
        assert_eq!(
            public_error(&anyhow::anyhow!("bad path (/etc/shadow)")),
            generic
        );
        assert_eq!(
            public_error(&anyhow::anyhow!("cannot read \"/var/lib/secret\"")),
            generic
        );
        let url_msg = "Hub request to https://huggingface.co/owner/model failed with 404";
        assert_eq!(public_error(&anyhow::anyhow!("{url_msg}")), url_msg);
        let local_url = "Endpoint http://127.0.0.1:8080/v1/completions returned 503";
        assert_eq!(public_error(&anyhow::anyhow!("{local_url}")), local_url);
        let label = "Native HT3/HT4 layer recipes require direct local inputs";
        assert_eq!(public_error(&anyhow::anyhow!("{label}")), label);
    }
}
