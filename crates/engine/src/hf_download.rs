//! Fetch public model snapshots with a provisioned, pinned hfr executable.
pub(crate) mod auth;

use crate::{progress::Progress, supervise, Job};
use anyhow::{ensure, Context, Result};
use brewery_hash_pool::ProgressEvent;
use brewery_worker::{
    absolute, available, decode_limited,
    hf_download::{is_commit, safe_tree_path, Config, FileIdentity, Spec, REGISTER},
    is_digest, tree_digest, Entry,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::{self, File},
    io::Read,
    os::unix::{fs::MetadataExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const MAX_ENTRIES: usize = 4096;
const METADATA_LIMIT: u64 = 4 * 1024 * 1024;
const SIDECAR_FLOOR: u64 = 65536;
const XET_SCRATCH_BYTES: u64 = 32 * 1024 * 1024;
const TRANSFER_SCAN_INTERVAL: Duration = Duration::from_secs(1);
const HFR_STDERR_TAIL: usize = 4096;

/// Sanitize a bounded stderr tail from `hfr` before writing to the engine log.
fn sanitize_hfr_stderr(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    text.lines()
        .map(|line| {
            let lower = line.to_ascii_lowercase();
            if lower.contains("authorization:") || lower.contains("bearer ") || line.contains("hf_")
            {
                "[redacted credential line]"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Drain `hfr` stderr into a bounded tail so it never blocks or hits `RLIMIT_FSIZE`.
fn drain_hfr_stderr(
    pipe: Option<std::process::ChildStderr>,
) -> Option<thread::JoinHandle<Vec<u8>>> {
    pipe.map(|mut pipe| {
        thread::spawn(move || {
            let mut tail = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) => return tail,
                    Ok(n) => {
                        tail.extend_from_slice(&chunk[..n]);
                        let excess = tail.len().saturating_sub(HFR_STDERR_TAIL);
                        if excess > 0 {
                            tail.drain(..excess);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => return tail,
                }
            }
        })
    })
}
const POLICY: TransferPolicy = TransferPolicy {
    range_chunk_mib: 32,
    xet_buffer_mib: 64,
    xet_chunk_cache_bytes: 0,
    xet_shard_cache_bytes: 0,
};

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
struct TransferPolicy {
    range_chunk_mib: u64,
    xet_buffer_mib: u64,
    xet_chunk_cache_bytes: u64,
    xet_shard_cache_bytes: u64,
}

#[derive(Deserialize)]
pub(super) struct ModelInfo {
    pub(super) id: String,
    pub(super) sha: String,
    private: bool,
    gated: Value,
}

#[derive(Deserialize)]
struct Row {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    size: u64,
    oid: String,
    lfs: Option<Lfs>,
    #[serde(rename = "xetHash")]
    xet: Option<String>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

#[derive(Deserialize, Serialize, PartialEq, Eq)]
pub(super) struct Expected {
    pub(super) bytes: u64,
    pub(super) blob: String,
    pub(super) lfs: Option<String>,
    xet: Option<String>,
}

#[derive(Deserialize, Serialize, PartialEq, Eq)]
pub(super) struct Inventory {
    origin: String,
    repo: String,
    commit: String,
    pub(super) files: BTreeMap<String, Expected>,
    policy: TransferPolicy,
    fixture_xet_cas_port: Option<u16>,
}

pub(super) fn page<T: DeserializeOwned>(
    client: &ureq::Agent,
    url: &str,
    token: Option<&str>,
) -> Result<(T, Option<String>)> {
    let mut request = client.get(url);
    if let Some(token) = token {
        let mut bearer = ureq::http::HeaderValue::from_str(&format!("Bearer {token}"))
            .map_err(|_| anyhow::anyhow!("invalid Hub credential"))?;
        bearer.set_sensitive(true);
        request = request.header("Authorization", bearer);
    }
    let mut response = request.call().map_err(hub_error)?;
    ensure!(
        response.status() == 200,
        "{}",
        hub_status(response.status().as_u16())
    );
    let next = response
        .headers()
        .get("link")
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.split(',').find(|link| link.contains("rel=\"next\"")))
        .map(|link| -> Result<String> {
            let (_, address) = link.split_once('<').context("invalid Hub pagination")?;
            let (url, _) = address.split_once('>').context("invalid Hub pagination")?;
            Ok(url.into())
        })
        .transpose()?;
    let body = metadata_body(&mut response)?;
    Ok((body, next))
}

/// A closed set of categories: the operator acts differently on each one.
fn hub_status(code: u16) -> &'static str {
    match code {
        300..=399 => "Hub repository or file moved; use its current name",
        401 | 403 => "Hub refused access; check the token and the repository access",
        404 => "Hub repository, revision or file was not found",
        429 => "Hub rate limit reached; retry later",
        500..=599 => "Hub server error; retry later",
        _ => "unexpected Hub metadata status",
    }
}

fn hub_error(error: ureq::Error) -> anyhow::Error {
    match error {
        ureq::Error::StatusCode(code) => anyhow::anyhow!(hub_status(code)),
        _ => anyhow::anyhow!("Hub metadata request failed: cannot reach the Hub"),
    }
}

fn metadata_body<T: DeserializeOwned>(
    response: &mut ureq::http::Response<ureq::Body>,
) -> Result<T> {
    decode_limited(response.body_mut().as_reader(), METADATA_LIMIT)
        .map_err(|_| anyhow::anyhow!("invalid or oversized Hub metadata"))
}

impl Row {
    fn file(self) -> Result<(String, Expected)> {
        ensure!(
            self.kind == "file" && is_commit(&self.oid),
            "Hub tree lacks a Git blob identity"
        );
        let lfs = self
            .lfs
            .map(|lfs| -> Result<String> {
                ensure!(
                    is_digest(&lfs.oid) && lfs.size == self.size,
                    "invalid Hub LFS identity or size"
                );
                Ok(lfs.oid)
            })
            .transpose()?;
        ensure!(
            self.xet
                .as_deref()
                .is_none_or(|hash| is_digest(hash) && lfs.is_some()),
            "invalid Hub Xet hash or missing independent LFS checksum"
        );
        Ok((
            self.path,
            Expected {
                bytes: self.size,
                blob: self.oid,
                lfs,
                xet: self.xet,
            },
        ))
    }
}

/// The Hub accepts up to 1,000 paths; smaller batches also bound the response
/// size. Each batch must return exactly its requested files at the commit.
pub(super) fn committed_paths(
    client: &ureq::Agent,
    endpoint: &str,
    repo: &str,
    commit: &str,
    token: &str,
    paths: &[&str],
) -> Result<BTreeMap<String, Expected>> {
    ensure!(is_commit(commit), "invalid publication commit");
    let mut bearer = ureq::http::HeaderValue::from_str(&format!("Bearer {token}"))
        .map_err(|_| anyhow::anyhow!("invalid Hub credential"))?;
    bearer.set_sensitive(true);
    let url = format!("{endpoint}/api/models/{repo}/paths-info/{commit}");
    let mut files = BTreeMap::new();
    for batch in paths.chunks(256) {
        let mut pending: BTreeSet<_> = batch.iter().copied().collect();
        ensure!(
            pending.len() == batch.len() && pending.iter().all(|name| safe_tree_path(name)),
            "invalid publication verification paths"
        );
        let mut response = client
            .post(&url)
            .header("Authorization", bearer.clone())
            .send_form(
                batch
                    .iter()
                    .map(|name| ("paths", *name))
                    .chain([("expand", "false")]),
            )
            .map_err(hub_error)?;
        ensure!(
            response.status() == 200,
            "{}",
            hub_status(response.status().as_u16())
        );
        let rows: Vec<Row> = metadata_body(&mut response)?;
        for row in rows {
            ensure!(
                pending.remove(row.path.as_str()),
                "unexpected or duplicate Hub verification path"
            );
            let (path, file) = row.file()?;
            ensure!(
                files.insert(path, file).is_none(),
                "duplicate Hub verification path"
            );
        }
        ensure!(
            pending.is_empty(),
            "published commit is missing a staged file"
        );
    }
    Ok(files)
}

pub(super) fn metadata_client() -> ureq::Agent {
    ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(30)))
        .build()
        .into()
}

pub(super) fn inventory(
    origin: String,
    spec: &Spec,
    token: Option<&str>,
    fixture_xet_cas_port: Option<u16>,
) -> Result<Inventory> {
    let client = metadata_client();
    let api = format!("{origin}/api/models/{}", spec.repo_id);
    let revision = spec.revision.replace('/', "%2F");
    let (info, _): (ModelInfo, _) = page(&client, &format!("{api}/revision/{revision}"), token)?;
    ensure!(
        info.id.eq_ignore_ascii_case(&spec.repo_id)
            && is_commit(&info.sha)
            && (!info.private
                && (info.gated == false
                    || (token.is_some()
                        && matches!(info.gated.as_str(), Some("auto" | "manual")))))
            && (!is_commit(&spec.revision) || spec.revision == info.sha),
        "Hub did not identify an accessible immutable public model"
    );
    let prefix = format!("{api}/tree/{}?", info.sha);
    let mut url = format!("{prefix}recursive=true&expand=false");
    let mut inventory = Inventory {
        origin,
        repo: spec.repo_id.clone(),
        commit: info.sha,
        files: BTreeMap::new(),
        policy: POLICY,
        fixture_xet_cas_port,
    };
    let mut listed = BTreeSet::new();
    for _ in 0..32 {
        let (rows, next): (Vec<Row>, _) = page(&client, &url, token)?;
        for row in rows {
            if let Some(name) = &spec.filename {
                if &row.path != name {
                    continue;
                }
            }
            ensure!(
                listed.len() < MAX_ENTRIES && listed.insert(row.path.clone()),
                "duplicate or oversized Hub tree"
            );
            // A skipped name never reaches the file system.
            if skippable(&row.path) {
                if row.kind != "directory" {
                    eprintln!("skipped a Hub file with an unsupported name");
                }
                continue;
            }
            ensure!(safe_tree_path(&row.path), "unsafe Hub tree");
            if row.kind == "directory" {
                continue;
            }
            let (path, file) = row.file()?;
            inventory.files.insert(path, file);
        }
        match next {
            None => {
                ensure!(
                    !inventory.files.is_empty(),
                    "requested model file or snapshot was not found"
                );
                ensure!(
                    inventory
                        .dirs()
                        .iter()
                        .all(|dir| !inventory.files.contains_key(dir)),
                    "conflicting file and directory paths in Hub tree"
                );
                return Ok(inventory);
            }
            Some(next) => {
                ensure!(
                    next.starts_with(&prefix) && next.len() <= 4096 && next != url,
                    "invalid Hub pagination"
                );
                url = next;
            }
        }
    }
    anyhow::bail!("Hub tree pagination limit exceeded")
}

/// A name outside the path rule that is not a weight file. Traversal and
/// reserved names stay errors.
fn skippable(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    !safe_tree_path(path)
        && path
            .split('/')
            .all(|part| !matches!(part, "" | "." | "..") && !part.eq_ignore_ascii_case(".git"))
        && ![
            ".safetensors",
            ".gguf",
            ".bin",
            ".pt",
            ".pth",
            ".ckpt",
            ".h5",
            ".msgpack",
            ".onnx",
            ".npz",
        ]
        .iter()
        .any(|suffix| lower.ends_with(suffix))
}

impl Inventory {
    fn has_xet(&self) -> bool {
        self.files.values().any(|file| file.xet.is_some())
    }

    fn dirs(&self) -> BTreeSet<String> {
        self.files
            .keys()
            .flat_map(|name| name.match_indices('/').map(|(i, _)| name[..i].to_owned()))
            .collect()
    }

    fn bytes(&self) -> Result<u64> {
        self.files.values().try_fold(0u64, |sum, f| {
            sum.checked_add(f.bytes).context("model size overflow")
        })
    }
}

fn scan(root: &Path, inv: &Inventory, partial: bool, existing: bool) -> Result<(u64, u64)> {
    scan_with_identity(root, inv, partial, existing, None)
}

fn scan_with_identity(
    root: &Path,
    inv: &Inventory,
    partial: bool,
    existing: bool,
    mut identity: Option<&mut BTreeMap<PathBuf, Stamp>>,
) -> Result<(u64, u64)> {
    let root_meta = fs::symlink_metadata(root)?;
    ensure!(root_meta.is_dir(), "unsafe download stage");
    if let Some(identity) = &mut identity {
        identity.insert(PathBuf::new(), Stamp::new(&root_meta));
    }
    let dirs = inv.dirs();
    let mut stack = vec![root.to_path_buf()];
    let (mut bytes, mut files) = (0u64, 0u64);
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            let name = path
                .strip_prefix(root)?
                .to_str()
                .context("unsafe stage name")?;
            let md = match fs::symlink_metadata(&path) {
                Ok(md) => md,
                // hfr renames the partial and removes its journal on finish.
                Err(e) if partial && e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
            };
            if md.is_dir() {
                // Clients and local Python imports create these root
                // directories. They are not Hub files and are never read.
                if existing && matches!(name, ".cache" | "__pycache__") {
                    continue;
                }
                ensure!(dirs.contains(name), "unexpected directory in download");
                if let Some(identity) = &mut identity {
                    identity.insert(name.into(), Stamp::new(&md));
                }
                stack.push(path);
            } else {
                ensure!(
                    md.is_file() && (existing || md.nlink() == 1),
                    "untrusted file type in download"
                );
                if let Some(expected) = inv.files.get(name) {
                    ensure!(
                        md.len() == expected.bytes,
                        "download file size differs from metadata"
                    );
                    bytes += expected.bytes;
                    files += 1;
                    if let Some(identity) = &mut identity {
                        identity.insert(name.into(), Stamp::new(&md));
                    }
                } else if partial {
                    let (name, journal) =
                        if let Some(name) = name.strip_suffix(".incomplete.chunks") {
                            (name, true)
                        } else {
                            (
                                name.strip_suffix(".incomplete")
                                    .context("unexpected stage file")?,
                                false,
                            )
                        };
                    let expected = inv.files.get(name).context("unexpected stage file")?;
                    let cap = if journal {
                        expected.bytes.max(SIDECAR_FLOOR)
                    } else {
                        expected.bytes
                    };
                    ensure!(md.len() <= cap, "download staging byte limit exceeded");
                } else {
                    anyhow::bail!("unexpected file in download");
                }
            }
        }
    }
    if !partial {
        ensure!(
            files == inv.files.len() as u64,
            "download inventory incomplete"
        );
    }
    Ok((bytes, files))
}

fn prepare_stage(root: &Path, inv: &Inventory) -> Result<PathBuf> {
    let manifest = root.join("inventory.json");
    let data = root.join("data");
    if root.exists() {
        let reuse = brewery_worker::load::<Inventory>(&manifest).is_ok_and(|old| old == *inv)
            && scan(&data, inv, true, false).is_ok();
        if reuse {
            // Only completed Xet payloads are reusable. The pinned client
            // does not guarantee a durable mid-file Xet resume.
            reset_xet_partials(
                &data,
                inv.files
                    .iter()
                    .filter(|(_, f)| f.xet.is_some())
                    .map(|(name, _)| name.as_str()),
            )?;
            return Ok(data);
        }
        fs::remove_dir_all(root)?;
    }
    fs::create_dir(root)?;
    fs::create_dir(&data)?;
    brewery_worker::atomic(&manifest, inv)?;
    Ok(data)
}

fn reset_xet_partials<'a>(data: &Path, names: impl IntoIterator<Item = &'a str>) -> Result<()> {
    for name in names {
        for suffix in [".incomplete", ".incomplete.chunks"] {
            match fs::remove_file(data.join(format!("{name}{suffix}"))) {
                Ok(()) => (),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}

fn check_xet_scratch(home: &Path) -> Result<()> {
    let (mut left, mut entries) = (XET_SCRATCH_BYTES, 256usize);
    let mut dirs = vec![home.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            entries = entries
                .checked_sub(1)
                .context("too many Xet scratch entries")?;
            let md = match fs::symlink_metadata(&path) {
                Ok(md) => md,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
            };
            if md.is_dir() {
                dirs.push(path);
            } else {
                ensure!(md.is_file() && md.nlink() == 1, "unsafe Xet scratch entry");
                left = left
                    .checked_sub(md.len())
                    .context("Xet scratch limit exceeded")?;
            }
        }
    }
    Ok(())
}

/// Space for the files that are not complete yet: payload, partial and
/// journal. A finished file already has its space.
fn transfer_budget(inv: &Inventory, data: &Path) -> Result<u64> {
    inv.files.iter().try_fold(0u64, |budget, (name, f)| {
        let done = match fs::symlink_metadata(data.join(name)) {
            Ok(meta) => meta.is_file() && meta.len() == f.bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(e.into()),
        };
        if done {
            return Ok(budget);
        }
        f.bytes
            .max(SIDECAR_FLOOR)
            .checked_mul(3)
            .and_then(|need| budget.checked_add(need))
            .context("stage size overflow")
    })
}

fn transfer(
    cfg: &Config,
    inv: &Inventory,
    data: &Path,
    home: &Path,
    endpoint: &str,
    pg: &Progress,
    reserve: u64,
) -> Result<()> {
    // Group only equal-size files: RLIMIT_FSIZE then caps total payload growth
    // even if a repeated tree request unexpectedly returns different sizes.
    let mut groups: BTreeMap<(bool, u64), Vec<&str>> = BTreeMap::new();
    for (name, f) in &inv.files {
        let cap = f.bytes.max(SIDECAR_FLOOR);
        groups.entry((f.xet.is_some(), cap)).or_default().push(name);
    }
    let mut budget = transfer_budget(inv, data)?;
    if inv.has_xet() {
        budget = budget
            .checked_add(XET_SCRATCH_BYTES)
            .context("stage size overflow")?;
    }
    ensure!(
        available(data)?.saturating_sub(reserve) >= budget,
        "insufficient target disk for download"
    );
    let mut phase = pg.start_for(
        "hf_download_transfer",
        "bytes",
        Some(inv.bytes()?),
        Some(inv.files.len() as u64),
        None,
    );
    let mut files_done = 0;
    let deadline = Instant::now() + Duration::from_secs(24 * 3600);
    for ((xet, cap), names) in groups.into_iter().rev() {
        for batch in names.chunks(64) {
            let mut retries = if xet { 2 } else { 0 };
            loop {
                let mut command = Command::new(&cfg.hfr);
                command
                    .env_clear()
                    .env("HOME", home)
                    .env("HF_HOME", home)
                    .env("XDG_CACHE_HOME", home)
                    .env("HF_ENDPOINT", endpoint)
                    .env("HF_HUB_DISABLE_TELEMETRY", "1")
                    .env("HF_XET_CACHE", home.join("xet"))
                    .env(
                        "HF_XET_CHUNK_CACHE_SIZE_BYTES",
                        POLICY.xet_chunk_cache_bytes.to_string(),
                    )
                    .env(
                        "HF_XET_SHARD_CACHE_SIZE_LIMIT",
                        POLICY.xet_shard_cache_bytes.to_string(),
                    )
                    .env("HF_XET_LOG_DEST", "")
                    .env("RUST_LOG", "off")
                    .env("TMPDIR", home)
                    .current_dir(home)
                    .args([
                        "-j",
                        "4",
                        "download",
                        "--repo-type",
                        "model",
                        "--revision",
                        &inv.commit,
                        "--transfer",
                        if xet { "xet" } else { "range" },
                        "--chunk-mib",
                        &POLICY.range_chunk_mib.to_string(),
                        "--xet-buffer-mib",
                        &POLICY.xet_buffer_mib.to_string(),
                        "--verify",
                        "--local-dir",
                    ])
                    .arg(data)
                    .arg("--")
                    .arg(&inv.repo)
                    .args(batch)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped());
                unsafe {
                    command.pre_exec(move || {
                        let limit = libc::rlimit {
                            rlim_cur: cap,
                            rlim_max: cap,
                        };
                        if libc::setrlimit(libc::RLIMIT_FSIZE, &limit) != 0 {
                            return Err(std::io::Error::last_os_error());
                        }
                        let no_core = libc::rlimit {
                            rlim_cur: 0,
                            rlim_max: 0,
                        };
                        if libc::setrlimit(libc::RLIMIT_CORE, &no_core) != 0 {
                            return Err(std::io::Error::last_os_error());
                        }
                        Ok(())
                    });
                }
                let mut child = supervise::spawn(&mut command).context("cannot run pinned hfr")?;
                let stderr_handle = drain_hfr_stderr(child.stderr.take());
                // Bytes on disk and the CPU and I/O of the client both count.
                let (mut last, mut moved) = (0, Instant::now());
                let mut last_scan: Option<Instant> = None;
                let result = loop {
                    let poll = (|| -> Result<Option<bool>> {
                        let exited = child.try_wait()?.map(|status| status.success());
                        let due = exited.is_some()
                            || last_scan.is_none_or(|at| at.elapsed() >= TRANSFER_SCAN_INTERVAL);
                        if due {
                            last_scan = Some(Instant::now());
                            if xet {
                                check_xet_scratch(home)?;
                            }
                            let (bytes, files) = scan(data, inv, true, false)?;
                            phase.set_completed(bytes);
                            for _ in files_done..files {
                                phase.file_done();
                            }
                            files_done = files;
                            if exited.is_none() {
                                let now = bytes.wrapping_add(supervise::activity(child.id()));
                                if now != last {
                                    (last, moved) = (now, Instant::now());
                                }
                                ensure!(
                                    moved.elapsed() < supervise::STALL,
                                    "Hugging Face download stalled"
                                );
                            }
                        }
                        ensure!(
                            Instant::now() < deadline,
                            "Hugging Face download deadline exceeded"
                        );
                        Ok(exited)
                    })();
                    match poll {
                        Ok(Some(success)) => break Ok(success),
                        Ok(None) => thread::sleep(Duration::from_millis(200)),
                        Err(error) => break Err(error),
                    }
                };
                if result.is_err() {
                    supervise::kill_group(&mut child);
                }
                let stderr_tail = stderr_handle
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                let success = result?;
                if success {
                    break;
                }
                if !stderr_tail.is_empty() {
                    let sanitized = sanitize_hfr_stderr(&stderr_tail);
                    let trimmed = sanitized.trim();
                    if !trimmed.is_empty() {
                        eprintln!("hfr stderr: {trimmed}");
                    }
                }
                ensure!(
                    retries > 0,
                    "hfr {} transfer or verification failed",
                    if xet { "native Xet" } else { "range" }
                );
                reset_xet_partials(data, batch.iter().copied())?;
                thread::sleep(Duration::from_secs(3 - retries));
                retries -= 1;
            }
        }
    }
    phase.finish();
    Ok(())
}

pub(crate) fn verify_offline(receipt: Value, path: &Path) -> Result<()> {
    absolute(path)?;
    ensure!(
        matches!(
            receipt["kind"].as_str(),
            Some("hf_register" | "hf_download")
        ) && receipt["verified"] == true,
        "expected a verified Hugging Face snapshot receipt"
    );
    let commit = receipt["commit"]
        .as_str()
        .filter(|value| is_commit(value))
        .context("snapshot receipt has no immutable commit")?;
    let mut options = json!({"repo_id":receipt["repo_id"], "revision": commit});
    if let Some(filename) = receipt.get("filename") {
        options["filename"] = filename.clone();
    }
    let spec = Spec::parse(&options)?;
    brewery_worker::hf_download::validate_files(&spec, &receipt)?;
    let files: Vec<FileIdentity> = serde_json::from_value(receipt["files"].clone())?;
    let inv = Inventory {
        origin: String::new(),
        repo: spec.repo_id,
        commit: commit.into(),
        policy: POLICY,
        fixture_xet_cas_port: None,
        files: files
            .iter()
            .map(|f| {
                (
                    f.path.clone(),
                    Expected {
                        bytes: f.bytes,
                        blob: f.git_oid.clone(),
                        lfs: f.lfs_sha256.clone(),
                        xet: None,
                    },
                )
            })
            .collect(),
    };
    let pg = Progress::disabled();
    let observed = verify(&inv, path, &pg, true)?;
    let expected: BTreeMap<_, _> = files
        .iter()
        .map(|f| (f.path.as_str(), f.sha256.as_str()))
        .collect();
    ensure!(
        observed
            .iter()
            .all(|f| expected.get(f.path.as_str()) == Some(&f.sha256.as_str())),
        "local snapshot SHA-256 does not match its receipt"
    );
    Ok(())
}

fn verify(
    inv: &Inventory,
    data: &Path,
    pg: &Progress,
    existing: bool,
) -> Result<Vec<FileIdentity>> {
    let snapshot = existing.then(|| snapshot_identity(data, inv)).transpose()?;
    if !existing {
        scan(data, inv, false, false)?;
    }
    let mut phase = pg.start_for(
        "hf_download_verify",
        "bytes",
        Some(inv.bytes()?),
        Some(inv.files.len() as u64),
        None,
    );
    let entries: Vec<(&String, &Expected)> = inv.files.iter().collect();
    let hashed = brewery_hash_pool::map_observed(
        &entries,
        |_, &(name, expected), advance| {
            let path = data.join(name);
            let mut f = brewery_worker::weight_source::open_regular_linked(&path)?;
            let meta = f.metadata()?;
            ensure!(
                meta.is_file() && (existing || meta.nlink() == 1) && meta.len() == expected.bytes,
                "unexpected download file metadata"
            );
            if let Some(expected_stamps) = &snapshot {
                ensure!(
                    expected_stamps.get(Path::new(name)) == Some(&Stamp::new(&meta)),
                    "snapshot file changed before hashing"
                );
            }
            let mut git = expected.lfs.is_none().then(|| {
                let mut git = Sha1::new();
                git.update(format!("blob {}\0", expected.bytes));
                git
            });
            let mut sha = Sha256::new();
            let mut buffer = vec![0u8; 1024 * 1024];
            let mut read = 0u64;
            loop {
                let n = match f.read(&mut buffer) {
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    result => result?,
                };
                if n == 0 {
                    break;
                }
                read += n as u64;
                ensure!(
                    read <= expected.bytes,
                    "download file grew during verification"
                );
                sha.update(&buffer[..n]);
                if let Some(git) = &mut git {
                    git.update(&buffer[..n]);
                }
                advance(n as u64)?;
            }
            let sha256 = format!("{:x}", sha.finalize());
            let valid = match (git, &expected.lfs) {
                (Some(git), None) => format!("{:x}", git.finalize()) == expected.blob,
                (None, Some(lfs)) => lfs == &sha256,
                _ => false,
            };
            if !valid || read != expected.bytes {
                // hfr skips an existing same-size file. Allow a clean retry of
                // this item rather than retaining a permanently poisoned stage.
                if !existing {
                    let _ = fs::remove_file(&path);
                }
                anyhow::bail!("download checksum or size did not match the pinned Hub inventory");
            }
            if !existing {
                f.sync_all()?;
            } else {
                ensure!(
                    Stamp::new(&meta) == Stamp::new(&f.metadata()?),
                    "snapshot file changed during hashing"
                );
            }
            Ok(FileIdentity::new(
                Entry {
                    path: name.clone(),
                    sha256,
                    bytes: read,
                },
                expected.blob.clone(),
                expected.lfs.clone(),
            ))
        },
        |slot, index, event| {
            let path = data.join(entries[index].0);
            match event {
                ProgressEvent::Started => {
                    phase.file(&path);
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        phase.assign(slot, name);
                    }
                }
                ProgressEvent::Advanced(bytes) => phase.advance(bytes),
                ProgressEvent::Finished => {
                    phase.unassign(slot);
                    phase.file_done();
                }
                ProgressEvent::Stopped => phase.unassign(slot),
            }
            Ok(())
        },
    );
    phase.finish();
    let files = hashed?;
    if let Some(initial) = snapshot {
        ensure!(
            snapshot_identity(data, inv)? == initial,
            "snapshot inventory or file identity changed during verification"
        );
    } else {
        for dir in inv.dirs().iter().rev() {
            File::open(data.join(dir))?.sync_all()?;
        }
        File::open(data)?.sync_all()?;
    }
    Ok(files)
}

#[derive(PartialEq, Eq)]
struct Stamp {
    inode: (u64, u64),
    bytes: u64,
    mode: u32,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl Stamp {
    fn new(m: &fs::Metadata) -> Self {
        Self {
            inode: (m.dev(), m.ino()),
            bytes: m.len(),
            mode: m.mode(),
            modified: (m.mtime(), m.mtime_nsec()),
            changed: (m.ctime(), m.ctime_nsec()),
        }
    }
}

fn snapshot_identity(root: &Path, inv: &Inventory) -> Result<BTreeMap<PathBuf, Stamp>> {
    let mut stamps = BTreeMap::new();
    scan_with_identity(root, inv, false, true, Some(&mut stamps))?;
    Ok(stamps)
}

pub(crate) fn run(job: &Job, cwd: &Path, pg: &Progress) -> Result<Value> {
    let existing = job.kind == REGISTER;
    ensure!(
        job.prompt.is_none()
            && (if existing {
                matches!(job.inputs.as_slice(), [input] if input.kind == "hf" && input.id.is_some())
            } else {
                job.inputs.is_empty()
            }),
        "invalid Hugging Face source or prompt"
    );
    let spec = if existing {
        Spec::registration(&job.options)?
    } else {
        Spec::parse(&job.options)?
    };
    let config = env::var_os("BREWERY_HF_DOWNLOAD_CONFIG").context("download is not configured")?;
    let (cfg, root, reserve): (Config, PathBuf, u64) = brewery_worker::load(Path::new(&config))?;
    cfg.validate()?;
    absolute(&root)?;
    let published = if existing {
        let path = &job.inputs[0].path;
        absolute(path)?;
        path.clone()
    } else {
        let path = cwd.join("download");
        ensure!(!path.exists(), "download already published");
        path
    };
    let step = pg.start("hf_download_resolve", "items", None);
    let token = cfg
        .token_file
        .as_deref()
        .map(auth::read_token)
        .transpose()?
        .flatten();
    let inv = inventory(
        cfg.endpoint(),
        &spec,
        token.as_deref(),
        cfg.fixture_xet_cas_port,
    )?;
    step.finish();
    let bytes = inv.bytes()?;
    ensure!(
        bytes > 0 && bytes <= cfg.max_bytes,
        "model exceeds configured download size"
    );
    if existing {
        let files = verify(&inv, &published, pg, true)?;
        let sha256 = tree_digest(&files.iter().map(FileIdentity::entry).collect::<Vec<_>>());
        return Ok(json!({
            "kind": REGISTER, "repo_id": spec.repo_id, "revision": spec.revision,
            "commit": inv.commit, "verified": true, "files": files,
            "library_model_id": job.inputs[0].id,
            "artifact": {"kind":"hf","path":published,"bytes":bytes,"sha256":sha256}
        }));
    }
    let data = prepare_stage(&root, &inv)?;
    // Clean a prior cancelled attempt before making new client scratch.
    let client_root = root.join("client");
    if client_root.exists() {
        fs::remove_dir_all(&client_root)?;
    }
    fs::create_dir(&client_root)?;
    let home = tempfile::tempdir_in(&client_root)?;
    // hfr must not follow Hub-provided redirects or pagination directly,
    // even for a public range-only download.
    let broker = auth::Broker::start(&inv, token, fs::read_dir(&data)?.next().is_some())?;
    transfer(
        &cfg,
        &inv,
        &data,
        home.path(),
        broker.endpoint(),
        pg,
        reserve,
    )?;
    drop(broker);
    let files = verify(&inv, &data, pg, false)?;
    let mut artifact = published.clone();
    let sha256 = if let Some(filename) = &spec.filename {
        artifact.push(filename);
        files[0].sha256.clone()
    } else {
        tree_digest(&files.iter().map(FileIdentity::entry).collect::<Vec<_>>())
    };
    let kind = spec.artifact_kind();
    let mut receipt = json!({
        "kind": "hf_download", "repo_id":spec.repo_id, "revision": spec.revision,
        "commit": inv.commit, "verified": true, "files": files,
        "artifact": {"kind":kind,"path":artifact,"bytes":bytes,"sha256":sha256}
    });
    if let Some(filename) = spec.filename {
        receipt["filename"] = json!(filename);
    }
    // Leave the verified bytes in the private stage. The worker checks them
    // again and commits the rename against cancellation.
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resume_budgets_only_for_incomplete_files() {
        let data = tempfile::tempdir().unwrap();
        let file = |bytes| Expected {
            bytes,
            blob: "a".repeat(40),
            lfs: None,
            xet: None,
        };
        let inv = Inventory {
            origin: String::new(),
            repo: "owner/model".into(),
            commit: "b".repeat(40),
            files: [
                ("done".into(), file(1 << 20)),
                ("next".into(), file(100_000)),
            ]
            .into(),
            policy: POLICY,
            fixture_xet_cas_port: None,
        };
        assert_eq!(
            transfer_budget(&inv, data.path()).unwrap(),
            3 * ((1 << 20) + 100_000)
        );
        fs::write(data.path().join("done"), vec![0; 1 << 20]).unwrap();
        assert_eq!(transfer_budget(&inv, data.path()).unwrap(), 300_000);
    }

    #[test]
    fn only_harmless_names_are_skipped_and_errors_are_distinct() {
        for name in ["figure (1).png", "R\u{e9}sum\u{e9}.md", "-notes.txt"] {
            assert!(skippable(name), "{name}");
        }
        for name in [
            "config.json",
            "../x.png",
            "a/.git/x(1)",
            "model (1).safetensors",
        ] {
            assert!(!skippable(name), "{name}");
        }
        let codes = [302, 401, 404, 429, 503].map(hub_status);
        assert_eq!(BTreeSet::from(codes).len(), codes.len());
    }

    #[test]
    fn parallel_verify_checks_git_and_lfs_files_and_cleans_corrupt_partials() {
        let dir = tempfile::tempdir().unwrap();
        let a_bytes = b"config payload";
        let b_bytes = b"lfs weight shard payload";
        fs::write(dir.path().join("config.json"), a_bytes).unwrap();
        fs::write(dir.path().join("model.safetensors"), b_bytes).unwrap();

        let mut git = Sha1::new();
        git.update(format!("blob {}\0", a_bytes.len()));
        git.update(a_bytes);
        let a_blob = format!("{:x}", git.finalize());
        let b_sha = format!("{:x}", Sha256::digest(b_bytes));

        let inv = Inventory {
            origin: String::new(),
            repo: "owner/model".into(),
            commit: "c".repeat(40),
            files: BTreeMap::from([
                (
                    "config.json".into(),
                    Expected {
                        bytes: a_bytes.len() as u64,
                        blob: a_blob,
                        lfs: None,
                        xet: None,
                    },
                ),
                (
                    "model.safetensors".into(),
                    Expected {
                        bytes: b_bytes.len() as u64,
                        blob: "d".repeat(40),
                        lfs: Some(b_sha.clone()),
                        xet: None,
                    },
                ),
            ]),
            policy: POLICY,
            fixture_xet_cas_port: None,
        };
        let pg = Progress::disabled();
        let verified = verify(&inv, dir.path(), &pg, true).unwrap();
        assert_eq!(verified.len(), 2);
        assert_eq!(verified[0].path, "config.json");
        assert_eq!(verified[1].path, "model.safetensors");
        assert_eq!(verified[1].sha256, b_sha);

        // Corrupt the LFS file with same length: verify (!existing) must fail and remove it.
        fs::write(
            dir.path().join("model.safetensors"),
            vec![b'X'; b_bytes.len()],
        )
        .unwrap();
        let err = verify(&inv, dir.path(), &pg, false).err().unwrap();
        assert!(err.to_string().contains("checksum"), "{err}");
        assert!(!dir.path().join("model.safetensors").exists());
    }

    #[test]
    fn hfr_stderr_sanitizes_credentials_and_preserves_diagnostics() {
        let raw =
            b"connection reset by peer\nAuthorization: Bearer secret\nhf_secret123\nretry failed\n";
        let sanitized = sanitize_hfr_stderr(raw);
        assert!(sanitized.contains("connection reset by peer"));
        assert!(sanitized.contains("retry failed"));
        assert!(!sanitized.contains("secret"));
        assert!(!sanitized.contains("hf_"));
    }
}
