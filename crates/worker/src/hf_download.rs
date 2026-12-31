//! Shared, closed request vocabulary for model downloads.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

pub const REGISTER: &str = "hf_register";
pub const DOWNLOAD: &str = "hf_download";
pub const PUBLISH: &str = "publish_hf";

pub fn safe_tree_path(path: &str) -> bool {
    path.len() <= 512
        && path.split('/').count() <= 16
        && path.split('/').all(|p| {
            let lower = p.to_ascii_lowercase();
            !p.is_empty()
                && p.len() <= 255
                && !matches!(p, "." | "..")
                && !p.starts_with('-')
                && !matches!(lower.as_str(), ".git" | ".cache" | "__pycache__")
                && !p.ends_with(".incomplete")
                && !p.ends_with(".incomplete.chunks")
                && p.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._- @+".contains(&c))
        })
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FileIdentity {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub git_oid: String,
    pub lfs_sha256: Option<String>,
}

impl FileIdentity {
    pub fn new(entry: crate::Entry, git_oid: String, lfs_sha256: Option<String>) -> Self {
        Self {
            path: entry.path,
            bytes: entry.bytes,
            sha256: entry.sha256,
            git_oid,
            lfs_sha256,
        }
    }

    pub fn entry(&self) -> crate::Entry {
        crate::Entry {
            path: self.path.clone(),
            bytes: self.bytes,
            sha256: self.sha256.clone(),
        }
    }

    fn validate(&self) -> bool {
        safe_tree_path(&self.path)
            && is_commit(&self.git_oid)
            && crate::is_digest(&self.sha256)
            && self
                .lfs_sha256
                .as_ref()
                .is_none_or(|sha| sha == &self.sha256)
    }
}

pub fn validate_files(spec: &Spec, receipt: &Value) -> Result<()> {
    let files = Vec::<FileIdentity>::deserialize(&receipt["files"])?;
    ensure!(
        !files.is_empty() && files.len() <= 4096,
        "invalid HF file count"
    );
    let mut seen = BTreeSet::new();
    let mut entries = Vec::with_capacity(files.len());
    let mut size = 0u64;
    for file in files {
        ensure!(
            file.validate() && seen.insert(file.path.clone()),
            "invalid HF file identity"
        );
        size = size
            .checked_add(file.bytes)
            .ok_or_else(|| anyhow::anyhow!("HF size overflow"))?;
        entries.push(file.entry());
    }
    entries.sort_unstable_by(|a, b| a.path.cmp(&b.path));
    let digest = if let Some(name) = &spec.filename {
        ensure!(
            entries.len() == 1 && &entries[0].path == name,
            "invalid HF selected file"
        );
        entries[0].sha256.clone()
    } else {
        ensure!(
            !seen.iter().any(|path| path
                .match_indices('/')
                .any(|(i, _)| seen.contains(&path[..i]))),
            "HF file and directory names conflict"
        );
        crate::tree_digest(&entries)
    };
    ensure!(
        receipt["artifact"]["bytes"] == size && size > 0 && receipt["artifact"]["sha256"] == digest,
        "HF artifact does not match its inventory"
    );
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub repo_id: String,
    #[serde(default = "main_revision")]
    pub revision: String,
    #[serde(default, deserialize_with = "present_filename")]
    pub filename: Option<String>,
}

fn present_filename<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

fn main_revision() -> String {
    "main".into()
}

fn alphanumeric(c: &u8) -> bool {
    c.is_ascii_alphanumeric()
}

fn component(part: &str, limit: usize) -> bool {
    part.len() <= limit
        && part.as_bytes().first().is_some_and(alphanumeric)
        && part
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        && !part.contains("..")
        && !part.ends_with('.')
}

impl Spec {
    pub fn registration(options: &Value) -> Result<Self> {
        let spec = Self::parse(options)?;
        ensure!(
            is_commit(&spec.revision) && spec.filename.is_none(),
            "Hugging Face registration requires a full commit and snapshot"
        );
        Ok(spec)
    }

    pub fn parse(options: &Value) -> Result<Self> {
        let spec = Self::deserialize(options)?;
        ensure!(
            spec.repo_id.split('/').count() <= 2
                && spec.repo_id.split('/').all(|p| {
                    component(p, 96)
                        && !p.contains("--")
                        && !p.ends_with(['-', '.'])
                        && !p.ends_with(".git")
                }),
            "invalid Hugging Face model repository ID"
        );
        ensure!(
            spec.revision.len() <= 128
                && spec
                    .revision
                    .split('/')
                    .all(|p| component(p, 128) && !p.ends_with(".lock")),
            "invalid Hugging Face revision"
        );
        if let Some(filename) = &spec.filename {
            ensure!(
                filename.len() <= 512
                    && filename.split('/').count() <= 16
                    && filename.split('/').all(|p| component(p, 255))
                    && (filename.ends_with(".gguf") || filename.ends_with(".safetensors")),
                "filename must be an exact relative .gguf or .safetensors path"
            );
        }
        Ok(spec)
    }

    pub fn artifact_kind(&self) -> &'static str {
        match self.filename.as_deref() {
            Some(name) if name.ends_with(".gguf") => "gguf",
            Some(_) => "safetensors",
            None => "hf",
        }
    }
}

pub fn is_commit(s: &str) -> bool {
    s.len() == 40
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

pub fn valid_token(s: &str) -> bool {
    (4..=256).contains(&s.len())
        && s.strip_prefix("hf_").is_some_and(|suffix| {
            suffix
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
        })
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum TokenRequest {
    Status,
    Slot,
    Generation,
    Set { token: String },
    Remove { generation: String },
}

impl std::fmt::Debug for TokenRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Hugging Face credential request")
    }
}

use std::path::PathBuf;

#[derive(Clone, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub hfr: PathBuf,
    pub max_bytes: u64,
    pub token_file: Option<PathBuf>,
    // The built-in lane remains dedicated. Operator-configured compute
    // workers may also serve HF jobs.
    #[serde(default)]
    pub allow_other_jobs: bool,
    // Provisioning only. An isolated test namespace can serve a fake Hub on
    // its own loopback; a job cannot select any origin or pass credentials.
    pub fixture_port: Option<u16>,
    pub fixture_xet_cas_port: Option<u16>,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        crate::absolute(&self.hfr)?;
        if let Some(token_file) = &self.token_file {
            crate::absolute(token_file)?;
        }
        ensure!(
            (1..=i64::MAX as u64).contains(&self.max_bytes)
                && self.fixture_port != Some(0)
                && self
                    .fixture_xet_cas_port
                    .is_none_or(|p| p != 0 && self.fixture_port.is_some()),
            "invalid Hugging Face download worker limits"
        );
        Ok(())
    }

    pub fn endpoint(&self) -> String {
        match self.fixture_port {
            Some(port) => format!("http://127.0.0.1:{port}"),
            None => "https://huggingface.co".into(),
        }
    }
}

pub const FILE_LIMIT: u64 = 50_000_000_000;
pub const SPLIT_THRESHOLD: u64 = 48_000_000_000;
pub const MAX_FILES: usize = 4096;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PublishConfig {
    pub python: PathBuf,
    pub gguf_split: Option<PathBuf>,
    /// SHA-256 of `gguf_split`. A split publication requires it.
    pub gguf_split_sha256: Option<String>,
    pub token_file: PathBuf,
    pub max_bytes: u64,
    pub fixture_port: Option<u16>,
    pub fixture_split_bytes: Option<u64>,
    pub scratch_root: Option<PathBuf>,
}

impl PublishConfig {
    pub fn validate(&self) -> Result<()> {
        crate::absolute(&self.python)?;
        crate::absolute(&self.token_file)?;
        for path in [&self.gguf_split, &self.scratch_root].into_iter().flatten() {
            crate::absolute(path)?;
        }
        ensure!(
            self.gguf_split_sha256
                .as_deref()
                .is_none_or(crate::is_digest),
            "gguf_split_sha256 must be a lowercase SHA-256"
        );
        ensure!(
            (1..=i64::MAX as u64).contains(&self.max_bytes)
                && self.fixture_port != Some(0)
                && self.fixture_split_bytes.is_none_or(
                    |size| self.fixture_port.is_some() && (1..=SPLIT_THRESHOLD).contains(&size)
                ),
            "invalid Hugging Face publication worker limits"
        );
        Ok(())
    }

    pub fn endpoint(&self) -> String {
        match self.fixture_port {
            Some(port) => format!("http://127.0.0.1:{port}"),
            None => "https://huggingface.co".into(),
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PublishRequest {
    pub repo_id: String,
    pub source_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_reason: Option<String>,
}

impl PublishRequest {
    pub fn validate(&self) -> Result<()> {
        let _ = Spec::parse(&serde_json::json!({"repo_id":self.repo_id}))?;
        ensure!(
            self.repo_id.contains('/') && crate::is_digest(&self.source_sha256),
            "publication needs an owner/repo and a lowercase SHA-256"
        );
        if let Some(reason) = &self.override_reason {
            ensure!(
                (1..=512).contains(&reason.len())
                    && reason.trim() == reason
                    && !reason.chars().any(char::is_control)
                    && !reason
                        .split(|c: char| c.is_ascii_whitespace()
                            || c.is_ascii_punctuation() && c != '_')
                        .any(valid_token),
                "invalid quality override reason"
            );
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PublishSpec {
    pub repo_id: String,
    pub source_sha256: String,
    pub operator: String,
    pub override_reason: Option<String>,
    pub runtime_check: Option<Value>,
    /// A controller-generated allowlist of path-free provenance fields.
    pub provenance: Option<Value>,
    /// An indexed scratch producer or its private GGUF conversion.
    pub producer: Option<String>,
}

impl PublishSpec {
    pub fn parse(options: &Value) -> Result<Self> {
        let bound = Self::deserialize(options)?;
        PublishRequest {
            repo_id: bound.repo_id.clone(),
            source_sha256: bound.source_sha256.clone(),
            override_reason: bound.override_reason.clone(),
        }
        .validate()?;
        crate::token(&bound.operator)?;
        if let Some(producer) = &bound.producer {
            crate::token(producer)?;
        }
        ensure!(
            bound.runtime_check.as_ref().map_or_else(
                || bound.override_reason.is_some(),
                |check| check["candidate_sha256"] == bound.source_sha256
                    && check.is_object()
                    && check.to_string().len() <= 4096
            ),
            "Hugging Face publication needs a passing runtime check or an operator override reason"
        );
        ensure!(
            bound
                .provenance
                .as_ref()
                .is_none_or(|p| p.is_object() && p.to_string().len() <= 4096),
            "invalid Hub publication provenance"
        );
        Ok(bound)
    }
}

pub fn split_gguf(name: &str) -> Option<(&str, usize, usize)> {
    let (prefix, count) = name.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (stem, n) = prefix.rsplit_once('-')?;
    if n.len() != 5
        || count.len() != 5
        || !n
            .bytes()
            .chain(count.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let (n, count) = (n.parse().ok()?, count.parse().ok()?);
    (n > 0 && n <= count && (2..=MAX_FILES).contains(&count)).then_some((stem, n, count))
}

pub fn verify_publication(spec: &PublishSpec, model_id: &Value, receipt: &Value) -> Result<()> {
    let keys = [
        "kind",
        "repo_id",
        "commit",
        "verified",
        "model_id",
        "source_sha256",
        "files",
        "runtime_check",
        "override_reason",
        "provenance",
        "operator",
        "release_qualified",
    ];
    ensure!(
        receipt
            .as_object()
            .is_some_and(|m| m.len() == keys.len() && keys.iter().all(|k| m.contains_key(*k)))
            && receipt["kind"] == PUBLISH
            && receipt["repo_id"] == spec.repo_id
            && receipt["commit"].as_str().is_some_and(is_commit)
            && receipt["verified"] == true
            && receipt["model_id"] == *model_id
            && receipt["source_sha256"] == spec.source_sha256
            && receipt["runtime_check"] == serde_json::json!(spec.runtime_check)
            && receipt["override_reason"] == serde_json::json!(spec.override_reason)
            && receipt["provenance"] == serde_json::json!(spec.provenance)
            && receipt["operator"] == spec.operator
            && receipt["release_qualified"] == false,
        "publication receipt does not match the admitted request"
    );
    let files = Vec::<FileIdentity>::deserialize(&receipt["files"])?;
    let mut seen = BTreeSet::new();
    let mut weights = false;
    ensure!(files.len() <= MAX_FILES, "too many uploaded files");
    for file in &files {
        ensure!(
            file.validate() && file.bytes <= FILE_LIMIT && seen.insert(&file.path),
            "invalid uploaded file identity"
        );
        if file.path.ends_with(".safetensors") || file.path.ends_with(".gguf") {
            weights = true;
            ensure!(
                file.lfs_sha256.is_some(),
                "uploaded weight lacks an LFS identity"
            );
        }
    }
    ensure!(
        weights && seen.iter().any(|path| *path == "README.md"),
        "publication receipt lacks weights or a generated model card"
    );
    Ok(())
}
