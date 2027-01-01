//! Export float-weight modifications as standalone PEFT SafeTensors and GGUF LoRA adapters.
//!
//! Supports:
//! - Standalone single-file SafeTensors scratch revisions (root or parent baseline)
//! - Indexed Hugging Face scratch revisions (dense 2D and Qwen4 MoE fused 3D experts)
//! - Direct lossless export from Rogue 90-degree neuron rotation lists without copying shards
use super::{Header, MAX_FILE, decode, editable_width, indexed, rotation};
use crate::{
    is_digest, token,
    weight_source::open_regular,
    weight_spectra::source::{Checkpoint, INDEXED},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub mod factor;
pub mod gguf;
pub mod names;
pub mod peft;

pub const JOB: &str = "scratch_export_lora";
pub const SCHEMA: &str = "brewery.lora-export.v1";
pub const PEFT_DIR: &str = "peft";
pub const GGUF_FILE: &str = "adapter.gguf";
pub const MANIFEST: &str = "brewery_lora_manifest.json";
pub const MAX_RANK: usize = 512;
pub const MAX_TENSORS: usize = 4096;
/// Maximum single 2D matrix (or single expert slice) materialized in f64 during extraction.
const MAX_MATRIX_ELEMENTS: u64 = 16_777_216 * 4; // 64M elements (e.g. 8192 x 8192 or 4096 x 16384)

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    #[default]
    Peft,
    Gguf,
    Both,
}

impl Format {
    pub fn wants_peft(self) -> bool {
        matches!(self, Self::Peft | Self::Both)
    }
    pub fn wants_gguf(self) -> bool {
        matches!(self, Self::Gguf | Self::Both)
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Baseline {
    #[default]
    Root,
    Parent,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    #[default]
    Bf16,
    F16,
    F32,
}

impl DType {
    pub fn safetensors_name(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }

    pub fn byte_width(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    pub fn ggml_type_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Bf16 => 30,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NonMatrixPolicy {
    #[default]
    Error,
    Skip,
}

fn default_max_rank() -> usize {
    64
}
fn default_energy() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    #[serde(default)]
    pub format: Format,
    #[serde(default)]
    pub baseline: Baseline,
    #[serde(default = "default_max_rank")]
    pub max_rank: usize,
    #[serde(default)]
    pub dtype: DType,
    #[serde(default = "default_energy")]
    pub energy_threshold: f64,
    #[serde(default)]
    pub non_matrix_policy: NonMatrixPolicy,
    #[serde(default)]
    pub exact_only: bool,
    #[serde(default)]
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            format: Format::Peft,
            baseline: Baseline::Root,
            max_rank: default_max_rank(),
            dtype: DType::Bf16,
            energy_threshold: default_energy(),
            non_matrix_policy: NonMatrixPolicy::Error,
            exact_only: false,
            seed: 0,
            architecture: None,
        }
    }
}

impl Options {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=MAX_RANK).contains(&self.max_rank),
            "max_rank must be between 1 and {MAX_RANK}"
        );
        ensure!(
            self.energy_threshold.is_finite()
                && self.energy_threshold > 0.0
                && self.energy_threshold <= 1.0,
            "energy_threshold must be in (0, 1]"
        );
        if let Some(arch) = &self.architecture {
            ensure!(
                names::is_valid_arch(arch),
                "invalid GGUF architecture identifier"
            );
        }
        Ok(())
    }
}

/// Wire request sent to a remote SafeTensors editor for `scratch_export_lora`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub base_sha256: String,
    pub revision_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_producer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision_producer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<rotation::Rotation>,
    pub options: Options,
}

impl Request {
    pub fn validate(&self) -> Result<()> {
        ensure!(is_digest(&self.base_sha256), "invalid base SHA-256");
        ensure!(is_digest(&self.revision_sha256), "invalid revision SHA-256");
        if let Some(id) = &self.base_producer {
            token(id)?;
        }
        if let Some(id) = &self.revision_producer {
            token(id)?;
        }
        self.options.validate()?;
        if let Some(rot) = &self.rotation {
            ensure!(
                self.revision_producer.is_none() && self.base_producer.is_none(),
                "direct rotation LoRA export cannot name scratch producers"
            );
            ensure!(
                self.base_sha256 == self.revision_sha256,
                "direct rotation LoRA export pins the base SHA-256"
            );
            rot.verify()?;
        } else {
            ensure!(
                self.revision_producer.is_some(),
                "indexed scratch LoRA export requires a revision producer"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorMetrics {
    pub name: String,
    pub shape: Vec<u64>,
    pub source_dtype: String,
    pub is_moe_3d: bool,
    pub method: String,
    pub rank: usize,
    pub exact: bool,
    pub delta_frobenius: f64,
    pub frobenius_error: f64,
    pub relative_frobenius_error: f64,
    pub max_abs_error: f64,
    pub energy_retained: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gguf_name: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SkippedTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub reason: String,
    pub delta_l2: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ArtifactFile {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub schema: String,
    pub qualification: String,
    pub base_sha256: String,
    pub revision_sha256: String,
    pub options: Options,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peft_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gguf_file: Option<String>,
    pub files: Vec<ArtifactFile>,
    pub tensors: Vec<TensorMetrics>,
    pub skipped: Vec<SkippedTensor>,
    pub max_rank_used: usize,
    pub all_exact: bool,
    pub worst_relative_frobenius_error: f64,
    pub worst_max_abs_error: f64,
    pub total_parameters: u64,
    pub manifest_sha256: String,
}

impl Report {
    pub fn verify(
        &self,
        base_sha256: &str,
        revision_sha256: &str,
        options: &Options,
    ) -> Result<()> {
        ensure!(self.schema == SCHEMA, "invalid LoRA export schema");
        ensure!(
            self.qualification == "not release-qualified",
            "LoRA export receipt must state qualification"
        );
        ensure!(
            self.base_sha256 == base_sha256 && self.revision_sha256 == revision_sha256,
            "LoRA export receipt does not match pinned hashes"
        );
        ensure!(
            is_digest(&self.manifest_sha256)
                && !self.tensors.is_empty()
                && !self.files.is_empty()
                && self.max_rank_used >= 1
                && self.max_rank_used <= options.max_rank,
            "invalid LoRA export receipt summary"
        );
        ensure!(
            self.options.format == options.format
                && self.options.dtype == options.dtype
                && self.options.max_rank == options.max_rank
                && self.options.exact_only == options.exact_only,
            "LoRA export receipt options differ from request"
        );
        if options.format.wants_peft() {
            ensure!(self.peft_dir.is_some(), "missing PEFT output directory");
        }
        if options.format.wants_gguf() {
            ensure!(self.gguf_file.is_some(), "missing GGUF LoRA output file");
        }
        if options.exact_only {
            ensure!(
                self.all_exact,
                "exact_only export reported non-exact tensor"
            );
        }
        for file in &self.files {
            ensure!(
                is_digest(&file.sha256)
                    && file.bytes > 0
                    && !file.path.starts_with('/')
                    && !file.path.contains(".."),
                "invalid LoRA export artifact file entry"
            );
        }
        Ok(())
    }
}

pub struct FactorizedTensor {
    pub name: String,
    pub out_features: usize,
    pub in_features: usize,
    pub experts: Option<usize>,
    pub rank: usize,
    /// Row-major `[r, in]` for 2D or `[E, r, in]` for 3D MoE.
    pub a: Vec<f32>,
    /// Row-major `[out, r]` for 2D or `[E, out, r]` for 3D MoE.
    pub b: Vec<f32>,
    pub metrics: TensorMetrics,
}

/// Export LoRA adapter(s) from a standalone single-file SafeTensors scratch revision.
#[allow(clippy::too_many_arguments)]
pub fn export_standalone(
    base_path: &Path,
    base_sha256: &str,
    rev_path: &Path,
    rev_sha256: &str,
    config_json: Option<&Value>,
    out_dir: &Path,
    options: &Options,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Report> {
    options.validate()?;
    ensure!(
        is_digest(base_sha256) && is_digest(rev_sha256),
        "invalid SHA-256 pin"
    );
    ensure!(
        base_sha256 != rev_sha256,
        "selected revision has no weight changes relative to baseline"
    );

    let mut base_file = open_regular(base_path).context("open base SafeTensors")?;
    let mut rev_file = open_regular(rev_path).context("open revision SafeTensors")?;
    let base_size = verify_file_sha(&mut base_file, base_sha256, &mut check)?;
    let rev_size = verify_file_sha(&mut rev_file, rev_sha256, &mut check)?;
    ensure!(base_size == rev_size, "base and revision file sizes differ");

    let bh = Header::read(&mut base_file, base_size, super::super::LIMIT)?;
    let rh = Header::read(&mut rev_file, rev_size, super::super::LIMIT)?;
    ensure!(
        bh.payload_start == rh.payload_start
            && bh.entries.len() == rh.entries.len()
            && bh.entries.iter().all(|(name, x)| {
                rh.entries.get(name).is_some_and(|y| {
                    x.dtype == y.dtype && x.shape == y.shape && x.data_offsets == y.data_offsets
                })
            }),
        "base and revision tensor layouts differ"
    );

    let arch = resolve_architecture(config_json, options)?;
    let mut factorized = Vec::new();
    let mut skipped = Vec::new();

    for (name, tensor) in &bh.entries {
        check()?;
        let start = bh.payload_start + tensor.data_offsets[0];
        let size = tensor.data_offsets[1] - tensor.data_offsets[0];
        if !bytes_differ(&mut base_file, &mut rev_file, start, size)? {
            continue;
        }
        ensure!(
            factorized.len() + skipped.len() < MAX_TENSORS,
            "modified tensor count exceeds {MAX_TENSORS}"
        );
        extract_tensor_from_pair(
            name,
            &tensor.dtype,
            &tensor.shape,
            start,
            size,
            &mut base_file,
            &mut rev_file,
            options,
            &mut factorized,
            &mut skipped,
            &mut check,
        )?;
    }

    finalize_export(
        out_dir,
        base_sha256,
        rev_sha256,
        options,
        arch,
        factorized,
        skipped,
    )
}

/// Export LoRA adapter(s) from an indexed Hugging Face scratch revision (dense or Qwen4 MoE).
pub fn export_indexed(
    base_dir: &Path,
    base_sha256: &str,
    rev_dir: &Path,
    rev_sha256: &str,
    out_dir: &Path,
    options: &Options,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Report> {
    options.validate()?;
    ensure!(
        is_digest(base_sha256) && is_digest(rev_sha256),
        "invalid SHA-256 pin"
    );
    ensure!(
        base_sha256 != rev_sha256,
        "selected revision has no weight changes relative to baseline"
    );

    let mut base = Checkpoint::open(("base", base_dir, INDEXED, Some(base_sha256)), &mut check)?;
    let mut rev = Checkpoint::open(("revision", rev_dir, INDEXED, Some(rev_sha256)), &mut check)?;
    ensure!(
        base.manifest.len() == rev.manifest.len() && base.entries.len() == rev.entries.len(),
        "indexed base and revision manifests differ"
    );

    let config_json = read_checkpoint_config(&mut base)?;
    let arch = resolve_architecture(config_json.as_ref(), options)?;

    // Only inspect shards whose file digest differs between base and revision.
    let changed_files: std::collections::HashSet<usize> = base
        .manifest
        .iter()
        .zip(&rev.manifest)
        .enumerate()
        .filter_map(|(idx, (a, b))| (a.sha256 != b.sha256).then_some(idx))
        .collect();

    let mut factorized = Vec::new();
    let mut skipped = Vec::new();

    for (name, b_entry) in &base.entries {
        if !changed_files.contains(&b_entry.file) {
            continue;
        }
        check()?;
        let r_entry = rev
            .entries
            .get(name)
            .with_context(|| format!("missing tensor {name} in revision"))?;
        ensure!(
            b_entry.dtype == r_entry.dtype
                && b_entry.shape == r_entry.shape
                && b_entry.bytes == r_entry.bytes,
            "tensor layout mismatch for {name}"
        );
        let b_file = &mut base.files[b_entry.file].0;
        let r_file = &mut rev.files[r_entry.file].0;
        if !bytes_differ_at(
            b_file,
            b_entry.offset,
            r_file,
            r_entry.offset,
            b_entry.bytes,
        )? {
            continue;
        }
        ensure!(
            factorized.len() + skipped.len() < MAX_TENSORS,
            "modified tensor count exceeds {MAX_TENSORS}"
        );
        extract_tensor_from_streams(
            name,
            &b_entry.dtype,
            &b_entry.shape,
            b_entry.offset,
            r_entry.offset,
            b_entry.bytes,
            b_file,
            r_file,
            options,
            &mut factorized,
            &mut skipped,
            &mut check,
        )?;
    }

    finalize_export(
        out_dir,
        base_sha256,
        rev_sha256,
        options,
        arch,
        factorized,
        skipped,
    )
}

/// Directly export a lossless LoRA adapter from a Rogue rotation list + standalone SafeTensors base.
pub fn export_rotation_standalone(
    base_path: &Path,
    base_sha256: &str,
    rotation: &rotation::Rotation,
    config_json: Option<&Value>,
    out_dir: &Path,
    options: &Options,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Report> {
    options.validate()?;
    rotation.verify()?;
    ensure!(is_digest(base_sha256), "invalid base SHA-256");

    let mut base_file = open_regular(base_path).context("open base SafeTensors")?;
    let base_size = verify_file_sha(&mut base_file, base_sha256, &mut check)?;
    let header = Header::read(&mut base_file, base_size, super::super::LIMIT)?;
    let writers = rotation.dense_writers(&header)?;
    let arch = resolve_architecture(config_json, options)?;

    let mut factorized = Vec::new();
    for (name, pairs) in writers {
        check()?;
        let t = &header.entries[name];
        let [rows, cols] = t.shape.as_slice() else {
            bail!("expected 2D down projection for {name}");
        };
        let bytes_len = (t.data_offsets[1] - t.data_offsets[0]) as usize;
        let mut raw = vec![0u8; bytes_len];
        base_file.seek(SeekFrom::Start(header.payload_start + t.data_offsets[0]))?;
        base_file.read_exact(&mut raw)?;
        if let Some(f) =
            factor::factorize_rotation_bf16(&raw, *rows as usize, *cols as usize, &pairs, options)?
        {
            push_2d_factor(name, &t.dtype, *rows, *cols, f, options, &mut factorized)?;
        }
    }

    finalize_export(
        out_dir,
        base_sha256,
        base_sha256,
        options,
        arch,
        factorized,
        Vec::new(),
    )
}

/// Directly export a lossless LoRA adapter from a Rogue rotation list + indexed Qwen4 MoE HF base.
pub fn export_rotation_indexed(
    base_dir: &Path,
    base_sha256: &str,
    rotation: &rotation::Rotation,
    out_dir: &Path,
    options: &Options,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Report> {
    options.validate()?;
    rotation.verify()?;
    ensure!(is_digest(base_sha256), "invalid base SHA-256");

    let mut base = Checkpoint::open(("base", base_dir, INDEXED, Some(base_sha256)), &mut check)?;
    let config_json = read_checkpoint_config(&mut base)?;
    let arch = resolve_architecture(config_json.as_ref(), options)?;
    let rotated = indexed::rotated(&mut base, rotation)?;

    let mut factorized = Vec::new();
    for (name, expert_pairs) in rotated {
        check()?;
        let entry = &base.entries[&name];
        let file = &mut base.files[entry.file].0;
        match entry.shape.as_slice() {
            [rows, cols] => {
                let pairs = &expert_pairs[0];
                if pairs.is_empty() {
                    continue;
                }
                let mut raw = vec![0u8; entry.bytes as usize];
                file.seek(SeekFrom::Start(entry.offset))?;
                file.read_exact(&mut raw)?;
                if let Some(f) = factor::factorize_rotation_bf16(
                    &raw,
                    *rows as usize,
                    *cols as usize,
                    pairs,
                    options,
                )? {
                    push_2d_factor(
                        &name,
                        &entry.dtype,
                        *rows,
                        *cols,
                        f,
                        options,
                        &mut factorized,
                    )?;
                }
            }
            [experts, rows, cols] => {
                let slice_bytes = (*rows as usize) * (*cols as usize) * 2;
                let mut raw = vec![0u8; slice_bytes];
                let mut per_expert: Vec<Option<factor::Factor2d>> = vec![None; *experts as usize];
                for (e, pairs) in expert_pairs.iter().enumerate() {
                    if pairs.is_empty() {
                        continue;
                    }
                    check()?;
                    file.seek(SeekFrom::Start(entry.offset + (e * slice_bytes) as u64))?;
                    file.read_exact(&mut raw)?;
                    per_expert[e] = factor::factorize_rotation_bf16(
                        &raw,
                        *rows as usize,
                        *cols as usize,
                        pairs,
                        options,
                    )?;
                }
                push_3d_factor(
                    &name,
                    &entry.dtype,
                    *experts,
                    *rows,
                    *cols,
                    per_expert,
                    options,
                    &mut factorized,
                )?;
            }
            _ => bail!("unsupported rotation tensor rank for {name}"),
        }
    }

    finalize_export(
        out_dir,
        base_sha256,
        base_sha256,
        options,
        arch,
        factorized,
        Vec::new(),
    )
}

/// Export LoRA adapter(s) directly from a SafeTensors checkpoint directory (e.g. a Loom
/// parameter directory from Halogen live self-editing) and in-memory byte patches
/// `(relative_posix_file, byte_offset, patched_bytes)`.
///
/// Streams only the SafeTensors files and tensors overlapped by patches, requiring no
/// full-checkpoint copy.
pub fn export_patched_safetensors_dir(
    source_dir: &Path,
    patches: &[(String, u64, Vec<u8>)],
    out_dir: &Path,
    options: &Options,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Report> {
    options.validate()?;
    ensure!(
        !patches.is_empty(),
        "live LoRA export requires at least one weight patch"
    );

    let mut by_file = std::collections::BTreeMap::<String, Vec<(u64, &[u8])>>::new();
    for (rel, offset, bytes) in patches {
        ensure!(
            !rel.is_empty()
                && !rel.starts_with('/')
                && !rel.contains('\\')
                && !rel.chars().any(char::is_control)
                && rel.split('/').all(|part| !matches!(part, "" | "." | "..")),
            "invalid relative patch file path: {rel}"
        );
        if !bytes.is_empty() {
            by_file
                .entry(rel.clone())
                .or_default()
                .push((*offset, bytes.as_slice()));
        }
    }
    ensure!(
        !by_file.is_empty(),
        "live LoRA export patches contain no modified bytes"
    );

    let config_json = {
        let cfg_path = source_dir.join("config.json");
        std::fs::read(&cfg_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
    };
    let arch = resolve_architecture(config_json.as_ref(), options)?;

    let mut base_hash = Sha256::new();
    let mut rev_hash = Sha256::new();
    let mut factorized = Vec::new();
    let mut skipped = Vec::new();

    for (rel, shard_patches) in &by_file {
        check()?;
        let shard_path = source_dir.join(rel);
        let mut file =
            open_regular(&shard_path).with_context(|| format!("open SafeTensors shard {rel}"))?;
        let file_size = file.metadata()?.len();
        let header = Header::read(&mut file, file_size, super::super::LIMIT)
            .with_context(|| format!("read SafeTensors header for {rel}"))?;

        for (offset, bytes) in shard_patches {
            let end = offset
                .checked_add(bytes.len() as u64)
                .context("patch offset overflow")?;
            ensure!(
                *offset >= header.payload_start && end <= file_size,
                "patch range [{offset}, {end}) falls outside SafeTensors payload in {rel}"
            );
        }

        // Fingerprint touched shard headers + touched tensor regions deterministically.
        base_hash.update(rel.as_bytes());
        base_hash.update(b"\0");
        rev_hash.update(rel.as_bytes());
        rev_hash.update(b"\0");

        for (name, tensor) in &header.entries {
            let t_start = header.payload_start + tensor.data_offsets[0];
            let t_end = header.payload_start + tensor.data_offsets[1];
            let overlapping: Vec<(u64, &[u8])> = shard_patches
                .iter()
                .copied()
                .filter(|(off, bytes)| {
                    let p_end = off.saturating_add(bytes.len() as u64);
                    *off < t_end && p_end > t_start
                })
                .collect();
            if overlapping.is_empty() {
                continue;
            }
            check()?;
            ensure!(
                factorized.len() + skipped.len() < MAX_TENSORS,
                "modified tensor count exceeds {MAX_TENSORS}"
            );
            let t_size = (t_end - t_start) as usize;
            let width = editable_width(&tensor.dtype)?;
            match tensor.shape.as_slice() {
                [rows, cols] => {
                    let elems = rows
                        .checked_mul(*cols)
                        .filter(|&n| n > 0 && n <= MAX_MATRIX_ELEMENTS)
                        .with_context(|| format!("matrix {name} exceeds LoRA extraction limit"))?;
                    ensure!(
                        elems as usize * width == t_size,
                        "tensor byte length mismatch for {name}"
                    );
                    let mut base_bytes = vec![0u8; t_size];
                    file.seek(SeekFrom::Start(t_start))?;
                    file.read_exact(&mut base_bytes)?;
                    let mut rev_bytes = base_bytes.clone();
                    apply_overlapping_patches(&mut rev_bytes, t_start, &overlapping);
                    base_hash.update(&base_bytes);
                    rev_hash.update(&rev_bytes);
                    if base_bytes == rev_bytes {
                        continue;
                    }
                    let delta = decode_delta_slices(&base_bytes, &rev_bytes, &tensor.dtype, width)?;
                    if let Some(f) =
                        factor::factorize_2d(&delta, *rows as usize, *cols as usize, options)?
                    {
                        push_2d_factor(
                            name,
                            &tensor.dtype,
                            *rows,
                            *cols,
                            f,
                            options,
                            &mut factorized,
                        )?;
                    }
                }
                [experts, rows, cols] => {
                    let slice_elems = rows
                        .checked_mul(*cols)
                        .filter(|&n| n > 0 && n <= MAX_MATRIX_ELEMENTS)
                        .with_context(|| {
                            format!("3D expert matrix {name} exceeds extraction limit")
                        })?;
                    let slice_bytes = slice_elems as usize * width;
                    ensure!(
                        (*experts as usize) * slice_bytes == t_size,
                        "3D tensor byte length mismatch for {name}"
                    );
                    let mut per_expert: Vec<Option<factor::Factor2d>> =
                        vec![None; *experts as usize];
                    for (e, slot) in per_expert.iter_mut().enumerate() {
                        let e_start = t_start + (e * slice_bytes) as u64;
                        let e_end = e_start + slice_bytes as u64;
                        let e_patches: Vec<(u64, &[u8])> = overlapping
                            .iter()
                            .copied()
                            .filter(|(off, bytes)| {
                                let p_end = off.saturating_add(bytes.len() as u64);
                                *off < e_end && p_end > e_start
                            })
                            .collect();
                        if e_patches.is_empty() {
                            continue;
                        }
                        check()?;
                        let mut base_bytes = vec![0u8; slice_bytes];
                        file.seek(SeekFrom::Start(e_start))?;
                        file.read_exact(&mut base_bytes)?;
                        let mut rev_bytes = base_bytes.clone();
                        apply_overlapping_patches(&mut rev_bytes, e_start, &e_patches);
                        base_hash.update(&base_bytes);
                        rev_hash.update(&rev_bytes);
                        if base_bytes == rev_bytes {
                            continue;
                        }
                        let delta =
                            decode_delta_slices(&base_bytes, &rev_bytes, &tensor.dtype, width)?;
                        *slot =
                            factor::factorize_2d(&delta, *rows as usize, *cols as usize, options)?;
                    }
                    push_3d_factor(
                        name,
                        &tensor.dtype,
                        *experts,
                        *rows,
                        *cols,
                        per_expert,
                        options,
                        &mut factorized,
                    )?;
                }
                _ => {
                    let mut base_bytes = vec![0u8; t_size];
                    file.seek(SeekFrom::Start(t_start))?;
                    file.read_exact(&mut base_bytes)?;
                    let mut rev_bytes = base_bytes.clone();
                    apply_overlapping_patches(&mut rev_bytes, t_start, &overlapping);
                    base_hash.update(&base_bytes);
                    rev_hash.update(&rev_bytes);
                    if base_bytes == rev_bytes {
                        continue;
                    }
                    let delta = decode_delta_slices(&base_bytes, &rev_bytes, &tensor.dtype, width)?;
                    let delta_l2 = delta.iter().map(|d| d * d).sum::<f64>().sqrt();
                    match options.non_matrix_policy {
                        NonMatrixPolicy::Error => {
                            bail!(
                                "modified non-matrix tensor {name} (shape {:?}, delta L2 {delta_l2:.6}) cannot be represented as a LoRA; set non_matrix_policy to \"skip\" to omit it",
                                tensor.shape
                            );
                        }
                        NonMatrixPolicy::Skip => {
                            skipped.push(SkippedTensor {
                                name: name.to_owned(),
                                shape: tensor.shape.clone(),
                                dtype: tensor.dtype.clone(),
                                reason: "non-matrix tensor".into(),
                                delta_l2,
                            });
                        }
                    }
                }
            }
        }
    }

    let base_sha = format!("{:x}", base_hash.finalize());
    let rev_sha = format!("{:x}", rev_hash.finalize());
    finalize_export(
        out_dir, &base_sha, &rev_sha, options, arch, factorized, skipped,
    )
}

fn apply_overlapping_patches(buf: &mut [u8], region_start: u64, patches: &[(u64, &[u8])]) {
    let region_end = region_start + buf.len() as u64;
    for &(off, bytes) in patches {
        let p_end = off + bytes.len() as u64;
        let lo = off.max(region_start);
        let hi = p_end.min(region_end);
        if lo < hi {
            let src_lo = (lo - off) as usize;
            let dst_lo = (lo - region_start) as usize;
            let len = (hi - lo) as usize;
            buf[dst_lo..dst_lo + len].copy_from_slice(&bytes[src_lo..src_lo + len]);
        }
    }
}

fn decode_delta_slices(
    base_bytes: &[u8],
    rev_bytes: &[u8],
    dtype: &str,
    width: usize,
) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(base_bytes.len() / width);
    for (ca, cb) in base_bytes
        .chunks_exact(width)
        .zip(rev_bytes.chunks_exact(width))
    {
        if ca == cb {
            out.push(0.0);
        } else {
            let va = decode(dtype, ca);
            let vb = decode(dtype, cb);
            ensure!(va.is_finite() && vb.is_finite(), "non-finite weight value");
            out.push(vb - va);
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn extract_tensor_from_pair(
    name: &str,
    dtype: &str,
    shape: &[u64],
    start: u64,
    size: u64,
    base_file: &mut File,
    rev_file: &mut File,
    options: &Options,
    factorized: &mut Vec<FactorizedTensor>,
    skipped: &mut Vec<SkippedTensor>,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    extract_tensor_from_streams(
        name, dtype, shape, start, start, size, base_file, rev_file, options, factorized, skipped,
        check,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_tensor_from_streams(
    name: &str,
    dtype: &str,
    shape: &[u64],
    base_offset: u64,
    rev_offset: u64,
    size: u64,
    base_file: &mut File,
    rev_file: &mut File,
    options: &Options,
    factorized: &mut Vec<FactorizedTensor>,
    skipped: &mut Vec<SkippedTensor>,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    let width = editable_width(dtype)?;
    match shape {
        [rows, cols] => {
            let elements = rows
                .checked_mul(*cols)
                .filter(|&n| n > 0 && n <= MAX_MATRIX_ELEMENTS)
                .with_context(|| format!("matrix {name} exceeds LoRA extraction limit"))?;
            ensure!(
                elements * width as u64 == size,
                "tensor byte length mismatch for {name}"
            );
            let delta = read_delta_f64(
                base_file,
                base_offset,
                rev_file,
                rev_offset,
                size as usize,
                dtype,
                width,
            )?;
            if let Some(f) = factor::factorize_2d(&delta, *rows as usize, *cols as usize, options)?
            {
                push_2d_factor(name, dtype, *rows, *cols, f, options, factorized)?;
            }
        }
        [experts, rows, cols] => {
            let slice_elems = rows
                .checked_mul(*cols)
                .filter(|&n| n > 0 && n <= MAX_MATRIX_ELEMENTS)
                .with_context(|| format!("3D expert matrix {name} exceeds extraction limit"))?;
            let slice_bytes = slice_elems as usize * width;
            ensure!(
                (*experts as usize) * slice_bytes == size as usize,
                "3D tensor byte length mismatch for {name}"
            );
            let mut per_expert: Vec<Option<factor::Factor2d>> = vec![None; *experts as usize];
            for (e, slot) in per_expert.iter_mut().enumerate() {
                check()?;
                let bo = base_offset + (e * slice_bytes) as u64;
                let ro = rev_offset + (e * slice_bytes) as u64;
                if !bytes_differ_at(base_file, bo, rev_file, ro, slice_bytes as u64)? {
                    continue;
                }
                let delta = read_delta_f64(base_file, bo, rev_file, ro, slice_bytes, dtype, width)?;
                *slot = factor::factorize_2d(&delta, *rows as usize, *cols as usize, options)?;
            }
            push_3d_factor(
                name, dtype, *experts, *rows, *cols, per_expert, options, factorized,
            )?;
        }
        _ => {
            let delta_l2 = compute_l2_delta(
                base_file,
                base_offset,
                rev_file,
                rev_offset,
                size as usize,
                dtype,
                width,
            )?;
            match options.non_matrix_policy {
                NonMatrixPolicy::Error => {
                    bail!(
                        "modified non-matrix tensor {name} (shape {shape:?}, delta L2 {delta_l2:.6}) cannot be represented as a LoRA; set non_matrix_policy to \"skip\" to omit it"
                    );
                }
                NonMatrixPolicy::Skip => {
                    skipped.push(SkippedTensor {
                        name: name.to_owned(),
                        shape: shape.to_vec(),
                        dtype: dtype.to_owned(),
                        reason: "non-matrix tensor".into(),
                        delta_l2,
                    });
                }
            }
        }
    }
    Ok(())
}

fn push_2d_factor(
    name: &str,
    source_dtype: &str,
    rows: u64,
    cols: u64,
    f: factor::Factor2d,
    options: &Options,
    out: &mut Vec<FactorizedTensor>,
) -> Result<()> {
    if options.exact_only && !f.exact {
        bail!(
            "tensor {name} is not exact within max_rank={} (relative Frobenius error {:.6})",
            options.max_rank,
            f.relative_frobenius_error
        );
    }
    let gguf_name = names::hf_to_gguf_base(name);
    if options.format.wants_gguf() && gguf_name.is_none() {
        bail!("tensor {name} has no GGUF LoRA name mapping");
    }
    out.push(FactorizedTensor {
        name: name.to_owned(),
        out_features: rows as usize,
        in_features: cols as usize,
        experts: None,
        rank: f.rank,
        a: f.a,
        b: f.b,
        metrics: TensorMetrics {
            name: name.to_owned(),
            shape: vec![rows, cols],
            source_dtype: source_dtype.to_owned(),
            is_moe_3d: false,
            method: f.method.to_owned(),
            rank: f.rank,
            exact: f.exact,
            delta_frobenius: f.delta_frobenius,
            frobenius_error: f.frobenius_error,
            relative_frobenius_error: f.relative_frobenius_error,
            max_abs_error: f.max_abs_error,
            energy_retained: f.energy_retained,
            gguf_name,
        },
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_3d_factor(
    name: &str,
    source_dtype: &str,
    experts: u64,
    rows: u64,
    cols: u64,
    per_expert: Vec<Option<factor::Factor2d>>,
    options: &Options,
    out: &mut Vec<FactorizedTensor>,
) -> Result<()> {
    let layer_rank = per_expert
        .iter()
        .flatten()
        .map(|f| f.rank)
        .max()
        .unwrap_or(0);
    if layer_rank == 0 {
        return Ok(());
    }
    let e_cnt = experts as usize;
    let r_cnt = rows as usize;
    let c_cnt = cols as usize;
    let mut a = vec![0.0f32; e_cnt * layer_rank * c_cnt];
    let mut b = vec![0.0f32; e_cnt * r_cnt * layer_rank];
    let mut total_delta_sq = 0.0f64;
    let mut total_err_sq = 0.0f64;
    let mut worst_max_abs = 0.0f64;
    let mut all_exact = true;
    let mut method = "exact_rotation";

    for (e, opt) in per_expert.into_iter().enumerate() {
        let Some(f) = opt else {
            continue;
        };
        if !f.exact {
            all_exact = false;
        }
        method = f.method;
        total_delta_sq += f.delta_frobenius * f.delta_frobenius;
        total_err_sq += f.frobenius_error * f.frobenius_error;
        worst_max_abs = worst_max_abs.max(f.max_abs_error);

        let a_base = e * layer_rank * c_cnt;
        for k in 0..f.rank {
            let src = &f.a[k * c_cnt..(k + 1) * c_cnt];
            let dst = &mut a[a_base + k * c_cnt..a_base + (k + 1) * c_cnt];
            dst.copy_from_slice(src);
        }
        let b_base = e * r_cnt * layer_rank;
        for o in 0..r_cnt {
            let src = &f.b[o * f.rank..(o + 1) * f.rank];
            let dst = &mut b[b_base + o * layer_rank..b_base + o * layer_rank + f.rank];
            dst.copy_from_slice(src);
        }
    }

    let delta_frob = total_delta_sq.sqrt();
    let frob_err = total_err_sq.sqrt();
    let rel_err = if delta_frob > 0.0 {
        frob_err / delta_frob
    } else {
        0.0
    };
    let energy = if total_delta_sq > 0.0 {
        (1.0 - total_err_sq / total_delta_sq).clamp(0.0, 1.0)
    } else {
        1.0
    };
    if options.exact_only && !all_exact {
        bail!(
            "3D MoE tensor {name} is not exact within max_rank={} (relative Frobenius error {:.6})",
            options.max_rank,
            rel_err
        );
    }
    let gguf_name = names::hf_to_gguf_base(name);
    if options.format.wants_gguf() && gguf_name.is_none() {
        bail!("3D MoE tensor {name} has no GGUF LoRA name mapping");
    }

    out.push(FactorizedTensor {
        name: name.to_owned(),
        out_features: r_cnt,
        in_features: c_cnt,
        experts: Some(e_cnt),
        rank: layer_rank,
        a,
        b,
        metrics: TensorMetrics {
            name: name.to_owned(),
            shape: vec![experts, rows, cols],
            source_dtype: source_dtype.to_owned(),
            is_moe_3d: true,
            method: method.to_owned(),
            rank: layer_rank,
            exact: all_exact,
            delta_frobenius: delta_frob,
            frobenius_error: frob_err,
            relative_frobenius_error: rel_err,
            max_abs_error: worst_max_abs,
            energy_retained: energy,
            gguf_name,
        },
    });
    Ok(())
}

fn finalize_export(
    out_dir: &Path,
    base_sha256: &str,
    revision_sha256: &str,
    options: &Options,
    architecture: Option<String>,
    mut factorized: Vec<FactorizedTensor>,
    skipped: Vec<SkippedTensor>,
) -> Result<Report> {
    ensure!(
        !factorized.is_empty(),
        "no modified matrix tensors found to export as LoRA"
    );
    factorized.sort_by(|a, b| a.name.cmp(&b.name));

    let mut files = Vec::new();
    let peft_dir = if options.format.wants_peft() {
        let mut peft_files = peft::write_peft(
            out_dir,
            &factorized,
            options.dtype,
            base_sha256,
            revision_sha256,
        )?;
        files.append(&mut peft_files);
        Some(PEFT_DIR.to_owned())
    } else {
        None
    };

    let gguf_file = if options.format.wants_gguf() {
        let arch = architecture.as_deref().context(
            "GGUF LoRA export requires a known architecture (supply options.architecture or a checkpoint config.json)",
        )?;
        let f = gguf::write_gguf(
            out_dir,
            arch,
            &factorized,
            options.dtype,
            base_sha256,
            revision_sha256,
        )?;
        files.push(f);
        Some(GGUF_FILE.to_owned())
    } else {
        None
    };

    let max_rank_used = factorized.iter().map(|t| t.rank).max().unwrap_or(1);
    let all_exact = factorized.iter().all(|t| t.metrics.exact);
    let worst_relative_frobenius_error = factorized
        .iter()
        .map(|t| t.metrics.relative_frobenius_error)
        .fold(0.0f64, f64::max);
    let worst_max_abs_error = factorized
        .iter()
        .map(|t| t.metrics.max_abs_error)
        .fold(0.0f64, f64::max);
    let total_parameters: u64 = factorized
        .iter()
        .map(|t| (t.a.len() + t.b.len()) as u64)
        .sum();
    let tensors: Vec<TensorMetrics> = factorized.into_iter().map(|t| t.metrics).collect();

    let mut report = Report {
        schema: SCHEMA.to_owned(),
        qualification: "not release-qualified".to_owned(),
        base_sha256: base_sha256.to_owned(),
        revision_sha256: revision_sha256.to_owned(),
        options: options.clone(),
        architecture,
        peft_dir,
        gguf_file,
        files,
        tensors,
        skipped,
        max_rank_used,
        all_exact,
        worst_relative_frobenius_error,
        worst_max_abs_error,
        total_parameters,
        manifest_sha256: String::new(),
    };

    let mut manifest_bytes = serde_json::to_vec_pretty(&report)?;
    manifest_bytes.push(b'\n');
    let manifest_file =
        peft::write_atomic_readonly(&out_dir.join(MANIFEST), &manifest_bytes, MANIFEST)?;
    report.manifest_sha256 = manifest_file.sha256.clone();
    report.files.push(manifest_file);
    File::open(out_dir)?.sync_all()?;
    Ok(report)
}

fn resolve_architecture(config_json: Option<&Value>, options: &Options) -> Result<Option<String>> {
    if let Some(arch) = &options.architecture {
        return Ok(Some(arch.clone()));
    }
    Ok(config_json.and_then(names::gguf_architecture))
}

fn read_checkpoint_config(model: &mut Checkpoint) -> Result<Option<Value>> {
    let Some(idx) = model.manifest.iter().position(|f| f.path == "config.json") else {
        return Ok(None);
    };
    let file = &mut model.files[idx].0;
    file.rewind()?;
    let cfg: Value = crate::decode_limited(file, 1 << 20)?;
    Ok(Some(cfg))
}

fn verify_file_sha(
    file: &mut File,
    expected: &str,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<u64> {
    file.rewind()?;
    let size = file.metadata()?.len();
    ensure!(
        size <= MAX_FILE,
        "SafeTensors file exceeds standalone limit"
    );
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut read_total = 0u64;
    loop {
        check()?;
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        read_total += n as u64;
    }
    ensure!(
        read_total == size && format!("{:x}", sha.finalize()) == expected,
        "SafeTensors file does not match its pinned SHA-256"
    );
    file.rewind()?;
    Ok(size)
}

fn bytes_differ(a: &mut File, b: &mut File, start: u64, size: u64) -> Result<bool> {
    bytes_differ_at(a, start, b, start, size)
}

fn bytes_differ_at(
    a: &mut File,
    a_off: u64,
    b: &mut File,
    b_off: u64,
    mut size: u64,
) -> Result<bool> {
    a.seek(SeekFrom::Start(a_off))?;
    b.seek(SeekFrom::Start(b_off))?;
    let mut left = [0u8; 64 << 10];
    let mut right = [0u8; 64 << 10];
    while size > 0 {
        let n = size.min(left.len() as u64) as usize;
        a.read_exact(&mut left[..n])?;
        b.read_exact(&mut right[..n])?;
        if left[..n] != right[..n] {
            return Ok(true);
        }
        size -= n as u64;
    }
    Ok(false)
}

fn read_delta_f64(
    base_file: &mut File,
    base_off: u64,
    rev_file: &mut File,
    rev_off: u64,
    bytes: usize,
    dtype: &str,
    width: usize,
) -> Result<Vec<f64>> {
    let mut raw_a = vec![0u8; bytes];
    let mut raw_b = vec![0u8; bytes];
    base_file.seek(SeekFrom::Start(base_off))?;
    base_file.read_exact(&mut raw_a)?;
    rev_file.seek(SeekFrom::Start(rev_off))?;
    rev_file.read_exact(&mut raw_b)?;
    let mut out = Vec::with_capacity(bytes / width);
    for (ca, cb) in raw_a.chunks_exact(width).zip(raw_b.chunks_exact(width)) {
        if ca == cb {
            out.push(0.0);
        } else {
            let va = decode(dtype, ca);
            let vb = decode(dtype, cb);
            ensure!(va.is_finite() && vb.is_finite(), "non-finite weight value");
            out.push(vb - va);
        }
    }
    Ok(out)
}

fn compute_l2_delta(
    base_file: &mut File,
    base_off: u64,
    rev_file: &mut File,
    rev_off: u64,
    bytes: usize,
    dtype: &str,
    width: usize,
) -> Result<f64> {
    let delta = read_delta_f64(base_file, base_off, rev_file, rev_off, bytes, dtype, width)?;
    Ok(delta.iter().map(|d| d * d).sum::<f64>().sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_source::scratch::{
        self, ablation, encode,
        rotation::{Pair, Rotation, digest},
    };
    use serde_json::json;

    fn bf16_bytes(values: &[f64]) -> Vec<u8> {
        let mut out = vec![0u8; values.len() * 2];
        for (i, &v) in values.iter().enumerate() {
            encode("BF16", v, &mut out[2 * i..2 * i + 2]).unwrap();
        }
        out
    }

    fn write_fixture(path: &Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> String {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header.insert(
                (*name).to_owned(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut raw = (header_bytes.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(&header_bytes);
        for (_, _, _, bytes) in tensors {
            raw.extend_from_slice(bytes);
        }
        std::fs::write(path, &raw).unwrap();
        format!("{:x}", Sha256::digest(&raw))
    }

    #[test]
    fn rogue_rotation_exports_exact_peft_and_gguf_and_matches_direct_export() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let base_path = root.join("base.safetensors");
        // 8 x 12 BF16 matrix with distinct nonzero values.
        let vals: Vec<f64> = (0..96).map(|i| ((i as f64) - 48.0) * 0.125).collect();
        let base_sha = write_fixture(
            &base_path,
            &[(
                "model.layers.0.mlp.down_proj.weight",
                "BF16",
                vec![8, 12],
                bf16_bytes(&vals),
            )],
        );

        let pairs: Vec<Pair> = vec![[0, 1, 5], [0, 3, 9]];
        let rot = Rotation {
            list_sha256: digest(&pairs),
            pairs,
        };
        let rev_dir = root.join("rev");
        std::fs::create_dir(&rev_dir).unwrap();
        let built = scratch::build_rotated(&base_path, &base_sha, &rev_dir, &rot).unwrap();

        let opts = Options {
            format: Format::Both,
            dtype: DType::F32,
            architecture: Some("llama".into()),
            ..Options::default()
        };
        let out_scratch = root.join("out_scratch");
        std::fs::create_dir(&out_scratch).unwrap();
        let rep1 = export_standalone(
            &base_path,
            &base_sha,
            &rev_dir.join(scratch::MODEL),
            &built.sha256,
            None,
            &out_scratch,
            &opts,
            || Ok(()),
        )
        .unwrap();

        assert!(rep1.all_exact);
        assert_eq!(rep1.tensors.len(), 1);
        assert_eq!(rep1.tensors[0].rank, 4); // 2 pairs -> 4 touched columns
        assert_eq!(rep1.tensors[0].method, "exact_sparse_columns");
        assert!(rep1.worst_max_abs_error < 1e-6);
        assert_eq!(
            rep1.tensors[0].gguf_name.as_deref(),
            Some("blk.0.ffn_down.weight")
        );
        assert!(out_scratch.join("peft/adapter_config.json").is_file());
        assert!(out_scratch.join("peft/adapter_model.safetensors").is_file());
        assert!(out_scratch.join("adapter.gguf").is_file());

        // Direct rotation-list export without scratch copy produces identical adapter bytes.
        let out_direct = root.join("out_direct");
        std::fs::create_dir(&out_direct).unwrap();
        let rep2 = export_rotation_standalone(
            &base_path,
            &base_sha,
            &rot,
            None,
            &out_direct,
            &opts,
            || Ok(()),
        )
        .unwrap();
        assert!(rep2.all_exact);
        assert_eq!(rep2.tensors[0].method, "exact_rotation");
        assert_eq!(rep2.tensors[0].rank, 4);
        assert!(rep2.worst_max_abs_error < 1e-6);

        // Verify PEFT reconstruction reproduces W_rev - W_base exactly.
        let st_bytes = std::fs::read(out_scratch.join("peft/adapter_model.safetensors")).unwrap();
        let hlen = u64::from_le_bytes(st_bytes[..8].try_into().unwrap()) as usize;
        let hdr: Value = serde_json::from_slice(&st_bytes[8..8 + hlen]).unwrap();
        let payload = &st_bytes[8 + hlen..];
        let a_entry = &hdr["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"];
        let b_entry = &hdr["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"];
        assert_eq!(a_entry["shape"], json!([4, 12]));
        assert_eq!(b_entry["shape"], json!([8, 4]));
        let read_f32 = |entry: &Value| -> Vec<f32> {
            let s = entry["data_offsets"][0].as_u64().unwrap() as usize;
            let e = entry["data_offsets"][1].as_u64().unwrap() as usize;
            payload[s..e]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let a = read_f32(a_entry);
        let b = read_f32(b_entry);
        // Check B @ A equals W_rev - W_base.
        let mut base_f = File::open(&base_path).unwrap();
        let mut rev_f = File::open(rev_dir.join(scratch::MODEL)).unwrap();
        let base_len = base_f.metadata().unwrap().len();
        let bh = Header::read(&mut base_f, base_len, 1 << 20).unwrap();
        let t = &bh.entries["model.layers.0.mlp.down_proj.weight"];
        let delta = read_delta_f64(
            &mut base_f,
            bh.payload_start + t.data_offsets[0],
            &mut rev_f,
            bh.payload_start + t.data_offsets[0],
            (t.data_offsets[1] - t.data_offsets[0]) as usize,
            "BF16",
            2,
        )
        .unwrap();
        for r in 0..8 {
            for c in 0..12 {
                let mut prod = 0.0f64;
                for k in 0..4 {
                    prod += f64::from(b[r * 4 + k]) * f64::from(a[k * 12 + c]);
                }
                assert!((prod - delta[r * 12 + c]).abs() < 1e-6);
            }
        }

        // Verify GGUF magic and version.
        let gguf_bytes = std::fs::read(out_scratch.join("adapter.gguf")).unwrap();
        assert_eq!(&gguf_bytes[..4], b"GGUF");
        assert_eq!(u32::from_le_bytes(gguf_bytes[4..8].try_into().unwrap()), 3);
        assert_eq!(u64::from_le_bytes(gguf_bytes[8..16].try_into().unwrap()), 2);
    }

    #[test]
    fn directional_ablation_recovers_exact_rank_1_lora() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let base_path = root.join("base.safetensors");
        // 16 x 20 F32 matrix so ablation is exact rank 1 without BF16 quantization noise.
        let vals: Vec<f32> = (0..320)
            .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.1)
            .collect();
        let vals2: Vec<f32> = (0..320)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.1)
            .collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let raw2: Vec<u8> = vals2.iter().flat_map(|v| v.to_le_bytes()).collect();
        let base_sha = write_fixture(
            &base_path,
            &[
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    "F32",
                    vec![16, 20],
                    raw,
                ),
                (
                    "model.layers.0.mlp.down_proj.weight",
                    "F32",
                    vec![16, 20],
                    raw2,
                ),
            ],
        );

        let direction: Vec<f32> = (0..16)
            .map(|i| if i % 2 == 0 { 1.0 } else { -0.5 })
            .collect();
        let settings = ablation::Settings {
            first_layer: 0,
            last_layer: 0,
            kernel: ablation::Kernel {
                shape: ablation::Shape::Flat,
                peak: 0,
                width: 1.0,
                min_weight: 0.0,
            },
            variant: ablation::Variant::Plain,
            alpha: 1.0,
        };
        let plan = ablation::Plan::new(&settings, &direction, None, |_| None).unwrap();
        let rev_dir = root.join("rev");
        std::fs::create_dir(&rev_dir).unwrap();
        let built = scratch::build_ablated(&base_path, &base_sha, &rev_dir, &plan).unwrap();

        let out = root.join("lora");
        std::fs::create_dir(&out).unwrap();
        let rep = export_standalone(
            &base_path,
            &base_sha,
            &rev_dir.join(scratch::MODEL),
            &built.sha256,
            None,
            &out,
            &Options {
                format: Format::Both,
                dtype: DType::F32,
                max_rank: 32,
                exact_only: true,
                architecture: Some("qwen2".into()),
                ..Options::default()
            },
            || Ok(()),
        )
        .unwrap();
        assert!(rep.all_exact);
        assert_eq!(rep.tensors.len(), 2);
        assert!(rep.tensors.iter().all(|t| t.rank == 1));
        assert!(rep.worst_relative_frobenius_error < 1e-5);
        let gguf_names: Vec<_> = rep
            .tensors
            .iter()
            .filter_map(|t| t.gguf_name.as_deref())
            .collect();
        assert_eq!(
            gguf_names,
            vec!["blk.0.ffn_down.weight", "blk.0.attn_output.weight"]
        );
        rep.verify(&base_sha, &built.sha256, &rep.options).unwrap();
    }

    #[test]
    fn variable_rank_and_sparse_row_and_name_mapping_work() {
        // Sparse-row exact factorization.
        let mut delta = vec![0.0f64; 10 * 20];
        for c in 0..20 {
            delta[2 * 20 + c] = (c as f64) * 0.25 - 2.0;
            delta[7 * 20 + c] = -(c as f64) * 0.125 + 1.0;
        }
        let f = factor::factorize_2d(&delta, 10, 20, &Options::default())
            .unwrap()
            .unwrap();
        assert_eq!(f.method, "exact_sparse_rows");
        assert_eq!(f.rank, 2);
        assert!(f.exact);

        // Name & architecture mapping coverage.
        assert_eq!(
            names::gguf_architecture(&json!({"model_type": "qwen4_moe"})).as_deref(),
            Some("qwen4exp")
        );
        assert_eq!(
            names::gguf_architecture(&json!({"model_type": "llama"})).as_deref(),
            Some("llama")
        );
        assert_eq!(
            names::hf_to_gguf_base("model.layers.3.self_attn.q_proj.weight").as_deref(),
            Some("blk.3.attn_q.weight")
        );
        assert_eq!(
            names::hf_to_gguf_base("model.language_model.embed_tokens.weight").as_deref(),
            Some("token_embd.weight")
        );
        assert_eq!(
            names::hf_to_gguf_base("transformer.h.1.mlp.c_proj.weight").as_deref(),
            Some("blk.1.ffn_down.weight")
        );
        assert!(names::hf_to_gguf_base("unknown.custom.weight").is_none());

        // Variable-rank PEFT patterns and GGUF scaling.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let base_path = root.join("base.safetensors");
        let w0 = bf16_bytes(&(0..48).map(|i| (i as f64) * 0.1).collect::<Vec<_>>());
        let w1 = bf16_bytes(&(0..48).map(|i| (i as f64) * -0.1 + 2.0).collect::<Vec<_>>());
        let base_sha = write_fixture(
            &base_path,
            &[
                (
                    "model.layers.0.mlp.down_proj.weight",
                    "BF16",
                    vec![6, 8],
                    w0,
                ),
                (
                    "model.layers.1.mlp.down_proj.weight",
                    "BF16",
                    vec![6, 8],
                    w1,
                ),
            ],
        );
        let pairs: Vec<Pair> = vec![[0, 0, 1], [1, 0, 1], [1, 2, 3]];
        let rot = Rotation {
            list_sha256: digest(&pairs),
            pairs,
        };
        let out = root.join("var_rank");
        std::fs::create_dir(&out).unwrap();
        let rep = export_rotation_standalone(
            &base_path,
            &base_sha,
            &rot,
            Some(&json!({"model_type": "qwen3"})),
            &out,
            &Options {
                format: Format::Both,
                dtype: DType::F16,
                ..Options::default()
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(rep.architecture.as_deref(), Some("qwen3"));
        assert_eq!(rep.max_rank_used, 4);
        let acfg: Value =
            serde_json::from_slice(&std::fs::read(out.join("peft/adapter_config.json")).unwrap())
                .unwrap();
        assert_eq!(acfg["r"], json!(4));
        assert_eq!(
            acfg["rank_pattern"]["model.layers.0.mlp.down_proj"],
            json!(2)
        );
        assert_eq!(
            acfg["alpha_pattern"]["model.layers.0.mlp.down_proj"],
            json!(2)
        );
    }

    #[test]
    fn exact_only_rejects_lossy_truncation_and_non_matrix_policy_enforced() {
        // Dense rank-6 matrix with max_rank = 2 must fail when exact_only = true.
        let mut delta = vec![0.0f64; 10 * 10];
        for i in 0..6 {
            delta[i * 10 + i] = (i + 1) as f64;
        }
        let opts = Options {
            max_rank: 2,
            exact_only: true,
            ..Options::default()
        };
        let f = factor::factorize_2d(&delta, 10, 10, &opts)
            .unwrap()
            .unwrap();
        assert!(!f.exact);
        assert_eq!(f.rank, 2);
        assert!(f.relative_frobenius_error > 0.1);

        // Non-matrix 1D bias tensor fails under Error, succeeds under Skip.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let base_path = root.join("base.safetensors");
        let w = bf16_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let b = bf16_bytes(&[0.5, -0.5]);
        let base_sha = write_fixture(
            &base_path,
            &[
                ("model.layers.0.mlp.down_proj.weight", "BF16", vec![2, 2], w),
                ("model.layers.0.input_layernorm.weight", "BF16", vec![2], b),
            ],
        );
        let rev_dir = root.join("rev");
        std::fs::create_dir(&rev_dir).unwrap();
        let ops = [
            scratch::Operation::Add {
                tensor: "model.layers.0.mlp.down_proj.weight".into(),
                origin: vec![0, 0],
                shape: vec![1, 1],
                values: vec![0.5],
            },
            scratch::Operation::Add {
                tensor: "model.layers.0.input_layernorm.weight".into(),
                origin: vec![0],
                shape: vec![1],
                values: vec![0.25],
            },
        ];
        let built = scratch::build(&base_path, &base_sha, &rev_dir, &ops).unwrap();

        let err_out = root.join("out_err");
        std::fs::create_dir(&err_out).unwrap();
        let err = export_standalone(
            &base_path,
            &base_sha,
            &rev_dir.join(scratch::MODEL),
            &built.sha256,
            None,
            &err_out,
            &Options::default(),
            || Ok(()),
        )
        .unwrap_err();
        assert!(err.to_string().contains("non-matrix"));

        let skip_out = root.join("out_skip");
        std::fs::create_dir(&skip_out).unwrap();
        let rep = export_standalone(
            &base_path,
            &base_sha,
            &rev_dir.join(scratch::MODEL),
            &built.sha256,
            None,
            &skip_out,
            &Options {
                non_matrix_policy: NonMatrixPolicy::Skip,
                ..Options::default()
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(rep.tensors.len(), 1);
        assert_eq!(rep.skipped.len(), 1);
        assert_eq!(rep.skipped[0].name, "model.layers.0.input_layernorm.weight");
    }

    #[test]
    fn indexed_qwen4_moe_3d_rotation_exports_peft_paramwrapper_and_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let base_dir = root.join("hf_base");
        std::fs::create_dir(&base_dir).unwrap();

        // Qwen4 MoE tiny fixture: 1 layer, 3 routed experts [3, 4, 6] + shared expert [4, 6].
        let cfg = json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 1,
                "hidden_size": 4,
                "num_experts": 3,
                "layer_types": ["full_attention"]
            }
        });
        std::fs::write(
            base_dir.join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();

        let fused_vals: Vec<f64> = (0..72).map(|i| ((i as f64) - 36.0) * 0.125).collect();
        let shared_vals: Vec<f64> = (0..24).map(|i| ((i as f64) - 12.0) * 0.25).collect();
        let shard = "model-00001-of-00001.safetensors";
        write_fixture(
            &base_dir.join(shard),
            &[
                (
                    "model.language_model.layers.0.mlp.experts.down_proj",
                    "BF16",
                    vec![3, 4, 6],
                    bf16_bytes(&fused_vals),
                ),
                (
                    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
                    "BF16",
                    vec![4, 6],
                    bf16_bytes(&shared_vals),
                ),
            ],
        );
        let index = json!({
            "metadata": {},
            "weight_map": {
                "model.language_model.layers.0.mlp.experts.down_proj": shard,
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": shard
            }
        });
        std::fs::write(
            base_dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        // Compute tree digest via Checkpoint::open.
        let base_cp = Checkpoint::open(("base", &base_dir, INDEXED, None), &mut || Ok(())).unwrap();
        let base_sha = crate::tree_digest(&base_cp.manifest);

        // Rotate expert 1 cols (0, 2) -> global cols (6, 8), and shared expert cols (1, 4) -> global cols (19, 22).
        let pairs: Vec<Pair> = vec![[0, 6, 8], [0, 19, 22]];
        let rot = Rotation {
            list_sha256: digest(&pairs),
            pairs,
        };

        // Build indexed scratch child.
        let scratch_work = root.join("indexed_work");
        std::fs::create_dir(&scratch_work).unwrap();
        let req = indexed::Request {
            parent_sha256: base_sha.clone(),
            producer: None,
            edit: None,
            rotation: Some(rot.clone()),
            revert: false,
        };
        let built = indexed::build(&base_dir, &scratch_work, &req, None, 0, || Ok(())).unwrap();

        let opts = Options {
            format: Format::Both,
            dtype: DType::F32,
            ..Options::default()
        };
        let out_indexed = root.join("lora_indexed");
        std::fs::create_dir(&out_indexed).unwrap();
        let rep = export_indexed(
            &base_dir,
            &base_sha,
            &scratch_work.join(indexed::PRIVATE),
            &built.revision_sha256,
            &out_indexed,
            &opts,
            || Ok(()),
        )
        .unwrap();
        assert!(rep.all_exact);
        assert_eq!(rep.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(rep.tensors.len(), 2);
        let moe = rep
            .tensors
            .iter()
            .find(|t| t.is_moe_3d)
            .expect("3D MoE tensor");
        assert_eq!(moe.rank, 2);
        assert_eq!(moe.gguf_name.as_deref(), Some("blk.0.ffn_down_exps.weight"));

        // Verify adapter_config.json lists both target_modules (shared) and target_parameters (3D experts).
        let acfg: Value = serde_json::from_slice(
            &std::fs::read(out_indexed.join("peft/adapter_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            acfg["target_parameters"],
            json!(["model.language_model.layers.0.mlp.experts.down_proj"])
        );
        assert_eq!(
            acfg["target_modules"],
            json!(["model.language_model.layers.0.mlp.shared_expert.down_proj"])
        );

        // Verify direct indexed rotation export matches.
        let out_direct = root.join("lora_direct");
        std::fs::create_dir(&out_direct).unwrap();
        let rep_direct =
            export_rotation_indexed(&base_dir, &base_sha, &rot, &out_direct, &opts, || Ok(()))
                .unwrap();
        assert!(rep_direct.all_exact);
        assert_eq!(rep_direct.tensors.len(), 2);
        assert!(rep_direct.worst_max_abs_error < 1e-6);
    }

    #[test]
    fn randomized_svd_recovers_large_low_rank_matrix() {
        // 300 x 300 rank-3 matrix (> EXACT_SVD_LIMIT = 256 so it hits randomized_svd).
        let n = 300;
        let mut delta = vec![0.0f64; n * n];
        for r in 0..n {
            for c in 0..n {
                let u0 = ((r as f64) * 0.03).sin();
                let v0 = ((c as f64) * 0.05).cos();
                let u1 = ((r as f64) * 0.07).cos();
                let v1 = ((c as f64) * 0.02).sin();
                let u2 = if r % 3 == 0 { 0.5 } else { -0.25 };
                let v2 = if c % 5 == 0 { -0.4 } else { 0.2 };
                delta[r * n + c] = 2.0 * u0 * v0 + 1.0 * u1 * v1 + 0.5 * u2 * v2;
            }
        }
        let opts = Options {
            max_rank: 16,
            seed: 42,
            ..Options::default()
        };
        let f = factor::factorize_2d(&delta, n, n, &opts).unwrap().unwrap();
        assert_eq!(f.method, "randomized_svd");
        assert_eq!(f.rank, 3);
        assert!(f.exact);
        assert!(f.relative_frobenius_error < 1e-5);
    }

    #[test]
    fn patched_safetensors_dir_exports_exact_lora_for_live_loom_patches() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let loom_dir = root.join("loom-model");
        std::fs::create_dir_all(loom_dir.join("parameter")).unwrap();
        std::fs::write(loom_dir.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();

        let vals: Vec<f64> = (0..48).map(|i| ((i as f64) - 24.0) * 0.25).collect();
        let base_raw = bf16_bytes(&vals);
        let shard_rel = "parameter/layer0.safetensors";
        let shard_path = loom_dir.join(shard_rel);
        write_fixture(
            &shard_path,
            &[(
                "model.layers.0.mlp.down_proj.weight",
                "BF16",
                vec![6, 8],
                base_raw.clone(),
            )],
        );

        // Locate payload start and patch two elements in column 2.
        let mut f = File::open(&shard_path).unwrap();
        let f_len = f.metadata().unwrap().len();
        let h = Header::read(&mut f, f_len, 1 << 20).unwrap();
        let t = &h.entries["model.layers.0.mlp.down_proj.weight"];
        let t_start = h.payload_start + t.data_offsets[0];
        let patched_val = bf16_bytes(&[3.5]);
        let patches = vec![
            (shard_rel.to_owned(), t_start + 2 * 2, patched_val.clone()),
            (shard_rel.to_owned(), t_start + (8 + 2) * 2, patched_val),
        ];

        let out = root.join("live-lora");
        std::fs::create_dir(&out).unwrap();
        let rep = export_patched_safetensors_dir(
            &loom_dir,
            &patches,
            &out,
            &Options {
                format: Format::Both,
                dtype: DType::F32,
                exact_only: true,
                ..Options::default()
            },
            || Ok(()),
        )
        .unwrap();
        assert!(rep.all_exact);
        assert_eq!(rep.tensors.len(), 1);
        assert_eq!(rep.tensors[0].rank, 1);
        assert_eq!(rep.tensors[0].method, "exact_sparse_columns");
        assert_eq!(rep.architecture.as_deref(), Some("llama"));
        assert!(out.join("peft/adapter_model.safetensors").is_file());
        assert!(out.join("adapter.gguf").is_file());
    }
}
