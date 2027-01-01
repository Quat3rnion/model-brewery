//! Private copy-on-write revisions of an indexed HF SafeTensors tree.
use super::{Summary, TensorInfo, ablation, rotation};
use crate::{
    Bundle, Entry, is_digest, token, tree_digest,
    weight_source::open_regular,
    weight_spectra::source::{Checkpoint, INDEXED},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    os::{fd::AsRawFd, unix::fs::MetadataExt},
    path::Path,
};

pub const JOB: &str = "scratch_indexed_hf";
pub const PRIVATE: &str = "brewery-private-hf-scratch";
pub const GGUF_SOURCE: &str = "indexed_scratch_gguf_source";
pub const DELTA: &str = "indexed-delta.bin";
pub(super) const MAX_TILE: usize = 32 << 20;
const EMBEDDING: &str = "model.language_model.embed_tokens.weight";

pub fn private_path(path: &Path) -> bool {
    path.components().any(|part| part.as_os_str() == PRIVATE)
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Edit {
    pub direction: Vec<f32>,
    pub settings: ablation::Settings,
    #[serde(default)]
    pub include_embeddings: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub parent_sha256: String,
    pub producer: Option<String>,
    pub edit: Option<Edit>,
    /// Absent from the wire of other edits, so their format does not change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<rotation::Rotation>,
    #[serde(default)]
    pub revert: bool,
}

impl Request {
    pub fn plan(&self) -> Result<Option<ablation::Plan>> {
        ensure!(is_digest(&self.parent_sha256), "invalid HF tree SHA-256");
        if let Some(id) = &self.producer {
            token(id)?;
        }
        ensure!(
            !self.revert
                || (self.producer.is_some() && self.edit.is_none() && self.rotation.is_none()),
            "revert needs a private indexed scratch parent and no edit"
        );
        if let Some(rotation) = &self.rotation {
            ensure!(self.edit.is_none(), "use one indexed edit at a time");
            rotation.verify()?;
        }
        self.edit
            .as_ref()
            .map(|edit| {
                ensure!(
                    edit.settings.variant == ablation::Variant::Plain
                        && edit.direction.iter().all(|v| v.is_finite()),
                    "indexed HF requires a finite direction and the plain variant"
                );
                ablation::Plan::new(&edit.settings, &edit.direction, None, |_| None)
            })
            .transpose()
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub revision_sha256: String,
    pub parent: Vec<Entry>,
    pub child: Vec<Entry>,
    pub tensors: Vec<TensorInfo>,
    pub delta: Summary,
}

impl Report {
    pub fn verify(&self, request: &Request) -> Result<()> {
        self.verify_bound(
            &request.parent_sha256,
            request.edit.is_some() || request.rotation.is_some() || request.revert,
        )
    }

    pub fn verify_bound(&self, parent_sha256: &str, edited: bool) -> Result<()> {
        for (files, digest) in [
            (&self.parent, parent_sha256),
            (&self.child, self.revision_sha256.as_str()),
        ] {
            Bundle {
                entry: ".".into(),
                files: files.clone(),
                digest: digest.into(),
            }
            .validate()?;
        }
        let written = self.tensors.iter().try_fold(0u64, |total, t| {
            ensure!(
                t.dtype == "BF16" && matches!(t.shape.len(), 2 | 3),
                "invalid indexed scratch tensor layout"
            );
            let bytes = t
                .shape
                .iter()
                .try_fold(2u64, |n, &axis| n.checked_mul(axis))
                .filter(|&n| n > 0)
                .context("invalid indexed scratch tensor size")?;
            total
                .checked_add(bytes)
                .context("indexed scratch tensor size overflow")
        })?;
        ensure!(
            self.parent
                .iter()
                .map(|f| (&f.path, f.bytes))
                .eq(self.child.iter().map(|f| (&f.path, f.bytes)))
                && self.delta.schema == "brewery.indexed-scratch-delta.v1"
                && self.delta.parent_sha256 == parent_sha256
                && self.delta.revision_sha256 == self.revision_sha256
                && self.delta.changed_tensors == self.tensors.len()
                && self.delta.changed_bytes == written
                && self.delta.changed_bytes == self.delta.delta_bytes
                && is_digest(&self.delta.delta_sha256)
                && self
                    .parent
                    .iter()
                    .zip(&self.child)
                    .all(|(a, b)| { a.sha256 == b.sha256 || a.path.ends_with(".safetensors") })
                && (edited || self.parent == self.child)
                && self.tensors.windows(2).all(|w| w[0].name < w[1].name),
            "indexed scratch receipt does not match its inputs"
        );
        Ok(())
    }
}

pub fn bytes(path: &Path) -> Result<u64> {
    crate::weight_spectra::source::indexed_bytes(path)
}

/// Import modified payloads into the parent's exact layout and record undo bytes.
pub fn import_export(
    source: &Path,
    parent_sha256: &str,
    export: &Path,
    export_sha256: &str,
    work: &Path,
    reserve: u64,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Report> {
    let mut parent =
        Checkpoint::open(("parent", source, INDEXED, Some(parent_sha256)), &mut check)?;
    let mut edit = Checkpoint::open(("export", export, INDEXED, Some(export_sha256)), &mut check)?;
    let config = parent
        .manifest
        .iter()
        .position(|file| file.path == "config.json")
        .context("missing HF config.json")?;
    let file = &mut parent.files[config].0;
    file.rewind()?;
    let config: serde_json::Value = crate::decode_limited(file, 1 << 20)?;
    // The pinned Qwen4 class does not load MTP. Retain those weights in
    // the original shards instead of treating their omission as an edit.
    let retained = |name: &str| config["model_type"] == "qwen4_moe" && name.starts_with("mtp.");
    ensure!(
        parent
            .entries
            .keys()
            .filter(|name| !retained(name))
            .eq(edit.entries.keys()),
        "Heretic changed the indexed tensor inventory"
    );
    let bytes = parent.manifest.iter().map(|file| file.bytes).sum::<u64>();
    crate::resources::disk_check(work, reserve.saturating_add(bytes.saturating_mul(2)))?;
    let dest = work.join(PRIVATE);
    fs::create_dir(&dest)?;
    let mut child = parent.manifest.clone();
    let mut targets = BTreeMap::new();
    let mut delta = new_file(&work.join(DELTA))?;
    let mut tensors = Vec::new();
    let (mut original, mut replacement) = (vec![0; MAX_TILE], vec![0; MAX_TILE]);
    for (name, t) in &parent.entries {
        if retained(name) {
            continue;
        }
        let incoming = &edit.entries[name];
        ensure!(
            t.dtype == incoming.dtype && t.shape == incoming.shape && t.bytes == incoming.bytes,
            "Heretic changed the shape or dtype of {name}"
        );
        let mut changed = false;
        let from = &mut parent.files[t.file].0;
        let to = &mut edit.files[incoming.file].0;
        for tile in (0..t.bytes).step_by(MAX_TILE) {
            check()?;
            let len = (t.bytes - tile).min(MAX_TILE as u64) as usize;
            let (old, new) = (&mut original[..len], &mut replacement[..len]);
            from.seek(SeekFrom::Start(t.offset + tile))?;
            to.seek(SeekFrom::Start(incoming.offset + tile))?;
            from.read_exact(old)?;
            to.read_exact(new)?;
            if old != new {
                ensure!(
                    t.dtype == "BF16" && matches!(t.shape.len(), 2 | 3),
                    "Heretic changed a non-BF16 matrix: {name}"
                );
                ensure!(
                    new.chunks_exact(2)
                        .all(|pair| u16::from_le_bytes([pair[0], pair[1]]) & 0x7f80 != 0x7f80),
                    "Heretic exported a non-finite value in {name}"
                );
                if !changed {
                    // Export the whole tensor as undo data, including earlier identical tiles.
                    from.seek(SeekFrom::Start(t.offset))?;
                    copy_exact(from, &mut delta, t.bytes, &mut check)?;
                    changed = true;
                }
                if let std::collections::btree_map::Entry::Vacant(slot) = targets.entry(t.file) {
                    let mut target = new_file(&dest.join(&child[t.file].path))?;
                    if !reflink(from, &target) {
                        from.rewind()?;
                        copy_exact(from, &mut target, child[t.file].bytes, &mut check)?;
                    }
                    slot.insert(target);
                }
                let target = targets.get_mut(&t.file).unwrap();
                target.seek(SeekFrom::Start(t.offset + tile))?;
                target.write_all(new)?;
            }
        }
        if changed {
            tensors.push(TensorInfo {
                name: name.clone(),
                shape: t.shape.clone(),
                dtype: t.dtype.clone(),
            });
        }
    }
    ensure!(!tensors.is_empty(), "Heretic export has no changed weights");
    edit.verify_unchanged()?;
    parent.verify_unchanged()?;
    for (index, entry) in child.iter_mut().enumerate() {
        check()?;
        if let Some(mut target) = targets.remove(&index) {
            target.sync_all()?;
            entry.sha256 = digest(&mut target, &mut check)?;
        } else {
            let output = dest.join(&entry.path);
            fs::create_dir_all(output.parent().unwrap())?;
            let (src, old) = &mut parent.files[index];
            keep(source, src, old, &output, entry, &mut check)?;
        }
    }
    for (file, before) in &parent.files {
        let after = file.metadata()?;
        ensure!(
            (before.len(), before.mtime(), before.mtime_nsec())
                == (after.len(), after.mtime(), after.mtime_nsec()),
            "HF parent changed during import"
        );
    }
    delta.sync_all()?;
    let changed_bytes = delta.metadata()?.len();
    let revision_sha256 = tree_digest(&child);
    let report = Report {
        revision_sha256: revision_sha256.clone(),
        parent: parent.manifest,
        child,
        delta: Summary {
            schema: "brewery.indexed-scratch-delta.v1".into(),
            parent_sha256: parent_sha256.into(),
            revision_sha256,
            changed_tensors: tensors.len(),
            changed_bytes,
            delta_bytes: changed_bytes,
            delta_sha256: digest(&mut delta, &mut check)?,
        },
        tensors,
    };
    report.verify_bound(parent_sha256, true)?;
    sync_dirs(&dest)?;
    File::open(work)?.sync_all()?;
    Ok(report)
}

fn copy_exact(
    from: &mut File,
    to: &mut File,
    bytes: u64,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    let mut left = bytes;
    let mut buf = vec![0; (1 << 20).min(bytes as usize)];
    while left != 0 {
        check()?;
        let part = left.min(buf.len() as u64) as usize;
        from.read_exact(&mut buf[..part])?;
        to.write_all(&buf[..part])?;
        left -= part as u64;
    }
    Ok(())
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    text_config: TextConfig,
    #[serde(default)]
    tie_word_embeddings: bool,
}

#[derive(Deserialize)]
struct TextConfig {
    hidden_size: u64,
    num_hidden_layers: usize,
    num_experts: u64,
    layer_types: Vec<String>,
    #[serde(default)]
    mtp_num_hidden_layers: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    #[serde(default)]
    tie_word_embeddings: bool,
}

/// The verified config of a Qwen4 MoE checkpoint.
fn qwen4(model: &mut Checkpoint) -> Result<Config> {
    let number = model
        .manifest
        .iter()
        .position(|f| f.path == "config.json")
        .context("missing Qwen4 config.json")?;
    let file = &mut model.files[number].0;
    file.rewind()?;
    let config: Config = crate::decode_limited(file, 1 << 20)?;
    let text = &config.text_config;
    ensure!(
        config.model_type == "qwen4_moe"
            && text.layer_types.len() == text.num_hidden_layers
            && (1..=4096).contains(&text.num_hidden_layers)
            && text.mtp_num_hidden_layers <= 64
            && (1..=4096).contains(&text.num_experts),
        "indexed directional edits require a Qwen4 MoE checkpoint"
    );
    Ok(config)
}

/// The column pairs of each expert matrix of each tensor that a rotation list
/// changes. Columns 0 to E x I - 1 are expert c / I, column c % I, of the fused
/// down projection. Later columns are the shared expert.
pub(super) type Rotated = BTreeMap<String, Vec<Vec<(usize, usize)>>>;

pub(super) fn rotated(model: &mut Checkpoint, rotation: &rotation::Rotation) -> Result<Rotated> {
    let text = qwen4(model)?.text_config;
    let hidden = text.hidden_size;
    // The expert count and width of one BF16 down projection.
    let matrix = |name: &str, fused: bool| {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        ensure!(
            !model.entries.contains_key(&format!("{stem}.bias")),
            "biased down projection {stem}"
        );
        let entry = model
            .entries
            .get(name)
            .with_context(|| format!("missing down projection {name}"))?;
        let (experts, rows, width) = match entry.shape.as_slice() {
            [experts, rows, width] if fused && *experts == text.num_experts => {
                (*experts, *rows, *width)
            }
            [rows, width] if !fused => (1, *rows, *width),
            _ => anyhow::bail!("invalid down projection shape for {name}"),
        };
        ensure!(entry.dtype == "BF16", "rotation requires BF16: {name}");
        ensure!(
            rows == hidden
                && width > 0
                && rows
                    .checked_mul(width)
                    .is_some_and(|n| n <= (MAX_TILE / 2) as u64),
            "expected a bounded output matrix for {name}"
        );
        Ok((experts, width))
    };
    let mut tensors = Rotated::new();
    for (layer, pairs) in rotation::by_layer(&rotation.pairs) {
        ensure!(
            (layer as usize) < text.num_hidden_layers,
            "layer {layer} is outside the Qwen4 checkpoint"
        );
        let prefix = format!("model.language_model.layers.{layer}.mlp");
        let fused = format!("{prefix}.experts.down_proj");
        let shared = format!("{prefix}.shared_expert.down_proj.weight");
        let (experts, width) = matrix(&fused, true)?;
        let routed = experts
            .checked_mul(width)
            .context("expert column overflow")?;
        for (i, j) in pairs {
            let (i, j) = (u64::from(i), u64::from(j));
            let crossed = "a pair crosses two experts";
            let (name, count, expert, i, j) = if i < routed && j < routed {
                ensure!(
                    i / width == j / width,
                    "{crossed}: layer {layer}, {i} and {j}"
                );
                (&fused, experts, i / width, i % width, j % width)
            } else {
                ensure!(
                    i >= routed && j >= routed,
                    "{crossed}: layer {layer}, {i} and {j} (routed and shared)"
                );
                let (_, shared_width) = matrix(&shared, false)?;
                ensure!(
                    i.max(j) - routed < shared_width,
                    "column {} is out of range in layer {layer}",
                    i.max(j)
                );
                (&shared, 1, 0, i - routed, j - routed)
            };
            tensors
                .entry(name.clone())
                .or_insert_with(|| vec![Vec::new(); count as usize])[expert as usize]
                .push((i as usize, j as usize));
        }
    }
    Ok(tensors)
}

fn writers<'a>(
    model: &mut Checkpoint,
    plan: &'a ablation::Plan,
    include_embeddings: bool,
) -> Result<BTreeMap<String, &'a ablation::Layer>> {
    let config = qwen4(model)?;
    let text = config.text_config;
    let mut writers = BTreeMap::new();
    if include_embeddings {
        let first = plan.layers().next().context("empty projection plan")?.1;
        let embedding = model
            .entries
            .get(EMBEDDING)
            .context("missing token embedding")?;
        ensure!(
            text.ple_layer_ids
                .iter()
                .all(|id| (1..=text.num_hidden_layers).contains(id)),
            "invalid one-based Qwen4 PLE layer IDs"
        );
        ensure!(
            !config.tie_word_embeddings
                && !text.tie_word_embeddings
                && embedding.dtype == "BF16"
                && matches!(embedding.shape.as_slice(), [rows, width] if *rows > 0 && *width == text.hidden_size),
            "expected an untied BF16 token embedding of the model width"
        );
        writers.insert(EMBEDDING.into(), first);
    }
    for (number, layer) in plan.layers() {
        ensure!(
            text.hidden_size == layer.hidden_size() as u64,
            "direction width does not match Qwen4 config"
        );
        let (prefix, attention) = if let Some(kind) = text.layer_types.get(number) {
            let stem = match kind.as_str() {
                "linear_attention" => "linear_attn.out_proj",
                "full_attention" | "indexed_attention" => "self_attn.o_proj",
                _ => anyhow::bail!("unsupported Qwen4 attention layout"),
            };
            (format!("model.language_model.layers.{number}"), stem)
        } else {
            let mtp = number - text.num_hidden_layers;
            ensure!(
                mtp < text.mtp_num_hidden_layers,
                "target layer is outside the Qwen4 checkpoint"
            );
            (format!("mtp.layers.{mtp}"), "self_attn.o_proj")
        };
        let mut stems = vec![
            (attention, false),
            ("mlp.shared_expert.down_proj", false),
            ("mlp.experts.down_proj", true),
        ];
        // Qwen4 stores one-based PLE layer IDs in config.json.
        if include_embeddings
            && number < text.num_hidden_layers
            && text.ple_layer_ids.contains(&(number + 1))
        {
            stems.push(("ple.value_proj", false));
        }
        for (stem, fused) in stems {
            let stem = format!("{prefix}.{stem}");
            ensure!(
                !model.entries.contains_key(&format!("{stem}.bias")),
                "biased residual writer {stem}"
            );
            let name = if fused {
                stem
            } else {
                format!("{stem}.weight")
            };
            let entry = model
                .entries
                .get(&name)
                .with_context(|| format!("missing residual writer {name}"))?;
            let [rows, cols] = match entry.shape.as_slice() {
                [experts, rows, cols] if fused && *experts == text.num_experts => [*rows, *cols],
                [rows, cols] if !fused => [*rows, *cols],
                _ => anyhow::bail!("invalid residual writer shape for {name}"),
            };
            ensure!(
                entry.dtype == "BF16"
                    && rows == text.hidden_size
                    && cols > 0
                    && rows
                        .checked_mul(cols)
                        .is_some_and(|n| n <= (MAX_TILE / 2) as u64),
                "expected a bounded BF16 output matrix for {name}"
            );
            writers.insert(name, layer);
        }
    }
    Ok(writers)
}

pub fn build(
    source: &Path,
    work: &Path,
    request: &Request,
    undo: Option<(&Path, &Report)>,
    reserve: u64,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Report> {
    let plan = request.plan()?;
    let mut model = Checkpoint::open(
        ("scratch", source, INDEXED, Some(&request.parent_sha256)),
        &mut check,
    )?;
    let writers = plan
        .as_ref()
        .zip(request.edit.as_ref())
        .map(|(plan, edit)| writers(&mut model, plan, edit.include_embeddings))
        .transpose()?
        .unwrap_or_default();
    let rotations = request
        .rotation
        .as_ref()
        .map(|rotation| rotated(&mut model, rotation))
        .transpose()?
        .unwrap_or_default();
    ensure!(request.revert == undo.is_some(), "missing indexed delta");
    let mut undo_file = undo
        .map(|(work, report)| {
            ensure!(
                report.child == model.manifest,
                "delta is for another HF tree"
            );
            let mut old = open_regular(&work.join(DELTA))?;
            ensure!(
                old.metadata()?.len() == report.delta.delta_bytes
                    && digest(&mut old, &mut check)? == report.delta.delta_sha256,
                "indexed delta hash mismatch"
            );
            old.rewind()?;
            Ok::<_, anyhow::Error>(old)
        })
        .transpose()?;
    let names: Vec<&str> = match undo {
        Some((_, report)) => report.tensors.iter().map(|t| t.name.as_str()).collect(),
        // A request has a projection or a rotation, never both.
        None => writers
            .keys()
            .chain(rotations.keys())
            .map(String::as_str)
            .collect(),
    };
    let mut changed_by_file = BTreeMap::<usize, u64>::new();
    let mut changed_bytes = 0u64;
    let mut tensors = Vec::new();
    for name in names {
        let t = model
            .entries
            .get(name)
            .context("delta tensor is missing from the child")?;
        changed_bytes = changed_bytes
            .checked_add(t.bytes)
            .context("delta overflow")?;
        *changed_by_file.entry(t.file).or_default() += t.bytes;
        tensors.push(TensorInfo {
            name: name.into(),
            shape: t.shape.clone(),
            dtype: t.dtype.clone(),
        });
    }
    let mut child = model.manifest.clone();
    let mut bytes_left = changed_bytes;
    crate::resources::disk_check(
        work,
        reserve.saturating_add(changed_bytes.saturating_mul(2)),
    )?;
    let dest = work.join(PRIVATE);
    fs::create_dir(&dest)?;
    let mut targets = BTreeMap::new();
    for (index, entry) in model.manifest.iter().enumerate() {
        check()?;
        let output = dest.join(&entry.path);
        fs::create_dir_all(output.parent().unwrap())?;
        let (file, old) = &mut model.files[index];
        if let Some(&written) = changed_by_file.get(&index) {
            let mut next = new_file(&output)?;
            if !reflink(file, &next) {
                crate::resources::disk_check(
                    work,
                    reserve
                        .saturating_add(bytes_left)
                        .saturating_add(entry.bytes)
                        .saturating_add(changed_bytes),
                )?;
                file.rewind()?;
                let mut buf = vec![0; 1 << 20];
                let mut left = entry.bytes;
                while left != 0 {
                    check()?;
                    let take = left.min(buf.len() as u64) as usize;
                    file.read_exact(&mut buf[..take])?;
                    next.write_all(&buf[..take])?;
                    left -= take as u64;
                }
                bytes_left -= written;
            }
            targets.insert(index, next);
        } else {
            crate::resources::disk_check(
                work,
                reserve
                    .saturating_add(bytes_left)
                    .saturating_add(entry.bytes)
                    .saturating_add(changed_bytes),
            )?;
            keep(source, file, old, &output, entry, &mut check)?;
        }
    }
    let mut delta = new_file(&work.join(DELTA))?;
    let mut tile = Vec::new();
    for info in &tensors {
        let t = &model.entries[&info.name];
        let embedding = info.name == EMBEDDING;
        // Restore only copies bytes, so it needs no whole matrix in memory.
        let step = if undo_file.is_some() {
            MAX_TILE
        } else {
            let [.., rows, cols] = t.shape.as_slice() else {
                anyhow::bail!("invalid BF16 delta matrix");
            };
            let row_group = if embedding { 1 } else { *rows };
            let matrix = row_group
                .checked_mul(*cols)
                .and_then(|n| n.checked_mul(2))
                .filter(|n| (1..=MAX_TILE as u64).contains(n))
                .context("invalid BF16 delta matrix")? as usize;
            ensure!(
                t.dtype == "BF16" && t.bytes % matrix as u64 == 0,
                "invalid BF16 delta matrix"
            );
            if embedding {
                MAX_TILE / matrix * matrix
            } else {
                matrix
            }
        };
        let target = targets
            .get_mut(&t.file)
            .context("changed shard was not copied")?;
        let source = &mut model.files[t.file].0;
        for at in (0..t.bytes).step_by(step) {
            tile.resize((t.bytes - at).min(step as u64) as usize, 0);
            check()?;
            source.seek(SeekFrom::Start(t.offset + at))?;
            source.read_exact(&mut tile)?;
            delta.write_all(&tile)?;
            if let Some(undo) = undo_file.as_mut() {
                undo.read_exact(&mut tile)?;
            } else if let Some(experts) = rotations.get(&info.name) {
                // One tile is one expert matrix.
                rotation::rotate(
                    &mut tile,
                    *t.shape.last().unwrap() as usize,
                    &experts[(at / step as u64) as usize],
                );
            } else if embedding {
                writers[&info.name].apply_embedding_rows(
                    request.edit.as_ref().unwrap().settings.alpha,
                    &mut tile,
                )?;
            } else {
                writers[&info.name].apply_matrix(
                    &t.dtype,
                    *t.shape.last().unwrap() as usize,
                    &mut tile,
                )?;
            }
            target.seek(SeekFrom::Start(t.offset + at))?;
            target.write_all(&tile)?;
        }
    }
    if let Some(mut undo) = undo_file {
        ensure!(
            undo.read(&mut [0; 1])? == 0,
            "unexpected bytes at end of indexed delta"
        );
    }
    for (index, mut target) in targets {
        check()?;
        target.sync_all()?;
        child[index].sha256 = digest(&mut target, &mut check)?;
    }
    for (fd, before) in &model.files {
        let now = fd.metadata()?;
        // Hardlink creation updates ctime. mtime and extent must still match.
        ensure!(
            (before.len(), before.mtime(), before.mtime_nsec())
                == (now.len(), now.mtime(), now.mtime_nsec()),
            "HF source changed during scratch creation"
        );
    }
    ensure!(
        (request.edit.is_none() && request.rotation.is_none()) || child != model.manifest,
        "the indexed edit changed no weight"
    );
    if let Some((_, original)) = undo {
        ensure!(
            child == original.parent,
            "indexed delta did not reconstruct the parent tree"
        );
    }
    delta.sync_all()?;
    let revision_sha256 = tree_digest(&child);
    let changed_tensors = tensors.len();
    let report = Report {
        revision_sha256: revision_sha256.clone(),
        parent: model.manifest,
        child,
        tensors,
        delta: Summary {
            schema: "brewery.indexed-scratch-delta.v1".into(),
            parent_sha256: request.parent_sha256.clone(),
            revision_sha256,
            changed_tensors,
            changed_bytes,
            delta_bytes: changed_bytes,
            delta_sha256: digest(&mut delta, &mut check)?,
        },
    };
    report.verify(request)?;
    sync_dirs(&dest)?;
    File::open(work)?.sync_all()?;
    Ok(report)
}

/// Put one unchanged file of the tree rooted at `source` into the child.
/// Without reflink support only a weight shard of private scratch is linked: a
/// link raises the Library inode's link count, which other readers reject.
fn keep(
    source: &Path,
    src: &mut File,
    old: &fs::Metadata,
    output: &Path,
    entry: &Entry,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    let mut target = new_file(output)?;
    if reflink(src, &target) {
        target.sync_all()?;
    } else if private_path(source) && entry.path.ends_with(".safetensors") {
        drop(target);
        fs::remove_file(output)?;
        // Link the inspected inode, not a path that a concurrent rename
        // could replace.
        link(src, output)?;
        let meta = super::super::open_regular_linked(output)?.metadata()?;
        ensure!(
            (meta.dev(), meta.ino()) == (old.dev(), old.ino()),
            "shard link changed source"
        );
    } else {
        src.rewind()?;
        copy_exact(src, &mut target, entry.bytes, check)?;
        ensure!(
            digest(&mut target, check)? == entry.sha256,
            "HF file changed"
        );
        target.sync_all()?;
    }
    Ok(())
}

fn new_file(path: &Path) -> Result<File> {
    Ok(OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)?)
}

fn reflink(source: &File, output: &File) -> bool {
    // Linux FICLONE, in the worker's supported Linux execution environment.
    unsafe { libc::ioctl(output.as_raw_fd(), 0x4004_9409, source.as_raw_fd()) == 0 }
}

pub(crate) fn link(source: &File, output: &Path) -> Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let src = CString::new(format!("/proc/self/fd/{}", source.as_raw_fd()))?;
    let dst = CString::new(output.as_os_str().as_bytes())?;
    let result = unsafe {
        libc::linkat(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::AT_SYMLINK_FOLLOW,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error()).context("cannot share unchanged source inode")
    }
}

fn digest(file: &mut File, check: &mut impl FnMut() -> Result<()>) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    file.rewind()?;
    let mut buf = vec![0; 1 << 20];
    loop {
        check()?;
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hash.update(&buf[..read]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn sync_dirs(path: &Path) -> Result<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            sync_dirs(&entry.path())?;
        }
    }
    File::open(path)?.sync_all()?;
    Ok(())
}
