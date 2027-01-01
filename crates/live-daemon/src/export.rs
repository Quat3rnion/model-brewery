use crate::protocol::{
    CheckpointFormat, ExportLoraRequest, ExportLoraResponse, ExportRequest, ExportResponse,
    NOT_RELEASE_QUALIFIED, PatchRecord, now_ms,
};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::{FileExt, OpenOptionsExt, PermissionsExt},
    path::{Component, Path, PathBuf},
};

const HGN_HEADER_SIZE: usize = 104;
const HGN_ENTRY_SIZE: usize = 160;
const HGN_CHECKSUM_REL: usize = 152;
const HGN_MAX_TENSORS: usize = 4096;
const SAFETENSORS_MAX_HEADER: u64 = 16 * 1024 * 1024;

fn validate_rel_posix(rel: &str) -> Result<()> {
    ensure!(
        !rel.is_empty()
            && !rel.starts_with('/')
            && !rel.contains('\\')
            && !rel.chars().any(char::is_control)
            && rel
                .split('/')
                .all(|p| !p.is_empty() && p != "." && p != ".."),
        "invalid relative patch source_file: {rel}"
    );
    Ok(())
}

fn validate_output_path(
    output_path: &Path,
    approved_root: &Path,
    source_path: &Path,
) -> Result<PathBuf> {
    ensure!(output_path.is_absolute(), "output_path must be absolute");
    ensure!(
        !output_path
            .components()
            .any(|c| matches!(c, Component::ParentDir)),
        "output_path must not contain '..'"
    );
    ensure!(
        !output_path.exists() && output_path.symlink_metadata().is_err(),
        "export refuses to overwrite existing path"
    );
    let root = approved_root
        .canonicalize()
        .context("approved_export_root must exist")?;
    let parent = output_path
        .parent()
        .context("output_path must have a parent directory")?;
    let mut ancestor = parent;
    while !ancestor.exists() {
        ancestor = ancestor
            .parent()
            .context("output_path has no existing ancestor")?;
    }
    let canonical_ancestor = ancestor.canonicalize()?;
    ensure!(
        canonical_ancestor.starts_with(&root),
        "output_path is outside approved_export_root"
    );
    fs::create_dir_all(parent).context("create export parent directory")?;
    let canonical_parent = parent.canonicalize()?;
    ensure!(
        canonical_parent.starts_with(&root),
        "output_path is outside approved_export_root"
    );
    let file_name = output_path
        .file_name()
        .context("output_path must have a filename")?;
    let target = canonical_parent.join(file_name);
    let canonical_source = source_path
        .canonicalize()
        .context("source_path must exist")?;
    ensure!(
        target != canonical_source && !target.starts_with(&canonical_source),
        "export refuses to write onto or inside source_path"
    );
    ensure!(
        !target.exists() && target.symlink_metadata().is_err(),
        "export refuses to overwrite existing path"
    );
    Ok(target)
}

fn decode_patch(patch: &PatchRecord) -> Result<Vec<u8>> {
    validate_rel_posix(&patch.source_file)?;
    B64.decode(patch.bytes_b64.as_bytes())
        .with_context(|| format!("invalid base64 patch for {}", patch.source_file))
}

fn xor32_slice(bytes: &[u8]) -> u32 {
    let mut acc = 0u32;
    let mut chunks = bytes.chunks_exact(4);
    for chunk in &mut chunks {
        acc ^= u32::from_le_bytes(chunk.try_into().unwrap());
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        acc ^= u32::from_le_bytes(tail);
    }
    acc
}

fn xor32_file_range(file: &File, offset: u64, length: u64) -> Result<u32> {
    let mut acc = 0u32;
    let mut pos = 0u64;
    let mut buf = vec![0u8; 1024 * 1024];
    while pos < length {
        let mut take = buf.len().min((length - pos) as usize);
        if pos + (take as u64) < length {
            take &= !3;
        }
        file.read_exact_at(&mut buf[..take], offset + pos)?;
        acc ^= xor32_slice(&buf[..take]);
        pos += take as u64;
    }
    Ok(acc)
}

struct HgnTensorSpan {
    entry_offset: u64,
    offset: u64,
    length: u64,
    checksum: u32,
}

fn parse_hgn_spans(file: &mut File) -> Result<Vec<HgnTensorSpan>> {
    let file_size = file.metadata()?.len();
    ensure!(file_size >= HGN_HEADER_SIZE as u64, "truncated HGN file");
    let mut hdr = [0u8; HGN_HEADER_SIZE];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut hdr)?;
    ensure!(&hdr[0..4] == b"HGN1", "expected HGN1 magic");
    let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    ensure!(version == 2, "expected HGN version 2");
    let count = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let table = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    let declared_size = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
    ensure!(
        (1..=HGN_MAX_TENSORS).contains(&count)
            && table == HGN_HEADER_SIZE as u64
            && declared_size == file_size,
        "invalid HGN header bounds"
    );
    let mut spans = Vec::with_capacity(count);
    let mut entry = [0u8; HGN_ENTRY_SIZE];
    for idx in 0..count {
        let entry_offset = table + (idx * HGN_ENTRY_SIZE) as u64;
        file.read_exact_at(&mut entry, entry_offset)?;
        let offset = u64::from_le_bytes(entry[136..144].try_into().unwrap());
        let length = u64::from_le_bytes(entry[144..152].try_into().unwrap());
        let checksum = u32::from_le_bytes(entry[152..156].try_into().unwrap());
        ensure!(
            length > 0 && offset.checked_add(length).is_some_and(|e| e <= file_size),
            "invalid HGN tensor extent"
        );
        spans.push(HgnTensorSpan {
            entry_offset,
            offset,
            length,
            checksum,
        });
    }
    Ok(spans)
}

fn write_provenance(path: &Path, payload: &Value) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .context("create export provenance file")?;
    serde_json::to_writer_pretty(&mut file, payload)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    file.set_permissions(fs::Permissions::from_mode(0o644))?;
    Ok(())
}

fn export_hgn_v2(
    source_path: &Path,
    target_path: &Path,
    patches: &[PatchRecord],
    label: Option<&str>,
) -> Result<ExportResponse> {
    let source_name = source_path
        .file_name()
        .and_then(|s| s.to_str())
        .context("invalid HGN source filename")?;
    let parent = target_path.parent().context("target parent missing")?;
    let tmp = tempfile::NamedTempFile::new_in(parent)?;
    fs::copy(source_path, tmp.path()).context("copy source HGN checkpoint")?;

    let mut file = OpenOptions::new().read(true).write(true).open(tmp.path())?;
    let spans = parse_hgn_spans(&mut file)?;
    let mut touched = BTreeSet::new();
    for patch in patches {
        ensure!(
            patch.source_file == source_name,
            "patch source_file {:?} does not match HGN file {:?}",
            patch.source_file,
            source_name
        );
        let bytes = decode_patch(patch)?;
        if bytes.is_empty() {
            continue;
        }
        let p_end = patch
            .source_offset
            .checked_add(bytes.len() as u64)
            .context("patch offset overflow")?;
        let (idx, _) = spans
            .iter()
            .enumerate()
            .find(|(_, span)| {
                patch.source_offset >= span.offset && p_end <= span.offset + span.length
            })
            .context("patch range falls outside any HGN tensor payload")?;
        file.write_all_at(&bytes, patch.source_offset)?;
        touched.insert(idx);
    }

    for idx in touched {
        let span = &spans[idx];
        let new_xor = xor32_file_range(&file, span.offset, span.length)?;
        file.write_all_at(
            &new_xor.to_le_bytes(),
            span.entry_offset + HGN_CHECKSUM_REL as u64,
        )?;
    }

    // Re-verify all tensor checksums on the exported file.
    let verified_spans = parse_hgn_spans(&mut file)?;
    for span in &verified_spans {
        let actual = xor32_file_range(&file, span.offset, span.length)?;
        ensure!(
            actual == span.checksum,
            "HGN export checksum verification failed"
        );
    }
    file.sync_all()?;
    file.set_permissions(fs::Permissions::from_mode(0o644))?;
    drop(file);

    tmp.persist_noclobber(target_path)
        .map_err(|err| anyhow::anyhow!("persist exported HGN failed: {}", err.error))?;

    let target_name = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .context("invalid HGN target filename")?;
    let prov_path = parent.join(format!("{target_name}.brewery-live-export.json"));
    let provenance = json!({
        "schema": "brewery.live-export.v1",
        "format": "hgn",
        "source_file": source_name,
        "output_path": target_path.display().to_string(),
        "patches_applied": patches.len(),
        "label": label,
        "created_at_ms": now_ms(),
        "release_qualified": false,
        "qualification_notice": NOT_RELEASE_QUALIFIED,
    });
    write_provenance(&prov_path, &provenance)?;

    Ok(ExportResponse {
        output_path: target_path.display().to_string(),
        checkpoint_format: CheckpointFormat::Hgn,
        files_written: vec![target_path.display().to_string()],
        files_linked: Vec::new(),
        patches_applied: patches.len(),
        provenance_path: Some(prov_path.display().to_string()),
        release_qualified: false,
        qualification_notice: NOT_RELEASE_QUALIFIED.into(),
    })
}

fn safetensors_data_base(file: &File) -> Result<(u64, u64)> {
    let size = file.metadata()?.len();
    ensure!(size >= 8, "truncated safetensors file");
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len > 0 && header_len <= SAFETENSORS_MAX_HEADER && 8 + header_len <= size,
        "invalid safetensors header length"
    );
    Ok((8 + header_len, size))
}

fn walk_loom_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            bail!(
                "export rejects symlinks in Loom package: {}",
                path.display()
            );
        }
        if meta.is_dir() {
            walk_loom_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path.strip_prefix(root)?.to_path_buf();
            out.push(rel);
        }
    }
    Ok(())
}

fn export_loom(
    source_dir: &Path,
    target_dir: &Path,
    patches: &[PatchRecord],
    label: Option<&str>,
) -> Result<ExportResponse> {
    let canonical_src = source_dir.canonicalize()?;
    ensure!(canonical_src.is_dir(), "Loom source must be a directory");

    let mut patch_map: BTreeMap<String, Vec<(u64, Vec<u8>)>> = BTreeMap::new();
    for patch in patches {
        let bytes = decode_patch(patch)?;
        ensure!(
            patch.source_file.ends_with(".safetensors"),
            "Loom export patch must target a .safetensors shard"
        );
        patch_map
            .entry(patch.source_file.clone())
            .or_default()
            .push((patch.source_offset, bytes));
    }

    let mut rel_files = Vec::new();
    walk_loom_files(&canonical_src, &canonical_src, &mut rel_files)?;
    rel_files.sort();
    let known: BTreeSet<String> = rel_files
        .iter()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .collect();
    for rel in patch_map.keys() {
        ensure!(
            known.contains(rel),
            "patch targets unknown Loom shard: {rel}"
        );
    }

    // Atomically create the new output directory (fails if it already exists).
    fs::create_dir(target_dir).context("create Loom export directory")?;
    let result = (|| -> Result<ExportResponse> {
        let mut files_written = Vec::new();
        let mut files_linked = Vec::new();
        for rel in &rel_files {
            let rel_posix = rel.to_string_lossy().replace('\\', "/");
            let src = canonical_src.join(rel);
            let dst = target_dir.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            if let Some(shard_patches) = patch_map.get(&rel_posix) {
                fs::copy(&src, &dst)?;
                let file = OpenOptions::new().read(true).write(true).open(&dst)?;
                let (data_base, file_size) = safetensors_data_base(&file)?;
                for (offset, bytes) in shard_patches {
                    if bytes.is_empty() {
                        continue;
                    }
                    let end = offset
                        .checked_add(bytes.len() as u64)
                        .context("patch offset overflow")?;
                    ensure!(
                        *offset >= data_base && end <= file_size,
                        "Loom shard patch range falls outside SafeTensors payload"
                    );
                    file.write_all_at(bytes, *offset)?;
                }
                file.sync_all()?;
                file.set_permissions(fs::Permissions::from_mode(0o644))?;
                files_written.push(rel_posix);
            } else {
                if fs::hard_link(&src, &dst).is_err() {
                    fs::copy(&src, &dst)?;
                }
                files_linked.push(rel_posix);
            }
        }
        let prov_path = target_dir.join("brewery-live-export.json");
        let provenance = json!({
            "schema": "brewery.live-export.v1",
            "format": "loom",
            "output_path": target_dir.display().to_string(),
            "modified_shards": files_written,
            "linked_files": files_linked.len(),
            "patches_applied": patches.len(),
            "label": label,
            "created_at_ms": now_ms(),
            "release_qualified": false,
            "qualification_notice": NOT_RELEASE_QUALIFIED,
        });
        write_provenance(&prov_path, &provenance)?;
        Ok(ExportResponse {
            output_path: target_dir.display().to_string(),
            checkpoint_format: CheckpointFormat::Loom,
            files_written,
            files_linked,
            patches_applied: patches.len(),
            provenance_path: Some(prov_path.display().to_string()),
            release_qualified: false,
            qualification_notice: NOT_RELEASE_QUALIFIED.into(),
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(target_dir);
    }
    result
}

/// Export live weight patches non-destructively to a new path under `approved_export_root`.
pub fn export_checkpoint(
    source_path: &Path,
    checkpoint_format: CheckpointFormat,
    output_path: &Path,
    approved_export_root: &Path,
    req: &ExportRequest,
    session_patches: &[PatchRecord],
) -> Result<ExportResponse> {
    let target = validate_output_path(output_path, approved_export_root, source_path)?;
    let patches = req.patches.as_deref().unwrap_or(session_patches);
    match checkpoint_format {
        CheckpointFormat::Hgn => export_hgn_v2(source_path, &target, patches, req.label.as_deref()),
        CheckpointFormat::Loom => export_loom(source_path, &target, patches, req.label.as_deref()),
    }
}

/// Export live weight patches from a SafeTensors (Loom) checkpoint directly as PEFT and/or
/// GGUF LoRA adapter(s) under `approved_export_root` without copying untouched shards.
pub fn export_lora(
    source_path: &Path,
    checkpoint_format: CheckpointFormat,
    output_path: &Path,
    approved_export_root: &Path,
    req: &ExportLoraRequest,
    session_patches: &[PatchRecord],
) -> Result<ExportLoraResponse> {
    ensure!(
        checkpoint_format == CheckpointFormat::Loom,
        "LoRA export requires a SafeTensors (Loom) checkpoint; packed HGN v2 checkpoints are not supported"
    );
    req.options.validate()?;
    let patches = req.patches.as_deref().unwrap_or(session_patches);
    ensure!(
        !patches.is_empty(),
        "no live weight patches to export as LoRA"
    );
    let mut decoded = Vec::with_capacity(patches.len());
    for patch in patches {
        let bytes = decode_patch(patch)?;
        decoded.push((patch.source_file.clone(), patch.source_offset, bytes));
    }

    let target = validate_output_path(output_path, approved_export_root, source_path)?;
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new().mode(0o700).create(&target)?;

    let result = (|| -> Result<ExportLoraResponse> {
        let report = brewery_worker::weight_source::scratch::lora::export_patched_safetensors_dir(
            source_path,
            &decoded,
            &target,
            &req.options,
            || Ok(()),
        )?;
        let prov_path = target.join("brewery-live-lora-export.json");
        let provenance = json!({
            "schema": "brewery.live-lora-export.v1",
            "output_path": target.display().to_string(),
            "patches_applied": patches.len(),
            "label": req.label,
            "manifest_sha256": report.manifest_sha256,
            "created_at_ms": now_ms(),
            "release_qualified": false,
            "qualification_notice": NOT_RELEASE_QUALIFIED,
        });
        write_provenance(&prov_path, &provenance)?;
        Ok(ExportLoraResponse {
            output_path: target.display().to_string(),
            patches_applied: patches.len(),
            provenance_path: Some(prov_path.display().to_string()),
            report,
            release_qualified: false,
            qualification_notice: NOT_RELEASE_QUALIFIED.into(),
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&target);
    }
    result
}
