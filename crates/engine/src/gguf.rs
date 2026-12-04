//! Check metadata that affects the set of files and the trace engine selected.
//! The native reader still validates tensor metadata and loads the model.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufReader, Read, Seek},
    path::Path,
};

pub fn trace_metadata(path: &Path, attested_shards: usize) -> Result<Value> {
    let file = File::open(path)?;
    let (metadata, _, _) = read_metadata(file, true)?;
    let (arch, variant, template) = (metadata.arch, metadata.variant, metadata.template);
    ensure!(
        arch.as_deref().is_some_and(|a| !a.is_empty()),
        "GGUF architecture missing"
    );
    ensure!(
        arch.as_deref() != Some("deepseek4") || variant.as_deref() != Some("v41_flash"),
        "native routing captures are not supported by GGUF compare"
    );
    ensure!(
        metadata.split.0.unwrap_or(1).max(1) == attested_shards as u64
            && metadata.split.1.unwrap_or(0) == 0,
        "GGUF split metadata disagrees with staged shards"
    );
    let template_sha = template
        .as_ref()
        .map(|s| format!("{:x}", Sha256::digest(s.as_bytes())));
    Ok(
        json!({"architecture":arch,"embedded_default_template_sha256":template_sha,
              "staged_shards":attested_shards}),
    )
}

struct Metadata {
    arch: Option<String>,
    variant: Option<String>,
    template: Option<String>,
    split: (Option<u64>, Option<u64>),
    split_tensors: Option<u64>,
}

pub(crate) const MAX_TENSORS: usize = 1_000_000;

pub(crate) struct Shard {
    pub count: Option<u64>,
    pub index: Option<u64>,
    pub total_tensors: Option<u64>,
    pub tensors: BTreeSet<String>,
}

pub(crate) fn shard(file: File) -> Result<Shard> {
    let (metadata, mut r, (limit, tensor_count)) = read_metadata(file, false)?;
    ensure!(
        tensor_count <= MAX_TENSORS as u64,
        "GGUF tensor count exceeds inspection bounds"
    );
    let mut tensors = BTreeSet::new();
    for _ in 0..tensor_count {
        let name = read_string(&mut r, limit, 64)?;
        ensure!(
            !name.is_empty() && !name.contains('\0') && tensors.insert(name),
            "invalid or duplicate GGUF tensor name"
        );
        let dims = number(&mut r, 4)?;
        ensure!(
            (1..=4).contains(&dims),
            "invalid GGUF tensor dimension count"
        );
        // Dimension sizes, type and offset. The native loader validates data.
        skip(&mut r, limit, 8 * dims + 4 + 8)?;
    }
    Ok(Shard {
        count: metadata.split.0,
        index: metadata.split.1,
        total_tensors: metadata.split_tensors,
        tensors,
    })
}

fn read_metadata(file: File, trace: bool) -> Result<(Metadata, BufReader<File>, (u64, u64))> {
    let limit = file.metadata()?.len().min(128 << 20);
    let mut r = BufReader::new(file);
    let mut magic = [0; 4];
    r.read_exact(&mut magic)?;
    ensure!(
        &magic == b"GGUF" && matches!(number(&mut r, 4)?, 2 | 3),
        "unsupported GGUF header"
    );
    let tensors = number(&mut r, 8)?;
    let count = number(&mut r, 8)?;
    ensure!(count < 65536, "too many GGUF metadata fields");
    let (mut arch, mut variant, mut template, mut split_count, mut split_index) =
        (None, None, None, None, None);
    let mut split_tensors = None;
    for _ in 0..count {
        let key = read_string(&mut r, limit, 4096)?;
        let ty = number(&mut r, 4)?;
        match key.as_str() {
            "general.architecture" | "deepseek4.variant" | "tokenizer.chat_template" if trace => {
                let dst = match key.as_str() {
                    "general.architecture" => &mut arch,
                    "deepseek4.variant" => &mut variant,
                    _ => &mut template,
                };
                ensure!(
                    ty == 8 && dst.is_none(),
                    "invalid or duplicate {key} metadata"
                );
                *dst = Some(read_string(&mut r, limit, 256 << 10)?);
            }
            "split.count" | "split.no" => {
                let dst = if key == "split.count" {
                    &mut split_count
                } else {
                    &mut split_index
                };
                let width = match ty {
                    0 => 1,
                    2 => 2,
                    4 => 4,
                    10 => 8,
                    _ => bail!("invalid {key} type"),
                };
                ensure!(dst.is_none(), "duplicate {key}");
                *dst = Some(number(&mut r, width)?);
            }
            "split.tensors.count" => {
                // llama-gguf-split writes this as int32.
                ensure!(
                    ty == 5 && split_tensors.is_none(),
                    "invalid or duplicate {key} metadata"
                );
                let total = number(&mut r, 4)?;
                ensure!(
                    (1..=MAX_TENSORS as u64).contains(&total),
                    "invalid GGUF split tensor count"
                );
                split_tensors = Some(total);
            }
            _ if ty == 9 => {
                let member = number(&mut r, 4)?;
                let size = number(&mut r, 8)?;
                if member == 8 {
                    ensure!(size <= 2_000_000, "GGUF string array too large");
                    for _ in 0..size {
                        let len = number(&mut r, 8)?;
                        skip(&mut r, limit, len)?;
                    }
                } else {
                    let bytes = size
                        .checked_mul(scalar_width(member)?)
                        .context("GGUF array size overflow")?;
                    skip(&mut r, limit, bytes)?;
                }
            }
            _ => {
                let len = if ty == 8 {
                    number(&mut r, 8)?
                } else {
                    scalar_width(ty)?
                };
                skip(&mut r, limit, len)?;
            }
        }
        ensure!(
            r.stream_position()? <= limit,
            "GGUF metadata exceeds inspection bounds"
        );
    }
    ensure!(
        tensors > 0
            || (split_count.is_some_and(|count| count > 1)
                && split_index == Some(0)
                && split_tensors.is_some()),
        "GGUF contains no tensors"
    );
    Ok((
        Metadata {
            arch,
            variant,
            template,
            split: (split_count, split_index),
            split_tensors,
        },
        r,
        (limit, tensors),
    ))
}

pub(crate) fn scalar_width(ty: u64) -> Result<u64> {
    Ok(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => bail!("unsupported GGUF metadata type {ty}"),
    })
}

pub(crate) fn number(r: &mut impl Read, width: usize) -> Result<u64> {
    let mut bytes = [0; 8];
    r.read_exact(&mut bytes[..width])?;
    Ok(u64::from_le_bytes(bytes))
}

pub(crate) fn skip(r: &mut impl Seek, limit: u64, n: u64) -> Result<()> {
    let end = r
        .stream_position()?
        .checked_add(n)
        .context("GGUF metadata offset overflow")?;
    ensure!(end <= limit, "GGUF metadata exceeds inspection bounds");
    r.seek_relative(n.try_into()?)?;
    Ok(())
}

pub(crate) fn read_string(r: &mut (impl Read + Seek), limit: u64, max: u64) -> Result<String> {
    let len = number(r, 8)?;
    ensure!(
        len <= max && len <= limit.saturating_sub(r.stream_position()?),
        "GGUF metadata string exceeds bounds"
    );
    let mut bytes = vec![0; usize::try_from(len)?];
    r.read_exact(&mut bytes)?;
    Ok(String::from_utf8(bytes)?)
}
