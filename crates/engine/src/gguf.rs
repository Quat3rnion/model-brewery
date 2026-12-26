//! Check metadata that affects the set of files and the trace engine selected.
//! The native reader still validates tensor metadata and loads the model.
use crate::gguf_conversion::inventory::{align, Namespace, Tensor};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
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

/// The bytes of an F16 key-value cache for one token: each layer keeps keys
/// and values for every KV head.
pub(crate) fn kv_bytes_per_token(path: &Path) -> Result<u64> {
    let shard = shard(File::open(path)?)?;
    let mut file = BufReader::new(File::open(path)?);
    let limit = file.get_ref().metadata()?.len();
    let mut value = |key: &str| -> Result<Option<(Option<String>, u64)>> {
        let Some((_, at, _)) = shard.fields.iter().find(|field| field.0 == key) else {
            return Ok(None);
        };
        file.seek(std::io::SeekFrom::Start(*at))?;
        match number(&mut file, 4)? {
            8 => Ok(Some((Some(read_string(&mut file, limit, 256)?), 0))),
            // An array gives a value for each layer: take the largest.
            9 => {
                let width = scalar_width(number(&mut file, 4)?)? as usize;
                let count = number(&mut file, 8)?;
                ensure!(count <= 4096, "GGUF per-layer array is too long");
                let mut largest = 0;
                for _ in 0..count {
                    largest = largest.max(number(&mut file, width)?);
                }
                Ok(Some((None, largest)))
            }
            ty => Ok(Some((None, number(&mut file, scalar_width(ty)? as usize)?))),
        }
    };
    let arch = value("general.architecture")?
        .and_then(|v| v.0)
        .context("GGUF architecture missing")?;
    let mut get =
        |name: &str| Ok::<_, anyhow::Error>(value(&format!("{arch}.{name}"))?.map(|v| v.1));
    let missing = "GGUF metadata does not give the size of the key-value cache";
    let layers = get("block_count")?.context(missing)?;
    let heads = get("attention.head_count")?.context(missing)?;
    let kv_heads = get("attention.head_count_kv")?.unwrap_or(heads);
    let head = match get("embedding_length")?.and_then(|n| n.checked_div(heads)) {
        Some(n) => n,
        None => 0,
    };
    let key = get("attention.key_length")?.unwrap_or(head);
    let val = get("attention.value_length")?.unwrap_or(head);
    ensure!(
        layers > 0 && kv_heads > 0 && key > 0 && val > 0,
        "{missing}"
    );
    layers
        .checked_mul(kv_heads)
        .and_then(|n| n.checked_mul(key.checked_add(val)?))
        .and_then(|n| n.checked_mul(2))
        .context(missing)
}

struct Metadata {
    arch: Option<String>,
    variant: Option<String>,
    template: Option<String>,
    split: (Option<u64>, Option<u64>),
    split_tensors: Option<u64>,
    alignment: u64,
    fields: Vec<(String, u64, u64)>,
}

pub(crate) const MAX_TENSORS: usize = 1_000_000;

pub(crate) struct Shard {
    pub count: Option<u64>,
    pub index: Option<u64>,
    pub total_tensors: Option<u64>,
    pub tensors: BTreeSet<String>,
    extents: BTreeMap<String, Extent>,
    data: u64,
    /// Key, and the byte range of its type and value.
    fields: Vec<(String, u64, u64)>,
}

struct Extent {
    ty: u64,
    shape: Vec<u64>,
    offset: u64,
    bytes: u64,
}

/// What a split must preserve: each tensor's type, shape and payload, and each
/// metadata value that does not describe the split itself.
#[derive(Default, PartialEq)]
pub(crate) struct Content {
    pub tensors: BTreeMap<String, (u64, Vec<u64>, [u8; 32])>,
    pub metadata: BTreeMap<String, [u8; 32]>,
}

impl Content {
    pub(crate) fn add(&mut self, file: File) -> Result<()> {
        let mut reader = file.try_clone()?;
        let shard = shard(file)?;
        let mut range = |start: u64, len: u64| -> Result<[u8; 32]> {
            reader.seek(SeekFrom::Start(start))?;
            let mut hash = Sha256::new();
            ensure!(
                io::copy(&mut (&mut reader).take(len), &mut hash)? == len,
                "GGUF file changed while being compared"
            );
            Ok(hash.finalize().into())
        };
        for (key, start, end) in shard.fields {
            if key.starts_with("split.") {
                continue;
            }
            let digest = range(start, end - start)?;
            ensure!(
                *self.metadata.entry(key).or_insert(digest) == digest,
                "GGUF split metadata values disagree"
            );
        }
        for (name, extent) in shard.extents {
            let digest = range(shard.data + extent.offset, extent.bytes)?;
            ensure!(
                self.tensors
                    .insert(name, (extent.ty, extent.shape, digest))
                    .is_none(),
                "duplicate GGUF tensor across split shards"
            );
        }
        Ok(())
    }
}

pub(crate) fn shard(file: File) -> Result<Shard> {
    let bytes = file.metadata()?.len();
    let (mut metadata, mut r, (limit, tensor_count)) = read_metadata(file, false)?;
    let fields = std::mem::take(&mut metadata.fields);
    let mut extents = BTreeMap::new();
    ensure!(
        tensor_count <= MAX_TENSORS as u64,
        "GGUF tensor count exceeds inspection bounds"
    );
    let mut tensors = BTreeSet::new();
    let mut payload = 0;
    for _ in 0..tensor_count {
        let name = read_string(&mut r, limit, 63)?;
        ensure!(
            !name.is_empty() && !name.contains('\0') && tensors.insert(name.clone()),
            "invalid or duplicate GGUF tensor name"
        );
        let dims = number(&mut r, 4)?;
        ensure!(
            (1..=4).contains(&dims),
            "invalid GGUF tensor dimension count"
        );
        let mut shape = Vec::with_capacity(dims as usize);
        for _ in 0..dims {
            let n = number(&mut r, 8)?;
            ensure!(
                (1..=i64::MAX as u64).contains(&n),
                "invalid GGUF tensor size"
            );
            shape.push(n);
        }
        let ty = number(&mut r, 4)?;
        let offset = number(&mut r, 8)?;
        let namespace = if (100..=104).contains(&ty) {
            Namespace::RocmFpx
        } else {
            Namespace::Stock
        };
        let tensor = Tensor { shape, ty, offset };
        ensure!(
            offset == align(payload, metadata.alignment)? && r.stream_position()? <= limit,
            "invalid GGUF tensor offset or table size"
        );
        let bytes = if let Some((block, width)) = match ty {
            // These storage types are not selectable conversion targets.
            9 => Some((32, 36)),    // Q8_1
            15 => Some((256, 292)), // Q8_K
            28 => Some((1, 8)),     // F64
            43 => Some((1, 1)),     // F8_E4M3
            _ => None,
        } {
            ensure!(
                tensor.shape[0].is_multiple_of(block),
                "invalid GGUF tensor row size"
            );
            tensor.shape[1..].iter().try_fold(
                (tensor.shape[0] / block)
                    .checked_mul(width)
                    .context("GGUF tensor size overflow")?,
                |n, dim| n.checked_mul(*dim).context("GGUF tensor size overflow"),
            )?
        } else {
            tensor.bytes(ty, namespace)?
        };
        payload = offset
            .checked_add(bytes)
            .context("GGUF tensor extent overflow")?;
        extents.insert(
            name,
            Extent {
                ty,
                shape: tensor.shape,
                offset,
                bytes,
            },
        );
    }
    let data = align(r.stream_position()?, metadata.alignment)?;
    if tensor_count > 0 {
        let payload = align(payload, metadata.alignment)?;
        ensure!(
            data.checked_add(payload).is_some_and(|end| end <= bytes),
            "GGUF tensor payload is truncated"
        );
    }
    Ok(Shard {
        count: metadata.split.0,
        index: metadata.split.1,
        total_tensors: metadata.split_tensors,
        tensors,
        extents,
        data,
        fields,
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
    let mut alignment = None;
    let mut fields = Vec::new();
    for _ in 0..count {
        let key = read_string(&mut r, limit, 4096)?;
        let value_at = r.stream_position()?;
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
                ensure!(
                    ty == 2 && dst.is_none(),
                    "invalid or duplicate {key} metadata"
                );
                *dst = Some(number(&mut r, 2)?);
            }
            "general.alignment" => {
                ensure!(
                    ty == 4 && alignment.is_none(),
                    "invalid or duplicate {key} metadata"
                );
                let n = number(&mut r, 4)?;
                ensure!(n.is_power_of_two(), "invalid GGUF alignment");
                alignment = Some(n);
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
        fields.push((key, value_at, r.stream_position()?));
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
            alignment: alignment.unwrap_or(32),
            fields,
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
