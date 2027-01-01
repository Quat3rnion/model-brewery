//! Write llama.cpp-compatible GGUF v3 LoRA adapter files (2D dense and 3D MoE).
use super::{ArtifactFile, DType, FactorizedTensor, GGUF_FILE, SCHEMA, peft::encode_slice};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{fs::OpenOptions, io::Write, os::unix::fs::OpenOptionsExt, path::Path};

const ALIGNMENT: usize = 32;
const GGUF_VERSION: u32 = 3;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_STRING: u32 = 8;

struct GgufTensor {
    name: String,
    dims: Vec<u64>,
    bytes: Vec<u8>,
}

/// Write `adapter.gguf` under `out_dir`.
///
/// llama.cpp multiplies every LoRA tensor pair by `adapter.lora.alpha / r_tensor`.
/// To preserve exact variable per-tensor ranks, we set `global_alpha = max_rank` and
/// scale each tensor's `A` and `B` symmetrically by `sqrt(r_tensor / global_alpha)`.
pub fn write_gguf(
    out_dir: &Path,
    architecture: &str,
    tensors: &[FactorizedTensor],
    dtype: DType,
    base_sha256: &str,
    revision_sha256: &str,
) -> Result<ArtifactFile> {
    ensure!(
        !tensors.is_empty(),
        "GGUF LoRA export has no modified tensors"
    );
    let max_rank = tensors.iter().map(|t| t.rank).max().unwrap_or(1);
    let global_alpha = max_rank as f32;

    let mut gguf_tensors = Vec::<GgufTensor>::with_capacity(tensors.len() * 2);
    for t in tensors {
        let base_name = t
            .metrics
            .gguf_name
            .as_deref()
            .with_context(|| format!("tensor {} has no GGUF LoRA name mapping", t.name))?;
        let scale = (t.rank as f64 / f64::from(global_alpha)).sqrt() as f32;
        let scaled_a: Vec<f32> = if (scale - 1.0).abs() > 1e-7 {
            t.a.iter().map(|&x| x * scale).collect()
        } else {
            t.a.clone()
        };
        let scaled_b: Vec<f32> = if (scale - 1.0).abs() > 1e-7 {
            t.b.iter().map(|&x| x * scale).collect()
        } else {
            t.b.clone()
        };
        let (a_dims, b_dims) = if let Some(experts) = t.experts {
            // GGML column-major dims for contiguous [E, r, in] and [E, out, r].
            (
                vec![t.in_features as u64, t.rank as u64, experts as u64],
                vec![t.rank as u64, t.out_features as u64, experts as u64],
            )
        } else {
            // GGML column-major dims for contiguous [r, in] and [out, r].
            (
                vec![t.in_features as u64, t.rank as u64],
                vec![t.rank as u64, t.out_features as u64],
            )
        };
        gguf_tensors.push(GgufTensor {
            name: format!("{base_name}.lora_a"),
            dims: a_dims,
            bytes: encode_slice(&scaled_a, dtype)?,
        });
        gguf_tensors.push(GgufTensor {
            name: format!("{base_name}.lora_b"),
            dims: b_dims,
            bytes: encode_slice(&scaled_b, dtype)?,
        });
    }
    gguf_tensors.sort_by(|a, b| a.name.cmp(&b.name));

    let ggml_type = dtype.ggml_type_id();
    let mut header = b"GGUF".to_vec();
    header.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    header.extend_from_slice(&(gguf_tensors.len() as u64).to_le_bytes());

    let string_kvs = [
        ("general.type", "adapter"),
        ("adapter.type", "lora"),
        ("general.architecture", architecture),
        ("brewery.schema", SCHEMA),
        ("brewery.base_sha256", base_sha256),
        ("brewery.revision_sha256", revision_sha256),
        ("brewery.qualification", "not release-qualified"),
    ];
    let kv_count = (string_kvs.len() + 1) as u64;
    header.extend_from_slice(&kv_count.to_le_bytes());

    for (key, value) in string_kvs {
        push_str(&mut header, key);
        header.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        push_str(&mut header, value);
    }
    push_str(&mut header, "adapter.lora.alpha");
    header.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
    header.extend_from_slice(&global_alpha.to_le_bytes());

    let mut offset = 0u64;
    for t in &gguf_tensors {
        push_str(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&ggml_type.to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
        offset = offset
            .checked_add((t.bytes.len().next_multiple_of(ALIGNMENT)) as u64)
            .context("GGUF LoRA size overflow")?;
    }
    pad_vec(&mut header);

    let path = out_dir.join(GGUF_FILE);
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o400)
        .open(&path)?;
    let mut sha = Sha256::new();
    file.write_all(&header)?;
    sha.update(&header);
    let mut total = header.len() as u64;

    let zeros = [0u8; ALIGNMENT];
    for t in &gguf_tensors {
        file.write_all(&t.bytes)?;
        sha.update(&t.bytes);
        total += t.bytes.len() as u64;
        let rem = t.bytes.len() % ALIGNMENT;
        if rem != 0 {
            let pad = ALIGNMENT - rem;
            file.write_all(&zeros[..pad])?;
            sha.update(&zeros[..pad]);
            total += pad as u64;
        }
    }
    file.sync_all()?;
    Ok(ArtifactFile {
        path: GGUF_FILE.to_owned(),
        sha256: format!("{:x}", sha.finalize()),
        bytes: total,
    })
}

fn push_str(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn pad_vec(out: &mut Vec<u8>) {
    out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
}
