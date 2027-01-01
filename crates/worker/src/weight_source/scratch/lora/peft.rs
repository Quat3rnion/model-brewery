//! Write PEFT-compatible `adapter_config.json` and `adapter_model.safetensors`.
use super::{ArtifactFile, DType, FactorizedTensor, PEFT_DIR, SCHEMA, names};
use crate::weight_source::scratch::encode;
use anyhow::{Result, ensure};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
};

struct Entry {
    name: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// Write `peft/adapter_config.json` and `peft/adapter_model.safetensors` under `out_dir`.
pub fn write_peft(
    out_dir: &Path,
    tensors: &[FactorizedTensor],
    dtype: DType,
    base_sha256: &str,
    revision_sha256: &str,
) -> Result<Vec<ArtifactFile>> {
    ensure!(!tensors.is_empty(), "LoRA export has no modified tensors");
    let dir = out_dir.join(PEFT_DIR);
    fs::DirBuilder::new().mode(0o700).create(&dir)?;

    let max_rank = tensors.iter().map(|t| t.rank).max().unwrap_or(1);
    let mut target_modules = BTreeSet::<String>::new();
    let mut target_parameters = BTreeSet::<String>::new();
    let mut rank_pattern = Map::new();
    let mut alpha_pattern = Map::new();
    let mut entries = Vec::<Entry>::with_capacity(tensors.len() * 2);

    for t in tensors {
        if let Some(experts) = t.experts {
            // 3D fused MoE tensor via PEFT ParamWrapper (matches tools/heretic/qwen4_bridge.py).
            let param = t.name.clone();
            target_parameters.insert(param.clone());
            if t.rank != max_rank {
                rank_pattern.insert(param.clone(), json!(t.rank));
                alpha_pattern.insert(param.clone(), json!(t.rank));
            }
            // lora_A: expert-major [E * r, in]
            let a_bytes = encode_slice(&t.a, dtype)?;
            entries.push(Entry {
                name: format!("base_model.model.{param}.lora_A.weight"),
                shape: vec![experts * t.rank, t.in_features],
                bytes: a_bytes,
            });
            // lora_B: rank-major [out, r * E] where view(out, r, E)[:, :, e] = B_e
            let mut b_reordered = vec![0.0f32; t.out_features * t.rank * experts];
            for e in 0..experts {
                let base_e = e * t.out_features * t.rank;
                for o in 0..t.out_features {
                    for k in 0..t.rank {
                        b_reordered[(o * t.rank + k) * experts + e] = t.b[base_e + o * t.rank + k];
                    }
                }
            }
            let b_bytes = encode_slice(&b_reordered, dtype)?;
            entries.push(Entry {
                name: format!("base_model.model.{param}.lora_B.weight"),
                shape: vec![t.out_features, t.rank * experts],
                bytes: b_bytes,
            });
        } else {
            let stem = names::peft_module_stem(&t.name);
            target_modules.insert(stem.to_owned());
            if t.rank != max_rank {
                rank_pattern.insert(stem.to_owned(), json!(t.rank));
                alpha_pattern.insert(stem.to_owned(), json!(t.rank));
            }
            entries.push(Entry {
                name: format!("base_model.model.{stem}.lora_A.weight"),
                shape: vec![t.rank, t.in_features],
                bytes: encode_slice(&t.a, dtype)?,
            });
            entries.push(Entry {
                name: format!("base_model.model.{stem}.lora_B.weight"),
                shape: vec![t.out_features, t.rank],
                bytes: encode_slice(&t.b, dtype)?,
            });
        }
    }

    entries.sort_by(|a, b| a.name.cmp(&b.name));

    let st_path = dir.join("adapter_model.safetensors");
    let st_file = write_safetensors(&st_path, &entries, dtype, base_sha256, revision_sha256)?;

    let mut cfg = Map::new();
    cfg.insert("peft_type".into(), json!("LORA"));
    cfg.insert("task_type".into(), json!("CAUSAL_LM"));
    cfg.insert("r".into(), json!(max_rank));
    cfg.insert("lora_alpha".into(), json!(max_rank));
    cfg.insert("lora_dropout".into(), json!(0.0));
    cfg.insert("bias".into(), json!("none"));
    cfg.insert("fan_in_fan_out".into(), json!(false));
    cfg.insert("inference_mode".into(), json!(true));
    cfg.insert(
        "target_modules".into(),
        json!(target_modules.into_iter().collect::<Vec<_>>()),
    );
    if !target_parameters.is_empty() {
        cfg.insert(
            "target_parameters".into(),
            json!(target_parameters.into_iter().collect::<Vec<_>>()),
        );
    }
    if !rank_pattern.is_empty() {
        cfg.insert("rank_pattern".into(), Value::Object(rank_pattern));
        cfg.insert("alpha_pattern".into(), Value::Object(alpha_pattern));
    }
    let cfg_bytes = serde_json::to_vec_pretty(&Value::Object(cfg))?;
    let mut cfg_out = cfg_bytes;
    cfg_out.push(b'\n');
    let cfg_path = dir.join("adapter_config.json");
    let cfg_file = write_atomic_readonly(
        &cfg_path,
        &cfg_out,
        &format!("{PEFT_DIR}/adapter_config.json"),
    )?;

    File::open(&dir)?.sync_all()?;
    Ok(vec![cfg_file, st_file])
}

fn write_safetensors(
    path: &Path,
    entries: &[Entry],
    dtype: DType,
    base_sha256: &str,
    revision_sha256: &str,
) -> Result<ArtifactFile> {
    let mut header = BTreeMap::<String, Value>::new();
    header.insert(
        "__metadata__".into(),
        json!({
            "format": "pt",
            "brewery_schema": SCHEMA,
            "brewery_base_sha256": base_sha256,
            "brewery_revision_sha256": revision_sha256,
            "brewery_qualification": "not release-qualified"
        }),
    );
    let mut offset = 0usize;
    let dtype_str = dtype.safetensors_name();
    for entry in entries {
        let end = offset + entry.bytes.len();
        header.insert(
            entry.name.clone(),
            json!({
                "dtype": dtype_str,
                "shape": entry.shape,
                "data_offsets": [offset, end]
            }),
        );
        offset = end;
    }
    let mut header_bytes = serde_json::to_vec(&header)?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o400)
        .open(path)?;
    let mut sha = Sha256::new();
    let len_bytes = (header_bytes.len() as u64).to_le_bytes();
    file.write_all(&len_bytes)?;
    sha.update(len_bytes);
    file.write_all(&header_bytes)?;
    sha.update(&header_bytes);
    let mut total = 8u64 + header_bytes.len() as u64;
    for entry in entries {
        file.write_all(&entry.bytes)?;
        sha.update(&entry.bytes);
        total += entry.bytes.len() as u64;
    }
    file.sync_all()?;
    Ok(ArtifactFile {
        path: format!("{PEFT_DIR}/adapter_model.safetensors"),
        sha256: format!("{:x}", sha.finalize()),
        bytes: total,
    })
}

pub(super) fn write_atomic_readonly(path: &Path, bytes: &[u8], rel: &str) -> Result<ArtifactFile> {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o400)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(ArtifactFile {
        path: rel.to_owned(),
        sha256: format!("{:x}", Sha256::digest(bytes)),
        bytes: bytes.len() as u64,
    })
}

pub(super) fn encode_slice(values: &[f32], dtype: DType) -> Result<Vec<u8>> {
    let width = dtype.byte_width();
    let dtype_name = dtype.safetensors_name();
    let mut out = vec![0u8; values.len() * width];
    for (i, &v) in values.iter().enumerate() {
        encode(
            dtype_name,
            f64::from(v),
            &mut out[i * width..(i + 1) * width],
        )?;
    }
    Ok(out)
}
