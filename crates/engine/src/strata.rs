//! Structural reader for native Qwen4-35B-A3B text STRATA v1.2.
//! Layout: Strata 209be8e, strata_layout.hpp, q4_file.cpp and
//! qwen4_strata_reader.py; wire details checked against Hub pin e41f3637.
use crate::{progress::Progress, Job};
use anyhow::{ensure, Context, Result};
use brewery_worker::{strata as wire, weight_source::open_regular};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
};

const PAGE: u64 = 16384;
const MAX_FILE: u64 = 64 << 30;
const MANIFEST_LIMIT: usize = 4 << 20;
const LAYERS: usize = 40;
const EXPERTS: usize = 256;
const HIDDEN: u64 = 2048;
const MOE: u64 = 512;
const DIRECTORY_BYTES: usize = LAYERS * EXPERTS * 32;
// Native Qwen4 q4_file.hpp supports only IDs 1..8 (256 weights each).
const CODE_BYTES: [u64; 9] = [0, 58, 70, 102, 134, 166, 198, 70, 262];
const CODE_NAMES: [&str; 9] = [
    "", "S1.5", "S2_K", "S3_K", "S4_K", "S5_K", "S6_K", "S2_E8P", "S8_K",
];

fn le16(bytes: &[u8]) -> u16 {
    u16::from_le_bytes(bytes[..2].try_into().unwrap())
}
fn le32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}
fn le64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

#[derive(Debug)]
struct Section {
    id: usize,
    range: Range<u64>,
    sha256: [u8; 32],
}

fn extent(offset: u64, bytes: u64, limit: u64) -> Result<Range<u64>> {
    let end = offset.checked_add(bytes).context("extent overflow")?;
    ensure!(bytes > 0 && end <= limit, "empty or out-of-bounds extent");
    Ok(offset..end)
}

fn nonoverlapping(ranges: &mut [Range<u64>]) -> Result<()> {
    ranges.sort_unstable_by_key(|range| range.start);
    ensure!(
        ranges.windows(2).all(|pair| pair[0].end <= pair[1].start),
        "overlapping extents"
    );
    Ok(())
}

fn sections(header: &[u8; PAGE as usize], file_bytes: u64) -> Result<Vec<Section>> {
    ensure!(
        &header[..8] == b"STRATA\0\x01"
            && le32(&header[8..]) == 1
            && le16(&header[12..]) == 0
            && le16(&header[14..]) == 6
            && le16(&header[16..]) == 1
            && header[18..32].iter().all(|&b| b == 0)
            && header[416..].iter().all(|&b| b == 0),
        "unsupported magic, profile, tile layout, section table or sidecar"
    );
    let mut sections = Vec::new();
    for (id, entry) in header[32..416].chunks_exact(64).enumerate() {
        let start = le64(entry);
        let bytes = le64(&entry[8..]);
        let sha256: [u8; 32] = entry[16..48].try_into().unwrap();
        ensure!(
            le32(&entry[48..]) == id as u32
                && le32(&entry[52..]) == u32::from(matches!(id, 1 | 2 | 4))
                && le64(&entry[56..]) == 0
                && sha256 != [0; 32]
                && start >= PAGE
                && start.is_multiple_of(PAGE)
                && bytes.is_multiple_of(PAGE),
            "unknown or misaligned Section {id}"
        );
        sections.push(Section {
            id,
            range: extent(start, bytes, file_bytes)?,
            sha256,
        });
    }
    nonoverlapping(&mut sections.iter().map(|s| s.range.clone()).collect::<Vec<_>>())?;
    Ok(sections)
}

fn metadata_section(file: &mut File, section: &Section, cap: usize) -> Result<Vec<u8>> {
    let len = section.range.end - section.range.start;
    ensure!(
        len <= cap as u64,
        "Section {} exceeds metadata limit",
        section.id
    );
    let mut data = vec![0; len as usize];
    file.seek(SeekFrom::Start(section.range.start))?;
    file.read_exact(&mut data)?;
    check_digest(section, Sha256::digest(&data).into())?;
    Ok(data)
}

fn check_digest(section: &Section, digest: [u8; 32]) -> Result<()> {
    ensure!(
        digest == section.sha256,
        "STRATA section digest mismatch: Section {}",
        section.id
    );
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Tier {
    Compact,
    Balanced,
    Ultra,
}

impl Tier {
    fn name(&self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Balanced => "balanced",
            Self::Ultra => "ultra",
        }
    }
}

#[derive(Deserialize)]
struct Manifest {
    format: String,
    geometry: String,
    tier: Tier,
    fwht_block: u64,
    page_align_bytes: u64,
    config: Config,
    trunk_tensors: Vec<Tensor>,
    section2_preknowing: Vec<Region>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    text_config: TextConfig,
}

#[derive(Deserialize)]
struct TextConfig {
    model_type: String,
    num_hidden_layers: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    hidden_size: u64,
    moe_intermediate_size: u64,
    vocab_size: u64,
    shared_expert_intermediate_size: u64,
    num_attention_heads: u64,
    num_key_value_heads: u64,
    head_dim: u64,
    linear_num_key_heads: u64,
    linear_num_value_heads: u64,
    linear_key_head_dim: u64,
    linear_value_head_dim: u64,
    linear_conv_kernel_dim: u64,
    hc_count: u64,
    hc_lowrank: u64,
    indexer_n_heads: u64,
    indexer_kv_heads: u64,
    indexer_head_dim: u64,
    indexer_compress_ratio: u64,
    ple_embed_dim: u64,
    ple_conv_kernel_size: u64,
    ple_layer_ids: Vec<u64>,
    layer_types: Vec<String>,
}

#[derive(Deserialize)]
struct Region {
    name: String,
    offset: u64,
    bytes: u64,
}

#[derive(Deserialize)]
struct Tensor {
    #[serde(flatten)]
    region: Region,
    format: String,
    shape: Vec<u64>,
}

fn manifest(data: &[u8]) -> Result<Manifest> {
    // The Hub files contain one zstd frame followed by a zero-filled zstd
    // skippable frame. Do not accept concatenated data frames or hidden payloads.
    ensure!(data.starts_with(b"\x28\xb5\x2f\xfd"), "expected zstd frame");
    let frame_len = zstd::zstd_safe::find_frame_compressed_size(data)
        .map_err(|_| anyhow::anyhow!("invalid zstd frame size"))?;
    let (frame, padding) = data.split_at(frame_len);
    ensure!(
        padding.is_empty()
            || (padding.len() >= 8
                && padding[..4] == [0x50, 0x2a, 0x4d, 0x18]
                && le32(&padding[4..]) as usize == padding.len() - 8
                && padding[8..].iter().all(|&b| b == 0)),
        "unknown zstd manifest padding"
    );
    let content_size = zstd::zstd_safe::get_frame_content_size(frame)
        .ok()
        .flatten()
        .filter(|&size| size <= MANIFEST_LIMIT as u64)
        .context("missing or oversized zstd manifest content size")?;
    let raw = zstd::bulk::decompress(frame, content_size as usize)?;
    let manifest: Manifest = serde_json::from_slice(&raw)?;
    let text = &manifest.config.text_config;
    ensure!(
        manifest.format == "strata_v1.2"
            && manifest.geometry == "q4_lite"
            && manifest.fwht_block == 128
            && manifest.page_align_bytes == PAGE
            && manifest.config.model_type == "qwen4_moe"
            && text.model_type == "qwen4_moe_text"
            && text.num_hidden_layers == LAYERS
            && text.num_experts == EXPERTS
            && text.num_experts_per_tok == 8
            && text.hidden_size == HIDDEN
            && text.moe_intermediate_size == MOE
            && text.vocab_size == 248320
            && text.shared_expert_intermediate_size == MOE
            && (
                text.num_attention_heads,
                text.num_key_value_heads,
                text.head_dim
            ) == (16, 2, 256)
            && (
                text.linear_num_key_heads,
                text.linear_num_value_heads,
                text.linear_key_head_dim,
                text.linear_value_head_dim,
                text.linear_conv_kernel_dim
            ) == (16, 32, 128, 128, 4)
            && (text.hc_count, text.hc_lowrank) == (4, 256)
            && (
                text.indexer_n_heads,
                text.indexer_kv_heads,
                text.indexer_head_dim,
                text.indexer_compress_ratio
            ) == (4, 1, 128, 4)
            && (text.ple_embed_dim, text.ple_conv_kernel_size) == (2048, 4)
            && text.ple_layer_ids == [2]
            && text.layer_types.len() == LAYERS
            && text.layer_types.iter().enumerate().all(|(i, kind)| kind
                == if (i + 1) % 4 == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                })
            && !["shard_role", "hot_expert_ids", "arch"]
                .iter()
                .any(|key| manifest.extra.contains_key(*key))
            && [
                ("num_physical_layers", LAYERS),
                ("num_experts_per_layer", EXPERTS),
                ("num_experts", EXPERTS)
            ]
            .iter()
            .all(|(key, n)| manifest
                .extra
                .get(*key)
                .is_none_or(|v| v.as_u64() == Some(*n as u64))),
        "unsupported model, text geometry, version or sidecar"
    );
    Ok(manifest)
}

fn regions<'a>(items: impl Iterator<Item = &'a Region>, section: &Section) -> Result<()> {
    let mut names = HashSet::new();
    let mut ranges = Vec::new();
    for item in items {
        ensure!(
            !item.name.is_empty()
                && item.name.len() <= 255
                && item
                    .name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                && names.insert(item.name.as_str()),
            "invalid or duplicate entry name"
        );
        ranges.push(extent(
            item.offset,
            item.bytes,
            section.range.end - section.range.start,
        )?);
    }
    nonoverlapping(&mut ranges)
}

// q4_model.cu loads these exact tensor families. Shapes and storage classes
// match all three pinned text packs; only the two linear input matrices vary.
fn trunk_geometry(name: &str, tier: &Tier) -> Option<(&'static [u64], &'static str)> {
    const ROOT: &str = "model.language_model.";
    Some(match name {
        "sq.e8p_tables" => (&[256, 8], "U8"),
        "sq.expert_profile_strp" => (&[163848], "BIN"),
        "sq.rank_map" => (&[40, 256], "I16"),
        "lm_head.weight" | "model.language_model.embed_tokens.weight" => (&[248320, 2048], "S8_K"),
        "model.language_model.hyper_connection_mixer.hc_norm.weight" => (&[8192], "F32"),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight" => {
            (&[256, 8192], "S8_K")
        }
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight" => {
            (&[8192, 256], "S8_K")
        }
        _ => {
            let (layer, suffix) = name
                .strip_prefix(ROOT)?
                .strip_prefix("layers.")?
                .split_once('.')?;
            let i: usize = layer.parse().ok()?;
            if i >= LAYERS || i.to_string() != layer {
                return None;
            }
            if let Some(suffix) = suffix
                .strip_prefix("attn_hyper_connection.")
                .or_else(|| suffix.strip_prefix("mlp_hyper_connection."))
            {
                return Some(match suffix {
                    "hc_norm.weight" => (&[8192], "F32"),
                    "input_mix_weight_down.weight" => (&[256, 8192], "S8_K"),
                    "input_mix_weight_up.weight" => (&[8192, 256], "S8_K"),
                    "block_inject_weight.weight" => (&[4, 8192], "S8_K"),
                    _ => return None,
                });
            }
            let full = (i + 1).is_multiple_of(4);
            let linear_in = if matches!(tier, Tier::Compact) {
                "S6_K"
            } else {
                "S8_K"
            };
            match suffix {
                "self_attn.q_proj.weight" if full => (&[8192, 2048], "S8_K"),
                "self_attn.k_proj.weight" | "self_attn.v_proj.weight" if full => {
                    (&[512, 2048], "S8_K")
                }
                "self_attn.o_proj.weight" if full => (&[2048, 4096], "S8_K"),
                "self_attn.q_norm.weight" | "self_attn.k_norm.weight" if full => (&[256], "F32"),
                "self_attn.indexer.index_qk_proj.weight" if full => (&[640, 2048], "S8_K"),
                "self_attn.indexer.q_layernorm.weight" | "self_attn.indexer.k_layernorm.weight"
                    if full =>
                {
                    (&[128], "F32")
                }
                "linear_attn.in_proj_qkv.weight" if !full => (&[8192, 2048], linear_in),
                "linear_attn.in_proj_z.weight" if !full => (&[4096, 2048], linear_in),
                "linear_attn.out_proj.weight" if !full => (&[2048, 4096], "S8_K"),
                "linear_attn.in_proj_a.weight" | "linear_attn.in_proj_b.weight" if !full => {
                    (&[32, 2048], "BF16")
                }
                "linear_attn.conv1d.weight" if !full => (&[8192, 1, 4], "F32"),
                "linear_attn.A_log" | "linear_attn.dt_bias" if !full => (&[32], "F32"),
                "linear_attn.norm.weight" if !full => (&[128], "F32"),
                "mlp.gate.weight" => (&[256, 2048], "BF16"),
                "mlp.shared_expert.gate_proj.weight" | "mlp.shared_expert.up_proj.weight" => {
                    (&[512, 2048], "S8_K")
                }
                "mlp.shared_expert.down_proj.weight" => (&[2048, 512], "S8_K"),
                "mlp.shared_expert_gate.weight" => (&[1, 2048], "BF16"),
                "ple.conv1d.weight" if i == 1 => (&[8192, 1, 4], "F32"),
                "ple.key_proj.weight" if i == 1 => (&[8192, 2048], "S8_K"),
                "ple.value_proj.weight" if i == 1 => (&[2048, 2048], "S8_K"),
                "ple.norm_key.weight" | "ple.norm_query.weight" | "ple.norm_conv.weight"
                    if i == 1 =>
                {
                    (&[8192], "F32")
                }
                _ => return None,
            }
        }
    })
}

// q4_model.cu loads these nine section 2 preknowing regions in this order.
// The fixed native table is identical in the official Compact pack
// (strata-engine/Qwen4-35B-A3B-Strata@e41f3637) and in the pinned Balanced
// layout; Balanced carries zero-filled S2 data but keeps the native
// geometry. Offsets are relative to the start of section 2.
const PREKNOWING_REGIONS: [(&str, u64, u64); 9] = [
    ("alpha_stream_bf16", 0, 655360),
    ("embed_lookahead_L0_L5_s8k", 655360, 3219456),
    ("hc_lookahead_k2_s8k", 3874816, 20389888),
    ("hc_lookahead_k4_s8k", 24264704, 19316736),
    ("hc_lookahead_k6_s8k", 43581440, 18243584),
    ("top64k_screen_ids_i32", 61825024, 262144),
    ("dfly_screen_head_s4k", 62087168, 70254592),
    ("ple_hot_seed_ids_u32", 132341760, 1048576),
    ("ple_hot_seed_q8_0", 133390336, 35651584),
];

fn tables(manifest: &Manifest, sections: &[Section]) -> Result<BTreeMap<&'static str, usize>> {
    ensure!(
        manifest.trunk_tensors.len() == 894 && manifest.section2_preknowing.len() == 9,
        "unsupported Qwen4 text table cardinality"
    );
    regions(
        manifest.trunk_tensors.iter().map(|t| &t.region),
        &sections[1],
    )?;
    regions(manifest.section2_preknowing.iter(), &sections[2])?;
    // Positional check: the regions must be exactly the native table, in
    // order. A lookalike rename, a reorder or any extent change is rejected
    // even when the generic name, extent and non-overlap rules still hold.
    for (index, region) in manifest.section2_preknowing.iter().enumerate() {
        let (name, offset, bytes) = PREKNOWING_REGIONS[index];
        ensure!(
            region.name == name && region.offset == offset && region.bytes == bytes,
            "section 2 preknowing region does not match the native Qwen4 table"
        );
    }
    let mut formats = BTreeMap::new();
    // There are 894 allowed names. The count and the uniqueness check above
    // mean validating each name also proves none of the required names is absent.
    for tensor in &manifest.trunk_tensors {
        let (shape, format) = trunk_geometry(&tensor.region.name, &manifest.tier)
            .context("unknown Qwen4 text trunk tensor")?;
        ensure!(
            tensor.shape == shape && tensor.format == format && tensor.region.offset % 256 == 0,
            "trunk tensor does not match native Qwen4 geometry or storage"
        );
        let n = shape.iter().product::<u64>();
        let bytes = match format {
            "S6_K" => n / 256 * CODE_BYTES[6],
            "S8_K" => n / 256 * CODE_BYTES[8],
            "F32" => n * 4,
            "BF16" | "I16" => n * 2,
            "U8" | "BIN" => n,
            _ => unreachable!("fixed trunk storage class"),
        };
        ensure!(
            bytes == tensor.region.bytes,
            "trunk tensor byte length mismatch"
        );
        *formats.entry(format).or_insert(0) += 1;
    }
    Ok(formats)
}

fn directory(data: &[u8], section: &Section) -> Result<BTreeMap<&'static str, usize>> {
    ensure!(
        data.len() == DIRECTORY_BYTES,
        "unexpected expert directory count"
    );
    let limit = section.range.end - section.range.start;
    let mut ranges = Vec::with_capacity(LAYERS * EXPERTS);
    let mut codecs = BTreeMap::new();
    for (i, entry) in data.chunks_exact(32).enumerate() {
        let [gu, dn] = [entry[2] as usize, entry[3] as usize];
        ensure!(
            (le16(entry) as usize) == i % EXPERTS
                && (1..CODE_BYTES.len()).contains(&gu)
                && (1..CODE_BYTES.len()).contains(&dn)
                && le16(&entry[4..]) <= 2
                && le16(&entry[6..]) == 1
                && le32(&entry[24..]) == 0
                && le32(&entry[28..]) == 0,
            "unsupported expert id, codec, cluster or slab flags at entry {i}"
        );
        let start = le64(&entry[8..]);
        let bytes = u64::from(le32(&entry[16..]));
        // The WSP slab starts with 2*MOE scale bytes, then 256-weight
        // gate/up superblocks, then down superblocks, then page padding.
        let down = 2 * MOE + (2 * MOE * HIDDEN / 256) * CODE_BYTES[gu];
        let raw = down + (MOE * HIDDEN / 256) * CODE_BYTES[dn];
        ensure!(
            start.is_multiple_of(PAGE)
                && u64::from(le32(&entry[20..])) == down
                && bytes == raw.div_ceil(PAGE) * PAGE,
            "misaligned WSP slab or invalid down offset at entry {i}"
        );
        ranges.push(extent(start, bytes, limit)?);
        for codec in [gu, dn] {
            *codecs.entry(CODE_NAMES[codec]).or_insert(0) += 1;
        }
    }
    nonoverlapping(&mut ranges)?;
    ensure!(
        ranges[0].start == 0
            && ranges.last().unwrap().end == limit
            && ranges.windows(2).all(|pair| pair[0].end == pair[1].start),
        "gap in expert body coverage"
    );
    Ok(codecs)
}

fn verify(
    file: &mut File,
    header: &[u8],
    sections: &[Section],
    bytes: u64,
    progress: &Progress,
) -> Result<String> {
    let mut sorted: Vec<_> = sections.iter().collect();
    sorted.sort_unstable_by_key(|s| s.range.start);
    let mut phase = progress.start_at("verify_input", "bytes", Some(bytes), PAGE);
    let mut whole = Sha256::new();
    whole.update(header);
    let mut buf = vec![0; 1 << 20];
    file.seek(SeekFrom::Start(PAGE))?;
    let mut read = |mut left: u64, section_hash: Option<&mut Sha256>| -> Result<()> {
        let mut section_hash = section_hash;
        while left > 0 {
            let take = left.min(buf.len() as u64) as usize;
            file.read_exact(&mut buf[..take])?;
            whole.update(&buf[..take]);
            if let Some(hash) = section_hash.as_deref_mut() {
                hash.update(&buf[..take]);
            }
            left -= take as u64;
            phase.advance(take as u64);
        }
        Ok(())
    };
    let mut at = PAGE;
    for section in sorted {
        read(section.range.start - at, None)?;
        let mut hash = Sha256::new();
        read(section.range.end - section.range.start, Some(&mut hash))?;
        check_digest(section, hash.finalize().into())?;
        at = section.range.end;
    }
    read(bytes - at, None)?;
    phase.finish();
    Ok(format!("{:x}", whole.finalize()))
}

pub fn run(job: &Job, progress: &Progress) -> Result<Value> {
    let [input] = job.inputs.as_slice() else {
        anyhow::bail!("STRATA needs one resolved source");
    };
    ensure!(
        job.prompt.is_none() && wire::source(&input.kind, &input.path),
        "invalid STRATA input"
    );
    let pin = wire::expected_sha256(&job.kind, &job.options)?;
    let stamp = input
        .strata_source_stamp
        .as_ref()
        .context("missing STRATA source stamp")?;
    let mut file = open_regular(&input.path).context("STRATA source changed")?;
    ensure!(
        &wire::Stamp::new(&file.metadata()?) == stamp,
        "STRATA source changed"
    );
    let mut header = [0; PAGE as usize];
    ensure!(
        (PAGE..=MAX_FILE).contains(&stamp.bytes),
        "STRATA header invalid: unsupported file size"
    );
    file.read_exact(&mut header)
        .context("STRATA header invalid")?;
    let sections = sections(&header, stamp.bytes).context("STRATA header invalid")?;
    let s0 = metadata_section(&mut file, &sections[0], MANIFEST_LIMIT)?;
    let manifest = manifest(&s0).context("STRATA manifest invalid")?;
    let formats = tables(&manifest, &sections).context("STRATA tensor tables invalid")?;
    let s3 = metadata_section(&mut file, &sections[3], DIRECTORY_BYTES)?;
    let codecs = directory(&s3, &sections[4]).context("STRATA expert directory invalid")?;
    let verified = job.kind == wire::VERIFY;
    let digest = if verified {
        let sha256 = verify(&mut file, &header, &sections, stamp.bytes, progress)?;
        ensure!(
            pin.is_none_or(|pin| pin == sha256),
            "STRATA whole-file SHA-256 mismatch"
        );
        Some(sha256)
    } else {
        None
    };
    let current = open_regular(&input.path).context("STRATA source changed")?;
    ensure!(
        &wire::Stamp::new(&file.metadata()?) == stamp
            && &wire::Stamp::new(&current.metadata()?) == stamp,
        "STRATA source changed"
    );
    let mut result = json!({
        "kind":job.kind, "host":input.host, "format":"strata_v1.2",
        "architecture":"qwen4_moe_text", "tier":manifest.tier.name(), "bytes":stamp.bytes,
        "coverage": if verified { "structural_only" } else { "metadata_only" },
        "whole_file_hashed":verified, "expected_sha256_matched":pin.is_some(),
        "runtime_status":"unmeasured", "provenance_status":"not_established", "release_qualified":false,
        "verified_sections": if verified { vec![0, 1, 2, 3, 4, 5] } else { vec![0, 3] },
        "trunk_tensors":manifest.trunk_tensors.len(), "trunk_formats":formats,
        "preknowing_regions":manifest.section2_preknowing.len(),
        "routed_experts":LAYERS * EXPERTS, "expert_matrix_codecs":codecs,
    });
    if let Some(digest) = digest {
        result["sha256"] = json!(digest);
    }
    Ok(result)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Structural verification of a written pack for the conversion workflow. It
/// independently recomputes every section digest and the whole-file SHA-256
/// and reports the per-section values.
pub fn verify_pack(path: &Path, progress: &Progress) -> Result<Value> {
    let mut file = open_regular(path).context("STRATA source changed")?;
    let stamp = wire::Stamp::new(&file.metadata()?);
    ensure!(
        (PAGE..=MAX_FILE).contains(&stamp.bytes),
        "STRATA header invalid: unsupported file size"
    );
    let mut header = [0; PAGE as usize];
    file.read_exact(&mut header)
        .context("STRATA header invalid")?;
    let sections = sections(&header, stamp.bytes).context("STRATA header invalid")?;
    let s0 = metadata_section(&mut file, &sections[0], MANIFEST_LIMIT)
        .context("STRATA manifest invalid")?;
    let manifest = manifest(&s0).context("STRATA manifest invalid")?;
    let formats = tables(&manifest, &sections).context("STRATA tensor tables invalid")?;
    let s3 = metadata_section(&mut file, &sections[3], DIRECTORY_BYTES)
        .context("STRATA expert directory invalid")?;
    let codecs = directory(&s3, &sections[4]).context("STRATA expert directory invalid")?;
    let sha256 = verify(&mut file, &header, &sections, stamp.bytes, progress)?;
    let current = open_regular(path).context("STRATA source changed")?;
    ensure!(
        wire::Stamp::new(&file.metadata()?) == stamp
            && wire::Stamp::new(&current.metadata()?) == stamp,
        "STRATA source changed"
    );
    let section_values: Vec<Value> = sections
        .iter()
        .map(|section| {
            json!({
                "id": section.id,
                "offset": section.range.start,
                "bytes": section.range.end - section.range.start,
                "sha256": hex(&section.sha256),
            })
        })
        .collect();
    Ok(json!({
        "format":"strata_v1.2", "architecture":"qwen4_moe_text",
        "tier":manifest.tier.name(), "bytes":stamp.bytes, "sha256":sha256,
        "coverage":"structural_only", "whole_file_hashed":true,
        "verified_sections": vec![0, 1, 2, 3, 4, 5], "sections": section_values,
        "trunk_tensors":manifest.trunk_tensors.len(), "trunk_formats":formats,
        "preknowing_regions":manifest.section2_preknowing.len(),
        "routed_experts":LAYERS * EXPERTS, "expert_matrix_codecs":codecs,
        "runtime_status":"unmeasured", "provenance_status":"not_established",
        "release_qualified":false,
    }))
}
