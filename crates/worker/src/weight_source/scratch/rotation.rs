//! Exact 90 degree rotations of pairs of MLP down-projection columns.
//!
//! A pair (i, j) of one layer makes new[i] = -old[j] and new[j] = old[i]. On
//! BF16 words this is a signed permutation: no arithmetic and no rounding.
//! The method, the edit format `["r", layer, [i, j], 90.0]` and the expert
//! column numbering are from Rogue (Apache-2.0), src/rogue/ops.py and
//! export.py; see NOTICE.
use super::{Header, MAX_EDIT_BYTES, ablation::MAX_TOTAL_BYTES};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fmt::Write as _,
};

pub const SCHEMA: &str = "brewery.rotation-list.v1";
pub const MAX_PAIRS: usize = 200_000;
/// The largest list file that the controller reads.
pub const MAX_FILE: usize = 8 << 20;
const MAX_LAYER: u64 = 4096;
const MAX_COLUMN: u64 = 1 << 31;

/// `[layer, i, j]`, in the order and orientation of the list.
pub type Pair = [u32; 3];

/// The pairs that one edit job applies, with the digest of their list.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Rotation {
    pub list_sha256: String,
    pub pairs: Vec<Pair>,
}

impl Rotation {
    pub fn verify(&self) -> Result<()> {
        check(&self.pairs)?;
        ensure!(
            digest(&self.pairs) == self.list_sha256,
            "rotation list SHA-256 mismatch"
        );
        Ok(())
    }

    /// The down projections of a dense checkpoint that the list changes.
    pub(super) fn dense_writers<'a>(
        &self,
        header: &'a Header,
    ) -> Result<BTreeMap<&'a str, Vec<(usize, usize)>>> {
        self.verify()?;
        let mut writers = BTreeMap::new();
        let mut total = 0;
        for (layer, pairs) in by_layer(&self.pairs) {
            let stem = format!("model.layers.{layer}.mlp.down_proj");
            ensure!(
                !header.entries.contains_key(&format!("{stem}.bias")),
                "rotation does not support the biased down projection {stem}"
            );
            let name = format!("{stem}.weight");
            let (name, tensor) = header
                .entries
                .get_key_value(&name)
                .with_context(|| format!("missing down projection {name}"))?;
            let [rows, cols] = tensor.shape.as_slice() else {
                anyhow::bail!("down projection {name} must be a matrix");
            };
            ensure!(*rows > 0, "down projection {name} must be a matrix");
            ensure!(tensor.dtype == "BF16", "rotation requires BF16: {name}");
            let bytes = tensor.data_offsets[1] - tensor.data_offsets[0];
            ensure!(
                bytes <= MAX_EDIT_BYTES,
                "down projection {name} exceeds 32 MiB"
            );
            total += bytes;
            ensure!(
                total <= MAX_TOTAL_BYTES,
                "rotation exceeds 256 MiB of tensors"
            );
            let pairs = pairs
                .into_iter()
                .map(|(i, j)| {
                    ensure!(
                        u64::from(i.max(j)) < *cols,
                        "column {} is out of range for {name} with {cols} columns",
                        i.max(j)
                    );
                    Ok((i as usize, j as usize))
                })
                .collect::<Result<_>>()?;
            writers.insert(name.as_str(), pairs);
        }
        Ok(writers)
    }
}

/// Apply pairs to one row-major [hidden, cols] BF16 matrix. The caller checks
/// that the columns are in range and that no column appears twice.
pub(super) fn rotate(bytes: &mut [u8], cols: usize, pairs: &[(usize, usize)]) {
    for row in bytes.chunks_exact_mut(cols * 2) {
        for &(i, j) in pairs {
            let (a, b) = (2 * i, 2 * j);
            let old = [row[a], row[a + 1]];
            // The high byte of a little-endian BF16 word holds the sign.
            row[a] = row[b];
            row[a + 1] = row[b + 1] ^ 0x80;
            row[b..b + 2].copy_from_slice(&old);
        }
    }
}

pub(super) fn by_layer(pairs: &[Pair]) -> BTreeMap<u32, Vec<(u32, u32)>> {
    let mut layers = BTreeMap::<u32, Vec<_>>::new();
    for &[layer, i, j] in pairs {
        layers.entry(layer).or_default().push((i, j));
    }
    layers
}

/// Limits of a list: 1 to 200,000 pairs and no column twice in a layer.
pub fn check(pairs: &[Pair]) -> Result<()> {
    ensure!(
        (1..=MAX_PAIRS).contains(&pairs.len()),
        "a rotation list needs 1 to {MAX_PAIRS} pairs"
    );
    let mut used = HashSet::with_capacity(pairs.len() * 2);
    for &[layer, i, j] in pairs {
        ensure!(
            u64::from(layer) < MAX_LAYER,
            "layer {layer} is out of range"
        );
        for column in [i, j] {
            ensure!(
                u64::from(column) < MAX_COLUMN,
                "column {column} is out of range"
            );
            // A second 90 degree rotation would compose, so refuse overlap.
            ensure!(
                used.insert((layer, column)),
                "layer {layer} uses column {column} twice"
            );
        }
    }
    Ok(())
}

/// The canonical compact serialization that the digest covers.
pub fn canonical(pairs: &[Pair]) -> String {
    let mut out = format!("{{\"schema\":\"{SCHEMA}\",\"edits\":[");
    for (n, [layer, i, j]) in pairs.iter().enumerate() {
        let comma = if n == 0 { "" } else { "," };
        write!(out, "{comma}[\"r\",{layer},[{i},{j}],90]").expect("write to a string");
    }
    out.push_str("]}");
    out
}

pub fn digest(pairs: &[Pair]) -> String {
    format!("{:x}", Sha256::digest(canonical(pairs)))
}

type Raw = (String, Number, Value, Number);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    schema: String,
    edits: Vec<Raw>,
}

/// Read the canonical form or a Rogue `edits.json` / `rogue_edits.json` bare
/// list.
pub fn parse(bytes: &[u8]) -> Result<Vec<Pair>> {
    ensure!(bytes.len() <= MAX_FILE, "the rotation list exceeds 8 MiB");
    const NOT_A_LIST: &str = "not a rotation list";
    let edits = if bytes.trim_ascii_start().starts_with(b"[") {
        serde_json::from_slice::<Vec<Raw>>(bytes)
            .map_err(|e| anyhow::anyhow!("{NOT_A_LIST}: {e}"))?
    } else {
        let file: File =
            serde_json::from_slice(bytes).map_err(|e| anyhow::anyhow!("{NOT_A_LIST}: {e}"))?;
        ensure!(file.schema == SCHEMA, "the schema must be {SCHEMA}");
        file.edits
    };
    let mut pairs = Vec::with_capacity(edits.len());
    for (n, (kind, layer, columns, angle)) in edits.into_iter().enumerate() {
        ensure!(
            kind == "r",
            "edit {n}: only kind \"r\" (rotation) is supported, found {kind:?}"
        );
        ensure!(
            angle.as_f64() == Some(90.0),
            "edit {n}: only the angle 90 is supported, found {angle}"
        );
        let integer = |value: Option<u64>| {
            value
                .and_then(|v| u32::try_from(v).ok())
                .with_context(|| format!("edit {n}: expected a small non-negative integer"))
        };
        let Some([i, j]) = columns.as_array().map(Vec::as_slice) else {
            anyhow::bail!("edit {n}: expected two columns");
        };
        pairs.push([
            integer(layer.as_u64())?,
            integer(i.as_u64())?,
            integer(j.as_u64())?,
        ]);
    }
    check(&pairs)?;
    Ok(pairs)
}
