use super::*;
use crate::{
    Entry as TreeEntry,
    weight_source::{Header, INDEX, open_regular, open_regular_linked, scratch::decode},
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File, Metadata},
    io::{Read, Seek, SeekFrom},
    os::unix::fs::MetadataExt,
    path::PathBuf,
};

mod gguf;

pub(crate) fn gguf_dimensions(
    file: &mut File,
    bytes: u64,
) -> Result<crate::direction_model::Dimensions> {
    let entries = gguf::inventory(file, bytes)?;
    crate::direction_model::dimensions(
        entries
            .iter()
            .map(|(name, t)| (name.as_str(), t.shape.as_slice())),
        "model.embed_tokens.weight",
        &["model.layers.", "blk."],
    )
}

const MAX_FILES: usize = 128;
const MAX_TENSORS: usize = 8192;
const MAX_TOTAL_BYTES: u64 = 256 << 30;
const HEADER_BYTES: u64 = 4 << 20;

#[derive(Serialize)]
pub(crate) struct Receipt {
    id: String,
    pub sha256: String,
    pub format: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    shards: Vec<(String, String)>,
}

pub(crate) const INDEXED: &str = "indexed_hf";

pub(crate) struct Checkpoint {
    pub entries: BTreeMap<String, Entry>,
    pub(crate) files: Vec<(File, Metadata)>,
    pub receipt: Receipt,
    pub(crate) manifest: Vec<TreeEntry>,
}

pub(crate) struct Entry {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub(crate) offset: u64,
    pub(crate) file: usize,
    pub(crate) bytes: u64,
}

impl Checkpoint {
    pub fn open(input: Input<'_>, cancelled: &mut impl FnMut() -> Result<()>) -> Result<Self> {
        Self::open_bounded(input, MAX_TOTAL_BYTES, cancelled)
    }

    pub fn open_bounded(
        (id, path, kind, expected): Input<'_>,
        max_bytes: u64,
        cancelled: &mut impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        let indexed = kind == INDEXED;
        let paths = if indexed {
            let mut paths = Vec::new();
            let mut members = 0;
            indexed_paths(path, path, 0, &mut members, &mut paths)?;
            let shards = paths.iter().filter(|p| is_shard(p)).count();
            ensure!(
                (1..=MAX_FILES).contains(&shards),
                "Invalid SafeTensors shard count"
            );
            paths.sort_unstable_by(|a, b| a.as_os_str().cmp(b.as_os_str()));
            paths
        } else if kind == "hf" {
            let mut paths = Vec::new();
            for (n, child) in fs::read_dir(path)?.enumerate() {
                ensure!(n < 4096, "Too many checkpoint directory entries");
                let path = child?.path();
                if is_shard(&path) {
                    paths.push(path);
                    ensure!(paths.len() <= MAX_FILES, "Too many SafeTensors shards");
                }
            }
            paths.sort_unstable();
            ensure!(
                !paths.is_empty() && expected.is_none(),
                "Expected a SafeTensors directory"
            );
            paths
        } else {
            ensure!(
                matches!(kind, "safetensors" | "gguf"),
                "Unsupported checkpoint format"
            );
            vec![path.to_owned()]
        };
        let mut entries = BTreeMap::new();
        let mut files = Vec::new();
        let mut hashes = Vec::new();
        let mut manifest = Vec::new();
        let mut buffer = vec![0; 1 << 20];
        let mut size = 0u64;
        for member in &paths {
            cancelled()?;
            let mut fd = if indexed {
                open_regular_linked(member)
            } else {
                open_regular(member)
            }
            .context("Cannot open a checkpoint file")?;
            let metadata = fd.metadata()?;
            size = size
                .checked_add(metadata.len())
                .context("Checkpoint size overflow")?;
            ensure!(
                size <= max_bytes,
                "Checkpoint exceeds the spectral job byte limit"
            );
            let shard = files.len();
            if kind == "gguf" {
                entries = gguf::inventory(&mut fd, metadata.len())?;
            } else if !indexed || is_shard(member) {
                let h = Header::read(&mut fd, metadata.len(), HEADER_BYTES)?;
                for (name, t) in h.entries {
                    insert(
                        &mut entries,
                        name.clone(),
                        Entry {
                            name,
                            shape: t.shape,
                            dtype: t.dtype,
                            offset: h.payload_start + t.data_offsets[0],
                            file: shard,
                            bytes: t.data_offsets[1] - t.data_offsets[0],
                        },
                    )?;
                }
            }
            fd.rewind()?;
            let mut sha = Sha256::new();
            let mut remaining = metadata.len();
            while remaining > 0 {
                cancelled()?;
                let count = remaining.min(buffer.len() as u64) as usize;
                fd.read_exact(&mut buffer[..count])?;
                sha.update(&buffer[..count]);
                remaining -= count as u64;
            }
            let digest = format!("{:x}", sha.finalize());
            ensure!(
                indexed || expected.is_none_or(|pin| pin == digest),
                "Checkpoint hash does not match its pinned revision"
            );
            let name = member
                .file_name()
                .and_then(|s| s.to_str())
                .context("Invalid shard filename")?;
            if indexed {
                let name = member
                    .strip_prefix(path)?
                    .to_str()
                    .context("Non-UTF-8 snapshot member")?;
                crate::relative(name)?;
                manifest.push(TreeEntry {
                    path: name.into(),
                    bytes: metadata.len(),
                    sha256: digest.clone(),
                });
            }
            if !indexed || is_shard(member) {
                hashes.push((name.to_string(), digest));
            }
            files.push((fd, metadata));
        }
        if indexed {
            let index = manifest
                .iter()
                .position(|file| file.path == INDEX)
                .context("Sharded SafeTensors needs an index")?;
            let (file, metadata) = &mut files[index];
            file.rewind()?;
            verify_index(file, metadata.len(), &entries, &paths)?;
        } else if paths.len() > 1 {
            let file =
                open_regular(&path.join(INDEX)).context("Sharded SafeTensors needs an index")?;
            verify_index(&file, file.metadata()?.len(), &entries, &paths)?;
        }
        let sha256 = if indexed {
            let sha = crate::tree_digest(&manifest);
            ensure!(
                expected.is_none_or(|pin| pin == sha),
                "Checkpoint tree hash does not match its pinned revision"
            );
            sha
        } else if hashes.len() == 1 {
            hashes[0].1.clone()
        } else {
            // Bind shard names and hashes, independently of filesystem order.
            format!("{:x}", Sha256::digest(serde_json::to_vec(&hashes)?))
        };
        let receipt = Receipt {
            id: id.into(),
            sha256,
            format: if kind == "gguf" { kind } else { "safetensors" }.into(),
            shards: if hashes.len() > 1 { hashes } else { Vec::new() },
        };
        let result = Self {
            entries,
            files,
            receipt,
            manifest,
        };
        result.verify_unchanged()?;
        Ok(result)
    }

    pub fn verify_unchanged(&self) -> Result<()> {
        for (file, old) in &self.files {
            let now = file.metadata()?;
            ensure!(
                (
                    now.len(),
                    now.ctime(),
                    now.ctime_nsec(),
                    now.mtime(),
                    now.mtime_nsec()
                ) == (
                    old.len(),
                    old.ctime(),
                    old.ctime_nsec(),
                    old.mtime(),
                    old.mtime_nsec()
                ),
                "Checkpoint changed during the spectral job"
            );
        }
        Ok(())
    }

    // Lineage only compares checkpoints with the same floating-point storage.
    // Avoid interpreting rounding differences between representations as edits.
    pub fn read_float_tile(
        &mut self,
        key: &str,
        offset: usize,
        len: usize,
        raw: &mut Vec<u8>,
    ) -> Result<()> {
        let t = &self.entries[key];
        let width = float_width(&t.dtype).context("Lineage requires floating-point weights")?;
        let fd = &mut self.files[t.file].0;
        raw.resize(len * width, 0);
        fd.seek(SeekFrom::Start(t.offset + (offset * width) as u64))?;
        fd.read_exact(raw)?;
        Ok(())
    }

    pub(super) fn measure(
        &mut self,
        key: &str,
        cancelled: &mut impl FnMut() -> Result<()>,
    ) -> Result<Option<Measurement>> {
        let Some(t) = self.entries.get(key) else {
            return Ok(None);
        };
        let mut result = Measurement {
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            metrics: None,
            reason: None,
        };
        let layout = quant_layout(&t.dtype);
        let (rows, cols, block, bytes) = match (t.shape.as_slice(), layout) {
            ([r, c], Some((block, bytes))) => (*r, *c, block, bytes),
            ([c], Some((block, bytes))) => (1, *c, block, bytes),
            (_, None) => {
                result.reason = Some("unsupported_dtype");
                return Ok(Some(result));
            }
            _ => {
                result.reason = Some("not_a_matrix_or_vector");
                return Ok(Some(result));
            }
        };
        if !(1..=math::MAX_AXIS as u64).contains(&rows)
            || !(1..=math::MAX_AXIS as u64).contains(&cols)
            || rows * cols > (1 << 30)
        {
            result.reason = Some("shape_outside_compute_limits");
            return Ok(Some(result));
        }
        let (rows, cols) = (rows as usize, cols as usize);
        ensure!(cols % block == 0, "Invalid quantized row width");
        let row_bytes = cols / block * bytes;
        let fd = &mut self.files[t.file].0;
        let mut raw = Vec::new();
        let mut values = Vec::new();
        let metrics = math::measure(rows, cols, |start, count| {
            cancelled()?;
            raw.resize(count * row_bytes, 0);
            fd.seek(SeekFrom::Start(t.offset + (start * row_bytes) as u64))?;
            fd.read_exact(&mut raw)?;
            values.clear();
            for chunk in raw.chunks_exact(bytes) {
                if block == 1 {
                    values.push(decode(&t.dtype, chunk));
                } else {
                    gguf::dequantize(&t.dtype, chunk, &mut values);
                }
            }
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "Non-finite weight in {key}"
            );
            Ok(DMatrix::from_row_slice(count, cols, &values))
        })?;
        result.metrics = Some(metrics);
        Ok(Some(result))
    }
}

pub(crate) fn indexed_bytes(path: &Path) -> Result<u64> {
    let mut paths = Vec::new();
    indexed_paths(path, path, 0, &mut 0, &mut paths)?;
    ensure!(
        paths.iter().any(|p| p == &path.join(INDEX))
            && (1..=MAX_FILES).contains(&paths.iter().filter(|p| is_shard(p)).count()),
        "Invalid indexed SafeTensors tree"
    );
    paths.iter().try_fold(0u64, |bytes, path| {
        bytes
            .checked_add(open_regular_linked(path)?.metadata()?.len())
            .filter(|&bytes| bytes <= MAX_TOTAL_BYTES)
            .context("Checkpoint exceeds 256 GiB")
    })
}

pub(super) fn float_width(dtype: &str) -> Option<usize> {
    match dtype {
        "F32" => Some(4),
        "F16" | "BF16" => Some(2),
        _ => None,
    }
}

fn is_shard(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "safetensors")
}

fn indexed_paths(
    root: &Path,
    directory: &Path,
    depth: usize,
    count: &mut usize,
    out: &mut Vec<PathBuf>,
) -> Result<()> {
    ensure!(
        depth <= 8,
        "Indexed snapshot directory depth exceeds its limit"
    );
    for child in fs::read_dir(directory)? {
        *count += 1;
        ensure!(*count <= 4096, "Too many checkpoint directory entries");
        let child = child?;
        let kind = child.file_type()?;
        let path = child.path();
        if kind.is_dir() {
            if matches!(
                path.strip_prefix(root)?.to_str(),
                Some(".cache/huggingface" | "__pycache__")
            ) {
                continue;
            }
            indexed_paths(root, &path, depth + 1, count, out)?;
        } else {
            ensure!(
                kind.is_file(),
                "Indexed snapshot requires regular files and directories"
            );
            ensure!(
                !is_shard(&path) || depth == 0,
                "SafeTensors shards must be at the root"
            );
            out.push(path);
        }
    }
    Ok(())
}

fn verify_index(
    mut file: impl Read,
    limit: u64,
    entries: &BTreeMap<String, Entry>,
    paths: &[PathBuf],
) -> Result<()> {
    ensure!(limit <= HEADER_BYTES, "SafeTensors index too large");
    let mut data = vec![0; limit as usize];
    file.read_exact(&mut data)?;
    #[derive(Deserialize)]
    struct Index {
        weight_map: WeightMap,
    }
    struct WeightMap(BTreeMap<String, String>);
    impl<'de> Deserialize<'de> for WeightMap {
        fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
            struct Map;
            impl<'de> serde::de::Visitor<'de> for Map {
                type Value = WeightMap;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a SafeTensors weight_map")
                }
                fn visit_map<A: serde::de::MapAccess<'de>>(
                    self,
                    mut rows: A,
                ) -> std::result::Result<Self::Value, A::Error> {
                    let mut map = BTreeMap::new();
                    while let Some((name, shard)) = rows.next_entry()? {
                        if map.insert(name, shard).is_some() {
                            return Err(serde::de::Error::custom("duplicate weight_map tensor"));
                        }
                    }
                    Ok(WeightMap(map))
                }
            }
            de.deserialize_map(Map)
        }
    }
    let Index {
        weight_map: WeightMap(map),
    } = serde_json::from_slice(&data)?;
    ensure!(
        map.len() == entries.len()
            && entries.iter().all(|(name, t)| {
                map.get(name).map(String::as_str)
                    == paths[t.file].file_name().and_then(|s| s.to_str())
            }),
        "SafeTensors shard index disagrees with tensor files"
    );
    Ok(())
}

fn insert(entries: &mut BTreeMap<String, Entry>, key: String, value: Entry) -> Result<()> {
    ensure!(entries.len() < MAX_TENSORS, "Too many checkpoint tensors");
    ensure!(
        entries.insert(key, value).is_none(),
        "Duplicate checkpoint tensor"
    );
    Ok(())
}

fn quant_layout(dtype: &str) -> Option<(usize, usize)> {
    Some(match dtype {
        "F32" => (1, 4),
        "F16" | "BF16" => (1, 2),
        "Q4_0" => (32, 18),
        "Q8_0" => (32, 34),
        "Q4_K" => (256, 144),
        "Q6_K" => (256, 210),
        _ => return None,
    })
}
