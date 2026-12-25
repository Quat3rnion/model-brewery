//! Local managed SafeTensors source policy. This is not the qualification pin.
use crate::{Bundle, Entry, absolute, decode_limited, is_digest, relative, tree_digest};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    ffi::CString,
    fs,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{ffi::OsStrExt, fs::MetadataExt},
    },
    path::{Path, PathBuf},
};

mod chunks;
mod header;
pub mod prepare;
pub mod scratch;
pub use chunks::{CHUNK_INDEX, CHUNK_INDEX_LIMIT, CHUNK_INDEX_SHA256, build_chunk_index};
pub use header::{Header, Tensor};

/// The internal job kind that prepares a large source.
pub const PREPARE: &str = "weight_prepare";
pub const PREPARE_REQUIRED: &str = "weight_prepare_required";
pub const SOURCE_CHANGED: &str = "weight_source_changed";
pub const PROOF_INVALID: &str = "weight_proof_invalid";

pub const GATE: &str = "BREWERY_WEIGHT_SAFETENSORS";
pub const PUBLICATION: &str = "BREWERY_WEIGHT_SAFETENSORS_PUBLICATION";
pub const VERIFY_BYTES: &str = "BREWERY_WEIGHT_SAFETENSORS_VERIFY_BYTES";
pub const INDEX: &str = "model.safetensors.index.json";
pub const LIMIT: u64 = 4 << 20;
pub const MAX_BYTES: u64 = 2 << 40;

pub fn supports(kind: &str) -> bool {
    matches!(kind, "hf" | "safetensors")
}

/// Match the native SafeTensors parser's logical key rule, not a path rule.
pub fn native_tensor_name(name: &str) -> bool {
    (1..=95).contains(&name.len())
        && name != "__metadata__"
        && name.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
}

pub fn tensor_name(name: &str, native_safe: bool) -> bool {
    if native_safe {
        return native_tensor_name(name);
    }
    (1..=63).contains(&name.len())
        && !name.starts_with('.')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

pub fn job(kind: &str) -> bool {
    matches!(
        kind,
        "weight_inspect" | "weight_propose" | "weight_tune" | "weight_apply"
    )
}

pub fn verify_limit(value: Option<&str>) -> Result<u64> {
    let limit: u64 = value
        .context("SafeTensors requires an immutable publication or explicit bounded verification")?
        .parse()?;
    ensure!(
        (1..=64 << 20).contains(&limit),
        "SafeTensors verification limit must be 1 to 67108864 bytes"
    );
    Ok(limit)
}

/// The most files that a directory source holds.
pub const MAX_MEMBERS: usize = 4096;
/// The most entries below the root of a source: files and folders, also the
/// ignored folders. tools/weight_safetensors.py has the same two limits.
pub const MAX_ENTRIES: usize = 4 * MAX_MEMBERS;
/// The most path components of a member name. The engine reads output
/// directories to the same depth.
pub const MEMBER_DEPTH: usize = 16;

/// Whether a directory of a source holds no members: compiled Python files at
/// each level, and hidden directories, such as the `.cache` of a Hub client, at
/// the top level.
pub(crate) fn ignored_directory(name: &str, top: bool) -> bool {
    name == "__pycache__" || top && name.starts_with('.')
}

/// The files below `root`, with their names relative to it. Each directory is
/// opened without following a link, and links and special files are refused.
/// A directory without files gives no member.
fn tree_members(root: &Path) -> Result<Vec<(String, fs::Metadata)>> {
    let mut members = Vec::new();
    let mut pending = vec![String::new()];
    let mut entries = 0usize;
    while let Some(prefix) = pending.pop() {
        let directory = if prefix.is_empty() {
            open_without_links(root, libc::O_DIRECTORY)?
        } else {
            open_without_links(&root.join(&prefix), libc::O_DIRECTORY)?
        };
        for child in fs::read_dir(format!("/proc/self/fd/{}", directory.as_raw_fd()))? {
            let child = child?;
            entries += 1;
            ensure!(entries <= MAX_ENTRIES, "too many HF bundle entries");
            let meta = fs::symlink_metadata(child.path())?;
            let component = child
                .file_name()
                .into_string()
                .map_err(|_| anyhow::anyhow!("invalid HF member name"))?;
            if meta.is_dir() && ignored_directory(&component, prefix.is_empty()) {
                continue;
            }
            let name = if prefix.is_empty() {
                component
            } else {
                format!("{prefix}/{component}")
            };
            relative(&name)?;
            let depth = name.split('/').count();
            ensure!(
                depth < MEMBER_DEPTH || depth == MEMBER_DEPTH && !meta.is_dir(),
                "HF source folders are too deep"
            );
            if meta.is_dir() {
                pending.push(name);
                continue;
            }
            ensure!(members.len() < MAX_MEMBERS, "too many HF bundle members");
            ensure!(
                meta.is_file() && meta.nlink() == 1,
                "HF requires regular files without links"
            );
            members.push((name, meta));
        }
    }
    Ok(members)
}

/// The members of a source: each file below a directory, sorted by name. An
/// ignored directory is never followed or read.
pub fn inventory(path: &Path, kind: &str) -> Result<Vec<(String, fs::Metadata)>> {
    absolute(path)?;
    ensure!(
        path.canonicalize()? == path,
        "noncanonical SafeTensors path"
    );
    let mut members = Vec::new();
    if kind == "hf" {
        ensure!(
            path.is_dir(),
            "HF weight source must be an indexed directory"
        );
        members = tree_members(path)?;
        ensure!(
            members.iter().any(|(name, _)| name == INDEX)
                && members
                    .iter()
                    .any(|(name, _)| name.ends_with(".safetensors") && !name.contains('/')),
            "HF requires model.safetensors.index.json and SafeTensors shards"
        );
        members.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    } else {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .context("invalid SafeTensors filename")?;
        relative(name)?;
        let meta = fs::symlink_metadata(path)?;
        ensure!(
            name.ends_with(".safetensors") && meta.is_file() && meta.nlink() == 1,
            "SafeTensors source must be one regular .safetensors file without links"
        );
        members.push((name.into(), meta));
    }
    Ok(members)
}

pub fn bounded_inventory(path: &Path, kind: &str, limit: u64) -> Result<()> {
    let members = inventory(path, kind)?;
    let total = members
        .iter()
        .try_fold(0u64, |n, (_, meta)| n.checked_add(meta.len()))
        .context("bundle size overflow")?;
    ensure!(
        total <= limit,
        "SafeTensors source exceeds explicit verification limit"
    );
    Ok(())
}

// This config file is an operator trust root: the publisher must compute the
// canonical file SHA-256 and the kernel's fs-verity digest of the SAME bytes.
// A library request cannot name this file or supply verity measurements.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Publication {
    schema: String,
    source: PathBuf,
    bundle_sha256: String,
    files: Vec<PublishedFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PublishedFile {
    path: String,
    bytes: u64,
    sha256: String,
    fsverity_sha256: String,
}

#[derive(Serialize)]
pub struct MeasuredFile {
    #[serde(flatten)]
    pub entry: Entry,
    pub device: u64,
    pub inode: u64,
}

pub struct Verified {
    pub bundle: Bundle,
    pub measured: Vec<MeasuredFile>,
    // Keep the measured inode live until the helper exits. The helper compares
    // its open fd's device and inode, not path metadata.
    _files: Vec<fs::File>,
}

pub fn publication(path: &Path, kind: &str, receipt: &Path) -> Result<Option<Verified>> {
    absolute(receipt)?;
    ensure!(
        receipt.canonicalize()? == receipt,
        "noncanonical SafeTensors publication receipt"
    );
    let file = open_regular(receipt)?;
    let before = file.metadata()?;
    ensure!(
        before.mode() & 0o022 == 0
            && (before.uid() == 0 || before.uid() == unsafe { libc::geteuid() }),
        "untrusted SafeTensors publication receipt permissions"
    );
    let pin: Publication = decode_limited(&file, LIMIT)?;
    let after = file.metadata()?;
    ensure!(
        before.ctime() == after.ctime() && before.ctime_nsec() == after.ctime_nsec(),
        "SafeTensors publication receipt changed during read"
    );
    ensure!(
        pin.schema == "brewery.weight-publication.v1",
        "invalid SafeTensors publication schema"
    );
    if pin.source != path {
        return Ok(None);
    }
    let members = inventory(path, kind)?;
    ensure!(
        members.len() == pin.files.len(),
        "SafeTensors publication membership changed"
    );
    let mut files = Vec::with_capacity(members.len());
    let mut measured = Vec::with_capacity(members.len());
    for ((name, meta), member) in members.into_iter().zip(pin.files) {
        ensure!(
            name == member.path && meta.len() == member.bytes && is_digest(&member.fsverity_sha256),
            "invalid SafeTensors publication member"
        );
        let physical = if kind == "hf" {
            path.join(&name)
        } else {
            path.to_owned()
        };
        let fd = open_regular(&physical)?;
        let opened = fd.metadata()?;
        ensure!(
            opened.dev() == meta.dev()
                && opened.ino() == meta.ino()
                && opened.len() == member.bytes,
            "SafeTensors source changed during measurement"
        );
        let actual = measure(&fd)?;
        ensure!(
            actual == member.fsverity_sha256,
            "SafeTensors fs-verity digest mismatch"
        );
        measured.push(MeasuredFile {
            entry: Entry {
                path: name,
                bytes: member.bytes,
                sha256: member.sha256,
            },
            device: opened.dev(),
            inode: opened.ino(),
        });
        files.push(fd);
    }
    let bundle = Bundle {
        entry: if kind == "hf" {
            ".".into()
        } else {
            measured[0].entry.path.clone()
        },
        digest: pin.bundle_sha256,
        files: measured.iter().map(|m| m.entry.clone()).collect(),
    };
    bundle.validate()?;
    ensure!(
        bundle.bytes()? <= MAX_BYTES,
        "SafeTensors publication exceeds model limit"
    );
    ensure!(
        bundle.digest == tree_digest(&bundle.files),
        "incorrect SafeTensors publication digest"
    );
    Ok(Some(Verified {
        bundle,
        measured,
        _files: files,
    }))
}

pub enum Proof {
    Verity(Verified),
    Chunks(chunks::Index),
}

impl Proof {
    pub fn bundle(&self) -> &Bundle {
        match self {
            Self::Verity(proof) => &proof.bundle,
            Self::Chunks(proof) => &proof.bundle,
        }
    }

    pub fn write_manifest(&self, writer: impl std::io::Write) -> Result<()> {
        match self {
            Self::Verity(proof) => serde_json::to_writer(writer, &proof.measured)?,
            Self::Chunks(proof) => serde_json::to_writer(writer, &proof.files)?,
        }
        Ok(())
    }
}

pub fn proof(
    path: &Path,
    kind: &str,
    configured: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Result<Option<Proof>> {
    match (configured(CHUNK_INDEX), configured(CHUNK_INDEX_SHA256)) {
        (Some(index), Some(digest)) => {
            let digest = digest.to_str().context("invalid chunk index SHA-256")?;
            if let Some(proof) = chunks::verified(path, kind, Path::new(&index), digest)? {
                return Ok(Some(Proof::Chunks(proof)));
            }
        }
        (None, None) => {}
        _ => anyhow::bail!("SafeTensors chunk index requires an operator-pinned SHA-256"),
    }
    match configured(PUBLICATION) {
        Some(receipt) => Ok(publication(path, kind, Path::new(&receipt))?.map(Proof::Verity)),
        None => Ok(None),
    }
}

pub fn open_regular(path: &Path) -> Result<fs::File> {
    let file = open_regular_linked(path)?;
    ensure!(
        file.metadata()?.nlink() == 1,
        "expected a regular file without links"
    );
    Ok(file)
}

// Indexed scratch trees can share immutable shard inodes. Still disallow
// symlinks in every path component and refuse non-regular files.
pub fn open_regular_linked(path: &Path) -> Result<fs::File> {
    let file = open_without_links(path, libc::O_NONBLOCK)?;
    ensure!(file.metadata()?.is_file(), "expected a regular file");
    Ok(file)
}

fn open_without_links(path: &Path, flags: i32) -> Result<fs::File> {
    absolute(path)?;
    let root = fs::File::open("/")?;
    let name = CString::new(path.strip_prefix("/")?.as_os_str().as_bytes())?;
    // RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS, including mutable ancestors.
    let how = [
        (libc::O_RDONLY | libc::O_CLOEXEC | flags) as u64,
        0,
        0x08 | 0x04,
    ];
    let fd = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            root.as_raw_fd(),
            name.as_ptr(),
            how.as_ptr(),
            std::mem::size_of_val(&how),
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(unsafe { fs::File::from_raw_fd(fd as i32) })
}

fn measure(fd: &fs::File) -> Result<String> {
    #[repr(C)]
    struct Measurement {
        algorithm: u16,
        size: u16,
        digest: [u8; 32],
    }
    // FS_IOC_MEASURE_VERITY = _IOWR('f', 134, struct fsverity_digest)
    // with the four-byte header; the trailing digest is a flexible array.
    #[cfg(not(target_arch = "x86_64"))]
    anyhow::bail!("SafeTensors fs-verity measurement is unsupported on this architecture");
    #[cfg(target_arch = "x86_64")]
    {
        let mut output = Measurement {
            algorithm: 0,
            size: 32,
            digest: [0; 32],
        };
        if unsafe { libc::ioctl(fd.as_raw_fd(), 0xc004_6686, &mut output) } < 0 {
            return Err(std::io::Error::last_os_error())
                .context("SafeTensors immutable fs-verity proof unavailable");
        }
        ensure!(
            output.algorithm == 1 && output.size == 32,
            "SafeTensors requires SHA-256 fs-verity"
        );
        Ok(output.digest.iter().map(|b| format!("{b:02x}")).collect())
    }
}
