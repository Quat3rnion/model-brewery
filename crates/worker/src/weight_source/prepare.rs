//! Preparation records for large sources. A record is `operator_local`: it
//! states the bytes that this worker read at one time. It does not claim Hub
//! origin or release qualification.
use super::{MAX_BYTES, SOURCE_CHANGED, chunks, inventory, open_regular, supports};
use crate::{Entry, absolute, atomic, is_digest, tree_digest, worker_settings::Proof};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    os::unix::{
        ffi::OsStrExt,
        fs::{DirBuilderExt, MetadataExt},
    },
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const DIRECTORY: &str = "weight-proofs";
const INDEX: &str = "index.json";
const RECORD: &str = "record.json";
const SCHEMA: &str = "brewery.weight-proof.v1";
const BASIS: &str = "operator_local";

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Stamp {
    device: u64,
    inode: u64,
    bytes: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl Stamp {
    fn new(m: &fs::Metadata) -> Self {
        Self {
            device: m.dev(),
            inode: m.ino(),
            bytes: m.len(),
            mtime: (m.mtime(), m.mtime_nsec()),
            ctime: (m.ctime(), m.ctime_nsec()),
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Member {
    path: String,
    stamp: Stamp,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: String,
    basis: String,
    source: PathBuf,
    kind: String,
    bundle_sha256: String,
    index_sha256: String,
    index_bytes: u64,
    bytes: u64,
    members: Vec<Member>,
    completed_at_ms: u64,
}

/// The directory of one record. Two copies of the same content have different
/// paths, so each keeps its own record.
fn record_directory(root: &Path, bundle_sha256: &str, source: &Path) -> PathBuf {
    root.join(DIRECTORY)
        .join(bundle_sha256)
        .join(chunks::sha(source.as_os_str().as_bytes()))
}

/// The index file of a record. Settings name a record only by digest, so the
/// worker always derives the path itself from them and the job input.
pub fn index_path(root: &Path, proof: &Proof, source: &Path) -> PathBuf {
    record_directory(root, &proof.bundle_sha256, source).join(INDEX)
}

fn members(path: &Path, kind: &str) -> Result<Vec<Member>> {
    Ok(inventory(path, kind)?
        .into_iter()
        .map(|(path, meta)| Member {
            path,
            stamp: Stamp::new(&meta),
        })
        .collect())
}

fn unchanged(a: &[Member], b: &[Member]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.path == b.path && a.stamp == b.stamp)
}

/// Check the record of `proof` against the source. It reads no payload.
pub fn check(root: &Path, proof: &Proof, source: &Path, kind: &str) -> Result<()> {
    let read = |path: &Path| -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        open_regular(path)?
            .take(chunks::CHUNK_INDEX_LIMIT + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= chunks::CHUNK_INDEX_LIMIT,
            "file too large"
        );
        Ok(bytes)
    };
    let record = (|| -> Result<Record> {
        ensure!(
            is_digest(&proof.bundle_sha256) && is_digest(&proof.index_sha256),
            "invalid proof"
        );
        let index = index_path(root, proof, source);
        let record: Record = serde_json::from_slice(&read(&index.with_file_name(RECORD))?)?;
        ensure!(
            record.schema == SCHEMA
                && record.basis == BASIS
                && record.bundle_sha256 == proof.bundle_sha256
                && record.index_sha256 == proof.index_sha256
                && record.source == source
                && record.kind == kind
                && chunks::sha(&read(&index)?) == proof.index_sha256,
            "record differs from the proof"
        );
        Ok(record)
    })();
    let Ok(record) = record else {
        bail!(
            "{}: the preparation record is missing or does not match",
            super::PROOF_INVALID
        );
    };
    ensure!(
        members(source, kind).is_ok_and(|now| unchanged(&record.members, &now)),
        "{SOURCE_CHANGED}: the source differs from its preparation record"
    );
    Ok(())
}

pub struct Options<'a> {
    /// The private state root of the worker.
    pub root: &'a Path,
    pub source: &'a Path,
    pub kind: &'a str,
    /// The digest that the source must have, when a publication pins it.
    pub expected: Option<&'a str>,
    pub threads: usize,
    pub stall: Duration,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Progress {
    pub bytes: u64,
    pub total: u64,
    pub files: u64,
    pub files_total: u64,
}

struct Shared {
    source: PathBuf,
    kind: String,
    members: Vec<Member>,
    next: AtomicUsize,
    read: AtomicU64,
    stop: AtomicBool,
}

fn hash_one(shared: &Shared, index: usize, pipelined: bool) -> Result<chunks::Witness> {
    let member = &shared.members[index];
    let path = if shared.kind == "hf" {
        shared.source.join(&member.path)
    } else {
        shared.source.clone()
    };
    let mut input = open_regular(&path)?;
    ensure!(
        Stamp::new(&input.metadata()?) == member.stamp,
        "{SOURCE_CHANGED}: a member changed before it was read"
    );
    let bytes = member.stamp.bytes;
    let (sha256, chunk_sha256) = chunks::hash_member(&mut input, bytes, pipelined, &mut |count| {
        ensure!(!shared.stop.load(Ordering::Relaxed), "preparation stopped");
        shared.read.fetch_add(count, Ordering::Relaxed);
        Ok(())
    })?;
    ensure!(
        input.read(&mut [0])? == 0 && Stamp::new(&input.metadata()?) == member.stamp,
        "{SOURCE_CHANGED}: a member changed while it was read"
    );
    Ok(chunks::Witness {
        path: member.path.clone(),
        bytes,
        sha256,
        chunk_sha256,
    })
}

/// Read the source once and publish its record. `tick` runs at least every
/// 100 ms and stops the pass with an error. A failed pass publishes nothing.
/// Reader threads that block in the kernel are left behind, so that a hung
/// source cannot hold the caller.
pub fn prepare(options: &Options, tick: &mut dyn FnMut(Progress) -> Result<()>) -> Result<Value> {
    let Options {
        root, source, kind, ..
    } = *options;
    absolute(source)?;
    ensure!(
        supports(kind),
        "preparation needs an hf or safetensors source"
    );
    let members_before = members(source, kind)?;
    let total = members_before
        .iter()
        .try_fold(0u64, |n, m| n.checked_add(m.stamp.bytes))
        .filter(|&n| n <= MAX_BYTES)
        .context("source exceeds the model limit")?;
    chunks::check_witness_size(members_before.iter().map(|m| m.stamp.bytes))?;
    let files = members_before.len();
    let threads = options.threads.max(1);
    let lanes = threads.min(files);
    let pipelined = threads / lanes >= 2;
    let shared = Arc::new(Shared {
        source: source.into(),
        kind: kind.into(),
        members: members_before,
        next: AtomicUsize::new(0),
        read: AtomicU64::new(0),
        stop: AtomicBool::new(false),
    });
    let (send, receive) = mpsc::channel();
    for _ in 0..lanes {
        let (shared, send) = (shared.clone(), send.clone());
        std::thread::Builder::new()
            .name("brewery-prepare".into())
            .spawn(move || {
                loop {
                    let index = shared.next.fetch_add(1, Ordering::Relaxed);
                    if index >= shared.members.len() {
                        break;
                    }
                    let result = hash_one(&shared, index, pipelined);
                    let failed = result.is_err();
                    if send.send((index, result)).is_err() || failed {
                        break;
                    }
                }
            })?;
    }
    drop(send);
    let mut witnesses: Vec<Option<chunks::Witness>> = (0..files).map(|_| None).collect();
    let mut done = 0;
    let mut seen = 0;
    let mut moved = Instant::now();
    let result = (|| -> Result<()> {
        while done < files {
            match receive.recv_timeout(Duration::from_millis(100)) {
                Ok((index, witness)) => {
                    witnesses[index] = Some(witness?);
                    done += 1;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => bail!("a reader stopped early"),
            }
            let bytes = shared.read.load(Ordering::Relaxed);
            if bytes != seen {
                (seen, moved) = (bytes, Instant::now());
            }
            ensure!(
                moved.elapsed() < options.stall,
                "Preparation made no progress for {} s (engine_stall_secs)",
                options.stall.as_secs()
            );
            tick(Progress {
                bytes,
                total,
                files: done as u64,
                files_total: files as u64,
            })?;
        }
        Ok(())
    })();
    shared.stop.store(true, Ordering::Relaxed);
    result?;
    ensure!(
        unchanged(&shared.members, &members(source, kind)?),
        "{SOURCE_CHANGED}: the source changed during preparation"
    );
    let witnesses: Vec<_> = witnesses.into_iter().flatten().collect();
    let entries: Vec<_> = witnesses
        .iter()
        .map(|w| Entry {
            path: w.path.clone(),
            bytes: w.bytes,
            sha256: w.sha256.clone(),
        })
        .collect();
    let digest = tree_digest(&entries);
    let bundle = chunks::bundle(kind, entries, digest)?;
    // A standalone file is known by its own digest, a directory by its tree.
    let identity = if bundle.entry == "." {
        &bundle.digest
    } else {
        &bundle.files[0].sha256
    };
    ensure!(
        options.expected.is_none_or(|pin| pin == identity),
        "SafeTensors proof does not match the registered publication digest"
    );
    let index = chunks::document(source.into(), bundle.digest.clone(), witnesses)?;
    ensure!(
        index.len() as u64 <= chunks::CHUNK_INDEX_LIMIT,
        "chunk index exceeds byte limit"
    );
    let record = Record {
        schema: SCHEMA.into(),
        basis: BASIS.into(),
        source: source.into(),
        kind: kind.into(),
        bundle_sha256: bundle.digest.clone(),
        index_sha256: chunks::sha(&index),
        index_bytes: index.len() as u64,
        bytes: total,
        members: members(source, kind)?,
        completed_at_ms: SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64,
    };
    ensure!(
        unchanged(&shared.members, &record.members),
        "{SOURCE_CHANGED}: the source changed during preparation"
    );
    publish(root, &record, &index)?;
    Ok(json!({
        "kind": super::PREPARE,
        "basis": BASIS,
        "bundle_sha256": record.bundle_sha256,
        "index_sha256": record.index_sha256,
        "index_bytes": record.index_bytes,
        "bytes": record.bytes,
        "members": record.members.len(),
        "completed_at_ms": record.completed_at_ms,
    }))
}

/// The record is written last, so a partial publication selects nothing.
fn publish(root: &Path, record: &Record, index: &[u8]) -> Result<()> {
    let store = root.join(DIRECTORY);
    let directory = record_directory(root, &record.bundle_sha256, &record.source);
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true).mode(0o700).create(&directory)?;
    ensure!(
        directory.canonicalize()? == directory,
        "unsafe preparation store"
    );
    let mut temp = tempfile::NamedTempFile::new_in(&directory)?;
    temp.write_all(index)?;
    temp.as_file().sync_all()?;
    temp.persist(directory.join(INDEX))?;
    atomic(&directory.join(RECORD), record)?;
    fs::File::open(store.join(&record.bundle_sha256))?.sync_all()?;
    fs::File::open(&store)?.sync_all()?;
    fs::File::open(root)?.sync_all()?;
    Ok(())
}
