//! Stage an import closure without exposing installation startup files.
use crate::{converter, integrity};
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
};

const RECORD_LIMIT: u64 = 16 << 20;
const CLOSURE_LIMIT: u64 = 4 << 30;

fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let meta = integrity::canonical(path)?;
    ensure!(
        meta.is_file() && meta.len() <= limit,
        "invalid runtime manifest file"
    );
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "runtime manifest exceeds its size limit"
    );
    Ok(bytes)
}

/// Stage the verified import closure and return its manifest digest, or
/// `None` if the destination cannot meet the disk floor.
pub(crate) fn stage(venv: &Path, destination: &Path, pin: &str) -> Result<Option<String>> {
    let site = venv.join("lib/python3.12/site-packages");
    ensure!(
        integrity::canonical(&site)?.is_dir(),
        "invalid runtime package root"
    );
    let config = read(&venv.join("pyvenv.cfg"), 16384)?;
    let mut manifest = BTreeMap::from([(
        "pyvenv.cfg".to_owned(),
        format!("{:x}", Sha256::digest(config)),
    )]);
    let mut records = BTreeMap::new();
    let mut record_bytes = 0usize;
    for entry in fs::read_dir(&site)? {
        let entry = entry?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("invalid package name"))?;
        if name.ends_with(".dist-info") {
            ensure!(
                name.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.+".contains(&b)),
                "invalid package metadata name"
            );
            let bytes = read(&entry.path().join("RECORD"), RECORD_LIMIT)?;
            record_bytes = record_bytes
                .checked_add(bytes.len())
                .context("runtime manifest size overflow")?;
            ensure!(
                records.len() < 512 && record_bytes <= (64 << 20),
                "runtime manifest exceeds bounds"
            );
            manifest.insert(name.clone(), format!("{:x}", Sha256::digest(&bytes)));
            records.insert(name, bytes);
        }
    }
    let manifest_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&manifest)?));
    ensure!(
        !records.is_empty() && manifest_sha256 == pin,
        "runtime manifest does not match its pin"
    );

    let mut members = BTreeMap::new();
    let mut total = 0u64;
    for (name, data) in &records {
        let record = Path::new(name).join("RECORD");
        for row in csv::ReaderBuilder::new()
            .has_headers(false)
            .from_reader(data.as_slice())
            .records()
        {
            let row = row?;
            ensure!(row.len() == 3, "invalid package RECORD row");
            let path = Path::new(&row[0]);
            if path == record && row[1].is_empty() && row[2].is_empty() {
                continue;
            }
            if matches!(path.components().next(), Some(Component::ParentDir)) {
                // Entry points and man pages are not part of the import closure.
                continue;
            }
            ensure!(
                !row[0].is_empty()
                    && row[0]
                        .split('/')
                        .all(|part| !matches!(part, "" | "." | "..")),
                "invalid package member path"
            );
            let size: u64 = row[2].parse()?;
            total = total
                .checked_add(size)
                .context("runtime closure size overflow")?;
            ensure!(
                total <= CLOSURE_LIMIT && members.len() < 100_000,
                "runtime closure exceeds bounds"
            );
            let digest = URL_SAFE_NO_PAD.decode(
                row[1]
                    .strip_prefix("sha256=")
                    .context("package member has no SHA-256")?,
            )?;
            ensure!(
                digest.len() == 32 && members.insert(path.to_owned(), (size, digest)).is_none(),
                "invalid or duplicate package member"
            );
        }
    }
    let listed = |path: &Path| {
        members.contains_key(path)
            || path.file_name().is_some_and(|n| n == "RECORD")
                && path
                    .parent()
                    .and_then(Path::to_str)
                    .is_some_and(|n| records.contains_key(n))
    };
    let mut dirs = vec![PathBuf::new()];
    let mut entries = 0usize;
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(site.join(&dir))? {
            let entry = entry?;
            entries += 1;
            ensure!(
                entries <= 200_000,
                "runtime package inventory exceeds bounds"
            );
            let rel = dir.join(entry.file_name());
            let kind = entry.file_type()?;
            if kind.is_dir() {
                if entry.file_name() != "__pycache__" {
                    dirs.push(rel);
                }
            } else {
                ensure!(kind.is_file() && listed(&rel), "unrecorded runtime file");
            }
        }
    }
    if converter::disk_preflight(destination, total)?["fits"] != true {
        return Ok(None);
    }
    let mut buffer = [0; 128 << 10];
    for (path, (size, digest)) in members {
        let source = site.join(&path);
        let meta = integrity::canonical(&source)?;
        ensure!(
            meta.is_file() && meta.len() == size,
            "package member size mismatch"
        );
        let mut source = File::open(source)?.take(size + 1);
        // Python never processes installer .pth files or installed bytecode.
        if path
            .extension()
            .is_some_and(|ext| ext == "pth" || ext == "pyc")
        {
            let mut hash = Sha256::new();
            let bytes = io::copy(&mut source, &mut hash)?;
            ensure!(
                bytes == size && hash.finalize().as_slice() == digest,
                "package member SHA-256 mismatch"
            );
        } else {
            let target = destination.join(&path);
            fs::create_dir_all(target.parent().context("package member parent")?)?;
            let mut file = File::create(target)?;
            let mut hash = Sha256::new();
            let mut bytes = 0;
            loop {
                let n = source.read(&mut buffer)?;
                if n == 0 {
                    break;
                }
                file.write_all(&buffer[..n])?;
                hash.update(&buffer[..n]);
                bytes += n as u64;
            }
            ensure!(
                bytes == size && hash.finalize().as_slice() == digest,
                "package member SHA-256 mismatch"
            );
        }
    }
    for (name, data) in records {
        let dir = destination.join(name);
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("RECORD"), data)?;
    }
    Ok(Some(manifest_sha256))
}
