//! Stage a pinned artifact, commit to a fixed Hub origin, then check that commit.
use crate::{
    gguf_conversion::Tool,
    hf_download::{committed_paths, metadata_client, page},
    progress::Progress,
    supervise, Job,
};
use anyhow::{ensure, Context, Result};
use brewery_worker::{
    available, decode_limited,
    hf_download::{
        is_commit, safe_tree_path, split_gguf, FileIdentity, PublishConfig, PublishSpec,
        FILE_LIMIT, MAX_FILES, PUBLISH, SPLIT_THRESHOLD,
    },
    tree_digest,
    weight_source::open_regular_linked,
    Entry,
};
use serde_json::{json, Value};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::Read,
    os::{fd::AsRawFd, unix::fs::MetadataExt},
    path::Path,
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientUploadProgress {
    bytes_uploaded: u64,
    files_completed: u64,
    current_file: Option<String>,
}

struct UploadSample {
    bytes: u64,
    files_completed: u64,
    current_file: Option<String>,
}

fn read_upload_progress(
    path: &Path,
    total_bytes: u64,
    total_files: u64,
    known_files: &BTreeSet<&str>,
) -> Option<UploadSample> {
    let file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > 4096 {
        return None;
    }
    let raw: ClientUploadProgress = decode_limited(file, 4096).ok()?;
    let current_file = raw
        .current_file
        .filter(|name| known_files.contains(name.as_str()));
    Some(UploadSample {
        bytes: raw.bytes_uploaded.min(total_bytes),
        files_completed: raw.files_completed.min(total_files),
        current_file,
    })
}

struct LocalFile {
    entry: Entry,
    git_oid: String,
}

#[derive(serde::Deserialize)]
struct Destination {
    id: String,
    sha: String,
}

fn identity(root: &Path, name: &str) -> Result<LocalFile> {
    let mut file = open_regular_linked(&root.join(name))?;
    let before = file.metadata()?;
    let mut git = Sha1::new();
    git.update(format!("blob {}\0", before.len()));
    let mut sha = Sha256::new();
    let mut bytes = 0;
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let len = file.read(&mut buf)?;
        if len == 0 {
            break;
        }
        bytes += len as u64;
        ensure!(
            bytes <= before.len(),
            "publication source grew while being read"
        );
        sha.update(&buf[..len]);
        git.update(&buf[..len]);
    }
    let after = file.metadata()?;
    ensure!(
        bytes == before.len()
            && before.mtime() == after.mtime()
            && before.mtime_nsec() == after.mtime_nsec(),
        "publication source changed while being read"
    );
    Ok(LocalFile {
        entry: Entry {
            path: name.into(),
            bytes,
            sha256: format!("{:x}", sha.finalize()),
        },
        git_oid: format!("{:x}", git.finalize()),
    })
}

fn tree(root: &Path, source: bool) -> Result<Vec<String>> {
    let mut todo = vec![root.to_path_buf()];
    let mut files = Vec::new();
    let mut count = 0;
    while let Some(dir) = todo.pop() {
        ensure!(
            dir.canonicalize()? == dir,
            "publication path follows a link"
        );
        for item in fs::read_dir(dir)? {
            let item = item?;
            let path = item.path();
            let name = path
                .strip_prefix(root)?
                .to_str()
                .context("invalid publication file name")?;
            let ty = item.file_type()?;
            if source && ty.is_dir() && matches!(name, ".cache" | "__pycache__") {
                continue;
            }
            count += 1;
            ensure!(
                safe_tree_path(name) && count <= MAX_FILES,
                "invalid publication tree"
            );
            if ty.is_dir() {
                todo.push(path);
            } else {
                ensure!(
                    ty.is_file(),
                    "publication tree contains a link or special file"
                );
                files.push(name.to_owned());
            }
        }
    }
    files.sort_unstable();
    Ok(files)
}

fn gguf_names(path: &Path) -> Result<Vec<String>> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .context("invalid GGUF path")?;
    ensure!(
        safe_tree_path(name) && name.ends_with(".gguf"),
        "invalid GGUF name"
    );
    let Some((stem, n, count)) = split_gguf(name) else {
        return Ok(vec![name.into()]);
    };
    ensure!(n == 1, "use the first GGUF part as the Library input");
    Ok((1..=count)
        .map(|i| format!("{stem}-{i:05}-of-{count:05}.gguf"))
        .collect())
}

fn private_copy(mut input: File, to: &Path, expected: u64, reserve: u64) -> Result<()> {
    let mut output = OpenOptions::new().create_new(true).write(true).open(to)?;
    // Linux FICLONE: an independent copy-on-write inode, never a hard link.
    if unsafe { libc::ioctl(output.as_raw_fd(), libc::FICLONE, input.as_raw_fd()) } != 0 {
        ensure!(
            available(to.parent().context("invalid publication stage")?)?.saturating_sub(reserve)
                >= expected,
            "insufficient disk space to copy a publication file"
        );
        ensure!(
            std::io::copy(&mut (&mut input).take(expected), &mut output)? == expected
                && input.read(&mut [0])? == 0,
            "source size changed while copying"
        );
    }
    ensure!(
        output.metadata()?.len() == expected,
        "source size changed while staging"
    );
    Ok(())
}

fn check_gguf_set(root: &Path, names: &[String]) -> Result<BTreeSet<String>> {
    let mut tensors = BTreeSet::new();
    let mut total = None;
    for (i, name) in names.iter().enumerate() {
        let shard = crate::gguf::shard(open_regular_linked(&root.join(name))?)?;
        if names.len() == 1 {
            ensure!(
                split_gguf(name).is_none()
                    && shard.count.unwrap_or(1) <= 1
                    && shard.index.unwrap_or(0) == 0,
                "GGUF split metadata indicates a missing or misnamed shard"
            );
        } else {
            ensure!(
                shard.count == Some(names.len() as u64) && shard.index == Some(i as u64),
                "GGUF split metadata disagrees with staged shards"
            );
            let reported = shard
                .total_tensors
                .context("missing GGUF split tensor count")?;
            ensure!(
                *total.get_or_insert(reported) == reported,
                "GGUF split tensor counts disagree"
            );
        }
        for name in shard.tensors {
            ensure!(
                tensors.len() < crate::gguf::MAX_TENSORS && tensors.insert(name),
                "duplicate GGUF tensor across split shards or too many tensors"
            );
        }
    }
    ensure!(
        total.is_none_or(|total| total == tensors.len() as u64),
        "GGUF split tensor inventory is incomplete"
    );
    Ok(tensors)
}

fn content(root: &Path, names: &[String]) -> Result<crate::gguf::Content> {
    let mut content = crate::gguf::Content::default();
    for name in names {
        content.add(open_regular_linked(&root.join(name))?)?;
    }
    Ok(content)
}

fn destination(
    client: &ureq::Agent,
    endpoint: &str,
    repo: &str,
    token: &str,
) -> Result<Destination> {
    let (info, _): (Destination, _) = page(
        client,
        &format!("{endpoint}/api/models/{repo}/revision/main?expand=sha"),
        Some(token),
    )
    .context("cannot access the destination repository with the configured token")?;
    ensure!(
        info.id.eq_ignore_ascii_case(repo) && is_commit(&info.sha),
        "invalid destination repository"
    );
    Ok(info)
}

/// The configured Python must import the upload client before anything is staged.
fn probe_client(cfg: &PublishConfig, home: &Path) -> Result<()> {
    let modules = if cfg.fixture_port.is_some() {
        "import huggingface_hub, huggingface_hub.errors"
    } else {
        "import huggingface_hub, huggingface_hub.errors, hf_xet"
    };
    let mut command = Command::new(&cfg.python);
    command
        .env_clear()
        .env("HOME", home)
        .current_dir(home)
        .args(["-I", "-B", "-c", modules]);
    let done = supervise::capture(
        &mut command,
        None,
        home,
        supervise::Limits::new(supervise::HOUR / 4),
    )
    .context("cannot start configured Hub upload client")?;
    ensure!(
        done.status.success(),
        "{}",
        client_failure(Some(IMPORT_FAILED))
    );
    Ok(())
}

// The closed exit codes of hf_publish_client.py.
const IMPORT_FAILED: i32 = 3;

fn client_failure(code: Option<i32>) -> &'static str {
    match code {
        Some(IMPORT_FAILED) => "the configured Python cannot import huggingface_hub and hf_xet",
        Some(4) => "the Hub refused the upload; check the token and its write access",
        Some(5) => "the destination branch changed during the upload; submit the job again",
        _ => "Hub upload did not confirm a commit; inspect the destination before retrying",
    }
}

fn card(spec: &PublishSpec, kind: &str) -> String {
    let library = if kind == "gguf" {
        "gguf"
    } else {
        "transformers"
    };
    let mut card = format!(
        "---\nlibrary_name: {library}\n---\n\n# {}\n\nPublished with Model Brewery. This artifact is not release-qualified.\n\
         \nSource SHA-256: `{}`\n\n## Provenance\n\n```json\n{}\n```\n",
        spec.repo_id,
        spec.source_sha256,
        spec.provenance.as_ref().unwrap_or(&Value::Null),
    );
    if let Some(check) = &spec.runtime_check {
        card.push_str(&format!(
            "\n## Passing runtime check\n\n```json\n{check}\n```\n"
        ));
    }
    if let Some(reason) = &spec.override_reason {
        // Quote the reason as JSON data rather than model-card markup.
        card.push_str(&format!(
            "\n## Quality check override\n\n```json\n{}\n```\n",
            json!({"operator":spec.operator,"reason":reason})
        ));
    }
    card
}

fn split(
    cfg: &PublishConfig,
    original: &Path,
    output: &Path,
    size: u64,
    reserve: u64,
) -> Result<Vec<String>> {
    let dir = output.parent().context("invalid GGUF split stage")?;
    let exe = cfg
        .gguf_split
        .as_ref()
        .context("configure llama-gguf-split for GGUF files above 48 GB")?;
    let expected = cfg
        .gguf_split_sha256
        .as_deref()
        .context("configure gguf_split_sha256 to pin llama-gguf-split")?;
    // The stage directory is inside the private publication directory.
    let tool = Tool::stage_digest(
        dir.parent().context("invalid publication stage")?,
        Tool::from_path(exe.clone())?,
        expected,
        "gguf-split",
        "GGUF splitter",
    )?;
    ensure!(
        available(dir)?.saturating_sub(reserve) >= size.saturating_add(8 << 20),
        "not enough disk space to split GGUF"
    );
    let mut command = Command::new(tool.path());
    command
        .env_clear()
        .args(["--split", "--split-max-size", "45G"])
        .arg(original)
        .arg(output);
    let done = supervise::capture(
        &mut command,
        None,
        dir.parent().context("invalid publication stage")?,
        supervise::Limits::new(24 * supervise::HOUR),
    )?;
    ensure!(
        done.status.success(),
        "llama-gguf-split failed: {}",
        done.tail(4)
    );
    let names = tree(dir, false)?;
    let prefix = output
        .file_name()
        .and_then(|s| s.to_str())
        .context("invalid GGUF split output")?;
    ensure!(
        names.len() >= 2
            && names
                .iter()
                .enumerate()
                .all(|(i, name)| { split_gguf(name) == Some((prefix, i + 1, names.len())) }),
        "llama-gguf-split did not produce a complete set"
    );
    Ok(names)
}

pub(crate) fn run(job: &Job, cwd: &Path, pg: &Progress) -> Result<Value> {
    let [input] = job.inputs.as_slice() else {
        anyhow::bail!("publication needs one artifact")
    };
    ensure!(job.prompt.is_none(), "publication does not accept a prompt");
    let spec = PublishSpec::parse(&job.options)?;
    let policy =
        std::env::var_os("BREWERY_HF_PUBLISH_CONFIG").context("publication is not configured")?;
    let (cfg, reserve): (PublishConfig, u64) = brewery_worker::load(Path::new(&policy))?;
    cfg.validate()?;
    // A remote settings RPC can outlive the controller's deadline. Do not
    // let it change the slot once this engine starts staging the artifact.
    let slot = brewery_worker::private_file::PrivateFile::open(&cfg.token_file)
        .context("Hugging Face credential storage unavailable")?;
    slot.pin_for_publication()
        .context("Hugging Face credential slot is busy")?;
    let threshold = cfg.fixture_split_bytes.unwrap_or(SPLIT_THRESHOLD);
    let home = tempfile::tempdir_in(cwd)?;
    // The cheap checks come first: hashing a large tree takes hours.
    let endpoint = cfg.endpoint();
    ensure!(
        unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } == 0,
        "cannot protect Hub credential process"
    );
    let token = slot
        .read(256)
        .context("Hugging Face credential storage unavailable")?
        .filter(|token| brewery_worker::hf_download::valid_token(token))
        .context("configure the worker Hugging Face token in Settings")?;
    probe_client(&cfg, home.path())?;
    let client = metadata_client();
    destination(&client, &endpoint, &spec.repo_id, &token)?;
    let stage = home.path().join("upload");
    let pinned = home.path().join("pinned");
    fs::create_dir(&pinned)?;
    let (root, names) = match input.kind.as_str() {
        "hf" => (input.path.as_path(), tree(&input.path, true)?),
        "safetensors" => {
            let name = input
                .path
                .file_name()
                .and_then(|s| s.to_str())
                .context("invalid SafeTensors file")?;
            ensure!(
                safe_tree_path(name) && name.ends_with(".safetensors"),
                "invalid SafeTensors name"
            );
            (
                input.path.parent().context("invalid file path")?,
                vec![name.into()],
            )
        }
        "gguf" => (
            input.path.parent().context("invalid GGUF path")?,
            gguf_names(&input.path)?,
        ),
        _ => anyhow::bail!("publish accepts only SafeTensors and GGUF artifacts"),
    };
    ensure!(
        names
            .iter()
            .any(|name| name.ends_with(if input.kind == "gguf" {
                ".gguf"
            } else {
                ".safetensors"
            })),
        "no weight files to publish"
    );
    let stage_total = names
        .iter()
        .try_fold(0u64, |sum, name| {
            let meta = fs::symlink_metadata(root.join(name)).ok()?;
            meta.is_file().then(|| sum.checked_add(meta.len()))?
        })
        .filter(|&bytes| bytes > 0);
    let mut phase = pg.start_for(
        "hf_publish_stage",
        "bytes",
        stage_total,
        Some(names.len() as u64),
        None,
    );
    let mut source = Vec::with_capacity(names.len());
    let mut expected = BTreeMap::new();
    let mut total = 0u64;
    for name in &names {
        phase.file(Path::new(name));
        let input_file = open_regular_linked(&root.join(name))?;
        let size = input_file.metadata()?.len();
        total = total
            .checked_add(size)
            .context("publication size overflow")?;
        ensure!(
            total <= cfg.max_bytes,
            "publication exceeds worker size limit"
        );
        let dest = pinned.join(name);
        fs::create_dir_all(dest.parent().context("invalid destination")?)?;
        private_copy(input_file, &dest, size, reserve)?;
        let file = identity(&pinned, name)?;
        source.push(file.entry.clone());
        expected.insert(name.clone(), file);
        phase.advance(size);
        phase.file_done();
    }
    let source_sha256 = if input.kind == "hf" || source.len() > 1 {
        tree_digest(&source)
    } else {
        source[0].sha256.clone()
    };
    ensure!(
        source_sha256 == spec.source_sha256,
        "source SHA-256 does not match publication pin"
    );
    let original_tensors = (input.kind == "gguf")
        .then(|| check_gguf_set(&pinned, &names))
        .transpose()?;
    let was_split = source.len() == 1 && input.kind == "gguf" && source[0].bytes > threshold;
    if was_split {
        fs::create_dir(&stage)?;
        let names = split(
            &cfg,
            &pinned.join(&source[0].path),
            &stage.join(input.path.file_stem().context("invalid GGUF name")?),
            source[0].bytes,
            reserve,
        )?;
        ensure!(
            Some(check_gguf_set(&stage, &names)?) == original_tensors,
            "GGUF split tensor inventory differs from the original"
        );
        // Names alone do not prove that the splitter kept the pinned source.
        let before = content(&pinned, std::slice::from_ref(&source[0].path))?;
        let after = content(&stage, &names)?;
        ensure!(
            before.tensors == after.tensors,
            "GGUF split tensor type, shape or payload differs from the original"
        );
        ensure!(
            before.metadata == after.metadata,
            "GGUF split metadata differs from the original"
        );
        fs::remove_dir_all(&pinned)?;
        expected.clear();
        for name in names {
            expected.insert(name.clone(), identity(&stage, &name)?);
        }
    } else {
        for file in &source {
            if file.path == "README.md" {
                continue;
            }
            ensure!(
                file.bytes <= FILE_LIMIT && (input.kind != "gguf" || file.bytes <= threshold),
                "publication file is too large; reshard SafeTensors or split the original GGUF"
            );
        }
        fs::rename(&pinned, &stage)?;
    }
    fs::write(stage.join("README.md"), card(&spec, &input.kind))?;
    expected.insert("README.md".into(), identity(&stage, "README.md")?);
    ensure!(expected.len() <= MAX_FILES, "too many files in publication");
    let mut published_bytes = 0u64;
    for file in expected.values() {
        published_bytes = published_bytes
            .checked_add(file.entry.bytes)
            .context("publication size overflow")?;
        ensure!(
            file.entry.bytes <= FILE_LIMIT && published_bytes <= cfg.max_bytes,
            "staged publication exceeds worker or Hub limits"
        );
    }
    phase.finish();
    let total_files = expected.len() as u64;
    let mut upload = pg.start_for(
        "hf_publish_upload",
        "bytes",
        Some(published_bytes),
        Some(total_files),
        None,
    );
    // Again after staging: the branch head is the parent of the commit.
    let info = destination(&client, &endpoint, &spec.repo_id, &token)?;
    let progress_file = home.path().join("upload-progress.json");
    let mut command = Command::new(&cfg.python);
    command
        .env_clear()
        .env("HOME", home.path())
        .env("HF_HOME", home.path())
        .env("HF_XET_CACHE", home.path().join("xet"))
        .env("HF_XET_LOG_DEST", "")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "0")
        .env("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
        .env("TMPDIR", home.path())
        .current_dir(&stage)
        .args(["-I", "-B", "-c", include_str!("hf_publish_client.py")]);
    if cfg.fixture_port.is_some() {
        command.env("HF_HUB_DISABLE_XET", "1");
    }
    let file_sizes: BTreeMap<&str, u64> = expected
        .iter()
        .map(|(name, file)| (name.as_str(), file.entry.bytes))
        .collect();
    let request = json!({
        "repo": spec.repo_id,
        "endpoint": endpoint,
        "parent": info.sha,
        "token": token,
        "files": expected.keys().collect::<Vec<_>>(),
        "file_sizes": file_sizes,
        "progress_file": progress_file,
    });
    // A bounded fixed commit line is the only accepted client output. Its
    // messages can name the token, so they are discarded.
    let known_files: BTreeSet<&str> = expected.keys().map(String::as_str).collect();
    let stop = AtomicBool::new(false);
    let done = thread::scope(|scope| {
        let poller = scope.spawn(|| {
            let mut last_bytes = 0u64;
            let mut last_files = 0u64;
            let mut last_file: Option<String> = None;
            while !stop.load(Ordering::Relaxed) {
                if let Some(sample) =
                    read_upload_progress(&progress_file, published_bytes, total_files, &known_files)
                {
                    if sample.bytes != last_bytes
                        || sample.files_completed != last_files
                        || sample.current_file != last_file
                    {
                        upload.update_progress(
                            sample.bytes,
                            Some(sample.files_completed),
                            sample.current_file.as_deref().map(Path::new),
                        );
                        last_bytes = sample.bytes;
                        last_files = sample.files_completed;
                        last_file = sample.current_file;
                    }
                }
                thread::sleep(Duration::from_millis(200));
            }
        });
        let result = supervise::capture(
            &mut command,
            Some(serde_json::to_vec(&request)?),
            home.path(),
            supervise::Limits {
                log: 4096,
                stderr: supervise::Stderr::Discard,
                ..supervise::Limits::new(7 * 24 * supervise::HOUR)
            },
        );
        stop.store(true, Ordering::Relaxed);
        let _ = poller.join();
        result
    });
    let done = done
        .context("Hub upload did not confirm a commit; inspect the destination before retrying")?;
    ensure!(
        done.status.success(),
        "{}",
        client_failure(done.status.code())
    );
    let buf = done.stdout;
    let commit = std::str::from_utf8(&buf)
        .unwrap_or("")
        .trim_end_matches('\n');
    ensure!(
        is_commit(commit),
        "Hub upload client did not confirm an immutable commit"
    );
    upload.update_progress(published_bytes, Some(total_files), None);
    upload.finish();
    let mut verify = pg.start_for(
        "hf_publish_verify",
        "bytes",
        Some(published_bytes),
        Some(total_files),
        None,
    );
    let paths = expected.keys().map(String::as_str).collect::<Vec<_>>();
    // The commit exists. One failed read-only request must not report failure.
    let mut wait = Duration::from_secs(1);
    let remote = loop {
        match committed_paths(&client, &endpoint, &spec.repo_id, commit, &token, &paths) {
            Ok(remote) => break remote,
            Err(error) if wait > Duration::from_secs(4) => return Err(error),
            Err(_) => thread::sleep(wait),
        }
        wait *= 2;
    };
    let mut files = Vec::with_capacity(expected.len());
    for (name, file) in expected {
        verify.file(Path::new(&name));
        let remote = remote
            .get(&name)
            .context("published commit is missing a staged file")?;
        let weights = name.ends_with(".gguf") || name.ends_with(".safetensors");
        ensure!(
            remote.bytes == file.entry.bytes
                && match &remote.lfs {
                    Some(sha) => sha == &file.entry.sha256,
                    None => !weights && remote.blob == file.git_oid,
                },
            "published commit does not match staged bytes or lacks a weight LFS SHA-256"
        );
        let entry_bytes = file.entry.bytes;
        files.push(FileIdentity::new(
            file.entry,
            remote.blob.clone(),
            remote.lfs.clone(),
        ));
        verify.advance(entry_bytes);
        verify.file_done();
    }
    verify.finish();
    Ok(
        json!({"kind":PUBLISH, "repo_id":spec.repo_id, "commit":commit, "verified":true,
        "model_id":input.id, "source_sha256":spec.source_sha256,"files":files,
        "runtime_check":spec.runtime_check,"override_reason":spec.override_reason,
        "provenance":spec.provenance, "operator":spec.operator, "release_qualified":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_upload_progress_clamps_bounds_and_filters_unknown_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("upload-progress.json");
        let known: BTreeSet<&str> = ["weights.gguf", "README.md"].into_iter().collect();

        fs::write(
            &path,
            json!({
                "bytes_uploaded": 9999,
                "files_completed": 5,
                "current_file": "weights.gguf"
            })
            .to_string(),
        )
        .unwrap();
        let sample = read_upload_progress(&path, 2048, 2, &known).unwrap();
        assert_eq!(sample.bytes, 2048);
        assert_eq!(sample.files_completed, 2);
        assert_eq!(sample.current_file.as_deref(), Some("weights.gguf"));

        fs::write(
            &path,
            json!({
                "bytes_uploaded": 512,
                "files_completed": 1,
                "current_file": "hf_secret_token_should_not_pass"
            })
            .to_string(),
        )
        .unwrap();
        let sample = read_upload_progress(&path, 2048, 2, &known).unwrap();
        assert_eq!(sample.bytes, 512);
        assert_eq!(sample.files_completed, 1);
        assert_eq!(sample.current_file, None);
    }

    #[test]
    fn tracked_tqdm_reports_incremental_bytes_when_disabled_and_patches_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let progress_path = dir.path().join("upload-progress.json");
        let client_path = dir.path().join("client.py");
        fs::write(&client_path, include_str!("hf_publish_client.py")).unwrap();

        let harness = r#"
import json, pathlib, sys, types
from types import SimpleNamespace as NS

class DisabledShortCircuitTqdm:
    def __init__(self, *args, **kwargs):
        self.disable = bool(kwargs.get("disable", False))
        self.total = kwargs.get("total")
        self.n = kwargs.get("initial", 0)
    def update(self, n=1):
        if self.disable:
            return
        self.n += n
    def reset(self, total=None):
        self.n = 0
        if total is not None:
            self.total = total
    def close(self):
        pass

hub = types.ModuleType("huggingface_hub")
utils = types.ModuleType("huggingface_hub.utils")
tqdm_mod = types.ModuleType("huggingface_hub.utils.tqdm")
lfs_mod = types.ModuleType("huggingface_hub.utils._lfs")
errors = types.ModuleType("huggingface_hub.errors")

tqdm_mod.tqdm = DisabledShortCircuitTqdm
utils.tqdm = tqdm_mod
# Simulate an aliased import like `from .utils.tqdm import tqdm as hf_tqdm`
lfs_mod.hf_tqdm = DisabledShortCircuitTqdm

class Status(Exception):
    def __init__(self, code):
        self.response = NS(status_code=code)

errors.HfHubHTTPError = Status
hub.CommitOperationAdd = lambda **kwargs: NS(**kwargs)

progress_file = pathlib.Path(sys.argv[2])

class API:
    def __init__(self, endpoint, token):
        self.endpoint, self.token = endpoint, token
    def create_commit(self, **kwargs):
        # Verify the aliased reference was patched to _TrackedTqdm
        assert lfs_mod.hf_tqdm is not DisabledShortCircuitTqdm, "aliased hf_tqdm not patched"
        bar1 = lfs_mod.hf_tqdm(total=1000, unit="B", desc="weights.gguf")
        assert bar1.disable is True
        bar1.update(300)
        mid = json.loads(progress_file.read_text())
        assert mid["bytes_uploaded"] == 300, mid
        assert mid["files_completed"] == 0, mid
        assert mid["current_file"] == "weights.gguf", mid
        # Closing before reaching total must NOT mark the file complete
        bar1.close()
        early_close = json.loads(progress_file.read_text())
        assert early_close["files_completed"] == 0, early_close
        # Complete the second file and verify completion count increments
        bar2 = lfs_mod.hf_tqdm(total=200, unit="B", desc="README.md")
        bar2.update(200)
        bar2.close()
        done2 = json.loads(progress_file.read_text())
        assert done2["bytes_uploaded"] == 500, done2
        assert done2["files_completed"] == 1, done2
        assert done2["current_file"] == "README.md", done2
        return NS(oid="a" * 40)

hub.HfApi = API
sys.modules["huggingface_hub"] = hub
sys.modules["huggingface_hub.utils"] = utils
sys.modules["huggingface_hub.utils.tqdm"] = tqdm_mod
sys.modules["huggingface_hub.utils._lfs"] = lfs_mod
sys.modules["huggingface_hub.errors"] = errors

code = pathlib.Path(sys.argv[1]).read_text()
exec(compile(code, sys.argv[1], "exec"), {"__name__": "__main__"})
"#;

        let req = json!({
            "repo": "org/demo",
            "endpoint": "http://127.0.0.1:1",
            "parent": "1".repeat(40),
            "token": "synthetic-token",
            "files": ["weights.gguf", "README.md"],
            "file_sizes": {"weights.gguf": 1000, "README.md": 200},
            "progress_file": progress_path,
        });
        let mut child = Command::new("python3")
            .args(["-I", "-B", "-c", harness])
            .arg(&client_path)
            .arg(&progress_path)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        use std::io::Write;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(req.to_string().as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "python harness failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "a".repeat(40));
        let final_snap: Value =
            serde_json::from_str(&fs::read_to_string(&progress_path).unwrap()).unwrap();
        assert_eq!(final_snap["bytes_uploaded"], 1200);
        assert_eq!(final_snap["files_completed"], 2);
    }
}
