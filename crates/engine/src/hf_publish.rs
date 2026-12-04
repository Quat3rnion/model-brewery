//! Stage a pinned artifact, commit to a fixed Hub origin, then check that commit.
use crate::{
    hf_download::{auth, inventory, metadata_client, page, ModelInfo},
    progress::Progress,
    Job,
};
use anyhow::{ensure, Context, Result};
use brewery_worker::{
    available,
    hf_download::{
        is_commit, safe_tree_path, split_gguf, FileIdentity, PublishConfig, PublishSpec, Spec,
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
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Read,
    os::unix::fs::MetadataExt,
    path::Path,
    process::{Command, Stdio},
};

struct LocalFile {
    entry: Entry,
    git_oid: String,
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

fn copy_or_link(from: &Path, to: &Path, expected: u64, reserve: u64) -> Result<()> {
    match fs::hard_link(from, to) {
        Ok(()) => Ok(()),
        Err(error) if error.raw_os_error() == Some(libc::EXDEV) => {
            let mut input = open_regular_linked(from)?;
            ensure!(
                available(to.parent().context("invalid publication stage")?)?
                    .saturating_sub(reserve)
                    >= expected,
                "insufficient disk space to copy a publication file"
            );
            let mut output = OpenOptions::new().create_new(true).write(true).open(to)?;
            ensure!(
                std::io::copy(&mut (&mut input).take(expected), &mut output)? == expected
                    && input.read(&mut [0])? == 0,
                "source size changed while copying"
            );
            Ok(())
        }
        Err(error) => Err(error.into()),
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
        spec.repo_id, spec.source_sha256, spec.provenance.as_ref().unwrap_or(&Value::Null),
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
) -> Result<()> {
    let exe = cfg
        .gguf_split
        .as_ref()
        .context("configure llama-gguf-split for GGUF files above 48 GB")?;
    let dir = output.parent().context("invalid GGUF split stage")?;
    ensure!(
        available(dir)?.saturating_sub(reserve) >= size.saturating_add(8 << 20),
        "not enough disk space to split GGUF"
    );
    let status = Command::new(exe)
        .env_clear()
        .args(["--split", "--split-max-size", "45G"])
        .arg(original)
        .arg(output)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    ensure!(status.success(), "llama-gguf-split failed");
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
    Ok(())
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
    let threshold = cfg.fixture_split_bytes.unwrap_or(SPLIT_THRESHOLD);
    let home = tempfile::tempdir_in(cwd)?;
    let stage = home.path().join("upload");
    fs::create_dir(&stage)?;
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
    let mut phase = pg.start("hf_publish_stage", "files", Some(names.len() as u64));
    let mut source = Vec::with_capacity(names.len());
    let mut total = 0u64;
    for name in &names {
        let size = open_regular_linked(&root.join(name))?.metadata()?.len();
        total = total
            .checked_add(size)
            .context("publication size overflow")?;
        ensure!(
            total <= cfg.max_bytes,
            "publication exceeds worker size limit"
        );
        let file = identity(root, name)?.entry;
        ensure!(file.bytes == size, "publication file size changed");
        source.push(file);
        phase.advance(1);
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
    let was_split = source.len() == 1 && input.kind == "gguf" && source[0].bytes > threshold;
    if was_split {
        split(
            &cfg,
            &input.path,
            &stage.join(input.path.file_stem().context("invalid GGUF name")?),
            source[0].bytes,
            reserve,
        )?;
        ensure!(
            identity(root, &source[0].path)?.entry == source[0],
            "GGUF source changed during split"
        );
    } else {
        for file in &source {
            if file.path == "README.md" {
                continue;
            }
            ensure!(
                file.bytes <= FILE_LIMIT && (input.kind != "gguf" || file.bytes <= threshold),
                "publication file is too large; reshard SafeTensors or split the original GGUF"
            );
            let dest = stage.join(&file.path);
            fs::create_dir_all(dest.parent().context("invalid destination")?)?;
            copy_or_link(&root.join(&file.path), &dest, file.bytes, reserve)?;
        }
    }
    fs::write(stage.join("README.md"), card(&spec, &input.kind))?;
    let mut expected = BTreeMap::new();
    let mut published_bytes = 0u64;
    for name in tree(&stage, false)? {
        let file = identity(&stage, &name)?;
        published_bytes = published_bytes
            .checked_add(file.entry.bytes)
            .context("publication size overflow")?;
        ensure!(
            file.entry.bytes <= FILE_LIMIT && published_bytes <= cfg.max_bytes,
            "staged publication exceeds worker or Hub limits"
        );
        expected.insert(name, file);
    }
    if !was_split {
        ensure!(
            source
                .iter()
                .filter(|file| file.path != "README.md")
                .all(|file| {
                    expected
                        .get(&file.path)
                        .is_some_and(|staged| staged.entry == *file)
                }),
            "staged publication differs from the pinned source"
        );
    }
    phase.finish();
    let endpoint = cfg.endpoint();
    let token = auth::read_token(&cfg.token_file)?
        .context("configure the worker Hugging Face token in Settings")?;
    let client = metadata_client();
    let upload = pg.start("hf_publish_upload", "items", None);
    let (info, _): (ModelInfo, _) = page(
        &client,
        &format!("{endpoint}/api/models/{}/revision/main", spec.repo_id),
        Some(&token),
    )?;
    ensure!(
        info.id.eq_ignore_ascii_case(&spec.repo_id) && is_commit(&info.sha),
        "invalid destination repository"
    );
    let mut command = Command::new(&cfg.python);
    command
        .env_clear()
        .env("HOME", home.path())
        .env("HF_HOME", home.path())
        .env("HF_XET_CACHE", home.path().join("xet"))
        .env("HF_XET_LOG_DEST", "")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        .env("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
        .env("TMPDIR", home.path())
        .current_dir(&stage)
        .args(["-I", "-B", "-c", include_str!("hf_publish_client.py")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if cfg.fixture_port.is_some() {
        command.env("HF_HUB_DISABLE_XET", "1");
    }
    let mut child = command
        .spawn()
        .context("cannot start configured Hub upload client")?;
    let request = json!({"repo":spec.repo_id,"endpoint":endpoint,"parent":info.sha,
        "token":token, "files":expected.keys().collect::<Vec<_>>()});
    let sent = serde_json::to_writer(child.stdin.take().expect("piped client input"), &request);
    // A bounded fixed commit line is the only accepted client output.
    let mut buf = Vec::new();
    let received = child
        .stdout
        .take()
        .expect("piped client output")
        .take(128)
        .read_to_end(&mut buf);
    let status = child.wait()?;
    ensure!(
        sent.is_ok() && received.is_ok() && status.success(),
        "Hub upload did not confirm a commit; inspect the destination before retrying"
    );
    let commit = std::str::from_utf8(&buf)
        .unwrap_or("")
        .trim_end_matches('\n');
    ensure!(
        is_commit(commit),
        "Hub upload client did not confirm an immutable commit"
    );
    upload.finish();
    let mut verify = pg.start("hf_publish_verify", "files", Some(expected.len() as u64));
    let remote = inventory(
        endpoint,
        &Spec {
            repo_id: spec.repo_id.clone(),
            revision: commit.into(),
            filename: None,
        },
        Some(&token),
        true,
        None,
    )?;
    let mut files = Vec::with_capacity(expected.len());
    for (name, file) in expected {
        let remote = remote
            .files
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
        files.push(FileIdentity::new(
            file.entry,
            remote.blob.clone(),
            remote.lfs.clone(),
        ));
        verify.advance(1);
    }
    verify.finish();
    Ok(
        json!({"kind":PUBLISH, "repo_id":spec.repo_id, "commit":commit, "verified":true,
        "model_id":input.id, "source_sha256":spec.source_sha256,"files":files,
        "runtime_check":spec.runtime_check,"override_reason":spec.override_reason,
        "provenance":spec.provenance, "operator":spec.operator, "release_qualified":false}),
    )
}
