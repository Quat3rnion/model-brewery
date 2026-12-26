use crate::{file_digest, progress::Progress, Job};
use anyhow::{ensure, Context, Result};
use brewery_worker::{behavior_direction as direction, qwen4_direction as qwen, scratch_eval};
use serde_json::{json, Value};
use std::{
    env, fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const SCRIPT: &str = include_str!("qwen4_direction.py");

/// The pinned CPU runtime, checked before and after each use.
pub(crate) struct Python {
    python: PathBuf,
    files: Vec<(PathBuf, crate::integrity::Stamp)>,
    pub(crate) python_sha256: String,
}

impl Python {
    pub(crate) fn verified() -> Result<Self> {
        Self::verified_at(PathBuf::from(
            env::var_os(qwen::RUNTIME_ENV).context("Qwen4 direction runtime is not configured")?,
        ))
    }

    fn verified_at(runtime: PathBuf) -> Result<Self> {
        ensure!(runtime.is_absolute(), "Qwen4 runtime must be absolute");
        let (lock, stamp) = file_digest(&runtime.join("uv.lock"), "uv.lock".into())?;
        ensure!(
            lock.sha256 == qwen::RUNTIME_SHA256,
            "Qwen4 runtime lock SHA-256 mismatch"
        );
        let archive = runtime.join(qwen::TRANSFORMERS_ARCHIVE);
        let (package, archive_stamp) = file_digest(&archive, "transformers archive".into())?;
        ensure!(
            package.sha256 == qwen::TRANSFORMERS_ARCHIVE_SHA256,
            "Qwen4 Transformers archive SHA-256 mismatch"
        );
        let python = runtime.join(".venv/bin/python");
        let binary = python
            .canonicalize()
            .context("Qwen4 Python is not installed")?;
        let (executable, python_stamp) = file_digest(&binary, "python".into())?;
        Ok(Self {
            python,
            files: vec![
                (runtime.join("uv.lock"), stamp),
                (archive, archive_stamp),
                (binary, python_stamp),
            ],
            python_sha256: executable.sha256,
        })
    }

    /// Python without network access, GPU or the environment of the caller.
    /// The caller adds the arguments of the script.
    pub(crate) fn command(&self, work: &Path, script: &Path) -> Result<Command> {
        let threads = crate::child_threads(None)?;
        let mut command = Command::new("/usr/bin/unshare");
        command
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", work)
            .env("HF_HOME", work.join("hf"))
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("TMPDIR", work)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "")
            .env("ROCR_VISIBLE_DEVICES", "")
            .env("TOKENIZERS_PARALLELISM", "false")
            .args(["-Urn", "--"])
            .arg(&self.python)
            .args(["-I", "-B"])
            .arg(script)
            .stdin(Stdio::null())
            .current_dir(work);
        crate::child_budget(&mut command, threads);
        Ok(command)
    }

    pub(crate) fn check(&self) -> Result<()> {
        for (path, stamp) in &self.files {
            stamp.check(path)?;
        }
        Ok(())
    }
}

pub fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let [source] = job.inputs.as_slice() else {
        anyhow::bail!("Qwen4 direction needs one direct indexed HF source");
    };
    ensure!(
        job.prompt.is_none() && source.kind == "hf",
        "expected indexed HF without an inline prompt"
    );
    let sha = qwen::model_sha256(&job.options)?;
    ensure!(
        source.sha256.as_deref() == Some(sha),
        "Qwen4 input pin mismatch"
    );
    let id = source.id.as_deref().context("Qwen4 input ID missing")?;
    let fit = (job.kind == direction::JOB)
        .then(|| direction::Request::parse(&job.options))
        .transpose()?;
    let screen = (job.kind == qwen::SCREEN)
        .then(|| qwen::Screen::parse(&job.options))
        .transpose()?;
    if let Some(fit) = &fit {
        fit.check_input_kind("hf")?;
    }
    let registered = fit
        .as_ref()
        .and_then(|r| r.registered.as_ref())
        .or_else(|| screen.as_ref().map(|r| &r.registered))
        .context("Qwen4 direction needs a registered contrast")?;
    let cache = PathBuf::from(
        env::var_os(scratch_eval::registered::CACHE)
            .context("registered contrast cache is not configured")?,
    );
    ensure!(
        cache.is_absolute(),
        "registered contrast cache must be absolute"
    );
    let pairs = registered.load(&cache)?;
    let held_out = pairs
        .iter()
        .filter(|p| p.split == direction::Split::HeldOut)
        .count();
    ensure!(
        held_out >= 2
            && fit.as_ref().is_none_or(|_| pairs.len() - held_out >= 2)
            && screen.as_ref().is_none_or(|s| s.held_out_pairs == held_out),
        "Qwen4 contrast needs at least two pairs in each split and the original screen count"
    );

    let runtime = Python::verified()?;
    let work = tempfile::Builder::new()
        .prefix(".qwen4-direction-")
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in(cwd)?;
    let staged = env::var_os(qwen::STAGE_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| work.path().to_owned())
        .join("checkpoint");
    let input = work.path().join("request.json");
    let script = work.path().join("direction.py");
    let mode = if fit.is_some() { "fit" } else { "screen" };
    let rows: Vec<_> = pairs
        .iter()
        .filter(|p| mode == "fit" || p.split == direction::Split::HeldOut)
        .collect();
    fs::write(
        &input,
        serde_json::to_vec(&json!({"rows":rows, "options":job.options}))?,
    )?;
    fs::write(&script, SCRIPT)?;
    let mut command = runtime.command(work.path(), &script)?;
    command
        .env("TIKTOKEN_CACHE_DIR", work.path().join("tiktoken"))
        .arg(mode)
        .arg(&staged)
        .arg(input)
        .arg(crate::child_threads(None)?.to_string());
    let mut phase = progress.start("verify_input", "items", Some(1));
    let mut result = qwen::with_checkpoint(&source.path, sha, &staged, || {
        phase.advance(1);
        phase.finish();
        let (result, _) = crate::native_json_admitted(
            &mut command,
            &cwd.join("qwen4-direction.log"),
            None,
            Some((progress, "trace_prompts")),
        )?;
        Ok(result)
    })?;
    runtime.check()?;
    let fields = json!({
        "kind":job.kind, "schema_version":direction::VERSION, "release_qualified":false,
        "model_id":id, "model_sha256":sha, "runtime":qwen::RUNTIME,
        "runtime_sha256":qwen::RUNTIME_SHA256, "transformers_revision":qwen::TRANSFORMERS_REVISION,
        "executable_sha256":runtime.python_sha256, "registered":registered,
    });
    result
        .as_object_mut()
        .context("missing Qwen4 result")?
        .extend(fields.as_object().unwrap().clone());
    if let Some(fit) = &fit {
        result["behavior"] = Value::Null;
        result["position"] = Value::Null;
        result["contrast_sha256"] = json!(&registered.sha256);
        if let Some(from_end) = fit.position_from_end {
            result["position_from_end"] = json!(from_end);
        } else {
            result["last_k"] = json!(fit.last_k.unwrap_or(1));
        }
        fit.verify_result(&result, id, sha, "hf")?;
    }
    if let Some(screen) = screen {
        screen.verify(&result, id)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn a_runtime_that_differs_from_its_pin_does_not_start() {
        let refusal = |path: PathBuf| Python::verified_at(path).err().unwrap().to_string();
        assert!(refusal("runtime".into()).contains("must be absolute"));
        let dir = tempfile::tempdir().unwrap();
        assert!(Python::verified_at(dir.path().into()).is_err());
        fs::write(dir.path().join("uv.lock"), "another lock").unwrap();
        assert!(refusal(dir.path().into()).contains("lock SHA-256 mismatch"));
    }

    #[test]
    fn the_runtime_has_no_network_gpu_or_caller_environment_and_notices_a_change() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("python");
        fs::write(&file, "one").unwrap();
        let (_, stamp) = file_digest(&file, "python".into()).unwrap();
        let runtime = Python {
            python: file.clone(),
            files: vec![(file.clone(), stamp)],
            python_sha256: String::new(),
        };
        let command = runtime
            .command(dir.path(), Path::new("/work/script.py"))
            .unwrap();
        assert_eq!(command.get_program(), "/usr/bin/unshare");
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(args[..2], ["-Urn", "--"]);
        assert_eq!(args[2], file.as_os_str());
        assert_eq!(args[3..], ["-I", "-B", "/work/script.py"]);
        let value = |name: &str| {
            command
                .get_envs()
                .find(|(key, _)| *key == OsStr::new(name))
                .and_then(|(_, value)| value)
        };
        for name in ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"] {
            assert_eq!(value(name), Some(OsStr::new("1")));
        }
        for name in [
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
        ] {
            assert_eq!(value(name), Some(OsStr::new("")));
        }
        assert_eq!(value("HOME"), Some(dir.path().as_os_str()));
        runtime.check().unwrap();
        fs::write(&file, "another program").unwrap();
        assert!(runtime.check().is_err());
    }
}
