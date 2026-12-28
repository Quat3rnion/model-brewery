//! Neuron scores of one revision from its judged answers. A pinned runtime of
//! the Qwen4 direction runs `neuron_score.py` without network: the CPU one, or
//! the ROCm one on the GPU that the worker chose. The worker put the private
//! rows into the work directory.
use crate::{file_digest, progress::Progress, Job};
use anyhow::{ensure, Context, Result};
use brewery_worker::{
    device::{self, Device},
    neuron_score as score, qwen4_direction as qwen,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::Read,
    os::unix::fs::{symlink, PermissionsExt},
    path::Path,
};

const SCRIPT: &str = include_str!("neuron_score.py");
/// The files of an assets directory that the script reads. No code runs.
const ASSETS: [&str; 3] = ["config.json", "tokenizer.json", "tokenizer_config.json"];

fn bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    brewery_worker::weight_source::open_regular(path)?
        .take(limit + 1)
        .read_to_end(&mut data)?;
    ensure!(
        data.len() as u64 <= limit,
        "{} is too large",
        path.display()
    );
    Ok(data)
}

pub fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let options = score::Options::parse(&job.options)?;
    let model = job.inputs.first().context("missing model")?;
    ensure!(
        job.prompt.is_none() && model.sha256.as_deref() == Some(&options.model_sha256),
        "neuron score input pin mismatch"
    );
    let indexed = match (job.inputs.as_slice(), model.kind.as_str()) {
        ([_], "hf") => true,
        ([_, assets], "safetensors") if assets.kind == "assets" => false,
        _ => anyhow::bail!("neuron scores need SafeTensors with its assets, or indexed Qwen4"),
    };
    let input: score::Input = serde_json::from_slice(&bounded(&cwd.join(score::INPUT), 256 << 20)?)
        .map_err(|_| anyhow::anyhow!("invalid answer rows"))?;
    // The worker chose the device and took the GPU queue for it.
    let gpu = (crate::runtime_eval::device_setting()? == Some(Device::Gpu))
        .then(|| device::find(Path::new("/")))
        .transpose()?;
    let runtime = match gpu {
        Some(_) => crate::qwen4_direction::Python::verified_rocm()?,
        None => crate::qwen4_direction::Python::verified()?,
    };
    let memory_limit = match &gpu {
        Some(gpu) => {
            let (available, reserve) = crate::answer_check::memory()?;
            gpu.limit(available, reserve)?.bytes
        }
        None => crate::answer_check::available_memory()?,
    };
    let work = tempfile::Builder::new()
        .prefix(".neuron-score-")
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in(cwd)?;
    let view = std::env::var_os(qwen::STAGE_ENV)
        .filter(|_| indexed)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| work.path().to_owned())
        .join("checkpoint");
    let script = work.path().join("neuron_score.py");
    let request = work.path().join("request.json");
    fs::write(&script, SCRIPT)?;
    crate::write_json(
        &request,
        &json!({
            "settings": options.settings,
            "taken": options.taken,
            "rows": input.rows,
            "drift_rows": input.drift_rows,
            "memory_limit_bytes": memory_limit,
            "device": gpu.as_ref().map_or(Device::Cpu, |_| Device::Gpu),
        }),
    )?;
    let scores = cwd.join(score::SCORES);
    let mut command = match &gpu {
        Some(gpu) => runtime.gpu_command(gpu, cwd, work.path(), &script)?,
        None => runtime.command(work.path(), &script)?,
    };
    command
        .arg(&view)
        .arg(&request)
        .arg(&scores)
        .arg(crate::child_threads(None)?.to_string());
    let log = cwd.join("neuron-score.log");
    let mut execute = || -> Result<Value> {
        let device = if gpu.is_some() {
            "gpu_inference"
        } else {
            "cpu_inference"
        };
        let phase = progress.start(device, "items", None);
        let (value, _) = crate::native_json(&mut command, &log)?;
        drop(phase);
        Ok(value)
    };
    let mut result = if indexed {
        qwen::with_checkpoint(&model.path, &options.model_sha256, &view, execute)?
    } else {
        fs::create_dir(&view)?;
        let (digest, stamp) = file_digest(&model.path, "model".into())?;
        ensure!(
            digest.sha256 == options.model_sha256,
            "model SHA-256 mismatch"
        );
        symlink(&model.path, view.join("model.safetensors"))?;
        let assets = &job.inputs[1].path;
        for name in ASSETS {
            let file = assets.join(name);
            if name == "config.json" || file.is_file() {
                symlink(
                    file.canonicalize()
                        .with_context(|| format!("the assets have no {name}"))?,
                    view.join(name),
                )?;
            }
        }
        let result = execute()?;
        stamp.check(&model.path)?;
        result
    };
    runtime.check()?;
    if let Some(error) = result["error"].as_str() {
        anyhow::bail!("neuron score: {error}");
    }
    let take = |result: &mut Value, key: &str| {
        result
            .as_object_mut()
            .and_then(|o| o.remove(key))
            .with_context(|| format!("neuron score result has no {key}"))
    };
    let report = take(&mut result, "report")?;
    let ran_on = result["device"].as_str().unwrap_or_default().to_owned();
    ensure!(
        !ran_on.is_empty()
            && Device::of(&ran_on) == gpu.as_ref().map_or(Device::Cpu, |_| Device::Gpu),
        "neuron scores ran on {ran_on:?} and not on the chosen device"
    );
    let precision = result["precision"].as_str().unwrap_or_default().to_owned();
    ensure!(precision == "float32", "neuron scores need float32");
    let (tensors, _) = file_digest(&scores, "scores".into())?;
    let outcome = score::Outcome {
        queued_secs: 0,
        kind: score::JOB.into(),
        schema_version: score::VERSION,
        release_qualified: false,
        model_sha256: options.model_sha256.clone(),
        answer_run_id: options.answer_run_id.clone(),
        answers_sha256: options.answers_sha256.clone(),
        settings: options.settings.clone(),
        answers: input.counts,
        report,
        pairs: serde_json::from_value(take(&mut result, "pairs")?)?,
        scores_sha256: tensors.sha256,
        device: ran_on,
        precision,
        runtime: score::Runtime {
            runtime_sha256: runtime.lock.into(),
            python_sha256: runtime.python_sha256.clone(),
            torch: serde_json::from_value(take(&mut result, "torch")?)?,
            transformers: serde_json::from_value(take(&mut result, "transformers")?)?,
        },
    };
    outcome.verify(&options)?;
    Ok(serde_json::to_value(outcome)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brewery_worker::neuron_score::{Overrides, Preset, Settings};

    fn job(pin: &str, kinds: &[&str]) -> Job {
        let settings = Settings::resolve(Preset::Auto, &Overrides::default()).unwrap();
        let inputs: Vec<Value> = kinds
            .iter()
            .map(|kind| json!({"path":"/model","host":"local","kind":kind,"sha256":pin}))
            .collect();
        serde_json::from_value(json!({
            "kind": score::JOB, "inputs": inputs, "options": {
                "model_sha256": "a".repeat(64), "answer_run_id": "run",
                "answers_sha256": "b".repeat(64), "settings": settings,
            },
        }))
        .unwrap()
    }

    fn refusal(job: &Job, cwd: &Path) -> String {
        let progress = Progress::new(cwd, job.inputs.iter().map(|i| &i.path));
        run(job, cwd, &progress).unwrap_err().to_string()
    }

    #[test]
    fn a_job_with_another_model_layout_or_rows_stops_before_the_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let pin = "a".repeat(64);
        let other = refusal(&job(&"c".repeat(64), &["hf"]), dir.path());
        assert!(other.contains("pin mismatch"), "{other}");
        for kinds in [&["safetensors"][..], &["gguf"], &["hf", "assets"]] {
            let text = refusal(&job(&pin, kinds), dir.path());
            assert!(text.contains("SafeTensors with its assets"), "{text}");
        }
        fs::write(dir.path().join(score::INPUT), "not rows").unwrap();
        let text = refusal(&job(&pin, &["hf"]), dir.path());
        assert_eq!(text, "invalid answer rows");
    }

    #[test]
    fn private_rows_are_read_bounded_and_never_through_a_link() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("rows");
        fs::write(&file, "12345").unwrap();
        assert_eq!(bounded(&file, 5).unwrap(), b"12345");
        assert!(bounded(&file, 4).is_err());
        let link = dir.path().join("link");
        symlink(&file, &link).unwrap();
        assert!(bounded(&link, 5).is_err());
    }
}
