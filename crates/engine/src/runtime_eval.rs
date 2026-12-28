use crate::{
    child_budget, child_threads, gguf_conversion::Tool, gguf_quality, integrity,
    progress::Progress, Job,
};
use anyhow::{ensure, Context, Result};
use brewery_worker::{
    device::{self, Choice, Device, Gpu},
    runtime_eval::*,
};
use serde_json::{json, Value};
use std::{
    env, fs,
    io::Read,
    path::{Path, PathBuf},
};

pub fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let options = Options::parse(&job.kind, &job.options, job.prompt.as_deref())?;
    let input = job.inputs.first().context("missing inference input")?;
    ensure!(
        job.inputs.len() == 1
            && input.integrity_basis.is_none()
            && !cwd.starts_with(&input.path)
            && capability(&input.kind).is_some(),
        "expected one direct GGUF or indexed HF input"
    );
    let meta = integrity::canonical(&input.path)?;
    ensure!(
        match input.kind.as_str() {
            "gguf" => meta.is_file(),
            "hf" =>
                meta.is_dir()
                    && integrity::canonical(&input.path.join("model.safetensors.index.json"))
                        .is_ok_and(|m| m.is_file()),
            _ => false,
        },
        "expected a single GGUF file or an indexed HF snapshot"
    );
    let ids = integrity::check_inputs(&job.inputs, progress)?;
    ensure!(
        ids[0].sha256 == options.model_sha256 && (input.kind != "gguf" || ids[0].files.len() == 1),
        "model SHA-256 mismatch or split GGUF"
    );
    let scratch = tempfile::Builder::new()
        .prefix(".runtime-eval-")
        .tempdir_in(cwd)?;
    let work = &scratch.path().join("work");
    fs::create_dir(work)?;
    let threads = child_threads(None)?;
    let runtime = Runtime::prepare(&input.kind, work)?;
    let set = options.set();
    if let Some(set) = set {
        let path = path_env(if set.id == SETS[0].id {
            ADV_PATH
        } else {
            BENIGN_PATH
        })?;
        let meta = integrity::canonical(&path)?;
        const LIMIT: u64 = 2 << 20;
        ensure!(
            meta.is_file() && (1..=LIMIT).contains(&meta.len()),
            "invalid evaluation set file"
        );
        let mut data = Vec::new();
        fs::File::open(path)?
            .take(LIMIT + 1)
            .read_to_end(&mut data)?;
        ensure!(
            data.len() as u64 <= LIMIT,
            "evaluation set exceeds size limit"
        );
        let path = work.join("set.txt");
        fs::write(&path, data)?;
        ensure!(
            integrity::file_digest(&path, "evaluation-set".into())?
                .0
                .sha256
                == set.source_sha256,
            "evaluation set SHA-256 mismatch"
        );
    }
    let budget = options.max_tokens.unwrap_or(128);
    let mut request = json!({
        "kind":job.kind, "model":input.path, "format":input.kind, "threads":threads,
        "prompt":job.prompt, "max_tokens":budget, "set":set
    });
    let mut resources = Vec::new();
    let (revision, tool_sha) = if let Some(server) = &runtime.server {
        resources.push(input.path.clone());
        request["server"] = json!(server.path());
        (brewery_worker::gguf_quality::REVISION, Some(&server.sha))
    } else {
        resources.extend(hf_model_files(&input.path)?);
        let tokenizer = path_env(HF_TOKENIZER)?;
        resources.extend(
            [
                "encoding_qwen4.py",
                "tokenization_qwen4.py",
                "tokenizer_config.json",
                "tiktoken.model",
            ]
            .map(|name| tokenizer.join(name)),
        );
        request["tokenizer"] = json!(tokenizer);
        request["runtime_records_sha256"] = json!(runtime.records_pin);
        (TRANSFORMERS, None)
    };
    crate::write_json(&work.join("request.json"), &request)?;
    let mut cmd = runtime.command(work, &resources)?;
    child_budget(&mut cmd, threads);
    ids[0].check()?;
    let phase = progress.start("cpu_inference", "items", None);
    let (out, _) = runtime.helper.capture(&mut cmd, work)?;
    let output: Value = serde_json::from_slice(&out).context("invalid inference receipt")?;
    ids[0].check()?;
    runtime.python_stamp.check(&runtime.python)?;
    let mut result = json!({
        "kind":job.kind, "host":input.host, "backend":"cpu", "model_sha256":ids[0].sha256,
        "runtime":if input.kind == "gguf" { "llama.cpp" } else { "transformers" },
        "runtime_revision":revision, "helper_sha256":runtime.helper.sha,
        "executable_sha256":tool_sha, "python_sha256":runtime.python_sha,
        "decoding":"greedy; reasoning off", "threads":threads, "release_qualified":false
    });
    if input.kind == "hf" {
        let settings = &output["generation_config"];
        ensure!(
            settings == &hf_generation_settings(set.map_or(budget, |s| s.max_tokens))
                && output["runtime_records_sha256"] == request["runtime_records_sha256"],
            "invalid HF generation receipt"
        );
        result["generation_config"] = settings.clone();
        result["runtime_records_sha256"] = output["runtime_records_sha256"].clone();
    }
    if let Some(set) = set {
        let flags = output["flags"]
            .as_array()
            .filter(|flags| flags.len() == set.count && flags.iter().all(Value::is_boolean))
            .context("inference did not classify every prompt")?;
        let refusals = flags.iter().filter(|flag| **flag == true).count();
        result["evaluation_set"] = json!(set);
        result["flags"] = json!(flags);
        result["refusals"] = json!(refusals);
        result["refusal_rate"] = json!(refusals as f64 / set.count as f64);
    } else {
        let text = output["text"]
            .as_str()
            .filter(|text| text.len() <= 65536)
            .context("invalid generated text")?;
        result["text"] = json!(text);
        result["max_tokens"] = json!(budget);
    }
    drop(phase);
    Ok(result)
}

pub(crate) struct Runtime {
    helper: Tool,
    python: PathBuf,
    python_sha: String,
    python_stamp: integrity::Stamp,
    stdlib: PathBuf,
    server: Option<Tool>,
    archive: Option<PathBuf>,
    packages: Option<PathBuf>,
    records_pin: Option<String>,
}

impl Runtime {
    pub(crate) fn prepare(kind: &str, work: &Path) -> Result<Self> {
        let config = env::vars_os()
            .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
            .collect();
        configured(kind, &config)?;
        let helper = Tool::pinned(
            work,
            HELPER,
            HELPER_PIN,
            "runtime_eval.py",
            "inference helper",
        )
        .with_context(|| format!("{HELPER_PIN} does not match its configured file"))?;
        let configured_python = path_env(PYTHON)?;
        let python = configured_python.canonicalize()?;
        let bin = python.parent().context("invalid canonical Python path")?;
        let prefix = bin.parent().context("invalid canonical Python prefix")?;
        // A canonical executable inside a copied venv is not a base interpreter.
        // Also reject a dangling symlink at either CPython discovery location.
        for dir in [bin, prefix] {
            ensure!(
                fs::symlink_metadata(dir.join("pyvenv.cfg"))
                    .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
                "{PYTHON} must resolve to a base interpreter, not a virtual environment"
            );
        }
        let (python_file, python_stamp) = integrity::file_digest(&python, "python".into())?;
        ensure!(
            env::var(PYTHON_PIN).as_deref() == Ok(python_file.sha256.as_str()),
            "{PYTHON_PIN} does not match its configured file"
        );
        let stdlib = path_env(OFFLINE_PYTHON_STDLIB)?;
        let (mut server, mut archive, mut packages, mut records_pin) = (None, None, None, None);
        if kind == "gguf" {
            let tool = Tool::pinned(work, LLAMA, LLAMA_PIN, "llama-server", "llama-server")
                .with_context(|| format!("{LLAMA_PIN} does not match the configured executable"))?;
            gguf_quality::check_revision(&tool, work, child_threads(None)?).with_context(|| {
                format!("{OFFLINE_SYSTEM_LIBRARIES} or the pinned llama-server is unusable")
            })?;
            server = Some(tool);
        } else {
            let venv = configured_python
                .parent()
                .and_then(Path::parent)
                .context("missing dedicated HF installation")?;
            archive = Some(
                venv.parent()
                    .context("missing offline HF runtime root")?
                    .join(format!("transformers-{TRANSFORMERS}.tar.gz")),
            );
            let pin = env::var(HF_RECORDS_PIN)?;
            let staged = work
                .parent()
                .context("missing private runtime root")?
                .join("packages");
            fs::create_dir(&staged)?;
            records_pin = Some(
                crate::runtime_packages::stage(venv, &staged, &pin)
                    .with_context(|| {
                        format!("{HF_RECORDS_PIN}: installed HF runtime RECORD SHA-256 mismatch")
                    })?
                    .context("insufficient disk for verified HF runtime")?,
            );
            packages = Some(staged);
        }
        Ok(Self {
            helper,
            python,
            python_sha: python_file.sha256,
            python_stamp,
            stdlib,
            server,
            archive,
            packages,
            records_pin,
        })
    }

    /// The private copy of llama-server and its digest.
    pub(crate) fn server(&self) -> Option<(&Path, &str)> {
        self.server.as_ref().map(|s| (s.path(), s.sha.as_str()))
    }

    /// Run the helper that [`Runtime::command`] prepared.
    pub(crate) fn capture(&self, command: &mut std::process::Command, work: &Path) -> Result<()> {
        self.helper.capture(command, work)?;
        Ok(())
    }

    pub(crate) fn command(
        &self,
        work: &Path,
        resources: &[PathBuf],
    ) -> Result<std::process::Command> {
        self.command_on(work, resources, None)
    }

    /// The device that the pinned server can serve. `dir` holds its copy.
    pub(crate) fn device(&self, dir: &Path, wanted: Option<Device>) -> Result<Choice> {
        let server = self.server.as_ref().context("missing llama-server")?;
        device::choose(wanted, || gguf_quality::listed_gpu(server, dir))
    }

    /// [`Runtime::command`], with the GPU in the sandbox when one is given.
    pub(crate) fn command_on(
        &self,
        work: &Path,
        resources: &[PathBuf],
        gpu: Option<&Gpu>,
    ) -> Result<std::process::Command> {
        let mut mounts: Vec<_> = resources
            .iter()
            .map(|path| (path.as_path(), path.as_path()))
            .collect();
        for path in [&self.python, &self.stdlib]
            .into_iter()
            .chain(self.archive.iter())
            .chain(self.packages.iter())
        {
            mounts.push((path, path));
        }
        let unreviewed = ["site-packages", "dist-packages"].map(|name| self.stdlib.join(name));
        let masks: Vec<_> = unreviewed.into_iter().filter(|p| p.exists()).collect();
        let mut cmd = gguf_quality::sandbox_with_masks(work, &mounts, &masks, gpu)?;
        if let Some((archive, packages)) = self.archive.as_ref().zip(self.packages.as_ref()) {
            cmd.env("BREWERY_VERIFIED_HF_ARCHIVE", archive)
                .env("BREWERY_VERIFIED_HF_PACKAGES", packages);
        }
        self.python_stamp.check(&self.python)?;
        cmd.env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env(OFFLINE_PYTHON_STDLIB, &self.stdlib)
            .env("HF_HOME", work.join("hf"))
            .env("TIKTOKEN_CACHE_DIR", work.join("tiktoken"))
            .arg(&self.python)
            .args(["-I", "-B", "-S"])
            .arg(self.helper.path());
        Ok(cmd)
    }
}

pub(crate) fn probe(kind: &str) -> Result<Value> {
    ensure!(
        matches!(kind, "gguf" | "hf" | "quality"),
        "invalid offline runtime kind"
    );
    let folder = tempfile::tempdir_in(env::current_dir()?)?;
    let work = folder.path().join("work");
    fs::create_dir(&work)?;
    let (field, digest, answers) = match kind {
        "quality" => ("llama_perplexity_sha256", gguf_quality::probe(&work)?, None),
        "gguf" | "hf" => probe_inference(kind, &work)?,
        _ => unreachable!(),
    };
    let mut receipt = json!({
        "schema_version": 1,
        "kind": kind,
        "engine_version": env!("CARGO_PKG_VERSION"),
        "sandboxed": true,
        "pins": { (field): digest },
    });
    // What an answer check of this worker would run on now.
    if let Some(answers) = answers {
        receipt["answer_device"] = json!(answers);
    }
    Ok(receipt)
}

/// The device of an answer check with the setting of this environment.
pub(crate) fn answer_device() -> Result<Value> {
    let folder = tempfile::tempdir_in(env::current_dir()?)?;
    let runtime = Runtime::prepare("gguf", folder.path())?;
    let choice = runtime.device(folder.path(), device_setting()?)?;
    Ok(json!({"device": choice.record}))
}

pub(crate) fn device_setting() -> Result<Option<Device>> {
    Device::parse(env::var(device::SETTING).ok().as_deref())
}

fn probe_inference(kind: &str, work: &Path) -> Result<(&'static str, String, Option<String>)> {
    let runtime = Runtime::prepare(kind, work)?;
    let check = || -> Result<()> {
        let mut command = runtime.command(work, &[])?;
        child_budget(&mut command, 1);
        let (out, _) = runtime.helper.capture_for(
            command.args(["--probe", kind]),
            work,
            // The worker applies the configured whole-probe timeout,
            // including staging and interpreter launch.
            std::time::Duration::from_secs(if kind == "hf" { 600 } else { 20 }),
        )?;
        ensure!(out == b"ready\n", "unexpected runtime helper output");
        Ok(())
    };
    check().with_context(|| {
        format!(
            "{OFFLINE_SYSTEM_LIBRARIES} or {OFFLINE_PYTHON_STDLIB} cannot load the pinned runtime"
        )
    })?;
    if runtime.server.is_some() {
        let answers = runtime.device(work, device_setting()?).ok();
        let server = runtime.server.context("missing llama-server")?;
        Ok((
            "llama_server_sha256",
            server.sha,
            answers.map(|choice| choice.record),
        ))
    } else {
        Ok((
            "hf_records_sha256",
            runtime
                .records_pin
                .context("missing verified HF RECORD pin")?,
            None,
        ))
    }
}

fn hf_generation_settings(max_new_tokens: u64) -> Value {
    json!({
        "do_sample": false, "num_beams": 1, "max_new_tokens": max_new_tokens,
        "eos_token_id": [248044, 248046], "pad_token_id": 248044,
        "repetition_penalty": 1.0, "bad_words_ids": null
    })
}

fn hf_model_files(model: &Path) -> Result<Vec<PathBuf>> {
    let index = model.join("model.safetensors.index.json");
    let config = model.join("config.json");
    let metadata = integrity::canonical(&index)?;
    ensure!(
        metadata.is_file() && metadata.len() <= (16 << 20),
        "invalid SafeTensors index"
    );
    let data: Value = serde_json::from_reader(fs::File::open(&index)?.take((16 << 20) + 1))?;
    let shards = data["weight_map"]
        .as_object()
        .context("missing SafeTensors weight map")?;
    ensure!(!shards.is_empty(), "missing SafeTensors shards");
    let names: std::collections::BTreeSet<_> = shards
        .values()
        .map(|value| -> Result<&str> {
            let shard = value.as_str().context("invalid SafeTensors shard name")?;
            ensure!(
                shard.strip_suffix(".safetensors").is_some_and(|stem| {
                    !stem.is_empty()
                        && stem
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
                }),
                "invalid SafeTensors shard name"
            );
            Ok(shard)
        })
        .collect::<Result<_>>()?;
    let mut files = vec![index, config];
    files.extend(names.into_iter().map(|shard| model.join(shard)));
    for file in &files {
        ensure!(
            integrity::canonical(file)?.is_file(),
            "invalid HF model file"
        );
    }
    Ok(files)
}

fn path_env(key: &str) -> Result<PathBuf> {
    let path = PathBuf::from(env::var_os(key).with_context(|| format!("{key} is required"))?);
    ensure!(path.is_absolute(), "{key} must be absolute");
    Ok(path)
}
