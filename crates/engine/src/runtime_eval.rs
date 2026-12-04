use crate::{
    child_budget, child_threads, gguf_conversion::Tool, gguf_quality, integrity,
    progress::Progress, Job,
};
use anyhow::{ensure, Context, Result};
use brewery_worker::runtime_eval::*;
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
    let work = scratch.path();
    let threads = child_threads(None)?;
    let helper = Tool::pinned(
        work,
        HELPER,
        HELPER_PIN,
        "runtime_eval.py",
        "inference helper",
    )?;
    let python = path_env(PYTHON)?;
    let python_binary = python.canonicalize()?;
    let (python_file, python_stamp) = integrity::file_digest(&python_binary, "python".into())?;
    ensure!(
        env::var(PYTHON_PIN).as_deref() == Ok(python_file.sha256.as_str()),
        "Python executable SHA-256 mismatch"
    );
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
    let stdlib = path_env(OFFLINE_PYTHON_STDLIB)?;
    let python_prefix = python_binary
        .parent()
        .and_then(Path::parent)
        .context("invalid offline Python executable path")?;
    ensure!(
        stdlib.parent() == Some(python_prefix.join("lib").as_path())
            && stdlib
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("python3."))
            && integrity::canonical(&stdlib)?.is_dir(),
        "expected the offline interpreter's Python standard library directory"
    );
    let venv = python
        .parent()
        .and_then(Path::parent)
        .context("invalid offline Python venv executable path")?;
    let mut resources = vec![python_binary.clone(), stdlib];
    let (revision, tool_sha) = if input.kind == "gguf" {
        resources.push(input.path.clone());
        let server = Tool::pinned(work, LLAMA, LLAMA_PIN, "llama-server", "llama-server")?;
        gguf_quality::check_revision(&server, work, threads)?;
        request["server"] = json!(server.path());
        (brewery_worker::gguf_quality::REVISION, Some(server.sha))
    } else {
        ensure!(
            venv.join("pyvenv.cfg").is_file(),
            "indexed HF generation requires the dedicated venv"
        );
        // Preserve the venv's actual interpreter symlink and its RECORD closure.
        resources.push(venv.to_path_buf());
        let archive = venv
            .parent()
            .context("missing offline HF runtime root")?
            .join(format!("transformers-{TRANSFORMERS}.tar.gz"));
        resources.push(archive);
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
        let pin =
            env::var(HF_RECORDS_PIN).with_context(|| format!("{HF_RECORDS_PIN} is required"))?;
        ensure!(
            brewery_worker::is_digest(&pin),
            "{HF_RECORDS_PIN} must be lowercase hexadecimal SHA-256"
        );
        request["runtime_records_sha256"] = json!(pin);
        (TRANSFORMERS, None)
    };
    crate::write_json(&work.join("request.json"), &request)?;
    let mounts: Vec<_> = resources
        .iter()
        .map(|path| (path.as_path(), path.as_path()))
        .collect();
    let mut cmd = gguf_quality::sandbox(work, &mounts)?;
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("HF_HOME", work.join("hf"))
        .env("TIKTOKEN_CACHE_DIR", work.join("tiktoken"))
        .arg(if input.kind == "hf" {
            &python
        } else {
            &python_binary
        })
        .args(["-I", "-B", "-S"])
        .arg(helper.path());
    child_budget(&mut cmd, threads);
    ids[0].check()?;
    let phase = progress.start("cpu_inference", "items", None);
    let (out, _) = helper.capture(&mut cmd, work)?;
    let output: Value = serde_json::from_slice(&out).context("invalid inference receipt")?;
    ids[0].check()?;
    python_stamp.check(&python.canonicalize()?)?;
    let mut result = json!({
        "kind":job.kind, "host":input.host, "backend":"cpu", "model_sha256":ids[0].sha256,
        "runtime":if input.kind == "gguf" { "llama.cpp" } else { "transformers" },
        "runtime_revision":revision, "helper_sha256":helper.sha,
        "executable_sha256":tool_sha, "python_sha256":python_file.sha256,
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
