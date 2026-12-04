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
    let (python_file, python_stamp) =
        integrity::file_digest(&python.canonicalize()?, "python".into())?;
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
    let (revision, tool_sha) = if input.kind == "gguf" {
        let cli = Tool::pinned(work, LLAMA, LLAMA_PIN, "llama-cli", "llama-cli")?;
        gguf_quality::check_revision(&cli, work, threads)?;
        request["cli"] = json!(cli.path());
        (brewery_worker::gguf_quality::REVISION, Some(cli.sha))
    } else {
        request["tokenizer"] = json!(path_env("BREWERY_QWEN4_REVIEWED_TOKENIZER")?);
        (TRANSFORMERS, None)
    };
    crate::write_json(&work.join("request.json"), &request)?;
    let mut cmd = gguf_quality::sandbox(work);
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("HF_HOME", work.join("hf"))
        .env("TIKTOKEN_CACHE_DIR", work.join("tiktoken"))
        .arg(&python)
        .args(["-I", "-B"])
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

fn path_env(key: &str) -> Result<PathBuf> {
    let path = PathBuf::from(env::var_os(key).with_context(|| format!("{key} is required"))?);
    ensure!(path.is_absolute(), "{key} must be absolute");
    Ok(path)
}
