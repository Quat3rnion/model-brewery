use crate::{
    child_threads, converter,
    gguf_conversion::{
        export,
        inventory::{Model, Namespace},
        Tool,
    },
    integrity,
    progress::Progress,
    Job,
};
use anyhow::{ensure, Context, Result};
use brewery_worker::gguf_quality::*;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::Read,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

const LOGITS_LIMIT: u64 = 24 << 30;
const CORPUS_LIMIT: u64 = 8 << 20;
const TIME_LIMIT: Duration = Duration::from_secs(12 * 3600);

pub fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let gate = (job.kind == STAGE)
        .then(|| Gate::parse(&job.options))
        .transpose()?;
    let paired = (job.kind == JOB)
        .then(|| Options::parse(&job.options))
        .transpose()?;
    let inputs = &job.inputs;
    ensure!(
        job.prompt.is_none()
            && inputs
                .iter()
                .all(|i| i.integrity_basis.is_none() && !cwd.starts_with(&i.path))
            && if gate.is_some() {
                inputs.len() >= 2 && inputs[1].kind == "gguf"
            } else {
                inputs.len() == 2 && inputs.iter().all(|i| i.kind == "gguf")
            },
        "GGUF quality needs two GGUF files or a conversion output and its original source"
    );
    let (ctx, chunks, threads) = match (&paired, &gate) {
        (Some(opts), _) => (opts.ctx, opts.chunks, opts.threads),
        (_, Some(gate)) => (GATE_CTX, GATE_CHUNKS, gate.threads),
        _ => unreachable!(),
    };
    let threads = child_threads(threads)?;
    let ids = integrity::check_inputs(inputs, progress)?;
    ensure!(
        inputs.iter().zip(&ids).all(|(i, id)| i.kind != "gguf"
            || id.files.len() == 1 && integrity::canonical(&i.path).is_ok_and(|m| m.is_file())),
        "GGUF quality does not accept split GGUF"
    );
    let scratch = tempfile::Builder::new()
        .prefix(".quality-")
        .tempdir_in(cwd)?;
    let work = scratch.path();
    let (candidate, reference, candidate_sha, reference_sha) = if let Some(gate) = &gate {
        ensure!(
            ids[1].sha256 == gate.candidate_sha256,
            "candidate SHA-256 mismatch"
        );
        let mut roles = vec![("source", 0)];
        let mut next = 2;
        let assets = match inputs[0].kind.as_str() {
            "gguf" | "hf" => None,
            "safetensors" => {
                let asset = inputs
                    .get(next)
                    .filter(|i| i.kind == "assets")
                    .context("missing conversion assets")?;
                roles.push(("assets", next));
                next += 1;
                Some(asset.path.as_path())
            }
            _ => anyhow::bail!("unsupported GGUF conversion source"),
        };
        if inputs.get(next).is_some_and(|i| i.kind == "imatrix") {
            roles.push(("imatrix", next));
            next += 1;
        }
        ensure!(next == inputs.len(), "unexpected GGUF conversion inputs");
        ensure!(
            integrity::source_hash(inputs, &ids, &roles) == gate.source_sha256,
            "conversion source SHA-256 mismatch"
        );
        let reference = if inputs[0].kind == "gguf" {
            inputs[0].path.clone()
        } else {
            let estimate = ids[0]
                .bytes
                .checked_mul(4)
                .context("BF16 export estimate overflow")?;
            ensure!(
                converter::disk_preflight(cwd, estimate)?["fits"] == true,
                "insufficient disk for transient BF16 reference"
            );
            let exporter = Tool::open("BREWERY_GGUF_HF_EXPORTER")?;
            let dest = work.join("bf16");
            export(
                &exporter,
                work,
                threads,
                &inputs[0].path,
                assets,
                Some(&dest),
                false,
                None,
                gate.qwen4_export.then_some(ids[0].sha256.as_str()),
            )?;
            dest.join("model.gguf")
        };
        let sha = if inputs[0].kind == "gguf" {
            ids[0].sha256.clone()
        } else {
            integrity::file_digest(&reference, "reference.gguf".into())?
                .0
                .sha256
        };
        (&inputs[1].path, reference, &ids[1].sha256, sha)
    } else {
        let opts = paired.as_ref().unwrap();
        ensure!(
            ids[0].sha256 == opts.candidate_sha256,
            "candidate SHA-256 mismatch"
        );
        ensure!(
            ids[1].sha256 == opts.reference_sha256,
            "reference SHA-256 mismatch"
        );
        (
            &inputs[0].path,
            inputs[1].path.clone(),
            &ids[0].sha256,
            ids[1].sha256.clone(),
        )
    };
    let candidate_meta = Model::open(candidate, Namespace::Stock)?;
    let reference_meta = Model::open(&reference, Namespace::Stock)?;
    ensure!(
        candidate_meta.architecture == reference_meta.architecture
            && candidate_meta
                .tokenizer
                .contains_key("tokenizer.ggml.tokens")
            && candidate_meta.tokenizer == reference_meta.tokenizer,
        "candidate and reference must have the same GGUF architecture and tokenizer"
    );
    ensure!(
        reference_meta
            .tensors
            .values()
            .all(|t| matches!(t.ty, 0 | 1 | 8 | 24..=27 | 30)),
        "GGUF quality reference must use floating-point weights or Q8_0"
    );
    let corpus_sha = stage_corpus(work, paired.as_ref().map(|o| o.corpus_sha256.as_str()))?;
    let tool = Tool::pinned(work, TOOL, TOOL_PIN, "llama-perplexity", "llama-perplexity")?;
    check_revision(&tool, work, threads)?;
    ids.iter().try_for_each(integrity::Identity::check)?;
    let phase = progress.start("runtime_quality", "items", None);
    let run = |path: &Path, flags: &[&str]| -> Result<String> {
        let mut cmd = sandbox(work);
        cmd.arg(tool.path());
        crate::child_budget(&mut cmd, threads);
        cmd.arg("-m")
            .arg(path)
            .args([
                "-f",
                "corpus.txt",
                "-ngl",
                "0",
                "--fit",
                "off",
                "--offline",
                "--log-colors",
                "off",
                "--no-log-prefix",
                "--no-log-timestamps",
                "-c",
                &ctx.to_string(),
                "-b",
                &ctx.to_string(),
                "-ub",
                &ctx.to_string(),
                "-t",
                &threads.to_string(),
                "--chunks",
                &chunks.to_string(),
            ])
            .args(flags);
        if flags.contains(&"--save-all-logits") {
            // SAFETY: setrlimit and errno inspection are safe after fork.
            unsafe {
                cmd.pre_exec(|| {
                    let limit = libc::rlimit {
                        rlim_cur: LOGITS_LIMIT,
                        rlim_max: LOGITS_LIMIT,
                    };
                    if libc::setrlimit(libc::RLIMIT_FSIZE, &limit) == 0 {
                        Ok(())
                    } else {
                        Err(std::io::Error::last_os_error())
                    }
                });
            }
        }
        let log = output(&tool, &mut cmd, work)?;
        if !flags.contains(&"--kl-divergence") {
            let marker =
                format!("perplexity: calculating perplexity over {chunks} chunks, n_ctx={ctx},");
            ensure!(
                log.lines().any(|line| line.starts_with(&marker)),
                "llama-perplexity did not process the requested sample"
            );
        }
        Ok(log)
    };
    let mut report = json!({
        "kind":job.kind, "host":inputs[0].host, "backend":"cpu",
        "candidate_sha256":candidate_sha, "reference_sha256":reference_sha,
        "corpus_sha256":corpus_sha, "ctx":ctx, "chunks":chunks, "threads":threads,
        "llama_cpp_revision":REVISION, "executable_sha256":tool.sha,
        "release_qualified":false,
    });
    let (candidate_ppl, reference_ppl) = if gate.is_some() {
        (
            metric(&run(candidate, &[])?, "Final estimate: PPL =")?,
            metric(&run(&reference, &[])?, "Final estimate: PPL =")?,
        )
    } else {
        let vocab = reference_meta
            .vocab_size
            .context("missing reference vocabulary")?;
        let expected = logits_size(ctx, chunks, vocab);
        ensure!(
            expected <= LOGITS_LIMIT && converter::disk_preflight(cwd, expected)?["fits"] == true,
            "insufficient disk for private reference logits"
        );
        run(&reference, &["--save-all-logits", "reference.logits"])?;
        check_logits(&work.join("reference.logits"), ctx, chunks, vocab)?;
        let log = run(
            candidate,
            &[
                "--kl-divergence",
                "--kl-divergence-base",
                "reference.logits",
            ],
        )?;
        let mean = metric(&log, "Mean    KLD:")?;
        let p99 = metric(&log, "99.0%   KLD:")?;
        let agreement = metric(&log, "Same top p:")?;
        ensure!(
            (0.0..=100.0).contains(&agreement),
            "invalid top-token agreement"
        );
        // Finite-resolution logit storage may put small negative KL estimates
        // in individual results. Keep the measured values, without clamping.
        report["mean_kl"] = json!(mean);
        report["p99_kl"] = json!(p99);
        report["top_token_agreement"] = json!(agreement / 100.0);
        (
            metric(&log, "Mean PPL(Q)                   :")?,
            metric(&log, "Mean PPL(base)                :")?,
        )
    };
    let ratio = candidate_ppl / reference_ppl;
    ensure!(
        candidate_ppl >= 1.0 && reference_ppl >= 1.0 && ratio.is_finite(),
        "invalid perplexity"
    );
    report["candidate_ppl"] = json!(candidate_ppl);
    report["reference_ppl"] = json!(reference_ppl);
    report["ppl_ratio"] = json!(ratio);
    if let Some(gate) = gate {
        report["source_sha256"] = json!(gate.source_sha256);
        report["max_ratio"] = json!(gate.max_ratio);
        report["passed"] = json!(ratio <= gate.max_ratio);
    }
    ids.iter().try_for_each(integrity::Identity::check)?;
    drop(phase);
    Ok(report)
}

fn stage_corpus(work: &Path, requested: Option<&str>) -> Result<String> {
    let pin = env::var(CORPUS_PIN).with_context(|| format!("{CORPUS_PIN} is required"))?;
    ensure!(
        brewery_worker::is_digest(&pin) && requested.is_none_or(|s| s == pin),
        "worker corpus SHA-256 does not match the request"
    );
    let path = PathBuf::from(env::var_os(CORPUS).with_context(|| format!("{CORPUS} is required"))?);
    let meta = integrity::canonical(&path)?;
    ensure!(
        meta.is_file() && (1..=CORPUS_LIMIT).contains(&meta.len()),
        "invalid quality corpus file"
    );
    let mut text = String::new();
    fs::File::open(path)?
        .take(CORPUS_LIMIT + 1)
        .read_to_string(&mut text)?;
    ensure!(
        !text.trim().is_empty() && !text.contains('\0') && text.len() as u64 <= CORPUS_LIMIT,
        "invalid quality corpus text"
    );
    let staged = work.join("corpus.txt");
    fs::write(&staged, text)?;
    ensure!(
        integrity::file_digest(&staged, "corpus.txt".into())?
            .0
            .sha256
            == pin,
        "quality corpus SHA-256 mismatch"
    );
    Ok(pin)
}

pub(crate) fn sandbox(work: &Path) -> Command {
    let mut cmd = Command::new("/usr/bin/bwrap");
    cmd.current_dir(work)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", work)
        .env("TMPDIR", work)
        .env("LC_ALL", "C.UTF-8")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HIP_VISIBLE_DEVICES", "")
        .env("ROCR_VISIBLE_DEVICES", "")
        .env("GGML_VK_VISIBLE_DEVICES", "")
        .args([
            "--unshare-net",
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--bind",
        ])
        .arg(work)
        .arg(work)
        .args(["--chdir"])
        .arg(work)
        .arg("--");
    cmd
}

fn output(tool: &Tool, cmd: &mut Command, work: &Path) -> Result<String> {
    let (stdout, stderr) = tool.capture_for(cmd, work, TIME_LIMIT)?;
    Ok(format!(
        "{}\n{}",
        String::from_utf8(stdout)?,
        String::from_utf8(stderr)?
    ))
}

pub(crate) fn check_revision(tool: &Tool, work: &Path, threads: usize) -> Result<()> {
    let log = output(tool, tool.command(work, threads).arg("--version"), work)?;
    ensure!(
        log.lines().any(|line| {
            line.starts_with("version: ")
                && line
                    .strip_suffix(')')
                    .and_then(|s| s.rsplit_once(", commit "))
                    .is_some_and(|(_, sha)| sha.len() >= 8 && REVISION.starts_with(sha))
        }),
        "llama.cpp must be revision {REVISION}"
    );
    Ok(())
}

fn logits_size(ctx: u64, chunks: u64, vocab: u64) -> u64 {
    20 + 4 * ctx * chunks + 2 * (2 * vocab.div_ceil(2) + 4) * (ctx / 2 - 1) * chunks
}

fn check_logits(path: &Path, ctx: u64, chunks: u64, vocab: u64) -> Result<()> {
    let meta = integrity::canonical(path)?;
    ensure!(
        meta.is_file() && (20..=LOGITS_LIMIT).contains(&meta.len()),
        "missing or oversized reference logit file"
    );
    let mut header = [0; 20];
    fs::File::open(path)?.read_exact(&mut header)?;
    let word = |from| u32::from_le_bytes(header[from..from + 4].try_into().unwrap()) as u64;
    ensure!(
        &header[..8] == b"_logits_" && word(8) == ctx && word(16) == chunks && word(12) == vocab,
        "invalid reference logits sample"
    );
    ensure!(
        meta.len() == logits_size(ctx, chunks, vocab),
        "incomplete reference logits"
    );
    Ok(())
}

fn metric(log: &str, prefix: &str) -> Result<f64> {
    // The pinned binary writes the start and end of its ETA line to
    // different streams. Its final estimate can follow the ETA prefix.
    let mut lines = log.match_indices(prefix)
        .filter(|(offset, _)| *offset == 0 || log.as_bytes()[*offset - 1].is_ascii_whitespace())
        .map(|(offset, _)| &log[offset + prefix.len()..]);
    let n = lines
        .next()
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|n| n.is_finite())
        .with_context(|| format!("missing or invalid llama-perplexity metric: {prefix}"))?;
    ensure!(
        lines.next().is_none(),
        "ambiguous llama-perplexity metric: {prefix}"
    );
    Ok(n)
}
