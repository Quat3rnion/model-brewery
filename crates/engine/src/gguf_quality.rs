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
use brewery_worker::{
    device::{self, Gpu},
    gguf_quality::*,
};
use serde::Deserialize;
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
const RESULT_FILE: &str = "measurement.json";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Measurement {
    schema: String,
    status: String,
    mode: String,
    ctx: u64,
    chunks: u64,
    scored_tokens: u64,
    scoring_threads: usize,
    ppl: f64,
    mean_kl: Option<f64>,
    p99_kl: Option<f64>,
    top_token_agreement: Option<f64>,
}

fn measurement(
    file: &fs::File,
    mode: &str,
    ctx: u64,
    chunks: u64,
    threads: usize,
) -> Result<Measurement> {
    let mut data = Vec::new();
    file.take(4097).read_to_end(&mut data)?;
    ensure!(
        (1..=4096).contains(&data.len()),
        "missing or oversized llama-perplexity measurement"
    );
    let result: Measurement = serde_json::from_slice(&data)?;
    ensure!(
        result.schema == "brewery.llama.measurement.v1"
            && result.status == "complete"
            && result.mode == mode
            && result.ctx == ctx
            && result.chunks == chunks
            && result.scored_tokens == scored_tokens(ctx, chunks)
            && result.scored_tokens >= MIN_SCORED_TOKENS
            && result.scoring_threads == threads
            && result.ppl.is_finite()
            && result.ppl >= 1.0,
        "invalid or incomplete llama-perplexity measurement"
    );
    Ok(result)
}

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
    let (chunks, threads) = match (&paired, &gate) {
        (Some(opts), _) => (opts.chunks, opts.threads),
        (_, Some(gate)) => (GATE_CHUNKS, gate.threads),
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
            let estimate = brewery_worker::disk::export_bytes(ids[0].bytes)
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
    let candidate_context = candidate_meta
        .context_length
        .context("missing candidate context length")?;
    let reference_context = reference_meta
        .context_length
        .context("missing reference context length")?;
    let ctx = if let Some(opts) = &paired {
        ensure!(
            opts.ctx <= candidate_context.min(reference_context),
            "requested context exceeds model training context"
        );
        opts.ctx
    } else {
        gate_context(candidate_context, reference_context)
            .context("no comparable conversion context")?
    };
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
            .all(|t| matches!(t.ty, 0 | 1 | 24..=27 | 30) || gate.is_none() && t.ty == 8)
            && reference_meta
                .tensors
                .values()
                .any(|t| matches!(t.ty, 0 | 1 | 8 | 30)),
        "conversion reference must be floating point; paired jobs also accept Q8_0"
    );
    let corpus_sha = stage_corpus(work, paired.as_ref().map(|o| o.corpus_sha256.as_str()))?;
    let tool = Tool::pinned(work, TOOL, TOOL_PIN, "llama-perplexity", "llama-perplexity")?;
    check_revision(&tool, work, threads)?;
    ids.iter().try_for_each(integrity::Identity::check)?;
    let phase = progress.start("runtime_quality", "items", None);
    let run = |path: &Path, flags: &[&str]| -> Result<Measurement> {
        let receipt = work.join(RESULT_FILE);
        let result = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&receipt)?;
        let mut cmd = sandbox(work, &[(path, path)])?;
        cmd.env("BREWERY_LLAMA_METRICS_FILE", RESULT_FILE);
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
        tool.capture_for(&mut cmd, work, TIME_LIMIT)?;
        let mode = if flags.contains(&"--kl-divergence") {
            "kl"
        } else {
            "ppl"
        };
        let report = measurement(&result, mode, ctx, chunks, threads)?;
        fs::remove_file(receipt)?;
        Ok(report)
    };
    let mut report = json!({
        "kind":job.kind, "host":inputs[0].host, "backend":"cpu",
        "candidate_sha256":candidate_sha, "reference_sha256":reference_sha,
        "corpus_sha256":corpus_sha, "ctx":ctx, "chunks":chunks, "threads":threads,
        "candidate_context":candidate_context, "reference_context":reference_context,
        "scored_tokens":scored_tokens(ctx, chunks),
        "llama_cpp_revision":REVISION, "executable_sha256":tool.sha,
        "release_qualified":false,
    });
    let (candidate_ppl, reference_ppl) = if gate.is_some() {
        let reference_ppl = run(&reference, &[])?.ppl;
        ensure!(
            reference_ppl <= MAX_REFERENCE_PPL,
            "reference perplexity {reference_ppl:.4} exceeds the absolute sanity limit {MAX_REFERENCE_PPL}"
        );
        report["reference_receipt"] = json!({
            "status":"approved", "basis":if inputs[0].kind == "gguf" {"floating_point_source"} else {"fresh_bf16_export"},
            "sha256":reference_sha, "ppl":reference_ppl, "max_ppl":MAX_REFERENCE_PPL,
            "ctx":ctx, "chunks":chunks, "scored_tokens":scored_tokens(ctx, chunks),
            "corpus_sha256":corpus_sha, "llama_cpp_revision":REVISION, "executable_sha256":tool.sha,
        });
        (run(candidate, &[])?.ppl, reference_ppl)
    } else {
        let vocab = reference_meta
            .vocab_size
            .context("missing reference vocabulary")?;
        let expected = logits_size(ctx, chunks, vocab);
        // Worker supplies its effective floor to the shared preflight.
        // Check the payload and reserve together, not as two independent tests.
        ensure!(
            expected <= LOGITS_LIMIT && converter::disk_preflight(cwd, expected)?["fits"] == true,
            "insufficient disk for private reference logits"
        );
        let reference_ppl = run(&reference, &["--save-all-logits", "reference.logits"])?.ppl;
        check_logits(&work.join("reference.logits"), ctx, chunks, vocab)?;
        let candidate = run(
            candidate,
            &[
                "--kl-divergence",
                "--kl-divergence-base",
                "reference.logits",
            ],
        )?;
        let mean = candidate
            .mean_kl
            .filter(|x| x.is_finite())
            .context("invalid mean KL")?;
        let p99 = candidate
            .p99_kl
            .filter(|x| x.is_finite())
            .context("invalid P99 KL")?;
        let agreement = candidate
            .top_token_agreement
            .filter(|x| (0.0..=1.0).contains(x))
            .context("invalid top-token agreement")?;
        // Finite-resolution logit storage may put small negative KL estimates
        // in individual results. Keep the measured values, without clamping.
        report["mean_kl"] = json!(mean);
        report["p99_kl"] = json!(p99);
        report["top_token_agreement"] = json!(agreement);
        (candidate.ppl, reference_ppl)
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

pub(crate) fn sandbox(work: &Path, inputs: &[(&Path, &Path)]) -> Result<Command> {
    sandbox_with_masks(work, inputs, &[], None)
}

pub(crate) fn sandbox_with_masks(
    work: &Path,
    inputs: &[(&Path, &Path)],
    empty_dirs: &[PathBuf],
    gpu: Option<&Gpu>,
) -> Result<Command> {
    use brewery_worker::runtime_eval::OFFLINE_SYSTEM_LIBRARIES;
    let libraries = env::var(OFFLINE_SYSTEM_LIBRARIES).unwrap_or_default();
    let runtime = env::var(device::LIBRARIES).unwrap_or_default();
    bwrap(&libraries, &runtime, work, inputs, empty_dirs, gpu)
}

fn bwrap(
    libraries: &str,
    runtime: &str,
    work: &Path,
    inputs: &[(&Path, &Path)],
    empty_dirs: &[PathBuf],
    gpu: Option<&Gpu>,
) -> Result<Command> {
    // Provision the loader and individual system libraries used by the pinned tools.
    // Shared system directories and files from any other job stay outside the namespace.
    use brewery_worker::runtime_eval::library_paths;
    let mut cmd = Command::new("/usr/bin/bwrap");
    cmd.current_dir(work)
        .env_clear()
        .env("PATH", "")
        .env("HOME", work)
        .env("TMPDIR", work)
        .env("LC_ALL", "C.UTF-8")
        .env("GGML_VK_VISIBLE_DEVICES", "")
        .args([
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--die-with-parent",
            "--new-session",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
        ]);
    match gpu {
        // HIP also reads CUDA_VISIBLE_DEVICES: an empty value hides the GPU.
        Some(gpu) => {
            for node in &gpu.nodes {
                cmd.arg("--dev-bind").arg(node).arg(node);
            }
            for part in &gpu.sys {
                cmd.arg("--ro-bind").arg(part).arg(part);
            }
        }
        None => {
            cmd.env("CUDA_VISIBLE_DEVICES", "")
                .env("HIP_VISIBLE_DEVICES", "")
                .env("ROCR_VISIBLE_DEVICES", "");
        }
    }
    for library in library_paths(libraries)? {
        // Use the loader's expected filename, even if the host uses a symlink.
        cmd.arg("--ro-bind")
            .arg(library.canonicalize()?)
            .arg(library);
    }
    // Only a GPU run gets the GPU libraries, after the files above, so that a
    // library that is also in a bound folder stays visible. Each path was
    // checked to be canonical and is mounted as checked.
    if gpu.is_some() {
        for path in device::libraries(runtime)? {
            cmd.arg("--ro-bind").arg(path).arg(path);
        }
    }
    for (source, destination) in inputs {
        integrity::canonical(source)?;
        ensure!(destination.is_absolute(), "sandbox mount must be absolute");
        cmd.arg("--ro-bind").arg(source).arg(destination);
    }
    for dir in empty_dirs {
        cmd.arg("--tmpfs").arg(dir);
        cmd.arg("--remount-ro").arg(dir);
    }
    cmd.arg("--bind")
        .arg(work)
        .arg(work)
        .args(["--chdir"])
        .arg(work)
        .arg("--");
    Ok(cmd)
}

fn output(tool: &Tool, cmd: &mut Command, work: &Path) -> Result<String> {
    let (stdout, stderr) = tool.capture_for(cmd, work, TIME_LIMIT)?;
    Ok(format!(
        "{}\n{}",
        String::from_utf8(stdout)?,
        String::from_utf8(stderr)?
    ))
}

/// The first GPU that this server reports from inside its sandbox. Listing
/// devices loads no model.
pub(crate) fn listed_gpu(tool: &Tool, work: &Path) -> Result<(Gpu, device::Listed)> {
    let gpu = device::find(Path::new("/"))?;
    let mut cmd = sandbox_with_masks(work, &[], &[], Some(&gpu))?;
    let log = output(tool, cmd.arg(tool.path()).arg("--list-devices"), work)?;
    let listed = device::listed(&log).context(
        "llama-server reports no ROCm device; it needs a ROCm build and its libraries in BREWERY_GPU_LIBRARIES",
    )?;
    Ok((gpu, listed))
}

pub(crate) fn check_revision(tool: &Tool, work: &Path, threads: usize) -> Result<()> {
    let mut cmd = sandbox(work, &[])?;
    crate::child_budget(&mut cmd, threads);
    let log = output(tool, cmd.arg(tool.path()).arg("--version"), work)?;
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

pub(crate) fn probe(work: &Path) -> Result<String> {
    stage_corpus(work, None)?;
    let tool = Tool::pinned(work, TOOL, TOOL_PIN, "llama-perplexity", "llama-perplexity")
        .with_context(|| format!("{TOOL_PIN} does not match the configured executable"))?;
    check_revision(&tool, work, 1).with_context(|| {
        format!(
            "{} or the pinned llama-perplexity is unusable",
            brewery_worker::runtime_eval::OFFLINE_SYSTEM_LIBRARIES
        )
    })?;
    let mut command = sandbox(work, &[])?;
    let (out, _) = tool
        .capture_for(
            command
                .arg(tool.path())
                .arg("--brewery-measurement-version"),
            work,
            Duration::from_secs(5),
        )
        .context("the pinned llama-perplexity needs the Brewery measurement patch")?;
    ensure!(
        out == b"brewery.llama.measurement.v1\n",
        "invalid llama-perplexity measurement protocol"
    );
    Ok(tool.sha)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_gpu_sandbox_gets_the_gpu_and_the_network_stays_off() {
        let host = tempfile::tempdir().unwrap();
        let root = host.path();
        let nodes = root.join("sys/devices/virtual/kfd/kfd/topology/nodes/1");
        fs::create_dir_all(&nodes).unwrap();
        fs::write(
            nodes.join("properties"),
            "simd_count 8\ndrm_render_minor 128\nlocal_mem_size 0\n",
        )
        .unwrap();
        fs::create_dir_all(root.join("dev/dri")).unwrap();
        fs::write(root.join("dev/kfd"), "").unwrap();
        fs::write(root.join("dev/dri/renderD128"), "").unwrap();
        fs::create_dir_all(root.join("sys/class/drm/renderD128/device")).unwrap();
        let gpu = device::find(root).unwrap();
        let library = root.join("libfixture.so");
        fs::write(&library, "").unwrap();
        let rocm = root.join("rocm");
        fs::create_dir(&rocm).unwrap();
        let described = |gpu| {
            let cmd = bwrap(
                library.to_str().unwrap(),
                rocm.to_str().unwrap(),
                root,
                &[],
                &[],
                gpu,
            )
            .unwrap();
            let args: Vec<_> = cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            let hidden: Vec<_> = cmd
                .get_envs()
                .filter_map(|(key, value)| {
                    let key = key.to_string_lossy().into_owned();
                    (key.ends_with("VISIBLE_DEVICES") && value == Some("".as_ref())).then_some(key)
                })
                .collect();
            (args.join(" "), hidden)
        };
        let (cpu, hidden) = described(None);
        assert!(!cpu.contains("kfd") && !cpu.contains("/sys"), "{cpu}");
        // Only a GPU sandbox gets the GPU libraries: no other job sees them.
        let folder = format!("--ro-bind {} {}", rocm.display(), rocm.display());
        assert!(!cpu.contains(&folder), "{cpu}");
        assert_eq!(hidden.len(), 4, "{hidden:?}");
        let (with, hidden) = described(Some(&gpu));
        let at = |path: &str| root.join(path).display().to_string();
        for bind in [
            ["--dev-bind", "dev/kfd"],
            ["--dev-bind", "dev/dri/renderD128"],
            ["--ro-bind", "sys/devices/virtual/kfd"],
            ["--ro-bind", "sys/dev/char"],
        ] {
            let wanted = format!("{} {} {}", bind[0], at(bind[1]), at(bind[1]));
            assert!(with.contains(&wanted), "{wanted} in {with}");
        }
        assert!(with.contains(&folder), "{with}");
        // A file that is bound again must not hide inside the bound folder.
        assert!(with.find(&folder) > with.find("libfixture.so"), "{with}");
        for closed in [
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--dev /dev",
        ] {
            assert!(with.contains(closed), "{closed}");
        }
        assert!(!with.contains("--share-net"), "{with}");
        // HIP also reads CUDA_VISIBLE_DEVICES.
        assert_eq!(hidden, ["GGML_VK_VISIBLE_DEVICES"]);
    }
}
