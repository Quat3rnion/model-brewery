use super::*;
use std::{
    io::{Read, Seek, SeekFrom},
    process::ExitStatus,
    time::{SystemTime, UNIX_EPOCH},
};

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

// Read only complete lines from a bounded tail. The engine keeps writing to a
// private regular file; status never adds a pipe or holds the state lock.
fn tail(base: &Path) -> Option<String> {
    let mut f = File::open(base.join("engine-stderr.log")).ok()?;
    let start = f.metadata().ok()?.len().saturating_sub(16 * 1024);
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut b = Vec::new();
    f.take(16 * 1024).read_to_end(&mut b).ok()?;
    let b = if start > 0 {
        b.get(b.iter().position(|c| *c == b'\n')? + 1..)?
    } else {
        &b
    };
    Some(String::from_utf8_lossy(b).into_owned())
}

/// The job started through the GPU queue.
pub const GPU_QUEUED: &str = "gpu-queued";
/// The queue admitted it: the engine started.
pub const ADMITTED: &str = "admitted";

pub fn live(base: &Path, kind: &str, admission: bool, started: u64) -> String {
    if base.join(GPU_QUEUED).exists() && !base.join(ADMITTED).exists() {
        return format!(
            "Waiting for the GPU queue ({}s elapsed)",
            now().saturating_sub(started)
        );
    }
    let log = tail(base).unwrap_or_default();
    let known = log.split_inclusive('\n').rev().find_map(|line| {
        let line = line.strip_suffix('\n')?.trim_end_matches('\r');
        Some(match line {
            "brewery-engine: tracing left" | "brewery-engine: tracing reference" => {
                "Tracing reference model"
            }
            "brewery-engine: tracing right" => "Tracing second model",
            "gpu-thermal-run: waiting for shared GPU batch lock" => "Waiting for GPU batch lock",
            "gpu-thermal-run: admission-only; running command is NOT thermally paused"
            | "gpu-thermal-run: thermal gate reopened" => stage(kind),
            line if line.starts_with("gpu-thermal-run: waiting for thermal gate: ") => {
                "Waiting for thermal admission"
            }
            line if line.starts_with("resource-queue: ticket ") && line.contains(": waiting,") => {
                "Waiting for GPU reservation"
            }
            line if line.starts_with("resource-queue: ticket ")
                && line.ends_with(": granted, running") =>
            {
                stage(kind)
            }
            _ => return None,
        })
    });
    let stage = known.unwrap_or_else(|| {
        if admission && log.is_empty() {
            "Starting admission wrapper"
        } else {
            stage(kind)
        }
    });
    format!("{stage} ({}s elapsed)", now().saturating_sub(started))
}

fn stage(kind: &str) -> &'static str {
    match kind {
        "compare" => "Comparing models",
        brewery_worker::trace::JOB => "Preparing CPU trace",
        brewery_worker::behavior_direction::JOB => "Fitting CPU behavior directions",
        brewery_worker::ablation_search::SCREEN | brewery_worker::ablation_search::hgn::JOB => {
            "Preparing CPU ablation screen"
        }
        brewery_worker::scratch_eval::GGUF => "Converting private BF16 GGUF",
        brewery_worker::scratch_eval::CHECKS => "Preparing CPU scratch checks",
        brewery_worker::judge::JOB => "Generating and judging answers",
        brewery_worker::neuron_score::JOB => "Scoring neurons",
        brewery_worker::hgn_checks::JOB => "Checking stored HGN writers and CPU forward",
        brewery_worker::locate_edit::JOB => "Computing locate-then-edit factors",
        brewery_worker::contrastive_lora::JOB => "Running bounded contrastive LoRA training",
        "inspect" => "Inspecting model",
        "plan" => "Planning conversion",
        "convert" => "Converting model",
        "verify" => "Verifying model",
        brewery_worker::strata::INSPECT => "Inspecting STRATA metadata",
        brewery_worker::strata::VERIFY => "Verifying STRATA structure",
        "generate" => "Generating response",
        "evaluate" => "Evaluating model",
        "baseline" => "Running baseline",
        brewery_worker::weight_source::PREPARE => "Preparing weights",
        "hf_download" => "Preparing Hugging Face download",
        "hf_register" => "Verifying Hugging Face snapshot",
        "publish_hf" => "Preparing Hugging Face publication",
        brewery_worker::qsa::JOB => "Training QSA indexers",
        brewery_worker::weight_source::scratch::lora::JOB => "Exporting LoRA adapter",
        _ => "Running engine",
    }
}

/// The reasons of a failed answer check that are safe to show: fixed texts, and
/// the memory figures of the engine, which hold no path.
fn answer_failure(log: &str) -> Option<&str> {
    let detail = log
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix("brewery-engine: "))?;
    if detail.starts_with("not enough memory: ") {
        Some(detail)
    } else if detail.starts_with("the helper gave no device receipt") {
        Some(
            "GPU answers need a device receipt; install the current brewery-runtime-eval.py and set its SHA-256",
        )
    } else if detail.starts_with("the model did not run on ") {
        Some(
            "The model did not run with its weights on the GPU; check the GPU libraries and memory",
        )
    } else if detail.starts_with("the GPU cannot run TQ1_0 or TQ2_0 weights") {
        Some(detail)
    } else if detail.starts_with(brewery_worker::device::CHANGED) {
        // The names of the GPU only.
        Some(detail)
    } else if detail.starts_with("the model run on gpu: ") {
        Some("The model run failed on the GPU; inspect the private worker log")
    } else {
        None
    }
}

pub fn engine_exit(base: &Path, status: ExitStatus) -> String {
    let text = tail(base).unwrap_or_default();
    if let Some(reason) = answer_failure(&text) {
        return format!("{reason} ({status}; engine-stderr.log)");
    }
    let log = text.to_ascii_lowercase();
    let action = if log.lines().any(|s| {
        (s.starts_with("cuda error:")
            || s.starts_with("ggml_cuda")
            || s.starts_with("cuda runtime error"))
            && (s.contains("out of memory") || s.contains("cudaerrormemoryallocation"))
    }) {
        "CUDA out of memory; check free GPU memory or use a smaller job"
    } else if log.contains("cuda backend unavailable:") {
        "CUDA backend unavailable; check that the worker has a visible CUDA GPU"
    } else if log.contains("rocm backend unavailable:") {
        "ROCm backend unavailable; check that the worker has a visible ROCm GPU"
    } else if log.lines().any(|s| {
        s.starts_with("gpu-thermal-run:")
            && (s.contains("permission denied") || s.contains("scope") || s.contains("lock"))
    }) || (log.contains("resource-queue:")
        && (status.code() == Some(75) || !log.contains(": granted, running")))
    {
        "GPU admission failed; check the worker admission lock and scope"
    } else if log.contains("no space left on device") || log.contains("disk quota exceeded") {
        "Worker disk space exhausted; check free space and cache"
    } else if log.contains("error while loading shared libraries:") {
        "Native tool could not load a shared library; check worker runtime dependencies"
    } else if log
        .lines()
        .any(|s| s.starts_with("brewery-engine: llama-server sha-256 mismatch")
            || s.starts_with("brewery-engine: staged llama-server sha-256 mismatch"))
    {
        "GGUF inference is unavailable: BREWERY_GGUF_LLAMA_SERVER_SHA256 does not match the configured executable"
    } else if log.lines().any(|s| {
        s == "installed hf runtime record sha-256 mismatch"
            || s.starts_with("brewery-engine: brewery_hf_runtime_records_sha256: installed hf runtime record sha-256 mismatch:")
            || (s.starts_with("brewery-engine: offline tool failed (")
                && s.ends_with("): installed hf runtime record sha-256 mismatch"))
    }) {
        "HF inference is unavailable: the installed runtime does not match BREWERY_HF_RUNTIME_RECORDS_SHA256"
    } else if let Some(pin_var) = hash_pin_mismatch_var(&text) {
        return format!(
            "Pinned tool or runtime SHA-256 mismatch: check {pin_var} in worker configuration ({status}; engine-stderr.log)"
        );
    } else if log
        .lines()
        .any(|s| s.starts_with("brewery-engine: weight_source_changed:"))
    {
        return format!(
            "{}: the source differs from its preparation record ({status})",
            weight_source::SOURCE_CHANGED
        );
    } else if log
        .lines()
        .any(|s| s == "brewery-engine: visual weight source sha-256 changed")
    {
        "The model source has a new SHA-256 since this view was opened. Reload the page and open the tensor again"
    } else if log.lines().any(|s| s.starts_with("bf16-to-hgn: config ")) {
        "Converter rejected model configuration; check the input model and converter support"
    } else {
        [
        ("hub refused access; check the token and the repository access", "Hub refused access; check the token and the repository access"),
        ("hub repository, revision or file was not found", "Hub repository, revision or file was not found"),
        ("hub rate limit reached; retry later", "Hub rate limit reached; retry later"),
        ("hub repository or file moved; use its current name", "Hub repository or file moved; use its current name"),
        ("hub server error; retry later", "Hub server error; retry later"),
        ("hub metadata request failed: cannot reach the hub", "Hub metadata request failed: cannot reach the Hub"),
        ("hub did not identify an accessible immutable public model", "Hub did not identify an accessible immutable public model"),
        ("requested model file or snapshot was not found", "Requested model file or snapshot was not found on the Hub"),
        ("insufficient target disk for download", "Insufficient target disk space for Hugging Face download"),
        ("model exceeds configured download size", "Model exceeds the configured Hugging Face download size limit"),
        ("hugging face download stalled", "Hugging Face download stalled"),
        ("hugging face download deadline exceeded", "Hugging Face download deadline exceeded"),
        ("download checksum or size did not match the pinned hub inventory", "Download checksum or size did not match the pinned Hub inventory"),
        ("hfr native xet transfer or verification failed", "Hugging Face Xet transfer or verification failed; inspect engine-stderr.log"),
        ("hfr range transfer or verification failed", "Hugging Face range transfer or verification failed; inspect engine-stderr.log"),
        ("gguf quantizer reported a fallback or missing importance matrix", "GGUF quantizer reported a fallback quantization or missing importance matrix; provide an imatrix or choose a supported quant type"),
        ("rocmfpx quantizer sha-256 mismatch", "ROCmFPX quantizer SHA-256 mismatch: BREWERY_GGUF_ROCMFPX_SHA256 does not match the configured executable"),
        ("staged rocmfpx quantizer sha-256 mismatch", "ROCmFPX quantizer SHA-256 mismatch: BREWERY_GGUF_ROCMFPX_SHA256 does not match the configured executable"),
        ("llama-perplexity sha-256 mismatch", "GGUF quality tool SHA-256 mismatch: BREWERY_GGUF_PERPLEXITY_SHA256 does not match the configured executable"),
        ("staged llama-perplexity sha-256 mismatch", "GGUF quality tool SHA-256 mismatch: BREWERY_GGUF_PERPLEXITY_SHA256 does not match the configured executable"),
        ("llama-imatrix sha-256 mismatch", "imatrix tool SHA-256 mismatch: BREWERY_QWEN4_IMATRIX_SHA256 does not match the configured executable"),
        ("staged llama-imatrix sha-256 mismatch", "imatrix tool SHA-256 mismatch: BREWERY_QWEN4_IMATRIX_SHA256 does not match the configured executable"),
        ("qwen4 quantizer sha-256 mismatch", "Qwen4 quantizer SHA-256 mismatch: BREWERY_QWEN4_QUANTIZER_SHA256 does not match the configured executable"),
        ("staged qwen4 quantizer sha-256 mismatch", "Qwen4 quantizer SHA-256 mismatch: BREWERY_QWEN4_QUANTIZER_SHA256 does not match the configured executable"),
        ("scratch checks runner sha-256 mismatch", "Scratch checks runner SHA-256 mismatch: BREWERY_SCRATCH_CHECKS_RUNNER_SHA256 does not match the configured executable"),
        ("hgn trace python sha-256 mismatch", "HGN trace Python SHA-256 mismatch: BREWERY_HGN_TRACE_PYTHON_SHA256 does not match the configured executable"),
        ("sensitivity runtime manifest sha-256 mismatch", "Sensitivity runtime manifest SHA-256 mismatch: BREWERY_LANTERNFISH_SENSITIVITY_MANIFEST_SHA256 does not match the configured manifest"),
        ("neuron score: the device is gpu", "Neuron scores: the GPU cannot be used; check the Qwen4 ROCm runtime and the GPU, or set Device for model work to CPU"),
        ("neuron score: not enough gpu memory", "Neuron scores: not enough GPU memory; free memory or set Device for model work to CPU"),
        ("qwen4 rocm runtime is not configured", "Neuron scores on the GPU: set Qwen4 ROCm runtime for this worker"),
        ("qwen4 runtime lock sha-256 mismatch", "The Qwen4 runtime has another lock; install the Qwen4 runtime of this release"),
        ("neuron score: non-finite", "Neuron scores: non-finite statistics or loss"),
        ("neuron score: unsupported layout", "Neuron scores: unsupported layout; use dense BF16 or indexed Qwen4"),
        ("neuron score: cannot load", "Neuron scores: cannot load the checkpoint; check the model and its assets"),
        ("neuron score: cannot read", "Neuron scores: cannot read the checkpoint or compute scores"),
        ("neuron score: not enough memory", "Neuron scores: not enough memory; free RAM or narrow the layer band"),
        ("neuron score: the anchor", "Neuron scores: anchor and matched windows require tokenizer.json"),
        ("neuron score: the existing", "Neuron scores: the existing rotation list does not fit this model"),
        ("neuron score: the band", "Neuron scores: the band holds no layer"),
        ("strata header invalid", "STRATA header invalid"),
        ("strata manifest invalid", "STRATA manifest invalid"),
        ("strata tensor tables invalid", "STRATA tensor tables invalid"),
        ("strata expert directory invalid", "STRATA expert directory invalid"),
        ("strata section digest mismatch", "STRATA section digest mismatch"),
        ("strata whole-file sha-256 mismatch", "STRATA whole-file SHA-256 mismatch"),
        ("strata source changed", "STRATA source changed"),
    ].into_iter().find_map(|(prefix, message)| {
        log.lines().any(|line| line.strip_prefix("brewery-engine: ").is_some_and(|detail| {
            detail == prefix
                || (prefix.starts_with("neuron score:") && detail.starts_with(prefix))
                || detail.strip_prefix(prefix).is_some_and(|rest| rest.starts_with(": ") || rest.starts_with(" ("))
        })).then_some(message)
    })
        .unwrap_or("Native engine failed; inspect the private worker log")
    };
    format!("{action} ({status}; engine-stderr.log)")
}

/// Extract a validated `BREWERY_*_SHA256` environment variable name from an
/// engine SHA-256 mismatch line without echoing any path or value.
fn hash_pin_mismatch_var(text: &str) -> Option<&str> {
    for line in text.lines().rev() {
        let Some(detail) = line.strip_prefix("brewery-engine: ") else {
            continue;
        };
        if !detail.to_ascii_lowercase().contains("sha-256 mismatch") {
            continue;
        }
        for token in detail.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if token.starts_with("BREWERY_")
                && token.ends_with("_SHA256")
                && token.len() <= 64
                && token
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            {
                return Some(token);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt as _;

    #[test]
    fn a_refused_answer_check_says_why() {
        let dir = tempfile::tempdir().unwrap();
        let says = |line: &str| {
            fs::write(dir.path().join("engine-stderr.log"), format!("{line}\n")).unwrap();
            engine_exit(dir.path(), ExitStatus::from_raw(2 << 8))
        };
        // Figures only: the whole text is safe, and it names both memories.
        let memory = "not enough memory: the model needs about 9.0 GiB with one slot and the worker can give 3.0 GiB (free GTT 4.0 GiB, MemAvailable 5.0 GiB, reserve 2.0 GiB); lower cap_tokens, use a smaller GGUF or free memory";
        assert!(says(&format!("brewery-engine: {memory}")).starts_with(memory));
        let receipt = says(
            "brewery-engine: the helper gave no device receipt; install the current brewery-runtime-eval.py and set its SHA-256: open /private/receipt.json",
        );
        assert!(
            receipt.contains("install the current brewery-runtime-eval.py")
                && !receipt.contains("private"),
            "{receipt}"
        );
        let layers = says(
            "brewery-engine: the model did not run on ROCm0: llama-server reported device ROCm0 and layers Some([0, 29])",
        );
        assert!(
            layers.contains("did not run with its weights on the GPU"),
            "{layers}"
        );
        let ternary = "the GPU cannot run TQ1_0 or TQ2_0 weights; set Device for model work to CPU";
        assert!(says(&format!("brewery-engine: {ternary}")).starts_with(ternary));
        let run = says("brewery-engine: the model run on gpu: Radeon failed: /private/x");
        assert!(
            run.contains("The model run failed on the GPU") && !run.contains("/private"),
            "{run}"
        );
    }

    #[test]
    fn score_failures_do_not_echo_private_details() {
        let dir = tempfile::tempdir().unwrap();
        for reason in ["unsupported layout", "non-finite", "cannot load"] {
            fs::write(
                dir.path().join("engine-stderr.log"),
                format!("brewery-engine: neuron score: {reason}: /private/file\n"),
            )
            .unwrap();
            let message = engine_exit(dir.path(), ExitStatus::from_raw(2 << 8));
            assert!(
                message.contains(reason) && !message.contains("private"),
                "{message}"
            );
        }
    }

    #[test]
    fn a_score_that_cannot_use_the_gpu_says_so() {
        let dir = tempfile::tempdir().unwrap();
        for (line, says) in [
            (
                "The device changed since the search started: neuron scores ran on gpu: Test GPU",
                "neuron scores ran on gpu: Test GPU",
            ),
            (
                "neuron score: the device is gpu and the GPU cannot be used by the scoring runtime",
                "check the Qwen4 ROCm runtime",
            ),
            (
                "neuron score: not enough GPU memory; free memory or set Device for model work to CPU",
                "not enough GPU memory",
            ),
            (
                "Qwen4 ROCm runtime is not configured",
                "set Qwen4 ROCm runtime",
            ),
            (
                "Qwen4 runtime lock SHA-256 mismatch",
                "install the Qwen4 runtime of this release",
            ),
        ] {
            fs::write(
                dir.path().join("engine-stderr.log"),
                format!("brewery-engine: {line}\n"),
            )
            .unwrap();
            let message = engine_exit(dir.path(), ExitStatus::from_raw(2 << 8));
            assert!(message.contains(says), "{line}: {message}");
        }
    }

    #[test]
    fn a_view_of_an_older_source_version_says_what_to_do() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("engine-stderr.log"),
            "resource-queue: ticket build-1: granted, running\nbrewery-engine: visual weight source SHA-256 changed\n",
        )
        .unwrap();
        let text = engine_exit(dir.path(), ExitStatus::from_raw(2 << 8));
        assert!(text.contains("Reload the page"), "{text}");
        assert!(!text.contains("inspect the private worker log"), "{text}");
    }

    #[test]
    fn hub_gguf_fallback_and_pin_mismatch_errors_surface_actionably() {
        let dir = tempfile::tempdir().unwrap();
        let says = |line: &str| {
            fs::write(dir.path().join("engine-stderr.log"), format!("{line}\n")).unwrap();
            engine_exit(dir.path(), ExitStatus::from_raw(1 << 8))
        };
        for (line, expected) in [
            (
                "brewery-engine: Hub refused access; check the token and the repository access",
                "Hub refused access",
            ),
            (
                "brewery-engine: Hub repository, revision or file was not found",
                "was not found",
            ),
            (
                "brewery-engine: Hub rate limit reached; retry later",
                "rate limit reached",
            ),
            (
                "brewery-engine: GGUF quantizer reported a fallback or missing importance matrix: /private/tensor falling back to Q8_0",
                "provide an imatrix",
            ),
            (
                "brewery-engine: ROCmFPX quantizer SHA-256 mismatch",
                "BREWERY_GGUF_ROCMFPX_SHA256",
            ),
            (
                "brewery-engine: custom tool SHA-256 mismatch (BREWERY_TEST_TOOL_SHA256) at /private/bin",
                "BREWERY_TEST_TOOL_SHA256",
            ),
        ] {
            let msg = says(line);
            assert!(msg.contains(expected), "{line} -> {msg}");
            assert!(!msg.contains("/private"), "{line} -> {msg}");
            assert!(!msg.contains("Native engine failed"), "{line} -> {msg}");
        }
    }
}
