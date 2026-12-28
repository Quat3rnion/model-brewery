//! Judged answer checks: generate with the parent, then with the revision, then
//! (local judge) read the answers with a second pinned model. Each model is
//! its own helper run, so the tested model is unloaded before the judge loads.
use crate::gguf_conversion::inventory::{Model, Namespace};
use crate::{
    child_budget, child_threads, integrity, progress::Progress, runtime_eval::Runtime, Job,
};
use anyhow::{ensure, Context, Result};
use brewery_worker::{device, judge, scratch_eval::registered};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::mpsc,
    time::Duration,
};

/// The bytes of one helper reply file.
const RESULT_LIMIT: u64 = 256 << 20;
/// The answer rows that the worker moves into its private cache.
pub const ANSWERS: &str = "answers.json";

#[cfg(test)]
mod tests;

/// One helper run: a model, a request, and the progress phase with its number
/// of items. It returns the reply file.
type Helper<'a> = dyn FnMut(&Path, Value, &'static str, u64) -> Result<Value> + 'a;

/// The number of finished items that the helper keeps in its work directory.
/// The sandbox can write that directory, so a link or other content is no count.
fn read_count(work: &Path) -> Option<u64> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Count {
        done: u64,
    }
    let data = private_bytes(&work.join("counts.json"), 64, "count file").ok()?;
    serde_json::from_slice::<Count>(&data).ok().map(|c| c.done)
}

/// Do one helper run and show its count while it runs.
fn counted<T>(
    progress: &Progress,
    phase: &'static str,
    total: u64,
    work: &Path,
    run: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let mut step = progress.start(phase, "items", Some(total));
    let (stop, stopped) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || loop {
            let ended = stopped.recv_timeout(Duration::from_millis(500))
                != Err(mpsc::RecvTimeoutError::Timeout);
            // Each call also renews the time of the snapshot: one answer of a
            // large judge can take minutes.
            step.set_completed(read_count(work).unwrap_or(0).min(total));
            if ended {
                step.finish();
                break;
            }
        });
        let result = run();
        drop(stop);
        result
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Generation {
    prompt: String,
    prompt_ids: Vec<u32>,
    completion_ids: Vec<u32>,
    text: String,
    finish: judge::Finish,
}

struct Models<'a> {
    parent: &'a Path,
    child: &'a Path,
    /// The local judge and its identity.
    judge: Option<(&'a Path, String)>,
}

/// How a campaign check gets its stock (parent) side.
#[derive(Default)]
struct StockSide {
    /// Rows of an earlier run, verdicts included. They are not generated.
    rows: Option<Vec<judge::Row>>,
    /// The revision is the stock model: its rows are a copy.
    copy: bool,
}

fn check(
    options: &judge::Options,
    prompts: &[judge::Prompt],
    models: &Models<'_>,
    stock: StockSide,
    helper: &mut Helper<'_>,
) -> Result<judge::Stored> {
    let asked: Vec<_> = prompts
        .iter()
        .map(|p| json!({"system":p.system,"user":p.user}))
        .collect();
    let mut roles = vec![];
    if stock.rows.is_none() {
        roles.push((judge::Role::Parent, models.parent));
    }
    if !stock.copy {
        roles.push((judge::Role::Child, models.child));
    }
    let mut rows = stock.rows.unwrap_or_default();
    for (role, model) in roles {
        let reply = helper(
            model,
            json!({"kind":"answers","slots":options.slots.unwrap_or(1),"cap":options.cap_tokens,
                "prompts":asked}),
            match role {
                judge::Role::Parent => "answers_parent",
                judge::Role::Child => "answers_revision",
            },
            asked.len() as u64,
        )?;
        let generations: Vec<Generation> =
            serde_json::from_value(reply).map_err(|_| anyhow::anyhow!("invalid answer receipt"))?;
        ensure!(
            generations.len() == prompts.len()
                && generations
                    .iter()
                    .all(|g| g.completion_ids.len() <= options.cap_tokens as usize),
            "inference did not answer every prompt"
        );
        rows.extend(prompts.iter().zip(generations).map(|(p, g)| {
            judge::Row::new(
                p.side,
                role,
                p.index,
                p.system.clone(),
                p.user.clone(),
                &g.prompt,
                g.prompt_ids,
                g.completion_ids,
                &g.text,
                g.finish,
            )
        }));
    }
    let identity = match &models.judge {
        None => None,
        Some((model, identity)) => {
            let mut phase = "judge_answers";
            judge::judge_rows(&mut rows, true, |chats| {
                let reply = helper(
                    model,
                    json!({"kind":"chat","max_tokens":judge::LOCAL_JUDGE_TOKENS,
                        "slots":options.judge_slots.unwrap_or(1),"requests":chats}),
                    phase,
                    chats.len() as u64,
                )?;
                // Each later round has only the rows with an unusable reply.
                phase = "judge_corrections";
                // A thinking judge can leave its reasoning in the reply.
                let replies: Vec<String> = serde_json::from_value(reply)
                    .map_err(|_| anyhow::anyhow!("invalid judge receipt"))?;
                Ok(replies
                    .into_iter()
                    .map(|r| judge::split_reasoning("", &r).answer.unwrap_or_default())
                    .collect())
            })?;
            Some(identity.clone())
        }
    };
    if stock.copy {
        // Copied after the judge: the same answer has one verdict.
        let copies: Vec<_> = rows
            .iter()
            .map(|row| judge::Row {
                role: judge::Role::Child,
                ..row.clone()
            })
            .collect();
        rows.extend(copies);
    }
    Ok(judge::Stored {
        set: options.set.reported(),
        identity,
        separated: true,
        rows,
        pins: None,
    })
}

/// The rows of one registered partition or contrast split, after its digest,
/// schema, name and sizes are checked.
fn load_prompts(cache: &Path, set: &judge::SetRef) -> Result<Vec<judge::Prompt>> {
    if set.split.is_some() {
        return judge::contrast_prompts(cache, set);
    }
    let partition = cache.join(format!("{}.json", set.sha256));
    let data = private_bytes(
        &partition,
        registered::MAX_BYTES,
        "evaluation partition file",
    )?;
    ensure!(
        format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&data)) == set.sha256,
        "evaluation partition SHA-256 mismatch"
    );
    judge::prompts(&data, set)
}

/// MemAvailable and the reserve of the worker.
pub(crate) fn memory() -> Result<(u64, u64)> {
    let meminfo = fs::read_to_string("/proc/meminfo")?;
    let available = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|line| line.split_ascii_whitespace().next())
        .context("cannot determine MemAvailable")?
        .parse::<u64>()?
        .saturating_mul(1024);
    let reserve = env::var(judge::RAM_RESERVE)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    Ok((available, judge::DEFAULT_RAM_RESERVE.max(reserve)))
}

/// MemAvailable less the reserve of the worker.
pub(crate) fn available_memory() -> Result<u64> {
    let (available, reserve) = memory()?;
    Ok(available.saturating_sub(reserve))
}

/// The receipt that the helper writes beside its reply.
const RECEIPT: &str = "receipt.json";
const RECEIPT_PROTOCOL: u32 = 3;
/// The tables of the input layer. llama.cpp keeps that layer in CPU memory
/// with every offload request; `per_layer_token_embd` is the n-gram table of
/// Qwen4.
const CPU_INPUT: [&str; 4] = [
    "token_embd.weight",
    "token_embd.scale",
    "per_layer_token_embd.weight",
    "per_layer_token_embd.scale",
];
/// GGML types TQ1_0 and TQ2_0: the ROCm backend does not compute them.
const TERNARY: [u64; 2] = [34, 35];

/// Refuse models that a GPU run would compute on the CPU.
fn refuse_ternary(models: &[&Path]) -> Result<()> {
    for path in models {
        ensure!(
            !Model::open(path, Namespace::Stock)?
                .tensors
                .values()
                .any(|tensor| TERNARY.contains(&tensor.ty)),
            "the GPU cannot run TQ1_0 or TQ2_0 weights; set Device for model work to CPU"
        );
    }
    Ok(())
}

/// A GPU run counts only when the server that ran reported this device, all
/// layers on it, and weight buffers outside it that hold no more than the input
/// tables of `model`. Returns what stays in CPU memory. `--list-devices` says
/// nothing about a run, and the offload count only repeats the request.
fn check_receipt(work: &Path, gpu: Option<&str>, model: &Path) -> Result<Option<String>> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Receipt {
        protocol: u32,
        device: Option<String>,
        layers: Option<[u32; 2]>,
        #[serde(default)]
        buffers: Vec<(String, f64)>,
    }
    let Some(gpu) = gpu else {
        return Ok(None);
    };
    let receipt: Receipt = private_bytes(&work.join(RECEIPT), 4096, "device receipt")
        .and_then(|data| Ok(serde_json::from_slice(&data)?))
        .context(
            "the helper gave no device receipt; install the current brewery-runtime-eval.py and set its SHA-256",
        )?;
    ensure!(
        receipt.protocol == RECEIPT_PROTOCOL
            && receipt.device.as_deref() == Some(gpu)
            && receipt
                .layers
                .is_some_and(|[offloaded, all]| all > 0 && offloaded == all)
            && receipt
                .buffers
                .iter()
                .any(|(name, mib)| name == gpu && *mib > 0.0),
        "the model did not run on {gpu}: llama-server reported device {}, layers {:?} and buffers {:?}",
        receipt.device.as_deref().unwrap_or("none"),
        receipt.layers,
        receipt.buffers
    );
    let file = Model::open(model, Namespace::Stock)?;
    let mut names = Vec::new();
    let mut allowed = 0;
    for name in CPU_INPUT {
        if let Some(tensor) = file.tensors.get(name) {
            allowed += tensor.bytes(tensor.ty, Namespace::Stock)?;
            names.push(name);
        }
    }
    names.sort_unstable();
    let outside: f64 = receipt
        .buffers
        .iter()
        .filter(|(name, _)| name != gpu)
        .map(|(_, mib)| mib)
        .sum();
    // Alignment inside the mapped ranges.
    let allowed = allowed as f64 / f64::from(1 << 20);
    ensure!(
        outside <= allowed * 1.01 + 32.0,
        "the model did not run on {gpu}: {outside:.0} MiB of weights are in CPU memory, and only the input tables, {allowed:.0} MiB, may be"
    );
    Ok((outside > 0.0).then(|| format!("{outside:.0} MiB in CPU memory: {}", names.join(", "))))
}

/// The most slots of each model that a GPU run takes by itself.
const GPU_SLOTS: u32 = judge::MAX_SLOTS;
const GPU_JUDGE_SLOTS: u32 = judge::MAX_JUDGE_SLOTS;

/// Lower the slots until both tested models fit, and refuse when one slot of
/// a model does not fit. Only one model is loaded at a time. The judge gets its
/// own slots. Without a request, one CPU slot repeats tokens and a GPU takes
/// what its memory holds.
fn fit_memory(
    options: &judge::Options,
    tested: [&Path; 2],
    judge: Option<&Path>,
    threads: usize,
    gpu: bool,
    limit: &device::Limit,
) -> Result<judge::Options> {
    let memory = |path: &Path| -> Result<judge::ModelMemory> {
        Ok(judge::ModelMemory {
            file_bytes: fs::metadata(path)?.len(),
            kv_bytes_per_token: crate::gguf::kv_bytes_per_token(path)?,
        })
    };
    let mut fitted = options.clone();
    let context = u64::from(options.cap_tokens) + judge::PROMPT_TOKENS;
    let mut slots = options.slots.unwrap_or(if gpu { GPU_SLOTS } else { 1 });
    for path in tested {
        slots = memory(path)?.slots(slots, context, limit)?;
    }
    // After its baseline, which names its device, a search keeps its slots:
    // for the reused stock answers, and for the final test.
    let pinned = options
        .stock
        .as_ref()
        .is_some_and(|s| s.run.is_some() || s.device.is_some());
    ensure!(
        !pinned || options.slots.is_none_or(|n| n == slots),
        "not enough memory: the search uses {} slots and only {slots} fit ({})",
        options.slots.unwrap_or(slots),
        limit.figures
    );
    fitted.slots = Some(slots);
    if let Some(path) = judge {
        let wanted = options.judge_slots.unwrap_or_else(|| {
            if gpu {
                GPU_JUDGE_SLOTS
            } else {
                judge::default_judge_slots(threads)
            }
        });
        fitted.judge_slots = Some(memory(path)?.slots(wanted, judge::JUDGE_CONTEXT, limit)?);
    }
    Ok(fitted)
}

/// The memory that the run may use on its device, less the reserve.
fn memory_limit(choice: &device::Choice) -> Result<device::Limit> {
    let (available, reserve) = memory()?;
    match &choice.gpu {
        Some((gpu, _)) => gpu.limit(available, reserve),
        None => {
            let gib = |bytes: u64| bytes as f64 / f64::from(1 << 30);
            Ok(device::Limit {
                bytes: available.saturating_sub(reserve),
                figures: format!(
                    "MemAvailable {:.1} GiB, reserve {:.1} GiB",
                    gib(available),
                    gib(reserve)
                ),
            })
        }
    }
}

fn private_bytes(path: &Path, limit: u64, what: &str) -> Result<Vec<u8>> {
    let meta = integrity::canonical(path)?;
    ensure!(meta.is_file() && meta.len() <= limit, "invalid {what}");
    let mut data = Vec::new();
    fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut data)?;
    ensure!(data.len() as u64 <= limit, "invalid {what}");
    Ok(data)
}

fn configured(key: &str) -> Result<PathBuf> {
    let path = env::var_os(key).with_context(|| format!("{key} is required"))?;
    let path = PathBuf::from(path);
    ensure!(path.is_absolute(), "{key} must be absolute");
    Ok(path)
}

pub fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let options = judge::Options::parse(&job.options)?;
    ensure!(
        job.prompt.is_none()
            && job.inputs.len() == 2
            && job.inputs.iter().all(|input| input.kind == "gguf"
                && input.sha256.is_some()
                && input.integrity_basis.is_none()
                && !cwd.starts_with(&input.path)
                && integrity::canonical(&input.path).is_ok_and(|m| m.is_file())),
        "an answer check needs the parent GGUF and the revision GGUF"
    );
    let prompts = load_prompts(&configured(registered::CACHE)?, &options.set)?;
    let judge_model = (options.judge == judge::JudgeKind::Local)
        .then(|| -> Result<_> {
            let path = configured(judge::JUDGE)?;
            ensure!(
                integrity::canonical(&path)?.is_file(),
                "invalid judge model"
            );
            let (member, stamp) = integrity::file_digest(&path, "judge".into())?;
            ensure!(
                env::var(judge::JUDGE_PIN).as_deref() == Ok(member.sha256.as_str()),
                "{} does not match its configured file",
                judge::JUDGE_PIN
            );
            Ok((path, member.sha256, stamp))
        })
        .transpose()?;
    let ids = integrity::check_inputs(&job.inputs, progress)?;
    ensure!(
        ids.iter().all(|id| id.files.len() == 1),
        "answer checks need single-file GGUF models"
    );
    if let Some((_, sha, _)) = &judge_model {
        ensure!(
            ids.iter().all(|id| &id.sha256 != sha),
            "the judge must not be a model under test"
        );
    }
    let threads = child_threads(None)?;
    let scratch = tempfile::Builder::new()
        .prefix(".answer-check-")
        .tempdir_in(cwd)?;
    let runtime_dir = scratch.path().join("runtime");
    fs::create_dir(&runtime_dir)?;
    let runtime = Runtime::prepare("gguf", &runtime_dir)?;
    let server = runtime.server().context("missing llama-server")?;
    let wanted = device::required(
        crate::runtime_eval::device_setting()?,
        options.stock.as_ref().and_then(|s| s.device.as_deref()),
    )?;
    let choice = runtime.device(&runtime_dir, wanted)?;
    let gpu = choice.gpu.as_ref().map(|(gpu, _)| gpu);
    if gpu.is_some() {
        let mut models = vec![job.inputs[0].path.as_path(), &job.inputs[1].path];
        models.extend(judge_model.as_ref().map(|(path, _, _)| path.as_path()));
        refuse_ternary(&models)?;
    }
    let options = fit_memory(
        &options,
        [&job.inputs[0].path, &job.inputs[1].path],
        judge_model.as_ref().map(|(path, _, _)| path.as_path()),
        threads,
        gpu.is_some(),
        &memory_limit(&choice)?,
    )?;
    let slots = options.slots.unwrap_or(1);
    let revision = brewery_worker::gguf_quality::REVISION;
    let mut run = 0;
    let mut cpu_memory = Vec::new();
    let mut helper = |model: &Path, mut request: Value, phase, total| -> Result<Value> {
        run += 1;
        let work = scratch.path().join(format!("run-{run}"));
        fs::create_dir(&work)?;
        request["format"] = json!("gguf");
        request["model"] = json!(model);
        request["threads"] = json!(threads);
        request["server"] = json!(server.0);
        request["device"] = json!(choice.gpu.as_ref().map(|(_, id)| id));
        crate::write_json(&work.join("request.json"), &request)?;
        // The sandbox sees this run, the pinned helper and server copies of
        // `runtime_dir`, and the one model.
        let mut command =
            runtime.command_on(&work, &[runtime_dir.clone(), model.to_owned()], gpu)?;
        child_budget(&mut command, threads);
        counted(progress, phase, total, &work, || {
            runtime.capture(&mut command, &work)
        })
        .with_context(|| format!("the model run on {} failed", choice.record))?;
        let gpu_id = choice.gpu.as_ref().map(|(_, id)| id.as_str());
        if let Some(stays) = check_receipt(&work, gpu_id, model)? {
            let stays = format!("{phase}: {stays}");
            eprintln!("brewery-engine: {stays}");
            cpu_memory.push(stays);
        }
        let data = private_bytes(&work.join("result.json"), RESULT_LIMIT, "inference reply")?;
        fs::remove_dir_all(&work)?;
        serde_json::from_slice(&data).map_err(|_| anyhow::anyhow!("invalid inference receipt"))
    };
    let identity = judge_model
        .as_ref()
        .map(|(_, sha, _)| judge::local_identity(sha, revision));
    let mut side = StockSide::default();
    let pins = options.stock.as_ref().map(|stock| judge::Pins {
        model_sha256: stock.model_sha256.clone(),
        gguf_sha256: ids[0].sha256.clone(),
        set_sha256: options.set.sha256.clone(),
        split: options.set.split,
        first_row: options.set.first_row,
        rows_per_side: options.set.rows_per_side,
        cap_tokens: options.cap_tokens,
        slots,
        llama_server_sha256: server.1.to_owned(),
        runtime_revision: revision.into(),
        device: choice.record.clone(),
    });
    // A GPU does not repeat tokens: its check of the stock model against
    // itself generates both sides, so that the difference is measured.
    let same = ids[0].sha256 == ids[1].sha256;
    if let Some(pins) = &pins {
        side.copy = same && gpu.is_none();
        let earlier = cwd.join(judge::STOCK);
        if earlier.exists() {
            let data = private_bytes(&earlier, RESULT_LIMIT, "earlier run")?;
            let stored: judge::Stored = serde_json::from_slice(&data)
                .map_err(|_| anyhow::anyhow!("invalid earlier run"))?;
            side.rows = stored.stock_rows(pins, &prompts, identity.as_deref());
            fs::remove_file(&earlier)?;
        }
    }
    let stock_reused = side.rows.is_some();
    let models = Models {
        parent: &job.inputs[0].path,
        child: &job.inputs[1].path,
        judge: judge_model
            .as_ref()
            .zip(identity.clone())
            .map(|((path, _, _), identity)| (path.as_path(), identity)),
    };
    let mut stored = check(&options, &prompts, &models, side, &mut helper)?;
    stored.pins = pins;
    for id in &ids {
        id.check()?;
    }
    if let Some((path, _, stamp)) = &judge_model {
        stamp.check(path)?;
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(cwd.join(ANSWERS))?;
    file.write_all(&serde_json::to_vec(&stored)?)?;
    file.sync_all()?;
    let noise = (stored.pins.is_some() && gpu.is_some() && same && stored.identity.is_some())
        .then(|| judge::noise(&stored.rows));
    let report = stored.identity.as_ref().map(|identity| judge::Report {
        device: Some(choice.record.clone()),
        ..judge::report(&stored.rows, identity, true, &stored.set)
    });
    Ok(serde_json::to_value(judge::Outcome {
        kind: judge::JOB.into(),
        parent_gguf_sha256: ids[0].sha256.clone(),
        revision_gguf_sha256: ids[1].sha256.clone(),
        set_sha256: options.set.sha256.clone(),
        cap_tokens: options.cap_tokens,
        slots,
        judge_slots: options.judge_slots,
        runtime_revision: revision.into(),
        llama_server_sha256: server.1.to_owned(),
        answers_sha256: judge::answers_digest(&stored.rows),
        rows: stored.rows.len(),
        judge_rows: stored.rows.iter().filter(|r| !r.no_answer()).count(),
        judge_sha256: judge_model.as_ref().map(|(_, sha, _)| sha.clone()),
        report,
        release_qualified: false,
        stock_reused,
        runaway_overlap: stored
            .pins
            .as_ref()
            .map_or(0, |_| judge::runaway_overlap(&stored.rows)),
        device: choice.record.clone(),
        queued_secs: 0,
        cpu_memory,
        noise,
    })?)
}
