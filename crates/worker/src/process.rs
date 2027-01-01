use super::*;
use brewery_worker::device::{self, Device};
use std::{
    io::Read,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::process::CommandExt,
    },
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

const LOCK_FD: &str = "BREWERY_SUPERVISOR_LOCK_FD";
/// A descendant can still be exiting when the engine has already ended.
const EXIT_GRACE: Duration = Duration::from_secs(5);
/// Maximum time to wait after SIGKILL for unkillable (e.g. D-state) processes
/// before recording terminal state and releasing supervisor locks.
const UNKILLABLE_GRACE: Duration = Duration::from_secs(30);
/// Consecutive unreadable state polls (100 ms each) before the engine stops.
const STATE_READ_FAILURES: u32 = 50;
const DEVICE_PROBE_LIMIT: Duration = Duration::from_secs(60);
/// How long the GPU queue lets a job wait, in seconds.
const GPU_QUEUE_WAIT: u64 = 7200;
/// The worker's own end of that wait: the queue did not keep its limit.
const ADMISSION_LIMIT: Duration = Duration::from_secs(GPU_QUEUE_WAIT + 300);
const SCORE_LIMIT: Duration = Duration::from_secs(6 * 3600);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopAction {
    Term,
    Kill,
    Abandon,
}

fn stop_action(elapsed: Duration, grace: Duration, unkillable_grace: Duration) -> StopAction {
    if elapsed < grace {
        StopAction::Term
    } else if elapsed < grace.saturating_add(unkillable_grace) {
        StopAction::Kill
    } else {
        StopAction::Abandon
    }
}

type StateStamp = (u64, u64, u64, i64, i64, i64, i64);

fn state_stamp(path: &Path) -> std::io::Result<StateStamp> {
    let m = fs::metadata(path)?;
    Ok((
        m.dev(),
        m.ino(),
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    ))
}

/// Why a running job has to stop now. A job that still waits for admission has
/// only the limit of that wait; the others start when it is admitted.
fn run_limit(
    scoring: bool,
    waiting: bool,
    since_start: Duration,
    since_admitted: Duration,
    deadline: Duration,
) -> Option<String> {
    if waiting {
        (since_start >= ADMISSION_LIMIT).then(|| {
            format!(
                "The job waited {} s for the GPU queue and was not admitted",
                ADMISSION_LIMIT.as_secs()
            )
        })
    } else if scoring && since_admitted >= SCORE_LIMIT {
        Some("Qwen4 direction exceeded its six-hour runtime limit".to_owned())
    } else {
        (since_admitted >= deadline).then(|| {
            format!(
                "Engine exceeded the worker deadline of {} s (engine_deadline_secs)",
                deadline.as_secs()
            )
        })
    }
}

/// What the engine of an answer check gets from the worker environment.
const ANSWER_KEYS: &[&str] = &[
    runtime_eval::HELPER,
    runtime_eval::HELPER_PIN,
    runtime_eval::PYTHON,
    runtime_eval::PYTHON_PIN,
    runtime_eval::LLAMA,
    runtime_eval::LLAMA_PIN,
    runtime_eval::OFFLINE_SYSTEM_LIBRARIES,
    runtime_eval::OFFLINE_PYTHON_STDLIB,
    device::LIBRARIES,
    judge::JUDGE,
    judge::JUDGE_PIN,
    scratch_eval::registered::CACHE,
];

/// The device of one answer check, `cpu` or `gpu: name`. The pinned engine
/// asks `llama-server` from inside its sandbox; listing devices loads no model.
/// Without approved GPU libraries and without a request for the GPU, the CPU
/// serves.
fn probe_device(
    cfg: &Config,
    wanted: Option<Device>,
    work: &Path,
    cancelled: impl Fn() -> bool,
) -> Result<String> {
    let env = &cfg.engine_env;
    let libraries = env.get(device::LIBRARIES).is_some_and(|l| !l.is_empty());
    if wanted == Some(Device::Cpu) || wanted.is_none() && !libraries {
        return Ok(device::CPU.into());
    }
    let mut probe = Command::new(&cfg.engine);
    probe
        .arg("--answer-device")
        .current_dir(work)
        .stdin(Stdio::null())
        .env_clear()
        .envs(
            ANSWER_KEYS
                .iter()
                .filter_map(|key| env.get(*key).map(|value| (*key, value))),
        );
    if let Some(wanted) = wanted {
        probe.env(device::SETTING, wanted.name());
    }
    let (stdout, stderr) = (work.join("device.json"), work.join("device.log"));
    probe
        .stdout(File::create(&stdout)?)
        .stderr(File::create(&stderr)?);
    supervised::isolate(&mut probe);
    let mut child = probe.spawn()?;
    let started = Instant::now();
    // Listing devices loads no model; hashing the pinned files is all the work.
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        let stop = cancelled();
        if stop || started.elapsed() >= DEVICE_PROBE_LIMIT {
            supervised::signal_group(child.id(), libc::SIGKILL);
            child.wait()?;
            ensure!(!stop, "cancel requested");
            bail!(
                "the device probe did not end in {} s",
                DEVICE_PROBE_LIMIT.as_secs()
            );
        }
        thread::sleep(Duration::from_millis(50));
    };
    let reason = fs::read_to_string(&stderr).unwrap_or_default();
    ensure!(
        status.success(),
        "{}",
        reason.lines().last().unwrap_or("the device probe failed")
    );
    let mut reply = Vec::new();
    File::open(&stdout)?.take(4096).read_to_end(&mut reply)?;
    fs::remove_file(stdout)?;
    fs::remove_file(stderr)?;
    let reply: Value = serde_json::from_slice(&reply).context("invalid device probe")?;
    reply["device"]
        .as_str()
        .map(str::to_owned)
        .context("invalid device probe")
}

fn setting_of(cfg: &Config) -> Result<Option<Device>> {
    Device::parse(cfg.engine_env.get(device::SETTING).map(String::as_str))
}

fn answer_device(w: &Worker, id: &str, job: &Job, work: &Path) -> Result<Device> {
    let options = judge::Options::parse(&job.options)?;
    let wanted = device::required(
        setting_of(&w.cfg)?,
        options.stock.as_ref().and_then(|s| s.device.as_deref()),
    )?;
    probe_device(&w.cfg, wanted, work, || {
        stop_requested() || w.require(id).is_ok_and(|r| r.cancel)
    })
    .map(|record| Device::of(&record))
}

/// The device of one neuron score run. The GPU needs the ROCm runtime;
/// without a setting and a pin, it serves when that runtime and a GPU are
/// there. A run that must use the GPU never takes the CPU.
fn score_device(cfg: &Config, job: &Job) -> Result<Device> {
    let options = neuron_score::Options::parse(&job.options)?;
    let wanted = device::required(setting_of(cfg)?, options.device.as_deref())?;
    let runtime = cfg
        .engine_env
        .get(qwen4_direction::ROCM_RUNTIME_ENV)
        .is_some_and(|p| Path::new(p).is_absolute());
    match wanted {
        Some(Device::Cpu) => Ok(Device::Cpu),
        Some(Device::Gpu) => {
            ensure!(
                runtime,
                "neuron scores on the GPU need the Qwen4 ROCm runtime: set {} for this worker or set Device for model work to CPU",
                qwen4_direction::ROCM_RUNTIME_ENV
            );
            Ok(Device::Gpu)
        }
        None if runtime && device::find(Path::new("/")).is_ok() => Ok(Device::Gpu),
        None => Ok(Device::Cpu),
    }
}

/// Add to a settings check the device that answers of these settings would run
/// on. It is absent for a worker without the answer runtime, and when a
/// requested GPU cannot be used.
pub fn resolve_device(cfg: &Config, effective: &mut worker_settings::Effective) {
    if ![runtime_eval::HELPER, runtime_eval::LLAMA]
        .iter()
        .all(|key| cfg.engine_env.contains_key(*key))
    {
        return;
    }
    let resolved = tempfile::tempdir()
        .map_err(anyhow::Error::from)
        .and_then(|work| probe_device(cfg, setting_of(cfg)?, work.path(), || false));
    if let Ok(record) = resolved {
        effective.values.insert(
            "answer_device_resolved".into(),
            worker_settings::EffectiveValue {
                value: json!(record),
                source: worker_settings::Source::Baseline,
            },
        );
    }
}

/// What reserves the GPU of this host for one job. The worker owns this
/// admission: nothing holds the `gpu` resource around a job.
struct Reservation {
    program: PathBuf,
    args: Vec<String>,
}

/// The GPU queue, else, on a worker with GPU libraries, the build queue
/// program or the admission wrapper.
fn gpu_reservation(w: &Worker, id: &str, on_gpu: bool) -> Option<Reservation> {
    let libraries = on_gpu
        || w.cfg
            .engine_env
            .get(device::LIBRARIES)
            .is_some_and(|l| !l.is_empty());
    let scoped = w.cfg.gpu_admission.as_ref();
    let queue = w
        .cfg
        .exl3_gpu_queue
        .as_ref()
        .or_else(|| scoped?.queue.as_ref())
        .or_else(|| {
            w.cfg
                .hf_gguf_build_queue
                .as_ref()
                .or_else(|| scoped?.build_queue.as_ref())
                .filter(|_| libraries)
        });
    if let Some(queue) = queue {
        let holder = format!("brewery-gpu-{}-{id}", std::process::id());
        return Some(Reservation {
            program: queue.clone(),
            args: [
                "run",
                "--resource",
                "gpu",
                "--exclusive",
                "--flock",
                "gpu",
                "--holder",
                &holder,
                "--purpose",
                "Brewery model work on the GPU",
                "--wait",
                &GPU_QUEUE_WAIT.to_string(),
                "--max-hold",
                "86400",
                "--",
            ]
            .map(str::to_owned)
            .to_vec(),
        });
    }
    let wrapper = w
        .cfg
        .admission
        .as_ref()
        .or_else(|| scoped?.wrapper.as_ref())
        .filter(|_| libraries)?;
    Some(Reservation {
        program: wrapper.clone(),
        args: vec!["--wait".into(), "--".into()],
    })
}

impl Reservation {
    /// The queue keeps the launch environment of the supervisor, which it
    /// needs to find its programs and its store. The engine gets only the
    /// environment of `engine`. `admitted` marks the end of the wait.
    fn command(&self, worker: &Path, engine: &Command, admitted: &Path) -> Command {
        let mut command = Command::new(&self.program);
        command.args(&self.args).args(["/usr/bin/env", "-i"]);
        for (key, value) in engine.get_envs() {
            if let Some(value) = value {
                let mut pair = key.to_owned();
                pair.push("=");
                pair.push(value);
                command.arg(pair);
            }
        }
        command
            .arg(worker)
            .arg("admitted")
            .arg(std::process::id().to_string())
            .arg(admitted)
            .arg(engine.get_program())
            .args(engine.get_args());
        command
    }
}

/// The admitted end of a queued job. The queue starts it in a session of its
/// own, which a dead supervisor or queue does not reach. So it watches the
/// queue process, a child of the supervisor, and ends the engine with it.
pub fn admitted(supervisor: u32, marker: &Path, engine: &[String]) -> Result<Option<Value>> {
    let mut queue = std::process::id();
    while ppid(queue).context("the supervisor of this job ended")? != supervisor {
        queue = ppid(queue)
            .filter(|pid| *pid > 1)
            .context("the supervisor of this job ended")?;
    }
    // Readable when the queue process has ended.
    let watched = unsafe { libc::syscall(libc::SYS_pidfd_open, queue, 0) };
    ensure!(watched >= 0, "cannot watch the GPU queue");
    let watched = unsafe { std::os::fd::OwnedFd::from_raw_fd(watched as i32) };
    ensure!(
        queue == std::process::id() || ppid(queue) == Some(supervisor),
        "the supervisor of this job ended"
    );
    let (program, args) = engine.split_first().context("no engine")?;
    File::create(marker)?;
    let parent = std::process::id() as libc::pid_t;
    let mut command = Command::new(program);
    command.args(args);
    // SAFETY: prctl and getppid are safe after fork.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0
                || libc::getppid() != parent
            {
                return Err(std::io::Error::other("the admitted process ended"));
            }
            Ok(())
        });
    }
    let mut child = command.spawn()?;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        let mut ended = libc::pollfd {
            fd: watched.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // When this process is the queue itself, it cannot have ended.
        if unsafe { libc::poll(&mut ended, 1, 100) } > 0 {
            child.kill()?;
            child.wait()?;
            std::process::exit(1);
        }
    };
    use std::os::unix::process::ExitStatusExt as _;
    std::process::exit(
        status
            .code()
            .unwrap_or_else(|| 128 + status.signal().unwrap_or(0)),
    )
}

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn request_stop(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

pub fn stop_requested() -> bool {
    STOP.load(Ordering::Relaxed)
}

pub fn detach(config: &Path, path: &Path, id: &str, claim: &File) -> Result<()> {
    let stderr = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path.join("supervisor.log"))?;
    let mut c = Command::new(env::current_exe()?);
    c.args(["supervise", id])
        .env("BREWERY_WORKER_CONFIG", config)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr);
    let lock = claim.as_raw_fd();
    c.env(LOCK_FD, lock.to_string());
    unsafe {
        c.pre_exec(move || {
            if libc::setsid() < 0 || libc::fcntl(lock, libc::F_SETFD, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            libc::signal(libc::SIGHUP, libc::SIG_IGN);
            Ok(())
        });
    }
    c.spawn()?;
    Ok(())
}

pub fn supervise(w: &Worker, id: &str) -> Result<()> {
    // Orphan grandchildren (including a setsid() child) reparent here, not to init.
    ensure!(
        unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) } == 0,
        "could not become child subreaper"
    );
    ensure!(
        Path::new("/proc/thread-self/children").exists(),
        "the worker kernel must list child processes (CONFIG_PROC_CHILDREN)"
    );
    let handler = request_stop as extern "C" fn(libc::c_int) as libc::sighandler_t;
    unsafe {
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
    }
    // Hold the supervisor lock until this process ends, but never give it to
    // an engine.
    let _claim = match env::var(LOCK_FD) {
        Ok(fd) => {
            let fd: i32 = fd.parse().context("invalid supervisor lock")?;
            ensure!(
                unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } == 0,
                "invalid supervisor lock"
            );
            // SAFETY: the supervisor has one thread here.
            unsafe { env::remove_var(LOCK_FD) };
            None
        }
        Err(_) => match w.claim_supervisor(id)? {
            Some(claim) => Some(claim),
            None => return Ok(()),
        },
    };
    let base = w.directory(id)?;
    let configured;
    let record = w.record(id)?;
    let job = record.as_ref().and_then(|r| r.job.as_ref());
    let (w, ready) = match record.as_ref().and_then(|r| r.snapshot.as_ref()) {
        Some(snapshot) => match w.configured(&snapshot.settings, job) {
            Ok(worker) => {
                configured = worker;
                (&configured, Ok(()))
            }
            // Never run a configured job without its settings.
            Err(error) => (w, Err(error)),
        },
        None => (w, Ok(())),
    };
    let job = match ready.and_then(|()| begin(w, id)) {
        Ok(Some(job)) => job,
        Ok(None) => return Ok(()),
        Err(error) => {
            // A job left queued here would be launched again without end.
            let _guard = w.state_lock()?;
            let mut r = w.require(id)?;
            if r.reply.state == "queued" {
                r.reply = Reply::error(public_error(&error));
                w.put(id, &r)?;
            }
            return Err(error);
        }
    };
    let download = job.kind == "hf_download";
    let hy4_encode = w.cfg.hy4_plan.as_ref().is_some_and(|p| p.encode.is_some());
    let held = if hy4_encode {
        hy4_encode_slot(w).map(Some)
    } else if download {
        download_lock(w, id).map(Some)
    } else {
        Ok(None)
    };
    let mut created_work = false;
    let result = match &held {
        // All waits are over: this is what starts now.
        Ok(_) => recheck(w, record.as_ref()).and_then(|fresh| {
            execute(
                fresh.as_ref().unwrap_or(w),
                id,
                &base,
                &job,
                &mut created_work,
            )
        }),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    };
    let mut _trace_lock = None;
    let result = result.and_then(|value| {
        if job.kind == trace::JOB {
            _trace_lock = Some(lock(&w.cfg.root.join("trace.lock"))?);
        }
        Ok(value)
    });
    let _guard = w.state_lock()?;
    let mut r = w.require(id)?;
    // The state lock orders cancellation against the durable terminal reply.
    let result = result.and_then(|value| {
        if !r.cancel {
            if download {
                publish_download(w, &base)?;
            } else if job.kind == trace::JOB {
                let request = trace::Request::worker(&job.options, job.prompt.as_deref())?;
                publish_trace(w, id, &base, request.retain_jobs)?;
            } else if job.kind == judge::JOB {
                publish_answers(w, id, &base, &job, &value)?;
            } else if job.kind == neuron_score::JOB {
                publish_scores(w, id, &base, &value, job.resources.disk_reserve_bytes)?;
            }
        }
        Ok(value)
    });
    if heretic::job(&job.kind)
        && (r.cancel || result.is_err())
        && let Some(runtime) = w.cfg.engine_env.get(heretic::RUNTIME)
        && let Err(error) = heretic::discard_run(&base.join("work"), Path::new(runtime))
    {
        eprintln!("Heretic run directory cleanup failed: {error}");
    }
    let private_work = if job.kind == weight_source::scratch::indexed::JOB {
        w.indexed_work(id)?
    } else if job.kind == weight_source::scratch::lora::JOB {
        w.lora_work(id)?
    } else {
        base.join("work")
    };
    // No work directory survives an unsuccessful job; logs and receipts stay.
    // A failed create_dir never gives this run ownership of existing output.
    if created_work
        && (r.cancel || result.is_err())
        && let Err(error) = fs::remove_dir_all(&private_work)
            .and_then(|()| File::open(private_work.parent().unwrap())?.sync_all())
    {
        eprintln!("{} work directory cleanup failed: {error}", job.kind);
        r.reply = Reply::error(match job.kind.as_str() {
            qsa::JOB => "QSA work directory cleanup failed",
            hf_download::PUBLISH => "Hugging Face publication staging cleanup failed",
            exl3_layer::JOB => "EXL3 work directory cleanup failed",
            _ => "Private work directory cleanup failed",
        });
        return w.put(id, &r);
    }
    r.reply = if r.cancel {
        Reply::new("cancelled", "process tree stopped")
    } else {
        match result {
            Ok(value) => Reply::success(value),
            Err(e) => {
                let mut reply = Reply::error(e.to_string());
                if reply.error_code.is_none() && w.applied.as_ref().is_some_and(|a| a.unavailable())
                {
                    reply.error_code = Some("setting_unavailable".into());
                }
                reply
            }
        }
    };
    w.put(id, &r)
}

/// Check the chosen tools again. A job can wait a long time for its slot, and
/// a tool that changed since the job was prepared must not run.
fn recheck(w: &Worker, record: Option<&Record>) -> Result<Option<Worker>> {
    let Some(record) = record else {
        return Ok(None);
    };
    let Some(prepared) = &record.snapshot else {
        return Ok(None);
    };
    let Some(tools) = &prepared.settings.overrides.tools else {
        return Ok(None);
    };
    let fresh = w.configured_with(
        &prepared.settings,
        configure::BuildMode::Recheck,
        record.job.as_ref(),
    )?;
    let now = &fresh
        .applied
        .as_ref()
        .context("job settings are missing")?
        .snapshot
        .effective
        .tools;
    for id in tools.keys() {
        let was = prepared.effective.tools.get(id).filter(|state| state.ok);
        ensure!(
            was.is_none_or(|was| now.get(id).is_some_and(|now| now.ok
                && now.sha256 == was.sha256
                && now.resolved_path == was.resolved_path)),
            "setting_unavailable: {} changed after the job was prepared",
            worker_settings::tool_name(*id)
        );
    }
    Ok(Some(fresh))
}

/// Mark the job as running. Waits for a conversion slot; returns nothing when
/// the job is no longer queued.
fn begin(w: &Worker, id: &str) -> Result<Option<Job>> {
    loop {
        {
            let _guard = w.state_lock()?;
            let mut r = w.require(id)?;
            if r.reply.state != "queued" {
                return Ok(None);
            }
            ensure!(!stop_requested(), "worker supervisor was asked to stop");
            ensure!(r.action == "start", "invalid detached action");
            let mut job = r.job.clone().context("job disappeared")?;
            ensure!(
                r.inputs.len() == job.inputs.len(),
                "unresolved worker inputs"
            );
            if strata::job(&job.kind)
                && (!w.cfg.strata_allowed(&r.action, &job)
                    || !w.supports_resources(&r.action, &job)
                    || !r
                        .inputs
                        .values()
                        .all(|input| w.cfg.strata_source_allowed(input)))
            {
                r.reply = Reply::error(
                    "Source input unavailable: the STRATA source root or worker policy changed",
                );
                w.put(id, &r)?;
                return Ok(None);
            }
            r.supervised = true;
            if w.conversion_slot(&job)? {
                if (w.resource_enabled() || w.applied.is_some()) && resources::engine_job(&job.kind)
                {
                    let bounds = w.cfg.resource_bounds.unwrap_or_default();
                    let ram = job
                        .resources
                        .min_free_ram_bytes
                        .unwrap_or(0)
                        .max(bounds.min_free_ram_bytes.map_or(0, |b| b.min))
                        .max(w.setting("min_free_ram_bytes").unwrap_or(0));
                    // Preserve legacy launch behavior unless a reserve policy applies.
                    let disk = if job.resources.disk_reserve_bytes.is_some()
                        || bounds.disk_reserve_bytes.is_some()
                        || w.setting("disk_reserve_bytes").is_some()
                    {
                        w.resource_floor(&r)
                    } else {
                        0
                    };
                    if let Err(error) = resources::ram_check(ram)
                        .and_then(|_| resources::disk_check(&w.cfg.root, disk))
                    {
                        r.reply = Reply::error(error);
                        w.put(id, &r)?;
                        return Ok(None);
                    }
                    let used: BTreeSet<u64> = w
                        .active_records()?
                        .into_iter()
                        .filter(|other| other.reply.state == "running")
                        .filter_map(|other| other.cpu_slot)
                        .collect();
                    r.cpu_slot = (0..).find(|slot| !used.contains(slot));
                }
                job.inputs = r.inputs.values().cloned().collect();
                r.boot = Some(boot_id()?);
                r.started = Some(report::now());
                r.started_ms = Some(progress::now_ms());
                r.reply = Reply::new("running", "executing on worker");
                w.put(id, &r)?;
                return Ok(Some(job));
            }
            if r.reply.progress != WAITING_FOR_SLOT {
                r.reply.progress = WAITING_FOR_SLOT.into();
                w.put(id, &r)?;
            }
        }
        thread::sleep(Duration::from_millis(500));
    }
}

/// Check the answers against the result, move them into the private cache and
/// remove the work directory: only the cache keeps the text.
fn publish_answers(w: &Worker, id: &str, base: &Path, job: &Job, value: &Value) -> Result<()> {
    let work = base.join("work");
    let mut data = Vec::new();
    weight_source::open_regular(&work.join("answers.json"))?
        .take(answer_cache::RUN_LIMIT + 1)
        .read_to_end(&mut data)?;
    ensure!(
        data.len() as u64 <= answer_cache::RUN_LIMIT,
        "the answers of this run are too large"
    );
    let stored: judge::Stored = serde_json::from_slice(&data)
        .map_err(|_| anyhow::anyhow!("invalid answers of the engine"))?;
    let outcome: judge::Outcome = serde_json::from_value(value.clone())
        .map_err(|_| anyhow::anyhow!("invalid answer check result"))?;
    outcome.verify(&judge::Options::parse(&job.options)?, &stored)?;
    let pin = |i: usize| job.inputs[i].extra.get("sha256").and_then(Value::as_str);
    ensure!(
        pin(0) == Some(&outcome.parent_gguf_sha256)
            && pin(1) == Some(&outcome.revision_gguf_sha256),
        "answer check result does not match the pinned inputs"
    );
    let number = |key: &str, default| {
        w.cfg
            .engine_env
            .get(key)
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    answer_cache::publish(
        &w.cfg.root,
        id,
        &stored,
        answer_cache::Policy {
            bytes: number(judge::CACHE_BYTES, judge::DEFAULT_CACHE_BYTES),
            days: number(judge::CACHE_DAYS, judge::DEFAULT_CACHE_DAYS),
        },
    )?;
    fs::remove_dir_all(&work)?;
    Ok(())
}

/// Keep the score tensors of a finished job in the worker and remove the work
/// directory, which holds the private answer rows.
fn publish_scores(
    w: &Worker,
    id: &str,
    base: &Path,
    value: &Value,
    disk_reserve: Option<u64>,
) -> Result<()> {
    let outcome: neuron_score::Outcome = serde_json::from_value(value.clone())
        .map_err(|_| anyhow::anyhow!("invalid neuron score result"))?;
    let work = base.join("work");
    let root = w.cfg.root.join(neuron_score::DIRECTORY);
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    match fs::DirBuilder::new().mode(0o700).create(&root) {
        Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => return Err(e.into()),
        _ => ensure!(
            fs::symlink_metadata(&root)?.is_dir(),
            "invalid neuron score directory"
        ),
    }
    let src_path = work.join(neuron_score::SCORES);
    let mut scores = weight_source::open_regular(&src_path)?;
    let meta = scores.metadata()?;
    let bytes = meta.len();
    resources::disk_check(
        &w.cfg.root,
        w.disk_floor(disk_reserve)
            .saturating_add(bytes)
            .saturating_add(serde_json::to_vec(&outcome)?.len() as u64),
    )?;
    let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut read_bytes = 0u64;
    loop {
        let n = match scores.read(&mut buffer) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        read_bytes += n as u64;
        ensure!(read_bytes <= bytes, "score file changed while hashing");
        sha2::Digest::update(&mut hasher, &buffer[..n]);
    }
    ensure!(
        read_bytes == bytes
            && cache::same_file(&meta, &scores.metadata()?)
            && format!("{:x}", sha2::Digest::finalize(hasher)) == outcome.scores_sha256,
        "score file does not match the result"
    );
    scores.set_permissions(fs::Permissions::from_mode(0o600))?;
    scores.sync_all()?;
    drop(scores);
    let tensors = root.join(format!("{id}.safetensors"));
    if let Err(err) = fs::rename(&src_path, &tensors) {
        if err.raw_os_error() == Some(libc::EXDEV) {
            // Cross-filesystem fallback: stream in 1 MiB chunks without loading into RAM.
            let tmp = root.join(format!(".{id}.safetensors.new"));
            let _ = fs::remove_file(&tmp);
            let mut dst = fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&tmp)?;
            let mut src = weight_source::open_regular(&src_path)?;
            loop {
                let n = match src.read(&mut buffer) {
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    result => result?,
                };
                if n == 0 {
                    break;
                }
                dst.write_all(&buffer[..n])?;
            }
            dst.sync_all()?;
            drop(dst);
            fs::rename(&tmp, &tensors)?;
        } else {
            return Err(err.into());
        }
    }
    File::open(&root)?.sync_all()?;
    atomic(&root.join(format!("{id}.json")), &outcome)?;
    let mut kept: Vec<_> = fs::read_dir(&root)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    kept.sort();
    let over = kept.len().saturating_sub(neuron_score::KEPT);
    for (_, path) in kept.into_iter().take(over) {
        fs::remove_file(path.with_extension("safetensors"))?;
        fs::remove_file(path)?;
    }
    fs::remove_dir_all(&work)?;
    Ok(())
}

fn publish_trace(w: &Worker, id: &str, base: &Path, retain: usize) -> Result<()> {
    let root = w.cfg.root.join("trace-results");
    fs::create_dir_all(&root)?;
    ensure!(fs::symlink_metadata(&root)?.is_dir(), "invalid trace store");
    let dest = root.join(id);
    ensure!(!dest.exists(), "trace result already exists");
    let source = base.join("work/trace");
    let mut older = Vec::new();
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir()
            && entry.file_name().to_str().is_some_and(|s| token(s).is_ok())
        {
            older.push((entry.metadata()?.modified()?, entry.path()));
        }
    }
    older.sort_unstable();
    for prompt in fs::read_dir(&source)? {
        let dir = prompt?.path();
        for file in fs::read_dir(&dir)? {
            File::open(file?.path())?.sync_all()?;
        }
        File::open(&dir)?.sync_all()?;
    }
    File::open(&source)?.set_modified(std::time::SystemTime::now())?;
    File::open(&source)?.sync_all()?;
    fs::rename(&source, &dest)?;
    let prune = (|| -> Result<()> {
        let remove = (older.len() + 1).saturating_sub(retain);
        for (_, old) in older.into_iter().take(remove) {
            fs::remove_dir_all(old)?;
        }
        File::open(&root)?.sync_all()?;
        File::open(&w.cfg.root)?.sync_all()?;
        Ok(())
    })();
    if prune.is_err() {
        let _ = fs::rename(&dest, &source);
    }
    prune
}

fn hy4_encode_slot(w: &Worker) -> Result<File> {
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(w.cfg.root.join("hy4-encode.lock"))?;
    fs2::FileExt::try_lock_exclusive(&file).context("Another Hy4 encode is active")?;
    for entry in fs::read_dir(&w.jobs)? {
        let work = entry?.path().join("work");
        ensure!(
            [hy4::FILE, hy4::RECEIPT, ".gate.partial"]
                .iter()
                .all(|name| !work.join(name).exists()),
            "An existing Hy4 result or partial must be retired by the operator"
        );
    }
    Ok(file)
}

fn download_lock(w: &Worker, id: &str) -> Result<File> {
    // One bounded private resume stage per dedicated host. Waiting jobs
    // still observe cancellation without needing the transfer to finish.
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(w.cfg.root.join("hf-download.lock"))?;
    loop {
        ensure!(!w.require(id)?.cancel, "cancel requested");
        ensure!(!stop_requested(), "worker supervisor was asked to stop");
        match fs2::FileExt::try_lock_exclusive(&lock) {
            Ok(()) => return Ok(lock),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(300))
            }
            Err(e) => return Err(e.into()),
        }
    }
}

fn download_stage(w: &Worker) -> PathBuf {
    w.cfg.root.join("hf-download-stage")
}

fn publish_download(w: &Worker, base: &Path) -> Result<()> {
    // Both the state and download lock are held after worker verification.
    let stage = download_stage(w);
    let work = base.join("work");
    let src = stage.join("data");
    let dest = work.join("download");
    let stage_dir = File::open(&stage)?;
    let work_dir = File::open(&work)?;
    fs::rename(&src, &dest)?;
    if let Err(e) = work_dir.sync_all().and_then(|()| stage_dir.sync_all()) {
        let _ = fs::rename(&dest, &src);
        return Err(e.into());
    }
    Ok(())
}

/// Read the source in this process. No engine and no GPU are involved.
fn prepare_weights(w: &Worker, id: &str, job: &Job) -> Result<Value> {
    let input = job.inputs.first().context("missing preparation source")?;
    let (expected, _guard) = w.prepare_source(job, input)?;
    let configured = w
        .cfg
        .engine_env
        .get("BREWERY_CPU_THREADS")
        .cloned()
        .or_else(|| env::var("BREWERY_CPU_THREADS").ok());
    let mut threads = configured.map_or(Ok(4), |v| v.parse::<u64>())?;
    if let Some(requested) = job.resources.cpu_threads {
        threads = threads.min(requested);
    }
    let available = thread::available_parallelism().map_or(1, usize::from);
    let threads = (threads.clamp(1, 64) as usize).min(available);
    resources::disk_check(
        &w.cfg.root,
        w.disk_floor(job.resources.disk_reserve_bytes)
            .saturating_add(weight_source::CHUNK_INDEX_LIMIT),
    )?;
    let started = Instant::now();
    let deadline = Duration::from_secs(w.cfg.engine_deadline_secs);
    let mut emit = w.progress_callback(id)?;
    let mut report = progress::Reporter::new(
        &mut emit as &mut dyn FnMut(&ProgressDetail) -> Result<()>,
        None,
    );
    report.reset("hash_input", ProgressUnit::Bytes, None);
    let base = w.directory(id)?;
    weight_source::prepare::prepare(
        &weight_source::prepare::Options {
            root: &w.cfg.root,
            source: &input.path,
            kind: &input.kind,
            expected: expected.as_deref(),
            threads,
            stall: Duration::from_secs(w.cfg.engine_stall_secs),
        },
        &mut |now| {
            ensure!(!base.join("cancelled").exists(), "cancel requested");
            ensure!(!stop_requested(), "worker supervisor was asked to stop");
            ensure!(
                started.elapsed() < deadline,
                "Preparation exceeded the worker deadline of {} s (engine_deadline_secs)",
                deadline.as_secs()
            );
            report.detail.total = Some(now.total);
            report.detail.completed = now.bytes.min(now.total);
            report.detail.files_completed = Some(now.files);
            report.detail.files_total = Some(now.files_total);
            report.tick(false)
        },
    )
}

fn execute(w: &Worker, id: &str, base: &Path, job: &Job, created_work: &mut bool) -> Result<Value> {
    use weight_source::scratch::indexed;
    if job.kind == weight_source::PREPARE {
        return prepare_weights(w, id, job);
    }
    // The source can change between resolution and this process.
    if let Some(proof) = w
        .applied
        .as_ref()
        .and_then(|a| a.snapshot.settings.proof.as_ref())
        && weight_source::job(&job.kind)
        && let Some(input) = job.inputs.first()
        && weight_source::supports(&input.kind)
    {
        weight_source::prepare::check(&w.cfg.root, proof, &input.path, &input.kind)?;
    }
    if job.kind == indexed::JOB {
        let req: indexed::Request = serde_json::from_value(job.options.clone())?;
        let (source, previous) = w.indexed_parent(&job.inputs[0], &req)?;
        let work = w.indexed_work(id)?;
        let undo = req
            .revert
            .then(|| {
                let previous = previous
                    .as_ref()
                    .context("indexed delta producer is missing")?;
                Ok::<_, anyhow::Error>((
                    source.parent().context("invalid indexed scratch path")?,
                    previous,
                ))
            })
            .transpose()?;
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(&work)?;
        *created_work = true;
        let mut next_check = Instant::now();
        let report = indexed::build(&source, &work, &req, undo, w.disk_floor(None), || {
            if Instant::now() >= next_check {
                ensure!(!w.require(id)?.cancel, "cancel requested");
                next_check = Instant::now() + Duration::from_millis(100);
            }
            Ok(())
        })?;
        File::open(work.parent().unwrap())?.sync_all()?;
        return Ok(json!({"kind":indexed::JOB,"report":report}));
    }
    if job.kind == weight_source::scratch::lora::JOB {
        use weight_source::scratch::lora;
        let req: lora::Request = serde_json::from_value(job.options.clone())?;
        req.validate()?;
        let (base_dir, rev_dir) = w.lora_sources(&job.inputs[0], &req)?;
        let work = w.lora_work(id)?;
        crate::resources::disk_check(work.parent().unwrap(), w.disk_floor(None))?;
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(&work)?;
        *created_work = true;
        let mut next_check = Instant::now();
        let mut check = || {
            if Instant::now() >= next_check {
                ensure!(!w.require(id)?.cancel, "cancel requested");
                next_check = Instant::now() + Duration::from_millis(100);
            }
            Ok(())
        };
        let report = if let Some(rot) = &req.rotation {
            lora::export_rotation_indexed(
                &base_dir,
                &req.base_sha256,
                rot,
                &work,
                &req.options,
                &mut check,
            )?
        } else {
            let rev = rev_dir.context("indexed LoRA revision directory is missing")?;
            lora::export_indexed(
                &base_dir,
                &req.base_sha256,
                &rev,
                &req.revision_sha256,
                &work,
                &req.options,
                &mut check,
            )?
        };
        File::open(work.parent().unwrap())?.sync_all()?;
        return Ok(json!({
            "kind": lora::JOB,
            "work_dir": work.to_string_lossy(),
            "report": report,
        }));
    }
    let hf_source = matches!(
        job.kind.as_str(),
        hf_download::DOWNLOAD | hf_download::REGISTER
    );
    let download = w.cfg.hf_download.as_ref().filter(|_| hf_source);
    let publish = w
        .cfg
        .hf_publish
        .as_ref()
        .filter(|_| job.kind == hf_download::PUBLISH);
    ensure!(
        hf_source == download.is_some()
            && (job.kind == hf_download::PUBLISH) == publish.is_some()
            && (download.is_some()
                || w.cfg
                    .hf_download
                    .as_ref()
                    .is_none_or(|cfg| cfg.allow_other_jobs)),
        "Worker is not configured for this operation"
    );
    // On a remote editor an answer check reads that editor's own files.
    let editor_local = matches!(job.kind.as_str(), judge::JOB | neuron_score::JOB)
        && w.cfg.weight_editor_host.is_some();
    let scratch_job = !editor_local
        && (scratch_eval::private_output(&job.kind)
            || job.inputs.iter().any(scratch_eval::granted));
    ensure!(
        scratch_job || w.cfg.scratch_access.is_none(),
        "scratch worker config is scoped to one job"
    );
    let hgn_request = if job.kind == hgn_edit::JOB {
        let edit = w
            .cfg
            .hgn_edit
            .as_ref()
            .context("private HGN edits are not configured")?;
        let original = w.require(id)?.job.context("HGN edit job is missing")?;
        let req = edit.authorize(id, "start", &original)?;
        ensure!(
            w.hgn_parent(&original.inputs[0], &req)? == job.inputs[0].path,
            "resolved HGN parent does not match the grant"
        );
        Some(req)
    } else {
        None
    };
    let hgn_check = if job.kind == hgn_checks::JOB {
        let config = w
            .cfg
            .hgn_edit
            .as_ref()
            .context("private HGN checks are not configured")?;
        let original = w.require(id)?.job.context("HGN check job is missing")?;
        let req = hgn_checks::authorize(config, id, "start", &original)?;
        ensure!(
            original.inputs[0].path == job.inputs[0].path,
            "resolved HGN root changed"
        );
        let paths = w
            .hgn_check_sources(&original.inputs[0], &req)
            .map_err(|_| anyhow::anyhow!("pinned HGN check inputs are unavailable"))?;
        let report_path = paths[1].with_file_name(hgn_edit::REPORT);
        let mut bytes = Vec::new();
        weight_source::open_regular(&report_path)?
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= LIMIT,
            "HGN feedback receipt exceeds its limit"
        );
        let stored: Value = serde_json::from_slice(&bytes)?;
        let producer = w.require(&req.child_producer)?;
        ensure!(
            producer
                .reply
                .result
                .as_ref()
                .is_some_and(|r| r["report"] == stored)
                && stored["parent_sha256"] == req.parent_sha256,
            "HGN feedback receipt changed after the edit"
        );
        use sha2::{Digest, Sha256};
        let options = hgn_checks::EngineOptions {
            request: req,
            feedback_sha256: format!("{:x}", Sha256::digest(bytes)),
        };
        Some((
            options,
            paths,
            serde_json::from_value::<hgn_edit::Report>(stored)?,
        ))
    } else {
        None
    };
    if scratch_job && hgn_request.is_none() && hgn_check.is_none() {
        let access = w
            .cfg
            .scratch_access
            .as_ref()
            .filter(|a| a.job_id == id && a.permits("start", job))
            .context("Scratch access does not match the job")?;
        for (index, input) in job.inputs.iter().enumerate() {
            if let Some(pin) = access.paths.get(&input.path) {
                ensure!(
                    scratch_eval::granted(input)
                        && input.extra.get("sha256").and_then(Value::as_str) == Some(pin),
                    "Scratch input was not resolved with its current pin"
                );
                if index == 0 && heretic::indexed(&job.kind, &input.kind) {
                    // The pinned runner checks the entire indexed tree and
                    // rechecks every staged shard before accepting an export.
                    continue;
                }
                let mut emit = w.progress_callback(id)?;
                let bundle = w.scratch_bundle(
                    &input.path,
                    pin,
                    &mut progress::Reporter::new(&mut emit, Some((index, job.inputs.len()))),
                )?;
                ensure!(
                    input.extra.get("bundle_sha256").and_then(Value::as_str)
                        == Some(&bundle.digest),
                    "Scratch input manifest changed"
                );
            }
        }
    }
    // Resolve and supervise are different processes. Do not hand off a newly
    // replaced grant root just because the earlier resolution succeeded.
    let _source_guard = if !w.cfg.source_grants.is_empty()
        && let Some(input) = job.inputs.first()
        && w.source(&input.path).is_err()
    {
        w.editor_grant("start", job, 0, input)?
    } else {
        None
    };
    let work = base.join("work");
    if job.kind == trace::JOB {
        let request = trace::Request::worker(&job.options, job.prompt.as_deref())?;
        resources::disk_check(
            &w.cfg.root,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .checked_add(request.capture.byte_cap + (4 << 20))
                .context("trace disk reserve overflow")?,
        )?;
    }
    let gradient_backend = if matches!(job.kind.as_str(), sensitivity::JOB | circuit::JOB) {
        let backend = if job.kind == circuit::JOB {
            locate_edit::Backend::Cpu
        } else {
            sensitivity::Request::resolved(&job.options)?.0.backend
        };
        ensure!(
            sensitivity::configured(&w.cfg.engine_env, backend, w.cfg.admission.as_deref()),
            "pinned Lanternfish gradient backend is unavailable"
        );
        // The native runtime may expand BF16 weights to a private F32 GGUF.
        let model_bytes = weight_source::open_regular(&job.inputs[0].path)?
            .metadata()?
            .len();
        resources::disk_check(
            &w.cfg.root,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .saturating_add(sensitivity::RUNTIME_RESERVE + sensitivity::MAX_GRADIENT_BYTES)
                .saturating_add(model_bytes.saturating_mul(2)),
        )?;
        Some(backend)
    } else if job.kind == damage::JOB {
        let req = damage::Request::parse(&job.options)?;
        ensure!(
            damage::configured(&w.cfg.engine_env, &req, w.cfg.admission.as_deref()),
            "pinned damage map backend is unavailable"
        );
        let [a, b] = job.inputs.as_slice() else {
            bail!("missing damage map sources")
        };
        let size = |input: &Input| -> Result<u64> {
            Ok(weight_source::open_regular(&input.path)?.metadata()?.len())
        };
        let (a, b) = (size(a)?, size(b)?);
        ensure!(
            [a, b]
                .into_iter()
                .all(|size| size <= damage::MAX_MODEL_BYTES),
            "damage map input exceeds disk budget"
        );
        // Each F32 model or corpus bundle can have one extra untied head.
        let expanded = a * 2 + damage::MAX_GRADIENT_BYTES;
        let scratch = if req.objective == damage::Objective::CorpusNll {
            expanded * 2
        } else {
            (expanded + damage::MAX_GRADIENT_BYTES).max(b + damage::MAX_GRADIENT_BYTES / 2)
        } + (128 << 20)
            + req.backend.runtime_stage_reserve();
        resources::disk_check(
            &w.cfg.root,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .saturating_add(scratch),
        )?;
        Some(req.backend)
    } else {
        None
    };
    let hgn_direction = job.kind == behavior_direction::JOB && trace::is_hgn(&job.inputs[0].kind);
    let qwen4_direction = job
        .inputs
        .first()
        .is_some_and(|i| qwen4_direction::job(&job.kind, &i.kind));
    if job.kind == behavior_direction::JOB && !qwen4_direction {
        resources::disk_check(
            &w.cfg.root,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .checked_add(trace::HARD_BYTE_CAP + (16 << 20))
                .context("direction disk reserve overflow")?,
        )?;
    }
    if matches!(
        job.kind.as_str(),
        ablation_search::SCREEN | ablation_search::hgn::JOB
    ) {
        resources::disk_check(
            &w.cfg.root,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .saturating_add(ablation_search::RESERVE),
        )?;
    }
    let edit_backend = if job.kind == locate_edit::JOB {
        let backend = locate_edit::Request::parse(&job.options)?.edit.backend;
        let bytes = weight_source::open_regular(&job.inputs[0].path)?
            .metadata()?
            .len();
        resources::disk_check(
            &w.cfg.root,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .saturating_add(bytes.saturating_mul(2))
                .saturating_add(512 << 20)
                .saturating_add(backend.runtime_stage_reserve()),
        )?;
        backend
    } else {
        locate_edit::Backend::Cpu
    };
    let gpu_edit = edit_backend.is_gpu() || heretic::job(&job.kind);
    if gpu_edit {
        ensure!(
            scratch_job
                && w.cfg.admission.is_some()
                && w.cfg
                    .engine_env
                    .get(locate_edit::GPU_GATE)
                    .is_some_and(|v| v == "1"),
            "This edit requires GPU load permission and a GPU admission wrapper"
        );
    }
    if hgn_request.is_some() || hgn_check.is_some() {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(&work)?;
    } else {
        fs::create_dir(&work)?;
    }
    *created_work = true;
    if job.kind == neuron_score::JOB {
        resources::disk_check(
            &w.cfg.root,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .saturating_add(neuron_score::SPACE),
        )?;
        answer_cache::score_input(
            &w.cfg.root,
            &neuron_score::Options::parse(&job.options)?,
            &work,
        )?;
    }
    if job.kind == judge::JOB
        && let Some(stock) = judge::Options::parse(&job.options)?.stock
    {
        // The engine checks that the file has this pin.
        let configured = w
            .cfg
            .engine_env
            .get(judge::JUDGE_PIN)
            .map(|sha| judge::local_identity(sha, brewery_worker::gguf_quality::REVISION));
        ensure!(
            stock.judge_identity.is_none() || stock.judge_identity == configured,
            judge::CHANGED
        );
        if let Some(run) = &stock.run {
            answer_cache::stock_input(&w.cfg.root, run, &work)?;
        }
    }
    let jobfile = base.join("engine-input.json");
    let mut engine_job;
    let job = if let Some(req) = &hgn_request {
        engine_job = job.clone();
        engine_job.options = to_value(req)?;
        &engine_job
    } else if let Some((options, paths, _)) = &hgn_check {
        engine_job = job.clone();
        engine_job.options = to_value(options)?;
        engine_job.inputs = paths
            .iter()
            .map(|path| {
                let mut input = job.inputs[0].clone();
                input.path.clone_from(path);
                input
            })
            .collect();
        &engine_job
    } else {
        job
    };
    atomic(&jobfile, job)?;
    let output = base.join("engine-output.json");
    let stderr = base.join("engine-stderr.log");
    {
        let r = w.require(id)?;
        ensure!(!r.cancel, "cancel requested");
    }
    // The device chooses the queue: a GPU run holds the GPU lock.
    let answers = (job.kind == judge::JOB)
        .then(|| answer_device(w, id, job, &work))
        .transpose()?;
    let scores = (job.kind == neuron_score::JOB)
        .then(|| score_device(&w.cfg, job))
        .transpose()?;
    // A cancel during the probe takes no place in the queue.
    ensure!(!w.require(id)?.cancel, "cancel requested");
    // Scoring needs most of a unified memory, so it reserves the GPU too.
    let reservation = match answers {
        Some(Device::Gpu) => Some(gpu_reservation(w, id, false).context(
            "answers on the GPU need exl3_gpu_queue (the GPU queue), hf_gguf_build_queue or admission on this worker",
        )?),
        _ => match scores {
            Some(Device::Gpu) => Some(gpu_reservation(w, id, true).context(
                "neuron scores on the GPU need exl3_gpu_queue (the GPU queue), hf_gguf_build_queue or admission on this worker",
            )?),
            Some(Device::Cpu) => gpu_reservation(w, id, false),
            None => None,
        },
    };
    let mut command = if job.kind == qsa::JOB {
        let qsa = w
            .cfg
            .qsa_training
            .as_ref()
            .context("QSA runtime is not configured")?;
        let mut command = qsa.command(
            &format!("brewery-qsa-{}-{id}", std::process::id()),
            "QSA indexer training",
            "30",
            "21600",
        );
        command.arg(&w.cfg.engine);
        command
    } else if let Some(edit) = w
        .cfg
        .hgn_edit
        .as_ref()
        .filter(|_| hgn_request.is_some() || hgn_check.is_some())
    {
        let mut command = Command::new(&edit.build_admission);
        command.args(["--"]).arg(&w.cfg.engine);
        command
    } else if job.kind == exl3_layer::JOB {
        let spec = exl3_layer::Spec::parse(&job.options)?;
        if spec.backend == exl3_layer::Backend::Cpu {
            Command::new(&w.cfg.engine)
        } else {
            let queue = w
                .cfg
                .exl3_gpu_queue
                .as_ref()
                .context("EXL3 GPU admission is not configured on this worker")?;
            // The queue starts the engine only after acquiring the shared GPU.
            // Do not add the generic admission wrapper inside or outside this run.
            let mut c = Command::new(queue);
            c.args(["run", "--resource", "gpu", "--exclusive", "--flock", "gpu"])
                .arg("--holder")
                .arg(format!("brewery-exl3-{}-{id}", std::process::id()))
                .arg("--purpose")
                .arg(format!("EXL3 {} layer verification", spec.backend.name()))
                .args(["--wait", "30", "--max-hold", "120", "--"])
                .arg(&w.cfg.engine);
            c
        }
    } else if reservation.is_some() {
        // The reservation wraps this command when its environment is complete.
        Command::new(&w.cfg.engine)
    } else if let Some(plan) = &w.cfg.hy4_plan {
        ensure!(
            plan.validate("start", job),
            "Invalid pinned Hy4 plan request"
        );
        let mut c = Command::new("/usr/bin/python3");
        c.env_clear()
            .args(["-I", "-B"])
            .arg(&w.cfg.engine)
            .arg(&plan.host)
            .arg(&plan.source)
            .arg(&plan.halo_tools);
        if let Some(encode) = &plan.encode {
            c.args([&encode.control, &encode.preflight, &encode.quantizer])
                .env("BREWERY_HY4_PROGRESS", base.join(hy4::PROGRESS_FILE))
                .env("OPENBLAS_NUM_THREADS", "1")
                .env("OMP_NUM_THREADS", "1");
        }
        c
    } else if let Some(queue) = w.cfg.hf_gguf_build_queue.as_ref().filter(|_| {
        job.kind == imatrix::JOB
            || matches!(job.kind.as_str(), gguf_quality::JOB | gguf_quality::STAGE)
            || runtime_eval::requested(&job.kind, &job.options)
            // The editor shares its host with builds and other model loads.
            || editor_local
            || (matches!(job.kind.as_str(), "inspect" | "plan" | "convert" | "verify")
                && job.options["output_format"] == "gguf"
                && job.inputs.first().is_some_and(|input| {
                    input.kind == "hf"
                        || (input.kind == "gguf"
                            && w.cfg
                                .engine_env
                                .contains_key("BREWERY_QWEN4_QUANTIZER_SHA256"))
                }))
    }) {
        let mut c = Command::new(queue);
        c.args(["run", "--resource", "build", "--flock", "build", "--holder"])
            .arg(format!("brewery-hf-gguf-{id}"))
            .args([
                "--purpose",
                "Brewery HF GGUF stage",
                "--wait",
                "600",
                "--max-hold",
                // Two generations of a large model take hours on a CPU.
                if matches!(job.kind.as_str(), judge::JOB | neuron_score::JOB) {
                    "86400"
                } else {
                    "10800"
                },
                "--",
            ])
            .arg(&w.cfg.engine);
        c
    } else if let Some(wrapper) = w.cfg.admission.as_ref().filter(|_| {
        // The STRATA writer is CPU-only: neither the structural jobs nor the
        // conversion stages that run it may wait for GPU admission.
        !strata::job(&job.kind)
            && job.kind != judge::JOB
            && job.kind != neuron_score::JOB
            && !strata::conversion(&job.options)
            && !hf_source
            && publish.is_none()
            && gradient_backend.map_or(
                gpu_edit
                    || (!matches!(
                        job.kind.as_str(),
                        trace::JOB
                            | behavior_direction::JOB
                            | ablation_search::hgn::JOB
                            | qwen4_direction::SCREEN
                    ) && !scratch_job),
                |b| b.is_gpu(),
            )
    }) {
        let mut c = Command::new(wrapper);
        c.args(["--wait", "--"]).arg(&w.cfg.engine);
        c
    } else {
        Command::new(&w.cfg.engine)
    };
    let hgn_trace = job.kind == trace::JOB && trace::is_hgn(&job.inputs[0].kind);
    if hgn_request.is_some() {
        command
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env(hgn_edit::CACHE, w.cfg.root.join(hgn_edit::CACHE_DIR))
            .env(hgn_edit::RESERVE, w.cfg.disk_reserve_bytes.to_string());
    } else if !hgn_trace
        && hgn_check.is_none()
        && (scratch_job
            || gradient_backend.is_some()
            || matches!(
                job.kind.as_str(),
                trace::JOB
                    | behavior_direction::JOB
                    | ablation_search::hgn::JOB
                    | qwen4_direction::SCREEN
                    | judge::JOB
                    | neuron_score::JOB
            ))
    {
        let trace_keys = if job.kind == trace::JOB {
            let (executable, libraries, _, _) =
                trace::Request::worker(&job.options, job.prompt.as_deref())?
                    .lanternfish_runtime()?
                    .pins();
            [executable, libraries]
        } else {
            [trace::EXECUTABLE, trace::LIB_DIR]
        };
        let keys: &[&str] = match job.kind.as_str() {
            neuron_score::JOB => &[
                qwen4_direction::RUNTIME_ENV,
                qwen4_direction::ROCM_RUNTIME_ENV,
            ],
            _ if qwen4_direction => &[
                qwen4_direction::RUNTIME_ENV,
                scratch_eval::registered::CACHE,
            ],
            scratch_eval::GGUF => &[
                "BREWERY_GGUF_SAFETENSORS",
                "BREWERY_GGUF_QUANTIZER",
                "BREWERY_GGUF_HF_EXPORTER",
                "BREWERY_GGUF_PYTHON",
                "BREWERY_LLAMA_CPP",
                "BREWERY_CONVERTER_DISK_RESERVE_BYTES",
            ],
            judge::JOB => ANSWER_KEYS,
            scratch_eval::CHECKS => &[
                scratch_eval::SCRIPT,
                scratch_eval::RUNNER,
                scratch_eval::RUNNER_SHA,
                scratch_eval::RUNNER_LIB_DIR,
                scratch_eval::CACHE,
                scratch_eval::CONTRAST_CACHE,
            ],
            locate_edit::JOB => &[],
            sensitivity::JOB | damage::JOB => &[
                sensitivity::PIN,
                sensitivity::MANIFEST_SHA,
                locate_edit::GPU_GATE,
            ],
            circuit::JOB => &[sensitivity::PIN, sensitivity::MANIFEST_SHA],
            kind if heretic::job(kind) => &[heretic::RUNTIME],
            behavior_direction::JOB if hgn_direction => &[
                trace::HGN_PYTHON,
                trace::HGN_PYTHON_SHA256,
                trace::HGN_ASSETS,
                behavior_direction::CACHE,
            ],
            ablation_search::hgn::JOB => &[
                trace::HGN_PYTHON,
                trace::HGN_PYTHON_SHA256,
                trace::HGN_ASSETS,
                behavior_direction::CACHE,
            ],
            behavior_direction::JOB => {
                &[trace::EXECUTABLE, trace::LIB_DIR, behavior_direction::CACHE]
            }
            ablation_search::SCREEN => &[
                ablation_search::EXECUTABLE,
                trace::PROJECTION_LIB_DIR,
                behavior_direction::CACHE,
            ],
            _ => &trace_keys,
        };
        command.env_clear().envs(
            keys.iter()
                .copied()
                .chain(
                    (job.kind == locate_edit::JOB)
                        .then(|| edit_backend.env_keys())
                        .into_iter()
                        .flatten(),
                )
                .chain(["BREWERY_CPU_THREADS"])
                .chain(
                    (job.kind == scratch_eval::CHECKS
                        && job
                            .options
                            .get("registered_marker")
                            .is_some_and(|v| !v.is_null()))
                    .then_some(scratch_eval::registered::CACHE),
                )
                .chain(
                    gradient_backend
                        .into_iter()
                        .flat_map(|b| b.visibility_vars().iter().copied()),
                )
                .chain(heretic::job(&job.kind).then_some(locate_edit::CUDA_DEVICES))
                .filter_map(|key| w.cfg.engine_env.get(key).map(|value| (key, value))),
        );
        if gpu_edit || gradient_backend.is_some_and(locate_edit::Backend::is_gpu) {
            command.env("PATH", "/usr/bin:/bin");
        }
    } else if hgn_trace || hgn_check.is_some() {
        command.env_clear().envs(
            [
                trace::HGN_PYTHON,
                trace::HGN_PYTHON_SHA256,
                trace::HGN_ASSETS,
                "BREWERY_CPU_THREADS",
            ]
            .into_iter()
            .filter_map(|key| w.cfg.engine_env.get(key).map(|value| (key, value))),
        );
        if hgn_check.is_some() {
            command.env("PATH", "/usr/bin:/bin");
        }
    } else {
        command.env_remove(scratch_eval::registered::CACHE).envs(
            w.cfg
                .engine_env
                .iter()
                .filter(|(key, _)| key.as_str() != scratch_eval::registered::CACHE),
        );
    }
    command
        .current_dir(&work)
        .stdin(File::open(&jobfile)?)
        .stdout(File::create(&output)?);
    // Append mode lets the supervisor cut a log that grows past its cap.
    File::create(&stderr)?;
    command.stderr(fs::OpenOptions::new().append(true).open(&stderr)?);
    // The worker's state and the source checkpoint can be on different
    // filesystems. Hold the private staging directory until the engine and
    // all of its descendants exit, even when the job is cancelled.
    let _qwen4_stage =
        if qwen4_direction {
            w.cfg.engine_env.get(qwen4_direction::STAGING_ROOT_ENV).map(Path::new)
            .or(w.cfg.indexed_scratch_root.as_deref())
            .map(|root| {
                let md = fs::symlink_metadata(root)?;
                ensure!(
                    root.is_absolute() && root.canonicalize()? == root && md.is_dir()
                        && md.mode() & 0o077 == 0 && md.uid() == unsafe { libc::geteuid() }
                        && !root.starts_with(&job.inputs[0].path)
                        && !w.cfg.source_roots.iter().any(|p| root.starts_with(p)),
                    "Qwen4 staging must be a private worker-owned directory outside source roots"
                );
                use std::os::unix::fs::PermissionsExt;
                let stage = tempfile::Builder::new().prefix(".qwen4-direction-")
                    .permissions(fs::Permissions::from_mode(0o700)).tempdir_in(root)?;
                command.env(qwen4_direction::STAGE_ENV, stage.path());
                Ok::<_, anyhow::Error>(stage)
            }).transpose()?
        } else {
            None
        };
    if job.kind == qsa::JOB {
        w.cfg
            .qsa_training
            .as_ref()
            .expect("configured QSA runtime")
            .configure(&mut command);
        resources::disk_check(
            &work,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .checked_add(qsa::INDEXER_LIMIT + qsa::METRICS_LIMIT)
                .context("QSA disk reserve overflow")?,
        )?;
    }
    let mut cpu_cap = None;
    if w.resource_enabled() && resources::engine_job(&job.kind) {
        let bounds = w.cfg.resource_bounds.unwrap_or_default();
        let set = w.setting("cpu_threads");
        if let Some(requested) = job
            .resources
            .cpu_threads
            .or(bounds.cpu_threads.map(|range| range.max))
            .or(set)
        {
            let configured = w
                .cfg
                .engine_env
                .get("BREWERY_CPU_THREADS")
                .cloned()
                .or_else(|| {
                    if scratch_job {
                        None
                    } else {
                        env::var("BREWERY_CPU_THREADS").ok()
                    }
                })
                // The default of 4 does not limit a configured job.
                .or_else(|| w.applied.as_ref().map(|_| requested.to_string()));
            let ceiling = bounds.cpu_threads.map_or(64, |range| range.max);
            let slot = w.require(id)?.cpu_slot.unwrap_or(0);
            resources::cap_cpu(
                &mut command,
                requested.min(ceiling),
                configured.as_deref(),
                slot,
            )?;
            cpu_cap = Some((requested.min(ceiling), configured, slot));
        }
        let reserve_set = w.setting("disk_reserve_bytes").is_some();
        if matches!(job.kind.as_str(), gguf_quality::JOB | gguf_quality::STAGE)
            || runtime_eval::requested(&job.kind, &job.options)
        {
            command.env(
                "BREWERY_CONVERTER_DISK_RESERVE_BYTES",
                w.disk_floor(job.resources.disk_reserve_bytes).to_string(),
            );
        } else if matches!(
            job.kind.as_str(),
            "inspect" | "plan" | "convert" | "verify" | scratch_eval::GGUF
        ) {
            let reserve = if bounds.disk_reserve_bytes.is_some()
                || job.resources.disk_reserve_bytes.is_some()
                || reserve_set
            {
                Some(w.disk_floor(job.resources.disk_reserve_bytes))
            } else {
                None
            };
            if let Some(reserve) = reserve {
                command.env("BREWERY_CONVERTER_DISK_RESERVE_BYTES", reserve.to_string());
            }
        }
    }
    if let Some(device) = answers.or(scores) {
        command.env(device::SETTING, device.name());
    }
    if matches!(job.kind.as_str(), judge::JOB | neuron_score::JOB) {
        let bounds = w.cfg.resource_bounds.unwrap_or_default();
        let reserve = job
            .resources
            .min_free_ram_bytes
            .unwrap_or(0)
            .max(bounds.min_free_ram_bytes.map_or(0, |b| b.min))
            .max(w.setting("min_free_ram_bytes").unwrap_or(0));
        command.env(judge::RAM_RESERVE, reserve.to_string());
    }
    if let Some(download) = download {
        let policy = base.join("hf-download-policy.json");
        atomic(
            &policy,
            &(download, download_stage(w), w.cfg.disk_reserve_bytes),
        )?;
        command
            .env_clear()
            .env("BREWERY_HF_DOWNLOAD_CONFIG", policy);
    }
    if let Some(publish) = publish {
        let policy = base.join("hf-publish-policy.json");
        atomic(&policy, &(publish, w.cfg.disk_reserve_bytes))?;
        command.env_clear().env("BREWERY_HF_PUBLISH_CONFIG", policy);
    }
    if weight_source::job(&job.kind)
        && job
            .inputs
            .first()
            .is_some_and(|i| weight_source::supports(&i.kind))
    {
        for key in [
            weight_source::PUBLICATION,
            weight_source::VERIFY_BYTES,
            weight_source::CHUNK_INDEX,
            weight_source::CHUNK_INDEX_SHA256,
        ] {
            if !w.cfg.engine_env.contains_key(key) {
                command.env_remove(key);
            }
        }
        command.env(
            "BREWERY_WEIGHT_SAFETENSORS_DISK_RESERVE_BYTES",
            w.disk_floor(job.resources.disk_reserve_bytes).to_string(),
        );
    }
    if job.kind == brewery_worker::exl3_layer::JOB {
        resources::disk_check(
            &work,
            w.disk_floor(job.resources.disk_reserve_bytes)
                .checked_add(256 << 10)
                .context("EXL3 disk reserve overflow")?,
        )?;
        command.env(
            brewery_worker::exl3_layer::HELPER,
            w.cfg
                .engine_env
                .get(brewery_worker::exl3_layer::HELPER)
                .context("EXL3 helper is not configured")?,
        );
        for key in [weight_source::GATE, weight_source::VERIFY_BYTES] {
            command.env(
                key,
                w.cfg
                    .engine_env
                    .get(key)
                    .context("EXL3 source verification is not configured")?,
            );
        }
    }
    if let Some(policy) = &w.cfg.managed_settings
        && !runtime_eval::requested(&job.kind, &job.options)
        && matches!(
            job.kind.as_str(),
            "benchmark" | "baseline" | "evaluate" | "generate"
        )
    {
        ensure!(
            w.cfg.pinned_publication.is_none()
                && !w
                    .cfg
                    .engine_env
                    .contains_key("BREWERY_EXPECTED_SOURCE_SHA256")
                && env::var_os("BREWERY_EXPECTED_SOURCE_SHA256").is_none(),
            "source-pinned workers cannot apply operational settings"
        );
        let catalog = policy
            .load_catalog()
            .map_err(|_| anyhow::anyhow!("managed catalog unavailable"))?;
        let settings = operational::Settings::load(&w.cfg.root)
            .map_err(|_| anyhow::anyhow!("managed settings unavailable"))?;
        settings.validate(
            policy,
            &catalog,
            operational::eval_ready(policy, &w.cfg.engine_env),
        )?;
        if matches!(job.kind.as_str(), "evaluate" | "generate") {
            ensure!(
                settings.evaluation_enabled,
                "evaluation not enabled on worker"
            );
        }
        if job.kind == "baseline" {
            ensure!(
                policy.baseline_allowed,
                "baseline disabled by worker policy"
            );
        }
        if job.kind == "benchmark" {
            let config = base.join("managed-benchmark.json");
            atomic(&config, &settings.benchmark_config(&catalog, &job.options)?)?;
            command.env("BREWERY_BENCHMARK_CONFIG", config);
        } else if matches!(job.kind.as_str(), "baseline" | "evaluate") {
            let config = base.join("managed-baseline.json");
            atomic(&config, &settings.baseline_config(&job.options)?)?;
            command.env("BREWERY_BASELINE_CONFIG", config);
        }
    }
    let queued = reservation.is_some();
    if let Some(reservation) = &reservation {
        let mut queue =
            reservation.command(&env::current_exe()?, &command, &base.join(report::ADMITTED));
        if let Some((requested, configured, slot)) = &cpu_cap {
            resources::cap_cpu(&mut queue, *requested, configured.as_deref(), *slot)?;
        }
        queue
            .current_dir(&work)
            .stdin(File::open(&jobfile)?)
            .stdout(File::create(&output)?)
            .stderr(fs::OpenOptions::new().append(true).open(&stderr)?);
        File::create(base.join(report::GPU_QUEUED))?;
        command = queue;
    }
    // Redirected regular files avoid pipe backpressure and keep remote login FDs closed.
    supervised::isolate(&mut command);
    let wrapped = command.get_program() != w.cfg.engine.as_os_str();
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            eprintln!("Allowlisted engine or wrapper launch failed: {e:#}");
            bail!(
                "Cannot launch the worker engine or admission wrapper; check configured executables and their permissions"
            );
        }
    };
    let group = child.id();
    let mut stopping = None;
    let mut child_status = None;
    let mut exited = None;
    let mut empty_snapshots = 0;
    let mut read_failures = 0;
    let mut monitor_error: Option<String> = None;
    let started = Instant::now();
    let deadline = Duration::from_secs(w.cfg.engine_deadline_secs);
    let stall = Duration::from_secs(w.cfg.engine_stall_secs);
    let interval = (stall / 4).min(Duration::from_secs(1));
    let mut next_sample = started + interval;
    let mut activity = supervised::Activity::default();
    let progress_file = work.join("progress.json");
    let state_file = base.join("state.json");
    let cancel_marker = base.join("cancelled");
    let mut last_state_stamp: Option<StateStamp> = None;
    // The deadline and the stall limit start when the queue admits the job.
    let mut waiting = queued;
    let mut admitted_at = started;
    loop {
        if waiting && base.join(report::ADMITTED).exists() {
            waiting = false;
            admitted_at = Instant::now();
        }
        let limit = run_limit(
            qwen4_direction,
            waiting,
            started.elapsed(),
            admitted_at.elapsed(),
            deadline,
        )
        .or_else(|| stop_requested().then(|| "Worker supervisor was asked to stop".to_owned()));
        if let Some(reason) = limit
            && stopping.is_none()
        {
            monitor_error = Some(reason);
            stopping = Some(Instant::now());
        }
        if child_status.is_none() {
            match child.try_wait() {
                Ok(status) => child_status = status,
                Err(e) => {
                    eprintln!("Engine wait failed: {e}");
                    monitor_error = Some(
                        "Worker could not read engine exit status; check private supervisor.log"
                            .into(),
                    );
                    stopping.get_or_insert(Instant::now());
                }
            }
        }
        if child_status.is_some() {
            exited.get_or_insert(Instant::now());
            reap_adopted();
        }
        // The marker file still works when the record cannot be read.
        if cancel_marker.exists() {
            stopping.get_or_insert(Instant::now());
        }
        // Only deserialize `state.json` when its metadata changes or a previous
        // read failed; avoids 10 Hz full-JSON parsing on healthy jobs.
        let current_stamp = state_stamp(&state_file);
        match current_stamp {
            Ok(stamp) if last_state_stamp == Some(stamp) && read_failures == 0 => {}
            Ok(stamp) => match w.record(id) {
                Ok(Some(r)) => {
                    read_failures = 0;
                    last_state_stamp = Some(stamp);
                    if r.cancel {
                        stopping.get_or_insert(Instant::now());
                    }
                }
                Ok(None) => {
                    read_failures += 1;
                    if read_failures == STATE_READ_FAILURES {
                        eprintln!("Engine state monitor failed: job record disappeared");
                        monitor_error = Some(
                            "Worker could not read job state; check private supervisor.log".into(),
                        );
                        stopping.get_or_insert(Instant::now());
                    }
                }
                Err(e) => {
                    read_failures += 1;
                    if read_failures == STATE_READ_FAILURES {
                        eprintln!("Engine state monitor failed: {e:#}");
                        monitor_error = Some(
                            "Worker could not read job state; check private supervisor.log".into(),
                        );
                        stopping.get_or_insert(Instant::now());
                    }
                }
            },
            Err(e) => {
                read_failures += 1;
                if read_failures == STATE_READ_FAILURES {
                    eprintln!("Engine state monitor failed: {e:#}");
                    monitor_error = Some(
                        "Worker could not read job state; check private supervisor.log".into(),
                    );
                    stopping.get_or_insert(Instant::now());
                }
            }
        }
        let sample_due = Instant::now() >= next_sample;
        let descendants = if child_status.is_some() || stopping.is_some() || sample_due {
            Some(supervised::descendants(std::process::id()))
        } else {
            None
        };
        // The group check covers a member that a children snapshot misses.
        let group_alive = child_status.is_some() && supervised::signal_group(group, 0);
        if child_status.is_some()
            && descendants.as_deref().is_some_and(<[u32]>::is_empty)
            && !group_alive
        {
            empty_snapshots += 1;
            if empty_snapshots == 3 {
                break;
            }
        } else {
            empty_snapshots = 0;
            if stopping.is_none() && exited.is_some_and(|at: Instant| at.elapsed() >= EXIT_GRACE) {
                monitor_error = Some(
                    "Engine exited with child processes still active; check private supervisor.log"
                        .into(),
                );
                stopping = Some(Instant::now());
            }
        }
        if sample_due {
            next_sample = Instant::now() + interval;
            if let Err(e) = supervised::trim_log(&stderr, w.cfg.engine_log_cap_bytes) {
                eprintln!("Engine log could not be cut: {e:#}");
            }
            if stopping.is_none() && child_status.is_none() {
                if fs::metadata(&output).is_ok_and(|m| m.len() > LIMIT) {
                    monitor_error = Some("Engine output exceeded its limit".into());
                    stopping = Some(Instant::now());
                }
                let pids = descendants.as_deref().unwrap_or(&[]);
                let idle = activity.idle(pids, &[&stderr, &output, &progress_file]);
                // Waiting in an admission queue uses no CPU and is not a stall.
                let state = report::live(base, &job.kind, wrapped, report::now());
                if waiting
                    || state.starts_with("Waiting")
                    || state.starts_with("Starting admission")
                {
                    activity.reset();
                } else if idle >= stall {
                    monitor_error = Some(format!(
                        "Engine made no progress for {} s (engine_stall_secs)",
                        stall.as_secs()
                    ));
                    stopping = Some(Instant::now());
                }
            }
        }
        if let Some(start) = stopping {
            // A queue stops its command and gives its ticket back first.
            let grace = Duration::from_secs(if queued { 20 } else { 2 });
            match stop_action(start.elapsed(), grace, UNKILLABLE_GRACE) {
                StopAction::Abandon => {
                    eprintln!(
                        "Engine or descendant processes remained unkillable {} s after SIGKILL; abandoning wait",
                        UNKILLABLE_GRACE.as_secs()
                    );
                    monitor_error.get_or_insert_with(|| {
                        "Engine or descendant processes did not exit after SIGKILL; check private supervisor.log"
                            .into()
                    });
                    break;
                }
                action => {
                    let signal = match action {
                        StopAction::Term => libc::SIGTERM,
                        StopAction::Kill => libc::SIGKILL,
                        StopAction::Abandon => unreachable!(),
                    };
                    // Signal the group only while it still belongs to this engine.
                    if child_status.is_none() || group_alive {
                        supervised::signal_group(group, signal);
                    }
                    let pids =
                        descendants.unwrap_or_else(|| supervised::descendants(std::process::id()));
                    for pid in pids.into_iter().rev() {
                        signal_descendant(pid, signal);
                    }
                }
            }
        }
        thread::sleep(Duration::from_millis(100));
    }
    let _ = supervised::trim_log(&stderr, w.cfg.engine_log_cap_bytes);
    if let Some(e) = monitor_error {
        bail!("{e}");
    }
    let status = child_status.context("engine status lost")?;
    if !status.success() {
        bail!("{}", report::engine_exit(base, status));
    }
    let mut value: Value = match load(&output) {
        Ok(value) => value,
        Err(_) => bail!(
            "Engine output is not a single bounded JSON result; check private engine-output.json"
        ),
    };
    ensure!(
        value.is_object(),
        "Engine output is not a JSON object; check private engine-output.json"
    );
    if let Some(chosen) = scores {
        // A standalone score pins no device: the chosen one must have run.
        ensure!(
            value["device"]
                .as_str()
                .is_some_and(|ran| Device::of(ran) == chosen)
                && value["precision"] == "float32",
            "neuron scores need float32 on the {}, and the engine reported {} on {}",
            chosen.name(),
            value["precision"],
            value["device"]
        );
    }
    let queued_secs = admitted_at.duration_since(started).as_secs();
    if matches!(job.kind.as_str(), judge::JOB | neuron_score::JOB) && queued_secs > 0 {
        value["queued_secs"] = json!(queued_secs);
    }
    if let Some(req) = hgn_request {
        ensure!(
            value["kind"] == hgn_edit::JOB && value.as_object().is_some_and(|o| o.len() == 2),
            "invalid HGN edit result"
        );
        let report: hgn_edit::Report = serde_json::from_value(value["report"].clone())?;
        req.verify(&report)?;
        let private = work.join(hgn_edit::PRIVATE);
        let file = weight_source::open_regular(&private.join(hgn_edit::MODEL))?;
        ensure!(
            file.metadata()?.len()
                == weight_source::open_regular(&job.inputs[0].path)?
                    .metadata()?
                    .len(),
            "native HGN edit changed the checkpoint size"
        );
        ensure!(
            load::<Value>(&private.join(hgn_edit::REPORT))? == value["report"],
            "HGN edit report file does not match the engine receipt"
        );
        return Ok(value);
    }
    if let Some((options, _, feedback)) = hgn_check {
        let report: hgn_checks::Report = serde_json::from_value(value.clone())?;
        report.verify(&options.request, &feedback)?;
        ensure!(
            w.cfg.engine_env.get(trace::HGN_PYTHON_SHA256) == Some(&report.executable_sha256),
            "HGN check Python pin does not match the worker"
        );
        return Ok(value);
    }
    if job.kind == behavior_direction::JOB {
        if hgn_direction {
            let configured_pin = w
                .cfg
                .engine_env
                .get(trace::HGN_PYTHON_SHA256)
                .map(String::as_str);
            ensure!(
                configured_pin.is_some() && value["executable_sha256"].as_str() == configured_pin,
                "HGN direction Python pin does not match the worker"
            );
        }
        behavior_direction::Request::parse(&job.options)?.verify_result(
            &value,
            job.inputs[0].extra["id"].as_str().unwrap_or_default(),
            job.inputs[0].extra["sha256"].as_str().unwrap_or_default(),
            &job.inputs[0].kind,
        )?;
        return Ok(value);
    }
    if job.kind == qwen4_direction::SCREEN {
        let req = qwen4_direction::Screen::parse(&job.options)?;
        ensure!(
            job.inputs[0].extra["sha256"] == req.model_sha256,
            "Qwen4 screen input hash mismatch"
        );
        req.verify(
            &value,
            job.inputs[0].extra["id"].as_str().unwrap_or_default(),
        )?;
        return Ok(value);
    }
    if job.kind == ablation_search::SCREEN {
        let req = ablation_search::ScreenRequest::parse(&job.options)?;
        ensure!(
            job.inputs[0].extra["sha256"] == req.model_sha256,
            "screen input hash mismatch"
        );
        serde_json::from_value::<ablation_search::ScreenReport>(value.clone())?.verify(&req)?;
        return Ok(value);
    }
    if job.kind == ablation_search::hgn::JOB {
        let req = ablation_search::hgn::Request::parse(&job.options)?;
        ensure!(
            job.inputs[0].extra["sha256"] == req.model_sha256,
            "screen HGN input hash mismatch"
        );
        let executable = w
            .cfg
            .engine_env
            .get(trace::HGN_PYTHON_SHA256)
            .context("missing worker HGN Python pin")?;
        serde_json::from_value::<ablation_search::hgn::Report>(value.clone())?
            .verify(&req, Some(executable))?;
        return Ok(value);
    }
    if job.kind == scratch_eval::CHECKS {
        let hashes = std::array::from_fn(|i| {
            job.inputs[i]
                .extra
                .get("sha256")
                .and_then(Value::as_str)
                .unwrap_or_default()
        });
        let runner = w
            .cfg
            .engine_env
            .get(scratch_eval::RUNNER_SHA)
            .context("scratch checks runner pin is missing")?;
        let options = scratch_eval::check_options(&job.options)?;
        scratch_eval::check_report(&value, hashes, runner, &options)?;
        return Ok(value);
    }
    if job.kind == locate_edit::JOB {
        let request = locate_edit::Request::parse(&job.options)?;
        let pin = request.edit.backend.pin();
        let factors: locate_edit::Factors = serde_json::from_value(value["factors"].clone())?;
        factors.verify(
            &request,
            job.inputs[0].extra["sha256"].as_str().unwrap_or_default(),
        )?;
        ensure!(
            value["kind"] == locate_edit::JOB
                && value["parent_sha256"] == job.inputs[1].extra["sha256"]
                && value["executable_sha256"] == pin.sha256
                && value["lanternfish_commit"] == pin.commit,
            "private edit receipt does not match input or executable pin"
        );
        return Ok(value);
    }
    if heretic::job(&job.kind) {
        let spec = heretic::Options::parse(&job.kind, &job.options)?;
        let runtime = Path::new(
            w.cfg
                .engine_env
                .get(heretic::RUNTIME)
                .context("Missing Heretic runtime")?,
        )
        .canonicalize()?;
        spec.verify(&value, Some(&runtime.join("runs")))?;
        ensure!(
            job.inputs[0].extra["sha256"] == spec.base_sha256
                && heretic::indexed(&job.kind, &job.inputs[0].kind)
                    == (value["journal"]["source_format"] == "indexed_hf"),
            "Heretic base input changed"
        );
        return Ok(value);
    }
    if job.kind == scratch_eval::GGUF {
        ensure!(
            value["kind"] == "convert"
                && value["output_format"] == "gguf"
                && value["gguf_type"] == "BF16"
                && value["file_verification"]["status"] == "passed"
                && value["inputs"][0]["sha256"] == job.inputs[0].extra["sha256"]
                && value["artifact"]["path"].as_str().map(Path::new)
                    == Some(work.join("converted.gguf").as_path())
                && value["artifact"]["kind"] == "gguf",
            "Scratch GGUF did not return a verified conversion receipt"
        );
    }
    if job.kind == trace::JOB {
        let request = trace::Request::worker(&job.options, job.prompt.as_deref())?;
        let runtime_matches = if trace::is_hgn(&job.inputs[0].kind) {
            let python_pin = w
                .cfg
                .engine_env
                .get(trace::HGN_PYTHON_SHA256)
                .map(String::as_str);
            value["runtime"] == trace::HGN_RUNTIME
                && value["runtime_sha256"] == trace::HGN_RUNTIME_SHA256.trim_end()
                && python_pin.is_some()
                && value["executable_sha256"].as_str() == python_pin
                && ["sidecar", "config", "tokenizer"]
                    .into_iter()
                    .all(|name| value["assets_sha256"][name].as_str().is_some_and(is_digest))
        } else {
            let (_, _, sha, commit) = request.lanternfish_runtime()?.pins();
            value["lanternfish_commit"] == commit && value["executable_sha256"] == sha
        };
        ensure!(
            value["kind"] == trace::JOB
                && value["schema_version"] == 1
                && value["model_id"].is_string()
                && value["model_id"] == job.inputs[0].extra["id"]
                && value["model_sha256"].as_str().is_some_and(is_digest)
                && value["model_sha256"] == job.inputs[0].extra["sha256"]
                && value.get("gguf_projection")
                    == request
                        .gguf_projection
                        .as_ref()
                        .map(|p| p.receipt())
                        .as_ref()
                && runtime_matches,
            "trace receipt does not match resolved input and runtime"
        );
        let exports: Vec<trace::Export> = serde_json::from_value(value["prompts"].clone())?;
        let root = work.join(trace::JOB);
        ensure!(
            fs::symlink_metadata(&root)?.is_dir()
                && fs::read_dir(&root)?.count() == request.prompts.len()
                && exports.len() == request.prompts.len(),
            "incomplete trace results"
        );
        let mut spec = request.capture;
        let cap = spec.byte_cap;
        for (i, export) in exports.into_iter().enumerate() {
            let dir = root.join(i.to_string());
            ensure!(
                trace::verify(&dir, &spec)? == export,
                "trace receipt does not match export"
            );
            if let Some(projection) = &request.gguf_projection {
                trace::verify_interventions(&dir, &export, &projection.applied_sites())?;
            } else {
                trace::verify_interventions(&dir, &export, &request.interventions)?;
            }
            if trace::is_hgn(&job.inputs[0].kind) {
                trace::verify_hgn_projection(&dir, &export, request.hgn_projection.as_ref())?;
                if let Some(projection) = &request.hgn_projection {
                    ensure!(
                        value["assets_sha256"] == serde_json::to_value(&projection.assets_sha256)?,
                        "trace used different HGN direction assets"
                    );
                }
            }
            spec.byte_cap -= export.bytes;
        }
        ensure!(
            value["bytes"].as_u64() == Some(cap - spec.byte_cap),
            "invalid trace receipt byte count"
        );
        return Ok(value);
    }
    if job.kind == sensitivity::JOB {
        let (request, revision) = sensitivity::Request::resolved(&job.options)?;
        let input = &job.inputs[0];
        request.check_model(input.extra["sha256"].as_str().unwrap_or_default())?;
        let model_id = input.extra["id"]
            .as_str()
            .context("missing sensitivity source ID")?;
        let artifact: sensitivity::Artifact = serde_json::from_value(value)?;
        artifact.check(&request, model_id, &revision)?;
        ensure!(
            w.cfg.engine_env.get(sensitivity::MANIFEST_SHA) == Some(&artifact.manifest_sha256),
            "sensitivity artifact runtime SHA-256 does not match worker pin"
        );
        return Ok(serde_json::to_value(artifact)?);
    }
    if job.kind == circuit::JOB {
        let request = circuit::Request::parse(&job.options)?;
        let input = &job.inputs[0];
        request.check_model(input.extra["sha256"].as_str().unwrap_or_default())?;
        let model_id = input.extra["id"]
            .as_str()
            .context("missing circuit source ID")?;
        let artifact: circuit::Artifact = serde_json::from_value(value)?;
        artifact.check(&request, model_id)?;
        ensure!(
            w.cfg.engine_env.get(sensitivity::MANIFEST_SHA) == Some(&artifact.manifest_sha256),
            "circuit artifact runtime SHA-256 does not match worker pin"
        );
        return Ok(serde_json::to_value(artifact)?);
    }
    if job.kind == damage::JOB {
        let request = damage::Request::parse(&job.options)?;
        let [a, b] = job.inputs.as_slice() else {
            bail!("missing damage map sources")
        };
        let ids = [
            a.extra["id"].as_str().context("missing reference ID")?,
            b.extra["id"].as_str().context("missing quantized ID")?,
        ];
        damage::check_result(&request, &value, ids)?;
        ensure!(
            w.cfg
                .engine_env
                .get(sensitivity::MANIFEST_SHA)
                .map(String::as_str)
                == value["manifest_sha256"].as_str(),
            "damage artifact runtime SHA-256 does not match worker pin"
        );
        return Ok(value);
    }
    if w.cfg.hy4_plan.as_ref().is_some_and(|p| p.encode.is_some()) {
        let artifact = &value["artifact"];
        let file = work.join(hy4::FILE);
        let receipt = work.join(hy4::RECEIPT);
        let file_metadata = fs::symlink_metadata(&file)?;
        let receipt_metadata = fs::symlink_metadata(&receipt)?;
        ensure!(
            value["kind"] == "hy4_gate_encode"
                && value["verified"] == true
                && artifact["kind"] == "gguf"
                && artifact["bytes"] == file_metadata.len()
                && file_metadata.is_file()
                && file_metadata.nlink() == 1
                && receipt_metadata.is_file()
                && receipt_metadata.nlink() == 1
                && receipt_metadata.len() <= 1 << 20
                && artifact["sha256"].as_str().is_some_and(is_digest)
                && artifact["path"].as_str().map(Path::new) == Some(file.as_path())
                && value["receipt_path"].as_str().map(Path::new) == Some(receipt.as_path())
                && load::<Value>(&receipt)? == value
                && fs::read_dir(&work)?.count() == 2,
            "Hy4 encode did not return a verified fixed-path receipt"
        );
        return Ok(value);
    }
    if w.cfg.hy4_plan.is_some() {
        ensure!(
            value["kind"] == "hy4_plan"
                && value["payload_verified"] == false
                && value["runtime_ready"] == false
                && value.get("artifact").is_none()
                && fs::read_dir(&work)?.next().is_none(),
            "Hy4 planner did not return an artifact-free metadata receipt"
        );
        return Ok(value);
    }
    if let Some(download) = download {
        let existing = job.kind == hf_download::REGISTER;
        let spec = if existing {
            hf_download::Spec::registration(&job.options)?
        } else {
            hf_download::Spec::parse(&job.options)?
        };
        let mut path = if existing {
            job.inputs[0].path.clone()
        } else {
            work.join("download")
        };
        if let Some(filename) = &spec.filename {
            path.push(filename);
        }
        ensure!(
            value["kind"] == job.kind
                && value["verified"] == true
                && value["repo_id"] == spec.repo_id
                && value["revision"] == spec.revision
                && value.get("filename").map(Value::as_str) == spec.filename.as_deref().map(Some)
                && value["commit"].as_str().is_some_and(|commit| {
                    hf_download::is_commit(commit)
                        && (!hf_download::is_commit(&spec.revision) || commit == spec.revision)
                })
                && value["artifact"]["path"].as_str().map(Path::new) == Some(path.as_path())
                && value["artifact"]["kind"] == spec.artifact_kind()
                && value["artifact"]["bytes"]
                    .as_u64()
                    .is_some_and(|n| n > 0 && n <= download.max_bytes),
            "Download engine did not return a verified managed artifact"
        );
        hf_download::validate_files(&spec, &value)?;
        if existing {
            ensure!(
                value["library_model_id"] == job.inputs[0].extra["id"],
                "snapshot receipt has the wrong Library ID"
            );
            return Ok(value);
        }
        let data = download_stage(w).join("data");
        let mut staging = value.clone();
        let mut path = data.clone();
        if let Some(name) = spec.filename.as_deref() {
            path.push(name);
            // A selected artifact is exactly one file; do not expand split GGUF names.
            staging["artifact"]["kind"] = json!("safetensors");
        }
        staging["artifact"]["path"] = json!(path);
        let mut emit = w.progress_callback(id)?;
        if let Err(e) = verify_artifact(
            &data,
            &staging,
            &mut progress::Reporter::new(&mut emit, None),
        ) {
            eprintln!("Download staging verification failed: {e:#}");
            bail!("Download artifact failed worker validation");
        }
        return Ok(value);
    }
    if publish.is_some() {
        hf_download::verify_publication(
            &hf_download::PublishSpec::parse(&job.options)?,
            &job.inputs[0].extra["id"],
            &value,
        )?;
        return Ok(value);
    }
    if job.kind == brewery_worker::exl3_layer::JOB {
        use brewery_worker::exl3_layer::{FILE, MAX_OUTPUT, Spec};
        let source = &job.inputs[0];
        Spec::parse(&job.options)?.check_receipt(&source.host, &value)?;
        let path = work.join(FILE);
        ensure!(
            value["artifact"]["path"].as_str().map(Path::new) == Some(&path)
                && fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.len() <= MAX_OUTPUT)
                && value["inputs"][0]["sha256"] == source.extra["sha256"]
                && value["inputs"][0]["bundle_sha256"] == source.extra["bundle_sha256"],
            "EXL3 artifact is not the verified layer from the resolved source"
        );
    }
    if job.kind == qsa::JOB {
        qsa::check_receipt(
            &qsa::Spec::parse(&job.options)?,
            &job.inputs[0].host,
            &value,
        )?;
        qsa::check_teacher_digest(
            &job.inputs[0],
            value["teacher"]["sha256"]
                .as_str()
                .context("QSA teacher digest missing")?,
        )?;
        for (index, input) in job.inputs.iter().enumerate() {
            let receipt = &value["inputs"][index];
            ensure!(
                receipt["id"] == input.extra["id"]
                    && receipt["path"].as_str().map(Path::new) == Some(&input.path)
                    && receipt["bundle_sha256"] == input.extra["bundle_sha256"],
                "QSA receipt does not match the resolved input identity"
            );
        }
        let output = work.join(qsa::OUTPUT);
        let mut emit = w.progress_callback(id)?;
        let mut reporter = progress::Reporter::new(
            &mut emit as &mut dyn FnMut(&ProgressDetail) -> Result<()>,
            None,
        );
        ensure!(
            fs::read_dir(&output)?.count() == 2,
            "unexpected QSA outputs"
        );
        for (key, leaf) in [("artifact", qsa::FILE), ("metrics_file", qsa::METRICS)] {
            let path = output.join(leaf);
            let metadata = fs::symlink_metadata(&path)?;
            ensure!(
                value[key]["path"].as_str().map(Path::new) == Some(&path)
                    && metadata.is_file()
                    && metadata.nlink() == 1
                    && Some(metadata.len()) == value[key]["bytes"].as_u64(),
                "invalid QSA output file"
            );
            verify_artifact(&work, &json!({"artifact":value[key]}), &mut reporter)?;
        }
        ensure!(
            decode_limited::<Value>(File::open(output.join(qsa::METRICS))?, qsa::METRICS_LIMIT)?
                == value["metrics"],
            "QSA metrics file does not match the result"
        );
        qsa::check_indexer(
            &mut File::open(output.join(qsa::FILE))?,
            value["metrics"]["source_config_sha256"]
                .as_str()
                .context("QSA config SHA-256 missing")?,
        )?;
        return Ok(value);
    }
    if job.kind == "weight_apply" {
        let source = job.inputs.first().context("weight apply has no source")?;
        let filename = match source.kind.as_str() {
            "gguf" => "edited.gguf",
            "hgn" => {
                ensure!(
                    value["source_format"] == "hgn",
                    "weight apply did not attest HGN format"
                );
                "edited.hgn"
            }
            "hf" | "safetensors" => {
                ensure!(
                    value["source_format"] == source.kind
                        && value["proposal_sha256"].is_string()
                        && value["proposal_sha256"] == job.options["proposal_sha256"],
                    "weight apply receipt did not bind SafeTensors format and approval"
                );
                if source.kind == "hf" {
                    "edited.hf"
                } else {
                    "edited.safetensors"
                }
            }
            _ => bail!("invalid weight apply source format"),
        };
        ensure!(
            value["kind"] == "weight_apply"
                && value["verified"] == true
                && value["report"]["verified"] == true
                && value["report"]["source_sha256"] == job.options["source_sha256"]
                && value["artifact"]["kind"] == source.kind
                && value["artifact"]["path"].as_str().map(Path::new)
                    == Some(work.join(filename).as_path())
                && value["artifact"]["sha256"] == value["report"]["output_sha256"],
            "weight apply did not return a verified edited artifact"
        );
        if job.options["packed"] == true {
            ensure!(
                value["packed"] == true
                    && value["proposal_sha256"].is_string()
                    && value["proposal_sha256"] == job.options["proposal_sha256"],
                "weight apply receipt did not bind packed approval"
            );
        } else {
            ensure!(
                value.get("packed").is_none(),
                "unexpected packed apply receipt"
            );
        }
    }
    let mut emit = w.progress_callback(id)?;
    if let Err(e) = verify_artifact(&work, &value, &mut progress::Reporter::new(&mut emit, None)) {
        eprintln!("Engine artifact verification failed: {e:#}");
        bail!(
            "Engine artifact failed worker validation; check the private supervisor.log for path, size or checksum details"
        );
    }
    Ok(value)
}

fn verify_artifact(work: &Path, result: &Value, reporter: &mut progress::Notify<'_>) -> Result<()> {
    let Some(artifact) = result.get("artifact") else {
        return Ok(());
    };
    let path = PathBuf::from(artifact["path"].as_str().context("artifact path missing")?);
    let p = cache::authorized(&path, &[work.to_owned()])?;
    let kind = artifact["kind"].as_str().context("artifact kind missing")?;
    if result["kind"] == "weight_apply" && weight_source::supports(kind) {
        weight_source::inventory(&p, kind)?;
    }
    let d = cache::describe(&p, kind, work, "verify_output", reporter)?;
    ensure!(
        d.root.starts_with(work),
        "artifact bundle outside private workdir"
    );
    let sha = if d.bundle.entry == "." {
        d.bundle.digest.clone()
    } else {
        d.bundle
            .files
            .iter()
            .find(|f| f.path == d.bundle.entry)
            .context("artifact entry missing")?
            .sha256
            .clone()
    };
    ensure!(
        artifact["sha256"].as_str() == Some(&sha),
        "artifact SHA-256 does not match"
    );
    ensure!(
        artifact["bytes"].as_u64() == Some(d.bundle.bytes()?),
        "artifact size does not match"
    );
    if let Some(digest) = artifact.get("bundle_sha256") {
        ensure!(
            digest.as_str() == Some(&d.bundle.digest),
            "artifact bundle SHA-256 does not match"
        );
    }
    if result["kind"] == "weight_apply" && kind == "hf" {
        ensure!(
            artifact["bundle_sha256"] == d.bundle.digest
                && artifact["files"] == to_value(&d.bundle.files)?,
            "edited HF artifact manifest does not match"
        );
    }
    Ok(())
}

fn ppid(pid: u32) -> Option<u32> {
    let s = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    s.rsplit_once(')')?
        .1
        .split_ascii_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

fn signal_descendant(pid: u32, sig: i32) {
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 {
        return;
    }
    let f = unsafe { File::from_raw_fd(fd as i32) };
    let mut p = pid;
    for _ in 0..256 {
        let Some(parent) = ppid(p) else {
            return;
        };
        if parent == std::process::id() {
            unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    f.as_raw_fd(),
                    sig,
                    std::ptr::null::<libc::siginfo_t>(),
                    0,
                );
            }
            return;
        }
        if parent <= 1 {
            break;
        }
        p = parent;
    }
}

fn reap_adopted() {
    loop {
        if unsafe { libc::waitpid(-1, std::ptr::null_mut(), libc::WNOHANG) } <= 0 {
            break;
        }
    }
}

#[cfg(test)]
mod limit_tests {
    use super::*;

    #[test]
    fn a_wait_for_admission_ends_and_the_run_limits_start_at_admission() {
        let hours = |h: u64| Duration::from_secs(h * 3600);
        let deadline = hours(12);
        let limit = |scoring, waiting, since_start, since_admitted| {
            run_limit(scoring, waiting, since_start, since_admitted, deadline)
        };
        let wait = Duration::from_secs(GPU_QUEUE_WAIT);
        assert_eq!(limit(false, true, wait, wait), None);
        let error = limit(true, true, ADMISSION_LIMIT, ADMISSION_LIMIT).unwrap();
        assert!(error.contains("GPU queue"), "{error}");
        // Two hours in the queue take nothing from the six hours of scoring.
        assert_eq!(limit(true, false, hours(7), hours(5)), None);
        assert!(
            limit(true, false, hours(8), hours(6))
                .unwrap()
                .contains("six-hour")
        );
        assert_eq!(limit(false, false, hours(14), hours(11)), None);
        assert!(
            limit(false, false, hours(14), hours(12))
                .unwrap()
                .contains("deadline")
        );
    }

    #[test]
    fn stop_action_escalates_from_term_to_kill_to_abandon() {
        let grace = Duration::from_secs(2);
        let unkillable = Duration::from_secs(30);
        assert_eq!(
            stop_action(Duration::from_millis(500), grace, unkillable),
            StopAction::Term
        );
        assert_eq!(
            stop_action(Duration::from_secs(2), grace, unkillable),
            StopAction::Kill
        );
        assert_eq!(
            stop_action(Duration::from_secs(31), grace, unkillable),
            StopAction::Kill
        );
        assert_eq!(
            stop_action(Duration::from_secs(32), grace, unkillable),
            StopAction::Abandon
        );
    }
}
