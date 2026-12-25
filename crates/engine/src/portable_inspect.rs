//! Read-only portable weight inspection on the input host. The engine only
//! validates the request and the returned page; the operator-configured Python
//! CLI owns every container format and never executes model code.
use crate::{progress::Progress, supervise, Job};
use anyhow::{bail, ensure, Context, Result};
use brewery_worker::portable_inspect;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::Seek,
    os::unix::{fs::PermissionsExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

/// The CLI caps one page at 1 MiB; allow framing headroom plus the error log.
const STDOUT_LIMIT: u64 = 2 << 20;
const STDERR_LIMIT: u64 = 64 << 10;
/// Headroom over the CLI's own 60 s CPU and 2 GiB address-space caps.
const MEMORY: u64 = 3 << 30;
const CPU_SECONDS: u64 = 150;
const TIMEOUT: Duration = Duration::from_secs(300);

fn canonical_executable(var: &str, executable: bool) -> Result<PathBuf> {
    let path = PathBuf::from(
        env::var_os(var).with_context(|| format!("{var} is not configured on this worker"))?,
    );
    ensure!(path.is_absolute(), "{var} must be an absolute path");
    // Validate the resolved target, but launch the original path: resolving a
    // venv interpreter symlink would bypass the venv's own dependencies.
    let resolved = path
        .canonicalize()
        .with_context(|| format!("open {var} path {}", path.display()))?;
    let meta = fs::symlink_metadata(&resolved)?;
    ensure!(
        meta.is_file() && (!executable || meta.permissions().mode() & 0o111 != 0),
        "{} must resolve to a regular {}",
        var,
        if executable { "executable" } else { "file" }
    );
    Ok(path)
}

pub(crate) fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    ensure!(
        job.prompt.is_none(),
        "portable inspection does not accept prompts"
    );
    let [input] = job.inputs.as_slice() else {
        bail!("portable inspection needs exactly one input");
    };
    ensure!(
        portable_inspect::eligible(&input.kind),
        "portable inspection does not accept this input kind"
    );
    let options = portable_inspect::options(&job.options).map_err(anyhow::Error::msg)?;
    // The interpreter must be executable; the CLI is a script argument, not a
    // directly launched program.
    let python = canonical_executable(portable_inspect::PYTHON, true)?;
    let tool = canonical_executable(portable_inspect::TOOL, false)?;
    let work = tempfile::tempdir_in(cwd)?;
    let mut command = Command::new(&python);
    command
        .current_dir(work.path())
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", work.path())
        .env("TMPDIR", work.path())
        .env("LC_ALL", "C")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .arg("-I")
        .arg("-B")
        .arg(&tool)
        .arg(&input.path)
        .arg(options.to_json().to_string());
    unsafe {
        command.pre_exec(move || {
            let limit = libc::rlimit {
                rlim_cur: MEMORY,
                rlim_max: MEMORY,
            };
            if libc::setrlimit(libc::RLIMIT_AS, &limit) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            let cpu = libc::rlimit {
                rlim_cur: CPU_SECONDS,
                rlim_max: CPU_SECONDS,
            };
            if libc::setrlimit(libc::RLIMIT_CPU, &cpu) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let _phase = progress.start("inspect", "items", None);
    let mut stdout = tempfile::tempfile_in(work.path())?;
    let mut stderr = tempfile::tempfile_in(work.path())?;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .process_group(0)
        .spawn()
        .context("cannot start the portable inspection runtime")?;
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        let size = |file: &fs::File| file.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
        if size(&stdout) > STDOUT_LIMIT
            || size(&stderr) > STDERR_LIMIT
            || started.elapsed() >= TIMEOUT
        {
            supervise::kill_group(&mut child);
            bail!("portable inspection exceeded its output or time limit");
        }
        thread::sleep(Duration::from_millis(20));
    };
    if !status.success() {
        stderr.rewind()?;
        let raw = crate::bounded(stderr, STDERR_LIMIT)?;
        let detail = String::from_utf8_lossy(&raw);
        let detail = detail.trim();
        bail!(
            "portable inspection failed ({status}){}",
            if detail.is_empty() {
                String::new()
            } else {
                format!(": {}", detail.chars().take(512).collect::<String>())
            }
        );
    }
    stdout.rewind()?;
    let report: Value = serde_json::from_slice(&crate::bounded(stdout, STDOUT_LIMIT)?)
        .context("the inspection tool did not return a single JSON value")?;
    portable_inspect::check_report(&report, &options).map_err(anyhow::Error::msg)?;
    Ok(json!({
        "kind": portable_inspect::JOB,
        "host": input.host,
        "report": report,
    }))
}
