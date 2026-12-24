//! Supervision of child processes: a deadline, stall detection, an output cap
//! and a process-group kill. The worker uses it for its own children; the
//! engine can use it too.
use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::{BTreeSet, hash_map::DefaultHasher},
    fs::{self, File},
    hash::{Hash, Hasher},
    io::{ErrorKind, Read, Seek, SeekFrom, Write},
    os::{fd::AsRawFd, unix::process::CommandExt},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

/// Stderr bytes that `capture` keeps.
const STDERR_TAIL: usize = 64 * 1024;

/// Give the child its own process group, so one signal reaches all of its
/// members, and kill it if the thread that spawned it ends.
pub fn isolate(command: &mut Command) {
    let parent = std::process::id() as libc::pid_t;
    command.process_group(0);
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() != parent {
                return Err(std::io::Error::other("supervising parent exited"));
            }
            Ok(())
        });
    }
}

/// Signal all members of the group of an isolated child. Signal 0 only asks
/// whether the group has a member.
pub fn signal_group(pgid: u32, signal: i32) -> bool {
    pgid > 1 && unsafe { libc::killpg(pgid as libc::pid_t, signal) } == 0
}

pub fn children(pid: u32) -> Vec<u32> {
    let Ok(tasks) = fs::read_dir(format!("/proc/{pid}/task")) else {
        return Vec::new();
    };
    let mut pids = Vec::new();
    for task in tasks.flatten() {
        let list = fs::read_to_string(task.path().join("children")).unwrap_or_default();
        pids.extend(
            list.split_ascii_whitespace()
                .filter_map(|s| s.parse::<u32>().ok()),
        );
    }
    pids
}

pub fn descendants(root: u32) -> Vec<u32> {
    let mut seen = BTreeSet::new();
    let mut remaining = children(root);
    let mut ordered = Vec::new();
    while let Some(pid) = remaining.pop() {
        if seen.insert(pid) {
            ordered.push(pid);
            remaining.extend(children(pid));
        }
    }
    ordered
}

/// Measures how long a set of processes has done no work. Work is CPU time,
/// read or written bytes, a new or ended process, or a changed output file.
pub struct Activity {
    seen: u64,
    since: Instant,
}

impl Default for Activity {
    fn default() -> Self {
        Self {
            seen: 0,
            since: Instant::now(),
        }
    }
}

impl Activity {
    pub fn reset(&mut self) {
        self.since = Instant::now();
    }

    /// Returns the time since the last observed work.
    pub fn idle(&mut self, pids: &[u32], files: &[&Path]) -> Duration {
        let mut hash = DefaultHasher::new();
        for pid in pids {
            pid.hash(&mut hash);
            if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat"))
                && let Some((_, fields)) = stat.rsplit_once(')')
            {
                // utime and stime are fields 14 and 15 of proc_pid_stat(5).
                fields
                    .split_ascii_whitespace()
                    .skip(11)
                    .take(2)
                    .for_each(|field| field.hash(&mut hash));
            }
            if let Ok(io) = fs::read_to_string(format!("/proc/{pid}/io")) {
                io.hash(&mut hash);
            }
        }
        for file in files {
            if let Ok(metadata) = fs::metadata(file) {
                metadata.len().hash(&mut hash);
                metadata.modified().ok().hash(&mut hash);
            }
        }
        let seen = hash.finish();
        if seen != self.seen {
            self.seen = seen;
            self.reset();
        }
        self.since.elapsed()
    }
}

/// Keep a log that is opened for append below `cap` bytes. It keeps the newest
/// part. A writer can lose a few lines while the log is cut.
pub fn trim_log(path: &Path, cap: u64) -> Result<()> {
    let length = fs::metadata(path)?.len();
    if length <= cap {
        return Ok(());
    }
    let keep = (cap / 2).min(1024 * 1024);
    let mut file = fs::OpenOptions::new().read(true).append(true).open(path)?;
    file.seek(SeekFrom::Start(length - keep))?;
    let mut tail = Vec::with_capacity(keep as usize);
    Read::by_ref(&mut file).take(keep).read_to_end(&mut tail)?;
    file.set_len(0)?;
    file.write_all(&tail)?;
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub deadline: Duration,
    /// Kill the child after this time without work.
    pub stall: Option<Duration>,
    /// The maximum stdout size.
    pub stdout: u64,
}

#[derive(Debug)]
pub struct Captured {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    /// The newest part of stderr.
    pub stderr: Vec<u8>,
}

fn nonblocking(file: &impl AsRawFd) -> Result<()> {
    let fd = file.as_raw_fd();
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    ensure!(
        flags >= 0 && unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } == 0,
        "cannot read child output without blocking"
    );
    Ok(())
}

/// Read what is available now. Returns whether there was any output.
fn drain(pipe: &mut impl Read, into: &mut Vec<u8>, keep: usize, tail: bool) -> Result<bool> {
    let mut chunk = [0; 8192];
    let mut any = false;
    // Bound one call, so that a fast writer cannot postpone the checks.
    for _ in 0..1024 {
        match pipe.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                any = true;
                into.extend_from_slice(&chunk[..n]);
                if tail && into.len() > keep {
                    into.drain(..into.len() - keep);
                } else if into.len() > keep {
                    break;
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(any)
}

struct Group(Child);

impl Drop for Group {
    fn drop(&mut self) {
        signal_group(self.0.id(), libc::SIGKILL);
        let _ = self.0.wait();
    }
}

/// Run a child to its end and collect its output. All members of its process
/// group are killed before this returns.
pub fn capture(command: &mut Command, limits: Limits) -> Result<Captured> {
    isolate(command);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = Group(command.spawn().context("cannot start the child process")?);
    let mut out = child.0.stdout.take().context("child stdout is missing")?;
    let mut err = child.0.stderr.take().context("child stderr is missing")?;
    nonblocking(&out)?;
    nonblocking(&err)?;
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let started = Instant::now();
    let mut activity = Activity::default();
    let mut next_sample = Instant::now();
    let cap = usize::try_from(limits.stdout).unwrap_or(usize::MAX);
    loop {
        let status = child.0.try_wait()?;
        let wrote = drain(&mut out, &mut stdout, cap, false)?
            | drain(&mut err, &mut stderr, STDERR_TAIL, true)?;
        ensure!(stdout.len() <= cap, "child output exceeded its limit");
        if let Some(status) = status {
            return Ok(Captured {
                status,
                stdout,
                stderr,
            });
        }
        ensure!(
            started.elapsed() < limits.deadline,
            "child process exceeded its deadline of {} s",
            limits.deadline.as_secs()
        );
        if wrote {
            activity.reset();
        }
        if let Some(stall) = limits.stall
            && Instant::now() >= next_sample
        {
            next_sample = Instant::now() + (stall / 4).min(Duration::from_secs(5));
            let mut pids = vec![child.0.id()];
            pids.extend(descendants(child.0.id()));
            if activity.idle(&pids, &[]) >= stall {
                bail!("child process made no progress for {} s", stall.as_secs());
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// Open a lock file that other processes use to see whether its holder lives.
pub fn lock_file(path: &Path) -> Result<File> {
    Ok(fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shell(script: &str) -> Command {
        let mut command = Command::new("/bin/sh");
        command.args(["-c", script]);
        command
    }

    fn limits() -> Limits {
        Limits {
            deadline: Duration::from_secs(20),
            stall: None,
            stdout: 1024,
        }
    }

    #[test]
    fn capture_collects_output_and_kills_the_group_that_outlives_the_child() {
        let started = Instant::now();
        let done = capture(&mut shell("sleep 30 & echo $!; echo note >&2"), limits()).unwrap();
        assert!(done.status.success() && started.elapsed() < Duration::from_secs(10));
        assert_eq!(done.stderr, b"note\n");
        let pid: u32 = String::from_utf8_lossy(&done.stdout)
            .trim()
            .parse()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while fs::read_to_string(format!("/proc/{pid}/stat"))
            .is_ok_and(|stat| !stat.contains(") Z "))
        {
            assert!(Instant::now() < until, "background member survived");
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn capture_enforces_the_deadline_the_stall_limit_and_the_output_cap() {
        let mut deadline = limits();
        deadline.deadline = Duration::from_millis(200);
        let error = capture(&mut shell("sleep 30"), deadline).unwrap_err();
        assert!(error.to_string().contains("deadline"), "{error}");

        let mut stall = limits();
        stall.stall = Some(Duration::from_millis(500));
        let error = capture(&mut shell("exec sleep 30"), stall).unwrap_err();
        assert!(error.to_string().contains("no progress"), "{error}");
        // A child that works is not stalled.
        let busy = "i=0; while [ $i -lt 15 ]; do i=$((i+1)); sleep .1; done";
        assert!(capture(&mut shell(busy), stall).unwrap().status.success());

        let error = capture(&mut shell("head -c 100000 /dev/zero"), limits()).unwrap_err();
        assert!(error.to_string().contains("limit"), "{error}");
    }

    #[test]
    fn a_long_log_keeps_its_newest_part() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("log");
        let mut bytes = vec![b'a'; 4096];
        bytes.extend_from_slice(b"newest");
        fs::write(&log, bytes).unwrap();
        trim_log(&log, 1024).unwrap();
        let kept = fs::read(&log).unwrap();
        assert_eq!(kept.len(), 512);
        assert!(kept.ends_with(b"newest"));
    }
}
