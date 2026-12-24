//! Run one helper with a deadline, stall detection, a log cap and a kill of its
//! whole process group.
//!
//! The deadline is a last resort and is long on purpose. A conversion can run
//! for hours. Stall detection is what ends a hung helper: it looks at the CPU
//! time, the I/O and the output of every process in the group.

use anyhow::{bail, ensure, Context, Result};
use std::{
    fs,
    io::{self, Read, Seek, SeekFrom, Write},
    os::unix::process::CommandExt,
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

pub(crate) const HOUR: Duration = Duration::from_secs(3600);
/// No CPU time, I/O or output for this long means the helper is hung.
pub(crate) const STALL: Duration = Duration::from_secs(30 * 60);
pub(crate) const LOG_LIMIT: u64 = 8 << 20;

#[derive(Clone, Copy)]
pub(crate) enum Stderr {
    /// Captured; counts toward the log cap.
    Capture,
    /// Copied live to the engine's stderr, up to the cap. Never a reason to kill.
    Relay,
    /// Discarded, for a helper whose messages can name credentials.
    Discard,
}

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub deadline: Duration,
    pub stall: Duration,
    pub log: u64,
    pub stderr: Stderr,
}

impl Limits {
    pub(crate) fn new(deadline: Duration) -> Self {
        Self {
            deadline,
            stall: STALL,
            log: LOG_LIMIT,
            stderr: Stderr::Capture,
        }
    }
}

pub(crate) struct Captured {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl Captured {
    /// The last `lines` lines of stderr, for an error message.
    pub(crate) fn tail(&self, lines: usize) -> String {
        let end = self.stderr.len();
        let text = String::from_utf8_lossy(&self.stderr[end.saturating_sub(2048)..]);
        let mut tail: Vec<_> = text.trim().lines().rev().take(lines).collect();
        tail.reverse();
        tail.join("\n")
    }
}

/// Start `cmd` as the leader of a new process group.
pub(crate) fn spawn(cmd: &mut Command) -> io::Result<Child> {
    cmd.process_group(0).spawn()
}

/// Kill the child, its process group and every descendant that left the group.
pub(crate) fn kill_group(child: &mut Child) {
    let members = members(child.id());
    // SAFETY: kill takes no pointers. The group id is our child's pid, which
    // stays reserved until the wait below.
    unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
    for (pid, _) in members {
        // SAFETY: as above.
        unsafe { libc::kill(pid as i32, libc::SIGKILL) };
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Every process in the helper's group, and every descendant of one, with its
/// CPU ticks. A sandbox can start its own session, so the group is not enough.
fn members(group: u32) -> Vec<(u32, u64)> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    let mut others = Vec::new();
    let mut members = Vec::new();
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        // Fields after the command name, which can contain spaces.
        let Some((_, rest)) = stat.rsplit_once(')') else {
            continue;
        };
        let fields: Vec<_> = rest.split_ascii_whitespace().collect();
        let number = |at: usize| fields.get(at).and_then(|f| f.parse::<u64>().ok());
        // utime, stime, cutime and cstime.
        let ticks = (11..15).filter_map(number).sum::<u64>();
        if number(2) == Some(group.into()) {
            members.push((pid, ticks));
        } else {
            others.push((pid, number(1).unwrap_or(0) as u32, ticks));
        }
    }
    let mut at = 0;
    while at < members.len() {
        let parent = members[at].0;
        others.retain(|&(pid, ppid, ticks)| {
            if ppid == parent {
                members.push((pid, ticks));
            }
            ppid != parent
        });
        at += 1;
    }
    members
}

/// CPU ticks and I/O bytes of the helper's processes.
pub(crate) fn activity(group: u32) -> u64 {
    let mut total = 0u64;
    for (pid, ticks) in members(group) {
        total = total.wrapping_add(ticks);
        // Not readable for a process that is not dumpable; CPU time remains.
        if let Ok(io) = fs::read_to_string(format!("/proc/{pid}/io")) {
            for line in io.lines().filter(|l| l.starts_with(['r', 'w'])) {
                let value = line.split_once(": ").and_then(|(_, v)| v.parse().ok());
                total = total.wrapping_add(value.unwrap_or(0u64));
            }
        }
    }
    total
}

/// Run `cmd` to its end under `limits`. `work` holds the temporary log files.
pub(crate) fn capture(
    cmd: &mut Command,
    input: Option<Vec<u8>>,
    work: &Path,
    limits: Limits,
) -> Result<Captured> {
    let mut out = tempfile::tempfile_in(work)?;
    let mut err = tempfile::tempfile_in(work)?;
    cmd.stdin(if input.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(out.try_clone()?);
    match limits.stderr {
        Stderr::Capture => cmd.stderr(err.try_clone()?),
        Stderr::Relay => cmd.stderr(Stdio::piped()),
        Stderr::Discard => cmd.stderr(Stdio::null()),
    };
    let mut child = spawn(cmd).context("cannot start helper")?;
    let relayed = Arc::new(AtomicU64::new(0));
    let writer = input.map(|bytes| {
        let mut pipe = child.stdin.take().expect("child stdin is piped");
        // A helper that stops reading is caught by the limits, not here.
        thread::spawn(move || pipe.write_all(&bytes))
    });
    let relay = child.stderr.take().map(|mut pipe| {
        let seen = relayed.clone();
        let mut log = err.try_clone();
        let cap = limits.log;
        thread::spawn(move || {
            let mut chunk = [0; 8192];
            let mut left = cap;
            while let Ok(n @ 1..) = pipe.read(&mut chunk) {
                seen.fetch_add(n as u64, Ordering::Relaxed);
                let keep = (n as u64).min(left) as usize;
                left -= keep as u64;
                let _ = io::stderr().write_all(&chunk[..keep]);
                if let Ok(log) = &mut log {
                    let _ = log.write_all(&chunk[..keep]);
                }
            }
        })
    });
    let started = Instant::now();
    let mut sampled = Instant::now();
    let mut moved = Instant::now();
    let mut last = 0;
    let status = loop {
        // A relayed log is truncated at the cap, so it is no reason to kill.
        let size = out.metadata().and_then(|o| {
            let errors = match limits.stderr {
                Stderr::Relay => 0,
                _ => err.metadata()?.len(),
            };
            Ok(o.len().saturating_add(errors))
        });
        let failure = match size {
            Ok(size) if size > limits.log => Some("offline tool exceeded its log limit"),
            Err(_) => Some("cannot read offline tool log"),
            Ok(_) if started.elapsed() >= limits.deadline => {
                Some("offline tool exceeded its time limit")
            }
            Ok(size) => {
                let period = (limits.stall / 4).min(Duration::from_secs(5));
                if sampled.elapsed() >= period {
                    sampled = Instant::now();
                    let next = activity(child.id())
                        .wrapping_add(size)
                        .wrapping_add(relayed.load(Ordering::Relaxed));
                    if next != last {
                        last = next;
                        moved = Instant::now();
                    }
                }
                (moved.elapsed() >= limits.stall).then_some("offline tool stalled")
            }
        };
        if let Some(failure) = failure {
            kill_group(&mut child);
            bail!("{failure}");
        }
        match child.try_wait()? {
            Some(status) => break status,
            None => thread::sleep(Duration::from_millis(40)),
        }
    };
    // Nothing from the group may outlive the helper or hold a pipe open.
    kill_group(&mut child);
    if let Some(writer) = writer {
        let sent = writer
            .join()
            .map_err(|_| anyhow::anyhow!("helper input writer panicked"))?;
        ensure!(
            sent.is_ok() || !status.success(),
            "helper did not read its input"
        );
    }
    if let Some(relay) = relay {
        relay
            .join()
            .map_err(|_| anyhow::anyhow!("helper log relay panicked"))?;
    }
    let read = |file: &mut fs::File| -> Result<Vec<u8>> {
        file.seek(SeekFrom::Start(0))?;
        let mut bytes = Vec::new();
        file.take(limits.log + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= limits.log,
            "offline tool exceeded its log limit"
        );
        Ok(bytes)
    };
    Ok(Captured {
        status,
        stdout: read(&mut out)?,
        stderr: read(&mut err)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh(script: &str, dir: &Path) -> Command {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c").arg(script).current_dir(dir);
        cmd
    }

    fn limits(deadline_ms: u64, stall_ms: u64) -> Limits {
        Limits {
            deadline: Duration::from_millis(deadline_ms),
            stall: Duration::from_millis(stall_ms),
            log: 4096,
            stderr: Stderr::Capture,
        }
    }

    fn gone(pid: &str) -> bool {
        (0..100).any(|_| {
            thread::sleep(Duration::from_millis(20));
            fs::read_to_string(format!("/proc/{}/stat", pid.trim()))
                .map_or(true, |stat| stat.contains(") Z "))
        })
    }

    #[test]
    fn a_deadline_kills_the_whole_process_group() {
        let dir = tempfile::tempdir().unwrap();
        let mut cmd = sh("sleep 60 & echo $! > pid; wait", dir.path());
        let error = capture(&mut cmd, None, dir.path(), limits(500, 60_000))
            .err()
            .unwrap();
        assert!(error.to_string().contains("time limit"), "{error}");
        assert!(gone(&fs::read_to_string(dir.path().join("pid")).unwrap()));
    }

    #[test]
    fn a_silent_idle_helper_stalls_but_a_busy_one_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let error = capture(
            &mut sh("sleep 60", dir.path()),
            None,
            dir.path(),
            limits(60_000, 600),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("stalled"), "{error}");
        // Silent, but it uses CPU for longer than the stall window.
        let busy = "end=$(($(date +%s)+2)); while [ $(date +%s) -lt $end ]; do :; done";
        let done = capture(
            &mut sh(busy, dir.path()),
            None,
            dir.path(),
            limits(60_000, 600),
        )
        .unwrap();
        assert!(done.status.success());
    }

    #[test]
    fn the_log_cap_kills_and_input_reaches_the_helper() {
        let dir = tempfile::tempdir().unwrap();
        let error = capture(
            &mut sh("while :; do echo 0123456789; done", dir.path()),
            None,
            dir.path(),
            limits(60_000, 60_000),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("log limit"), "{error}");
        let mut relay = limits(60_000, 60_000);
        relay.stderr = Stderr::Relay;
        let done = capture(
            &mut sh("cat; head -c 100000 /dev/zero >&2", dir.path()),
            Some(b"fixture".to_vec()),
            dir.path(),
            relay,
        )
        .unwrap();
        assert!(done.status.success());
        assert_eq!(done.stdout, b"fixture");
        assert_eq!(done.stderr.len(), 4096);
    }
}
