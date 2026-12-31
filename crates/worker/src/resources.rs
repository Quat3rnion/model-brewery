//! Admission settings shared by the controller and the worker. These are
//! launch limits and free-space checks, not ongoing memory or disk quotas.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, process::Command};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_free_ram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_reserve_bytes: Option<u64>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Range {
    pub min: u64,
    pub max: u64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<Range>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<Range>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_free_ram_bytes: Option<Range>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_reserve_bytes: Option<Range>,
}

impl Bounds {
    pub const MAX: Self = Self {
        concurrency: Some(Range { min: 1, max: 16 }),
        cpu_threads: Some(Range { min: 1, max: 64 }),
        min_free_ram_bytes: Some(Range {
            min: 0,
            max: 16 << 40,
        }),
        disk_reserve_bytes: Some(Range {
            min: 0,
            max: 1 << 50,
        }),
    };

    pub fn standard(pool: bool) -> Self {
        Self {
            concurrency: pool.then_some(Range { min: 1, max: 1 }),
            cpu_threads: Some(Range { min: 1, max: 4 }),
            ..Self::MAX
        }
    }

    pub fn check_ranges(&self) -> Result<()> {
        for (range, absolute) in [
            (self.concurrency, Self::MAX.concurrency),
            (self.cpu_threads, Self::MAX.cpu_threads),
            (self.min_free_ram_bytes, Self::MAX.min_free_ram_bytes),
            (self.disk_reserve_bytes, Self::MAX.disk_reserve_bytes),
        ] {
            if let Some(range) = range {
                let absolute = absolute.expect("global bound");
                ensure!(
                    absolute.min <= range.min
                        && range.min <= range.max
                        && range.max <= absolute.max,
                    "invalid resource bounds"
                );
            }
        }
        Ok(())
    }

    pub fn validate(&self, limits: &Limits) -> Result<()> {
        self.check_ranges()?;
        for (name, value, bound) in [
            ("concurrency", limits.concurrency, self.concurrency),
            ("cpu_threads", limits.cpu_threads, self.cpu_threads),
            (
                "min_free_ram_bytes",
                limits.min_free_ram_bytes,
                self.min_free_ram_bytes,
            ),
            (
                "disk_reserve_bytes",
                limits.disk_reserve_bytes,
                self.disk_reserve_bytes,
            ),
        ] {
            if let Some(value) = value {
                let Some(range) = bound else {
                    anyhow::bail!("unsupported resource control: {name}");
                };
                ensure!(
                    (range.min..=range.max).contains(&value),
                    "{name} must be between {} and {}",
                    range.min,
                    range.max
                );
            }
        }
        Ok(())
    }
}

impl Limits {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn for_job(self, kind: &str) -> Self {
        if engine_job(kind) {
            Self {
                concurrency: self.concurrency.filter(|_| kind == "convert"),
                ..self
            }
        } else if matches!(kind, "transfer" | "transfer_preview") {
            Self {
                disk_reserve_bytes: self.disk_reserve_bytes,
                ..Self::default()
            }
        } else {
            Self::default()
        }
    }
}

pub fn engine_job(kind: &str) -> bool {
    matches!(
        kind,
        "inspect"
            | "plan"
            | "convert"
            | "verify"
            | "generate"
            | "compare"
            | crate::trace::JOB
            | crate::sensitivity::JOB
            | crate::circuit::JOB
            | crate::damage::JOB
            | crate::behavior_direction::JOB
            | crate::qwen4_direction::SCREEN
            | crate::ablation_search::SCREEN
            | crate::ablation_search::hgn::JOB
            | crate::heretic::RUN
            | crate::heretic::REPRODUCE
            | crate::hgn_edit::JOB
            | crate::hgn_checks::JOB
            | crate::scratch_eval::GGUF
            | crate::scratch_eval::CHECKS
            | crate::judge::JOB
            | crate::neuron_score::JOB
            | crate::locate_edit::JOB
            | crate::contrastive_lora::JOB
            | "evaluate"
            | "baseline"
            | "benchmark"
            | "weight_inspect"
            | crate::portable_inspect::JOB
            | "weight_propose"
            | "weight_tune"
            | "weight_apply"
            | crate::weight_source::PREPARE
            | crate::exl3_layer::JOB
            | crate::qsa::JOB
            | crate::imatrix::JOB
            | crate::gguf_quality::STAGE
            | crate::gguf_quality::JOB
            | crate::strata::INSPECT
            | crate::strata::VERIFY
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_quality::{JOB, STAGE};

    #[test]
    fn concurrent_job_slots_use_different_cpus() {
        let cpus = [0, 1, 2, 3, 8, 9, 10, 11];
        assert_eq!(slot_cpus(&cpus, 4, 0), [0, 1, 2, 3]);
        assert_eq!(slot_cpus(&cpus, 4, 1), [8, 9, 10, 11]);
        assert_eq!(slot_cpus(&cpus, 4, 2), [0, 1, 2, 3]);
        assert_eq!(slot_cpus(&cpus[..2], 4, 1), [0, 1]);
    }

    #[test]
    fn inspection_and_gguf_keep_managed_launch_limits() {
        let managed = Limits {
            concurrency: Some(2),
            cpu_threads: Some(2),
            min_free_ram_bytes: Some(4096),
            disk_reserve_bytes: Some(8192),
        };
        for kind in [STAGE, JOB, crate::portable_inspect::JOB] {
            assert_eq!(
                managed.for_job(kind),
                Limits {
                    concurrency: None,
                    ..managed
                },
                "{kind}"
            );
        }
    }

    #[test]
    fn screen_heretic_and_hgn_jobs_are_engine_jobs_with_launch_limits() {
        let managed = Limits {
            concurrency: Some(2),
            cpu_threads: Some(4),
            min_free_ram_bytes: Some(8192),
            disk_reserve_bytes: Some(16384),
        };
        for kind in [
            crate::ablation_search::SCREEN,
            crate::heretic::RUN,
            crate::heretic::REPRODUCE,
            crate::hgn_edit::JOB,
            crate::hgn_checks::JOB,
        ] {
            assert!(engine_job(kind), "{kind} must be an engine job");
            assert_eq!(
                managed.for_job(kind),
                Limits {
                    concurrency: None,
                    ..managed
                },
                "{kind}"
            );
        }
    }
}

pub fn ram_check(minimum: u64) -> Result<()> {
    if minimum != 0 {
        let meminfo = fs::read_to_string("/proc/meminfo")?;
        let available = meminfo
            .lines()
            .find_map(|line| line.strip_prefix("MemAvailable:"))
            .and_then(|line| line.split_ascii_whitespace().next())
            .context("cannot determine worker MemAvailable")?
            .parse::<u64>()?
            .saturating_mul(1024);
        ensure!(available >= minimum, "Worker minimum free RAM not met");
    }
    Ok(())
}

pub fn disk_check(path: &Path, minimum: u64) -> Result<()> {
    if minimum != 0 {
        ensure!(
            crate::available(path)? >= minimum,
            "Worker disk reserve not met"
        );
    }
    Ok(())
}

/// The CPUs of one job slot. Concurrent jobs get different CPUs while the mask
/// has enough of them; after that the slots wrap.
fn slot_cpus(allowed: &[usize], limit: usize, slot: u64) -> Vec<usize> {
    let count = allowed.len();
    if count == 0 {
        return Vec::new();
    }
    let first = (slot % count as u64) as usize * limit % count;
    (0..limit.min(count))
        .map(|i| allowed[(first + i) % count])
        .collect()
}

// Ordinary worker descendants inherit the selected subset of the existing
// Linux CPU mask. Never widen the host/cgroup's affinity.
pub fn cap_cpu(
    command: &mut Command,
    requested: u64,
    operator: Option<&str>,
    slot: u64,
) -> Result<u64> {
    use std::os::unix::process::CommandExt;
    let configured = operator.map(str::parse::<u64>).transpose()?.unwrap_or(4);
    ensure!((1..=64).contains(&configured), "invalid worker CPU ceiling");
    let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of_val(&mask);
    if unsafe { libc::sched_getaffinity(0, size, &mut mask) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let available = std::thread::available_parallelism().map_or(1, usize::from) as u64;
    let limit = requested.min(configured).min(available);
    let allowed: Vec<_> = (0..libc::CPU_SETSIZE as usize)
        .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &mask) })
        .collect();
    let chosen = slot_cpus(&allowed, limit as usize, slot);
    for cpu in &allowed {
        if !chosen.contains(cpu) {
            unsafe { libc::CPU_CLR(*cpu, &mut mask) };
        }
    }
    let selected = chosen.len() as u64;
    ensure!(selected > 0, "no CPU available for worker launch");
    for key in brewery_hash_pool::CPU_ENV {
        command.env(key, selected.to_string());
    }
    unsafe {
        command.pre_exec(move || {
            if libc::sched_setaffinity(0, size, &mask) == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        });
    }
    Ok(selected)
}
