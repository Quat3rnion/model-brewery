//! The device of answer generation and of the local judge: the GPU of the
//! host or its CPU. A run states which one it used. There is no fallback: a
//! run that must use the GPU fails when it cannot.
//!
//! Only ROCm is supported. The GPU is the first one of the KFD topology.
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// `gpu` or `cpu`. Absent: the GPU when `llama-server` reports one.
pub const SETTING: &str = "BREWERY_ANSWER_DEVICE";
/// Read-only files and folders that a GPU build of `llama-server` needs: its
/// libraries, those that it opens at run time, and the GPU name table. They
/// are also bound for CPU runs, because such a build links them.
pub const LIBRARIES: &str = "BREWERY_GPU_LIBRARIES";
/// What a CPU run records.
pub const CPU: &str = "cpu";

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    Gpu,
    Cpu,
}

impl Device {
    pub fn parse(value: Option<&str>) -> Result<Option<Self>> {
        match value {
            None | Some("") => Ok(None),
            Some("gpu") => Ok(Some(Self::Gpu)),
            Some("cpu") => Ok(Some(Self::Cpu)),
            Some(_) => bail!("{SETTING} is gpu or cpu"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }

    /// The kind of a recorded device, `cpu` or `gpu: name`.
    pub fn of(record: &str) -> Self {
        if record == CPU { Self::Cpu } else { Self::Gpu }
    }
}

/// The record of a run on the GPU with this name.
pub fn label(name: &str) -> String {
    format!("gpu: {name}")
}

/// Whether two records name one device. llama.cpp and PyTorch name one GPU
/// differently: "AMD Radeon 8060S Graphics" and "AMD Radeon 8060S".
pub fn same(a: &str, b: &str) -> bool {
    let plain = |record: &str| {
        let name = record
            .to_ascii_lowercase()
            .replace("(tm)", " ")
            .replace("(r)", " ");
        let mut words: Vec<_> = name.split_whitespace().map(str::to_owned).collect();
        if words.last().is_some_and(|word| word == "graphics") {
            words.pop();
        }
        words
    };
    plain(a) == plain(b)
}

/// The device that a run must take. A campaign asks for the device of its
/// records; a setting that names the other one refuses the run.
pub fn required(setting: Option<Device>, record: Option<&str>) -> Result<Option<Device>> {
    let Some(record) = record else {
        return Ok(setting);
    };
    let wanted = Device::of(record);
    ensure!(
        setting.is_none_or(|s| s == wanted),
        "{}: it uses {record} and the worker setting is {}",
        CHANGED,
        setting.map_or("automatic", Device::name)
    );
    Ok(Some(wanted))
}

/// The error of a campaign run on another device than its records.
pub const CHANGED: &str = "The device changed since the search started";

/// The first device that `llama-server --list-devices` reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listed {
    pub id: String,
    pub name: String,
}

pub fn listed(output: &str) -> Option<Listed> {
    output
        .lines()
        .skip_while(|line| line.trim() != "Available devices:")
        .skip(1)
        .find_map(|line| {
            let (id, rest) = line.trim().split_once(": ")?;
            let (name, memory) = rest.rsplit_once(" (")?;
            (id.starts_with("ROCm") && memory.ends_with("MiB free)")).then(|| Listed {
                id: id.into(),
                name: name.chars().filter(|c| !c.is_control()).take(128).collect(),
            })
        })
}

/// The files of one GPU, below `sys` and `dev`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu {
    /// `/dev/kfd` and the render node: bound as devices.
    pub nodes: [PathBuf; 2],
    /// The parts of `/sys` that ROCm reads: bound read-only.
    pub sys: [PathBuf; 3],
    /// The memory counters of the GPU.
    counters: PathBuf,
    /// The GPU has no memory of its own.
    pub unified: bool,
}

/// The first GPU of the KFD topology. `root` is `/`.
pub fn find(root: &Path) -> Result<Gpu> {
    let nodes = root.join("sys/devices/virtual/kfd/kfd/topology/nodes");
    let mut ids: Vec<u32> = fs::read_dir(&nodes)
        .context("the host has no ROCm GPU: the KFD topology is missing")?
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    ids.sort_unstable();
    let (minor, local) = ids
        .into_iter()
        .find_map(|id| {
            let text = fs::read_to_string(nodes.join(format!("{id}/properties"))).ok()?;
            let value = |key: &str| {
                text.lines()
                    .filter_map(|line| line.split_once(' '))
                    .find(|(name, _)| *name == key)
                    .and_then(|(_, v)| v.trim().parse::<u64>().ok())
            };
            (value("simd_count")? > 0).then_some(())?;
            Some((value("drm_render_minor")?, value("local_mem_size")?))
        })
        .context("the host has no ROCm GPU: no KFD node has compute units")?;
    let render = root.join(format!("dev/dri/renderD{minor}"));
    let kfd = root.join("dev/kfd");
    for node in [&kfd, &render] {
        ensure!(node.exists(), "{} is missing", node.display());
    }
    let counters = root
        .join(format!("sys/class/drm/renderD{minor}/device"))
        .canonicalize()
        .context("the GPU has no sysfs device")?;
    Ok(Gpu {
        nodes: [kfd, render],
        sys: [
            root.join("sys/devices/virtual/kfd"),
            root.join("sys/dev/char"),
            counters.clone(),
        ],
        counters,
        unified: local == 0,
    })
}

/// What a GPU run may load, and the figures behind it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limit {
    pub bytes: u64,
    pub figures: String,
}

impl Gpu {
    /// Free GPU memory less the reserve. On unified memory the GPU maps system
    /// memory (GTT), so the smaller of free GTT and `MemAvailable` counts.
    pub fn limit(&self, mem_available: u64, reserve: u64) -> Result<Limit> {
        let counter = |name: &str| -> Result<u64> {
            fs::read_to_string(self.counters.join(name))
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .with_context(|| format!("cannot read the GPU counter {name}"))
        };
        let gib = |bytes: u64| format!("{:.1} GiB", bytes as f64 / f64::from(1 << 30));
        let pool = if self.unified { "gtt" } else { "vram" };
        let free = counter(&format!("mem_info_{pool}_total"))?
            .saturating_sub(counter(&format!("mem_info_{pool}_used"))?);
        let (usable, figures) = if self.unified {
            (
                free.min(mem_available),
                format!(
                    "free GTT {}, MemAvailable {}",
                    gib(free),
                    gib(mem_available)
                ),
            )
        } else {
            (free, format!("free VRAM {}", gib(free)))
        };
        Ok(Limit {
            bytes: usable.saturating_sub(reserve),
            figures: format!("{figures}, reserve {}", gib(reserve)),
        })
    }
}

/// A library or folder that may be mounted: the path itself, with no link in
/// it, and each parent belong to root or this user, and no one else can write
/// them.
pub fn trusted(path: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let shown = path.display();
    ensure!(
        path.canonicalize().is_ok_and(|real| real == path),
        "{shown} does not exist or is not a canonical path"
    );
    let user = unsafe { libc::geteuid() };
    for part in path.ancestors() {
        let md = fs::symlink_metadata(part)?;
        ensure!(
            md.is_file() || md.is_dir(),
            "{shown} is not a file or folder"
        );
        ensure!(
            md.uid() == 0 || md.uid() == user,
            "{} has an untrusted owner",
            part.display()
        );
        // A sticky folder of root, as /tmp, does not let others replace a child.
        let sticky = part != path && md.uid() == 0 && md.mode() & 0o1000 != 0;
        ensure!(
            md.mode() & 0o022 == 0 || sticky,
            "{} is writable by the group or by others",
            part.display()
        );
    }
    Ok(())
}

/// The files and folders of [`LIBRARIES`].
pub fn libraries(value: &str) -> Result<Vec<&Path>> {
    if value.is_empty() {
        return Ok(Vec::new());
    }
    let paths: Vec<_> = value.split(':').map(Path::new).collect();
    ensure!(
        value.len() <= 16 * 1024
            && paths.len() <= 128
            && paths.iter().all(|path| {
                path.is_absolute()
                    && path.components().count() >= 3
                    && !path
                        .to_str()
                        .is_none_or(|p| p.split('/').any(|part| matches!(part, "." | "..")))
            }),
        "configure {LIBRARIES} as a colon-separated list of library files and folders, each at least two levels deep"
    );
    for path in &paths {
        trusted(path).context(LIBRARIES)?;
    }
    Ok(paths)
}

/// The device of one run, with the GPU and its `llama-server` name.
#[derive(Debug)]
pub struct Choice {
    /// `cpu` or `gpu: name`.
    pub record: String,
    pub gpu: Option<(Gpu, String)>,
}

/// Choose the device. `probe` finds the GPU that `llama-server` reports. With
/// no setting the CPU serves when there is none; a setting of `gpu` fails.
pub fn choose(
    wanted: Option<Device>,
    probe: impl FnOnce() -> Result<(Gpu, Listed)>,
) -> Result<Choice> {
    let cpu = || Choice {
        record: CPU.into(),
        gpu: None,
    };
    if wanted == Some(Device::Cpu) {
        return Ok(cpu());
    }
    match probe() {
        Ok((gpu, listed)) => Ok(Choice {
            record: label(&listed.name),
            gpu: Some((gpu, listed.id)),
        }),
        Err(error) if wanted.is_none() => {
            eprintln!("No GPU for answers, the CPU serves: {error:#}");
            Ok(cpu())
        }
        Err(error) => Err(error.context("the device is gpu and the GPU cannot be used")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_device_setting_is_gpu_cpu_or_automatic() {
        assert_eq!(Device::parse(None).unwrap(), None);
        assert_eq!(Device::parse(Some("")).unwrap(), None);
        assert_eq!(Device::parse(Some("gpu")).unwrap(), Some(Device::Gpu));
        assert_eq!(Device::parse(Some("cpu")).unwrap(), Some(Device::Cpu));
        assert!(Device::parse(Some("cuda")).is_err());
        assert_eq!(Device::of("cpu"), Device::Cpu);
        assert_eq!(Device::of(&label("x")), Device::Gpu);
    }

    #[test]
    fn a_campaign_keeps_its_device_and_a_setting_cannot_change_it() {
        let gpu = label("Radeon");
        assert_eq!(required(None, None).unwrap(), None);
        assert_eq!(
            required(Some(Device::Cpu), None).unwrap(),
            Some(Device::Cpu)
        );
        assert_eq!(required(None, Some("cpu")).unwrap(), Some(Device::Cpu));
        assert_eq!(required(None, Some(&gpu)).unwrap(), Some(Device::Gpu));
        for (setting, record) in [(Device::Gpu, "cpu"), (Device::Cpu, gpu.as_str())] {
            let error = required(Some(setting), Some(record)).unwrap_err();
            assert!(error.to_string().starts_with(CHANGED), "{error}");
        }
    }

    #[test]
    fn only_a_listed_rocm_device_counts() {
        let output = "warning\nAvailable devices:\n  ROCm0: AMD Radeon 8060S Graphics (126976 MiB, 124536 MiB free)\n";
        assert_eq!(
            listed(output),
            Some(Listed {
                id: "ROCm0".into(),
                name: "AMD Radeon 8060S Graphics".into()
            })
        );
        assert_eq!(listed("Available devices:\n  (none)\n"), None);
        assert_eq!(
            listed("Available devices:\n  CUDA0: A card (1 MiB, 1 MiB free)\n"),
            None
        );
        assert_eq!(listed("ROCm0: not a list (1 MiB, 1 MiB free)"), None);
    }

    fn host(local: u64) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let write = |path: &str, text: &str| {
            let path = root.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        };
        let nodes = "sys/devices/virtual/kfd/kfd/topology/nodes";
        write(&format!("{nodes}/0/properties"), "simd_count 0\n");
        write(
            &format!("{nodes}/1/properties"),
            &format!("simd_count 80\ndrm_render_minor 128\nlocal_mem_size {local}\n"),
        );
        write("dev/kfd", "");
        write("dev/dri/renderD128", "");
        let device = "sys/devices/pci0000:00/card";
        write(&format!("{device}/mem_info_gtt_total"), "100000000000\n");
        write(&format!("{device}/mem_info_gtt_used"), "20000000000\n");
        write(&format!("{device}/mem_info_vram_total"), "16000000000\n");
        write(&format!("{device}/mem_info_vram_used"), "1000000000\n");
        fs::create_dir_all(root.join("sys/class/drm/renderD128")).unwrap();
        std::os::unix::fs::symlink(
            root.join(device),
            root.join("sys/class/drm/renderD128/device"),
        )
        .unwrap();
        dir
    }

    #[test]
    fn free_memory_of_a_unified_gpu_is_the_smaller_of_gtt_and_mem_available() {
        let dir = host(0);
        let gpu = find(dir.path()).unwrap();
        assert!(gpu.unified);
        assert!(gpu.nodes[1].ends_with("dev/dri/renderD128"));
        assert!(gpu.sys[2].ends_with("card"));
        let limit = gpu.limit(50 << 30, 2 << 30).unwrap();
        assert_eq!(limit.bytes, (50 << 30) - (2 << 30));
        assert_eq!(
            limit.figures,
            "free GTT 74.5 GiB, MemAvailable 50.0 GiB, reserve 2.0 GiB"
        );
        assert_eq!(gpu.limit(u64::MAX, 0).unwrap().bytes, 80_000_000_000);
    }

    #[test]
    fn a_gpu_with_its_own_memory_counts_free_vram() {
        let dir = host(16_000_000_000);
        let gpu = find(dir.path()).unwrap();
        assert!(!gpu.unified);
        let limit = gpu.limit(1, 0).unwrap();
        assert_eq!(limit.bytes, 15_000_000_000);
        assert!(limit.figures.starts_with("free VRAM 14.0 GiB"), "{limit:?}");
    }

    #[test]
    fn a_host_without_a_gpu_says_why() {
        let dir = tempfile::tempdir().unwrap();
        let error = find(dir.path()).unwrap_err().to_string();
        assert!(error.contains("no ROCm GPU"), "{error}");
        let dir = host(0);
        fs::remove_file(dir.path().join("dev/kfd")).unwrap();
        let error = find(dir.path()).unwrap_err().to_string();
        assert!(error.contains("dev/kfd is missing"), "{error}");
    }

    #[test]
    fn a_setting_of_gpu_never_falls_back_to_the_cpu() {
        let none = || -> Result<(Gpu, Listed)> { bail!("llama-server reports no GPU device") };
        let found = || {
            let dir = host(0);
            Ok((
                find(dir.path())?,
                Listed {
                    id: "ROCm0".into(),
                    name: "Radeon".into(),
                },
            ))
        };
        assert_eq!(choose(None, none).unwrap().record, "cpu");
        assert_eq!(choose(None, found).unwrap().record, "gpu: Radeon");
        assert_eq!(
            choose(Some(Device::Gpu), found).unwrap().gpu.unwrap().1,
            "ROCm0"
        );
        let error = format!("{:#}", choose(Some(Device::Gpu), none).unwrap_err());
        assert!(
            error.contains("the device is gpu") && error.contains("no GPU device"),
            "{error}"
        );
        let cpu = choose(Some(Device::Cpu), || unreachable!("no GPU is probed")).unwrap();
        assert!(cpu.gpu.is_none() && cpu.record == "cpu");
    }

    #[test]
    fn gpu_libraries_are_deep_existing_paths() {
        assert!(libraries("").unwrap().is_empty());
        assert_eq!(libraries("/usr/lib:/etc/passwd").unwrap().len(), 2);
        for bad in ["/", "/usr", "usr/lib", "/usr/lib/..", "/usr/none-here", ":"] {
            assert!(libraries(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_gpu_library_and_its_parents_belong_to_a_trusted_owner() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let folder = root.join("rocm/lib");
        fs::create_dir_all(&folder).unwrap();
        let file = folder.join("lib.so");
        fs::write(&file, "").unwrap();
        let mode = |path: &Path, mode| {
            fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        };
        mode(&folder, 0o755);
        mode(&file, 0o644);
        let check = |path: &Path| libraries(path.to_str().unwrap()).map(|_| ());
        check(&file).unwrap();
        check(&folder).unwrap();
        std::os::unix::fs::symlink(&folder, root.join("link")).unwrap();
        for (path, change, restore) in [
            (&file, 0o664, 0o644),
            (&file, 0o646, 0o644),
            (&folder, 0o775, 0o755),
            (&root.join("rocm"), 0o757, 0o755),
        ] {
            mode(path, change);
            let error = format!("{:#}", check(&file).unwrap_err());
            assert!(error.contains("writable"), "{error}");
            mode(path, restore);
        }
        for link in [root.join("link"), root.join("link/lib.so")] {
            assert!(check(&link).is_err(), "{}", link.display());
        }
        assert!(
            check(Path::new("/dev/null")).is_err(),
            "not a file or folder"
        );
    }
}
