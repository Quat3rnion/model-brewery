use crate::{
    Job, child_threads, converter,
    gguf_conversion::{
        Tool,
        inventory::{Model, Namespace},
    },
    integrity,
    progress::Progress,
};
use anyhow::{Result, ensure};
use brewery_worker::imatrix::{
    CALIBRATION, CALIBRATION_LIMIT, JOB, MATRIX_LIMIT, OUTPUT, Options, PIN, REVISION, TOOL,
};
use serde_json::{Value, json};
use std::{fs, os::unix::process::CommandExt, path::Path, process::Command};

pub fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let options = Options::parse(&job.options)?;
    ensure!(
        job.prompt.is_none()
            && job.inputs.len() == 2
            && job.inputs[0].kind == "gguf"
            && job.inputs[1].kind == CALIBRATION
            && job
                .inputs
                .iter()
                .all(|i| i.integrity_basis.is_none() && !cwd.starts_with(&i.path)),
        "imatrix needs one GGUF and one calibration file"
    );
    let (weights, calibration) = (&job.inputs[0].path, &job.inputs[1].path);
    let meta = integrity::canonical(calibration)?;
    ensure!(
        meta.is_file() && (1..=CALIBRATION_LIMIT).contains(&meta.len()),
        "imatrix calibration must be a bounded text file"
    );
    let ids = integrity::check_inputs(&job.inputs, progress)?;
    ensure!(
        ids[0].files.len() == 1 && ids[0].sha256 == options.source_sha256,
        "imatrix source SHA-256 mismatch or split GGUF"
    );
    ensure!(
        ids[1].sha256 == options.calibration_sha256,
        "imatrix calibration SHA-256 mismatch"
    );
    let source = Model::open(weights, Namespace::Stock)?;
    ensure!(
        source.architecture == "qwen4exp",
        "this pinned imatrix runtime supports qwen4exp"
    );
    ensure!(
        converter::disk_preflight(cwd, MATRIX_LIMIT * 2)?["fits"] == true,
        "insufficient disk for imatrix"
    );
    let stage = tempfile::Builder::new()
        .prefix(".imatrix-")
        .tempdir_in(cwd)?;
    let work = stage.path();
    let text = fs::read_to_string(calibration)?;
    ensure!(
        !text.trim().is_empty() && !text.contains('\0'),
        "invalid calibration text"
    );
    let staged = work.join("calibration.txt");
    fs::write(&staged, text)?;
    ensure!(
        integrity::file_digest(&staged, "calibration.txt".into())?
            .0
            .sha256
            == ids[1].sha256,
        "calibration changed before staging"
    );
    ids.iter().try_for_each(integrity::Identity::check)?;
    let threads = child_threads(options.threads)?;
    let tool = Tool::pinned(work, TOOL, PIN, "llama-imatrix", "Qwen4 imatrix collector")?;
    let mut cmd = Command::new("/usr/bin/bwrap");
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", "/work")
        .env("TMPDIR", "/work")
        .env("LC_ALL", "C")
        .args([
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--dir",
            "/input",
            "--ro-bind",
        ])
        .arg(weights)
        .args(["/input/model.gguf", "--bind"])
        .arg(work)
        .args([
            "/work",
            "--chdir",
            "/work",
            "--",
            "/work/llama-imatrix",
            "-m",
            "/input/model.gguf",
            "-f",
            "calibration.txt",
            "-o",
            OUTPUT,
            "--output-format",
            "gguf",
            "-ngl",
            "0",
            "--fit",
            "off",
            "--no-ppl",
            "--process-output",
            "--nextn",
            "-t",
            &threads.to_string(),
            "-c",
            &options.ctx.to_string(),
            "-b",
            &options.ctx.to_string(),
            "-ub",
            &options.ctx.to_string(),
            "--chunks",
            &options.chunks.to_string(),
            "--output-frequency",
            "4096",
            "--save-frequency",
            "0",
        ]);
    crate::child_budget(&mut cmd, threads);
    // SAFETY: setrlimit and errno inspection do not allocate in the child.
    unsafe {
        cmd.pre_exec(|| {
            let limit = libc::rlimit {
                rlim_cur: MATRIX_LIMIT,
                rlim_max: MATRIX_LIMIT,
            };
            if libc::setrlimit(libc::RLIMIT_FSIZE, &limit) == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        });
    }
    let phase = progress.start("imatrix", "items", None);
    tool.capture(&mut cmd, work)?;
    let path = work.join(OUTPUT);
    let meta = integrity::canonical(&path)?;
    ensure!(
        meta.is_file() && (1..=MATRIX_LIMIT).contains(&meta.len()),
        "missing or oversized imatrix"
    );
    let stats = Model::open_imatrix(&path, options.chunks, options.ctx)?;
    ids.iter().try_for_each(integrity::Identity::check)?;
    let output = integrity::identify_output(&path, progress)?;
    fs::File::open(&path)?.sync_all()?;
    let destination = cwd.join(OUTPUT);
    converter::publish_directory(&path, &destination)?;
    drop(phase);
    Ok(
        json!({"kind":JOB,"host":job.inputs[0].host, "release_qualified":false,
        "inputs":ids.iter().zip(&job.inputs).map(|(id,input)| id.input(input)).collect::<Vec<_>>(),
        "artifact":output.artifact(&destination, JOB),
        "provenance":{"source_sha256":options.source_sha256,"calibration_sha256":options.calibration_sha256,
            "chunks":options.chunks,"ctx":options.ctx,"threads":threads,
            "llama_cpp_revision":REVISION,"executable_sha256":tool.sha,"entries":stats}}),
    )
}
