//! Job ownership, denials, cleanup, engine limits and transfer behaviour of the
//! real worker and dispatcher with a fixture engine.
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const WORKER: &str = env!("CARGO_BIN_EXE_brewery-worker");

const ENGINE: &str = r#"#!/usr/bin/python3
import json, os, pathlib, subprocess, sys, time
root = pathlib.Path(__file__).parent
if '--offline-inference-probe' in sys.argv:
    print(json.dumps(dict(ready=False, reason='fixture')))
    sys.exit()
if '--gguf-eligibility' in sys.argv:
    (root / 'eligibility.pid').write_text(str(os.getpid()))
    time.sleep(60)
job = json.load(sys.stdin)
mode = job['options'].get('mode')
with (root / 'launches').open('a') as log:
    log.write('x')
def ready():
    (root / 'engine.pid.new').write_text(str(os.getpid()))
    (root / 'engine.pid.new').rename(root / 'engine.pid')
if job['options'].get('output_format') == 'strata':
    out = dict(kind=job['kind'])
    if job['kind'] == 'convert':
        pack = pathlib.Path.cwd() / 'converted.strata'
        pack.write_bytes(b'fixture strata pack')
        import hashlib
        out['artifact'] = dict(kind='strata', path=str(pack), bytes=pack.stat().st_size,
                               sha256=hashlib.sha256(pack.read_bytes()).hexdigest())
    elif job['kind'] == 'verify':
        source, pack = job['inputs']
        assert source['kind'] == 'hf' and pack['kind'] == 'strata' and pack['sha256']
        assert pathlib.Path(pack['path']).read_bytes() == b'fixture strata pack'
    print(json.dumps(out))
    sys.exit()
if mode == 'sleep':
    ready()
    time.sleep(60)
elif mode == 'busy':
    ready()
    while True:
        pass
elif mode == 'until-released':
    ready()
    while not (root / 'release').exists():
        time.sleep(.05)
elif mode == 'linger':
    subprocess.Popen(['sleep', '0.7'])
elif mode == 'noisy':
    for _ in range(3000):
        sys.stderr.write('n' * 1023 + '\n')
elif mode == 'huge':
    print(json.dumps(dict(data='d' * (16 * 1024 * 1024 - 100))))
    sys.exit()
elif mode == 'fail':
    pathlib.Path('private.bin').write_text('private')
    sys.stderr.write('fixture failure\n')
    sys.exit(3)
print(json.dumps(dict(completed=True)))
"#;

struct Rig {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    config: PathBuf,
    dispatch: PathBuf,
    src: PathBuf,
}

fn script(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

impl Rig {
    fn new() -> Self {
        Self::with(|_| {})
    }

    fn with(edit: impl Fn(&mut Value)) -> Self {
        let tmp = tempfile::Builder::new()
            .prefix("brewery-supervision-")
            .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
            .unwrap();
        let root = tmp.path().to_path_buf();
        let engine = root.join("engine");
        script(&engine, ENGINE);
        let src = root.join("source");
        fs::create_dir(&src).unwrap();
        let mut hosts = serde_json::Map::new();
        let mut config = PathBuf::new();
        for name in ["a", "b"] {
            let path = root.join(format!("{name}.json"));
            let mut value = json!({"root":root.join(name),"source_roots":[src],
                "engine":engine,"disk_reserve_bytes":0});
            if name == "b" {
                edit(&mut value);
                config = path.clone();
            }
            fs::write(&path, value.to_string()).unwrap();
            hosts.insert(
                name.into(),
                json!({"local":true,"worker":WORKER,"config":path}),
            );
        }
        let dispatch = root.join("dispatch.json");
        fs::write(&dispatch, json!({"hosts":hosts}).to_string()).unwrap();
        Self {
            _tmp: tmp,
            root,
            config,
            dispatch,
            src,
        }
    }

    fn command(&self) -> Command {
        let mut command = Command::new(WORKER);
        command
            .env("BREWERY_WORKER_CONFIG", &self.config)
            .arg("rpc");
        command
    }

    fn rpc(&self, request: Value) -> Value {
        run(self.command(), Some(&request)).1
    }

    fn dispatcher(&self, action: &str, id: &str, body: Option<&Value>) -> (Value, String) {
        let mut command = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
        command
            .env("BREWERY_DISPATCH_CONFIG", &self.dispatch)
            .args([action, "b", id]);
        let (_, reply, stderr) = run(command, body);
        (reply, stderr)
    }

    fn start(&self, id: &str, mode: &str) -> Value {
        self.dispatcher(
            "start",
            id,
            Some(&json!({"kind":"fixture","inputs":[],"options":{"mode":mode}})),
        )
        .0
    }

    fn status(&self, id: &str) -> Value {
        self.dispatcher("status", id, None).0
    }

    fn wait(&self, id: &str, state: &str) -> Value {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            let reply = self.status(id);
            if reply["state"] == state {
                return reply;
            }
            assert!(Instant::now() < until, "{id}: {reply}");
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn engine_pid(&self, name: &str) -> u32 {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(pid) = fs::read_to_string(self.root.join(name))
                && let Ok(pid) = pid.parse()
            {
                return pid;
            }
            assert!(Instant::now() < until, "engine did not start");
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn job(&self, id: &str) -> PathBuf {
        self.root.join("b/jobs").join(id)
    }

    fn record(&self, id: &str) -> Value {
        serde_json::from_slice(&fs::read(self.job(id).join("state.json")).unwrap()).unwrap()
    }

    fn plant(&self, id: &str, state: &str, supervised: bool, pins: &[&str]) {
        let dir = self.job(id);
        fs::create_dir_all(dir.join("work")).unwrap();
        fs::write(dir.join("work/left"), "private").unwrap();
        fs::write(
            dir.join("state.json"),
            json!({"job":{"kind":"fixture","inputs":[]},"action":"start",
                "reply":{"state":state,"progress":"planted"},"cancel":false,
                "inputs":{},"pins":pins,"supervised":supervised})
            .to_string(),
        )
        .unwrap();
    }

    fn cleanup(&self, id: &str) -> Value {
        self.dispatcher("cleanup", id, None).0
    }
}

fn run(mut command: Command, body: Option<&Value>) -> (bool, Value, String) {
    command
        .stdin(if body.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().unwrap();
    if let Some(body) = body {
        child
            .stdin
            .take()
            .unwrap()
            .write_all(body.to_string().as_bytes())
            .unwrap();
    }
    let output = child.wait_with_output().unwrap();
    let reply = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|_| panic!("no reply: {}", String::from_utf8_lossy(&output.stderr)));
    (
        output.status.success(),
        reply,
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn supervisor_pid(id: &str) -> u32 {
    let wanted = format!("\0supervise\0{id}\0");
    fs::read_dir("/proc")
        .unwrap()
        .flatten()
        .find_map(|entry| {
            let pid: u32 = entry.file_name().to_str()?.parse().ok()?;
            let line = fs::read(entry.path().join("cmdline")).ok()?;
            String::from_utf8_lossy(&line)
                .ends_with(&wanted)
                .then_some(pid)
        })
        .expect("supervisor process")
}

fn alive(pid: u32) -> bool {
    fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| !stat.contains(") Z "))
}

fn gone(pid: u32) {
    let until = Instant::now() + Duration::from_secs(10);
    while alive(pid) {
        assert!(Instant::now() < until, "process {pid} survived");
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_killed_supervisor_fails_its_job_and_releases_the_worker() {
    let t = Rig::with(|config| {
        config["hf_publish"] = json!({"python":"/bin/false",
            "token_file":Path::new(config["root"].as_str().unwrap())
                .parent().unwrap().join("credentials/token"),"max_bytes":1});
    });
    let credentials = t.root.join("credentials");
    fs::create_dir(&credentials).unwrap();
    fs::set_permissions(&credentials, fs::Permissions::from_mode(0o700)).unwrap();
    t.start("killed-supervisor", "sleep");
    let engine = t.engine_pid("engine.pid");
    assert!(unsafe { libc::kill(supervisor_pid("killed-supervisor") as i32, libc::SIGKILL) } == 0);
    let failed = t.wait("killed-supervisor", "failed");
    assert!(
        failed["error"].as_str().unwrap().contains("supervisor"),
        "{failed}"
    );
    gone(engine);
    assert_eq!(
        t.dispatcher("cancel", "killed-supervisor", None).0["state"],
        "failed"
    );
    let set = t.rpc(json!({"op":"hf_token","action":"set","token":"hf_fixture"}));
    assert_eq!(set["ok"], true, "{set}");
}

#[test]
fn a_dead_supervisor_releases_its_cache_pins_for_cleanup() {
    let t = Rig::new();
    let digest = "c".repeat(64);
    t.status("none");
    t.plant("dead-pinned", "running", true, &[&digest]);
    fs::create_dir_all(t.root.join("b/cache").join(&digest)).unwrap();
    let done = t.cleanup("release-pins");
    assert_eq!(done["result"]["removed"], json!([digest]), "{done}");
}

#[test]
fn a_stop_signal_to_the_supervisor_records_a_terminal_reply() {
    let t = Rig::new();
    t.start("stopped-supervisor", "sleep");
    let engine = t.engine_pid("engine.pid");
    assert!(unsafe { libc::kill(supervisor_pid("stopped-supervisor") as i32, libc::SIGTERM) } == 0);
    gone(engine);
    let until = Instant::now() + Duration::from_secs(10);
    while t.record("stopped-supervisor")["reply"]["state"] != "failed" {
        assert!(Instant::now() < until, "{}", t.record("stopped-supervisor"));
        thread::sleep(Duration::from_millis(20));
    }
    let error = t.record("stopped-supervisor")["reply"]["error"].to_string();
    assert!(error.contains("asked to stop"), "{error}");
}

#[test]
fn a_waiting_conversion_has_one_supervisor_and_no_second_launch() {
    let t = Rig::new();
    let convert = |mode| json!({"kind":"convert","inputs":[],"options":{"mode":mode}});
    t.dispatcher("start", "slot-first", Some(&convert("until-released")));
    t.engine_pid("engine.pid");
    let second = t.dispatcher("start", "slot-second", Some(&convert("ok"))).0;
    assert_eq!(second["state"], "queued", "{second}");
    // A queued reply would make the controller launch the job again.
    for _ in 0..10 {
        let waiting = t.status("slot-second");
        assert_eq!(waiting["state"], "running", "{waiting}");
        thread::sleep(Duration::from_millis(50));
    }
    assert!(
        t.status("slot-second")["progress"]
            .as_str()
            .unwrap()
            .contains("conversion slot")
    );
    fs::write(t.root.join("release"), "").unwrap();
    t.wait("slot-first", "succeeded");
    t.wait("slot-second", "succeeded");
    assert_eq!(fs::read_to_string(t.root.join("launches")).unwrap(), "xx");
}

#[test]
fn an_unreadable_record_does_not_stop_new_conversions() {
    let t = Rig::new();
    t.status("none");
    fs::create_dir_all(t.job("corrupt")).unwrap();
    fs::write(t.job("corrupt").join("state.json"), "{").unwrap();
    t.dispatcher(
        "start",
        "after-corrupt",
        Some(&json!({"kind":"convert","inputs":[],"options":{}})),
    );
    t.wait("after-corrupt", "succeeded");
    let cleanup = t.cleanup("cleanup-corrupt");
    assert_eq!(cleanup["state"], "failed", "{cleanup}");
    assert!(cleanup["error"].as_str().unwrap().contains("corrupt"));
}

#[test]
fn every_prepare_denial_is_a_recorded_terminal_reply() {
    let t = Rig::new();
    let source = t.src.join("model.gguf");
    fs::write(&source, b"fixture").unwrap();
    let input = json!({"host":"b","kind":"gguf","path":source});
    let cases = [
        (
            "weight-off",
            json!({"kind":"weight_inspect","inputs":[input]}),
        ),
        ("imatrix-off", json!({"kind":"imatrix","inputs":[input]})),
        (
            "hgn-off",
            json!({"kind":brewery_worker::hgn_edit::JOB,"inputs":[input]}),
        ),
        (
            "strata-off",
            json!({"kind":"convert","inputs":[{"host":"b","kind":"strata","path":source}]}),
        ),
    ];
    for (id, job) in cases {
        let reply = t.rpc(json!({"op":"prepare","id":id,"action":"start","job":job}));
        assert_eq!(reply["ok"]["state"], "failed", "{id}: {reply}");
        assert_eq!(t.status(id)["error"], reply["ok"]["error"], "{id}");
    }
}

#[test]
fn strata_verify_runs_on_the_pack_that_the_convert_stage_wrote() {
    let t = Rig::new();
    let source = t.src.join("snapshot");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("config.json"), "{}").unwrap();
    // The exact stage jobs that the controller builds for a STRATA conversion.
    let options = json!({"tier":"balanced","output_format":"strata"});
    let hf = json!({"id":"model","host":"b","kind":"hf","path":source});
    let stage = |id: &str, kind: &str, inputs: Value| {
        t.dispatcher(
            "start",
            id,
            Some(&json!({"kind":kind,"inputs":inputs,"options":options})),
        )
        .0
    };
    stage("strata-convert", "convert", json!([hf]));
    let converted = t.wait("strata-convert", "succeeded");
    let pack = converted["result"]["artifact"]["path"].as_str().unwrap();
    let output = json!({"id":"pack","host":"b","kind":"strata","path":pack});
    let started = stage("strata-verify", "verify", json!([hf, output]));
    assert_eq!(started["state"], "queued", "{started}");
    t.wait("strata-verify", "succeeded");

    let copy = t.src.join("converted.strata");
    fs::write(&copy, b"fixture strata pack").unwrap();
    let elsewhere = json!({"id":"pack","host":"b","kind":"strata","path":copy});
    for (id, kind, inputs) in [
        ("strata-other-path", "verify", json!([hf, elsewhere])),
        ("strata-other-stage", "convert", json!([hf, output])),
    ] {
        let denied = stage(id, kind, inputs);
        assert_eq!(denied["state"], "failed", "{denied}");
    }
}

#[test]
fn an_unsuccessful_job_keeps_its_logs_and_no_work_directory() {
    let t = Rig::new();
    t.start("failed-work", "fail");
    t.wait("failed-work", "failed");
    assert!(!t.job("failed-work").join("work").exists());
    assert!(t.job("failed-work").join("engine-stderr.log").is_file());
    t.start("cancelled-work", "sleep");
    t.engine_pid("engine.pid");
    t.dispatcher("cancel", "cancelled-work", None);
    t.wait("cancelled-work", "cancelled");
    assert!(!t.job("cancelled-work").join("work").exists());
}

#[test]
fn a_full_cleanup_sweeps_only_the_work_of_unsuccessful_jobs() {
    let t = Rig::new();
    t.status("none");
    for (id, state) in [
        ("old-failed", "failed"),
        ("old-cancelled", "cancelled"),
        ("kept", "succeeded"),
    ] {
        t.plant(id, state, false, &[]);
    }
    let done = t.cleanup("sweep");
    assert_eq!(
        done["result"]["swept"],
        json!(["old-cancelled", "old-failed"]),
        "{done}"
    );
    assert!(!t.job("old-failed").join("work").exists());
    assert!(t.job("old-failed").join("state.json").is_file());
    assert!(t.job("kept").join("work/left").is_file());
    assert_eq!(fs::read_dir(t.root.join("b/trash")).unwrap().count(), 0);
}

#[test]
fn a_descendant_that_is_still_exiting_does_not_fail_the_job() {
    let t = Rig::new();
    t.start("lingering", "linger");
    t.wait("lingering", "succeeded");
}

#[test]
fn a_short_state_read_error_does_not_stop_the_engine() {
    let t = Rig::new();
    t.start("transient-read", "until-released");
    t.engine_pid("engine.pid");
    let path = t.job("transient-read").join("state.json");
    let record = fs::read(&path).unwrap();
    fs::write(&path, "{").unwrap();
    thread::sleep(Duration::from_millis(600));
    fs::write(&path, record).unwrap();
    fs::write(t.root.join("release"), "").unwrap();
    t.wait("transient-read", "succeeded");
}

#[test]
fn a_record_that_would_exceed_the_read_limit_becomes_a_readable_failure() {
    let t = Rig::new();
    t.start("huge-result", "huge");
    let failed = t.wait("huge-result", "failed");
    assert!(
        failed["error"].as_str().unwrap().contains("16 MiB"),
        "{failed}"
    );
}

#[test]
fn engine_stall_and_deadline_limits_stop_the_job() {
    let t = Rig::with(|config| config["engine_stall_secs"] = json!(2));
    t.start("stalled", "sleep");
    let engine = t.engine_pid("engine.pid");
    let failed = t.wait("stalled", "failed");
    assert!(
        failed["error"].as_str().unwrap().contains("no progress"),
        "{failed}"
    );
    gone(engine);

    let t = Rig::with(|config| {
        config["engine_stall_secs"] = json!(2);
        config["engine_deadline_secs"] = json!(4);
    });
    // A busy engine is not stalled; only the deadline stops it.
    t.start("too-long", "busy");
    let failed = t.wait("too-long", "failed");
    assert!(
        failed["error"].as_str().unwrap().contains("deadline"),
        "{failed}"
    );
}

#[test]
fn the_engine_log_stays_below_its_cap() {
    let t = Rig::with(|config| config["engine_log_cap_bytes"] = json!(65536));
    t.start("noisy", "noisy");
    t.wait("noisy", "succeeded");
    let log = fs::metadata(t.job("noisy").join("engine-stderr.log")).unwrap();
    assert!(log.len() <= 65536, "{}", log.len());
}

#[test]
fn an_eligibility_engine_does_not_outlive_its_rpc() {
    let t = Rig::new();
    let source = t.src.join("model.gguf");
    fs::write(&source, b"fixture").unwrap();
    let request = json!({"op":"gguf_eligibility","kind":"inspect",
        "options":{"output_format":"gguf"},
        "inputs":[{"host":"b","kind":"gguf","path":source}]});
    let mut command = t.command();
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(request.to_string().as_bytes())
        .unwrap();
    let engine = t.engine_pid("eligibility.pid");
    child.kill().unwrap();
    child.wait().unwrap();
    gone(engine);
}

#[test]
fn a_remote_editor_worker_does_not_describe_bundles() {
    let t = Rig::with(|config| config["weight_editor_host"] = json!("b"));
    let source = t.src.join("model.gguf");
    fs::write(&source, b"fixture").unwrap();
    let reply = t.rpc(json!({"op":"describe_progress","index":0,"count":1,
        "input":{"host":"b","kind":"gguf","path":source}}));
    assert!(
        reply["error"].as_str().unwrap().contains("Remote editor"),
        "{reply}"
    );
}

#[test]
fn the_probe_reply_names_the_worker_protocol() {
    let t = Rig::new();
    let reply = t.rpc(json!({"op":"offline_inference_probe","kind":"gguf"}));
    assert!(reply["ok"]["protocol"].as_u64().unwrap() >= 2, "{reply}");
}

/// Replace a host's worker with a wrapper that logs each request and can
/// change the traffic.
fn wrap(t: &Rig, host: &str, extra: &str, filter: &str) -> PathBuf {
    let wrapper = t.root.join(format!("{host}-worker"));
    let log = t.root.join(format!("{host}-requests"));
    script(
        &wrapper,
        &format!(
            "#!/bin/sh\nrequest=$(mktemp -p '{root}')\ncat > \"$request\"\n\
             head -c 200 \"$request\" >> '{log}'\necho >> '{log}'\n{extra}\n\
             '{WORKER}' \"$@\" < \"$request\"{filter}\nrm \"$request\"\n",
            root = t.root.display(),
            log = log.display(),
        ),
    );
    let mut config: Value = serde_json::from_slice(&fs::read(&t.dispatch).unwrap()).unwrap();
    config["hosts"][host]["worker"] = json!(wrapper);
    fs::write(&t.dispatch, config.to_string()).unwrap();
    log
}

fn transfer(t: &Rig, id: &str, action: &str) -> (Value, String) {
    t.dispatcher(
        action,
        id,
        Some(&json!({"kind":"transfer","inputs":[{"host":"a","path":t.src,"kind":"hf"}]})),
    )
}

fn large_source(t: &Rig) -> Vec<u8> {
    let bytes: Vec<u8> = (0..20 * 1024 * 1024_u32).map(|i| (i % 251) as u8).collect();
    fs::write(t.src.join("weights.bin"), &bytes).unwrap();
    bytes
}

#[test]
fn transfer_transport_warnings_do_not_accumulate() {
    let t = Rig::new();
    large_source(&t);
    for i in 0..4 {
        fs::write(t.src.join(format!("small-{i}")), [i; 8]).unwrap();
    }
    for host in ["a", "b"] {
        wrap(&t, host, "head -c 4096 /dev/zero | tr '\\0' w >&2", "");
    }
    let (reply, stderr) = transfer(&t, "warnings", "transfer");
    assert_eq!(reply["state"], "succeeded", "{reply}");
    assert!(stderr.len() <= 4096, "{}", stderr.len());
}

#[test]
fn new_peers_agree_on_larger_chunks_and_old_peers_keep_the_small_chunk() {
    for (old_target, reads) in [(false, 1), (true, 3)] {
        let t = Rig::new();
        let bytes = large_source(&t);
        let source = wrap(&t, "a", "", "");
        // A target without the field stands for an older worker.
        let filter = if old_target {
            " | sed 's/,\"max_chunk\":[0-9]*//'"
        } else {
            ""
        };
        wrap(&t, "b", "", filter);
        let (reply, _) = transfer(&t, "chunks", "transfer");
        assert_eq!(reply["state"], "succeeded", "{reply}");
        let copied = Path::new(reply["result"]["inputs"][0]["path"].as_str().unwrap());
        assert_eq!(fs::read(copied.join("weights.bin")).unwrap(), bytes);
        let log = fs::read_to_string(source).unwrap();
        assert_eq!(log.matches("{\"op\":\"read\"").count(), reads, "{log}");
    }
}

#[test]
fn a_preview_does_not_hash_the_cache_and_other_digests_do_not_wait() {
    let t = Rig::new();
    fs::write(t.src.join("model.gguf"), b"good").unwrap();
    let (copied, _) = transfer(&t, "seed", "transfer");
    assert_eq!(copied["state"], "succeeded", "{copied}");
    let dest = Path::new(copied["result"]["inputs"][0]["path"].as_str().unwrap());
    fs::write(dest.join("model.gguf"), b"evil").unwrap();
    let (preview, _) = transfer(&t, "preview", "preview_transfer");
    assert_eq!(preview["state"], "succeeded", "{preview}");
    assert_eq!(preview["result"]["missing_bytes"], 0);
    assert_eq!(transfer(&t, "reuse", "transfer").0["state"], "failed");

    // Another transfer holds the cache for its own digest.
    let held = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(t.root.join("b/cache.lock"))
        .unwrap();
    fs2::FileExt::lock_shared(&held).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_brewery-dispatch"));
    command
        .env("BREWERY_DISPATCH_CONFIG", &t.dispatch)
        .args(["preview_transfer", "b", "unblocked"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    let mut child = command.spawn().unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            json!({"kind":"transfer","inputs":[{"host":"a","path":t.src,"kind":"hf"}]})
                .to_string()
                .as_bytes(),
        )
        .unwrap();
    let until = Instant::now() + Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= until {
            child.kill().unwrap();
            panic!("a transfer waited for the whole cache");
        }
        thread::sleep(Duration::from_millis(20));
    }
    let mut out = String::new();
    child.stdout.unwrap().read_to_string(&mut out).unwrap();
    assert!(out.contains("succeeded"), "{out}");
}
