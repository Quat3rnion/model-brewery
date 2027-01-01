use crate::{
    App, Error,
    admin::worker_lanes::{self, PREPARE, SETTINGS_PROTOCOL},
    backend_hf, blocking,
    domain::{
        Envelope, GGUF_QUALITY_READY, Host, INDEXED_GGUF_GENERATE, INDEXED_GGUF_QUALITY_READY,
        INDEXED_HF_GENERATE, Job, ProgressDetail, State, candidates,
    },
    store::{Store, store_fatal},
};
use brewery_worker::worker_settings::{ProbeReply, Settings};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, value::RawValue};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    process::Stdio,
    sync::{Arc, Mutex, atomic::Ordering},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt as _, AsyncWriteExt as _},
    process::Command,
    task::JoinSet,
    time::{Instant, sleep, timeout},
};

/// The latest progress and detail of each job that has a sample to write.
pub(crate) type Batch = BTreeMap<String, (Option<String>, Option<ProgressDetail>)>;
/// Samples wait here for the next turn of the dispatcher loop.
pub(crate) type Samples = Mutex<Batch>;

// Each relaunch resumes staging. Without any staging advance, this many
// launches that never reach a running worker job show that none will.
const MAX_RELAUNCHES: u32 = 20;
/// The oldest worker protocol that reports all that this controller checks.
const MIN_PROTOCOL: u32 = 2;
/// The first worker protocol with judged answer checks and their settings.
const ANSWERS_PROTOCOL: u32 = 5;
/// Answer checks name their device from this protocol.
pub(crate) const DEVICE_PROTOCOL: u32 = 8;
/// Scores of a chosen device in float32.
pub(crate) const SCORE_PROTOCOL: u32 = 9;
/// LoRA adapter export from indexed HF scratch or rotation lists.
pub(crate) const LORA_EXPORT_PROTOCOL: u32 = 10;
/// The error of a job that a restart left unstarted. Nothing runs for it.
pub(crate) const NEVER_RAN: &str =
    "Interrupted job was not running on its worker; not restarted automatically";
/// Stock reuse in answer checks, and the storage request.
pub(crate) const CAMPAIGN_PROTOCOL: u32 = 7;
/// The first worker protocol that applies rotation lists.
const ROTATION_PROTOCOL: u32 = 4;
const RESULT_LIMIT: usize = 32 * 1024 * 1024;
const SHORT_RPC: Duration = Duration::from_secs(30);
const OFFLINE_PROBE_FAILED: &str =
    "Pinned offline runtime probe did not pass; check the executor configuration";
pub(crate) const HF_PROBE_PENDING: &str = "HF runtime pending probe";
pub(crate) const HF_OPT_IN_REQUIRED: &str =
    "HF generation is not enabled on this host; opt in with hf_generate.";
pub(crate) const HF_PROBE_TIMEOUT_SETTING: &str = "BREWERY_HF_PROBE_TIMEOUT_SECS";

/// A launch failure that a retry cannot change: nothing was sent, or the
/// worker refused the request (dispatcher exit code 2). Every other dispatch
/// error can be a transport fault, so the job stays `running`.
#[derive(Debug)]
struct LaunchError {
    sent: bool,
    text: String,
}

impl std::fmt::Display for LaunchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for LaunchError {}

/// True when the worker answered and refused the request.
pub(crate) fn refused(error: &Error) -> bool {
    error
        .downcast_ref::<LaunchError>()
        .is_some_and(|error| error.sent)
}

fn not_sent(error: impl std::fmt::Display) -> Error {
    Box::new(LaunchError {
        sent: false,
        text: error.to_string(),
    })
}

type Readiness = Result<String, String>;
enum ProbeState {
    Pending,
    Complete(Readiness),
}
/// What one offline probe says: readiness, and the device of answer checks.
type Probed = (Readiness, Option<String>);
/// The GGUF and quality probes of an indexed editor, and its answer device.
pub(crate) type EditorReadiness = ([Readiness; 2], Option<String>);
type ProbeResult = Arc<Mutex<ProbeState>>;
#[derive(Default)]
pub(crate) struct HfProbes(
    Mutex<BTreeMap<(String, Option<uuid::Uuid>), ProbeResult>>,
    // Completed probes, so that the dispatcher loop can report them.
    Arc<std::sync::atomic::AtomicU64>,
    // Version bumped on start and completion to invalidate cached host views.
    Arc<std::sync::atomic::AtomicU64>,
    // Wakes the dispatcher loop when a probe finishes.
    Arc<tokio::sync::Notify>,
);

impl HfProbes {
    pub(crate) fn version(&self) -> u64 {
        self.2.load(Ordering::Acquire)
    }

    pub(crate) fn notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.3.notified()
    }
}

fn describe_readiness(host: &mut Host, capability: &str, result: &Readiness) {
    host.capabilities.insert(capability.into(), result.is_ok());
    match result {
        Ok(engine_version) => {
            host.reasons.remove(capability);
            host.runtime_engine_versions
                .insert(capability.into(), engine_version.clone());
        }
        Err(reason) => {
            host.reasons.insert(capability.into(), reason.clone());
            host.runtime_engine_versions.remove(capability);
        }
    }
}

pub(crate) fn describe_editor_readiness(host: &mut Host, readiness: Option<&EditorReadiness>) {
    let unprobed = Err("The indexed editor's pinned offline runtime probe has not run".into());
    for (index, capability) in [INDEXED_GGUF_GENERATE, INDEXED_GGUF_QUALITY_READY]
        .into_iter()
        .enumerate()
    {
        describe_readiness(
            host,
            capability,
            readiness.map_or(&unprobed, |r| &r.0[index]),
        );
    }
    describe_readiness(host, INDEXED_HF_GENERATE, &unprobed);
    host.answer_device = readiness.and_then(|r| r.1.clone());
}

/// The input of `start-configured`.
#[derive(Serialize)]
struct Configured<'a> {
    job: &'a RawValue,
    settings: &'a Settings,
}

pub struct Dispatcher {
    pub command: PathBuf,
    pub backend: Option<backend_hf::Lane>,
    pub local_edit: Arc<crate::local_edit::Lanes>,
    pub ssh_hosts: Arc<crate::infra_hosts::Registry>,
    pub remote_edit: Arc<crate::remote_edit::Installer>,
    pub launch_timeout: Duration,
    pub poll: Duration,
    pub hf_probe_timeout: Duration,
    pub hf_probes: HfProbes,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum WorkerState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Missing,
}

const ERROR_CODES: &[&str] = &[
    "weight_prepare_required",
    "weight_source_changed",
    "weight_proof_invalid",
    "setting_unavailable",
];

/// The job code of a worker failure: named by the reply, or in its message.
fn error_code(named: Option<&str>, message: Option<&str>) -> Option<&'static str> {
    let known = |found: &dyn Fn(&str) -> bool| ERROR_CODES.iter().copied().find(|c| found(c));
    known(&|code| named == Some(code))
        .or_else(|| known(&|code| message.is_some_and(|message| message.contains(code))))
}

#[derive(Deserialize)]
struct WorkerReply {
    state: WorkerState,
    progress: String,
    progress_detail: Option<Box<RawValue>>,
    result: Option<Map<String, Value>>,
    error: Option<String>,
    #[serde(default)]
    error_code: Option<String>,
    /// The settings receipt of a configured start.
    #[serde(default)]
    settings: Option<Value>,
}

impl Dispatcher {
    pub async fn hf_token(
        &self,
        host: &str,
        request: brewery_worker::hf_download::TokenRequest,
    ) -> Result<bool, Error> {
        self.call_hf_token(host, None, request).await
    }

    pub async fn remove_hf_token(&self, host: &str) -> Result<bool, Error> {
        use brewery_worker::hf_download::TokenRequest::{Generation, Remove};
        let generation: Option<String> = self.call_hf_token(host, None, Generation).await?;
        match generation {
            Some(generation) if brewery_worker::is_digest(&generation) => {
                self.hf_token(host, Remove { generation }).await
            }
            Some(_) => Err("worker credential generation unavailable".into()),
            None => Ok(false),
        }
    }

    pub async fn shared_hf_token_slot(
        &self,
        host: &str,
        editor: uuid::Uuid,
    ) -> Result<bool, Error> {
        use brewery_worker::hf_download::TokenRequest::Slot;
        let (normal, generation): (String, String) = tokio::try_join!(
            self.call_hf_token(host, None, Slot),
            self.call_hf_token(host, Some(editor), Slot),
        )?;
        Ok(brewery_worker::is_digest(&normal) && normal == generation)
    }

    async fn call_hf_token<T: serde::de::DeserializeOwned>(
        &self,
        host: &str,
        editor: Option<uuid::Uuid>,
        request: brewery_worker::hf_download::TokenRequest,
    ) -> Result<T, Error> {
        let mut command = Command::new(&self.command);
        if let Some(editor) = editor {
            command.env(
                "BREWERY_DISPATCH_CONFIG",
                self.remote_edit.config_for(editor),
            );
        } else if let Some(config) = self.ssh_hosts.config_for(&[host])? {
            command.env("BREWERY_DISPATCH_CONFIG", config);
        }
        let payload = serde_json::to_vec(&request)?;
        let mut child = command
            .args(["hf-token", host])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let mut stdin = child.stdin.take().expect("piped credential input");
        let stdout = child.stdout.take().expect("piped credential status");
        let io = async {
            let send = async move { stdin.write_all(&payload).await };
            tokio::try_join!(send, read_limited(stdout, 128), child.wait())
        };
        let (_, response, status) = timeout(SHORT_RPC, io).await??;
        if !status.success() {
            return Err("worker credential status unavailable".into());
        }
        Ok(serde_json::from_slice(&response)?)
    }

    pub(crate) async fn gguf_eligibility(
        &self,
        job: &Job,
        envelope: &Envelope,
    ) -> Result<Value, Error> {
        self.invoke(
            "gguf-eligibility",
            job,
            Some(envelope),
            Some(serde_json::to_vec(envelope)?),
            SHORT_RPC,
            2048,
        )
        .await
    }

    pub(crate) async fn direction_model(
        &self,
        job: &Job,
        request: &brewery_worker::direction_model::Request,
    ) -> Result<Option<brewery_worker::direction_model::Dimensions>, Error> {
        self.invoke(
            "direction-model",
            job,
            None,
            Some(serde_json::to_vec(request)?),
            Duration::from_secs(600),
            2048,
        )
        .await
    }

    pub async fn probe_qsa_hosts(
        &self,
        hosts: &mut [crate::domain::Host],
        enrolled: Vec<crate::domain::Host>,
        enrolled_opt_ins: &BTreeSet<String>,
    ) -> BTreeMap<String, String> {
        use brewery_worker::qsa::{JOB, probe_receipt};
        let mut probes = JoinSet::new();
        for (index, host) in hosts.iter().chain(&enrolled).enumerate() {
            let enrolled_host = index >= hosts.len();
            let opted_in = if enrolled_host {
                enrolled_opt_ins.contains(&host.id)
            } else {
                host.capabilities.get(JOB) == Some(&true)
            };
            if !opted_in {
                continue;
            }
            let config = if enrolled_host {
                match self.ssh_hosts.config_for(&[&host.id]) {
                    Ok(Some(config)) => Some(config),
                    _ => continue,
                }
            } else {
                None
            };
            let host = host.id.clone();
            let dispatch = self.command.clone();
            probes.spawn(async move {
                let ready = async {
                    let mut command = Command::new(dispatch);
                    if let Some(config) = config {
                        command.env("BREWERY_DISPATCH_CONFIG", config);
                    }
                    let mut child = command
                        .args(["qsa-probe", &host])
                        .stdin(Stdio::null())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .kill_on_drop(true)
                        .spawn()?;
                    let stdout = child.stdout.take().expect("piped stdout");
                    let (bytes, status) =
                        tokio::try_join!(read_limited(stdout, 4096), child.wait())?;
                    Ok::<_, std::io::Error>(
                        status.success()
                            && serde_json::from_slice(&bytes)
                                .is_ok_and(|receipt| probe_receipt(&receipt)),
                    )
                };
                let ready = matches!(timeout(SHORT_RPC, ready).await, Ok(Ok(true)));
                (index, ready)
            });
        }
        let mut verified = BTreeMap::new();
        // A host stays disabled unless its own probe succeeds, also when a
        // probe task fails.
        for host in hosts.iter_mut() {
            if host.capabilities.get(JOB) == Some(&true) {
                host.capabilities.insert(JOB.into(), false);
                host.reasons.insert(
                    JOB.into(),
                    "QSA GPU runtime probe failed; check the worker configuration, GPU availability, and Python dependencies".into(),
                );
            }
        }
        while let Some(result) = probes.join_next().await {
            let Ok((index, ready)) = result else { continue };
            if let Some(host) = hosts.get_mut(index) {
                if ready {
                    host.capabilities.insert(JOB.into(), true);
                    host.reasons.remove(JOB);
                }
            } else if ready {
                let host = &enrolled[index - hosts.len()];
                if let Some(binding) = &host.provision_binding {
                    verified.insert(host.id.clone(), binding.clone());
                }
            }
        }
        verified
    }

    pub(crate) async fn probe_offline_inference(&self, hosts: &mut [Host]) {
        use brewery_worker::runtime_eval::GGUF;
        let mut probes = JoinSet::new();
        for (index, host) in hosts.iter_mut().enumerate() {
            describe_readiness(
                host,
                GGUF_QUALITY_READY,
                &Err("GGUF quality is not enabled on this worker".into()),
            );
            for (capability, kind, enabled) in [
                (GGUF, "gguf", host.capabilities.get(GGUF) == Some(&true)),
                (GGUF_QUALITY_READY, "quality", host.gguf_quality_required),
            ] {
                if !enabled {
                    continue;
                }
                let host = host.id.clone();
                let dispatch = self.command.clone();
                let config = self.ssh_hosts.config_for(&[&host]);
                probes.spawn(async move {
                    let result = match config {
                        Ok(config) => {
                            offline_probe(&dispatch, &host, kind, config.as_deref(), SHORT_RPC)
                                .await
                        }
                        Err(_) => (Err(OFFLINE_PROBE_FAILED.into()), None),
                    };
                    (index, capability, result)
                });
            }
        }
        while let Some(Ok((index, capability, (result, device)))) = probes.join_next().await {
            describe_readiness(&mut hosts[index], capability, &result);
            hosts[index].answer_device = device.or_else(|| hosts[index].answer_device.take());
        }
    }

    pub(crate) fn start_hf_probes(&self, hosts: &[Host]) {
        for host in hosts.iter().filter(|host| host.hf_generate_enabled) {
            let config = self.ssh_hosts.config_for(&[&host.id]);
            self.start_hf_probe(host.id.clone(), None, config.map_err(|_| ()));
        }
    }

    pub(crate) async fn probe_offline_editor(
        &self,
        host: &str,
        id: uuid::Uuid,
        hf_generate_enabled: bool,
    ) -> EditorReadiness {
        let config = self.remote_edit.config_for(id);
        if hf_generate_enabled {
            self.start_hf_probe(host.to_owned(), Some(id), Ok(Some(config.clone())));
        }
        let probe = |kind| offline_probe(&self.command, host, kind, Some(&config), SHORT_RPC);
        let ((gguf, device), (quality, _)) = tokio::join!(probe("gguf"), probe("quality"));
        ([gguf, quality], device)
    }

    fn start_hf_probe(
        &self,
        host: String,
        editor: Option<uuid::Uuid>,
        config: Result<Option<PathBuf>, ()>,
    ) {
        let result = Arc::new(Mutex::new(ProbeState::Pending));
        {
            let mut probes = self.hf_probes.0.lock().expect("HF probe lock");
            probes.retain(|(id, route), _| id != &host || route.is_some() != editor.is_some());
            probes.insert((host.clone(), editor), result.clone());
        }
        self.hf_probes.2.fetch_add(1, Ordering::Release);
        let dispatch = self.command.clone();
        let deadline = self.hf_probe_timeout;
        let completed = self.hf_probes.1.clone();
        let version = self.hf_probes.2.clone();
        let notify = self.hf_probes.3.clone();
        tokio::spawn(async move {
            let ready = match config {
                Ok(config) => {
                    offline_probe(&dispatch, &host, "hf", config.as_deref(), deadline)
                        .await
                        .0
                }
                Err(()) => Err(OFFLINE_PROBE_FAILED.into()),
            };
            *result.lock().expect("HF probe result lock") = ProbeState::Complete(ready);
            completed.fetch_add(1, Ordering::Release);
            version.fetch_add(1, Ordering::Release);
            notify.notify_waiters();
        });
    }

    pub(crate) fn describe_hf_probe(&self, host: &mut Host, editor: Option<uuid::Uuid>) {
        if !host.hf_generate_enabled {
            if editor.is_some() {
                describe_readiness(host, INDEXED_HF_GENERATE, &Err(HF_OPT_IN_REQUIRED.into()));
            }
            return;
        }
        let probes = self.hf_probes.0.lock().expect("HF probe lock");
        if let Some(result) = probes.get(&(host.id.clone(), editor)) {
            let capability = if editor.is_some() {
                INDEXED_HF_GENERATE
            } else {
                brewery_worker::runtime_eval::HF
            };
            host.pending_capabilities.remove(capability);
            match &*result.lock().expect("HF probe result lock") {
                ProbeState::Pending => {
                    host.pending_capabilities.insert(capability.into());
                    host.capabilities.insert(capability.into(), false);
                    host.reasons
                        .insert(capability.into(), HF_PROBE_PENDING.into());
                    host.runtime_engine_versions.remove(capability);
                }
                ProbeState::Complete(result) => describe_readiness(host, capability, result),
            }
        }
    }

    async fn call(
        &self,
        action: &str,
        job: &Job,
        envelope: Option<&Envelope>,
        settings: Option<&Settings>,
    ) -> Result<WorkerReply, Error> {
        if action == "start"
            && job.kind == brewery_worker::hf_download::PUBLISH
            && let Some(editor) = job.remote_editor
            && !self
                .shared_hf_token_slot(&job.host, editor)
                .await
                .unwrap_or(false)
        {
            return Ok(WorkerReply {
                state: WorkerState::Failed,
                progress: "Hugging Face token slot unavailable".into(),
                progress_detail: None,
                result: None,
                error: Some("The worker and its editor generation must share the same Hugging Face token slot".into()),
                error_code: None,
                settings: None,
            });
        }
        let duration = if envelope.is_some() {
            // `drive` ends a launch that stops making progress. Cleanup has no
            // progress samples, so it keeps a total limit.
            if action == "cleanup" {
                self.launch_timeout
            } else {
                Duration::MAX
            }
        } else {
            SHORT_RPC
        };
        let payload = envelope
            .map(|envelope| {
                if job.kind == brewery_worker::hgn_edit::JOB {
                    return crate::scratch::hgn_edit::wire(job, envelope);
                }
                if job.kind == brewery_worker::hgn_checks::JOB {
                    return crate::scratch::hgn_checks::wire(job, envelope);
                }
                if job.kind == brewery_worker::weight_source::scratch::indexed::JOB {
                    return crate::scratch::indexed::wire(envelope);
                }
                if job.kind == brewery_worker::weight_source::scratch::lora::JOB {
                    return crate::scratch::lora::wire(envelope);
                }
                if !envelope.scratch_pins.is_empty()
                    && matches!(envelope.inputs.as_slice(), [i] if brewery_worker::qwen4_direction::job(&job.kind, &i.kind))
                {
                    let mut wire = serde_json::to_value(envelope)?;
                    wire.as_object_mut().unwrap().remove("scratch_pins");
                    let source = &envelope.inputs[0];
                    if let Some(pin) = envelope.scratch_pins.get(&source.path) {
                        wire["inputs"][0][brewery_worker::qwen4_direction::SCRATCH_PIN] = serde_json::json!(pin);
                    }
                    if !job.dispatch_resources.is_empty() {
                        wire["resources"] = serde_json::to_value(job.dispatch_resources)?;
                    }
                    return Ok(serde_json::to_vec(&wire)?);
                }
                if job.kind == brewery_worker::judge::JOB && job.remote_editor.is_some() {
                    // The editor finds each file by its producing job.
                    let mut wire = serde_json::to_value(envelope)?;
                    wire.as_object_mut().unwrap().remove("scratch_pins");
                    for (i, input) in envelope.inputs.iter().enumerate() {
                        wire["inputs"][i]["sha256"] =
                            serde_json::json!(envelope.scratch_pins.get(&input.path));
                    }
                    return Ok(serde_json::to_vec(&wire)?);
                }
                let offline = brewery_worker::runtime_eval::requested(
                    &job.kind,
                    &Value::Object(envelope.options.clone()),
                );
                if job.remote_editor.is_some()
                    && !envelope.scratch_pins.is_empty()
                    && (job.format == crate::gguf::Format::Gguf
                        && matches!(
                            job.kind.as_str(),
                            "inspect"
                                | "plan"
                                | "convert"
                                | "verify"
                                | brewery_worker::gguf_quality::STAGE
                        )
                        || offline)
                {
                    let mut wire = serde_json::to_value(envelope)?;
                    wire.as_object_mut().unwrap().remove("scratch_pins");
                    let source = envelope
                        .inputs
                        .first()
                        .ok_or("indexed scratch job is missing its source input")?;
                    let pin = envelope
                        .scratch_pins
                        .get(&source.path)
                        .ok_or("indexed scratch job is missing its source pin")?;
                    wire["inputs"][0]
                        [brewery_worker::weight_source::scratch::indexed::GGUF_SOURCE] =
                        serde_json::json!(pin);
                    if !job.dispatch_resources.is_empty()
                        && (job.kind == brewery_worker::gguf_quality::STAGE || offline)
                    {
                        wire["resources"] = serde_json::to_value(job.dispatch_resources)?;
                    }
                    return Ok(serde_json::to_vec(&wire)?);
                }
                if job.dispatch_resources.is_empty()
                    && !job.scratch_job
                    && envelope.qsa_teacher_sha256.is_none()
                    && envelope.hf_register_input_sha256.is_none()
                {
                    Ok(serde_json::to_vec(envelope)?)
                } else {
                    let mut wire = serde_json::to_value(envelope)?;
                    wire.as_object_mut().unwrap().remove("scratch_pins");
                    wire.as_object_mut().unwrap().remove("heretic_runs");
                    wire.as_object_mut().unwrap().remove("hf_register_input_sha256");
                    if let Some(pin) = wire.as_object_mut().unwrap().remove("qsa_teacher_sha256") {
                        if job.kind != brewery_worker::qsa::JOB || envelope.inputs.is_empty() {
                            return Err(
                                "QSA teacher attestation is not bound to a training input".into()
                            );
                        }
                        wire["inputs"][0][brewery_worker::qsa::TEACHER_PIN] = pin;
                    }
                    if !job.dispatch_resources.is_empty() {
                        wire["resources"] = serde_json::to_value(job.dispatch_resources)?;
                    }
                    Ok(serde_json::to_vec(&wire)?)
                }
            })
            .transpose()
            .map_err(not_sent)?;
        // Settings go around the finished wire job, whatever built it.
        let (action, payload) = match (action, settings, payload) {
            ("start", Some(settings), Some(job)) => {
                let job: Box<RawValue> = serde_json::from_slice(&job).map_err(not_sent)?;
                let request = Configured {
                    job: &job,
                    settings,
                };
                (
                    "start-configured",
                    Some(serde_json::to_vec(&request).map_err(not_sent)?),
                )
            }
            (action, _, payload) => (action, payload),
        };
        self.invoke(action, job, envelope, payload, duration, RESULT_LIMIT)
            .await
    }

    pub(crate) async fn settings_probe(
        &self,
        job: &Job,
        settings: &Settings,
        limit: Duration,
    ) -> Result<ProbeReply, Error> {
        self.invoke(
            "settings-probe",
            job,
            None,
            Some(serde_json::to_vec(settings)?),
            limit,
            1024 * 1024,
        )
        .await
    }

    /// Read or change the private answer cache of one local worker.
    /// The protocol of a worker or its editor, before a rotation search.
    pub(crate) async fn storage_protocol(
        &self,
        host: &str,
        editor: Option<uuid::Uuid>,
    ) -> Option<u32> {
        self.worker_protocol(&cache_job(host, editor, "probe"))
            .await
    }

    /// Free disk, or remove the files of one finished job of an editor.
    pub(crate) async fn storage(
        &self,
        host: &str,
        editor: uuid::Uuid,
        campaign: &str,
        request: &brewery_worker::storage::Request,
    ) -> Result<brewery_worker::storage::Reply, Error> {
        let job = cache_job(host, Some(editor), campaign);
        self.invoke(
            "storage",
            &job,
            None,
            Some(serde_json::to_vec(request)?),
            SHORT_RPC,
            64 << 10,
        )
        .await
    }

    pub(crate) async fn answers(
        &self,
        host: &str,
        editor: Option<uuid::Uuid>,
        run: &str,
        request: &brewery_worker::answer_cache::Request,
    ) -> Result<brewery_worker::answer_cache::Reply, Error> {
        let job = cache_job(host, editor, run);
        // A score preview is itself a new RPC. Check before sending it.
        if matches!(
            request,
            brewery_worker::answer_cache::Request::ScoreCounts { .. }
        ) && self
            .worker_protocol(&job)
            .await
            .is_some_and(|p| p < SCORE_PROTOCOL)
        {
            return Err(format!(
                "worker_update_required: score_neurons needs a newer worker. {}",
                update_worker(&job)
            )
            .into());
        }
        self.invoke(
            "answers",
            &job,
            None,
            Some(serde_json::to_vec(request)?),
            SHORT_RPC,
            8 << 20,
        )
        .await
    }

    pub async fn trace_read(
        &self,
        job: &Job,
        slice: &brewery_worker::trace::Slice,
    ) -> Result<brewery_worker::trace::ReadReply, Error> {
        self.invoke(
            "trace-read",
            job,
            None,
            Some(serde_json::to_vec(slice)?),
            SHORT_RPC,
            brewery_worker::trace::RESPONSE_CAP + 128,
        )
        .await
    }

    /// The protocol of the worker that would run this job. A worker that does
    /// not know the request is older than the report. `None`: no answer.
    pub(crate) async fn worker_protocol(&self, job: &Job) -> Option<u32> {
        #[derive(Deserialize)]
        struct Reply {
            protocol: u32,
        }
        match self
            .invoke::<Reply>("protocol", job, None, None, SHORT_RPC, 256)
            .await
        {
            Ok(reply) => Some(reply.protocol),
            Err(error) => error
                .to_string()
                .contains("unknown variant `protocol`")
                .then_some(0),
        }
    }

    async fn invoke<T: serde::de::DeserializeOwned>(
        &self,
        action: &str,
        job: &Job,
        envelope: Option<&Envelope>,
        payload: Option<Vec<u8>>,
        duration: Duration,
        limit: usize,
    ) -> Result<T, Error> {
        let backend = if job.host == backend_hf::ID {
            Some(
                self.backend
                    .as_ref()
                    .ok_or_else(|| not_sent("Backend downloader is unavailable"))?,
            )
        } else {
            None
        };
        let local = if job.local_edit {
            Some(
                self.local_edit
                    .get(&job.host)
                    .ok_or_else(|| not_sent("Local CPU editor is unavailable"))?,
            )
        } else {
            None
        };
        let mut command = Command::new(if local.is_some() {
            &self.local_edit.dispatch
        } else {
            backend.map_or(&self.command, |lane| &lane.dispatch)
        });
        if let Some(lane) = local {
            let config = if job.scratch_job {
                lane.scratch_config(&job.id)
            } else if job.directory_revision.is_some() {
                lane.job_config(&job.id)
            } else {
                lane.config.clone()
            };
            command
                .env_clear()
                .env("PATH", "/usr/bin:/bin")
                .env("BREWERY_DISPATCH_CONFIG", config);
        } else if let Some(id) = job.remote_editor {
            command.env("BREWERY_DISPATCH_CONFIG", self.remote_edit.config_for(id));
        } else if let Some(lane) = backend {
            command.env_clear().env(
                "BREWERY_DISPATCH_CONFIG",
                lane.config_for(&job.kind)
                    .ok_or_else(|| not_sent("Backend executor unavailable for this operation"))?,
            );
        } else {
            let mut ids = vec![job.host.as_str()];
            if let Some(envelope) = envelope {
                ids.extend(envelope.inputs.iter().map(|model| model.host.as_str()));
            }
            if let Some(config) = self.ssh_hosts.config_for(&ids).map_err(not_sent)? {
                command.env("BREWERY_DISPATCH_CONFIG", config);
            }
        }
        let mut child = command
            .args([action, &job.host, &job.id])
            .stdin(if payload.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .map_err(not_sent)?;
        let mut group = Group(child.id().unwrap_or(0));
        let mut stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let io = async {
            let write = async {
                if let (Some(pipe), Some(data)) = (stdin.as_mut(), payload) {
                    // Some dispatch rejections close stdin without reading. Preserve
                    // the exit status and stdout rather than hiding it behind EPIPE.
                    if let Err(err) = pipe.write_all(&data).await
                        && err.kind() != std::io::ErrorKind::BrokenPipe
                    {
                        return Err(err);
                    }
                }
                drop(stdin);
                Ok(())
            };
            tokio::try_join!(
                write,
                read_limited(stdout, limit),
                read_tail(stderr, 64 * 1024),
                child.wait()
            )
        };
        let (_, stdout, stderr, status) = timeout(duration, io)
            .await
            .map_err(|_| format!("{action} timed out"))??;
        // Reaped: the group ID can now belong to another process.
        group.0 = 0;
        if !status.success() {
            let refused = status.code() == Some(2);
            let fail = |text: String| -> Error {
                if refused {
                    Box::new(LaunchError { sent: true, text })
                } else {
                    text.into()
                }
            };
            if (backend.is_some() || local.is_some()) && action != "settings-probe" {
                let message = match sanitized_executor_error(&stdout) {
                    Some(detail) => {
                        format!("Independent executor {action} failed ({status}): {detail}")
                    }
                    None => format!("Independent executor {action} failed ({status})"),
                };
                return Err(fail(message));
            }
            let text = serde_json::from_slice::<Value>(&stdout)
                .ok()
                .and_then(|value| {
                    value
                        .get("error")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| String::from_utf8_lossy(&stderr).trim().to_owned());
            return Err(fail(format!(
                "{action} exited {status}: {}",
                bounded(&text, 2048)
            )));
        }
        Ok(serde_json::from_slice(&stdout)?)
    }
}

async fn offline_probe(
    dispatch: &std::path::Path,
    host: &str,
    kind: &str,
    config: Option<&std::path::Path>,
    deadline: Duration,
) -> Probed {
    let read = async {
        let mut command = Command::new(dispatch);
        if let Some(config) = config {
            command.env("BREWERY_DISPATCH_CONFIG", config);
        }
        command.args(["offline-inference-probe", host, kind]);
        if kind == "hf" {
            command.arg(deadline.as_secs().to_string());
        }
        let mut child = command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .process_group(0)
            .kill_on_drop(true)
            .spawn()?;
        let mut group = Group(child.id().unwrap_or(0));
        let stdout = child.stdout.take().expect("piped stdout");
        let (bytes, status) = tokio::try_join!(read_limited(stdout, 4096), child.wait())?;
        group.0 = 0;
        Ok::<_, std::io::Error>(
            status
                .success()
                .then(|| serde_json::from_slice::<Value>(&bytes).ok())
                .flatten(),
        )
    };
    let result = match timeout(deadline, read).await {
        Ok(result) => result.ok().flatten(),
        Err(_) if kind == "hf" => {
            let reason = format!("HF runtime probe timed out after {} s", deadline.as_secs());
            return (Err(reason), None);
        }
        Err(_) => None,
    };
    if let Some(result) = result.as_ref().filter(|result| result["ready"] == true) {
        let readiness = validate_offline_receipt(result, kind);
        let device = result["receipt"]["answer_device"]
            .as_str()
            .filter(|device| {
                readiness.is_ok()
                    && device.len() <= 256
                    && !device.chars().any(char::is_control)
                    && (*device == "cpu" || device.starts_with("gpu: "))
            })
            .map(str::to_owned);
        (readiness, device)
    } else {
        let reason = result
            .as_ref()
            .and_then(|value| value["reason"].as_str())
            .filter(|s| !s.is_empty() && s.len() <= 256 && !s.chars().any(char::is_control))
            .unwrap_or(OFFLINE_PROBE_FAILED);
        (Err(reason.into()), None)
    }
}

fn validate_offline_receipt(reply: &Value, kind: &str) -> Readiness {
    use brewery_worker::is_digest;

    let receipt = reply
        .get("receipt")
        .ok_or("editor runtime predates the sandboxed probe; update it")?
        .as_object()
        .ok_or("Invalid offline runtime probe receipt")?;
    if receipt.get("schema_version").and_then(Value::as_u64) != Some(1) {
        return Err("Unsupported offline runtime probe receipt schema version".into());
    }
    if receipt.get("kind").and_then(Value::as_str) != Some(kind) {
        return Err("Offline runtime probe receipt kind does not match the request".into());
    }
    if receipt.get("sandboxed").and_then(Value::as_bool) != Some(true) {
        return Err("Offline runtime probe receipt is not sandboxed".into());
    }
    let pin = match kind {
        "gguf" => "llama_server_sha256",
        "hf" => "hf_records_sha256",
        "quality" => "llama_perplexity_sha256",
        _ => return Err("Unknown offline runtime probe kind".into()),
    };
    let digest = receipt
        .get("pins")
        .and_then(|pins| pins.get(pin))
        .and_then(Value::as_str)
        .ok_or("Offline runtime probe receipt is missing its kind-specific SHA-256")?;
    let expected = reply["expected_sha256"]
        .as_str()
        .filter(|s| is_digest(s))
        .ok_or("Offline runtime probe reply has no valid expected SHA-256")?;
    if digest != expected {
        return Err(
            "Offline runtime probe receipt SHA-256 does not match the configured pin".into(),
        );
    }
    let version = receipt
        .get("engine_version")
        .and_then(Value::as_str)
        .filter(|s| {
            (1..=64).contains(&s.len())
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b".-+_".contains(&b))
        })
        .ok_or("Offline runtime probe receipt has no valid engine version")?;
    Ok(version.to_owned())
}

/// The process group of a dispatcher child. A drop before the child is reaped
/// (a timeout, a cancel or an output limit) also kills what it started, such as
/// `ssh`. A local worker starts its own session and is not a member.
struct Group(u32);

impl Drop for Group {
    fn drop(&mut self) {
        brewery_worker::supervised::signal_group(self.0, libc::SIGKILL);
    }
}

/// Read a pipe to its end and keep its last `max` bytes.
async fn read_tail(mut pipe: impl AsyncRead + Unpin, max: usize) -> std::io::Result<Vec<u8>> {
    let mut tail = Vec::new();
    let mut chunk = [0; 8192];
    loop {
        let read = pipe.read(&mut chunk).await?;
        if read == 0 {
            return Ok(tail);
        }
        tail.extend_from_slice(&chunk[..read]);
        if tail.len() > max {
            tail.drain(..tail.len() - max);
        }
    }
}

pub(crate) async fn read_limited(
    pipe: impl AsyncRead + Unpin,
    max: usize,
) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    pipe.take(max as u64 + 1).read_to_end(&mut bytes).await?;
    if bytes.len() > max {
        return Err(std::io::Error::other(
            "dispatcher output exceeded size limit",
        ));
    }
    Ok(bytes)
}

pub async fn run(app: Arc<App>, dispatch: Arc<Dispatcher>) -> Result<(), Error> {
    let mut jobs = JoinSet::new();
    let mut searches = JoinSet::new();
    let recovered = app.with_store(|store| -> Result<_, Error> {
        let mut running = store.by_state(State::Running)?;
        for job in &mut running {
            if job.kind == brewery_worker::ablation_search::JOB {
                continue;
            }
            if (job.host == backend_hf::ID
                && dispatch
                    .backend
                    .as_ref()
                    .and_then(|lane| lane.config_for(&job.kind))
                    .is_none())
                || (job.local_edit
                    && !dispatch.local_edit.get(&job.host).is_some_and(|lane| {
                        // Without its grant config the job cannot have started.
                        job.scratch_job
                            || job.directory_revision.is_none()
                            || lane.job_config(&job.id).is_file()
                    }))
            {
                job.state = if job.cancel_requested {
                    State::Cancelled
                } else {
                    State::Failed
                };
                job.progress = "Independent executor is unavailable after restart".into();
                job.progress_detail = None;
                job.error = None;
                store.update(job, None)?;
                continue;
            }
            job.progress = "Controller was interrupted; reconciling with worker".into();
            job.progress_detail = None;
            job.error = None;
            store.update(job, None)?;
        }
        running.retain(|job| {
            job.state == State::Running && job.kind != brewery_worker::ablation_search::JOB
        });
        Ok(running)
    })?;
    for job in recovered {
        let (app, dispatch) = (app.clone(), dispatch.clone());
        jobs.spawn(async move { run_job(&app, &dispatch, job, true).await });
    }
    let mut probed = 0;
    let fallback = dispatch.poll.saturating_mul(5);
    loop {
        let store_notified = app.store.dispatch_notified();
        tokio::pin!(store_notified);
        store_notified.as_mut().enable();
        let probes_notified = dispatch.hf_probes.notified();
        tokio::pin!(probes_notified);
        probes_notified.as_mut().enable();

        let completed = dispatch.hf_probes.1.load(Ordering::Acquire);
        if completed != probed {
            probed = completed;
            app.hosts_changed("*");
        }
        if searches.is_empty()
            && let Some(job) = blocking(|| crate::scratch::ablation_search::allocate(&app))?
        {
            let app = app.clone();
            searches.spawn(async move { crate::scratch::ablation_search::drive(app, job).await });
        }
        flush_samples(&app)?;
        for job in blocking(|| allocate(&app))? {
            let (app, dispatch) = (app.clone(), dispatch.clone());
            jobs.spawn(async move { run_job(&app, &dispatch, job, false).await });
        }
        tokio::select! {
            Some(completed) = jobs.join_next() => completed??,
            Some(completed) = searches.join_next() => completed??,
            () = store_notified => {},
            () = probes_notified => {},
            () = sleep(fallback) => {},
        }
    }
}

/// An error that is not store-fatal ends only the job that raised it.
async fn run_job(
    app: &Arc<App>,
    dispatch: &Dispatcher,
    job: Job,
    recovered: bool,
) -> Result<(), Error> {
    let done = match drive(app, dispatch, &job, recovered).await {
        Err(error) if !store_fatal(&*error) => update(
            app,
            &job,
            State::Failed,
            "The controller could not run this job",
            Some(error.to_string()),
            None,
        ),
        done => done,
    };
    if job.local_edit && done.is_ok() {
        app.read_store(|store| app.local_edit.forget_job(store, &job.id, false));
    }
    done
}

fn fail_queued(
    store: &mut Store,
    job: &mut Job,
    progress: &str,
    error: impl Into<String>,
) -> Result<(), Error> {
    job.state = State::Failed;
    job.progress = progress.into();
    job.error = Some(bounded(&error.into(), 4096));
    store.update(job, None)
}

fn resumed(hosts: &[Host]) -> Vec<Host> {
    let mut hosts = hosts.to_vec();
    for host in &mut hosts {
        host.scheduling_paused = false;
    }
    hosts
}

/// The source grants that a new local edit must find in its own config.
type Snapshot = (String, Vec<brewery_worker::source_grants::SourceGrant>);

fn allocate(app: &App) -> Result<Vec<Job>, Error> {
    let (mut launch, snapshots) = allocate_locked(app)?;
    // The config files need fsyncs, so write them without the store lock. The
    // job is already `running`, and nothing launches it before this returns.
    for (id, grants) in snapshots {
        let Some(index) = launch.iter().position(|job| job.id == id) else {
            continue;
        };
        let job = &launch[index];
        let written = app.local_edit.get(&job.host).is_some_and(|lane| {
            lane.snapshot(&job.host, &job.id, &grants, &app.local_edit.protected)
                .is_ok()
        });
        if !written {
            let job = launch.remove(index);
            update(
                app,
                &job,
                State::Failed,
                "Cannot pin model directory access for this job",
                None,
                None,
            )?;
        }
    }
    Ok(launch)
}

fn allocate_locked(app: &App) -> Result<(Vec<Job>, Vec<Snapshot>), Error> {
    let mut snapshots = Vec::new();
    let mut store = app.store.lock().expect("store lock");
    let hosts = app.effective_hosts()?;
    store.advance_conversions()?;
    let mut active = store.by_state(State::Running)?;
    active.retain(|job| job.kind != brewery_worker::ablation_search::JOB);
    let mut busy = std::collections::BTreeMap::<String, std::collections::BTreeSet<u64>>::new();
    for job in &active {
        busy.entry(job.host.clone())
            .or_default()
            .insert(job.host_slot.unwrap_or(0));
    }
    // Recovered work can have an unchanged alias but a disabled pool flag.
    // Treat it as exclusive until it finishes.
    if active.iter().any(|job| {
        !job.pool_slot
            || !hosts
                .iter()
                .any(|host| host.id == job.host && host.quantization_pool)
    }) {
        return Ok((Vec::new(), snapshots));
    }
    let mut launch = Vec::new();
    for mut job in store.by_state(State::Queued)? {
        if job.kind == brewery_worker::ablation_search::JOB {
            continue;
        }
        let envelope = match store.envelope(&job.id) {
            Ok(envelope) => envelope,
            Err(error) if !store_fatal(&*error) => {
                fail_queued(
                    &mut store,
                    &mut job,
                    "Stored job request is unreadable",
                    error.to_string(),
                )?;
                continue;
            }
            Err(error) => return Err(error),
        };
        let unpaused;
        let hosts = if store.is_conversion_stage(&job.id)? {
            unpaused = resumed(&hosts);
            &unpaused
        } else {
            &hosts
        };
        let eligible = candidates(&job, &envelope, hosts);
        let readiness_reason = if eligible.is_empty()
            && envelope
                .inputs
                .first()
                .is_some_and(|input| input.kind == "hf")
            && brewery_worker::runtime_eval::requested(
                &job.kind,
                &Value::Object(envelope.options.clone()),
            ) {
            hosts.iter().find_map(|host| {
                let capability = crate::domain::offline_route(&job, &envelope, host)?;
                Some((
                    host.pending_capabilities.contains(capability),
                    host.capability_reason(capability).text,
                ))
            })
        } else {
            None
        };
        if readiness_reason
            .as_ref()
            .is_some_and(|(pending, _)| *pending)
        {
            // Offline inference is a global task; preserve its place in the queue.
            break;
        }
        let usable = |id: &str| {
            hosts
                .iter()
                .any(|host| host.id == id && host.excluded_reason.is_none())
        };
        if eligible.is_empty() || !envelope.inputs.iter().all(|input| usable(&input.host)) {
            let progress = if readiness_reason.is_some() {
                "HF runtime is not ready"
            } else {
                "Worker configuration changed before dispatch"
            };
            let excluded = hosts.iter().find_map(|host| {
                (host.id == job.host || envelope.inputs.iter().any(|i| i.host == host.id))
                    .then(|| host.excluded_reason.clone())
                    .flatten()
            });
            let error = excluded
                .or(readiness_reason.map(|(_, reason)| reason))
                .unwrap_or_else(|| "No eligible destination or input host remains".into());
            fail_queued(&mut store, &mut job, progress, error)?;
            continue;
        }
        if worker_lanes::updating(app, &job) {
            // An update replaces the executables; the job waits for it.
            break;
        }
        let pool_slot = job.kind == "convert" && eligible.iter().all(|host| host.quantization_pool);
        // A global task is a barrier: never skip it to start work behind it.
        if !pool_slot && !busy.is_empty() {
            break;
        }
        let Some((host, slot)) = eligible.into_iter().find_map(|host| {
            if app.hf_tokens.mutating(&host.id) {
                return None;
            }
            let cap = if pool_slot {
                worker_lanes::concurrency(app, &host.id)
                    .unwrap_or_else(|| host.effective_resources().concurrency.unwrap_or(1))
            } else {
                1
            };
            let occupied = busy.get(&host.id);
            if occupied.is_some_and(|slots| slots.len() as u64 >= cap) {
                return None;
            }
            (0..cap)
                .find(|slot| occupied.is_none_or(|slots| !slots.contains(slot)))
                .map(|slot| (host, slot))
        }) else {
            // A global task is a barrier, also when a token change holds its
            // only worker.
            if !pool_slot {
                break;
            }
            // A pinned, busy pool worker need not block another idle worker.
            continue;
        };
        job.host = host.id.clone();
        let mut grants = None;
        if job.local_edit && !job.scratch_job {
            let access = match app.editor_grants(&job, &envelope) {
                Ok(access) => access,
                Err(error) if !store_fatal(&*error) => {
                    fail_queued(
                        &mut store,
                        &mut job,
                        "Local editor is unavailable",
                        error.to_string(),
                    )?;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let Some(access) = access.filter(|access| access.revision == job.directory_revision)
            else {
                job.state = State::Failed;
                job.progress = "Model directory access changed before dispatch".into();
                job.error =
                    Some("Review the current model directory access and submit a new job".into());
                store.update(&mut job, None)?;
                continue;
            };
            if access.revision.is_some() {
                if app.local_edit.get(&job.host).is_none() {
                    fail_queued(
                        &mut store,
                        &mut job,
                        "Local editor is unavailable",
                        "local editor unavailable",
                    )?;
                    continue;
                }
                grants = Some(access.grants);
            }
        }
        job.pool_slot = pool_slot;
        job.host_slot = pool_slot.then_some(slot);
        job.dispatch_resources = host.resources.for_job(&job.kind);
        if job.local_edit {
            // A memory or disk limit for this host's other work must not stop
            // the local editor. Its lane settings set those.
            job.dispatch_resources.min_free_ram_bytes = None;
            job.dispatch_resources.disk_reserve_bytes = None;
        }
        if !pool_slot {
            job.dispatch_resources.concurrency = None;
        }
        let settings = match worker_lanes::snapshot(app, &store, &job, &envelope) {
            Ok(settings) => settings,
            Err(error) if !store_fatal(&*error) => {
                job.error_code = Some("setting_unavailable".into());
                fail_queued(
                    &mut store,
                    &mut job,
                    "The worker settings cannot be applied",
                    error.to_string(),
                )?;
                continue;
            }
            Err(error) => return Err(error),
        };
        if let Some(settings) = &settings {
            // The lane setting is more specific than the host limit.
            let resources = &mut job.dispatch_resources;
            let overrides = &settings.overrides;
            if overrides.cpu_threads.is_some() {
                resources.cpu_threads = None;
            }
            if overrides.concurrency.is_some() {
                resources.concurrency = None;
            }
            if overrides.min_free_ram_bytes.is_some() {
                resources.min_free_ram_bytes = None;
            }
            if overrides.disk_reserve_bytes.is_some() {
                resources.disk_reserve_bytes = None;
            }
        }
        store.save_job_settings(&job.id, settings.as_ref())?;
        job.state = State::Running;
        job.progress = "Dispatching to worker".into();
        store.update(&mut job, None)?;
        busy.entry(job.host.clone()).or_default().insert(slot);
        if let Some(grants) = grants {
            snapshots.push((job.id.clone(), grants));
        }
        launch.push(job);
        if !pool_slot {
            break;
        }
    }
    Ok((launch, snapshots))
}

async fn drive(
    app: &Arc<App>,
    dispatch: &Dispatcher,
    job: &Job,
    recovered: bool,
) -> Result<(), Error> {
    let envelope = app.read_store(|store| store.envelope(&job.id))?;
    if job.kind == brewery_worker::weight_spectra::JOB {
        let result = if recovered {
            Err("Controller interrupted the spectral job; submit a new job".into())
        } else {
            crate::spectra::run(app, job, envelope).await
        };
        return app.with_store(|store| -> Result<(), Error> {
            let mut current = store.job(&job.id)?.ok_or("active job disappeared")?;
            let report = match result {
                _ if current.cancel_requested => {
                    current.state = State::Cancelled;
                    current.progress = "Spectral job cancelled".into();
                    None
                }
                Ok(result) => {
                    current.state = State::Succeeded;
                    current.progress = "Spectral analysis complete".into();
                    Some(result)
                }
                Err(error) => {
                    current.state = State::Failed;
                    current.progress = "Spectral analysis failed".into();
                    current.error = Some(bounded(&error.to_string(), 4096));
                    None
                }
            };
            current.has_result = report.is_some();
            store.update(&mut current, report)?;
            Ok(())
        });
    }
    let action = match job.kind.as_str() {
        "transfer" => "transfer",
        "transfer_preview" => "preview_transfer",
        "cache_cleanup" => "cleanup",
        _ => "start",
    };
    let settings = app.read_store(|store| store.job_settings(&job.id))?;
    let mut launch = !recovered;
    let mut established = false;
    let mut interrupt = false;
    let mut relaunches = 0;
    let mut unreadable = 0;
    let mut staged = None;
    let cadence = dispatch.poll.max(Duration::from_millis(250));
    let mut next_sample = Instant::now();
    // Each status call is a dispatcher process, and an SSH handshake for a
    // remote worker. Ask an established job less often.
    let slowest = dispatch
        .poll
        .saturating_mul(5)
        .min(dispatch.poll.max(Duration::from_secs(10)));
    let mut interval = dispatch.poll;
    loop {
        let current = app
            .read_store(|store| store.job(&job.id))?
            .ok_or("active job disappeared")?;
        if launch && !current.cancel_requested && !interrupt {
            let mut hosts = app.effective_hosts_for_allocated()?;
            if job.local_edit
                && let Some((host, lane)) = hosts
                    .iter_mut()
                    .find(|h| h.id == job.host)
                    .zip(dispatch.local_edit.get(&job.host))
            {
                lane.advertise(host);
            }
            if let Some(generation) = job.remote_editor
                && dispatch.remote_edit.config_for(generation).is_file()
                && let Some(host) = hosts.iter_mut().find(|h| h.id == job.host)
            {
                dispatch.remote_edit.advertise(host, generation);
                if let Some(admin) = &app.admin {
                    admin.describe_offline_editor(host, generation);
                }
                dispatch.describe_hf_probe(host, Some(generation));
            }
            if let Some(settings) = &settings
                && let Some(host) = hosts.iter_mut().find(|h| h.id == job.host)
            {
                worker_lanes::switch_formats(host, &settings.overrides);
            }
            if app.read_store(|store| store.is_conversion_stage(&job.id))? {
                hosts = resumed(&hosts);
            }
            let allowed = candidates(job, &envelope, &hosts)
                .iter()
                .any(|h| h.id == job.host)
                && envelope
                    .inputs
                    .iter()
                    .all(|m| hosts.iter().any(|h| h.id == m.host));
            if !allowed {
                interrupt = true;
            }
        }
        let cancelling = current.cancel_requested || interrupt;
        // Refuse before the work, not after it at the receipt check. Without
        // an answer the launch goes on, and the receipt check still applies.
        if launch
            && !cancelling
            && (settings.is_some()
                || needs_current_worker(job, &envelope)
                || rotates(job, &envelope)
                || matches!(
                    job.kind.as_str(),
                    brewery_worker::judge::JOB
                        | brewery_worker::neuron_score::JOB
                        | brewery_worker::weight_source::scratch::lora::JOB
                ))
        {
            let protocol = dispatch.worker_protocol(job).await;
            if settings.is_some() && protocol.is_some_and(|p| p < SETTINGS_PROTOCOL) {
                return update_coded(
                    app,
                    job,
                    "The worker is too old for this job",
                    Some(format!(
                        "worker_update_required: the saved settings or weight preparation need a newer worker. {}",
                        update_worker(job)
                    )),
                    Some("setting_unavailable"),
                );
            }
            if job.kind == brewery_worker::weight_source::scratch::lora::JOB
                && protocol.is_some_and(|p| p < LORA_EXPORT_PROTOCOL)
            {
                return update(
                    app,
                    job,
                    State::Failed,
                    "The worker is too old for this job",
                    Some(format!(
                        "worker_update_required: LoRA export needs a newer worker. {}",
                        update_worker(job)
                    )),
                    None,
                );
            }
            if job.kind == brewery_worker::neuron_score::JOB
                && protocol.is_some_and(|p| p < SCORE_PROTOCOL)
            {
                return update(
                    app,
                    job,
                    State::Failed,
                    "The worker is too old for this job",
                    Some(format!(
                        "worker_update_required: score_neurons needs a newer worker. {}",
                        update_worker(job)
                    )),
                    None,
                );
            }
            let needs_device = job.kind == brewery_worker::judge::JOB
                || settings
                    .as_ref()
                    .is_some_and(|s| s.overrides.answer_device.is_some());
            if needs_device && protocol.is_some_and(|p| p < DEVICE_PROTOCOL) {
                return update(
                    app,
                    job,
                    State::Failed,
                    "The worker is too old for this job",
                    Some(format!(
                        "worker_update_required: judged answer checks need a newer worker. {}",
                        update_worker(job)
                    )),
                    None,
                );
            }
            let needs_answers = job.kind == brewery_worker::judge::JOB
                || settings.as_ref().is_some_and(|s| {
                    s.overrides.answer_cache_bytes.is_some()
                        || s.overrides.answer_cache_days.is_some()
                });
            if needs_answers && protocol.is_some_and(|p| p < ANSWERS_PROTOCOL) {
                return update(
                    app,
                    job,
                    State::Failed,
                    "The worker is too old for this job",
                    Some(format!(
                        "worker_update_required: judged answer checks need a newer worker. {}",
                        update_worker(job)
                    )),
                    None,
                );
            }
            if job.kind == brewery_worker::judge::JOB
                && envelope.options.contains_key("stock")
                && protocol.is_some_and(|p| p < CAMPAIGN_PROTOCOL)
            {
                return update(
                    app,
                    job,
                    State::Failed,
                    "The worker is too old for this job",
                    Some(format!(
                        "worker_update_required: a rotation search needs a newer worker. {}",
                        update_worker(job)
                    )),
                    None,
                );
            }
            if rotates(job, &envelope) && protocol.is_some_and(|p| p < ROTATION_PROTOCOL) {
                return update(
                    app,
                    job,
                    State::Failed,
                    "The worker is too old for this job",
                    Some(format!(
                        "worker_update_required: rotate_neurons needs a newer worker. {}",
                        update_worker(job)
                    )),
                    None,
                );
            }
            if needs_current_worker(job, &envelope) && protocol.is_some_and(|p| p < MIN_PROTOCOL) {
                return update(
                    app,
                    job,
                    State::Failed,
                    "The worker is too old for this job",
                    Some(update_worker(job)),
                    None,
                );
            }
        }
        let (op, reply) = if cancelling {
            ("cancel", dispatch.call("cancel", job, None, None).await)
        } else if launch {
            // Transfer staging can be long. Cancel intent is durable and the
            // worker's tombstone prevents a racing or abandoned launch. Both
            // dispatcher futures are scoped to this select and kill on drop.
            tokio::select! {
                reply = dispatch.call(action, job, Some(&envelope), settings.as_ref()) => (action, reply),
                result = wait_for_cancel(app, &job.id, dispatch.poll) => {
                    result?;
                    launch = false;
                    continue;
                },
                stalled = sample_launch_progress(app, dispatch, job), if action != "cleanup" => {
                    stalled?;
                    let limit = dispatch.launch_timeout.as_secs();
                    (action, Err(format!("{action} made no progress for {limit} s").into()))
                },
            }
        } else {
            ("status", dispatch.call("status", job, None, None).await)
        };
        let launching = launch && op == action;
        launch = false;
        let previous = std::mem::replace(&mut interval, dispatch.poll);
        match reply {
            Err(err) => {
                if launching && let Some(refusal) = err.downcast_ref::<LaunchError>() {
                    let progress = if refusal.sent {
                        "The worker refused this job"
                    } else {
                        "The job could not be sent to the worker"
                    };
                    let code = error_code(None, Some(&refusal.text)).or_else(|| {
                        (settings.is_some() && refusal.sent).then_some("setting_unavailable")
                    });
                    let _ = dispatch.call("cancel", job, None, None).await;
                    return update_coded(app, job, progress, Some(refusal.text.clone()), code);
                }
                // A reply that does not decode will not decode next time.
                if err.is::<serde_json::Error>() {
                    unreadable += 1;
                    if unreadable > MAX_RELAUNCHES {
                        let error = format!("{} Last error: {err}", update_worker(job));
                        return abandon(
                            app,
                            dispatch,
                            job,
                            "The controller cannot read the worker reply",
                            error,
                        )
                        .await;
                    }
                }
                update(
                    app,
                    job,
                    State::Running,
                    "Worker unavailable; keeping the compute slot",
                    Some(err.to_string()),
                    None,
                )?;
            }
            Ok(reply) => {
                unreadable = 0;
                if let Some(receipt) = &reply.settings
                    && let Some(build) = receipt["effective"]["worker_build"].as_str()
                {
                    worker_lanes::observed_build(app, job, build);
                }
                use WorkerState::*;
                match reply.state {
                    Succeeded => {
                        if brewery_worker::strata::job(&job.kind)
                            && !reply.result.as_ref().is_some_and(|result| {
                                brewery_worker::strata::valid_receipt(
                                    &job.kind,
                                    &job.host,
                                    envelope
                                        .options
                                        .get("expected_sha256")
                                        .and_then(Value::as_str),
                                    result,
                                )
                            })
                        {
                            update(
                                app,
                                job,
                                State::Failed,
                                "Invalid STRATA receipt",
                                Some("The worker did not return the expected STRATA structural receipt".into()),
                                None,
                            )?;
                            return Ok(());
                        }
                        if interrupt
                            && !current.cancel_requested
                            && matches!(
                                job.kind.as_str(),
                                "hf_download"
                                    | brewery_worker::hf_download::REGISTER
                                    | brewery_worker::qsa::JOB
                            )
                        {
                            update(
                                app,
                                job,
                                State::Failed,
                                if job.kind != brewery_worker::qsa::JOB {
                                    "Interrupted Hugging Face job was not registered"
                                } else {
                                    "Interrupted QSA indexer was not registered"
                                },
                                Some("The controller interrupted this job; not restarted automatically".into()),
                                None,
                            )?;
                            return Ok(());
                        }
                        if job.kind == PREPARE
                            && let Err(error) = worker_lanes::store_record(
                                app,
                                job,
                                &envelope,
                                reply.result.as_ref(),
                            )
                        {
                            if store_fatal(&*error) {
                                return Err(error);
                            }
                            update(
                                app,
                                job,
                                State::Failed,
                                "The weight preparation was not recorded",
                                Some(error.to_string()),
                                None,
                            )?;
                            return Ok(());
                        }
                        let result = reply.result.map(Value::Object);
                        // Large file work must not run under the store lock.
                        let prepared = match &result {
                            Some(result)
                                if !current.cancel_requested
                                    && crate::scratch::needs_prepare(job) =>
                            {
                                crate::scratch::prepare(app, job, result.clone()).await
                            }
                            _ => None,
                        };
                        update_prepared(
                            app,
                            job,
                            State::Succeeded,
                            &reply.progress,
                            None,
                            result,
                            prepared,
                            None,
                        )?;
                        return Ok(());
                    }
                    Failed | Cancelled => {
                        let was_interrupted = interrupt && !current.cancel_requested;
                        let state = if matches!(reply.state, Cancelled) && !was_interrupted {
                            State::Cancelled
                        } else {
                            State::Failed
                        };
                        // A recorded failure explains itself, also for a
                        // job that never ran.
                        let error = if was_interrupted && matches!(reply.state, Cancelled) {
                            Some(NEVER_RAN.into())
                        } else {
                            reply.error
                        };
                        let code = (state == State::Failed)
                            .then(|| error_code(reply.error_code.as_deref(), error.as_deref()))
                            .flatten();
                        if matches!(code, Some("weight_source_changed" | "weight_proof_invalid"))
                            && let Some(proof) = settings.as_ref().and_then(|s| s.proof.as_ref())
                        {
                            worker_lanes::source_changed(app, job, &envelope, proof)?;
                        }
                        // Running/failed/cancelled replies cannot publish partials.
                        update_prepared(app, job, state, &reply.progress, error, None, None, code)?;
                        return Ok(());
                    }
                    Running => {
                        if established && !cancelling {
                            interval = previous.saturating_mul(2).min(slowest);
                        }
                        established = true;
                        if !cancelling && Instant::now() >= next_sample {
                            record_sample(app, job, Some(&reply.progress), reply.progress_detail);
                            next_sample = Instant::now() + cadence;
                        }
                    }
                    Queued | Missing => {
                        if cancelling {
                            update(
                                app,
                                job,
                                State::Running,
                                "Waiting for cancellation confirmation",
                                None,
                                None,
                            )?;
                        } else if matches!(reply.state, Missing) && (established || recovered)
                            || matches!(reply.state, Queued) && recovered && !established
                        {
                            // Missing is not evidence that a previous dispatcher
                            // request cannot arrive later. Require a tombstone.
                            interrupt = true;
                            update(
                                app,
                                job,
                                State::Running,
                                "Interrupted; securing a worker cancellation before releasing the slot",
                                None,
                                None,
                            )?;
                        } else {
                            // Live reconnect only. Status=queued means resumable
                            // staging until the worker has reported running.
                            launch = op == "status" && !established;
                            if launch {
                                let position = reply
                                    .progress_detail
                                    .as_deref()
                                    .and_then(ProgressDetail::from_worker)
                                    .map(|detail| detail.position());
                                if position > staged {
                                    staged = position;
                                    relaunches = 0;
                                }
                                relaunches += 1;
                                // An older worker also answers `queued` while the job
                                // waits for a conversion slot, so its count proves nothing.
                                if relaunches > MAX_RELAUNCHES
                                    && dispatch.worker_protocol(job).await == Some(0)
                                {
                                    relaunches = 0;
                                }
                                if relaunches > MAX_RELAUNCHES {
                                    return abandon(
                                        app,
                                        dispatch,
                                        job,
                                        "The worker did not start this job",
                                        format!(
                                            "No running state after {MAX_RELAUNCHES} launches. Last worker progress: {}",
                                            reply.progress
                                        ),
                                    )
                                    .await;
                                }
                            }
                            if Instant::now() >= next_sample {
                                let detail = if matches!(reply.state, Queued) {
                                    reply.progress_detail
                                } else {
                                    None
                                };
                                record_sample(app, job, Some(&reply.progress), detail);
                                next_sample = Instant::now() + cadence;
                            }
                        }
                    }
                }
            }
        }
        if interval > dispatch.poll {
            // A cancel request must not wait out the backoff.
            tokio::select! {
                () = sleep(interval) => {},
                result = wait_for_cancel(app, &job.id, dispatch.poll) => result?,
            }
        } else {
            sleep(dispatch.poll).await;
        }
    }
}

/// True for an indexed edit that applies a rotation list.
/// The address of a short request to the worker of a host or to its editor.
fn cache_job(host: &str, editor: Option<uuid::Uuid>, id: &str) -> Job {
    let (mut job, _) = crate::domain::NewJob {
        kind: brewery_worker::judge::JOB.into(),
        host: None,
        input_ids: Vec::new(),
        options: Default::default(),
        prompt_id: None,
        prompt: None,
    }
    .records(host.into(), Vec::new(), None, crate::gguf::Format::Gguf);
    job.id = id.into();
    job.local_edit = editor.is_none();
    job.remote_editor = editor;
    job
}

fn rotates(job: &Job, envelope: &Envelope) -> bool {
    job.kind == brewery_worker::weight_source::scratch::indexed::JOB
        && envelope
            .options
            .get("request")
            .is_some_and(|request| !request["rotation"].is_null())
}

/// True for a job whose reply from an older worker this controller rejects.
fn needs_current_worker(job: &Job, envelope: &Envelope) -> bool {
    match job.kind.as_str() {
        // Only a SafeTensors apply named its proposal before protocol 2.
        "weight_apply" => envelope
            .inputs
            .first()
            .is_some_and(|input| matches!(input.kind.as_str(), "gguf" | "hgn")),
        // The behavior report names its script and interpreter.
        crate::scratch::jobs::CHECK => true,
        // Each STRATA conversion stage names the writer script.
        "inspect" | "convert" | "verify" => job.format == crate::gguf::Format::Strata,
        // Older workers correlate fewer than four patched sites.
        brewery_worker::circuit::JOB => {
            brewery_worker::circuit::Request::parse(&Value::Object(envelope.options.clone()))
                .is_ok_and(|request| (2..4).contains(&(request.top_k + request.sample_lower)))
        }
        _ => false,
    }
}

fn update_worker(job: &Job) -> String {
    if job.remote_editor.is_some() {
        "Update the weight editor on this host in Settings > Infrastructure.".into()
    } else {
        "Update the worker on this host. An installed SSH worker can be updated in Settings > Infrastructure.".into()
    }
}

/// Fail a job that will not start. The cancel is best effort: it leaves a
/// worker tombstone so that a delayed request cannot start the job later.
async fn abandon(
    app: &App,
    dispatch: &Dispatcher,
    job: &Job,
    progress: &str,
    error: String,
) -> Result<(), Error> {
    let _ = dispatch.call("cancel", job, None, None).await;
    update(app, job, State::Failed, progress, Some(error), None)
}

/// Sample a launch in progress. Returns when the worker showed no advance for
/// the launch limit.
async fn sample_launch_progress(app: &App, dispatch: &Dispatcher, job: &Job) -> Result<(), Error> {
    let cadence = dispatch
        .poll
        .saturating_mul(5)
        .max(Duration::from_millis(250));
    let mut advanced = Instant::now();
    let mut seen = None;
    loop {
        let idle = dispatch.launch_timeout.saturating_sub(advanced.elapsed());
        if idle.is_zero() {
            return Ok(());
        }
        // At most one sample in flight per job. Slow RPCs don't produce bursts.
        sleep(cadence.min(idle)).await;
        // A sample cannot publish results, release a slot, or trigger a
        // retry. Missing, terminal, and offline replies only clear stale detail.
        match dispatch.call("status", job, None, None).await {
            Ok(reply) if matches!(reply.state, WorkerState::Queued | WorkerState::Running) => {
                let position = reply
                    .progress_detail
                    .as_deref()
                    .and_then(ProgressDetail::from_worker)
                    .map(|detail| detail.position());
                let now = (reply.progress.clone(), position);
                if seen.replace(now.clone()) != Some(now) {
                    advanced = Instant::now();
                }
                record_sample(app, job, Some(&reply.progress), reply.progress_detail);
            }
            _ => record_sample(app, job, None, None),
        }
    }
}

fn record_sample(app: &App, job: &Job, progress: Option<&str>, raw: Option<Box<RawValue>>) {
    let detail = raw.as_deref().and_then(ProgressDetail::from_worker);
    let progress = progress.map(|text| bounded(text, 2048));
    let mut samples = app.samples.lock().expect("sample lock");
    let pending = samples.entry(job.id.clone()).or_default();
    // A sample without text only replaces the detail.
    pending.0 = progress.or(pending.0.take());
    pending.1 = detail;
    drop(samples);
    app.store.notify_dispatch();
}

fn flush_samples(app: &App) -> Result<(), Error> {
    if app.samples.lock().expect("sample lock").is_empty() {
        return Ok(());
    }
    // Drain under the store lock: an update of a job under the same lock then
    // cannot be overwritten by an older sample.
    app.with_store(|store| {
        let samples = std::mem::take(&mut *app.samples.lock().expect("sample lock"));
        store.sample_all(samples)
    })
}

async fn wait_for_cancel(app: &App, id: &str, poll: Duration) -> Result<(), Error> {
    loop {
        let notified = app.store.dispatch_notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if app
            .read_store(|store| store.job(id))?
            .is_some_and(|job| job.cancel_requested)
        {
            return Ok(());
        }
        tokio::select! {
            () = notified => {},
            () = sleep(poll) => {},
        }
    }
}

fn update(
    app: &App,
    job: &Job,
    state: State,
    progress: &str,
    error: Option<String>,
    result: Option<Value>,
) -> Result<(), Error> {
    update_prepared(app, job, state, progress, error, result, None, None)
}

fn update_coded(
    app: &App,
    job: &Job,
    progress: &str,
    error: Option<String>,
    code: Option<&str>,
) -> Result<(), Error> {
    update_prepared(app, job, State::Failed, progress, error, None, None, code)
}

fn update_prepared(
    app: &App,
    job: &Job,
    state: State,
    progress: &str,
    error: Option<String>,
    result: Option<Value>,
    prepared: Option<crate::scratch::Prepared>,
    code: Option<&str>,
) -> Result<(), Error> {
    app.with_store(|store| {
        // This update is newer than a sample that still waits.
        app.samples.lock().expect("sample lock").remove(&job.id);
        let mut current = store.job(&job.id)?.ok_or("active job disappeared")?;
        let progress = if state == State::Running && current.cancel_requested {
            "Cancellation requested; waiting for the worker"
        } else {
            progress
        };
        let progress = bounded(progress, 2048);
        let error = error.map(|s| bounded(&s, 4096));
        if current.state != state
            || current.progress != progress
            || current.error != error
            || current.progress_detail.is_some()
        {
            current.state = state;
            current.progress = progress;
            current.error = error;
            current.error_code = code.map(str::to_owned);
            current.progress_detail = None;
            current.has_result = result.is_some();
            store.update_prepared(&mut current, result, prepared)?;
        }
        Ok(())
    })
}

fn bounded(s: &str, max: usize) -> String {
    s[..s.floor_char_boundary(max)].to_owned()
}

/// Preserve structured JSON `{"error": "..."}` text from an independent local
/// or backend executor only when it cannot leak host paths, tokens, or control
/// characters. Raw stderr is never surfaced.
fn sanitized_executor_error(stdout: &[u8]) -> Option<String> {
    let text = serde_json::from_slice::<Value>(stdout)
        .ok()
        .and_then(|value| {
            value
                .get("error")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })?;
    let text = text.trim();
    if text.is_empty()
        || text.chars().any(char::is_control)
        || text.contains('/')
        || text.contains('\\')
        || text.contains("hf_")
    {
        return None;
    }
    Some(bounded(text, 512))
}

#[cfg(test)]
mod child_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;

    fn dispatcher(dir: &std::path::Path, script: &str) -> (Dispatcher, Job) {
        let command = dir.join("dispatch");
        std::fs::write(&command, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&command, std::fs::Permissions::from_mode(0o700)).unwrap();
        let dispatcher = Dispatcher {
            command,
            backend: None,
            local_edit: Default::default(),
            ssh_hosts: Arc::new(crate::infra_hosts::Registry::open(dir, None).unwrap()),
            remote_edit: Arc::new(crate::remote_edit::Installer::open(dir).unwrap()),
            launch_timeout: Duration::from_secs(1),
            poll: Duration::from_millis(25),
            hf_probe_timeout: Duration::from_secs(1),
            hf_probes: Default::default(),
        };
        let job = serde_json::from_value(serde_json::json!({
            "id":"j", "kind":"inspect", "host":"a", "state":"running", "progress":"",
            "input_ids":[], "options":{}, "cancel_requested":false, "has_result":false,
            "created_at":0, "updated_at":0,
        }))
        .unwrap();
        (dispatcher, job)
    }

    #[tokio::test]
    async fn a_dispatcher_timeout_kills_its_whole_process_group() {
        let dir = tempfile::tempdir().unwrap();
        let pid = dir.path().join("pid");
        let (dispatch, job) = dispatcher(
            dir.path(),
            &format!(
                "sleep 30 >/dev/null 2>&1 &\necho $! > {}\nwait",
                pid.display()
            ),
        );
        let reply: Result<Value, _> = dispatch
            .invoke("status", &job, None, None, Duration::from_millis(500), 1024)
            .await;
        assert!(reply.unwrap_err().to_string().contains("timed out"));
        let pid: u32 = std::fs::read_to_string(pid)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        // The orphan is a zombie until its new parent reaps it.
        let alive = || {
            std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .is_ok_and(|stat| !stat.contains(") Z "))
        };
        for _ in 0..100 {
            if !alive() {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        assert!(!alive(), "the dispatcher's child survived");
    }

    #[tokio::test]
    async fn much_dispatcher_stderr_is_truncated_and_does_not_end_the_call() {
        let dir = tempfile::tempdir().unwrap();
        let (dispatch, job) = dispatcher(
            dir.path(),
            "head -c 3000000 /dev/zero >&2\necho '{\"ok\":true}'",
        );
        let reply: Value = dispatch
            .invoke("status", &job, None, None, Duration::from_secs(20), 1024)
            .await
            .unwrap();
        assert_eq!(reply["ok"], true);
    }

    #[tokio::test]
    async fn stderr_keeps_its_last_bytes() {
        let tail = read_tail(&b"0123456789"[..], 4).await.unwrap();
        assert_eq!(tail, b"6789");
    }

    #[tokio::test]
    async fn missing_indexed_scratch_pin_returns_error_instead_of_panicking() {
        let dir = tempfile::tempdir().unwrap();
        let (dispatch, mut job) = dispatcher(dir.path(), "exit 1");
        job.remote_editor = Some(uuid::Uuid::nil());
        job.format = crate::gguf::Format::Gguf;
        job.kind = "inspect".into();
        let mut envelope: Envelope = serde_json::from_value(serde_json::json!({
            "kind": "inspect",
            "inputs": [{
                "id": "m1", "name": "m1", "host": "a", "path": "/models/source", "kind": "hf"
            }],
            "options": {}
        }))
        .unwrap();
        envelope
            .scratch_pins
            .insert("/models/other".into(), "a".repeat(64));
        let err = dispatch
            .call("start", &job, Some(&envelope), None)
            .await
            .err()
            .expect("missing pin should fail cleanly");
        assert!(err.to_string().contains("missing its source pin"), "{err}");
    }

    #[test]
    fn sanitized_executor_error_filters_paths_tokens_and_controls() {
        assert_eq!(
            sanitized_executor_error(br#"{"error":"setting_unavailable: unsupported"}"#).as_deref(),
            Some("setting_unavailable: unsupported")
        );
        for unsafe_payload in [
            &b"raw stderr line"[..],
            br#"{"error":""}"#,
            br#"{"error":"cannot open /var/lib/private/token"}"#,
            br#"{"error":"bad token hf_secretvalue123"}"#,
            br#"{"error":"line1\nline2"}"#,
        ] {
            assert_eq!(sanitized_executor_error(unsafe_payload), None);
        }
    }
}
