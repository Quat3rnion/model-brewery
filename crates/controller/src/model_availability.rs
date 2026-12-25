use crate::{
    backend_hf,
    dispatch::Dispatcher,
    domain::{Host, Model},
    infra_hosts, local_edit, remote_edit,
    suggestions::read_only_dispatch,
};
use brewery_worker::{PathState, StatRequest};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::{process::Command, sync::Semaphore, time::timeout};

const CACHE_TTL: Duration = Duration::from_secs(30);
const IN_FLIGHT: usize = 4;
const WORKER_START_INTERVAL: Duration = Duration::from_millis(250);
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

pub struct ModelAvailability {
    dispatch: PathBuf,
    backend: Option<(PathBuf, PathBuf, Option<PathBuf>)>,
    ssh: Arc<infra_hosts::Registry>,
    local_edit: Arc<local_edit::Lanes>,
    remote_edit: Arc<remote_edit::Installer>,
    cache: Mutex<Cache>,
    permits: Arc<Semaphore>,
    config_permits: Arc<Semaphore>,
}

#[derive(Default)]
struct Cache {
    paths: HashMap<Probe, Entry>,
    workers: HashMap<String, WorkerProbe>,
}

struct WorkerProbe {
    started: Instant,
    in_flight: bool,
    config_gate: Arc<Semaphore>,
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct Probe {
    executor: Executor,
    // Static lanes are fixed for this controller instance; managed SSH
    // workers have an installation binding. Remote editor IDs are generations.
    generation: Option<String>,
    host: String,
    path: String,
}

enum Entry {
    Waiting(Instant),
    /// A probe is running. The last result stays visible until it returns.
    Pending(Option<(Instant, Check)>),
    Checked(Instant, Check),
}

#[derive(Clone, Copy)]
enum Check {
    State(PathState),
    Unsupported,
    Unknown,
    EditorUnverified,
}

impl Check {
    fn apply_last(self, at: Instant, now: Instant, model: &mut Model) {
        self.apply(model);
        let age = now.saturating_duration_since(at);
        if age >= CACHE_TTL {
            let reason = model.reason.take().map_or_else(String::new, |r| r + " ");
            model.reason = Some(format!("{reason}Last checked {} s ago.", age.as_secs()));
        }
    }

    fn apply(self, model: &mut Model) {
        let (available, reason) = match self {
            Self::State(PathState::File { bytes }) => {
                // Do not pair a receipt hash with a size from a different file revision.
                if model.sha256.is_none() {
                    model.bytes = Some(bytes);
                }
                (Some(true), None)
            }
            Self::State(PathState::Directory) => (Some(true), None),
            Self::State(PathState::Missing) => (
                Some(false),
                Some("The model path does not exist on the worker."),
            ),
            Self::State(PathState::OutsideRoots) => (
                Some(false),
                Some("The worker does not allow access to this path."),
            ),
            Self::Unsupported => (
                None,
                Some("Worker does not report file state. Update the worker."),
            ),
            Self::Unknown => (
                None,
                Some("The controller could not check this path on the worker."),
            ),
            Self::EditorUnverified => (
                None,
                Some(
                    "The standard worker could not find or access this path. Editor access is not checked.",
                ),
            ),
        };
        model.available = available;
        model.reason = reason.map(str::to_owned);
    }
}

// Dispatch uses a separate config for these executors. A successful model
// publication may not be visible in the owning host's default worker state.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Executor {
    Default { editor: Option<Editor> },
    Backend { editor: bool },
    LocalEdit,
    RemoteEdit(uuid::Uuid),
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Editor {
    Local,
    Remote(uuid::Uuid),
}

/// What chooses the executor, from the job that made a model.
pub(crate) struct Producer {
    pub local_edit: bool,
    pub remote_editor: Option<uuid::Uuid>,
    pub weight_apply: bool,
}

impl Executor {
    fn for_model(host: &Host, model: &Model, producer: Option<&Producer>) -> Self {
        if model.host == backend_hf::ID {
            return Self::Backend {
                editor: model.kind == "weight-calibration"
                    || producer.is_some_and(|job| job.weight_apply),
            };
        }
        if let Some(job) = producer {
            if job.local_edit {
                return Self::LocalEdit;
            }
            if let Some(editor) = job.remote_editor {
                return Self::RemoteEdit(editor);
            }
        }
        let weight_input = matches!(
            model.kind.as_str(),
            "gguf" | "hf" | "safetensors" | "hgn" | "weight-calibration"
        );
        let editor = if !weight_input {
            None
        } else if host.local_edit {
            Some(Editor::Local)
        } else {
            host.remote_editor.map(Editor::Remote)
        };
        Self::Default { editor }
    }
}

impl ModelAvailability {
    pub fn new(dispatcher: &Dispatcher) -> Self {
        Self {
            dispatch: dispatcher.command.clone(),
            backend: dispatcher.backend.as_ref().map(|lane| {
                (
                    lane.dispatch.clone(),
                    lane.dispatch_config.clone(),
                    lane.edit_config.clone(),
                )
            }),
            ssh: dispatcher.ssh_hosts.clone(),
            local_edit: dispatcher.local_edit.clone(),
            remote_edit: dispatcher.remote_edit.clone(),
            cache: Mutex::new(Cache::default()),
            permits: Arc::new(Semaphore::new(IN_FLIGHT)),
            config_permits: Arc::new(Semaphore::new(IN_FLIGHT)),
        }
    }

    /// Check the paths of a host again, after its worker changed.
    pub(crate) fn invalidate(&self, host: &str) {
        self.cache
            .lock()
            .expect("model state cache")
            .paths
            .retain(|probe, entry| probe.host != host || matches!(entry, Entry::Pending(_)));
    }

    pub fn refresh(
        self: &Arc<Self>,
        hosts: &[Host],
        producers: &HashMap<String, Producer>,
        models: &mut [Model],
    ) {
        let hosts: HashMap<_, _> = hosts.iter().map(|host| (host.id.as_str(), host)).collect();
        let now = Instant::now();
        let mut cache = self.cache.lock().expect("model state cache");
        let mut registered = HashSet::new();
        let mut due = HashMap::<_, (Instant, Probe)>::new();
        for model in models {
            let Some(host) = hosts.get(model.host.as_str()) else {
                model.available = Some(false);
                model.reason = Some("The owning worker is not configured or is disabled.".into());
                continue;
            };
            let producer = model.job_id.as_deref().and_then(|id| producers.get(id));
            let probe = Probe {
                executor: Executor::for_model(host, model, producer),
                generation: host.provision_binding.clone(),
                host: model.host.clone(),
                // The final slash or dot requires a directory on the worker.
                // PathBuf equality would merge those paths with regular files.
                path: if model.path.ends_with('/') || model.path.ends_with("/.") {
                    model.path.clone()
                } else {
                    Path::new(&model.path)
                        .components()
                        .collect::<PathBuf>()
                        .into_os_string()
                        .into_string()
                        .expect("model paths are UTF-8")
                },
            };
            registered.insert(probe.clone());
            let due_at = match *cache
                .paths
                .entry(probe.clone())
                .or_insert(Entry::Waiting(now))
            {
                Entry::Pending(last) => {
                    if let Some((at, check)) = last {
                        check.apply_last(at, now, model);
                    }
                    continue;
                }
                Entry::Checked(at, check) => {
                    check.apply_last(at, now, model);
                    if now.saturating_duration_since(at) < CACHE_TTL {
                        continue;
                    }
                    at + CACHE_TTL
                }
                Entry::Waiting(at) => at,
            };
            if cache.workers.get(&host.id).is_some_and(|worker| {
                worker.in_flight
                    || now.saturating_duration_since(worker.started) < WORKER_START_INTERVAL
            }) {
                continue;
            }
            let next = due
                .entry(host.id.as_str())
                .or_insert_with(|| (due_at, probe.clone()));
            if due_at < next.0 {
                *next = (due_at, probe);
            }
        }
        cache.paths.retain(|probe, entry| {
            matches!(entry, Entry::Pending(_)) || registered.contains(probe)
        });
        cache.workers.retain(|host, worker| {
            worker.in_flight
                || worker.config_gate.available_permits() == 0
                || hosts.contains_key(host.as_str())
        });
        // Give each worker one slot at a time, rotating by least recent start.
        // Within a worker, a path already due stays ahead of later registrations.
        let mut due: Vec<_> = due.into_iter().collect();
        due.sort_by_key(|(host, _)| (cache.workers.get(*host).map(|worker| worker.started), *host));
        for (_, (_, probe)) in due {
            let Ok(permit) = self.permits.clone().try_acquire_owned() else {
                break;
            };
            let worker = cache
                .workers
                .entry(probe.host.clone())
                .or_insert_with(|| WorkerProbe {
                    started: now,
                    in_flight: true,
                    config_gate: Arc::new(Semaphore::new(1)),
                });
            worker.started = now;
            worker.in_flight = true;
            let config_gate = worker.config_gate.clone();
            let last = match cache.paths.get(&probe) {
                Some(Entry::Checked(at, check)) => Some((*at, *check)),
                _ => None,
            };
            cache.paths.insert(probe.clone(), Entry::Pending(last));
            let this = self.clone();
            tokio::spawn(async move {
                let _permit = permit;
                let check = timeout(PROBE_TIMEOUT, this.check(&probe, config_gate))
                    .await
                    .unwrap_or(Check::Unknown);
                let mut cache = this.cache.lock().expect("model state cache");
                cache
                    .workers
                    .get_mut(&probe.host)
                    .expect("pending worker probe")
                    .in_flight = false;
                cache
                    .paths
                    .insert(probe, Entry::Checked(Instant::now(), check));
            });
        }
    }

    async fn command(&self, probe: &Probe, config_gate: Arc<Semaphore>) -> Option<Command> {
        let host = &probe.host;
        let mut command = Command::new(&self.dispatch);
        let config = match probe.executor {
            Executor::Default { .. } if probe.generation.is_some() => {
                // A timeout cannot cancel a running filesystem syscall. Keep
                // both permits in the blocking task. One worker with a stuck
                // config check must not use all slots on subsequent probes.
                let worker_permit = config_gate.try_acquire_owned().ok()?;
                let permit = self.config_permits.clone().try_acquire_owned().ok()?;
                let ssh = self.ssh.clone();
                let host = host.clone();
                tokio::task::spawn_blocking(move || {
                    let _permits = (permit, worker_permit);
                    ssh.config_for(&[&host])
                })
                .await
                .ok()?
                .ok()?
            }
            Executor::Default { .. } => None,
            Executor::Backend { editor } => {
                let (dispatch, primary, edit) = self.backend.as_ref()?;
                command = Command::new(dispatch);
                command.env_clear();
                Some(if editor { edit.as_ref()? } else { primary }.clone())
            }
            Executor::LocalEdit => {
                let lane = self.local_edit.get(host)?;
                command = Command::new(&self.local_edit.dispatch);
                command.env_clear().env("PATH", "/usr/bin:/bin");
                Some(lane.config.clone())
            }
            Executor::RemoteEdit(id) => Some(self.remote_edit.config_for(id)),
        };
        if let Some(config) = config {
            command.env("BREWERY_DISPATCH_CONFIG", config);
        }
        Some(command)
    }

    async fn check(&self, probe: &Probe, config_gate: Arc<Semaphore>) -> Check {
        let Some(mut command) = self.command(probe, config_gate).await else {
            return Check::Unknown;
        };
        let Ok(body) = serde_json::to_vec(&StatRequest {
            path: probe.path.clone(),
        }) else {
            return Check::Unknown;
        };
        command.args(["stat", &probe.host]);
        let Ok((output, status)) = read_only_dispatch(command, body).await else {
            return Check::Unknown;
        };
        if status.success() {
            return match serde_json::from_slice(&output) {
                Ok(PathState::Missing | PathState::OutsideRoots)
                    if matches!(probe.executor, Executor::Default { editor: Some(_) }) =>
                {
                    // Read-only Stat on the ordinary lane cannot attest
                    // approval on a remote editor or under a per-job local grant.
                    Check::EditorUnverified
                }
                Ok(state) => Check::State(state),
                Err(_) => Check::Unknown,
            };
        }
        #[derive(serde::Deserialize)]
        struct ErrorReply {
            error: String,
        }
        let unsupported = serde_json::from_slice::<ErrorReply>(&output).is_ok_and(|reply| {
            reply.error.contains("unknown variant `stat`, expected")
                || reply.error == "usage: brewery-dispatch ACTION HOST JOB_ID | brewery-dispatch suggest-paths HOST"
        });
        if unsupported {
            Check::Unsupported
        } else {
            Check::Unknown
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_old_result_stays_visible_with_its_age() {
        let mut model: Model = serde_json::from_value(serde_json::json!({
            "id":"m","name":"m","host":"a","path":"/m.gguf","kind":"gguf"
        }))
        .unwrap();
        let now = Instant::now() + CACHE_TTL * 3;
        Check::State(PathState::Missing).apply_last(now - CACHE_TTL * 2, now, &mut model);
        assert_eq!(model.available, Some(false));
        assert!(
            model
                .reason
                .as_deref()
                .unwrap()
                .contains("Last checked 60 s ago")
        );
        Check::State(PathState::Missing).apply_last(now, now, &mut model);
        assert!(!model.reason.as_deref().unwrap().contains("Last checked"));
    }
}
