mod admin;
mod agent;
mod backend_calibration;
mod backend_hf;
mod circuit;
mod conversion;
mod crosscoder;
mod damage;
mod dedupe;
mod diff;
mod directions;
mod dispatch;
mod domain;
mod eligibility;
mod feed;
mod findings;
mod gguf;
mod hf_download;
mod hf_publish;
mod hf_tokens;
mod idempotency;
mod infra_hosts;
mod interventions;
mod lineage;
mod local_edit;
mod mcp;
mod model_availability;
mod profiles;
mod qsa;
mod remote_edit;
mod registered_evaluation;
mod release_activation;
mod routing_atlas;
mod sae;
mod scratch;
mod scratch_token_loss;
mod sensitivity;
mod settings;
mod spectra;
mod store;
mod suggestions;
mod web;
mod weight_files;
mod weights;

use dispatch::Dispatcher;
use domain::Host;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use store::Store;
use tokio::net::TcpListener;

type Error = Box<dyn std::error::Error + Send + Sync>;

struct App {
    store: Mutex<Store>,
    hosts: Vec<Host>,
    configured_offline_hosts: BTreeSet<String>,
    qsa_managed_hosts: BTreeMap<String, String>,
    settings: settings::Managed,
    trace_policy: brewery_worker::trace::Policy,
    dispatcher: Arc<Dispatcher>,
    hf_tokens: hf_tokens::Store,
    hf_operator: Option<registered_evaluation::Operator>,
    agent: agent::Service,
    backend_download: bool,
    backend_calibration: Option<PathBuf>,
    backend_edit_formats: std::collections::BTreeSet<String>,
    pub admin: Option<admin::Admin>,
    evaluation_operator: Option<registered_evaluation::Operator>,
    direction_operator: Option<registered_evaluation::Operator>,
    direction_import_slot: tokio::sync::Semaphore,
    gguf_eligibility_slot: tokio::sync::Semaphore,
    local_edit: Arc<local_edit::Lanes>,
    ssh_hosts: Arc<infra_hosts::Registry>,
    remote_edit: Arc<remote_edit::Installer>,
    suggestions: suggestions::PathSuggestions,
    model_availability: Arc<model_availability::ModelAvailability>,
    feed_subscribers: Arc<tokio::sync::Semaphore>,
    scratch_slots: Arc<tokio::sync::Semaphore>,
    diffs: diff::Service,
    activation: release_activation::Activation,
}

impl App {
    fn defined_hosts(&self) -> Result<Vec<Host>, Error> {
        let mut hosts = self.hosts.clone();
        hosts.extend(self.ssh_hosts.defined_hosts()?.into_iter().map(|mut host| {
            self.hf_tokens.advertise_enrolled(&mut host);
            if host
                .provision_binding
                .as_ref()
                .zip(self.qsa_managed_hosts.get(&host.id))
                .is_some_and(|(current, verified)| current == verified)
            {
                host.capabilities.insert(brewery_worker::qsa::JOB.into(), true);
                host.reasons.remove(brewery_worker::qsa::JOB);
            }
            host
        }));
        for host in &mut hosts {
            self.dispatcher.describe_hf_probe(host, None);
        }
        Ok(hosts)
    }

    fn effective_hosts(&self) -> Result<Vec<Host>, Error> {
        let hosts = self.settings.effective(&self.defined_hosts()?);
        match &self.admin {
            Some(admin) => admin.effective_hosts(&hosts, self),
            None => Ok(hosts),
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    if env::args_os().nth(1).as_deref() == Some("--release-activation-protocol".as_ref()) {
        println!("brewery-release-activation-v1");
        return Ok(());
    }
    // `flock --no-fork` passes the workflow lock to this process. A detached
    // worker that inherits it keeps the lock after the controller stops.
    // SAFETY: this only sets close-on-exec; it closes no descriptor.
    unsafe {
        libc::syscall(libc::SYS_close_range, 3u32, u32::MAX, libc::CLOSE_RANGE_CLOEXEC);
    }
    let listen: SocketAddr = env::var("BREWERY_LISTEN")
        .unwrap_or_else(|_| "127.0.0.1:4141".into())
        .parse()?;
    if !listen.ip().is_loopback() {
        return Err("BREWERY_LISTEN must be a numeric loopback socket address".into());
    }
    let home = || {
        env::var_os("HOME")
            .map(PathBuf::from)
            .ok_or("HOME is not set; specify BREWERY_DATA")
    };
    let data = if let Some(path) = env::var_os("BREWERY_DATA") {
        PathBuf::from(path)
    } else if let Some(path) = env::var_os("XDG_DATA_HOME") {
        PathBuf::from(path).join("model-brewery")
    } else {
        home()?.join(".local/share/model-brewery")
    };
    let config = env::var_os("BREWERY_DISPATCH_CONFIG").map(PathBuf::from);
    let config_value = config
        .as_deref()
        .map(|path| -> Result<Value, Error> { Ok(serde_json::from_reader(fs::File::open(path)?)?) })
        .transpose()?;
    let mut hosts = config_value
        .as_ref()
        .map(load_hosts)
        .transpose()?
        .unwrap_or_default();
    let qsa_ssh_hosts = qsa_ssh_opt_ins(config_value.as_ref())?;
    // The service can start without built assets. Resolve an existing release
    // alias here so serving and credential checks use the same path.
    let dist = std::path::absolute(env_path("BREWERY_WEB_DIST", "web/dist"))?;
    let dist = dist.canonicalize().unwrap_or(dist);
    let store = Store::open(&data)?;
    // Cleanup only. A row that does not decode must not stop the controller.
    if let Err(error) = scratch::reconcile(&store) {
        eprintln!("Scratch cleanup stopped: {error}");
    }
    let activation = release_activation::Activation::new(&data)?;
    let local_edit = Arc::new(
        local_edit::Lanes::prepare(&data, &dist, config_value.as_ref())
            .await
            .unwrap_or_else(|_| {
                eprintln!("Local CPU editor storage is unavailable");
                local_edit::Lanes::default()
            }),
    );
    let ssh_hosts = Arc::new(infra_hosts::Registry::open(&data, config_value.as_ref())?);
    let remote_edit = Arc::new(remote_edit::Installer::open(&data)?);
    let hf_probe_timeout = env_num(dispatch::HF_PROBE_TIMEOUT_SETTING, 120)?;
    if !(1..=600).contains(&hf_probe_timeout) {
        return Err(format!("{} must be between 1 and 600 seconds", dispatch::HF_PROBE_TIMEOUT_SETTING).into());
    }
    let mut dispatcher = Dispatcher {
        command: env_path("BREWERY_DISPATCH", "brewery-dispatch"),
        backend: None,
        local_edit: local_edit.clone(),
        ssh_hosts: ssh_hosts.clone(),
        remote_edit: remote_edit.clone(),
        launch_timeout: Duration::from_secs(env_num("BREWERY_DISPATCH_TIMEOUT_SECS", 21600)?),
        poll: Duration::from_millis(env_num("BREWERY_POLL_MS", 1000)?.max(25)),
        hf_probe_timeout: Duration::from_secs(hf_probe_timeout),
        hf_probes: Default::default(),
    };
    let qsa_managed_hosts = dispatcher
        .probe_qsa_hosts(&mut hosts, ssh_hosts.defined_hosts()?, &qsa_ssh_hosts)
        .await;
    // Startup probes can turn off admission but do not change what was installed.
    let configured_offline_hosts = hosts
        .iter()
        .filter(|host| host.has_offline_inference())
        .map(|host| host.id.clone())
        .collect();
    dispatcher.probe_offline_inference(&mut hosts).await;
    let admin = admin::Admin::from_env(&data, &hosts, config.as_deref(), &dispatcher.command)?;
    let mut hf_tokens = hf_tokens::Store::from_config(config_value.as_ref(), &dist);
    hf_tokens.set_enrolled(config_value.as_ref())?;
    match backend_hf::Lane::prepare(&data, &dist).await {
        Ok(Some(lane)) => {
            hosts.push(lane.host()?);
            hf_tokens.add_local(backend_hf::ID, lane.local_config());
            dispatcher.backend = Some(lane);
        }
        Ok(None) => {}
        Err(_) => eprintln!("Backend download storage is unavailable"),
    }
    let dispatcher = Arc::new(dispatcher);
    if let Some(admin) = &admin {
        let mut editor_hosts = hosts.clone();
        editor_hosts.extend(ssh_hosts.defined_hosts()?);
        admin
            .probe_saved_offline_editors(&dispatcher, &editor_hosts)
            .await?;
    }
    let app = Arc::new(App {
        store: Mutex::new(store),
        hosts,
        configured_offline_hosts,
        qsa_managed_hosts,
        settings: settings::Managed::from_config(config_value.as_ref()),
        trace_policy: settings::trace_policy(config_value.as_ref())?,
        dispatcher: dispatcher.clone(),
        hf_tokens,
        hf_operator: registered_evaluation::Operator::from_env("BREWERY_HF_OPERATOR_FILE")?,
        agent: agent::Service::new(&data, &dist)?,
        backend_download: dispatcher.backend.is_some(),
        backend_calibration: dispatcher
            .backend
            .as_ref()
            .and_then(|lane| lane.calibration.clone()),
        backend_edit_formats: dispatcher
            .backend
            .as_ref()
            .map(|lane| lane.edit_formats.clone())
            .unwrap_or_default(),
        admin,
        evaluation_operator: registered_evaluation::Operator::from_env(
            "BREWERY_EVALUATION_OPERATOR_FILE",
        )?,
        direction_operator: registered_evaluation::Operator::from_env(
            "BREWERY_DIRECTION_OPERATOR_FILE",
        )?,
        direction_import_slot: tokio::sync::Semaphore::new(1),
        gguf_eligibility_slot: tokio::sync::Semaphore::new(1),
        local_edit,
        ssh_hosts,
        remote_edit,
        suggestions: suggestions::PathSuggestions::new(dispatcher.command.clone()),
        model_availability: Arc::new(model_availability::ModelAvailability::new(&dispatcher)),
        feed_subscribers: Arc::new(tokio::sync::Semaphore::new(feed::SUBSCRIBERS)),
        scratch_slots: Arc::new(tokio::sync::Semaphore::new(1)),
        diffs: diff::Service::default(),
        activation,
    });
    let listener = TcpListener::bind(listen).await?;
    let addr = listener.local_addr()?;
    let router = web::router(app.clone(), addr, dist);
    println!("brewery listening on http://{addr}");
    // A persistence/queue failure must be visible, not an HTTP server that silently stops dispatching.
    tokio::select! {
        result = axum::serve(listener, router) => result?,
        result = dispatch::run(app, dispatcher) => result?,
    }
    Ok(())
}

fn env_path(name: &str, default: &str) -> PathBuf {
    env::var_os(name).map_or_else(|| PathBuf::from(default), PathBuf::from)
}

fn env_num(name: &str, default: u64) -> Result<u64, Error> {
    match env::var(name) {
        Ok(value) => Ok(value.parse::<u64>()?),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(err) => Err(err.into()),
    }
}

fn load_hosts(config: &Value) -> Result<Vec<Host>, Error> {
    let hosts = config
        .get("hosts")
        .and_then(Value::as_object)
        .ok_or("dispatch config requires a hosts object")?;
    hosts
        .iter()
        .map(|(id, entry)| {
            if id == backend_hf::ID {
                return Err("backend-hf is reserved for controller downloads".into());
            }
            Ok(Host::from_config(id, entry)?)
        })
        .collect()
}

fn qsa_ssh_opt_ins(config: Option<&Value>) -> Result<BTreeSet<String>, Error> {
    let mut ids = BTreeSet::new();
    if let Some(entries) = config.and_then(|value| value.get("qsa_ssh_hosts")) {
        let entries = entries
            .as_array()
            .ok_or("qsa_ssh_hosts must be an array of enrolled SSH host IDs")?;
        for entry in entries {
            let id = entry
                .as_str()
                .filter(|id| *id != "auto" && infra_hosts::id_valid(id))
                .ok_or("invalid enrolled SSH host ID in qsa_ssh_hosts")?;
            if !ids.insert(id.to_owned()) {
                return Err("duplicate enrolled SSH host ID in qsa_ssh_hosts".into());
            }
        }
    }
    Ok(ids)
}
