mod admin;
mod agent;
mod answer_labels;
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
mod flow;
mod gguf;
mod hf_download;
mod hf_publish;
mod hf_token_vault;
mod hf_tokens;
mod idempotency;
mod infra_hosts;
mod interventions;
mod lineage;
mod live;
mod local_edit;
mod mcp;
mod model_availability;
mod profiles;
mod qsa;
mod registered_evaluation;
mod release_activation;
mod remote_edit;
mod rotation_lists;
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
    sync::{Arc, RwLock},
    time::Duration,
};
use store::Store;
use tokio::net::TcpListener;

type Error = Box<dyn std::error::Error + Send + Sync>;

struct App {
    data_dir: PathBuf,
    store: store::StoreLock,
    // Startup probes replace these after the listener is up.
    hosts: RwLock<Vec<Host>>,
    configured_offline_hosts: BTreeSet<String>,
    qsa_managed_hosts: RwLock<BTreeMap<String, String>>,
    settings: settings::Managed,
    trace_policy: brewery_worker::trace::Policy,
    dispatcher: Arc<Dispatcher>,
    hf_tokens: hf_tokens::Store,
    hf_operator: Option<registered_evaluation::Operator>,
    agent: agent::Service,
    /// The hosted judge relays that run now. Dropping one cancels it.
    answer_relays:
        std::sync::Mutex<std::collections::HashMap<String, tokio::sync::watch::Sender<()>>>,
    backend_download: bool,
    backend_calibration: Option<PathBuf>,
    backend_edit_formats: std::collections::BTreeSet<String>,
    pub admin: Option<admin::Admin>,
    evaluation_operator: Option<registered_evaluation::Operator>,
    direction_operator: Option<registered_evaluation::Operator>,
    live_export_operator: Option<registered_evaluation::Operator>,
    live: Arc<live::Service>,
    direction_import_slot: tokio::sync::Semaphore,
    gguf_eligibility_slot: tokio::sync::Semaphore,
    local_edit: Arc<local_edit::Lanes>,
    ssh_hosts: Arc<infra_hosts::Registry>,
    remote_edit: Arc<remote_edit::Installer>,
    suggestions: suggestions::PathSuggestions,
    model_availability: Arc<model_availability::ModelAvailability>,
    feed_subscribers: Arc<tokio::sync::Semaphore>,
    scratch_slots: Arc<tokio::sync::Semaphore>,
    samples: dispatch::Samples,
    diffs: diff::Service,
    activation: release_activation::Activation,
    /// One rotation search changes at a time.
    campaigns: tokio::sync::Mutex<()>,
    /// One automation flow transition runs at a time (acquire before `campaigns`).
    flows: tokio::sync::Mutex<()>,
}

/// Run blocking store or file work without holding up the async worker: Tokio
/// moves the other tasks of this thread elsewhere first.
pub(crate) fn blocking<T>(work: impl FnOnce() -> T) -> T {
    use tokio::runtime::{Handle, RuntimeFlavor};
    match Handle::try_current().map(|handle| handle.runtime_flavor()) {
        Ok(RuntimeFlavor::MultiThread) => tokio::task::block_in_place(work),
        _ => work(),
    }
}

impl App {
    /// `work` off the async worker, under the one writer lock.
    fn with_store<T>(&self, work: impl FnOnce(&mut Store) -> T) -> T {
        blocking(|| work(&mut self.store.lock().expect("store lock")))
    }

    /// `work` off the async worker, on the read-only connection.
    fn read_store<T>(&self, work: impl FnOnce(&Store) -> T) -> T {
        blocking(|| work(&self.store.read()))
    }

    /// Report a change of one worker, or of several (`*`), on the state feed.
    fn hosts_changed(&self, host: &str) {
        self.invalidate_hosts_cache();
        if let Err(error) = self.with_store(|store| store.record_hosts_changed(host)) {
            eprintln!("Could not record a worker change: {error}");
        }
    }

    fn invalidate_hosts_cache(&self) {
        self.store.bump_hosts_generation();
        self.settings.invalidate();
    }

    fn hosts_cache_key(&self) -> settings::HostsCacheKey {
        settings::HostsCacheKey {
            hosts_generation: self.store.hosts_generation(),
            hf_probes_version: self.dispatcher.hf_probes.version(),
            settings_generation: self.settings.generation(),
            settings_stamps: self.settings.disk_stamps(),
            env_pinned: env::var_os("BREWERY_EXPECTED_SOURCE_SHA256").is_some(),
            admin_key: self.admin.as_ref().map(|admin| admin.cache_key()),
            ssh_registry_stamp: settings::FileStamp::of(
                &self
                    .store
                    .scratch_root()
                    .with_file_name("ssh-hosts")
                    .join("registry.json"),
            ),
        }
    }

    fn eligibility_snapshot(&self, hosts: &[Host]) -> Arc<eligibility::Snapshot> {
        self.settings.eligibility(hosts)
    }

    fn defined_hosts(&self) -> Result<Vec<Host>, Error> {
        let mut hosts = self.hosts.read().expect("host list lock").clone();
        let qsa_managed = self.qsa_managed_hosts.read().expect("QSA host lock");
        hosts.extend(self.ssh_hosts.defined_hosts()?.into_iter().map(|mut host| {
            self.hf_tokens.advertise_enrolled(&mut host);
            if host
                .provision_binding
                .as_ref()
                .zip(qsa_managed.get(&host.id))
                .is_some_and(|(current, verified)| current == verified)
            {
                host.capabilities
                    .insert(brewery_worker::qsa::JOB.into(), true);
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
        let key = self.hosts_cache_key();
        if let Some(cached) = self.settings.cached_hosts(&key) {
            return Ok(cached);
        }
        let hosts = self.settings.effective(&self.defined_hosts()?);
        let effective = match &self.admin {
            Some(admin) => admin.effective_hosts(&hosts, self)?,
            None => hosts,
        };
        let key = self.hosts_cache_key();
        self.settings.store_hosts(key, effective.clone());
        Ok(effective)
    }
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    if env::args_os().nth(1).as_deref() == Some("--version".as_ref()) {
        println!("{}", brewery_worker::version_line("brewery"));
        return Ok(());
    }
    if env::args_os().nth(1).as_deref() == Some("--release-activation-protocol".as_ref()) {
        println!("brewery-release-activation-v1");
        return Ok(());
    }
    // `flock --no-fork` passes the workflow lock to this process. A detached
    // worker that inherits it keeps the lock after the controller stops.
    // SAFETY: this only sets close-on-exec; it closes no descriptor.
    unsafe {
        libc::syscall(
            libc::SYS_close_range,
            3u32,
            u32::MAX,
            libc::CLOSE_RANGE_CLOEXEC,
        );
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
    if store
        .hf_token_vault_status()
        .is_ok_and(|status| status.configured)
        && let Err(error) = hf_token_vault::HfTokenVault::open_existing(&data)
    {
        eprintln!("HF token vault unavailable: {error}");
    }
    // Cleanup only. A row that does not decode must not stop the controller.
    if let Err(error) = scratch::reconcile(&store) {
        eprintln!("Scratch cleanup stopped: {error}");
    }
    let activation = release_activation::Activation::new(&data)?;
    let local_edit = Arc::new(
        local_edit::Lanes::prepare(&data, &dist, config_value.as_ref())
            .await
            .unwrap_or_else(|error| {
                eprintln!("Local CPU editor storage is unavailable: {error}");
                local_edit::Lanes::default()
            }),
    );
    // Nothing is listening yet, so no submission can be writing a config.
    local_edit.sweep_job_files(&store);
    let ssh_hosts = Arc::new(infra_hosts::Registry::open(&data, config_value.as_ref())?);
    let remote_edit = Arc::new(remote_edit::Installer::open(&data)?);
    let hf_probe_timeout = env_num(dispatch::HF_PROBE_TIMEOUT_SETTING, 120)?;
    if !(1..=600).contains(&hf_probe_timeout) {
        return Err(format!(
            "{} must be between 1 and 600 seconds",
            dispatch::HF_PROBE_TIMEOUT_SETTING
        )
        .into());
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
    // Only the configured hosts are probed; the backend lane is added below.
    let declared = hosts.clone();
    // Startup probes can turn off admission but do not change what was installed.
    let configured_offline_hosts = hosts
        .iter()
        .filter(|host| host.has_offline_inference())
        .map(|host| host.id.clone())
        .collect();
    // No unprobed QSA runtime is advertised.
    for host in &mut hosts {
        if host.capabilities.get(brewery_worker::qsa::JOB) == Some(&true) {
            host.capabilities
                .insert(brewery_worker::qsa::JOB.into(), false);
            host.reasons.insert(
                brewery_worker::qsa::JOB.into(),
                "The QSA GPU runtime probe has not finished".into(),
            );
        }
    }
    let admin = admin::Admin::from_env(&data, &declared, config.as_deref(), &dispatcher.command)?;
    let mut hf_tokens = hf_tokens::Store::from_config(config_value.as_ref(), &dist);
    hf_tokens.set_enrolled(config_value.as_ref())?;
    match backend_hf::Lane::prepare(&data, &dist).await {
        Ok(Some(lane)) => {
            hosts.push(lane.host()?);
            hf_tokens.add_local(backend_hf::ID, lane.local_config());
            dispatcher.backend = Some(lane);
        }
        Ok(None) => {}
        Err(error) => eprintln!("Backend download storage is unavailable: {error}"),
    }
    let dispatcher = Arc::new(dispatcher);
    let app = Arc::new(App {
        data_dir: data.clone(),
        store: store::StoreLock::new(store)?,
        hosts: RwLock::new(hosts),
        configured_offline_hosts,
        qsa_managed_hosts: Default::default(),
        settings: settings::Managed::from_config(config_value.as_ref()),
        trace_policy: settings::trace_policy(config_value.as_ref())?,
        dispatcher: dispatcher.clone(),
        hf_tokens,
        hf_operator: registered_evaluation::Operator::from_env("BREWERY_HF_OPERATOR_FILE")?,
        agent: agent::Service::new(&data, &dist)?,
        answer_relays: Default::default(),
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
        live_export_operator: registered_evaluation::Operator::from_env(
            "BREWERY_LIVE_EXPORT_OPERATOR_FILE",
        )?,
        live: Arc::new(live::Service::from_env(&data, config_value.as_ref())?),
        direction_import_slot: tokio::sync::Semaphore::new(1),
        gguf_eligibility_slot: tokio::sync::Semaphore::new(1),
        local_edit,
        ssh_hosts,
        remote_edit,
        suggestions: suggestions::PathSuggestions::new(dispatcher.command.clone()),
        model_availability: Arc::new(model_availability::ModelAvailability::new(&dispatcher)),
        feed_subscribers: Arc::new(tokio::sync::Semaphore::new(feed::SUBSCRIBERS)),
        scratch_slots: Arc::new(tokio::sync::Semaphore::new(1)),
        samples: Default::default(),
        diffs: diff::Service::default(),
        activation,
        campaigns: Default::default(),
        flows: Default::default(),
    });
    // Report unusable saved policies now. They exclude a worker and do not stop startup.
    for host in app.effective_hosts()? {
        if let Some(reason) = &host.excluded_reason {
            eprintln!("Worker {} is excluded: {reason}", host.id);
        }
    }
    dispatcher.start_hf_probes(&declared);
    let mut probes = tokio::spawn(startup_probes(app.clone(), declared, qsa_ssh_hosts));
    // Wait for quick probes so that the first page shows their result. A slow
    // worker must not hold back the listener.
    let probed = match tokio::time::timeout(PROBE_GRACE, &mut probes).await {
        Ok(done) => {
            done??;
            true
        }
        Err(_) => false,
    };
    let listener = TcpListener::bind(listen).await?;
    let addr = listener.local_addr()?;
    let router = web::router(app.clone(), addr, dist);
    println!("brewery listening on http://{addr}");
    // The dispatcher is its own task: its blocking store work must not hold up
    // the accept loop.
    let dispatch = tokio::spawn(async move {
        // Queued work is checked against probed hosts, so dispatch waits.
        if !probed {
            probes.await??;
        }
        tokio::spawn(scratch::rotation_search::drive(
            app.clone(),
            dispatcher.poll,
        ));
        tokio::spawn(flow::drive(app.clone(), dispatcher.poll));
        dispatch::run(app, dispatcher).await
    });
    // A persistence/queue failure must be visible, not an HTTP server that silently stops dispatching.
    tokio::select! {
        result = axum::serve(listener, router) => result?,
        result = dispatch => result??,
    }
    Ok(())
}

const PROBE_GRACE: Duration = Duration::from_secs(2);

async fn startup_probes(
    app: Arc<App>,
    mut hosts: Vec<Host>,
    qsa_ssh_hosts: BTreeSet<String>,
) -> Result<(), Error> {
    let dispatcher = &app.dispatcher;
    let started = std::time::Instant::now();
    let managed = dispatcher
        .probe_qsa_hosts(&mut hosts, app.ssh_hosts.defined_hosts()?, &qsa_ssh_hosts)
        .await;
    dispatcher.probe_offline_inference(&mut hosts).await;
    *app.qsa_managed_hosts.write().expect("QSA host lock") = managed;
    app.hosts.write().expect("host list lock")[..hosts.len()].clone_from_slice(&hosts);
    if let Some(admin) = &app.admin {
        let mut editor_hosts = app.hosts.read().expect("host list lock").clone();
        editor_hosts.extend(app.ssh_hosts.defined_hosts()?);
        admin
            .probe_saved_offline_editors(dispatcher, &editor_hosts)
            .await?;
    }
    app.invalidate_hosts_cache();
    // A client can hold a cursor from before a restart, or from a listener
    // that did not wait for slow probes.
    let followed = app.read_store(|store| store.feed_cursor())? > 0;
    if followed || started.elapsed() >= PROBE_GRACE {
        app.hosts_changed("*");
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
