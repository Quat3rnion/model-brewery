pub use brewery_worker::private_file::PrivateFile;
use brewery_worker::{absolute, hf_download};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard},
};

pub struct Store {
    local: BTreeMap<String, Entry>,
    local_ids: BTreeSet<String>,
    worker_settings: BTreeSet<String>,
    enrolled: BTreeMap<String, EnrolledCapabilities>,
    dist: PathBuf,
    mutations: Mutex<BTreeSet<String>>,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
#[derive(Default)]
struct EnrolledCapabilities {
    hf_download: bool,
    hf_register: bool,
    publish_hf: bool,
}

struct Entry {
    config: PathBuf,
    token: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Worker {
    root: PathBuf,
    hf_download: Option<hf_download::Config>,
    hf_publish: Option<hf_download::PublishConfig>,
    admission: Option<PathBuf>,
    managed_settings: Option<Value>,
    pinned_publication: Option<Value>,
    #[serde(default)]
    source_roots: Vec<PathBuf>,
    #[serde(default)]
    source_grants: Vec<brewery_worker::source_grants::SourceGrant>,
    indexed_scratch_root: Option<PathBuf>,
    backend_weight_download_root: Option<PathBuf>,
    backend_weight_calibration_root: Option<PathBuf>,
    #[serde(default)]
    engine_env: BTreeMap<String, String>,
}

impl Worker {
    fn load(entry: &Entry) -> Result<Self, anyhow::Error> {
        // Resolve config aliases like the worker. Open non-blocking and only
        // decode regular files, with the worker's JSON size limit.
        let path = entry.config.canonicalize()?;
        brewery_worker::decode(brewery_worker::weight_source::open_regular_linked(&path)?)
    }

    fn token_paths(&self) -> impl Iterator<Item = &Path> {
        self.hf_publish
            .iter()
            .map(|c| c.token_file.as_path())
            .chain(
                self.hf_download
                    .iter()
                    .filter_map(|c| c.token_file.as_deref()),
            )
    }

    fn token_path(&self) -> Option<&Path> {
        self.token_paths().next()
    }

    fn protected(&self) -> impl Iterator<Item = &Path> {
        std::iter::once(self.root.as_path())
            .chain(self.source_roots.iter().map(PathBuf::as_path))
            .chain(self.source_grants.iter().map(|grant| grant.path.as_path()))
            .chain(self.indexed_scratch_root.as_deref())
            .chain(self.backend_weight_download_root.as_deref())
            .chain(self.backend_weight_calibration_root.as_deref())
            .chain(
                self.hf_publish
                    .as_ref()
                    .and_then(|cfg| cfg.scratch_root.as_deref()),
            )
    }
}

fn overlaps(a: &Path, b: &Path) -> bool {
    let intersects = |b: &Path| a.starts_with(b) || b.starts_with(a);
    intersects(b) || b.canonicalize().is_ok_and(|real| intersects(&real))
}

fn serves_private_paths(root: &Path, parent: &Path) -> io::Result<bool> {
    // This is the same startup-resolved path used by the static server.
    if parent.starts_with(root) || root.starts_with(parent) {
        return Ok(true);
    }
    if root
        .symlink_metadata()
        .is_err_and(|err| err.kind() == io::ErrorKind::NotFound)
    {
        return Ok(false);
    }
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let ty = entry.file_type()?;
            if ty.is_symlink() && !entry.path().canonicalize()?.starts_with(root) {
                return Ok(true);
            }
            if ty.is_dir() {
                pending.push(entry.path());
            }
        }
    }
    Ok(false)
}

pub(crate) struct Mutation<'a> {
    active: &'a Mutex<BTreeSet<String>>,
    host: &'a str,
}

impl Drop for Mutation<'_> {
    fn drop(&mut self) {
        self.active
            .lock()
            .expect("HF token reservations")
            .remove(self.host);
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Set {
    pub token: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Remove {}

#[derive(Serialize)]
pub struct Status<'a> {
    pub id: &'a str,
    pub configured: bool,
}

impl Store {
    pub fn from_config(config: Option<&Value>, dist: &Path) -> Self {
        let mut store = Self {
            local: BTreeMap::new(),
            local_ids: Default::default(),
            worker_settings: Default::default(),
            enrolled: Default::default(),
            dist: dist.to_owned(),
            mutations: Default::default(),
        };
        if let Some(hosts) = config.and_then(|v| v["hosts"].as_object()) {
            for (id, host) in hosts {
                if host["hf_token_settings"] == true
                    && (host["capabilities"]["hf_download"] == true
                        || host["capabilities"]["publish_hf"] == true
                        || host["capabilities"]["hf_register"] == true)
                {
                    store.worker_settings.insert(id.clone());
                }
                store.add_local(id, host);
            }
        }
        store
    }

    pub fn set_enrolled(&mut self, config: Option<&Value>) -> Result<(), crate::Error> {
        if let Some(hosts) = config.and_then(|config| config.get("hf_ssh_hosts")) {
            self.enrolled = serde_json::from_value(hosts.clone())?;
            for id in self.enrolled.keys() {
                brewery_worker::token(id)?;
            }
        }
        Ok(())
    }

    pub fn advertise_enrolled(&self, host: &mut crate::domain::Host) {
        let Some(caps) = self.enrolled.get(&host.id) else {
            return;
        };
        for (kind, enabled) in [
            (hf_download::DOWNLOAD, caps.hf_download),
            (hf_download::REGISTER, caps.hf_register),
            (hf_download::PUBLISH, caps.publish_hf),
        ] {
            if enabled {
                host.capabilities.insert(kind.into(), true);
                host.reasons.remove(kind);
            }
        }
    }

    pub fn uses_worker_settings(&self, id: &str) -> bool {
        self.worker_settings.contains(id) || self.enrolled.contains_key(id)
    }

    /// Check and reserve under the controller store lock, also used by the
    /// allocator. Keep the reservation through the RPC. The credential lock
    /// protects publication if the worker outlives the RPC deadline.
    pub(crate) fn reserve<'a>(
        &'a self,
        host: &'a str,
        _store: &MutexGuard<'_, crate::store::Store>,
    ) -> Option<Mutation<'a>> {
        let inserted = self
            .mutations
            .lock()
            .expect("HF token reservations")
            .insert(host.into());
        inserted.then(|| Mutation {
            active: &self.mutations,
            host,
        })
    }

    pub(crate) fn mutating(&self, host: &str) -> bool {
        self.mutations
            .lock()
            .expect("HF token reservations")
            .contains(host)
    }

    pub fn add_local(&mut self, id: &str, host: &Value) {
        if host["local"] != true || !host["ssh"].is_null() || !host["ssh_config"].is_null() {
            return;
        }
        self.local_ids.insert(id.into());
        let (Some(worker), Some(config)) = (host["worker"].as_str(), host["config"].as_str())
        else {
            return;
        };
        if absolute(Path::new(worker)).is_err() || absolute(Path::new(config)).is_err() {
            return;
        }
        let token = if host["capabilities"]["hf_download"] == true {
            host["hf_token_file"].as_str().map(PathBuf::from)
        } else {
            None
        };
        self.local.insert(
            id.into(),
            Entry {
                config: config.into(),
                token,
            },
        );
    }

    /// The local dispatcher runs with the controller UID. Check its selected
    /// slot against the served directory and every configured local source.
    pub fn worker_slot_allowed(&self, id: &str, removing: bool) -> bool {
        if !self.local_ids.contains(id) {
            return true;
        }
        let Some(entry) = self.local.get(id) else {
            return false;
        };
        let Ok(own) = Worker::load(entry) else {
            return false;
        };
        let Some(path) = own.token_path() else {
            return false;
        };
        let Some(parent) = path.parent() else {
            return false;
        };
        if absolute(path).is_err()
            || parent.canonicalize().ok().as_deref() != Some(parent)
            || (!removing && serves_private_paths(&self.dist, parent).unwrap_or(true))
            || own.protected().any(|root| overlaps(parent, root))
        {
            return false;
        }
        self.local
            .iter()
            .filter(|(other_id, _)| *other_id != id)
            .all(|(_, other)| {
                other.config != entry.config
                    && other.token.as_deref() != Some(path)
                    && Worker::load(other).is_ok_and(|worker| {
                        worker.root != own.root
                            && !worker.token_paths().any(|slot| slot == path)
                            && !worker.protected().any(|root| overlaps(parent, root))
                    })
            })
    }

    // Both operator-owned configs must opt in to the same path. An SSH
    // alias, an ordinary compute worker or a second local alias cannot use it.
    pub fn file(&self, id: &str, removing: bool) -> Option<&Path> {
        let entry = self.local.get(id)?;
        let path = entry.token.as_deref()?;
        let parent = path.parent()?;
        absolute(path).ok()?;
        let own = Worker::load(entry).ok()?;
        let config = own.hf_download.as_ref()?;
        config.validate().ok()?;
        if own.hf_publish.is_some()
            || config.token_file.as_deref() != Some(path)
            || own.admission.is_some()
            || own.managed_settings.is_some()
            || own.pinned_publication.is_some()
            || !own.source_roots.is_empty()
            || !own.engine_env.is_empty()
            || (!removing && serves_private_paths(&self.dist, parent).unwrap_or(true))
            || parent.starts_with(&own.root)
        {
            return None;
        }
        for (other_id, other) in &self.local {
            if other_id != id
                && (other.config == entry.config
                    || other.token.as_deref() == Some(path)
                    || !Worker::load(other).is_ok_and(|other| {
                        other.root != own.root
                            && !parent.starts_with(&other.root)
                            && !other
                                .source_roots
                                .iter()
                                .any(|root| parent.starts_with(root))
                            && !other.token_paths().any(|slot| slot == path)
                    }))
            {
                return None;
            }
        }
        Some(path)
    }

    /// Returns the validated local token file path for a local worker, if any.
    pub fn local_token_path(&self, id: &str) -> Option<PathBuf> {
        if let Some(path) = self.file(id, false) {
            return Some(path.to_path_buf());
        }
        if !self.local_ids.contains(id) || !self.worker_slot_allowed(id, false) {
            return None;
        }
        let entry = self.local.get(id)?;
        Worker::load(entry)
            .ok()?
            .token_path()
            .map(Path::to_path_buf)
    }

    /// Reports whether a local worker's private token file currently holds a token.
    pub fn local_configured(&self, id: &str) -> Option<bool> {
        let path = self.local_token_path(id)?;
        PrivateFile::open(&path)
            .and_then(|file| file.configured())
            .ok()
    }

    /// Writes `token` into a validated local worker's private token file.
    pub fn set(&self, id: &str, token: &str) -> Result<bool, crate::Error> {
        let path = self
            .local_token_path(id)
            .ok_or("worker has no validated local Hugging Face token slot")?;
        Ok(PrivateFile::open(&path)?.change(Some(token))?)
    }
}
