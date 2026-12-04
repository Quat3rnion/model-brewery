pub use brewery_worker::private_file::PrivateFile;
use brewery_worker::{absolute, hf_download, operational};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

pub struct Store {
    local: BTreeMap<String, Entry>,
    worker_settings: std::collections::BTreeSet<String>,
    enrolled: BTreeMap<String, EnrolledCapabilities>,
    dist: PathBuf,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct EnrolledCapabilities {
    hf_download: bool,
    hf_register: bool,
    publish_hf: bool,
}

impl Default for EnrolledCapabilities {
    fn default() -> Self {
        Self {
            hf_download: false,
            hf_register: false,
            publish_hf: false,
        }
    }
}

struct Entry {
    config: PathBuf,
    token: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Worker {
    root: PathBuf,
    hf_download: Option<hf_download::Config>,
    admission: Option<PathBuf>,
    managed_settings: Option<Value>,
    pinned_publication: Option<Value>,
    #[serde(default)]
    source_roots: Vec<PathBuf>,
    #[serde(default)]
    engine_env: BTreeMap<String, String>,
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
            worker_settings: Default::default(),
            enrolled: Default::default(),
            dist: std::path::absolute(dist).unwrap_or_else(|_| dist.to_owned()),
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

    pub fn add_local(&mut self, id: &str, host: &Value) {
        if host["local"] != true || !host["ssh"].is_null() || !host["ssh_config"].is_null() {
            return;
        }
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

    // Both operator-owned configs must opt in to the same path. An SSH
    // alias, an ordinary compute worker or a second local alias cannot use it.
    pub fn file(&self, id: &str) -> Option<&Path> {
        let entry = self.local.get(id)?;
        let path = entry.token.as_deref()?;
        let parent = path.parent()?;
        absolute(path).ok()?;
        let own = operational::read::<Worker>(&entry.config).ok()?;
        let config = own.hf_download.as_ref()?;
        config.validate().ok()?;
        let dist = self
            .dist
            .canonicalize()
            .unwrap_or_else(|_| self.dist.clone());
        if config.token_file.as_deref() != Some(path)
            || own.admission.is_some()
            || own.managed_settings.is_some()
            || own.pinned_publication.is_some()
            || !own.source_roots.is_empty()
            || !own.engine_env.is_empty()
            || parent.starts_with(dist)
            || parent.starts_with(&own.root)
        {
            return None;
        }
        for (other_id, other) in &self.local {
            if other_id != id
                && (other.config == entry.config
                    || other.token.as_deref() == Some(path)
                    || operational::read::<Worker>(&other.config).is_ok_and(|other| {
                        other.root == own.root
                            || parent.starts_with(other.root)
                            || other
                                .source_roots
                                .iter()
                                .any(|root| parent.starts_with(root))
                            || other.hf_download.and_then(|c| c.token_file).as_deref() == Some(path)
                    }))
            {
                return None;
            }
        }
        Some(path)
    }
}
