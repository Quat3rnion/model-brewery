//! Update the worker code of an editor lane inside its generation. The state,
//! the scratch directory and the job records are never touched: only the lane's
//! dispatch configuration changes, in one atomic write.
use super::{Installer, Receipt, model_directory, run};
use crate::{
    infra_hosts::{
        UpdateReport, UpdateStatus, WORKER_BUSY, probe,
        transport::{private_write, release_name},
    },
    store::StoreLock,
    web::ApiError,
};
use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, path::Path};
use uuid::Uuid;

const FIXED_COMMAND: &str = "This lane runs the fixed worker command of its SSH login. \
    Such a login cannot install.";

/// The lane's dispatch configuration. The controller keeps the installed
/// package and the replaced paths in its own `brewery` field.
struct Lane {
    document: Value,
    worker: String,
    config: String,
    ssh: String,
    ssh_config: String,
}

#[derive(Deserialize)]
struct Reply {
    state: String,
    root: Option<String>,
    error: Option<String>,
}

fn conflict(message: &str) -> ApiError {
    ApiError(StatusCode::CONFLICT, message.into())
}

fn refused() -> ApiError {
    ApiError(
        StatusCode::BAD_GATEWAY,
        "Editor update failed. The previous worker stays active.".into(),
    )
}

fn idle(store: &StoreLock, id: &str) -> Result<(), ApiError> {
    let store = store.lock().map_err(ApiError::storage)?;
    if store.ssh_host_in_use(id).map_err(ApiError::storage)? {
        return Err(conflict(WORKER_BUSY));
    }
    Ok(())
}

impl Lane {
    /// Where a rollback goes: the replaced install, else the original one.
    fn previous(&self) -> Option<&Value> {
        ["previous", "original"]
            .into_iter()
            .map(|entry| &self.document["brewery"][entry])
            .find(|entry| {
                entry["config"].is_string()
                    && entry["worker"]
                        .as_str()
                        .is_some_and(|worker| worker != self.worker)
            })
    }
}

impl Installer {
    fn lane(&self, id: &str, generation: Uuid) -> Result<Lane, &'static str> {
        let document: Value = fs::read(self.config_for(generation))
            .ok()
            .and_then(|raw| serde_json::from_slice(&raw).ok())
            .ok_or("The editor lane configuration is unreadable")?;
        let entry = &document["hosts"][id];
        let field = |name: &str| entry[name].as_str().map(str::to_owned);
        let (Some(worker), Some(config), Some(ssh), Some(ssh_config)) = (
            field("remote_worker"),
            field("remote_config"),
            field("ssh"),
            field("ssh_config"),
        ) else {
            return Err(FIXED_COMMAND);
        };
        Ok(Lane {
            document,
            worker,
            config,
            ssh,
            ssh_config,
        })
    }

    fn ready(
        &self,
        store: &StoreLock,
        id: &str,
        receipt: &Receipt,
        transport: Option<&Value>,
    ) -> Result<Lane, ApiError> {
        if !self.available(Some(receipt), transport) {
            return Err(conflict(
                "The SSH definition of this editor changed. Set up the editor again.",
            ));
        }
        idle(store, id)?;
        self.lane(id, receipt.generation).map_err(conflict)
    }

    /// Point the lane at `paths` after they answer, and keep the replaced ones.
    async fn check_and_switch(
        &self,
        store: &StoreLock,
        dispatcher: &Path,
        (id, generation): (&str, Uuid),
        seen: Lane,
        (worker, config, package): (String, String, Option<String>),
        rollback: bool,
    ) -> Result<UpdateReport, ApiError> {
        let mut next = seen.document.clone();
        next["hosts"][id]["remote_worker"] = json!(worker);
        next["hosts"][id]["remote_config"] = json!(config);
        // What the lane ran before the app first changed it.
        let original = match &seen.document["brewery"] {
            Value::Null => json!({"worker": seen.worker, "config": seen.config}),
            brewery => brewery["original"].clone(),
        };
        next["brewery"] = json!({
            "package": package,
            "original": original,
            "previous": {
                "worker": seen.worker,
                "config": seen.config,
                "package": seen.document["brewery"]["package"],
            },
        });
        // Update installs the release again, so a rollback away from it keeps
        // no way forward. The next rollback then goes to the original.
        if rollback && seen.document["brewery"]["package"].as_str() == self.package.as_deref() {
            next["brewery"]["previous"] = Value::Null;
        }
        let bytes = serde_json::to_vec(&next).map_err(ApiError::storage)?;
        let active = self.config_for(generation);
        let candidate = active.with_file_name("candidate.json");
        private_write(&candidate, &bytes).map_err(ApiError::storage)?;
        // A rollback goes back to a worker that was in service, of any protocol.
        let checked = probe(dispatcher, id, &candidate, !rollback).await;
        let _ = fs::remove_file(candidate);
        checked?;
        // Hold the store: no job can start between the check and the switch.
        let store = store.lock().map_err(ApiError::storage)?;
        if store.ssh_host_in_use(id).map_err(ApiError::storage)? {
            return Err(conflict(WORKER_BUSY));
        }
        private_write(&active, &bytes).map_err(ApiError::storage)?;
        store.record_hosts_changed(id).map_err(ApiError::storage)?;
        Ok(UpdateReport { build: package })
    }

    /// Install the package of this release below the lane's generation, check
    /// it, then switch. No database lock is held during SSH.
    pub(crate) async fn update(
        &self,
        store: &StoreLock,
        dispatcher: &Path,
        id: &str,
        receipt: &Receipt,
        transport: Option<&Value>,
    ) -> Result<UpdateReport, ApiError> {
        let _one = self
            .updates
            .try_acquire()
            .map_err(|_| conflict("Another editor update is in progress"))?;
        let lane = self.ready(store, id, receipt, transport)?;
        let package = self
            .package
            .clone()
            .ok_or_else(|| conflict("This release has no pinned editor package"))?;
        if lane.document["brewery"]["package"].as_str() == Some(&package) {
            return Ok(UpdateReport {
                build: Some(package),
            });
        }
        let helper = self
            .checked_helper()
            .ok_or_else(|| conflict("The trusted remote editor helper is unavailable"))?;
        let generation = receipt.generation;
        let request = serde_json::to_vec(&json!({
            "op": "update", "worker": id, "generation": generation,
            "alias": lane.ssh, "ssh_config": lane.ssh_config,
            "current": {"worker": lane.worker, "config": lane.config},
        }))
        .map_err(ApiError::storage)?;
        let reply: Reply = run(helper, &[], &[], &request, 150)
            .await
            .ok()
            .and_then(|raw| serde_json::from_slice(&raw).ok())
            .ok_or_else(refused)?;
        if reply.state == "failed" {
            return Err(ApiError(
                StatusCode::BAD_GATEWAY,
                format!("Editor update failed. {}", reply.error.unwrap_or_default()),
            ));
        }
        let folder = format!("/.local/share/model-brewery/editors/{id}/{generation}/releases");
        let root = reply
            .root
            .filter(|root| {
                reply.state == "updated"
                    && model_directory(root)
                    && root
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"/_.-".contains(&b))
                    && root.rsplit_once('/').is_some_and(|(parent, name)| {
                        parent.ends_with(&folder) && release_name(name, &package)
                    })
            })
            .ok_or_else(refused)?;
        let paths = (
            format!("{root}/brewery-worker"),
            format!("{root}/worker.json"),
            Some(package),
        );
        self.check_and_switch(store, dispatcher, (id, generation), lane, paths, false)
            .await
    }

    /// Point the lane back at the replaced worker, after it answers.
    pub(crate) async fn rollback(
        &self,
        store: &StoreLock,
        dispatcher: &Path,
        id: &str,
        receipt: &Receipt,
        transport: Option<&Value>,
    ) -> Result<UpdateReport, ApiError> {
        let _one = self
            .updates
            .try_acquire()
            .map_err(|_| conflict("Another editor update is in progress"))?;
        let lane = self.ready(store, id, receipt, transport)?;
        let Some(previous) = lane.previous() else {
            return Err(conflict("There is no previous install"));
        };
        let paths = (
            previous["worker"].as_str().unwrap_or_default().to_owned(),
            previous["config"].as_str().unwrap_or_default().to_owned(),
            previous["package"].as_str().map(str::to_owned),
        );
        let generation = receipt.generation;
        self.check_and_switch(store, dispatcher, (id, generation), lane, paths, true)
            .await
    }

    /// Cheap: it reads the lane's private file and never uses SSH.
    pub(crate) fn update_status(
        &self,
        id: &str,
        receipt: &Receipt,
        transport: Option<&Value>,
    ) -> UpdateStatus {
        let lane = self.lane(id, receipt.generation);
        let build = lane.as_ref().ok().and_then(|lane| {
            lane.document["brewery"]["package"]
                .as_str()
                .map(str::to_owned)
        });
        let reason = if !self.available(Some(receipt), transport) {
            Some("The SSH definition of this editor changed. Set up the editor again.")
        } else if let Err(reason) = lane.as_ref() {
            Some(*reason)
        } else if self.checked_helper().is_none() {
            Some("The trusted remote editor helper is unavailable")
        } else if self.package.is_none() {
            Some("This release has no pinned editor package")
        } else {
            None
        };
        UpdateStatus {
            available: self.package.is_some() && self.package != build,
            can_update: reason.is_none(),
            reason: reason.map(Into::into),
            rollback_available: lane.is_ok_and(|lane| lane.previous().is_some()),
            build,
        }
    }
}

#[cfg(test)]
#[path = "update_tests.rs"]
mod tests;
