//! Update an installed SSH worker in place, and go back to the previous install.
use super::{
    Provision, Registry, Row,
    api::{busy, conflict, next_revision, refused, unavailable},
    identity, transport,
};
use crate::{store::StoreLock, web::ApiError};
use axum::http::StatusCode;
use serde::Serialize;
use serde_json::{Value, json};
use std::{fs, path::Path};

pub(crate) const WORKER_BUSY: &str = "worker has queued or running jobs or active conversions";

/// What the app can do with the worker code of one lane. Cheap: no SSH.
#[derive(Debug, Default, Serialize, PartialEq, Eq)]
pub(crate) struct UpdateStatus {
    /// The package of this release differs from the installed one.
    pub available: bool,
    pub can_update: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub rollback_available: bool,
    /// The installed package. Unknown for files that were placed by hand.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct UpdateReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
}

/// Ask a candidate worker, through the dispatcher and a private configuration,
/// for its protocol and for a state that it cannot have. It opens its
/// configuration and state for both.
pub(crate) async fn probe(
    dispatcher: &Path,
    id: &str,
    config: &Path,
    require_protocol: bool,
) -> Result<(), ApiError> {
    let failed = || {
        ApiError(
            StatusCode::BAD_GATEWAY,
            "The new worker did not pass its check. The previous one stays active.".into(),
        )
    };
    let job = uuid::Uuid::new_v4().to_string();
    let config = config.to_path_buf();
    let call = async |action: &str| -> Result<Value, ApiError> {
        let out = crate::remote_edit::run(
            dispatcher,
            &[action, id, &job],
            &[("BREWERY_DISPATCH_CONFIG", &config)],
            b"",
            20,
        )
        .await
        .map_err(|_| failed())?;
        serde_json::from_slice(&out).map_err(|_| failed())
    };
    // A rollback goes back to a worker that was in service, of any protocol.
    if require_protocol
        && call("protocol").await?["protocol"]
            .as_u64()
            .is_none_or(|protocol| protocol < u64::from(brewery_worker::PROTOCOL))
    {
        return Err(failed());
    }
    if call("status").await?["state"] != "missing" {
        return Err(failed());
    }
    Ok(())
}

impl Registry {
    fn installed(&self, store: &StoreLock, id: &str) -> Result<Row, ApiError> {
        let store = store.lock().map_err(ApiError::storage)?;
        let state = self.lock()?;
        let row = state
            .rows
            .get(id)
            .filter(|row| self.dispatchable(row))
            .ok_or_else(|| conflict("This worker was not installed by this controller"))?;
        busy(&store, id)?;
        Ok(row.clone())
    }

    fn candidate_passes(
        &self,
        row: &Row,
        install: &transport::Install,
    ) -> Result<std::path::PathBuf, ApiError> {
        let path = self.dir.join(format!("{}.candidate.json", row.id));
        transport::private_write(
            &path,
            &serde_json::to_vec(&json!({"hosts":{(row.id.as_str()):{
                "ssh":row.id,"ssh_config":self.dir.join(format!("{}.ssh", row.id)),
                "remote_worker":install.worker,"remote_config":install.config
            }}}))
            .map_err(ApiError::storage)?,
        )
        .map_err(ApiError::storage)?;
        Ok(path)
    }

    /// Put `install` in service and keep the replaced one. Refused when the
    /// definition changed or a job arrived during the SSH work.
    fn switch(
        &self,
        store: &StoreLock,
        seen: &Row,
        install: transport::Install,
    ) -> Result<(), ApiError> {
        let store = store.lock().map_err(ApiError::storage)?;
        let mut state = self.lock()?;
        let mut row = self.row(&state, &seen.id, seen.revision)?.clone();
        busy(&store, &seen.id)?;
        let Provision::Installed {
            install: current, ..
        } = &mut row.provision
        else {
            return Err(conflict("This worker is not installed"));
        };
        let old = std::mem::replace(current, install);
        row.bound.get_or_insert_with(|| old.clone());
        row.previous = Some(old);
        row.revision = next_revision(row.revision)?;
        let mut next = state.clone();
        next.rows.insert(row.id.clone(), row);
        self.commit(&mut state, next).map_err(ApiError::storage)?;
        drop(state);
        store
            .record_hosts_changed(&seen.id)
            .map_err(ApiError::storage)
    }

    async fn check_and_switch(
        &self,
        store: &StoreLock,
        dispatcher: &Path,
        row: &Row,
        install: transport::Install,
        require_protocol: bool,
    ) -> Result<UpdateReport, ApiError> {
        let candidate = self.candidate_passes(row, &install)?;
        let checked = probe(dispatcher, &row.id, &candidate, require_protocol).await;
        let _ = fs::remove_file(candidate);
        checked?;
        let build = install.bundle_id.clone();
        self.switch(store, row, install)?;
        Ok(UpdateReport { build: Some(build) })
    }

    /// Install the bundle of this release beside the active one, check it, then
    /// switch. No database or registry lock is held during SSH.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn update(
        &self,
        store: &StoreLock,
        dispatcher: &Path,
        id: &str,
    ) -> Result<UpdateReport, ApiError> {
        let _change = self.mutate()?;
        let row = self.installed(store, id)?;
        let Provision::Installed { key, install } = &row.provision else {
            return Err(conflict("This worker is not installed"));
        };
        let bundle = self
            .bundle
            .as_deref()
            .ok_or_else(|| conflict("This release has no pinned worker bundle"))?;
        let identity = self
            .installed_identity(&row)
            .filter(|path| identity::usable(path))
            .ok_or_else(|| conflict("Installed SSH identity is missing or unsafe"))?;
        let helper = self.helper.as_ref().ok_or_else(unavailable)?;
        let reply = helper
            .call(&row, "update", None, identity, Some(&install.config))
            .await
            .ok_or_else(refused)?;
        if reply.state == "failed" {
            let reason = reply.error.unwrap_or_default();
            return Err(ApiError(
                StatusCode::BAD_GATEWAY,
                format!("Worker update failed. {reason}"),
            ));
        }
        let candidate = reply
            .install
            .filter(|new| new.valid(id) && new.bundle_id == bundle)
            .filter(|_| reply.state == "updated" && reply.host_key.as_ref() == Some(key))
            .ok_or_else(refused)?;
        if candidate == *install {
            return Ok(UpdateReport {
                build: Some(candidate.bundle_id),
            });
        }
        self.check_and_switch(store, dispatcher, &row, candidate, true)
            .await
    }

    /// Put the previous install back in service, after it answers.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn rollback(
        &self,
        store: &StoreLock,
        dispatcher: &Path,
        id: &str,
    ) -> Result<UpdateReport, ApiError> {
        let _change = self.mutate()?;
        let row = self.installed(store, id)?;
        let previous = row
            .previous
            .clone()
            .ok_or_else(|| conflict("There is no previous install"))?;
        self.check_and_switch(store, dispatcher, &row, previous, false)
            .await
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn update_status(&self, id: &str) -> UpdateStatus {
        let refuse = |reason: &str| UpdateStatus {
            reason: Some(reason.into()),
            ..UpdateStatus::default()
        };
        if self.base.contains_key(id) {
            return refuse(
                "This worker was not installed by this controller. Update it on the host.",
            );
        }
        let (row, identity) = {
            let Ok(state) = self.state.lock() else {
                return refuse("SSH definitions are unavailable");
            };
            let Some(row) = state.rows.get(id).filter(|row| self.dispatchable(row)) else {
                return refuse("Install the worker first");
            };
            (row.clone(), self.installed_identity(row).map(str::to_owned))
        };
        let Provision::Installed { install, .. } = &row.provision else {
            return refuse("Install the worker first");
        };
        let reason = if self.helper.is_none() {
            Some("SSH provisioning helper unavailable")
        } else if self.bundle.is_none() {
            Some("This release has no pinned worker bundle")
        } else if !identity.as_deref().is_some_and(identity::usable) {
            Some("Installed SSH identity is missing or unsafe")
        } else {
            None
        };
        UpdateStatus {
            available: self
                .bundle
                .as_ref()
                .is_some_and(|pin| *pin != install.bundle_id),
            can_update: reason.is_none(),
            reason: reason.map(Into::into),
            rollback_available: row.previous.is_some(),
            build: Some(install.bundle_id.clone()),
        }
    }
}

#[cfg(test)]
#[path = "update_tests.rs"]
pub(crate) mod tests;
