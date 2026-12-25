use crate::{
    Error,
    domain::{Host, KINDS},
};
use brewery_worker::resources::Limits;
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default, Deserialize, Serialize)]
pub(super) struct Policy {
    pub revision: u64,
    pub paused: bool,
    pub disabled_jobs: BTreeSet<String>,
    #[serde(default)]
    pub resources: Limits,
    #[serde(default)]
    pub weight_editor: Option<bool>,
    #[serde(default)]
    pub remote_editor: Option<crate::remote_edit::Receipt>,
    #[serde(default)]
    pub model_directories: Vec<brewery_worker::source_grants::SourceGrant>,
    /// Changes only with `model_directories`. Queued edit jobs pin this value.
    #[serde(default)]
    pub directories_revision: u64,
    /// Saved worker settings of each lane. An older release ignores them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lanes: BTreeMap<String, super::worker_lanes::LaneRow>,
}

impl Policy {
    pub(super) fn load(db: &Connection, worker: &str) -> Result<Self, Error> {
        db.query_row(
            "SELECT body FROM infra_host_policy WHERE worker=?",
            [worker],
            |row| row.get::<_, String>(0),
        )
        .optional()?
        .map(|body| serde_json::from_str(&body).map_err(Into::into))
        .transpose()
        .map(Option::unwrap_or_default)
    }

    pub(super) fn save(&self, tx: &Transaction<'_>, worker: &str) -> Result<(), Error> {
        tx.execute(
            "INSERT INTO infra_host_policy(worker,body) VALUES(?,?)
            ON CONFLICT(worker) DO UPDATE SET body=excluded.body",
            params![worker, serde_json::to_string(self)?],
        )?;
        Ok(())
    }

    pub(super) fn restrict(&self, host: &mut Host) -> Result<(), Error> {
        host.scheduling_paused |= self.paused;
        // Record denials even if the HGN capability is off. Offline inference
        // advertises a separate capability for each input format.
        host.denied_job_kinds
            .extend(self.disabled_jobs.iter().cloned());
        for kind in &self.disabled_jobs {
            if let Some(enabled) = host.capabilities.get_mut(kind) {
                *enabled = false;
                host.reasons
                    .insert(kind.clone(), "Disabled by infrastructure job policy".into());
            }
        }
        if !self.resources.is_empty() {
            host.resource_bounds
                .unwrap_or_default()
                .validate(&self.resources)
                .map_err(|error| {
                    format!("Saved resource limits are outside the worker bounds: {error}")
                })?;
            host.resources = self.resources;
        }
        Ok(())
    }
}

pub(super) fn job_kinds(host: &Host) -> Vec<&'static str> {
    jobs_with_offline(host, host.has_offline_inference())
}

pub(super) fn installed_jobs(host: &Host, offline_configured: bool) -> Vec<&'static str> {
    jobs_with_offline(host, offline_configured)
}

fn jobs_with_offline(host: &Host, offline: bool) -> Vec<&'static str> {
    KINDS
        .iter()
        .copied()
        .filter(|kind| {
            !host.denied_job_kinds.contains(*kind)
                && (host.capabilities.get(*kind) == Some(&true)
                    || matches!(*kind, "generate" | "evaluate") && offline)
        })
        .collect()
}

pub(super) fn validate_jobs(
    installed: &[&str],
    saved: &BTreeSet<String>,
    jobs: &[String],
) -> Option<BTreeSet<String>> {
    let mut disabled = BTreeSet::new();
    for kind in jobs {
        if !(installed.contains(&kind.as_str()) || saved.contains(kind))
            || !disabled.insert(kind.clone())
        {
            return None;
        }
    }
    Some(disabled)
}
