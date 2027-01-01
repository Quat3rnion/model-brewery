//! Controller-owned worker settings for each lane of a host: saved overrides,
//! checks on the worker, update in place and weight preparation records.
use super::{Admin, infra_policy::Policy, record_audit, verified_editor};
use crate::{
    App, Error,
    domain::{Envelope, Host, Job, Model, State as JobState},
    infra_hosts::{UpdateReport, UpdateStatus, WORKER_BUSY},
    store::Store,
    web::ApiError,
};
use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use brewery_worker::worker_settings::{
    self as wire, Lane, Overrides, ProbeReply, Proof, Settings, ToolId,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

/// The internal job kind of a weight preparation. It is not in `KINDS`, so no
/// client can create it as a job.
pub(crate) const PREPARE: &str = "weight_prepare";
/// The first worker protocol that accepts settings.
pub(crate) const SETTINGS_PROTOCOL: u32 = 3;
/// How long one HTTP request waits for a check before it answers `checking`.
const WAIT: Duration = Duration::from_secs(3);
/// An update can fail fast; wait for that long for its answer.
const UPDATE_WAIT: Duration = Duration::from_secs(20);
/// The limit of one check in the background. Large tools take time to hash.
const CHECK_LIMIT: Duration = Duration::from_secs(600);
const PROTOCOL_WAIT: Duration = Duration::from_secs(10);
/// The settings page checks a lane again when its last check is this old.
const EVIDENCE_AGE_MS: u64 = 24 * 3600 * 1000;

pub(super) const SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS infra_lane_evidence(
        worker TEXT NOT NULL, lane TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY(worker,lane));
    CREATE TABLE IF NOT EXISTS infra_weight_proofs(
        worker TEXT NOT NULL, lane TEXT NOT NULL, model TEXT NOT NULL, body TEXT NOT NULL,
        PRIMARY KEY(worker,lane,model));";

/// The saved settings of one lane. The overrides stay raw: a row that this
/// release cannot read fails the jobs of the lane, never the host.
#[derive(Clone, Default, Deserialize, Serialize)]
pub(crate) struct LaneRow {
    pub revision: u64,
    pub overrides: Value,
}

impl LaneRow {
    pub(super) fn parsed(&self) -> Result<Overrides, String> {
        if self.overrides.is_null() {
            return Ok(Overrides::default());
        }
        let overrides: Overrides = serde_json::from_value(self.overrides.clone())
            .map_err(|error| format!("The saved settings cannot be read: {error}"))?;
        overrides
            .validate()
            .map_err(|error| format!("The saved settings are not valid: {error}"))?;
        Ok(overrides)
    }
}

/// What the worker last verified, and the last failed check. A failed check
/// never removes what was verified.
#[derive(Default, Deserialize, Serialize)]
struct Evidence {
    verified: Option<Verified>,
    failed: Option<Failed>,
}

#[derive(Deserialize, Serialize)]
struct Verified {
    revision: u64,
    binding: String,
    checked_at_ms: u64,
    effective: Value,
    /// The settings that were checked. A revision number can come back.
    #[serde(default)]
    overrides: Value,
    /// The worker showed another executable, or an update replaced it.
    #[serde(default)]
    stale: bool,
}

#[derive(Deserialize, Serialize)]
struct Failed {
    revision: u64,
    binding: String,
    checked_at_ms: u64,
    error: String,
    unsupported: bool,
    #[serde(default)]
    overrides: Value,
    /// The worker refused the settings, so jobs do not get them.
    #[serde(default)]
    invalid: bool,
}

#[derive(Deserialize, Serialize)]
struct Record {
    /// Names the worker state that holds the chunk index.
    scope: String,
    model_path: String,
    result: Prepared,
    changed: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Prepared {
    kind: String,
    basis: String,
    bundle_sha256: String,
    index_sha256: String,
    index_bytes: u64,
    bytes: u64,
    members: u64,
    completed_at_ms: u64,
}

/// Work in progress. It does not survive a restart.
#[derive(Default)]
pub(super) struct Memory {
    sequence: u64,
    checks: BTreeMap<(String, &'static str), u64>,
    updates: BTreeSet<(String, &'static str)>,
    update_errors: BTreeMap<(String, &'static str), String>,
    drafts: BTreeMap<(String, &'static str), (u64, Value)>,
}

/// One lane of a host and the identity of its installation.
#[derive(Clone)]
pub(crate) struct Target {
    pub host: String,
    pub lane: Lane,
    pub local_edit: bool,
    pub remote_editor: Option<Uuid>,
    /// Changes with the executable, configuration, transport or generation.
    binding: String,
    /// Changes only when the worker state changes.
    scope: String,
}

impl Target {
    fn label(&self) -> &'static str {
        match self.lane {
            Lane::Editor if self.local_edit => "Weight editor on the controller host",
            Lane::Editor if self.remote_editor.is_some() => "Weight editor over SSH",
            Lane::Editor => "Backend weight editor",
            Lane::Worker => "Worker",
            Lane::Download => "Backend downloader",
        }
    }

    /// Why this lane takes no model directory list. Only a remote editor does.
    fn no_directories(&self) -> Option<&'static str> {
        if self.host == crate::backend_hf::ID {
            Some(
                "This worker reads only the files that it downloaded and verified. \
                 Add a folder on a local worker instead.",
            )
        } else if self.local_edit {
            Some("Use Model directories for this editor.")
        } else if self.remote_editor.is_none() {
            Some("This lane does not take model directories.")
        } else {
            None
        }
    }

    /// The job that routes a dispatcher call to this lane.
    fn probe_job(&self) -> Result<Job, Error> {
        let kind = match self.lane {
            Lane::Editor => "weight_inspect",
            Lane::Worker => "inspect",
            Lane::Download => "hf_download",
        };
        let mut job: Job = serde_json::from_value(json!({
            "id":Uuid::new_v4().to_string(), "kind":kind, "host":self.host, "state":"running",
            "progress":"", "input_ids":[], "options":{}, "cancel_requested":false,
            "has_result":false, "created_at":0, "updated_at":0,
        }))?;
        job.local_edit = self.local_edit;
        job.remote_editor = self.remote_editor;
        Ok(job)
    }
}

pub(crate) fn lane_key(lane: Lane) -> &'static str {
    match lane {
        Lane::Editor => "editor",
        Lane::Worker => "worker",
        Lane::Download => "download",
    }
}

pub(crate) fn job_lane(job: &Job) -> Lane {
    if job.host == crate::backend_hf::ID {
        if job.kind == "hf_download" {
            Lane::Download
        } else {
            Lane::Editor
        }
    } else if job.local_edit || job.remote_editor.is_some() {
        Lane::Editor
    } else {
        Lane::Worker
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// The identity of an installed executable or configuration file.
fn stamp(path: &str) -> Value {
    let meta = Path::new(path).metadata().ok();
    let modified = meta
        .as_ref()
        .and_then(|meta| meta.modified().ok())
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|time| time.as_nanos().to_string());
    json!([path, meta.map(|meta| meta.len()), modified])
}

fn contents(path: &Path) -> Value {
    json!(std::fs::read_to_string(path).ok())
}

fn target(app: &App, host: &Host, lane: Lane, local_edit: bool, editor: Option<Uuid>) -> Target {
    let (identity, scope) = if let Some(generation) = editor {
        (
            json!([
                "editor",
                generation,
                contents(&app.remote_edit.config_for(generation))
            ]),
            generation.to_string(),
        )
    } else if local_edit {
        (
            json!([
                "local",
                app.local_edit.get(&host.id).map(|lane| lane.identity())
            ]),
            "local".into(),
        )
    } else if host.id == crate::backend_hf::ID {
        let backend = app.dispatcher.backend.as_ref();
        let config = match lane {
            Lane::Editor => backend.and_then(|b| b.edit_config.as_deref()),
            _ => backend.map(|b| b.dispatch_config.as_path()),
        };
        (
            json!([
                "backend",
                config.map(contents),
                backend.and_then(|b| b.local_config()["worker"].as_str().map(stamp))
            ]),
            "backend".into(),
        )
    } else if let Some(binding) = &host.provision_binding {
        (json!(["installed", binding]), "worker".into())
    } else {
        let route = app.settings.dispatch_route(&host.id);
        let files: Vec<_> = ["worker", "config"]
            .iter()
            .filter_map(|key| route[*key].as_str().map(stamp))
            .collect();
        (json!(["static", route, files]), "worker".into())
    };
    Target {
        host: host.id.clone(),
        lane,
        local_edit,
        remote_editor: editor,
        binding: crate::settings::binding(&json!([host.id, lane_key(lane), identity])),
        scope,
    }
}

/// The lanes that a host has now.
fn targets(app: &App, host: &Host, policy: &Policy) -> Vec<Target> {
    if host.id == crate::backend_hf::ID {
        let Some(backend) = &app.dispatcher.backend else {
            return Vec::new();
        };
        return backend
            .edit_config
            .iter()
            .map(|_| target(app, host, Lane::Editor, false, None))
            .chain([target(app, host, Lane::Download, false, None)])
            .collect();
    }
    let mut lanes = Vec::new();
    if app.local_edit.get(&host.id).is_some() {
        lanes.push(target(app, host, Lane::Editor, true, None));
    } else if let Some(generation) = verified_editor(&app.dispatcher, &host.id, policy) {
        lanes.push(target(app, host, Lane::Editor, false, Some(generation)));
    }
    lanes.push(target(app, host, Lane::Worker, false, None));
    lanes
}

fn load_evidence(db: &Connection, worker: &str, lane: Lane) -> Result<Evidence, Error> {
    Ok(db
        .query_row(
            "SELECT body FROM infra_lane_evidence WHERE worker=? AND lane=?",
            params![worker, lane_key(lane)],
            |row| row.get::<_, String>(0),
        )
        .optional()?
        .and_then(|body| serde_json::from_str(&body).ok())
        .unwrap_or_default())
}

fn save_evidence(db: &Connection, worker: &str, lane: Lane, row: &Evidence) -> Result<(), Error> {
    db.execute(
        "INSERT INTO infra_lane_evidence(worker,lane,body) VALUES(?,?,?)
         ON CONFLICT(worker,lane) DO UPDATE SET body=excluded.body",
        params![worker, lane_key(lane), serde_json::to_string(row)?],
    )?;
    Ok(())
}

fn record(db: &Connection, target: &Target, model: &str) -> Result<Option<Record>, Error> {
    Ok(db
        .query_row(
            "SELECT body FROM infra_weight_proofs WHERE worker=? AND lane=? AND model=?",
            params![target.host, lane_key(target.lane), model],
            |row| row.get::<_, String>(0),
        )
        .optional()?
        .and_then(|body| serde_json::from_str::<Record>(&body).ok())
        .filter(|row| row.scope == target.scope))
}

fn save_record(
    db: &Connection,
    target: &Target,
    model: &str,
    record: &Record,
) -> Result<(), Error> {
    db.execute(
        "INSERT INTO infra_weight_proofs(worker,lane,model,body) VALUES(?,?,?,?)
         ON CONFLICT(worker,lane,model) DO UPDATE SET body=excluded.body",
        params![
            target.host,
            lane_key(target.lane),
            model,
            serde_json::to_string(record)?
        ],
    )?;
    Ok(())
}

/// The bytes of the source model, for the lane that a job runs on.
fn job_target(app: &App, job: &Job) -> Result<Target, Error> {
    let hosts = app.defined_hosts()?;
    let host = hosts
        .iter()
        .find(|host| host.id == job.host)
        .ok_or("the worker is not configured")?;
    Ok(target(
        app,
        host,
        job_lane(job),
        job.local_edit,
        job.remote_editor,
    ))
}

/// The dispatcher starts these; transfers and cleanup take no settings.
fn takes_settings(kind: &str) -> bool {
    !matches!(
        kind,
        "transfer" | "transfer_preview" | "cache_cleanup" | brewery_worker::weight_spectra::JOB
    )
}

fn raw(overrides: &Overrides) -> Value {
    serde_json::to_value(overrides).unwrap_or_default()
}

impl Evidence {
    /// The failed check of exactly these saved settings, if the worker refused them.
    fn refused(&self, revision: u64, requested: &Value) -> Option<&Failed> {
        self.failed
            .as_ref()
            .filter(|f| f.invalid && f.revision == revision && f.overrides == *requested)
    }

    /// What jobs get while the saved settings are refused: the last verified
    /// settings, or the installation baseline.
    fn fallback(&self) -> Option<(u64, Overrides)> {
        let verified = self.verified.as_ref()?;
        let overrides = serde_json::from_value(verified.overrides.clone()).ok()?;
        Some((verified.revision, overrides))
    }
}

/// The revision and settings that jobs of a lane run with.
fn job_overrides(
    db: &Connection,
    host: &str,
    lane: Lane,
    row: &LaneRow,
) -> Result<(u64, Overrides), Error> {
    let requested = row.parsed()?;
    let evidence = load_evidence(db, host, lane)?;
    if evidence.refused(row.revision, &raw(&requested)).is_none() {
        return Ok((row.revision, requested));
    }
    Ok(evidence
        .fallback()
        .unwrap_or((row.revision, Overrides::default())))
}

/// Whether answers of this host's editor jobs run on the GPU: the device that
/// the worker resolved when it verified the settings that jobs get now, else a
/// chosen device. `None`: these say nothing, and the offline probe of the
/// installed configuration does.
pub(crate) fn editor_answers_on_gpu(app: &App, host: &str) -> Result<Option<bool>, Error> {
    use brewery_worker::device::Device;
    let Some(admin) = &app.admin else {
        return Ok(None);
    };
    let db = admin.db.lock().map_err(|_| "admin storage unavailable")?;
    let row = Policy::load(&db, host)?
        .lanes
        .remove(lane_key(Lane::Editor))
        .unwrap_or_default();
    let (revision, overrides) = job_overrides(&db, host, Lane::Editor, &row)?;
    let resolved = load_evidence(&db, host, Lane::Editor)?
        .verified
        .filter(|v| !v.stale && v.revision == revision && v.overrides == raw(&overrides))
        .and_then(|v| {
            v.effective["values"]["answer_device_resolved"]["value"]
                .as_str()
                .map(Device::of)
        });
    Ok(resolved
        .or(overrides.answer_device)
        .map(|device| device == Device::Gpu))
}

/// The disk reserve that the saved settings give the editor jobs of a host.
pub(crate) fn editor_disk_reserve(app: &App, host: &str) -> Result<Option<u64>, Error> {
    Ok(editor_overrides(app, host)?.disk_reserve_bytes)
}

/// The settings that the editor jobs of a host get now.
fn editor_overrides(app: &App, host: &str) -> Result<Overrides, Error> {
    let Some(admin) = &app.admin else {
        return Ok(Overrides::default());
    };
    let db = admin.db.lock().map_err(|_| "admin storage unavailable")?;
    let row = Policy::load(&db, host)?
        .lanes
        .remove(lane_key(Lane::Editor))
        .unwrap_or_default();
    Ok(job_overrides(&db, host, Lane::Editor, &row)?.1)
}

/// Whether a saved directory list holds this path. The list is the full list
/// of the lane, so a path outside it is not readable.
fn listed(directories: &[PathBuf], path: &Path) -> bool {
    path.components()
        .all(|part| part != std::path::Component::ParentDir)
        && directories.iter().any(|root| path.starts_with(root))
}

/// A Library entry that the operator registered for a weight editor. Job
/// outputs are not in a model directory, and the editor reads them anyway.
fn needs_directory(model: &Model) -> bool {
    model.job_id.is_none() && matches!(model.kind.as_str(), "gguf" | "hf" | "safetensors" | "hgn")
}

/// The envelope that a job must run with. `None`: the job takes the path
/// without settings, so that an older worker stays usable.
///
/// The caller holds the store lock.
pub(crate) fn snapshot(
    app: &App,
    store: &Store,
    job: &Job,
    envelope: &Envelope,
) -> Result<Option<Settings>, Error> {
    let Some(admin) = &app.admin else {
        return Ok(None);
    };
    if !takes_settings(&job.kind) {
        return Ok(None);
    }
    let lane = job_lane(job);
    let db = admin.db.lock().map_err(|_| "admin storage unavailable")?;
    let row = Policy::load(&db, &job.host)?
        .lanes
        .remove(lane_key(lane))
        .unwrap_or_default();
    let (revision, overrides) = job_overrides(&db, &job.host, lane, &row)?;
    if let Some(directories) = &overrides.directories
        && (crate::weights::is_kind(&job.kind) || job.kind == PREPARE)
        && let Some(input) = envelope.inputs.first()
        && let Some(model) = store.model(&input.id)?
        && needs_directory(&model)
        && !listed(directories, Path::new(&model.path))
    {
        return Err(format!(
            "The model {} is outside the model directories of this weight editor. \
             Add its folder in the worker settings.",
            model.name
        )
        .into());
    }
    let reads = crate::weights::is_kind(&job.kind)
        && envelope
            .inputs
            .first()
            .is_some_and(|input| crate::weights::is_safetensors(&input.kind));
    if overrides.is_empty() && !reads && job.kind != PREPARE {
        return Ok(None);
    }
    let target = job_target(app, job)?;
    let proof = match envelope.inputs.first().filter(|_| reads) {
        Some(input) => record(&db, &target, &input.id)?
            .filter(|row| !row.changed && row.model_path == input.path)
            .map(|row| Proof {
                bundle_sha256: row.result.bundle_sha256,
                index_sha256: row.result.index_sha256,
            }),
        None => None,
    };
    if overrides.is_empty() && proof.is_none() && job.kind != PREPARE {
        return Ok(None);
    }
    Ok(Some(Settings::new(
        lane,
        revision,
        target.binding,
        overrides,
        proof,
    )?))
}

/// Keep the receipt of a finished preparation. An error fails the job.
pub(crate) fn store_record(
    app: &App,
    job: &Job,
    envelope: &Envelope,
    result: Option<&serde_json::Map<String, Value>>,
) -> Result<(), Error> {
    let result: Prepared = serde_json::from_value(Value::Object(
        result.cloned().ok_or("The worker returned no receipt")?,
    ))?;
    if result.kind != PREPARE
        || result.basis != "operator_local"
        || !brewery_worker::is_digest(&result.bundle_sha256)
        || !brewery_worker::is_digest(&result.index_sha256)
    {
        return Err("The worker did not return a weight preparation receipt".into());
    }
    let input = envelope.inputs.first().ok_or("the job has no input")?;
    let target = job_target(app, job)?;
    let admin = app.admin.as_ref().ok_or("administration unavailable")?;
    let db = admin.db.lock().map_err(|_| "admin storage unavailable")?;
    save_record(
        &db,
        &target,
        &input.id,
        &Record {
            scope: target.scope.clone(),
            model_path: input.path.clone(),
            result,
            changed: false,
        },
    )?;
    admin.bump_epoch();
    Ok(())
}

pub(crate) fn source_changed(
    app: &App,
    job: &Job,
    envelope: &Envelope,
    proof: &Proof,
) -> Result<(), Error> {
    let (Some(admin), Some(input)) = (&app.admin, envelope.inputs.first()) else {
        return Ok(());
    };
    let target = job_target(app, job)?;
    let db = admin.db.lock().map_err(|_| "admin storage unavailable")?;
    // A newer preparation can have replaced the record that the job used.
    if let Some(mut row) = record(&db, &target, &input.id)?
        .filter(|row| row.result.bundle_sha256 == proof.bundle_sha256)
    {
        row.changed = true;
        save_record(&db, &target, &input.id, &row)?;
        admin.bump_epoch();
    }
    Ok(())
}

/// Offer the editor formats and runtime that the saved settings switch.
pub(super) fn apply_formats(db: &Connection, host: &mut Host, lanes: &BTreeMap<String, LaneRow>) {
    if let Some(row) = lanes.get(lane_key(Lane::Editor))
        && let Ok((_, overrides)) = job_overrides(db, &host.id, Lane::Editor, row)
    {
        switch_formats(host, &overrides);
    }
}

pub(crate) fn switch_formats(host: &mut Host, overrides: &Overrides) {
    if !host.local_edit && host.remote_editor.is_none() && host.id != crate::backend_hf::ID {
        return;
    }
    let formats = overrides.formats.unwrap_or_default();
    for (cap, value) in [
        ("weight_visual", formats.visual),
        ("weight_packed", formats.packed),
        ("weight_hgn", formats.hgn),
        ("weight_safetensors", formats.safetensors),
    ] {
        match value {
            Some(true) => {
                host.capabilities.insert(cap.into(), true);
                host.reasons.remove(cap);
            }
            Some(false) => {
                host.capabilities.insert(cap.into(), false);
                host.reasons
                    .insert(cap.into(), "Disabled in the worker settings".into());
            }
            None => {}
        }
    }
    // An SSH worker has no installation entry that could declare this runtime.
    let runtime = brewery_worker::worker_settings::ToolId::Qwen4DirectionRuntime;
    if host.remote_editor.is_some()
        && overrides
            .tools
            .as_ref()
            .is_some_and(|tools| tools.contains_key(&runtime))
    {
        let cap = brewery_worker::qwen4_direction::CAPABILITY;
        host.capabilities.insert(cap.into(), true);
        host.reasons.remove(cap);
    }
}

/// A refused settings request with its stable code.
pub(super) struct Fail {
    status: StatusCode,
    code: &'static str,
    message: String,
    field: Option<String>,
}

impl Fail {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            field: None,
        }
    }

    fn conflict(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, code, message)
    }

    fn setting(field: impl Into<String>, reason: impl Into<String>) -> Self {
        let field = field.into();
        let mut fail = Self::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_setting",
            format!("{field}: {}", reason.into()),
        );
        fail.field = Some(field);
        fail
    }

    fn not_found(message: &str) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", message)
    }

    fn storage(error: impl std::fmt::Display) -> Self {
        ApiError::storage(error).into()
    }
}

impl From<ApiError> for Fail {
    fn from(error: ApiError) -> Self {
        let code = match error.0 {
            StatusCode::SERVICE_UNAVAILABLE => "worker_unavailable",
            StatusCode::CONFLICT => "conflict",
            StatusCode::NOT_FOUND => "not_found",
            StatusCode::INTERNAL_SERVER_ERROR => "internal_error",
            _ => "invalid_request",
        };
        Self::new(error.0, code, error.1)
    }
}

impl IntoResponse for Fail {
    fn into_response(self) -> Response {
        let mut body = json!({"error":self.message,"code":self.code});
        if let Some(field) = self.field {
            body["field"] = json!(field);
        }
        (self.status, [("brewery-error", "1")], Json(body)).into_response()
    }
}

struct Selected {
    target: Target,
    row: LaneRow,
}

/// The lane that a request names, at the revision that the operator saw.
fn select(app: &App, admin: &Admin, id: &str, lane: Lane) -> Result<Selected, Fail> {
    let hosts = app.defined_hosts().map_err(Fail::storage)?;
    let host = hosts
        .iter()
        .find(|host| host.id == id)
        .ok_or_else(|| Fail::not_found("Unknown defined worker"))?;
    let db = admin.db.lock().map_err(Fail::storage)?;
    let mut policy = Policy::load(&db, id).map_err(Fail::storage)?;
    let target = targets(app, host, &policy)
        .into_iter()
        .find(|target| target.lane == lane)
        .ok_or_else(|| Fail::not_found("This worker has no such lane"))?;
    let row = policy.lanes.remove(lane_key(lane)).unwrap_or_default();
    Ok(Selected { target, row })
}

fn check_revision(row: &LaneRow, revision: u64) -> Result<(), Fail> {
    if row.revision != revision {
        return Err(Fail::conflict(
            "revision_conflict",
            "The settings of this lane changed; load them again",
        ));
    }
    Ok(())
}

/// Refuse what the fixed ranges, the lane or explicit controller limits forbid.
fn check_overrides(app: &App, target: &Target, overrides: &Overrides) -> Result<(), Fail> {
    overrides
        .validate()
        .map_err(|error| Fail::setting(error.field, error.reason))?;
    if overrides
        .tools
        .as_ref()
        .is_some_and(|tools| tools.contains_key(&ToolId::GgufSafetensors))
    {
        return Err(Fail::setting("tools.gguf_safetensors", SWITCH));
    }
    if overrides.directories.is_some()
        && let Some(reason) = target.no_directories()
    {
        return Err(Fail::setting("directories", reason));
    }
    let Some(bounds) = app.settings.explicit_bounds(&target.host) else {
        return Ok(());
    };
    for (field, value, range) in [
        (
            "cpu_threads",
            overrides.cpu_threads.map(u64::from),
            bounds.cpu_threads,
        ),
        (
            "concurrency",
            overrides.concurrency.map(u64::from),
            bounds.concurrency,
        ),
        (
            "min_free_ram_bytes",
            overrides.min_free_ram_bytes,
            bounds.min_free_ram_bytes,
        ),
        (
            "disk_reserve_bytes",
            overrides.disk_reserve_bytes,
            bounds.disk_reserve_bytes,
        ),
    ] {
        if let (Some(value), Some(range)) = (value, range)
            && !(range.min..=range.max).contains(&value)
        {
            return Err(Fail::setting(
                field,
                format!(
                    "the installation limits it to {} through {}",
                    range.min, range.max
                ),
            ));
        }
    }
    Ok(())
}

/// What one check found.
enum Outcome {
    Verified(Value),
    /// The worker answered, but a requested tool or folder is not usable.
    Refused(String, Value),
    Failed(String),
    /// The worker refused the settings themselves.
    Invalid(String),
    Unsupported(String),
}

async fn check(app: &App, target: &Target, revision: u64, overrides: &Overrides) -> Outcome {
    let settings = Settings::new(
        target.lane,
        revision,
        target.binding.clone(),
        overrides.clone(),
        None,
    );
    let (settings, job) = match (settings, target.probe_job()) {
        (Ok(settings), Ok(job)) => (settings, job),
        (Err(error), _) => return Outcome::Failed(error.to_string()),
        (_, Err(error)) => return Outcome::Failed(error.to_string()),
    };
    match app.dispatcher.worker_protocol(&job).await {
        Some(protocol) if protocol < SETTINGS_PROTOCOL => {
            return Outcome::Unsupported(
                "The worker is too old for settings. Update the worker.".into(),
            );
        }
        Some(_) => {}
        None => return Outcome::Failed("The worker does not answer".into()),
    }
    let reply: ProbeReply = match app
        .dispatcher
        .settings_probe(&job, &settings, CHECK_LIMIT)
        .await
    {
        Ok(reply) => reply,
        Err(error) => {
            let text = error.to_string();
            return if [
                "invalid dispatcher action",
                "unknown variant `settings_probe`",
                "usage: brewery-dispatch",
                "not implemented",
            ]
            .iter()
            .any(|old| text.contains(old))
            {
                Outcome::Unsupported(
                    "The dispatcher or worker is too old for settings. Update it.".into(),
                )
            } else if crate::dispatch::refused(&error) {
                let reason = text.split_once("exit status: 2: ").map(|(_, r)| r.into());
                Outcome::Invalid(reason.unwrap_or(text))
            } else {
                Outcome::Failed(text)
            };
        }
    };
    if reply.digest != settings.digest {
        return Outcome::Failed("The worker checked different settings".into());
    }
    let mut problems = Vec::new();
    for (id, state) in &reply.effective.tools {
        if !state.ok && overrides.tools.as_ref().is_some_and(|t| t.contains_key(id)) {
            problems.push(format!(
                "{}: {}",
                wire::tool_name(*id),
                state.reason.as_deref().unwrap_or("not usable")
            ));
        }
    }
    for state in &reply.effective.directories {
        if !state.ok
            && overrides
                .directories
                .as_ref()
                .is_some_and(|d| d.contains(&state.path))
        {
            problems.push(format!(
                "{}: {}",
                state.path.display(),
                state.reason.as_deref().unwrap_or("not usable")
            ));
        }
    }
    let effective = serde_json::to_value(&reply.effective).unwrap_or(Value::Null);
    if problems.is_empty() {
        Outcome::Verified(effective)
    } else {
        Outcome::Refused(problems.join("; "), effective)
    }
}

fn sentence(text: &str) -> String {
    format!("{}.", text.trim_end_matches('.'))
}

fn bounded(mut text: String) -> String {
    text.truncate(text.floor_char_boundary(2048));
    text
}

/// Run a check in the background. A draft changes no stored evidence.
/// `idle`: do nothing while a check or an update of the lane runs.
fn start_check(
    app: Arc<App>,
    target: Target,
    revision: u64,
    overrides: Overrides,
    draft: bool,
    idle: bool,
) -> Result<Option<tokio::task::JoinHandle<()>>, Fail> {
    let admin = app
        .admin
        .as_ref()
        .ok_or_else(|| Fail::storage("no admin"))?;
    let key = (target.host.clone(), lane_key(target.lane));
    let token = {
        let mut memory = admin.lanes.lock().map_err(Fail::storage)?;
        if idle && (memory.checks.contains_key(&key) || memory.updates.contains(&key)) {
            return Ok(None);
        }
        memory.sequence += 1;
        let token = memory.sequence;
        if draft {
            memory.drafts.insert(
                key.clone(),
                (token, json!({"overrides":overrides,"status":"checking"})),
            );
        } else {
            memory.checks.insert(key.clone(), token);
        }
        token
    };
    app.hosts_changed(&target.host);
    Ok(Some(tokio::spawn(async move {
        let outcome = check(&app, &target, revision, &overrides).await;
        let Some(admin) = &app.admin else { return };
        let checked_at_ms = now_ms();
        if draft {
            let mut value = json!({"overrides":overrides,"checked_at_ms":checked_at_ms});
            let (status, reason, effective) = match outcome {
                Outcome::Verified(effective) => ("verified", None, Some(effective)),
                Outcome::Refused(reason, effective) => ("failed", Some(reason), Some(effective)),
                Outcome::Failed(reason) | Outcome::Invalid(reason) => {
                    ("failed", Some(reason), None)
                }
                Outcome::Unsupported(reason) => ("unsupported", Some(reason), None),
            };
            value["status"] = json!(status);
            if let Some(reason) = reason {
                value["reason"] = json!(bounded(reason));
            }
            if let Some(effective) = effective {
                value["effective"] = effective;
            }
            if let Ok(mut memory) = admin.lanes.lock()
                && memory.drafts.get(&key).is_some_and(|d| d.0 == token)
            {
                memory.drafts.insert(key, (token, value));
            }
        } else {
            let saved = (|| -> Result<(), Error> {
                let db = admin.db.lock().map_err(|_| "admin storage unavailable")?;
                if admin
                    .lanes
                    .lock()
                    .map_err(|_| "lane state")?
                    .checks
                    .get(&key)
                    != Some(&token)
                {
                    return Ok(());
                }
                let mut evidence = load_evidence(&db, &target.host, target.lane)?;
                let failure = |error: String, unsupported, invalid| Failed {
                    revision,
                    binding: target.binding.clone(),
                    checked_at_ms,
                    error: bounded(error),
                    unsupported,
                    overrides: raw(&overrides),
                    invalid,
                };
                match outcome {
                    Outcome::Verified(effective) => {
                        evidence.verified = Some(Verified {
                            revision,
                            binding: target.binding.clone(),
                            checked_at_ms,
                            effective,
                            overrides: raw(&overrides),
                            stale: false,
                        });
                        evidence.failed = None;
                    }
                    Outcome::Refused(error, _) | Outcome::Invalid(error) => {
                        evidence.failed = Some(failure(error, false, true));
                    }
                    Outcome::Failed(error) => {
                        // An unreachable worker says nothing about the settings.
                        let refused = evidence.refused(revision, &raw(&overrides)).is_some();
                        evidence.failed = Some(failure(error, false, refused));
                    }
                    Outcome::Unsupported(error) => {
                        evidence.failed = Some(failure(error, true, false));
                    }
                }
                save_evidence(&db, &target.host, target.lane, &evidence)?;
                admin.bump_epoch();
                admin
                    .lanes
                    .lock()
                    .map_err(|_| "lane state")?
                    .checks
                    .remove(&key);
                Ok(())
            })();
            if let Err(error) = saved {
                eprintln!("Could not record a worker check: {error}");
            }
        }
        app.hosts_changed(&target.host);
    })))
}

/// Check the saved settings of a lane.
fn recheck(app: &Arc<App>, host: &str, lane: Lane, idle: bool) {
    let Some(admin) = &app.admin else { return };
    let Ok(Selected { target, row }) = select(app, admin, host, lane) else {
        return;
    };
    let Ok(overrides) = row.parsed() else { return };
    if start_check(app.clone(), target, row.revision, overrides, false, idle).is_err() {
        eprintln!("Could not start a worker check");
    }
}

/// The settings page asks: check each lane that has no check or an old one.
pub(super) fn refresh(app: &Arc<App>) {
    let Some(admin) = &app.admin else { return };
    let Ok(hosts) = app.defined_hosts() else {
        return;
    };
    let old = now_ms().saturating_sub(EVIDENCE_AGE_MS);
    for host in &hosts {
        let due: Vec<Lane> = {
            let Ok(db) = admin.db.lock() else { return };
            let Ok(policy) = Policy::load(&db, &host.id) else {
                continue;
            };
            targets(app, host, &policy)
                .into_iter()
                .filter(|target| {
                    load_evidence(&db, &host.id, target.lane).is_ok_and(|evidence| {
                        let verified = evidence.verified.map(|v| v.checked_at_ms);
                        let failed = evidence.failed.map(|f| f.checked_at_ms);
                        verified.max(failed).is_none_or(|at| at < old)
                    })
                })
                .map(|target| target.lane)
                .collect()
        };
        for lane in due {
            recheck(app, &host.id, lane, true);
        }
    }
}

/// The verified result no longer describes the installed worker. With a
/// `build`, only a different executable makes it stale.
fn mark_stale(admin: &Admin, host: &str, lane: Lane, build: Option<&str>) -> bool {
    let marked = (|| -> Result<bool, Error> {
        let db = admin.db.lock().map_err(|_| "admin storage unavailable")?;
        let mut evidence = load_evidence(&db, host, lane)?;
        let Some(verified) = &mut evidence.verified else {
            return Ok(false);
        };
        if build.is_some_and(|build| {
            verified.stale || verified.effective["worker_build"].as_str() == Some(build)
        }) {
            return Ok(false);
        }
        verified.stale = true;
        // Refused settings stay away from jobs until the next check.
        evidence.failed = evidence.failed.filter(|failed| failed.invalid);
        save_evidence(&db, host, lane, &evidence)?;
        admin.bump_epoch();
        Ok(true)
    })();
    marked.unwrap_or_else(|error| {
        eprintln!("Could not mark a worker check as stale: {error}");
        false
    })
}

/// A configured start reports the running executable. The controller cannot
/// see the files of an SSH worker, so this shows that they changed.
pub(crate) fn observed_build(app: &Arc<App>, job: &Job, build: &str) {
    let lane = job_lane(job);
    if app
        .admin
        .as_ref()
        .is_some_and(|admin| mark_stale(admin, &job.host, lane, Some(build)))
    {
        app.hosts_changed(&job.host);
        recheck(app, &job.host, lane, true);
    }
}

async fn reply(app: &App) -> Result<Response, Fail> {
    let admin = app
        .admin
        .as_ref()
        .ok_or_else(|| Fail::storage("no admin"))?;
    let view = admin.view(app).await.map_err(Fail::storage)?;
    Ok(Json(view).into_response())
}

/// `set_worker_settings` and `probe_worker_settings`.
pub(super) async fn configure(
    app: Arc<App>,
    worker: &str,
    lane: Lane,
    revision: u64,
    overrides: Option<Overrides>,
    save: bool,
    audit: Value,
) -> Result<Response, Fail> {
    let admin = app
        .admin
        .as_ref()
        .ok_or_else(|| Fail::storage("no admin"))?;
    let (target, revision, overrides, draft) = crate::blocking(|| -> Result<_, Fail> {
        // Serialize against allocation, which snapshots the saved settings.
        let _store = app.store.lock().map_err(Fail::storage)?;
        let Selected { target, row } = select(&app, admin, worker, lane)?;
        check_revision(&row, revision)?;
        if let Some(overrides) = &overrides {
            check_overrides(&app, &target, overrides)?;
        }
        match overrides {
            Some(overrides) if save => {
                let mut db = admin.db.lock().map_err(Fail::storage)?;
                let tx = db.transaction().map_err(Fail::storage)?;
                let mut policy = Policy::load(&tx, worker).map_err(Fail::storage)?;
                let next = revision.checked_add(1).ok_or_else(|| {
                    Fail::conflict("revision_conflict", "Settings revision limit reached")
                })?;
                policy.lanes.insert(
                    lane_key(lane).into(),
                    LaneRow {
                        revision: next,
                        overrides: serde_json::to_value(&overrides).map_err(Fail::storage)?,
                    },
                );
                policy.save(&tx, worker).map_err(Fail::storage)?;
                // A save supersedes an older draft.
                admin
                    .lanes
                    .lock()
                    .map_err(Fail::storage)?
                    .drafts
                    .remove(&(worker.to_owned(), lane_key(lane)));
                record_audit(&tx, &audit, "applied")
                    .map_err(|_| Fail::storage("audit unavailable"))?;
                tx.commit().map_err(Fail::storage)?;
                admin.bump_epoch();
                Ok((target, next, overrides, false))
            }
            Some(draft) => Ok((target, revision, draft, true)),
            None => Ok((
                target,
                revision,
                row.parsed()
                    .map_err(|reason| Fail::setting("overrides", reason))?,
                false,
            )),
        }
    })?;
    if let Some(running) = start_check(app.clone(), target, revision, overrides, draft, false)? {
        let _ = tokio::time::timeout(WAIT, running).await;
    }
    reply(&app).await
}

/// `update_worker` and `rollback_worker`.
pub(super) async fn update(
    app: Arc<App>,
    worker: &str,
    lane: Lane,
    revision: u64,
    rollback: bool,
    audit: Value,
) -> Result<Response, Fail> {
    let admin = app
        .admin
        .as_ref()
        .ok_or_else(|| Fail::storage("no admin"))?;
    let key = (worker.to_owned(), lane_key(lane));
    let target = crate::blocking(|| {
        let store = app.store.lock().map_err(Fail::storage)?;
        let Selected { target, row } = select(&app, admin, worker, lane)?;
        check_revision(&row, revision)?;
        let installed = target.lane == Lane::Worker
            && app
                .defined_hosts()
                .map_err(Fail::storage)?
                .iter()
                .any(|host| host.id == worker && host.provision_binding.is_some());
        if target.remote_editor.is_none() && !installed {
            return Err(Fail::conflict(
                "conflict",
                "Only an installed SSH worker or a remote editor can be updated here",
            ));
        }
        if store.ssh_host_in_use(worker).map_err(Fail::storage)? {
            return Err(Fail::conflict(
                "worker_busy",
                "This worker has queued or running jobs",
            ));
        }
        if !admin
            .lanes
            .lock()
            .map_err(Fail::storage)?
            .updates
            .insert(key.clone())
        {
            return Err(Fail::conflict(
                "worker_busy",
                "An update is already running",
            ));
        }
        admin
            .lanes
            .lock()
            .map_err(Fail::storage)?
            .update_errors
            .remove(&key);
        Ok(target)
    })?;
    let task = {
        let app = app.clone();
        tokio::spawn(async move {
            let dispatch = &app.dispatcher.command;
            let (store, host) = (&app.store, target.host.as_str());
            let result = if target.remote_editor.is_some() {
                update_editor(&app, host, rollback).await
            } else if rollback {
                app.ssh_hosts.rollback(store, dispatch, host).await
            } else {
                app.ssh_hosts.update(store, dispatch, host).await
            };
            let Some(admin) = &app.admin else {
                return result;
            };
            if let Ok(db) = admin.db.lock() {
                let outcome = if result.is_ok() { "applied" } else { "failed" };
                if record_audit(&db, &audit, outcome).is_err() {
                    eprintln!("Could not record a worker update");
                }
            }
            if let Ok(mut memory) = admin.lanes.lock() {
                memory.updates.remove(&key);
                if let Err(error) = &result {
                    let change = if rollback { "rollback" } else { "update" };
                    let reason = format!("The last {change} failed: {}", error.1);
                    memory.update_errors.insert(key, bounded(reason));
                }
            }
            if result.is_ok() {
                // The installation changed: verify the settings on it. The
                // saved settings and preparation records stay.
                mark_stale(admin, host, target.lane, None);
                app.model_availability.invalidate(host);
                recheck(&app, host, target.lane, false);
            }
            app.hosts_changed(&target.host);
            result
        })
    };
    if let Ok(done) = tokio::time::timeout(UPDATE_WAIT, task).await
        && let Err(error) = done.map_err(Fail::storage)?
    {
        return Err(if error.1 == WORKER_BUSY {
            Fail::conflict("worker_busy", error.1)
        } else {
            error.into()
        });
    }
    reply(&app).await
}

async fn update_editor(app: &App, host: &str, rollback: bool) -> Result<UpdateReport, ApiError> {
    let receipt = crate::blocking(|| {
        let admin = app
            .admin
            .as_ref()
            .ok_or_else(|| ApiError::storage("no admin"))?;
        let db = admin.db.lock().map_err(ApiError::storage)?;
        Policy::load(&db, host)
            .map_err(ApiError::storage)?
            .remote_editor
            .ok_or_else(|| ApiError(StatusCode::CONFLICT, "Set up the editor first".into()))
    })?;
    let transport = app.ssh_hosts.editor_transport(host);
    let (store, dispatch) = (&app.store, &app.dispatcher.command);
    let editors = &app.remote_edit;
    if rollback {
        editors
            .rollback(store, dispatch, host, &receipt, transport.as_ref())
            .await
    } else {
        editors
            .update(store, dispatch, host, &receipt, transport.as_ref())
            .await
    }
}

/// True while an update replaces the executables of this job's lane.
pub(crate) fn updating(app: &App, job: &Job) -> bool {
    app.admin.as_ref().is_some_and(|admin| {
        admin.lanes.lock().is_ok_and(|memory| {
            memory
                .updates
                .contains(&(job.host.clone(), lane_key(job_lane(job))))
        })
    })
}

/// The pool slots that the saved settings of the main worker allow.
pub(crate) fn concurrency(app: &App, host: &str) -> Option<u64> {
    let db = app.admin.as_ref()?.db.lock().ok()?;
    let row = Policy::load(&db, host)
        .ok()?
        .lanes
        .remove(lane_key(Lane::Worker))?;
    let (_, overrides) = job_overrides(&db, host, Lane::Worker, &row).ok()?;
    overrides.concurrency.map(u64::from)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WeightPrepare {
    worker: String,
    lane: Lane,
    model_id: Uuid,
}

pub(super) async fn weight_prepare(
    State(app): State<Arc<App>>,
    payload: Result<Json<WeightPrepare>, JsonRejection>,
) -> Response {
    match prepare(app, payload).await {
        Ok(job) => (StatusCode::ACCEPTED, Json(json!({"job_id":job}))).into_response(),
        Err(fail) => fail.into_response(),
    }
}

async fn prepare(
    app: Arc<App>,
    payload: Result<Json<WeightPrepare>, JsonRejection>,
) -> Result<String, Fail> {
    let WeightPrepare {
        worker,
        lane,
        model_id,
    } = crate::web::read(payload)?;
    let admin = app.admin.as_ref().ok_or_else(|| {
        Fail::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "worker_unavailable",
            "Infrastructure administration is not configured",
        )
    })?;
    if lane == Lane::Download {
        return Err(Fail::not_found("This lane does not read weights"));
    }
    let Selected { target, .. } = crate::blocking(|| select(&app, admin, &worker, lane))?;
    let probe = target.probe_job().map_err(Fail::storage)?;
    match tokio::time::timeout(PROTOCOL_WAIT, app.dispatcher.worker_protocol(&probe)).await {
        Ok(Some(protocol)) if protocol >= SETTINGS_PROTOCOL => {}
        Ok(Some(_)) => {
            return Err(Fail::conflict(
                "worker_update_required",
                "The worker is too old to prepare weights. Update the worker.",
            ));
        }
        _ => {
            return Err(Fail::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "worker_unavailable",
                "The worker does not answer",
            ));
        }
    }
    crate::blocking(|| {
        let store = app.store.lock().map_err(Fail::storage)?;
        let model = store
            .model(&model_id.to_string())
            .map_err(Fail::storage)?
            .filter(|model| model.host == worker)
            .ok_or_else(|| Fail::not_found("Unknown model of this worker"))?;
        if !crate::weights::is_safetensors(&model.kind) {
            return Err(Fail::new(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                "Only an hf or safetensors model can be prepared",
            ));
        }
        let tx = store.submission_transaction().map_err(Fail::storage)?;
        if let Some(job) = active(&store, &target, &model.id)? {
            return Ok(job);
        }
        let mut job = target.probe_job().map_err(Fail::storage)?;
        job.kind = PREPARE.into();
        job.state = JobState::Queued;
        job.progress = "Queued".into();
        job.input_ids = vec![model.id.clone()];
        job.created_at = now_ms();
        job.updated_at = job.created_at;
        let envelope: Envelope = serde_json::from_value(json!({
            "kind":PREPARE, "inputs":[model], "options":{},
        }))
        .map_err(Fail::storage)?;
        let hosts = app.effective_hosts().map_err(Fail::storage)?;
        if crate::domain::candidates(&job, &envelope, &hosts).is_empty() {
            return Err(Fail::conflict(
                "conflict",
                "This lane cannot read this model now. Check the weight editor and the worker.",
            ));
        }
        if job.local_edit {
            job.directory_revision = app
                .editor_grants(&job, &envelope)
                .map_err(Fail::storage)?
                .ok_or_else(|| {
                    Fail::conflict(
                        "conflict",
                        "A model directory is not authorized for this editor",
                    )
                })?
                .revision;
        }
        Store::enqueue(&tx, &job, &envelope, None).map_err(Fail::storage)?;
        tx.commit().map_err(Fail::storage)?;
        Ok(job.id)
    })
}

/// An active preparation of the same source on the same lane.
fn active(store: &Store, target: &Target, model: &str) -> Result<Option<String>, Fail> {
    for state in [JobState::Running, JobState::Queued] {
        let found = store
            .by_state(state)
            .map_err(Fail::storage)?
            .into_iter()
            .find(|job| {
                job.kind == PREPARE
                    && !job.cancel_requested
                    && job.host == target.host
                    && job.local_edit == target.local_edit
                    && job.remote_editor == target.remote_editor
                    && job.input_ids == [model]
            });
        if let Some(job) = found {
            return Ok(Some(job.id));
        }
    }
    Ok(None)
}

/// Settings that the installation fixes, shown read-only.
const INSTALLATION: &[(&str, &str)] = &[
    (
        "root",
        "private state location; a change means a new installation",
    ),
    ("indexed_scratch_root", "private state location"),
    ("weight_editor_host", "installation identity"),
    (
        "ssh_identity",
        "SSH identity of this worker; define a new host to change it",
    ),
    ("host_key", "pinned SSH host key"),
    ("forced_command", "limits of the SSH forced command"),
    ("runtime_pins", "mandated runtime pins of the installation"),
    ("BREWERY_HALOGEN_IMAGE_ID", "mandated runtime pin"),
    ("BREWERY_LIVE_DAEMON_SOCKET", "host-provisioned transport"),
    ("BREWERY_LIVE_DAEMON_TOKEN_PATH", "credential path"),
    ("BREWERY_LIVE_PROBE_IMAGE_ID", "mandated runtime pin"),
    (
        "BREWERY_LIVE_ALLOWED_CONTAINER_PREFIX",
        "host operator policy",
    ),
    (
        "offline_system_libraries",
        "exact loader and library files that the installation pins in its worker configuration",
    ),
    ("trust_roots", "trust roots of the installation"),
];

const SWITCH: &str = "This is an installation switch, not a tool.";

fn fields(app: &App, target: &Target, effective: Option<&Value>) -> Vec<Value> {
    let supported: Option<BTreeSet<&str>> = effective
        .and_then(|e| e["supported"].as_array())
        .map(|list| list.iter().filter_map(Value::as_str).collect());
    let explicit = app
        .settings
        .explicit_bounds(&target.host)
        .and_then(|bounds| serde_json::to_value(bounds).ok())
        .unwrap_or_default();
    let mut rows = Vec::new();
    let mut add = |name: &str, group: &str, reason: Option<&str>| {
        let mut row = json!({"name":name,"group":group,"editable":reason.is_none()});
        if let Some(reason) = reason {
            row["reason"] = json!(reason);
        }
        rows.push(row);
        rows.len() - 1
    };
    let unsupported = |name: &str| {
        supported
            .as_ref()
            .filter(|supported| !supported.contains(name))
            .map(|_| "This worker does not support it.")
    };
    let download = target.lane == Lane::Download;
    if !download {
        for name in [
            "formats.visual",
            "formats.packed",
            "formats.hgn",
            "formats.safetensors",
        ] {
            add(name, "formats", unsupported(name));
        }
    }
    if !download {
        add("answer_device", "resources", unsupported("answer_device"));
        add("gpu_libraries", "resources", unsupported("gpu_libraries"));
        add(
            "live_isolated_enabled",
            "limits",
            unsupported("live_isolated_enabled"),
        );
    }
    let mut numbers = Vec::new();
    let live_numbers = if !download {
        &[
            ("live_lease_ttl_secs", "limits", "seconds", 15, 600),
            ("live_max_edit_bytes", "limits", "bytes", 4096, 268_435_456),
            ("live_random_controls_default", "limits", "controls", 3, 20),
            ("live_drain_timeout_secs", "limits", "seconds", 1, 120),
        ][..]
    } else {
        &[]
    };
    for &(name, group, unit, min, max) in [
        ("cpu_threads", "resources", "threads", 1, 64),
        ("concurrency", "resources", "jobs", 1, 16),
        ("min_free_ram_bytes", "resources", "bytes", 0, 16 << 40),
        ("disk_reserve_bytes", "resources", "bytes", 0, 1 << 50),
        ("verify_bytes", "limits", "bytes", 1, wire::MAX_VERIFY_BYTES),
        ("answer_cache_bytes", "limits", "bytes", 1 << 20, 1 << 40),
        ("answer_cache_days", "limits", "days", 1, 3650),
        (
            "engine_deadline_secs",
            "limits",
            "seconds",
            1,
            wire::MAX_SECONDS,
        ),
        (
            "engine_stall_secs",
            "limits",
            "seconds",
            1,
            wire::MAX_SECONDS,
        ),
        (
            "engine_log_cap_bytes",
            "limits",
            "bytes",
            wire::MIN_LOG_BYTES,
            wire::MAX_LOG_BYTES,
        ),
    ]
    .iter()
    .chain(live_numbers.iter())
    {
        let index = add(name, group, unsupported(name));
        // The worker reports the limits of the machine or the installation;
        // explicit controller limits also apply.
        let mut range: (u64, u64) = (min, max);
        for limit in [effective.map(|e| &e["bounds"][name]), Some(&explicit[name])]
            .into_iter()
            .flatten()
        {
            if let (Some(low), Some(high)) = (limit["min"].as_u64(), limit["max"].as_u64()) {
                range = (range.0.max(low), range.1.min(high));
            }
        }
        numbers.push((index, unit, range));
    }
    add(
        "directories",
        "directories",
        target
            .no_directories()
            .or_else(|| unsupported("directories")),
    );
    for &id in ToolId::ALL {
        if download && id != ToolId::Hfr {
            continue;
        }
        let name = wire::tool_name(id);
        // Only the worker knows which tools its role allows.
        let reason = if id == ToolId::GgufSafetensors {
            Some(SWITCH)
        } else if id == ToolId::Admission && target.host == crate::backend_hf::ID {
            Some("The editor of downloaded files takes no admission tool.")
        } else if supported.is_none() {
            Some("Check this worker to see its tools")
        } else {
            unsupported(&name).map(|_| "This worker installation does not use or allow this tool.")
        };
        add(&name, "tools", reason);
    }
    for (name, reason) in INSTALLATION {
        add(name, "installation", Some(reason));
    }
    for (index, unit, (min, max)) in numbers {
        rows[index]["unit"] = json!(unit);
        rows[index]["min"] = json!(min);
        rows[index]["max"] = json!(max);
    }
    rows
}

/// The registered models that a directory list of this lane leaves out.
fn outside_models(
    models: &[Model],
    target: &Target,
    directories: Option<&[PathBuf]>,
) -> Vec<String> {
    let Some(directories) = directories.filter(|_| target.no_directories().is_none()) else {
        return Vec::new();
    };
    models
        .iter()
        .filter(|model| {
            model.host == target.host
                && needs_directory(model)
                && !listed(directories, Path::new(&model.path))
        })
        .map(|model| model.name.clone())
        .collect()
}

/// The lanes of one host for the administration state. The caller holds the
/// read snapshot and the admin database lock, and loads `models` once.
pub(super) fn view(
    app: &App,
    admin: &Admin,
    db: &Connection,
    models: &[Model],
    host: &Host,
    policy: &Policy,
) -> Result<Vec<Value>, Error> {
    let models_by_id: std::collections::HashMap<&str, &Model> = models
        .iter()
        .map(|model| (model.id.as_str(), model))
        .collect();
    let mut lanes = Vec::new();
    for target in targets(app, host, policy) {
        let key = (target.host.clone(), lane_key(target.lane));
        let row = policy
            .lanes
            .get(lane_key(target.lane))
            .cloned()
            .unwrap_or_default();
        let evidence = load_evidence(db, &host.id, target.lane)?;
        let requested = row.parsed();
        let saved = requested.as_ref().map(raw).unwrap_or_default();
        let current = |revision: u64, binding: &str, overrides: &Value| {
            revision == row.revision && binding == target.binding && *overrides == saved
        };
        let (checking, updating, draft, update_error) = {
            let memory = admin.lanes.lock().map_err(|_| "lane state")?;
            (
                memory.checks.contains_key(&key),
                memory.updates.contains(&key),
                memory.drafts.get(&key).map(|d| d.1.clone()),
                memory.update_errors.get(&key).cloned(),
            )
        };
        let (status, reason) = if updating {
            ("checking", Some("The worker update is running.".to_owned()))
        } else if checking {
            ("checking", None)
        } else if let Err(reason) = &requested {
            ("failed", Some(reason.clone()))
        } else if let Some(failed) = evidence
            .failed
            .as_ref()
            .filter(|f| current(f.revision, &f.binding, &f.overrides))
        {
            (
                if failed.unsupported {
                    "unsupported"
                } else {
                    "failed"
                },
                Some(match evidence.refused(row.revision, &saved) {
                    Some(_) => {
                        let jobs = match evidence.fallback() {
                            Some((revision, _)) => {
                                format!("the last verified settings (revision {revision})")
                            }
                            None => "the installation settings".into(),
                        };
                        format!("{} Jobs keep using {jobs}.", sentence(&failed.error))
                    }
                    None => failed.error.clone(),
                }),
            )
        } else if let Some(verified) = &evidence.verified {
            if !verified.stale && current(verified.revision, &verified.binding, &verified.overrides)
            {
                ("verified", None)
            } else {
                (
                    "stale",
                    Some("The settings or the worker changed after the last check.".to_owned()),
                )
            }
        } else {
            ("unchecked", None)
        };
        let effective = evidence.verified.as_ref().map(|v| &v.effective);
        let mut proofs = Vec::new();
        let mut query = db.prepare(
            "SELECT model,body FROM infra_weight_proofs WHERE worker=? AND lane=? ORDER BY model",
        )?;
        let mut rows = query.query(params![host.id, lane_key(target.lane)])?;
        while let Some(found) = rows.next()? {
            let model: String = found.get(0)?;
            let Ok(record) = serde_json::from_str::<Record>(&found.get::<_, String>(1)?) else {
                continue;
            };
            if record.scope != target.scope
                || !models_by_id
                    .get(model.as_str())
                    .is_some_and(|m| m.path == record.model_path)
            {
                continue;
            }
            proofs.push(
                json!({"model_id":model,"bundle_sha256":record.result.bundle_sha256,
                "bytes":record.result.bytes,"members":record.result.members,
                "completed_at_ms":record.result.completed_at_ms,
                "state":if record.changed { "changed" } else { "ready" }}),
            );
        }
        let outside = outside_models(
            models,
            &target,
            requested
                .as_ref()
                .ok()
                .and_then(|r| r.directories.as_deref()),
        );
        let mut lane = json!({
            "id":lane_key(target.lane), "label":target.label(), "revision":row.revision,
            "status":status, "requested":requested.unwrap_or_default(),
            "fields":fields(app, &target, effective), "proofs":proofs,
        });
        if !outside.is_empty() {
            lane["outside_models"] = json!(outside);
        }
        if let Some(reason) = reason {
            lane["reason"] = json!(reason);
        }
        // Never show the check of other settings as that of this revision.
        if let Some(verified) = evidence
            .verified
            .as_ref()
            .filter(|v| v.revision != row.revision || v.overrides == saved)
        {
            lane["verified"] = json!({"revision":verified.revision,
                "checked_at_ms":verified.checked_at_ms,"effective":verified.effective});
            if let Some(build) = verified.effective["worker_build"].as_str() {
                lane["build"] = json!(build);
            }
        }
        if let Some(mut draft) = draft {
            let directories: Option<Vec<PathBuf>> =
                serde_json::from_value(draft["overrides"]["directories"].clone()).ok();
            let outside = outside_models(models, &target, directories.as_deref());
            if !outside.is_empty() {
                draft["outside_models"] = json!(outside);
            }
            lane["draft"] = draft;
        }
        let update: Option<UpdateStatus> = if target.remote_editor.is_some() {
            policy.remote_editor.as_ref().map(|receipt| {
                let transport = app.ssh_hosts.editor_transport(&host.id);
                app.remote_edit
                    .update_status(&host.id, receipt, transport.as_ref())
            })
        } else {
            (target.lane == Lane::Worker).then(|| app.ssh_hosts.update_status(&host.id))
        };
        if let Some(mut update) = update {
            // The installed package identifies an unchecked worker too.
            if let Some(build) = update.build.take()
                && lane.get("build").is_none()
            {
                lane["build"] = json!(build);
            }
            if let Some(error) = update_error {
                update.reason = Some(error);
            }
            lane["update"] = serde_json::to_value(update)?;
        }
        lanes.push(lane);
    }
    Ok(lanes)
}

#[cfg(test)]
mod runtime_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_qwen4_runtime_of_a_remote_editor_enables_its_jobs() {
        let cap = brewery_worker::qwen4_direction::CAPABILITY;
        let choice: Overrides = serde_json::from_value(
            json!({"tools":{"qwen4_direction_runtime":{"path":"/srv/qwen4/runtime"}}}),
        )
        .unwrap();
        let mut host = Host::from_config("gpu", &json!({})).unwrap();
        // Without a remote editor the installation decides.
        switch_formats(&mut host, &choice);
        assert!(!host.capabilities[cap]);
        host.remote_editor = Some(Uuid::nil());
        switch_formats(&mut host, &Overrides::default());
        assert!(!host.capabilities[cap]);
        switch_formats(&mut host, &choice);
        assert!(host.capabilities[cap] && !host.reasons.contains_key(cap));
    }
}
