//! Scratch artifacts use the Library store and local CPU editor admission,
//! but do not enter the Library until a separate operator action.
use crate::{
    App,
    domain::{NewModel, id, now},
    idempotency::{self, Replay, Submission},
    local_edit::Lane,
    store::Store,
    web::{ApiError, read, single},
};
use axum::{
    Json, Router,
    extract::{Path, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use brewery_worker::weight_source::{
    open_regular,
    scratch::{self, Operation, Summary, TensorInfo},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::{self, File},
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::{Path as FsPath, PathBuf},
    sync::Arc,
};

type Result<T> = std::result::Result<T, ApiError>;
type Payload<T> = std::result::Result<Json<T>, JsonRejection>;
type Mutation = Result<(StatusCode, Json<Revision>)>;
const LIMIT: u32 = 64;
const PROVENANCE: &str = "provenance.json";
#[path = "scratch_ablation.rs"]
pub(crate) mod ablation;
#[path = "scratch_ablation_search.rs"]
pub(crate) mod ablation_search;
#[path = "scratch_answers.rs"]
pub(crate) mod answers;
#[path = "scratch_checks.rs"]
mod checks;
#[path = "scratch_contrastive_lora.rs"]
pub(crate) mod contrastive_lora;
#[path = "scratch_experts.rs"]
mod experts;
#[path = "scratch_heretic.rs"]
pub(crate) mod heretic;
#[path = "scratch_hgn_checks.rs"]
pub(crate) mod hgn_checks;
#[path = "scratch_hgn_edit.rs"]
pub(crate) mod hgn_edit;
#[path = "scratch_indexed.rs"]
pub(crate) mod indexed;
#[path = "scratch_jobs.rs"]
pub(crate) mod jobs;
#[path = "scratch_locate.rs"]
pub(crate) mod locate;
#[path = "scratch_lora.rs"]
pub(crate) mod lora;
#[path = "scratch_merge.rs"]
mod merge;
#[path = "scratch_neuron_scores.rs"]
mod neuron_scores;
#[path = "scratch_program.rs"]
mod program;
#[path = "scratch_prune.rs"]
mod prune;
#[path = "scratch_rotation.rs"]
mod rotate;
#[path = "scratch_rotation_search.rs"]
pub(crate) mod rotation_search;

#[derive(Clone, Copy, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RevisionState {
    Scratch,
    PublishRequested,
    Approved,
    Discarded,
}

impl RevisionState {
    pub fn key(self) -> &'static str {
        match self {
            Self::Scratch => "scratch",
            Self::PublishRequested => "publish_requested",
            Self::Approved => "approved",
            Self::Discarded => "discarded",
        }
    }
}

#[derive(Deserialize, Serialize)]
pub struct Revision {
    pub id: String,
    kind: String,
    pub state: RevisionState,
    pub(crate) sha256: String,
    qualification: String,
    pub(crate) library_model_id: Option<String>,
    /// Set when the operator removed the files of published lineage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    files_discarded_at_ms: Option<u64>,
    /// The rotation search that removed the files. The record stays.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    files_removed_by: Option<String>,
    pub provenance: Provenance,
    pub(crate) delta: Summary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    check_bundle: Option<checks::Bundle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gguf: Option<jobs::PrivateGguf>,
}

impl Revision {
    pub(crate) fn finding_checks(&self) -> Option<(&str, serde_json::Value)> {
        self.check_bundle.as_ref()?.finding_receipt()
    }

    pub(crate) fn token_loss(&self) -> Option<(&str, &crate::scratch_token_loss::Reference)> {
        self.check_bundle.as_ref()?.token_loss()
    }

    pub(crate) fn is_compiled_program(&self) -> bool {
        self.provenance.compiled_program.is_some()
    }

    pub(crate) fn is_hgn(&self) -> bool {
        self.kind == hgn_edit::KIND
    }

    pub(crate) fn is_indexed_hf(&self) -> bool {
        self.provenance.indexed_hf.is_some()
    }
}

pub(crate) struct HfPublishSource {
    pub model: crate::domain::Model,
    pub producer: Option<String>,
    pub editor: Option<uuid::Uuid>,
    pub provenance: Option<serde_json::Value>,
    pub runtime_check: Option<serde_json::Value>,
}

pub(crate) fn hf_publish_source(
    store: &Store,
    id: &str,
    pin: &str,
    selected_producer: Option<&str>,
) -> Result<HfPublishSource> {
    use serde_json::json;
    let row = visible(store, id)?;
    let mut runtime_check = None;
    let (model, producer, editor) = if row.is_indexed_hf() {
        let (mut model, editor) = indexed::gguf_source(store, id, &row.sha256)?;
        if pin == row.sha256 {
            if selected_producer.is_some() {
                return Err(ApiError::bad(
                    "producer_job_id selects a private GGUF export only",
                ));
            }
            (model, Some(row.id.clone()), Some(editor))
        } else {
            let mut export = None;
            for conversion in store.conversions().map_err(ApiError::storage)? {
                if conversion.indexed_editor != Some(editor)
                    || conversion.input_ids.first().map(String::as_str) != Some(id)
                    || conversion.cancel_requested
                {
                    continue;
                }
                let Some(producer) = conversion.job_ids.get("convert") else {
                    continue;
                };
                if selected_producer.is_some_and(|id| id != producer) {
                    continue;
                }
                let succeeded = conversion.state == crate::domain::State::Succeeded;
                // Look at a failed conversion only to explain an exact
                // selection; it cannot supply a publication candidate.
                let diagnose_failure = selected_producer.is_some()
                    && conversion.state == crate::domain::State::Failed
                    && conversion.quality_status == Some(crate::conversion::QualityStatus::Failed)
                    && conversion.stage == brewery_worker::gguf_quality::STAGE;
                if !succeeded && !diagnose_failure {
                    continue;
                }
                let result = store
                    .job_result(producer)
                    .map_err(ApiError::storage)?
                    .unwrap_or_default();
                if result["artifact"]["sha256"] == pin && result["artifact"]["kind"] == "gguf" {
                    let Some(verify) = conversion.job_ids.get("verify") else {
                        continue;
                    };
                    let Some(output) = store
                        .checked_gguf_output_id(verify)
                        .map_err(ApiError::storage)?
                    else {
                        continue;
                    };
                    if !succeeded {
                        if let Some(runtime) = conversion.job_ids.get(&conversion.stage)
                            && store
                                .measured_gguf_runtime_failed(runtime, &output, pin)
                                .map_err(ApiError::storage)?
                        {
                            return Err(conflict(
                                "the measured GGUF runtime gate failed; an override cannot bypass it",
                            ));
                        }
                        continue;
                    }
                    if export.is_some() {
                        return Err(conflict(
                            "multiple private GGUF exports have that SHA-256; select producer_job_id",
                        ));
                    }
                    export = Some((producer.clone(), output));
                }
            }
            let (producer, output) = export
                .ok_or_else(|| conflict("no verified private GGUF for that scratch SHA-256"))?;
            runtime_check = store
                .gguf_runtime_evidence(&producer, &output, pin)
                .map_err(ApiError::storage)?;
            model.kind = "gguf".into();
            (model, Some(producer), Some(editor))
        }
    } else if selected_producer.is_some() {
        return Err(ApiError::bad(
            "producer_job_id selects a private indexed GGUF export only",
        ));
    } else if row.is_hgn() || row.is_compiled_program() {
        return Err(conflict(
            "publish requires SafeTensors or GGUF scratch weights",
        ));
    } else if pin == row.sha256 {
        (
            jobs::input(store, &row, scratch::MODEL, "safetensors"),
            None,
            None,
        )
    } else {
        let (model, actual) = jobs::trace_input(store, id)?;
        if pin != actual {
            return Err(conflict("publish requires the current scratch SHA-256"));
        }
        // Offline scratch measurements are not thresholded verdicts.
        // This private GGUF requires an override until it has trusted evidence.
        (model, None, None)
    };
    let upstream = store
        .model(&row.provenance.parent_id)
        .map_err(ApiError::storage)?
        .map(|model| crate::hf_publish::library_origin(store, &model))
        .transpose()?
        .flatten();
    let provenance = Some(json!({
        "scratch_id":row.id,"scratch_sha256":row.sha256,
        "parent_id":row.provenance.parent_id,"parent_sha256":row.provenance.parent_sha256,
        "method":row.provenance.method,"library_ancestor":upstream
    }));
    Ok(HfPublishSource {
        model,
        producer,
        editor,
        provenance,
        runtime_check,
    })
}

#[derive(Deserialize, Serialize)]
pub struct Provenance {
    schema: String,
    pub parent_id: String,
    pub(crate) parent_sha256: String,
    revision_id: String,
    revision_sha256: String,
    worker: String,
    method: String,
    operations: Vec<Operation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    merge: Option<merge::Spec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pruning: Option<prune::Params>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pruning_trace: Option<prune::Evidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ablation: Option<ablation::Evidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rotation: Option<rotate::Evidence>,
    tensors: Vec<TensorInfo>,
    tool: String,
    tool_version: String,
    runtime_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    locate_edit: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    heretic: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    contrastive_lora: Option<serde_json::Value>,
    created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compiled_program: Option<program::Recipe>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    indexed_hf: Option<indexed::Evidence>,
}

impl Provenance {
    pub(crate) fn finding_edit(&self) -> (String, serde_json::Value) {
        if let Some(rotation) = &self.rotation {
            (
                self.method.clone(),
                serde_json::json!({"rotation":rotation}),
            )
        } else if let Some(pruning) = &self.pruning {
            ("prune".into(), serde_json::json!({"pruning":pruning}))
        } else if !self.operations.is_empty() && self.method == "direct" {
            (
                "edits".into(),
                serde_json::json!({"operations":self.operations}),
            )
        } else {
            (self.method.clone(), serde_json::Value::Null)
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Create {
    pub(crate) parent_id: String,
    pub(crate) parent_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    operations: Vec<Operation>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Review {
    sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Approve {
    sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    acknowledge_bundle: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PublishRequest {
    sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    acknowledge_bundle: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Discard {}

pub fn router() -> Router<Arc<App>> {
    Router::new()
        .route("/scratch", get(list).post(create))
        .route("/scratch/merge", post(merge::run))
        .route("/scratch/heretic", post(heretic::run))
        .route("/scratch/heretic_reproduce", post(heretic::reproduce))
        .route("/scratch/compile_program", post(program::compile))
        .route("/scratch/{id}/run_program", post(program::run))
        .route("/scratch/{id}", get(get_revision))
        .route("/scratch/{id}/edits", post(edit))
        .route("/scratch/{id}/rome", post(locate::rome))
        .route("/scratch/{id}/memit", post(locate::memit))
        .route("/scratch/{id}/alphaedit", post(locate::alphaedit))
        .route("/scratch/{id}/prune", post(prune::model))
        .route("/scratch/{id}/ablate_direction", post(ablation::model))
        .route(
            "/scratch/{id}/contrastive-lora",
            post(contrastive_lora::submit),
        )
        .route("/scratch/{id}/rotate_neurons", post(rotate::model))
        .route(
            "/scratch/{id}/search_ablation",
            post(ablation_search::submit),
        )
        .route("/scratch/experts/{id}/plan", post(experts::plan))
        .route("/scratch/experts/{id}/prune", post(experts::prune))
        .route("/scratch/{id}/delta", get(delta))
        .route("/scratch/{id}/revert_indexed", post(indexed::revert))
        .route("/scratch/{id}/gguf", post(jobs::convert))
        .route(
            "/scratch/{id}/lora",
            get(lora::list_for_scratch).post(lora::export_from_scratch),
        )
        .route(
            "/rotation-lists/{id}/lora",
            post(lora::export_from_rotation_list),
        )
        .route("/lora-exports", get(lora::list_all))
        .route("/lora-exports/{id}", get(lora::get_one))
        .route("/admin/lora-exports/{id}/register", post(lora::register))
        .merge(rotation_search::router())
        .route("/scratch/{id}/judge_answers", post(answers::submit))
        .route("/scratch/{id}/score_neurons", post(neuron_scores::submit))
        .route("/scratch/{id}/answer-runs", get(answers::list))
        .route(
            "/answer-runs/{id}/approve-hosted",
            post(answers::hosted::approve),
        )
        .route("/answer-runs/{id}/cancel", post(answers::hosted::cancel))
        .route("/scratch/{id}/checks", get(checks::get).post(checks::run))
        .route("/scratch/{id}/discard", post(discard))
        .route("/scratch/{id}/publish-request", post(request_publish))
        .route("/admin/scratch/{id}/approve", post(approve))
        .route("/admin/scratch/{id}/discard-files", post(discard_files))
}

async fn list(State(app): State<Arc<App>>) -> Result<Json<Vec<Revision>>> {
    app.read_store(|store| store.scratches())
        .map(Json)
        .map_err(ApiError::storage)
}

async fn get_revision(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Json<Revision>> {
    app.read_store(|store| record(store, &id)).map(Json)
}

async fn delta(State(app): State<Arc<App>>, Path(id): Path<String>) -> Result<Json<Summary>> {
    app.read_store(|store| Ok(record(store, &id)?.delta))
        .map(Json)
}

pub(crate) async fn create(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    payload: Payload<Create>,
) -> Result<axum::response::Response> {
    use axum::response::IntoResponse;
    let request = read(payload)?;
    if crate::blocking(|| indexed::is_parent(&app, &request.parent_id))? {
        return crate::blocking(|| indexed::copy(&app, request, &headers));
    }
    Ok(mutate(
        app,
        headers,
        "scratch-create",
        None,
        request,
        |app, _, request, key| {
            build(
                app,
                request.parent_id,
                Some(request.parent_sha256),
                Vec::new(),
                None,
                key,
            )
        },
    )
    .await?
    .into_response())
}

async fn edit(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Edit>,
) -> Mutation {
    mutate(
        app,
        headers,
        "scratch-edit",
        Some(id),
        read(payload)?,
        |app, target, request, key| {
            if !(1..=32).contains(&request.operations.len()) {
                return Err(ApiError::bad("expected 1 to 32 edit operations"));
            }
            build(
                app,
                request_id(target)?,
                None,
                request.operations,
                None,
                key,
            )
        },
    )
    .await
}

async fn discard(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Discard>,
) -> Mutation {
    mutate_metadata(
        app,
        headers,
        "scratch-discard",
        Some(id),
        read(payload)?,
        |app, target, _, key| change(app, target, RevisionState::Discarded, None, None, key),
    )
    .await
}

async fn request_publish(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<PublishRequest>,
) -> Mutation {
    mutate_metadata(
        app,
        headers,
        "scratch-request",
        Some(id),
        read(payload)?,
        |app, target, request, key| {
            change(
                app,
                target,
                RevisionState::PublishRequested,
                Some(request.sha256),
                request.acknowledge_bundle,
                key,
            )
        },
    )
    .await
}

// This route has the same trust boundary as /api/admin/actions. The agent
// interface must not expose it. It does not grant qualification.
async fn approve(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Approve>,
) -> Mutation {
    mutate_metadata(
        app,
        headers,
        "scratch-approve",
        Some(id),
        read(payload)?,
        |app, target, request, key| {
            change(
                app,
                target,
                RevisionState::Approved,
                Some(request.sha256),
                request.acknowledge_bundle,
                key,
            )
        },
    )
    .await
}

// Operator only, like approve. It removes files that the revision limit no
// longer counts. The record stays readable.
async fn discard_files(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Review>,
) -> Mutation {
    mutate(
        app,
        headers,
        "scratch-discard-files",
        Some(id),
        read(payload)?,
        |app, target, request, key| {
            let id = request_id(target)?;
            let mut store = app.store.lock().map_err(ApiError::storage)?;
            let mut row = record(&store, &id)?;
            if row.sha256 != request.sha256 {
                return Err(conflict("review hash does not match this scratch revision"));
            }
            if !store
                .scratch_is_published_lineage(&id)
                .map_err(ApiError::storage)?
            {
                return Err(conflict(
                    "use discard for a revision that was not published",
                ));
            }
            let root = store.scratch_root().to_owned();
            let directory = root
                .join(&id)
                .to_str()
                .ok_or_else(|| ApiError::storage("non-UTF-8 scratch path"))?
                .to_owned();
            if store
                .scratch_has_jobs(&id, None)
                .map_err(ApiError::storage)?
                || store
                    .scratch_files_in_use(&directory, row.library_model_id.as_deref())
                    .map_err(ApiError::storage)?
            {
                return Err(conflict("wait for the jobs that use these files to finish"));
            }
            let old = row.state;
            row.state = RevisionState::Discarded;
            row.files_discarded_at_ms.get_or_insert_with(now);
            store
                .update_scratch(&row, old, None, key)
                .map_err(ApiError::storage)?;
            remove(&root, &id)?;
            Ok((StatusCode::OK, Json(row)))
        },
    )
    .await
}

async fn mutate<T: Serialize + Send + 'static>(
    app: Arc<App>,
    headers: HeaderMap,
    scope: &'static str,
    target: Option<String>,
    request: T,
    action: impl FnOnce(&App, Option<String>, T, Option<&Submission<'_>>) -> Mutation + Send + 'static,
) -> Mutation {
    mutate_inner(app, headers, scope, target, request, true, action).await
}

/// Lightweight scratch metadata transitions (`discard`, `approve`,
/// `request_publish`) do not block behind heavy file-copy operations holding
/// `scratch_slots`; commit-time state and idempotency checks serialize under
/// the store lock.
async fn mutate_metadata<T: Serialize + Send + 'static>(
    app: Arc<App>,
    headers: HeaderMap,
    scope: &'static str,
    target: Option<String>,
    request: T,
    action: impl FnOnce(&App, Option<String>, T, Option<&Submission<'_>>) -> Mutation + Send + 'static,
) -> Mutation {
    mutate_inner(app, headers, scope, target, request, false, action).await
}

async fn mutate_inner<T: Serialize + Send + 'static>(
    app: Arc<App>,
    headers: HeaderMap,
    scope: &'static str,
    target: Option<String>,
    request: T,
    require_slot: bool,
    action: impl FnOnce(&App, Option<String>, T, Option<&Submission<'_>>) -> Mutation + Send + 'static,
) -> Mutation {
    let invalid = || ApiError::bad("invalid Idempotency-Key");
    let key = single(&headers, "idempotency-key").map_err(|_| invalid())?;
    if key.is_some_and(|key| !idempotency::valid_key(key)) {
        return Err(invalid());
    }
    let slot = if require_slot {
        Some(app.scratch_slots.clone().try_acquire_owned().map_err(|_| {
            ApiError(
                StatusCode::SERVICE_UNAVAILABLE,
                "scratch editor is busy".into(),
            )
        })?)
    } else {
        None
    };
    let key = key.map(str::to_owned);
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        // Use typed input and bind path parameters to the key as well.
        let key = key
            .as_deref()
            .map(|key| Submission::new(scope, key, &(&target, &request)))
            .transpose()
            .map_err(ApiError::storage)?;
        if let Some(key) = &key {
            let store = app.store.lock().map_err(ApiError::storage)?;
            if let Some(replayed) = replay_scratch(&store, scope, key)? {
                return Ok(replayed);
            }
        }
        action(&app, target, request, key.as_ref())
    })
    .await
    .map_err(ApiError::storage)?
}

fn replay_scratch(
    store: &Store,
    scope: &str,
    key: &Submission<'_>,
) -> Result<Option<(StatusCode, Json<Revision>)>> {
    match store.replay(key).map_err(ApiError::storage)? {
        Replay::New => Ok(None),
        Replay::Conflict => Err(conflict(
            "Idempotency-Key already used for a different request",
        )),
        Replay::Matched(id) => {
            let row = store
                .scratch(&id)
                .map_err(ApiError::storage)?
                .ok_or_else(|| ApiError::storage("idempotent scratch revision is missing"))?;
            if scope == "scratch-discard" || scope == "scratch-discard-files" {
                remove(store.scratch_root(), &id)?;
            }
            Ok(Some((StatusCode::OK, Json(row))))
        }
    }
}

fn request_id(target: Option<String>) -> Result<String> {
    target.ok_or_else(|| ApiError::not_found("scratch revision"))
}

fn visible(store: &Store, id: &str) -> Result<Revision> {
    let row = store.scratch(id).map_err(ApiError::storage)?;
    if let Some(row) = &row {
        files_present(row)?;
    }
    row.filter(|row| row.state != RevisionState::Discarded)
        .ok_or_else(|| ApiError::not_found("scratch revision"))
}

/// A child is committed only while its scratch parent can still be used: the
/// files were read without the store lock.
fn parent_still_usable(store: &Store, id: &str) -> Result<()> {
    visible(store, id).map(drop)
}

/// Refuse each use of a revision whose files a rotation search removed.
fn files_present(row: &Revision) -> Result<()> {
    match &row.files_removed_by {
        Some(search) => Err(conflict(&format!(
            "files removed by campaign {search}: this revision has a record only"
        ))),
        None => Ok(()),
    }
}

/// A revision that can be read: live, or published lineage without files.
fn record(store: &Store, id: &str) -> Result<Revision> {
    store
        .scratch(id)
        .map_err(ApiError::storage)?
        .filter(|row| row.state != RevisionState::Discarded || row.files_discarded_at_ms.is_some())
        .ok_or_else(|| ApiError::not_found("scratch revision"))
}

fn conflict(message: &str) -> ApiError {
    ApiError(StatusCode::CONFLICT, message.into())
}

fn admit<'a>(app: &'a App, worker: &str) -> Result<&'a Lane> {
    let enabled = app
        .effective_hosts()
        .map_err(ApiError::storage)?
        .iter()
        .any(|host| {
            host.id == worker
                && host.local_edit
                && !host.scheduling_paused
                && host.capabilities["weight_apply"]
                && host.capabilities["weight_safetensors"]
        });
    app.local_edit
        .get(worker)
        .filter(|_| enabled)
        .ok_or_else(|| conflict("enable the local SafeTensors editor on this worker"))
}

fn require_source(app: &App, worker: &str, path: &FsPath) -> Result<()> {
    if !app
        .scratch_source_allowed(worker, path)
        .map_err(ApiError::storage)?
    {
        return Err(conflict("source is not in an approved model directory"));
    }
    Ok(())
}

fn build(
    app: &App,
    parent_id: String,
    supplied_pin: Option<String>,
    operations: Vec<Operation>,
    merge: Option<merge::Spec>,
    key: Option<&Submission<'_>>,
) -> Mutation {
    build_special(app, parent_id, supplied_pin, operations, merge, None, key)
}

// One short-lived value for each request. A box would not save useful memory.
#[allow(clippy::large_enum_variant)]
enum NativeEdit {
    Prune(prune::Params),
    Ablate(scratch::ablation::Plan, ablation::Evidence),
    Rotate(scratch::rotation::Rotation, rotate::Evidence),
}

fn build_special(
    app: &App,
    parent_id: String,
    supplied_pin: Option<String>,
    operations: Vec<Operation>,
    merge: Option<merge::Spec>,
    edit: Option<NativeEdit>,
    key: Option<&Submission<'_>>,
) -> Mutation {
    let (root, worker, source, expected, library_source, reserve, merge_paths) = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        if store.scratch_reserved().map_err(ApiError::storage)? >= LIMIT {
            return Err(conflict("scratch revision limit reached"));
        }
        let root = store.scratch_root().to_owned();
        let scratch_parent = store.scratch(&parent_id).map_err(ApiError::storage)?;
        let (worker, source, expected, library_source) = if let Some(row) = scratch_parent {
            if row.state == RevisionState::Discarded {
                return Err(ApiError::not_found("scratch revision"));
            }
            if row.is_hgn() {
                return Err(conflict(
                    "use ablate_direction for native HGN scratch edits",
                ));
            }
            if row.is_indexed_hf() {
                return Err(conflict(
                    "indexed HF scratch supports only copy, directional edit and revert",
                ));
            }
            if row.is_compiled_program() {
                return Err(conflict(
                    "compiled program revisions do not support scratch edits",
                ));
            }
            if supplied_pin.as_ref().is_some_and(|pin| pin != &row.sha256) {
                return Err(ApiError::bad("parent SHA-256 mismatch"));
            }
            (
                row.provenance.worker,
                root.join(&row.id).join(scratch::MODEL),
                row.sha256,
                false,
            )
        } else {
            let pin = supplied_pin.ok_or_else(|| ApiError::not_found("scratch revision"))?;
            let model = store
                .model(&parent_id)
                .map_err(ApiError::storage)?
                .ok_or_else(|| ApiError::not_found("parent revision"))?;
            let path = PathBuf::from(model.path);
            if model.kind != "safetensors" || store.is_scratch_path(&path) {
                return Err(ApiError::bad(
                    "use a standalone SafeTensors Library source or a scratch ID",
                ));
            }
            (model.host, path, pin, true)
        };
        let lane = admit(app, &worker)?;
        if library_source {
            require_source(app, &worker, &source)?;
        }
        let merge_paths = merge
            .as_ref()
            .map(|spec| spec.paths(app, &store, &root, &worker))
            .transpose()?;
        (
            root,
            worker,
            source,
            expected,
            library_source,
            lane.scratch_disk_reserve(),
            merge_paths,
        )
    };
    if !brewery_worker::is_digest(&expected) {
        return Err(ApiError::bad("expected a lowercase parent SHA-256"));
    }
    private_root(&root)?;
    let bytes = open_regular(&source)
        .map_err(|_| ApiError::bad("cannot open standalone SafeTensors source"))?
        .metadata()
        .map_err(ApiError::storage)?
        .len();
    if !(10..=scratch::MAX_FILE).contains(&bytes) {
        return Err(ApiError::bad("SafeTensors file exceeds scratch limit"));
    }
    let budget = bytes
        .saturating_add(reserve)
        .saturating_add(if merge.is_some() {
            bytes + scratch::MERGE_DELTA_OVERHEAD
        } else if matches!(edit, Some(NativeEdit::Ablate(..) | NativeEdit::Rotate(..))) {
            scratch::MERGE_DELTA_OVERHEAD + scratch::ablation::MAX_TOTAL_BYTES
        } else {
            scratch::DELTA_OVERHEAD
                + if operations.is_empty() && edit.is_none() {
                    0
                } else {
                    scratch::MAX_EDIT_BYTES
                }
        });
    if brewery_worker::available(&root).map_err(ApiError::storage)? < budget {
        return Err(conflict(
            "not enough disk space for scratch and the configured reserve",
        ));
    }
    let calibration = match &edit {
        Some(NativeEdit::Prune(p)) => p.calibration(app, &parent_id)?,
        _ => None,
    };
    let id = id();
    let mut output = Uncommitted::new(root.join(&id))?;
    let result = if let Some((spec, paths)) = merge.as_ref().zip(merge_paths.as_ref()) {
        spec.build(&source, &expected, &output.path, paths)?
    } else {
        let output = match &edit {
            Some(NativeEdit::Prune(p)) => scratch::build_pruned(
                &source,
                &expected,
                &output.path,
                &p.plan,
                calibration.as_ref().map(|c| c.rows.as_slice()),
            ),
            Some(NativeEdit::Ablate(plan, _)) => {
                scratch::build_ablated(&source, &expected, &output.path, plan)
            }
            Some(NativeEdit::Rotate(rotation, _)) => {
                scratch::build_rotated(&source, &expected, &output.path, rotation)
            }
            None => scratch::build(&source, &expected, &output.path, &operations),
        };
        output.map_err(|e| {
            if e.downcast_ref::<std::io::Error>().is_some() {
                ApiError::storage(e)
            } else {
                ApiError::bad(e.to_string())
            }
        })?
    };
    let (pruning, ablation, rotation) = match edit {
        Some(NativeEdit::Prune(p)) => (Some(p), None, None),
        Some(NativeEdit::Ablate(_, evidence)) => (None, Some(evidence), None),
        Some(NativeEdit::Rotate(_, evidence)) => (None, None, Some(evidence)),
        None => (None, None, None),
    };
    let provenance = Provenance {
        schema: "brewery.scratch-provenance.v1".into(),
        parent_id,
        parent_sha256: expected,
        revision_id: id.clone(),
        revision_sha256: result.sha256.clone(),
        worker,
        method: if let Some(spec) = &merge {
            spec.method()
        } else if pruning.is_some() {
            "prune"
        } else if ablation.is_some() {
            "ablate_direction"
        } else if rotation.is_some() {
            "rotate_neurons"
        } else if operations.is_empty() {
            "copy"
        } else {
            "direct"
        }
        .into(),
        operations,
        merge,
        pruning,
        pruning_trace: calibration.map(|c| c.evidence),
        ablation,
        rotation,
        tensors: result.tensors,
        tool: "brewery SafeTensors scratch editor".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        runtime_version: format!(
            "native-cpu-v1/{}-{}",
            std::env::consts::ARCH,
            std::env::consts::OS
        ),
        locate_edit: None,
        heretic: None,
        contrastive_lora: None,
        created_at_ms: now(),
        compiled_program: None,
        indexed_hf: None,
    };
    brewery_worker::atomic(&output.path.join(PROVENANCE), &provenance)
        .map_err(ApiError::storage)?;
    File::open(&root)
        .and_then(|file| file.sync_all())
        .map_err(ApiError::storage)?;
    let row = Revision {
        id,
        kind: "scratch".into(),
        state: RevisionState::Scratch,
        sha256: result.sha256,
        qualification: "not release-qualified".into(),
        library_model_id: None,
        files_discarded_at_ms: None,
        files_removed_by: None,
        provenance,
        delta: result.delta,
        check_bundle: None,
        gguf: None,
    };
    let mut store = app.store.lock().map_err(ApiError::storage)?;
    admit(app, &row.provenance.worker)?;
    if !library_source {
        parent_still_usable(&store, &row.provenance.parent_id)?;
    }
    if library_source {
        require_source(app, &row.provenance.worker, &source)?;
        if store
            .model(&row.provenance.parent_id)
            .map_err(ApiError::storage)?
            .is_none()
        {
            return Err(conflict("parent Library revision was removed"));
        }
    }
    if let Some(rotation) = &row.provenance.rotation
        && store
            .rotation_list(&rotation.list_id)
            .map_err(ApiError::storage)?
            .is_none()
    {
        return Err(conflict("the rotation list was deleted"));
    }
    if let Some(spec) = &row.provenance.merge {
        let current = spec.paths(app, &store, &root, &row.provenance.worker)?;
        if merge_paths.as_ref() != Some(&current) {
            return Err(conflict("merge input paths changed"));
        }
    }
    store.insert_scratch(&row, key).map_err(ApiError::storage)?;
    output.keep = true;
    Ok((StatusCode::CREATED, Json(row)))
}

fn change(
    app: &App,
    target: Option<String>,
    new: RevisionState,
    pin: Option<String>,
    acknowledgement: Option<String>,
    key: Option<&Submission<'_>>,
) -> Mutation {
    use RevisionState::*;
    let id = request_id(target)?;
    let (row, root) = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        let row = visible(&store, &id)?;
        if pin.is_some_and(|pin| pin != row.sha256) {
            return Err(conflict("review hash does not match this scratch revision"));
        }
        (row, store.scratch_root().to_owned())
    };
    let old = row.state;
    if row.is_hgn() && new != Discarded {
        return Err(conflict("HGN scratch publication is not supported"));
    }
    if row.is_indexed_hf() && new != Discarded {
        return Err(conflict("indexed HF scratch publication is not supported"));
    }
    match (old, new) {
        (Scratch, PublishRequested)
        | (PublishRequested, Approved)
        | (Scratch | PublishRequested, Discarded) => {}
        _ => return Err(conflict("invalid scratch state transition")),
    }
    let path = root.join(&row.id).join(scratch::MODEL);
    if new != Discarded {
        // Reject incomplete bundles before hashing the full model. Recheck the
        // current record after the hash in case a worker finished in between.
        checks::require_publishable(&row, new, acknowledgement.as_deref())?;
        if row.is_compiled_program() {
            program::integrity(&row, &root.join(&row.id)).map_err(|error| conflict(&error))?;
        }
        let mut source =
            open_regular(&path).map_err(|_| conflict("scratch artifact is not available"))?;
        if scratch::file_sha256(&mut source).map_err(ApiError::storage)? != row.sha256 {
            return Err(conflict(
                "scratch artifact no longer matches the reviewed hash",
            ));
        }
    }
    let mut store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(key) = key {
        let scope = match new {
            Discarded => "scratch-discard",
            PublishRequested => "scratch-request",
            Approved => "scratch-approve",
            Scratch => "",
        };
        if let Some(replayed) = replay_scratch(&store, scope, key)? {
            return Ok(replayed);
        }
    }
    let mut row = visible(&store, &id)?;
    if row.state != old {
        return Err(conflict("scratch state changed before commit"));
    }
    if store
        .scratch_has_jobs(&id, None)
        .map_err(ApiError::storage)?
    {
        return Err(conflict("wait for active scratch jobs to finish"));
    }
    if new != Discarded {
        admit(app, &row.provenance.worker)?;
        if checks::require_publishable(&row, new, acknowledgement.as_deref())? {
            checks::acknowledge(&mut row);
        }
    } else if store
        .scratch_is_published_lineage(&id)
        .map_err(ApiError::storage)?
    {
        return Err(conflict(
            "this revision is published lineage; the operator can discard its files",
        ));
    } else if store.has_scratch_children(&id).map_err(ApiError::storage)? {
        return Err(conflict("discard the child scratch revisions first"));
    }
    let model = if new == Approved {
        let model = NewModel {
            host: row.provenance.worker.clone(),
            name: Some(program::library_name(&row)),
            path: path
                .to_str()
                .ok_or_else(|| ApiError::storage("non-UTF-8 scratch path"))?
                .into(),
            kind: "safetensors".into(),
        }
        .validate()
        .map_err(ApiError::bad)?;
        row.library_model_id = Some(model.id.clone());
        Some(model)
    } else {
        None
    };
    row.state = new;
    store
        .update_scratch(&row, old, model.as_ref(), key)
        .map_err(ApiError::storage)?;
    if new == Discarded {
        remove(&root, &id)?;
    }
    Ok((StatusCode::OK, Json(row)))
}

fn private_root(path: &FsPath) -> Result<()> {
    match fs::DirBuilder::new().mode(0o700).create(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(ApiError::storage(e)),
    }
    let meta = fs::symlink_metadata(path).map_err(ApiError::storage)?;
    if !meta.is_dir() || meta.mode() & 0o7777 != 0o700 || meta.uid() != unsafe { libc::geteuid() } {
        return Err(ApiError::storage(
            "scratch root must be private and controller-owned",
        ));
    }
    Ok(())
}

fn remove(root: &FsPath, id: &str) -> Result<()> {
    match fs::remove_dir_all(root.join(id)) {
        Ok(()) => File::open(root)
            .and_then(|file| file.sync_all())
            .map_err(ApiError::storage),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(ApiError::storage(e)),
    }
}

/// File work of a finished job, done before the store commits the result.
pub(crate) enum Work {
    Locate(locate::Built),
    Heretic(heretic::Built),
    Gguf(jobs::Verified),
}

pub(crate) type Prepared = std::result::Result<Work, crate::Error>;

pub(crate) fn needs_prepare(job: &crate::domain::Job) -> bool {
    job.scratch_job
        && (job.kind == brewery_worker::locate_edit::JOB
            || brewery_worker::heretic::job(&job.kind)
            || job.kind == jobs::CONVERT)
}

/// Hash and copy large files on the blocking pool without the store lock.
/// The commit checks every row again. A dropped result removes its files.
pub(crate) async fn prepare(
    app: &Arc<App>,
    job: &crate::domain::Job,
    result: Value,
) -> Option<Prepared> {
    if !needs_prepare(job) {
        return None;
    }
    let locate = job.kind == brewery_worker::locate_edit::JOB;
    let (app, id) = (app.clone(), job.id.clone());
    let work = tokio::task::spawn_blocking(move || -> std::result::Result<_, crate::Error> {
        let lock = || app.store.lock().map_err(|_| "store lock");
        let job = lock()?.job(&id)?.ok_or("scratch job disappeared")?;
        if job.kind == jobs::CONVERT {
            return Ok(jobs::verify_output(&app.store, &job, &result)?.map(Work::Gguf));
        }
        Ok(Some(if locate {
            let (root, plan) = {
                let store = lock()?;
                (
                    store.scratch_root().to_owned(),
                    locate::plan(&store, &job, &result)?,
                )
            };
            Work::Locate(locate::build(&root, &job.id, &plan)?)
        } else {
            let (root, plan) = {
                let store = lock()?;
                (
                    store.scratch_root().to_owned(),
                    heretic::plan(&store, &job, &result)?,
                )
            };
            Work::Heretic(heretic::build(&root, &job.id, &plan, &result)?)
        }))
    });
    match work.await {
        Ok(work) => work.transpose(),
        Err(error) => Some(Err(error.into())),
    }
}

/// Remove directories in the scratch root that no revision and no active job
/// owns: leftovers of a controller exit or of a failed removal.
pub(crate) fn reconcile(store: &Store) -> std::result::Result<(), crate::Error> {
    let root = store.scratch_root();
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let library = store.models()?;
    for entry in entries {
        let entry = entry?;
        let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        // Only directories that this controller names. Links are not followed.
        if !entry.file_type()?.is_dir() || uuid::Uuid::parse_str(&id).is_err() {
            continue;
        }
        let active = store.job(&id)?.is_some_and(|job| !job.state.terminal());
        let owned = match store.scratch(&id)? {
            Some(row) => row.state != RevisionState::Discarded,
            // Without a row, a Library entry can still point here.
            None => library
                .iter()
                .any(|model| FsPath::new(&model.path).starts_with(entry.path())),
        };
        if active || owned {
            continue;
        }
        match remove(root, &id) {
            Ok(()) => eprintln!("Removed unowned scratch directory {id}"),
            Err(error) => eprintln!("Could not remove scratch directory {id}: {}", error.1),
        }
    }
    Ok(())
}

pub(crate) struct Uncommitted {
    path: PathBuf,
    keep: bool,
}

impl Uncommitted {
    pub(crate) fn keep(mut self) {
        self.keep = true;
    }

    fn new(path: PathBuf) -> Result<Self> {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(ApiError::storage)?;
        Ok(Self { path, keep: false })
    }
}

impl Drop for Uncommitted {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn a_child_is_not_committed_from_a_parent_that_lost_its_files_meanwhile() {
        let dir = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let mut store = Store::open(dir.path()).unwrap();
        let sha = "a".repeat(64);
        let row: Revision = serde_json::from_value(serde_json::json!({
            "id":"parent","kind":"scratch","state":"scratch","sha256":sha,
            "qualification":"not release-qualified","library_model_id":null,
            "provenance":{"schema":"brewery.scratch-provenance.v1","parent_id":"root",
                "parent_sha256":sha,"revision_id":"parent","revision_sha256":sha,
                "worker":"w","method":"copy","operations":[],"tensors":[],"tool":"t",
                "tool_version":"1","runtime_version":"1","created_at_ms":1},
            "delta":{"schema":"brewery.weight-delta.v1","parent_sha256":sha,
                "revision_sha256":sha,"changed_tensors":0,"changed_bytes":0,
                "delta_bytes":0,"delta_sha256":sha}
        }))
        .unwrap();
        store.insert_scratch(&row, None).unwrap();
        assert!(parent_still_usable(&store, "parent").is_ok());
        let mut row = row;
        row.state = RevisionState::Discarded;
        row.files_removed_by = Some("search".into());
        store
            .update_scratch(&row, RevisionState::Scratch, None, None)
            .unwrap();
        let error = parent_still_usable(&store, "parent").unwrap_err();
        assert!(error.1.contains("files removed by campaign"), "{}", error.1);
    }

    #[test]
    fn needs_prepare_only_matches_file_copy_scratch_jobs() {
        let mut job: crate::domain::Job = serde_json::from_value(serde_json::json!({
            "id":"j", "kind":"inspect", "host":"a", "state":"running", "progress":"",
            "input_ids":[], "options":{}, "cancel_requested":false, "has_result":false,
            "created_at":0, "updated_at":0,
        }))
        .unwrap();
        assert!(!needs_prepare(&job));
        job.kind = brewery_worker::locate_edit::JOB.into();
        assert!(!needs_prepare(&job));
        job.scratch_job = true;
        assert!(needs_prepare(&job));
        job.kind = jobs::CONVERT.into();
        assert!(needs_prepare(&job));
        job.kind = "inspect".into();
        assert!(!needs_prepare(&job));
    }
}
