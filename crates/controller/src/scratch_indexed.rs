//! Bind private HF scratch operations to their Library root and editor lane.
use super::*;
use crate::{
    domain::{Envelope, Job, Model, candidates},
    web::{read_submission, replay},
};
use axum::response::{IntoResponse, Response};
use brewery_worker::{behavior_direction, weight_source::scratch::indexed as native};
use serde_json::{Value, json};
use uuid::Uuid;

#[derive(Clone, Deserialize, Serialize)]
pub(super) struct Evidence {
    pub(super) root_model: String,
    pub(super) root_sha256: String,
    pub(super) editor: Option<Uuid>,
    pub(super) parent_files: Vec<brewery_worker::Entry>,
    pub(super) revision_files: Vec<brewery_worker::Entry>,
}

#[derive(Deserialize, Serialize)]
struct Bound {
    parent: String,
    root_sha256: String,
    request: native::Request,
    ablation: Option<ablation::Evidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rotation: Option<rotate::Evidence>,
}

pub(super) fn is_parent(app: &App, id: &str) -> Result<bool> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(row) = store.scratch(id).map_err(ApiError::storage)? {
        return Ok(row.is_indexed_hf());
    }
    Ok(store
        .model(id)
        .map_err(ApiError::storage)?
        .is_some_and(|m| m.kind == "hf"))
}

type Parent = (Model, String, Option<(String, Uuid)>);

fn parent(store: &Store, id: &str, pin: &str) -> Result<Parent> {
    if !brewery_worker::is_digest(pin) {
        return Err(ApiError::bad("expected a lowercase parent HF tree SHA-256"));
    }
    let (root_id, root_sha, producer) =
        if let Some(row) = store.scratch(id).map_err(ApiError::storage)? {
            files_present(&row)?;
            if row.state != RevisionState::Scratch || row.sha256 != pin {
                return Err(conflict(
                    "use the pinned hash of a private indexed HF scratch parent",
                ));
            }
            let evidence = row
                .provenance
                .indexed_hf
                .ok_or_else(|| conflict("expected indexed HF scratch"))?;
            (
                evidence.root_model,
                evidence.root_sha256,
                Some((
                    row.id,
                    evidence.editor.ok_or_else(|| {
                        conflict("this indexed HF scratch is local to the Heretic worker")
                    })?,
                )),
            )
        } else {
            (id.into(), pin.into(), None)
        };
    let model = store
        .model(&root_id)
        .map_err(ApiError::storage)?
        .filter(|m| {
            m.kind == "hf"
                && m.sha256.as_deref().is_none_or(|sha| sha == root_sha)
                && !native::private_path(FsPath::new(&m.path))
                && !store.is_scratch_path(FsPath::new(&m.path))
        })
        .ok_or_else(|| ApiError::bad("select the pinned indexed HF Library root"))?;
    Ok((model, root_sha, producer))
}

pub(crate) fn gguf_source(store: &Store, id: &str, pin: &str) -> Result<(Model, Uuid)> {
    let (mut model, _, producer) = parent(store, id, pin)?;
    let (id, editor) =
        producer.ok_or_else(|| ApiError::bad("select an indexed HF scratch revision"))?;
    model.id = id;
    model.name = format!("Indexed scratch revision ({})", model.id);
    Ok((model, editor))
}

pub(crate) fn direction_source(
    store: &Store,
    id: &str,
    pin: &str,
) -> Result<(Model, String, Option<Uuid>)> {
    let (mut model, _, producer) = parent(store, id, pin)?;
    let root = model.id.clone();
    model.id = id.into();
    if producer.is_some() {
        model.sha256 = Some(pin.into());
        model.name = format!("Indexed scratch revision ({id})");
    }
    Ok((model, root, producer.map(|(_, editor)| editor)))
}

pub(super) fn copy(app: &App, request: Create, headers: &HeaderMap) -> Result<Response> {
    let (request, submission) =
        read_submission(headers, "scratch-indexed-copy", Ok(Json(request)))?;
    submit(
        app,
        request.parent_id,
        request.parent_sha256,
        None,
        None,
        false,
        submission.as_ref(),
    )
}

pub(super) fn rotate(
    app: &App,
    id: String,
    request: rotate::Request,
    headers: &HeaderMap,
) -> Result<Response> {
    let ((id, request), submission) =
        read_submission(headers, "scratch-indexed-rotation", Ok(Json((id, request))))?;
    let pin = request.sha256.clone();
    submit(
        app,
        id,
        pin,
        None,
        Some(request),
        false,
        submission.as_ref(),
    )
}

pub(super) fn ablate(
    app: &App,
    id: String,
    request: ablation::Request,
    headers: &HeaderMap,
) -> Result<Response> {
    let ((id, request), submission) =
        read_submission(headers, "scratch-indexed-ablation", Ok(Json((id, request))))?;
    let pin = request.sha256.clone();
    submit(
        app,
        id,
        pin,
        Some(request),
        None,
        false,
        submission.as_ref(),
    )
}

pub(super) async fn revert(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    request: Payload<Review>,
) -> Result<Response> {
    let ((id, request), submission) = read_submission(
        &headers,
        "scratch-indexed-revert",
        Ok(Json((id, read(request)?))),
    )?;
    submit(
        &app,
        id,
        request.sha256,
        None,
        None,
        true,
        submission.as_ref(),
    )
}

fn submit(
    app: &App,
    id: String,
    pin: String,
    ablation_request: Option<ablation::Request>,
    rotation_request: Option<rotate::Request>,
    revert: bool,
    submission: Option<&Submission<'_>>,
) -> Result<Response> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(response) = replay(&store, submission)? {
        return Ok(response);
    }
    let (model, root_sha256, producer) = parent(&store, &id, &pin)?;
    let mut request = native::Request {
        parent_sha256: pin,
        producer: producer.as_ref().map(|(id, _)| id.clone()),
        edit: None,
        rotation: None,
        revert,
    };
    let evidence = if let Some(input) = ablation_request {
        if input.variant != scratch::ablation::Variant::Plain
            || input.direction.version != behavior_direction::VERSION
        {
            return Err(ApiError::bad(
                "indexed HF ablation requires plain and a version 2 direction",
            ));
        }
        let row = crate::directions::load(&store, &input.direction.id, input.direction.version)?;
        let imported = crate::directions::import::Provenance::from_artifact(&row)?;
        if row["model_sha256"] != request.parent_sha256
            || !(row["runtime"] == "hf" && imported.is_some() && row["model_id"] == model.id
                || row["runtime"] == "qwen4_moe"
                    && imported.is_none()
                    && (row["model_id"] == id || row["model_id"] == model.id))
        {
            return Err(ApiError::bad(
                "use a direction for the exact indexed HF parent",
            ));
        }
        let fit: behavior_direction::Fit =
            serde_json::from_value(row["fit"].clone()).map_err(ApiError::storage)?;
        let direction = fit
            .layers
            .into_iter()
            .find(|layer| layer.layer == input.direction.layer)
            .and_then(|layer| layer.unit_vector)
            .ok_or_else(|| ApiError::bad("the source layer has no nonzero direction"))?;
        request.edit = Some(native::Edit {
            direction,
            settings: input.settings(),
            include_embeddings: input.include_embeddings,
        });
        Some(input.indexed_evidence(imported))
    } else {
        None
    };
    let rotation = match rotation_request {
        Some(input) => {
            let (pairs, evidence) = rotate::bind(&store, &input, "qwen4_moe_fused")?;
            request.rotation = Some(pairs);
            Some(evidence)
        }
        None => None,
    };
    request.plan().map_err(|e| ApiError::bad(e.to_string()))?;
    if store.scratch_reserved().map_err(ApiError::storage)? >= LIMIT {
        return Err(conflict("scratch revision limit reached"));
    }
    let hosts = app.effective_hosts().map_err(ApiError::storage)?;
    let editor = hosts
        .iter()
        .find(|host| host.id == model.host)
        .and_then(|host| host.remote_editor)
        .filter(|editor| {
            producer
                .as_ref()
                .is_none_or(|(_, original)| editor == original)
        })
        .ok_or_else(|| {
            conflict("enable the same remote SafeTensors editor on the source worker")
        })?;
    let bound = Bound {
        parent: id,
        root_sha256,
        request,
        ablation: evidence,
        rotation,
    };
    let (mut job, envelope) = jobs::private_job(native::JOB, vec![model], json!(bound));
    job.scratch_job = true;
    job.remote_editor = Some(editor);
    job.options.clear();
    if candidates(&job, &envelope, &hosts).is_empty() {
        return Err(conflict(
            "enable the remote SafeTensors editor on the source worker",
        ));
    }
    let tx = store.submission_transaction().map_err(ApiError::storage)?;
    Store::enqueue(&tx, &job, &envelope, submission).map_err(ApiError::storage)?;
    tx.commit().map_err(ApiError::storage)?;
    Ok((StatusCode::ACCEPTED, Json(job)).into_response())
}

pub(crate) fn wire(envelope: &Envelope) -> std::result::Result<Vec<u8>, crate::Error> {
    let bound: Bound = serde_json::from_value(json!(envelope.options))?;
    Ok(serde_json::to_vec(&json!({
        "kind":native::JOB, "inputs":envelope.inputs, "options":bound.request
    }))?)
}

pub(crate) fn finish(
    store: &Store,
    job: &Job,
    result: &Value,
) -> std::result::Result<(Revision, Value), crate::Error> {
    let envelope = store.envelope(&job.id)?;
    let bound: Bound = serde_json::from_value(json!(envelope.options))?;
    let editor = job
        .remote_editor
        .ok_or("indexed scratch editor is missing")?;
    let (root, root_sha, producer) = parent(store, &bound.parent, &bound.request.parent_sha256)
        .map_err(|_| "indexed HF parent is no longer available")?;
    if root.host != job.host
        || !matches!(envelope.inputs.as_slice(), [input] if input.id == root.id && input.path == root.path && input.kind == root.kind)
        || producer
            .as_ref()
            .is_some_and(|(_, generation)| *generation != editor)
        || producer.as_ref().map(|(id, _)| id) != bound.request.producer.as_ref()
        || root_sha != bound.root_sha256
        || store.scratch_count()? >= LIMIT
        || result["kind"] != native::JOB
        || result.as_object().is_none_or(|obj| obj.len() != 2)
    {
        return Err("indexed HF worker or parent changed before receipt commit".into());
    }
    let report: native::Report = serde_json::from_value(result["report"].clone())?;
    report.verify(&bound.request)?;
    if let Some(rotation) = &bound.request.rotation {
        // The worker can report only down projections of the listed layers.
        let listed = |name: &str| {
            rotation.pairs.iter().any(|[layer, ..]| {
                name.strip_prefix(&format!("model.language_model.layers.{layer}.mlp."))
                    .is_some_and(|rest| {
                        matches!(rest, "experts.down_proj" | "shared_expert.down_proj.weight")
                    })
            })
        };
        if !report.tensors.iter().all(|tensor| listed(&tensor.name)) {
            return Err("indexed rotation changed a tensor outside its list".into());
        }
    }
    if bound.request.revert {
        let old = store
            .scratch(&bound.parent)?
            .and_then(|row| row.provenance.indexed_hf)
            .ok_or("indexed scratch revert is missing its manifest")?;
        if old.parent_files != report.child {
            return Err("indexed scratch revert did not restore the immediate parent".into());
        }
    }
    let sha = report.revision_sha256;
    let row = Revision {
        id: job.id.clone(),
        kind: native::JOB.into(),
        state: RevisionState::Scratch,
        sha256: sha.clone(),
        qualification: "not release-qualified".into(),
        library_model_id: None,
        provenance: Provenance {
            schema: "brewery.scratch-provenance.v1".into(),
            parent_id: bound.parent,
            parent_sha256: bound.request.parent_sha256,
            revision_id: job.id.clone(),
            revision_sha256: sha.clone(),
            worker: job.host.clone(),
            method: if bound.request.revert {
                "revert"
            } else if bound.ablation.is_some() {
                "ablate_direction"
            } else if bound.rotation.is_some() {
                "rotate_neurons"
            } else {
                "copy"
            }
            .into(),
            operations: vec![],
            merge: None,
            pruning: None,
            pruning_trace: None,
            ablation: bound.ablation,
            rotation: bound.rotation,
            tensors: report.tensors,
            tool: "brewery indexed HF scratch editor".into(),
            tool_version: env!("CARGO_PKG_VERSION").into(),
            runtime_version: "native-cpu-v1".into(),
            locate_edit: None,
            heretic: None,
            contrastive_lora: None,
            created_at_ms: now(),
            compiled_program: None,
            indexed_hf: Some(Evidence {
                root_model: root.id,
                root_sha256: root_sha,
                editor: Some(editor),
                parent_files: report.parent,
                revision_files: report.child,
            }),
        },
        delta: report.delta,
        files_discarded_at_ms: None,
        files_removed_by: None,
        check_bundle: None,
        gguf: None,
    };
    Ok((
        row,
        json!({
            "scratch_id":job.id, "sha256":sha, "qualification":"not release-qualified"
        }),
    ))
}
