//! Bounded KL-anchored Contrastive LoRA / DPO scratch job submission and commit.
use super::*;
use crate::{
    domain::Job,
    web::{read_submission, replay},
};
use axum::response::Response;
use brewery_worker::{
    contrastive_lora::{self, Options, Receipt, Request},
    weight_source::scratch::indexed as hf,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) async fn submit(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Request>,
) -> Result<Response> {
    let body = read(payload)?;
    body.validate()
        .map_err(|error| ApiError::bad(error.to_string()))?;
    let (_, submission) =
        read_submission(&headers, "scratch-contrastive-lora", Ok(Json((&id, &body))))?;
    enqueue(&app, &id, &body, submission.as_ref())
}

pub(crate) fn enqueue(
    app: &App,
    id: &str,
    body: &Request,
    submission: Option<&Submission<'_>>,
) -> Result<Response> {
    body.validate()
        .map_err(|error| ApiError::bad(error.to_string()))?;
    let mut store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(response) = replay(&store, submission)? {
        return Ok(response);
    }
    let row = visible(&store, id)?;
    if row.is_compiled_program() || row.is_hgn() {
        return Err(conflict(
            "contrastive_lora requires a SafeTensors or indexed HF scratch parent",
        ));
    }
    if row.state != RevisionState::Scratch || row.sha256 != body.sha256 {
        return Err(conflict(
            "use the current SHA-256 of an unrequested scratch revision",
        ));
    }
    let eval_set = store
        .evaluation_set(&body.set)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("evaluation set"))?;
    let tune_sha256 = eval_set
        .tune_pin()
        .ok_or_else(|| ApiError::bad("evaluation set does not have a tune/fit partition"))?;
    if store.scratch_reserved().map_err(ApiError::storage)? >= LIMIT {
        return Err(conflict("scratch revision limit reached"));
    }
    let (source, kind_pin) = if row.is_indexed_hf() {
        (
            jobs::input(&store, &row, hf::PRIVATE, "hf"),
            row.sha256.clone(),
        )
    } else {
        (
            jobs::input(&store, &row, scratch::MODEL, "safetensors"),
            row.sha256.clone(),
        )
    };
    let options = Options::from_request(row.id.clone(), body, tune_sha256)
        .map_err(|error| ApiError::bad(error.to_string()))?;
    let options_value = serde_json::to_value(&options).map_err(ApiError::storage)?;
    let pins = BTreeMap::from([(source.path.clone(), kind_pin)]);
    let (job, mut envelope) = jobs::private_job(contrastive_lora::JOB, vec![source], options_value);
    envelope.scratch_pins = pins;
    jobs::enqueue(
        app,
        &mut store,
        job,
        envelope,
        submission,
        StatusCode::CREATED,
    )
}

pub(crate) fn finish(
    store: &Store,
    job: &Job,
    result: &Value,
) -> std::result::Result<(Revision, Value), crate::Error> {
    let envelope = store.envelope(&job.id)?;
    let options = Options::parse(&Value::Object(envelope.options))?;
    let parent_row = store
        .scratch(&options.parent_id)?
        .ok_or("contrastive_lora scratch parent disappeared")?;
    if parent_row.state != RevisionState::Scratch || parent_row.sha256 != options.sha256 {
        return Err("contrastive_lora parent changed before commit".into());
    }
    if store.scratch_count()? >= LIMIT || store.scratch(&job.id)?.is_some() {
        return Err(
            "scratch revision limit reached or contrastive_lora job already committed".into(),
        );
    }
    let receipt: Receipt = serde_json::from_value(result.clone())?;
    receipt.validate(options.steps)?;
    let child_sha256 = receipt
        .export_sha256
        .clone()
        .unwrap_or_else(|| options.sha256.clone());

    let metadata = json!({
        "set": options.set,
        "tune_sha256": options.tune_sha256,
        "split": options.split,
        "rank": options.rank,
        "alpha": options.alpha,
        "steps": options.steps,
        "learning_rate": options.learning_rate,
        "kl_beta": options.kl_beta,
        "max_rows_per_side": options.max_rows_per_side,
        "target_modules": options.target_modules,
        "merge": options.merge,
        "final_loss": receipt.final_loss,
        "mean_kl": receipt.mean_kl,
        "steps_completed": receipt.steps_completed,
        "tensors_merged": receipt.tensors_merged,
    });

    let provenance = Provenance {
        indexed_hf: None,
        ablation: None,
        schema: "brewery.scratch-provenance.v1".into(),
        parent_id: parent_row.id.clone(),
        parent_sha256: parent_row.sha256.clone(),
        revision_id: job.id.clone(),
        revision_sha256: child_sha256.clone(),
        worker: job.host.clone(),
        method: contrastive_lora::JOB.into(),
        operations: Vec::new(),
        merge: None,
        pruning: None,
        pruning_trace: None,
        tensors: parent_row.provenance.tensors.clone(),
        tool: "Model Brewery Contrastive LoRA".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        runtime_version: "offline-peft-bf16".into(),
        heretic: None,
        locate_edit: None,
        contrastive_lora: Some(metadata),
        created_at_ms: now(),
        compiled_program: None,
        rotation: None,
    };

    let safe_result = json!({
        "scratch_id": job.id,
        "sha256": child_sha256,
        "method": contrastive_lora::JOB,
        "final_loss": receipt.final_loss,
        "mean_kl": receipt.mean_kl,
        "steps_completed": receipt.steps_completed,
        "tensors_merged": receipt.tensors_merged,
        "qualification": "not release-qualified",
    });

    let child = Revision {
        id: job.id.clone(),
        kind: "scratch".into(),
        state: RevisionState::Scratch,
        sha256: child_sha256.clone(),
        qualification: "not release-qualified".into(),
        library_model_id: None,
        provenance,
        delta: Summary {
            schema: "brewery.contrastive-lora-summary.v1".into(),
            parent_sha256: parent_row.sha256,
            revision_sha256: child_sha256,
            changed_tensors: receipt.tensors_merged,
            changed_bytes: 0,
            delta_bytes: 0,
            delta_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
        },
        files_discarded_at_ms: None,
        files_removed_by: None,
        check_bundle: None,
        gguf: None,
    };
    Ok((child, safe_result))
}
