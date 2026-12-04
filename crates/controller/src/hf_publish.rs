//! Operator-only admission for Hugging Face writes.
use crate::{
    App,
    domain::{Envelope, Job, Model, NewJob, State, candidates},
    scratch,
    store::Store,
    web::{ApiError, read_submission, replay},
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State as AxumState, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use brewery_worker::hf_download::{PUBLISH, PublishRequest, PublishSpec, is_commit};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

type Result<T> = std::result::Result<T, ApiError>;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model_id: String,
    repo_id: String,
    source_sha256: String,
    override_reason: Option<String>,
}

pub(crate) fn router() -> Router<Arc<App>> {
    Router::new().route(
        "/admin/hf-publish",
        post(submit).layer(DefaultBodyLimit::max(4096)),
    )
}

pub(crate) fn authenticate<'a>(app: &'a App, headers: &HeaderMap) -> Result<&'a str> {
    app.hf_operator
        .as_ref()
        .and_then(|auth| auth.authenticate(headers))
        .ok_or_else(|| {
            ApiError(
                StatusCode::FORBIDDEN,
                "Hugging Face operator credentials required".into(),
            )
        })
}

fn blocked(message: &str) -> ApiError {
    ApiError(StatusCode::CONFLICT, message.into())
}

async fn submit(
    AxumState(app): AxumState<Arc<App>>,
    headers: HeaderMap,
    payload: std::result::Result<Json<Request>, JsonRejection>,
) -> Result<Response> {
    let operator = authenticate(&app, &headers)?;
    let (request, submission) = read_submission(&headers, PUBLISH, payload)?;
    if submission.is_none() {
        return Err(ApiError::bad(
            "Hugging Face publication requires an Idempotency-Key",
        ));
    }
    let options = PublishRequest {
        repo_id: request.repo_id,
        source_sha256: request.source_sha256,
        override_reason: request.override_reason,
    };
    options
        .validate()
        .map_err(|e| ApiError::bad(e.to_string()))?;
    brewery_worker::token(&request.model_id)
        .map_err(|_| ApiError::bad("invalid Library or scratch ID"))?;
    let store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(response) = replay(&store, submission.as_ref())? {
        return Ok(response);
    }
    let (input, producer, editor, provenance, scratch_check) = if let Some(model) =
        store.model(&request.model_id).map_err(ApiError::storage)?
    {
        if !matches!(model.kind.as_str(), "hf" | "safetensors" | "gguf") {
            return Err(ApiError::bad(
                "publish requires a SafeTensors or GGUF artifact",
            ));
        }
        if model
            .sha256
            .as_deref()
            .is_some_and(|pin| pin != options.source_sha256)
        {
            return Err(blocked("publish requires the current Library SHA-256"));
        }
        let provenance = library_origin(&store, &model)?;
        (model, None, None, provenance, None)
    } else {
        let source = scratch::hf_publish_source(&store, &request.model_id, &options.source_sha256)?;
        (
            source.model,
            source.producer,
            source.editor,
            source.provenance,
            source.runtime_check,
        )
    };
    let runtime_check =
        passing_runtime_check(&store, &request.model_id, &options.source_sha256)?.or(scratch_check);
    if runtime_check.is_none() && options.override_reason.is_none() {
        return Err(blocked(
            "no passing runtime check for this exact artifact; provide an operator override reason to publish anyway",
        ));
    }
    let spec = PublishSpec {
        repo_id: options.repo_id,
        source_sha256: options.source_sha256,
        override_reason: options.override_reason,
        operator: operator.into(),
        runtime_check,
        provenance,
        producer,
    };
    let options = serde_json::to_value(spec).map_err(ApiError::storage)?;
    let (mut job, envelope) = NewJob {
        kind: PUBLISH.into(),
        host: None,
        input_ids: vec![input.id.clone()],
        options: options
            .as_object()
            .expect("serialized publish spec")
            .clone(),
        prompt_id: None,
        prompt: None,
    }
    .records(
        input.host.clone(),
        vec![input],
        None,
        crate::gguf::Format::Hgn,
    );
    job.remote_editor = editor;
    if candidates(
        &job,
        &envelope,
        &app.effective_hosts().map_err(ApiError::storage)?,
    )
    .is_empty()
    {
        return Err(blocked(
            "the source worker is not available for Hugging Face publication",
        ));
    }
    let tx = store.submission_transaction().map_err(ApiError::storage)?;
    Store::enqueue(&tx, &job, &envelope, submission.as_ref()).map_err(ApiError::storage)?;
    tx.commit().map_err(ApiError::storage)?;
    Ok((StatusCode::CREATED, Json(job)).into_response())
}

pub(crate) fn library_origin(store: &Store, model: &Model) -> Result<Option<Value>> {
    let Some(producer) = &model.job_id else {
        return Ok(Some(json!({"library_model_id":model.id})));
    };
    let result = store
        .job_result(producer)
        .map_err(ApiError::storage)?
        .unwrap_or(Value::Null);
    let upstream = result["repo_id"]
        .as_str()
        .zip(result["commit"].as_str())
        .and_then(|(repo, commit)| {
            (result["verified"] == true
                && is_commit(commit)
                && brewery_worker::hf_download::Spec::parse(&json!({"repo_id":repo})).is_ok())
            .then(|| json!({"repo_id":repo,"commit":commit}))
        });
    Ok(Some(
        json!({"library_model_id":model.id,"producer_job_id":producer,"upstream":upstream}),
    ))
}

fn passing_runtime_check(store: &Store, model_id: &str, sha256: &str) -> Result<Option<Value>> {
    // The runtime workflow workstream will supply this lookup. Keep the
    // admission contract limited to the exact artifact identity and one
    // card-safe record. No caller can create a passing record in this API.
    store
        .hf_runtime_evidence(model_id, sha256)
        .map_err(ApiError::storage)
}

pub(crate) fn settle(job: &mut Job, envelope: &Envelope, result: &mut Option<Value>) {
    let valid = PublishSpec::parse(&Value::Object(envelope.options.clone())).and_then(|spec| {
        brewery_worker::hf_download::verify_publication(
            &spec,
            &json!(envelope.inputs[0].id),
            result.as_ref().unwrap_or(&Value::Null),
        )
    });
    if valid.is_ok() {
        return;
    }
    job.state = State::Failed;
    job.progress = "Hugging Face publication was not verified".into();
    job.error =
        Some("Publication receipt was invalid; inspect the destination before retrying".into());
    job.has_result = false;
    *result = None;
}
