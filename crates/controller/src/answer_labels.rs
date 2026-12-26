//! Hand labels and judge calibration. The labels and the texts stay in the
//! worker cache: the controller passes one answer to the operator's browser on
//! demand and keeps only the calibration counts.
use crate::{
    App,
    domain::now,
    scratch::answers::CalibrationRecord,
    web::{ApiError, read},
};
use axum::{
    Json, Router,
    extract::{Query, State, rejection::JsonRejection},
    http::StatusCode,
    routing::{get, post},
};
use brewery_worker::{
    answer_cache::{LabelPage, Reply, Request},
    judge::Class,
};
use serde::Deserialize;
use std::sync::Arc;

type Result<T> = std::result::Result<T, ApiError>;
type Payload<T> = std::result::Result<Json<T>, JsonRejection>;

pub fn router() -> Router<Arc<App>> {
    Router::new()
        .route("/answer-labels", get(next).post(label))
        .route("/answer-labels/undo", post(undo))
        .route("/judge-calibrations", get(list).post(calibrate))
}

/// The cache of a host is that of its local editor, or of its remote one.
async fn cache(app: &App, host: &str, request: Request) -> Result<Reply> {
    let editor = if app.local_edit.get(host).is_some() {
        None
    } else {
        app.effective_hosts()
            .map_err(ApiError::storage)?
            .iter()
            .find(|entry| entry.id == host)
            .and_then(|entry| entry.remote_editor)
            .map(Some)
            .ok_or_else(|| ApiError::not_found("weight editor"))?
    };
    app.dispatcher
        .answers(host, editor, "labels", &request)
        .await
        .map_err(|error| {
            // A label that no longer fits is the usual refusal.
            eprintln!("Answer cache request failed: {error}");
            ApiError(
                StatusCode::CONFLICT,
                "the worker refused this request; load the next answer".into(),
            )
        })
}

async fn page(app: &App, host: &str, request: Request) -> Result<Json<LabelPage>> {
    match cache(app, host, request).await? {
        Reply::Labels(page) => Ok(Json(page)),
        _ => Err(ApiError::storage("unexpected answer cache reply")),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Next {
    host: String,
    #[serde(default)]
    skip: String,
}

async fn next(State(app): State<Arc<App>>, Query(query): Query<Next>) -> Result<Json<LabelPage>> {
    let skip: Vec<_> = query
        .skip
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if skip.len() > 100 || !skip.iter().all(|s| brewery_worker::is_digest(s)) {
        return Err(ApiError::bad("skip takes at most 100 digests"));
    }
    page(&app, &query.host, Request::Next { skip }).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Label {
    host: String,
    digest: String,
    class: Class,
}

async fn label(State(app): State<Arc<App>>, payload: Payload<Label>) -> Result<Json<LabelPage>> {
    let body = read(payload)?;
    let request = Request::Label {
        digest: body.digest,
        class: body.class,
    };
    page(&app, &body.host, request).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Host {
    host: String,
}

async fn undo(State(app): State<Arc<App>>, payload: Payload<Host>) -> Result<Json<LabelPage>> {
    let body = read(payload)?;
    page(&app, &body.host, Request::Undo).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibrate {
    host: String,
    identity: String,
}

async fn calibrate(
    State(app): State<Arc<App>>,
    payload: Payload<Calibrate>,
) -> Result<Json<CalibrationRecord>> {
    let body = read(payload)?;
    if !brewery_worker::is_digest(&body.identity) {
        return Err(ApiError::bad("identity is a SHA-256"));
    }
    let request = Request::Calibrate {
        identity: body.identity.clone(),
    };
    let Reply::Calibration(calibration) = cache(&app, &body.host, request).await? else {
        return Err(ApiError::storage("unexpected answer cache reply"));
    };
    if calibration.identity != body.identity {
        return Err(ApiError::storage("calibration of another judge"));
    }
    let store = app.store.lock().map_err(ApiError::storage)?;
    let judge_model = store
        .judge_model(&body.identity)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("answer run of this judge"))?;
    let record = CalibrationRecord {
        host: body.host,
        judge_model,
        created_at_ms: now(),
        calibration: *calibration,
    };
    store.put_calibration(&record).map_err(ApiError::storage)?;
    Ok(Json(record))
}

async fn list(State(app): State<Arc<App>>) -> Result<Json<Vec<CalibrationRecord>>> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    Ok(Json(store.calibrations().map_err(ApiError::storage)?))
}
