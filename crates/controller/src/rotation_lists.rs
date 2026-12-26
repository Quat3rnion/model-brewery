//! Imported rotation lists for `rotate_neurons`. A list is immutable and inert:
//! bounded integers. Import and delete are ordinary workbench writes.
use crate::{
    App,
    domain::{id, now},
    web::{ApiError, has_json},
};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Query, State, rejection::BytesRejection},
    http::{HeaderMap, StatusCode},
    routing::get,
};
use brewery_worker::weight_source::scratch::rotation;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::sync::Arc;

const MAX_LISTS: u32 = 200;
const MAX_PAGE: usize = 1000;

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct LayerCount {
    layer: u32,
    pairs: usize,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct Artifact {
    pub(crate) id: String,
    schema: String,
    pub(crate) name: String,
    /// Where the list came from, as the operator wrote it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) source: Option<String>,
    /// Of the canonical serialization.
    pub(crate) sha256: String,
    /// Of the imported file.
    pub(crate) source_sha256: String,
    pub(crate) pairs: usize,
    created_at_ms: u64,
    layers: Vec<LayerCount>,
    /// `imported`, or `scored` for a list that `score_neurons` made.
    #[serde(default = "imported")]
    origin: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scored: Option<Scored>,
}

fn imported() -> String {
    "imported".into()
}

/// What made a scored list.
#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct Scored {
    pub(crate) job_id: String,
    pub(crate) answer_run_id: String,
    pub(crate) scratch_id: String,
    pub(crate) revision_sha256: String,
    pub(crate) settings: brewery_worker::neuron_score::Settings,
}

fn artifact(
    name: String,
    source: Option<String>,
    source_sha256: Option<String>,
    pairs: &[rotation::Pair],
    scored: Option<Scored>,
) -> Artifact {
    let mut counts = std::collections::BTreeMap::<u32, usize>::new();
    for pair in pairs {
        *counts.entry(pair[0]).or_default() += 1;
    }
    let sha256 = rotation::digest(pairs);
    Artifact {
        id: id(),
        schema: rotation::SCHEMA.into(),
        name,
        source,
        source_sha256: source_sha256.unwrap_or_else(|| sha256.clone()),
        sha256,
        pairs: pairs.len(),
        created_at_ms: now(),
        layers: counts
            .into_iter()
            .map(|(layer, pairs)| LayerCount { layer, pairs })
            .collect(),
        origin: if scored.is_some() {
            "scored".into()
        } else {
            imported()
        },
        scored,
    }
}

/// Keep a list that a score job made. The import limit does not apply: the
/// work of the job must not be lost.
pub(crate) fn keep(
    store: &crate::store::Store,
    name: String,
    pairs: &[rotation::Pair],
    scored: Scored,
) -> Result<Artifact, crate::Error> {
    rotation::check(pairs)?;
    let list = artifact(name, None, None, pairs, Some(scored));
    store.insert_rotation_list(&list, pairs)?;
    Ok(list)
}

pub fn router() -> Router<Arc<App>> {
    Router::new()
        .route(
            "/rotation-lists",
            get(list)
                .post(import)
                .layer(DefaultBodyLimit::max(rotation::MAX_FILE)),
        )
        .route("/rotation-lists/{id}", get(get_list).delete(remove))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Import {
    name: String,
    source: Option<String>,
}

fn text(value: &str, limit: usize) -> bool {
    !value.trim().is_empty() && value.len() <= limit && !value.chars().any(char::is_control)
}

async fn import(
    State(app): State<Arc<App>>,
    Query(query): Query<Import>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<(StatusCode, Json<Artifact>), ApiError> {
    // The body is the list file. Require the JSON media type, as the other
    // writes do: a browser form cannot send it.
    if !has_json(&headers) {
        return Err(ApiError(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "use application/json for this POST".into(),
        ));
    }
    let body = body.map_err(|e| ApiError(e.status(), "the rotation list exceeds 8 MiB".into()))?;
    let source = query.source.filter(|source| !source.is_empty());
    if !text(&query.name, 200) || source.as_deref().is_some_and(|s| !text(s, 2048)) {
        return Err(ApiError::bad(
            "give a name of 1 to 200 bytes and a source of at most 2048 bytes, without control characters",
        ));
    }
    crate::blocking(|| {
        let pairs = rotation::parse(&body).map_err(|e| ApiError::bad(e.to_string()))?;
        let list = artifact(
            query.name,
            source,
            Some(format!("{:x}", Sha256::digest(&body))),
            &pairs,
            None,
        );
        let store = app.store.lock().map_err(ApiError::storage)?;
        if store.rotation_list_count().map_err(ApiError::storage)? >= MAX_LISTS {
            return Err(ApiError(
                StatusCode::CONFLICT,
                "rotation list limit reached; delete an unused list".into(),
            ));
        }
        store
            .insert_rotation_list(&list, &pairs)
            .map_err(ApiError::storage)?;
        Ok((StatusCode::CREATED, Json(list)))
    })
}

async fn list(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    Ok(Json(
        json!({"rotation_lists": store.rotation_lists().map_err(ApiError::storage)?}),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Page {
    #[serde(default)]
    offset: usize,
    limit: Option<usize>,
}

async fn get_list(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    Query(page): Query<Page>,
) -> Result<Json<Value>, ApiError> {
    let limit = page.limit.unwrap_or(100);
    if !(1..=MAX_PAGE).contains(&limit) {
        return Err(ApiError::bad("limit must be from 1 to 1000"));
    }
    let (list, pairs) = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        let list = store
            .rotation_list(&id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("rotation list"))?;
        (list, store.rotation_pairs(&id).map_err(ApiError::storage)?)
    };
    let edits: Vec<Value> = pairs
        .iter()
        .skip(page.offset)
        .take(limit)
        .map(|[layer, i, j]| json!(["r", layer, [i, j], 90]))
        .collect();
    let mut reply = serde_json::to_value(list).map_err(ApiError::storage)?;
    reply["offset"] = json!(page.offset);
    reply["edits"] = json!(edits);
    Ok(Json(reply))
}

async fn remove(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    store
        .rotation_list(&id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("rotation list"))?;
    if store.rotation_list_used(&id).map_err(ApiError::storage)? {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "a scratch revision or an active job uses this rotation list".into(),
        ));
    }
    store.delete_rotation_list(&id).map_err(ApiError::storage)?;
    Ok(StatusCode::NO_CONTENT)
}
