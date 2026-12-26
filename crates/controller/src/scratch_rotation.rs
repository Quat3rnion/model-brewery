//! Bind `rotate_neurons` to an immutable rotation list and a scratch parent.
use super::*;
use brewery_worker::weight_source::scratch::rotation::Rotation;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub(super) sha256: String,
    rotation_list_id: String,
    rotation_list_sha256: String,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Evidence {
    pub(super) list_id: String,
    list_sha256: String,
    source_sha256: String,
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    layout: String,
    pairs: usize,
}

/// The pairs for the editor and the provenance of the list they come from.
pub(super) fn bind(store: &Store, request: &Request, layout: &str) -> Result<(Rotation, Evidence)> {
    let list = store
        .rotation_list(&request.rotation_list_id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("rotation list"))?;
    if list.sha256 != request.rotation_list_sha256 {
        return Err(ApiError::bad("rotation list SHA-256 mismatch"));
    }
    let pairs = store.rotation_pairs(&list.id).map_err(ApiError::storage)?;
    Ok((
        Rotation {
            list_sha256: list.sha256.clone(),
            pairs,
        },
        Evidence {
            list_id: list.id,
            list_sha256: list.sha256,
            source_sha256: list.source_sha256,
            name: list.name,
            source: list.source,
            layout: layout.into(),
            pairs: list.pairs,
        },
    ))
}

pub(super) async fn model(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Request>,
) -> Result<axum::response::Response> {
    use axum::response::IntoResponse;
    let request = read(payload)?;
    if super::hgn_edit::is_parent(&app, &id)? {
        return Err(conflict(
            "rotate_neurons needs standalone SafeTensors or indexed Qwen4 MoE weights",
        ));
    }
    if super::indexed::is_parent(&app, &id)? {
        return super::indexed::rotate(&app, id, request, &headers);
    }
    Ok(mutate(
        app,
        headers,
        "scratch-rotate-neurons",
        Some(id),
        request,
        |app, target, request, key| {
            let (rotation, evidence) = {
                let store = app.store.lock().map_err(ApiError::storage)?;
                bind(&store, &request, "dense_mlp")?
            };
            build_special(
                app,
                request_id(target)?,
                Some(request.sha256),
                Vec::new(),
                None,
                Some(NativeEdit::Rotate(rotation, evidence)),
                key,
            )
        },
    )
    .await?
    .into_response())
}
