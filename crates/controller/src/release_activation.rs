use crate::{App, Error, web::ApiError};
use axum::{
    Json,
    extract::{Request, State},
    http::{Method, StatusCode},
    middleware::Next,
    response::Response,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::{OwnedRwLockReadGuard, RwLock};

#[derive(Default)]
pub(crate) struct Activation {
    path: Option<PathBuf>,
    // A ready response is a barrier: mutations that started before the drain
    // finished their handlers before we check the persisted queues.
    mutations: Arc<RwLock<()>>,
}

#[derive(Clone)]
pub(crate) struct MutationLease {
    _guard: Arc<OwnedRwLockReadGuard<()>>,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Draining,
    Activating,
    Succeeded,
    Aborted,
    RolledBack,
    RollbackFailed,
}

impl Phase {
    fn guards_writes(self) -> bool {
        matches!(
            self,
            Self::Draining | Self::Activating | Self::RollbackFailed
        )
    }
}

#[derive(Deserialize, Serialize)]
struct Receipt {
    id: String,
    release: String,
    state: Phase,
    message: String,
}

impl Activation {
    pub(crate) fn new(data: &Path) -> Result<Self, Error> {
        let path =
            if std::env::var_os("BREWERY_RELEASE_ACTIVATION").as_deref() == Some("1".as_ref()) {
                Some(data.canonicalize()?.join("release-activation.json"))
            } else {
                None
            };
        Ok(Self {
            path,
            ..Self::default()
        })
    }

    fn receipt(&self) -> Result<Option<Receipt>, ApiError> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        match fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(ApiError::storage),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(ApiError::storage(err)),
        }
    }
}

pub(crate) async fn status(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    let _barrier = app.activation.mutations.write().await;
    let Some(receipt) = app.activation.receipt()? else {
        let state = if app.activation.path.is_some() {
            "idle"
        } else {
            "disabled"
        };
        return Ok(Json(json!({"state":state})));
    };
    let mut reply = json!(receipt);
    if receipt.state.guards_writes() {
        let store = app.store.lock().map_err(ApiError::storage)?;
        let busy = store.activation_busy().map_err(ApiError::storage)? || app.agent.tool_active();
        reply["busy"] = json!(busy);
        if receipt.state == Phase::Draining && !busy {
            reply["state"] = json!("ready");
        }
    }
    Ok(Json(reply))
}

pub(crate) async fn admission(
    State(app): State<Arc<App>>,
    mut req: Request,
    next: Next,
) -> Result<Response, ApiError> {
    if app.activation.path.is_none() || req.method().is_safe() {
        return Ok(next.run(req).await);
    }
    let admitted = app.activation.mutations.clone().read_owned().await;
    if let Some(receipt) = app.activation.receipt()?
        && receipt.state.guards_writes()
        && !(receipt.state == Phase::Draining && is_cancel(&req))
    {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "Controller is draining for release activation; check /api/releases/activation.".into(),
        ));
    }
    let lease = MutationLease {
        _guard: Arc::new(admitted),
    };
    req.extensions_mut().insert(lease.clone());
    Ok(next.run(req).await)
}

fn is_cancel(req: &Request) -> bool {
    let path = req
        .uri()
        .path()
        .strip_prefix("/api")
        .unwrap_or(req.uri().path());
    req.method() == Method::POST
        && matches!(
            path.split('/').collect::<Vec<_>>().as_slice(),
            ["", "jobs" | "conversions", _, "cancel"] | ["", "agent", "sessions", _, "cancel"]
        )
}
