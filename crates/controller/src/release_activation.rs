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

    /// Admit one step of a controller task, like a mutation. None while an
    /// activation takes no new work.
    pub(crate) async fn step_lease(
        &self,
    ) -> Result<Option<tokio::sync::OwnedRwLockReadGuard<()>>, ApiError> {
        if self.path.is_none() {
            return Ok(Some(self.mutations.clone().read_owned().await));
        }
        let lease = self.mutations.clone().read_owned().await;
        let draining = crate::blocking(|| self.receipt())?
            .is_some_and(|receipt| receipt.state.guards_writes());
        Ok((!draining).then_some(lease))
    }

    fn receipt(&self) -> Result<Option<Receipt>, ApiError> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        let read = || match fs::read(path) {
            Ok(bytes) => serde_json::from_slice::<Receipt>(&bytes)
                .map(Some)
                .map_err(ApiError::storage),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(ApiError::storage(err)),
        };
        let receipt = read()?;
        if receipt.as_ref().is_none_or(|r| r.state != Phase::Draining)
            || activator_alive(path).map_err(ApiError::storage)?
        {
            return Ok(receipt);
        }
        // Read again: the activator may have written its last state and
        // released the lock between the first read and the lock test.
        Ok(read()?.map(|mut receipt| {
            if receipt.state == Phase::Draining {
                receipt.state = Phase::Aborted;
                receipt.message =
                    "The activator stopped during the drain. The release did not change.".into();
            }
            receipt
        }))
    }
}

/// The activator holds an exclusive lock on `release-activation.lock`, next to
/// the receipt, for its whole life.
fn activator_alive(receipt: &Path) -> io::Result<bool> {
    let file = match fs::File::open(receipt.with_extension("lock")) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    match fs2::FileExt::try_lock_shared(&file) {
        Ok(()) => Ok(false),
        Err(error) if error.kind() == fs2::lock_contended_error().kind() => Ok(true),
        Err(error) => Err(error),
    }
}

pub(crate) async fn status(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    let Some(receipt) = crate::blocking(|| app.activation.receipt())? else {
        let state = if app.activation.path.is_some() {
            "idle"
        } else {
            "disabled"
        };
        return Ok(Json(json!({"state":state})));
    };
    let mut reply = json!(receipt);
    if receipt.state.guards_writes() {
        // Never wait for the write side: a queued writer holds back each new
        // mutation, a cancel included. A held lease already means "busy".
        let barrier = app.activation.mutations.try_write();
        let busy = (receipt.state == Phase::Draining && barrier.is_err())
            || app
                .read_store(|store| store.activation_busy())
                .map_err(ApiError::storage)?
            || app.agent.tool_active()
            || app.live.has_active();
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
    if let Some(receipt) = crate::blocking(|| app.activation.receipt())?
        && receipt.state.guards_writes()
        && !(receipt.state == Phase::Draining && is_cancel(&req))
    {
        return Ok(crate::web::envelope(
            StatusCode::SERVICE_UNAVAILABLE,
            "release_draining",
            "Controller is draining for release activation; check /api/releases/activation.",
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
            ["", "jobs" | "conversions" | "flows", _, "cancel"]
                | ["", "agent", "sessions", _, "cancel"]
                | ["", "live", "self-edit", _, "cancel"]
        )
}
