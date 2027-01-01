use crate::release_activation::MutationLease;
use crate::{
    App,
    conversion::{Conversion, NewConversion, StartError},
    dedupe,
    domain::{
        Envelope, Job, KINDS, NewJob, NewModel, NewPrompt, Reason, SIMPLE_WORKFLOWS,
        State as JobState, candidates, input_blocker, manual_registration_blocker,
        standard_job_host_blocker,
    },
    eligibility, feed, hf_tokens,
    idempotency::{self, Replay, Submission},
    store::{Store, history::Filter},
    suggestions::{self, SuggestError, Suggestions},
};
use axum::{
    Extension, Json, Router,
    extract::{
        DefaultBodyLimit, Path, Query, Request, State,
        rejection::{JsonRejection, QueryRejection},
    },
    http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse::KeepAlive},
    routing::{delete, get, post},
};
use brewery_worker::{
    sensitivity,
    trace::{self, ReadReply, Slice, View},
};
use serde_json::{Value, json, value::RawValue};
use sha2::{Digest as _, Sha256};
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    os::fd::AsRawFd,
    path::PathBuf,
    sync::{Arc, OnceLock},
};
use tower::ServiceExt;
use tower_http::{CompressionLevel, compression::CompressionLayer, services::ServeFile};

type Shared = Arc<App>;
type Result<T> = std::result::Result<T, ApiError>;

struct FixedJson {
    body: &'static str,
    etag: OnceLock<String>,
}

impl FixedJson {
    const fn new(body: &'static str) -> Self {
        Self {
            body,
            etag: OnceLock::new(),
        }
    }

    fn etag(&self) -> &str {
        self.etag.get_or_init(|| {
            let digest = format!("{:x}", Sha256::digest(self.body));
            format!("W/\"{}\"", &digest[..32])
        })
    }
}

static OPENAPI_JSON: FixedJson = FixedJson::new(include_str!("../../../api/openapi.json"));
static INTERP_BENCHMARK_JSON: FixedJson = FixedJson::new(include_str!(
    "../../../qualification/interp_benchmark.v1.json"
));
static PROFILE_CATALOG_JSON: FixedJson = FixedJson::new(crate::profiles::CATALOG_JSON);
static GGUF_CATALOG_JSON: FixedJson = FixedJson::new(crate::gguf::CATALOG_JSON);

pub fn router(app: Shared, listen: SocketAddr, dist: PathBuf) -> Router {
    let api = Router::new()
        .route(
            "/openapi.json",
            get(|headers: HeaderMap| async move { fixed_json(&headers, &OPENAPI_JSON) }),
        )
        .route(
            "/interp/benchmark",
            get(|headers: HeaderMap| async move { fixed_json(&headers, &INTERP_BENCHMARK_JSON) }),
        )
        .route("/state", get(state))
        .route(
            "/releases/activation",
            get(crate::release_activation::status),
        )
        .route("/conversions/eligibility", post(conversion_eligibility))
        .route("/settings", get(get_settings))
        .route(
            "/settings/{host}",
            axum::routing::put(put_settings).layer(DefaultBodyLimit::max(64 * 1024)),
        )
        .route("/settings/hf-tokens", get(get_hf_tokens))
        .route(
            "/settings/hf-token",
            get(get_hf_token_vault)
                .put(put_hf_token_vault)
                .delete(delete_hf_token_vault)
                .layer(DefaultBodyLimit::max(2048)),
        )
        .route(
            "/settings/{host}/hf-token",
            axum::routing::put(set_hf_token)
                .delete(remove_hf_token)
                .layer(DefaultBodyLimit::max(2048)),
        )
        .route("/events", get(events))
        .route(
            "/suggestions/paths",
            post(suggest_paths).layer(DefaultBodyLimit::max(32 * 1024)),
        )
        .route("/models", get(list_models).post(add_model))
        .route(
            "/models/weight-calibration",
            post(crate::backend_calibration::register),
        )
        .route("/models/{id}", delete(delete_model))
        .route("/prompts", post(add_prompt))
        .route("/prompts/{id}", delete(delete_prompt).put(update_prompt))
        .route("/jobs", get(list_jobs).post(add_job))
        .route("/jobs/{id}", get(job))
        .route("/jobs/{id}/trace", get(trace_manifest))
        .route("/jobs/{id}/sensitivity", get(crate::sensitivity::get))
        .route("/jobs/{id}/circuit", get(crate::circuit::get))
        .route("/jobs/{id}/quantization-damage", get(crate::damage::get))
        .route("/jobs/{id}/trace/tensor", get(trace_tensor))
        .route("/jobs/{id}/trace/logit-lens", get(trace_logit_lens))
        .route("/jobs/{id}/trace/model-logits", get(trace_model_logits))
        .route(
            "/jobs/{id}/trace/routing-atlas",
            get(crate::routing_atlas::get),
        )
        .route("/jobs/{id}/cancel", post(cancel))
        .route("/state/capabilities", get(crate::mcp::capabilities))
        .route("/conversions", get(list_conversions).post(add_conversion))
        .route("/conversions/history", get(conversion_history))
        .route("/conversions/{id}", get(get_conversion))
        .route("/conversions/{id}/cancel", post(cancel_conversion))
        .route(
            "/profiles",
            get(list_profiles)
                .post(save_profile)
                .layer(DefaultBodyLimit::max(512 * 1024)),
        )
        .route(
            "/profiles/{revision}/export-options",
            get(profile_export_options),
        )
        .route(
            "/profiles/catalog",
            get(|headers: HeaderMap| async move { fixed_json(&headers, &PROFILE_CATALOG_JSON) }),
        )
        .route(
            "/profiles/gguf-catalog",
            get(|headers: HeaderMap| async move { fixed_json(&headers, &GGUF_CATALOG_JSON) }),
        )
        .merge(crate::admin::router())
        .merge(crate::registered_evaluation::router())
        .merge(crate::answer_labels::router())
        .merge(crate::hf_publish::router())
        .merge(crate::flow::router())
        .merge(crate::interventions::router())
        .merge(crate::sae::router())
        .merge(crate::crosscoder::router())
        .merge(crate::findings::router())
        .merge(crate::directions::router())
        .merge(crate::rotation_lists::router())
        .merge(crate::scratch::router())
        .merge(crate::diff::router())
        .merge(crate::spectra::router())
        .merge(crate::lineage::router())
        .merge(crate::live::routes::router())
        .merge(crate::infra_hosts::router())
        .fallback(|| async { ApiError(StatusCode::NOT_FOUND, "API endpoint not found".into()) })
        .method_not_allowed_fallback(|| async {
            ApiError(
                StatusCode::METHOD_NOT_ALLOWED,
                "HTTP method not allowed".into(),
            )
        })
        .layer(DefaultBodyLimit::max(256 * 1024))
        .layer(middleware::from_fn(json_errors))
        .layer(middleware::from_fn_with_state(
            app.clone(),
            crate::release_activation::admission,
        ))
        .with_state(app.clone());
    let mcp = Arc::new(crate::mcp::Server::new(api.clone()));
    let agent = crate::agent::router(app.clone(), mcp.clone())
        .layer(middleware::from_fn(json_errors))
        .layer(middleware::from_fn_with_state(
            app,
            crate::release_activation::admission,
        ));
    // Replies can be large and repeat. The default predicate leaves event
    // streams and tiny bodies alone. The in-process MCP calls use `api`, so
    // they are not compressed.
    let gzip = CompressionLayer::new().quality(CompressionLevel::Fastest);
    Router::new()
        .nest("/api", api.merge(agent).layer(gzip.clone()))
        .merge(crate::mcp::router(mcp).layer(gzip))
        .fallback(move |req| static_asset(dist.clone(), req))
        .layer(middleware::from_fn_with_state(listen, guard))
}

/// A document that is built into the controller. A client that has it asks with
/// its ETag and gets no body. The tag is weak: compression changes the bytes.
fn fixed_json(headers: &HeaderMap, doc: &'static FixedJson) -> Response {
    let tag = doc.etag();
    let known = headers
        .get_all(header::IF_NONE_MATCH)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .any(|value| value.split(',').any(|item| item.trim() == tag));
    let validators = [
        (header::CACHE_CONTROL, "no-cache".to_owned()),
        (header::ETAG, tag.to_owned()),
    ];
    if known {
        return (StatusCode::NOT_MODIFIED, validators).into_response();
    }
    (
        validators,
        [(header::CONTENT_TYPE, "application/json")],
        doc.body,
    )
        .into_response()
}

async fn static_asset(dist: PathBuf, req: Request) -> Response {
    if !matches!(*req.method(), Method::GET | Method::HEAD) {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    let path = percent_encoding::percent_decode_str(req.uri().path()).decode_utf8();
    let Ok(path) = path else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let relative = path.strip_prefix('/').unwrap_or(&path);
    if relative
        .split('/')
        .any(|part| matches!(part, "." | "..") || part.contains('\\'))
    {
        return StatusCode::NOT_FOUND.into_response();
    }
    let mut path = dist.join(relative.trim_start_matches('/'));
    if relative.is_empty() || relative.ends_with('/') {
        path.push("index.html");
    }
    let Ok(file) = crate::blocking(|| brewery_worker::weight_source::open_regular_linked(&path))
    else {
        return StatusCode::NOT_FOUND.into_response();
    };
    // ServeFile reopens this pinned inode, not the request path. This keeps
    // HEAD, validators, ranges, and streaming without a path check/open race.
    let pinned = format!("/proc/self/fd/{}", file.as_raw_fd());
    let mime = mime_guess::from_path(&path).first_or_octet_stream();
    let response = ServeFile::new_with_mime(pinned, &mime).oneshot(req).await;
    match response {
        Ok(response) => response.into_response(),
        Err(never) => match never {},
    }
}

async fn guard(State(listen): State<SocketAddr>, req: Request, next: Next) -> Response {
    let headers = req.headers();
    let rejected = || {
        ApiError(
            StatusCode::FORBIDDEN,
            "host or origin is not allowed".into(),
        )
        .into_response()
    };
    let Some(host) = single(headers, "host").ok().flatten() else {
        return rejected();
    };
    let numeric = listen.to_string();
    let localhost = format!("localhost:{}", listen.port());
    let default_port_host =
        listen.port() == 80 && (host == "localhost" || numeric.strip_suffix(":80") == Some(host));
    if host != numeric && host != localhost && !default_port_host {
        return rejected();
    }
    // Request-target authority must agree with Host if an absolute-form URI was supplied.
    if req.uri().authority().is_some_and(|a| a.as_str() != host) {
        return rejected();
    }
    let origin = match single(headers, "origin") {
        Ok(value) if value.is_none_or(|value| value.strip_prefix("http://") == Some(host)) => value,
        _ => return rejected(),
    };
    let path = req.uri().path();
    let api = path == "/mcp" || path == "/api" || path.starts_with("/api/");
    if api {
        let fetch = match single(headers, "sec-fetch-site") {
            Ok(value @ (Some("same-origin" | "none") | None)) => value,
            _ => return rejected(),
        };
        // A no-body cancel is a simple HTML form POST. Require a browser-controlled
        // same-origin signal or the non-simple JSON media type for CLI requests.
        if req.method() == Method::POST
            && origin.is_none()
            && fetch != Some("same-origin")
            && !has_json(headers)
            // The import accepts multipart from CLI clients. It still requires
            // an explicit operator bearer (never a cookie or ambient credential).
            && !(path == "/api/admin/directions/import"
                && has_media_type(headers, "multipart/form-data"))
        {
            return ApiError(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "use application/json for this POST".into(),
            )
            .into_response();
        }
    }
    let mut response = next.run(req).await;
    let headers = response.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"),
    );
    if api && !headers.contains_key(header::CACHE_CONTROL) {
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    response
}

pub(crate) fn single<'a>(
    headers: &'a HeaderMap,
    name: &str,
) -> std::result::Result<Option<&'a str>, ()> {
    let all = headers.get_all(name);
    let mut values = all.iter();
    let value = values
        .next()
        .map(|value| value.to_str().map_err(|_| ()))
        .transpose()?;
    if values.next().is_some() {
        return Err(());
    }
    Ok(value)
}

pub(crate) fn has_json(headers: &HeaderMap) -> bool {
    has_media_type(headers, "application/json")
}

fn has_media_type(headers: &HeaderMap, media_type: &str) -> bool {
    single(headers, "content-type")
        .ok()
        .flatten()
        .and_then(|s| s.split(';').next())
        .is_some_and(|s| s.trim().eq_ignore_ascii_case(media_type))
}

async fn list_models(State(app): State<Shared>) -> Result<Json<Vec<crate::domain::Model>>> {
    app.read_store(|store| store.models())
        .map(Json)
        .map_err(ApiError::storage)
}

async fn suggest_paths(
    State(app): State<Shared>,
    payload: std::result::Result<Json<suggestions::Query>, JsonRejection>,
) -> Result<Json<Suggestions>> {
    let query = read(payload)?;
    let dispatch_config = crate::blocking(|| -> Result<_> {
        let hosts = app.effective_hosts().map_err(ApiError::storage)?;
        if query.host == "auto" || !hosts.iter().any(|host| host.id == query.host) {
            return Err(ApiError::bad("unknown worker host"));
        }
        if !query.valid_prefix() {
            return Err(ApiError::bad(
                "prefix must be empty or a normalized absolute path of at most 4096 bytes",
            ));
        }
        app.ssh_hosts
            .config_for(&[&query.host])
            .map_err(|message| ApiError(StatusCode::CONFLICT, message.into()))
    })?;
    app.suggestions
        .get(query, dispatch_config)
        .await
        .map(Json)
        .map_err(|error| {
            let (status, message) = match error {
                SuggestError::Busy => {
                    (StatusCode::SERVICE_UNAVAILABLE, "path suggestions are busy")
                }
                SuggestError::Timeout => {
                    (StatusCode::GATEWAY_TIMEOUT, "path suggestions timed out")
                }
                SuggestError::Unavailable => {
                    (StatusCode::BAD_GATEWAY, "path suggestions unavailable")
                }
            };
            ApiError(status, message.into())
        })
}

fn serialize_arc<T: serde::Serialize, S: serde::Serializer>(
    value: &Arc<T>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    value.as_ref().serialize(serializer)
}

#[derive(serde::Serialize)]
struct StateSnapshot {
    hosts: Vec<crate::domain::Host>,
    models: Vec<crate::domain::Model>,
    prompts: Vec<crate::domain::Prompt>,
    jobs: Vec<Job>,
    ended_jobs_total: u64,
    capabilities: BTreeMap<&'static str, bool>,
    #[serde(serialize_with = "serialize_arc")]
    eligibility: Arc<eligibility::Snapshot>,
    event_cursor: i64,
}

async fn state(State(app): State<Shared>) -> Result<Json<StateSnapshot>> {
    crate::blocking(|| state_snapshot(&app)).map(Json)
}

fn state_snapshot(app: &App) -> Result<StateSnapshot> {
    // Read the cursor before the data. Each change is then in the data or has
    // an ID after the cursor, so a client can only learn of it twice.
    let event_cursor = app
        .read_store(|store| store.feed_cursor())
        .map_err(ApiError::storage)?;
    let mut hosts = app.effective_hosts().map_err(ApiError::storage)?;
    for host in &mut hosts {
        host.refresh_capability_reasons();
    }
    let store = app.store.read();
    let snapshot = store.snapshot().map_err(ApiError::storage)?;
    let mut models = store.models().map_err(ApiError::storage)?;
    let jobs = store.snapshot_jobs().map_err(ApiError::storage)?;
    let producers = store
        .producers(
            &models
                .iter()
                .filter_map(|model| model.job_id.as_deref())
                .collect::<Vec<_>>(),
        )
        .map_err(ApiError::storage)?;
    let prompts = store.prompts().map_err(ApiError::storage)?;
    let ended_jobs = store.ended_jobs().map_err(ApiError::storage)?;
    drop(snapshot);
    drop(store);
    app.model_availability
        .refresh(&hosts, &producers, &mut models);
    let capabilities: BTreeMap<_, _> = KINDS
        .iter()
        .map(|&kind| (kind, hosts.iter().any(|host| host.capabilities[kind])))
        .collect();
    let eligibility = app.eligibility_snapshot(&hosts);
    Ok(StateSnapshot {
        hosts,
        models,
        prompts,
        jobs,
        ended_jobs_total: ended_jobs,
        capabilities,
        eligibility,
        event_cursor,
    })
}

async fn get_settings(State(app): State<Shared>) -> Result<Json<Value>> {
    app.read_store(|store| {
        let hosts = app.defined_hosts().map_err(ApiError::storage)?;
        let effective = app.effective_hosts().map_err(ApiError::storage)?;
        let views: Vec<_> = hosts
            .iter()
            .map(|host| {
                app.settings.view(
                    store,
                    host,
                    effective.iter().find(|entry| entry.id == host.id),
                    app.admin.is_some(),
                )
            })
            .collect::<std::result::Result<_, _>>()
            .map_err(ApiError::storage)?;
        Ok(Json(json!({"hosts": views, "trace":app.trace_policy})))
    })
}

async fn put_settings(
    State(app): State<Shared>,
    Path(id): Path<String>,
    payload: std::result::Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>> {
    use crate::settings::PutError;
    let Json(mut body) =
        payload.map_err(|error| ApiError(error.status(), "invalid settings request".into()))?;
    let binding = body
        .as_object_mut()
        .and_then(|body| body.remove("profile_binding"));
    let binding = binding
        .as_ref()
        .map(|binding| {
            binding
                .as_str()
                .ok_or_else(|| ApiError::bad("invalid settings profile binding"))
        })
        .transpose()?;
    let settings =
        serde_json::from_value::<brewery_worker::operational::Settings>(body).map_err(|_| {
            ApiError(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid settings request".into(),
            )
        })?;
    crate::blocking(|| {
        let store = app.store.lock().map_err(ApiError::storage)?;
        let hosts = app.defined_hosts().map_err(ApiError::storage)?;
        let host = hosts
            .iter()
            .find(|host| host.id == id)
            .ok_or_else(|| ApiError::not_found("host"))?;
        let native = app.settings.native(&id);
        if native.managed()
            && let Some(admin) = &app.admin
            && !admin
                .effective_hosts(std::slice::from_ref(host), &app)
                .map_err(ApiError::storage)?
                .iter()
                .any(|active| active.id == id)
        {
            return Err(ApiError(
                StatusCode::CONFLICT,
                "worker disabled by infrastructure administration".into(),
            ));
        }
        if native.managed() && store.host_has_jobs(&id).map_err(ApiError::storage)? {
            return Err(ApiError(
                StatusCode::CONFLICT,
                "worker has queued or running jobs".into(),
            ));
        }
        app.settings
            .put(&store, host, native, settings, binding)
            .map_err(|err| match err {
                PutError::NotReady(reason) => {
                    ApiError(StatusCode::SERVICE_UNAVAILABLE, reason.into())
                }
                PutError::Storage(error) => ApiError::storage(error),
                PutError::Conflict => {
                    ApiError(StatusCode::CONFLICT, "settings revision conflict".into())
                }
                PutError::Invalid(error) => ApiError::bad(error),
            })?;
        store.record_hosts_changed(&id).map_err(ApiError::storage)?;
        let effective = app.effective_hosts().map_err(ApiError::storage)?;
        let view = app
            .settings
            .view(
                &store,
                host,
                effective.iter().find(|entry| entry.id == id),
                app.admin.is_some(),
            )
            .map_err(ApiError::storage)?;
        Ok(Json(json!(view)))
    })
}

const HF_STATUS_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

async fn get_hf_tokens(State(app): State<Shared>, headers: HeaderMap) -> Result<Json<Value>> {
    let hosts = crate::blocking(|| app.effective_hosts()).map_err(ApiError::storage)?;
    let operator = crate::hf_publish::authenticate(&app, &headers).is_ok();
    let app = &app;
    // Ask all workers at once: one slow SSH worker must not delay the others.
    let statuses = futures_util::future::join_all(hosts.iter().map(|host| async move {
        let configured = if app.hf_tokens.uses_worker_settings(&host.id) {
            if !(operator
                && hf_token_enabled(host)
                && crate::blocking(|| app.hf_tokens.worker_slot_allowed(&host.id, false)))
            {
                return None;
            }
            tokio::time::timeout(HF_STATUS_TIMEOUT, async {
                hf_shared_slot(app, host).await.ok()?;
                app.dispatcher
                    .hf_token(&host.id, brewery_worker::hf_download::TokenRequest::Status)
                    .await
                    .ok()
            })
            .await
            .ok()??
        } else if host.capabilities["hf_download"] {
            crate::blocking(|| {
                hf_tokens::PrivateFile::open(app.hf_tokens.file(&host.id, false)?)
                    .and_then(|file| file.configured())
                    .ok()
            })?
        } else {
            return None;
        };
        Some(hf_tokens::Status {
            id: &host.id,
            configured,
        })
    }))
    .await
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    Ok(Json(json!({"hosts":statuses})))
}

async fn get_hf_token_vault(State(app): State<Shared>) -> Result<Json<Value>> {
    let status = app
        .read_store(|store| store.hf_token_vault_status())
        .map_err(ApiError::storage)?;
    Ok(Json(json!(status)))
}

async fn put_hf_token_vault(
    State(app): State<Shared>,
    headers: HeaderMap,
    payload: std::result::Result<Json<Box<RawValue>>, JsonRejection>,
) -> Result<Json<Value>> {
    if app.hf_operator.is_some() {
        crate::hf_publish::authenticate(&app, &headers)?;
    }
    let set: hf_tokens::Set = read_hf_token_request(payload)?;
    if set.token.is_empty()
        || !set.token.is_ascii()
        || !brewery_worker::hf_download::valid_token(&set.token)
    {
        return Err(ApiError::bad("invalid Hugging Face token format"));
    }
    let vault = crate::hf_token_vault::HfTokenVault::open(&app.data_dir).map_err(|_| {
        ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "Hugging Face token vault unavailable".into(),
        )
    })?;
    let encrypted = vault.encrypt(&set.token).map_err(|_| {
        ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "Hugging Face token vault unavailable".into(),
        )
    })?;
    let status = crate::hf_token_vault::HfTokenStatus {
        configured: true,
        updated_at_ms: Some(encrypted.updated_at_ms),
        hint: Some(encrypted.hint.clone()),
    };
    app.with_store(|store| store.put_hf_token_vault(&encrypted))
        .map_err(ApiError::storage)?;
    Ok(Json(json!(status)))
}

async fn delete_hf_token_vault(
    State(app): State<Shared>,
    headers: HeaderMap,
) -> Result<Json<Value>> {
    if app.hf_operator.is_some() {
        crate::hf_publish::authenticate(&app, &headers)?;
    }
    app.with_store(|store| store.delete_hf_token_vault())
        .map_err(ApiError::storage)?;
    Ok(Json(json!(
        crate::hf_token_vault::HfTokenStatus::unconfigured()
    )))
}

async fn set_hf_token(
    State(app): State<Shared>,
    Path(id): Path<String>,
    headers: HeaderMap,
    lease: Option<axum::Extension<MutationLease>>,
    payload: std::result::Result<Json<Box<RawValue>>, JsonRejection>,
) -> Result<Json<Value>> {
    let set: hf_tokens::Set = read_hf_token_request(payload)?;
    if !brewery_worker::hf_download::valid_token(&set.token) {
        return Err(ApiError::bad("invalid Hugging Face token format"));
    }
    if app.hf_tokens.uses_worker_settings(&id) {
        return worker_hf_token(app, &id, &headers, Some(set.token), lease).await;
    }
    crate::blocking(|| change_hf_token(&app, &id, Some(&set.token)))
}

async fn remove_hf_token(
    State(app): State<Shared>,
    Path(id): Path<String>,
    headers: HeaderMap,
    lease: Option<axum::Extension<MutationLease>>,
    payload: std::result::Result<Json<Box<RawValue>>, JsonRejection>,
) -> Result<Json<Value>> {
    let _: hf_tokens::Remove = read_hf_token_request(payload)?;
    if app.hf_tokens.uses_worker_settings(&id) {
        return worker_hf_token(app, &id, &headers, None, lease).await;
    }
    crate::blocking(|| change_hf_token(&app, &id, None))
}

fn hf_token_enabled(host: &crate::domain::Host) -> bool {
    [
        "hf_download",
        brewery_worker::hf_download::REGISTER,
        brewery_worker::hf_download::PUBLISH,
    ]
    .into_iter()
    .any(|kind| host.capabilities[kind])
}

async fn hf_shared_slot(app: &App, host: &crate::domain::Host) -> Result<()> {
    // Download and registration stay on the normal worker. Only publication
    // needs the editor to share that worker's slot.
    if host.capabilities[brewery_worker::hf_download::PUBLISH]
        && let Some(editor) = host.remote_editor
        && !app
            .dispatcher
            .shared_hf_token_slot(&host.id, editor)
            .await
            .unwrap_or(false)
    {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "the worker and its editor generation must share the same Hugging Face token slot"
                .into(),
        ));
    }
    Ok(())
}

async fn worker_hf_token(
    app: Shared,
    id: &str,
    headers: &HeaderMap,
    token: Option<String>,
    lease: Option<axum::Extension<MutationLease>>,
) -> Result<Json<Value>> {
    crate::hf_publish::authenticate(&app, headers)?;
    let removing = token.is_none();
    let host = crate::blocking(|| -> Result<_> {
        let host = app
            .effective_hosts()
            .map_err(ApiError::storage)?
            .into_iter()
            .find(|host| host.id == id && hf_token_enabled(host));
        Ok(host.filter(|_| app.hf_tokens.worker_slot_allowed(id, removing)))
    })?
    .ok_or_else(|| {
        ApiError(
            StatusCode::CONFLICT,
            "worker is not enabled for Hugging Face token settings".into(),
        )
    })?;
    let worker = id.to_owned();
    // A disconnected HTTP client must not release the reservation while the
    // dispatcher is still performing the token change.
    let configured = tokio::spawn(async move {
        let _lease = lease;
        let _reservation = crate::blocking(|| {
            let store = app.store.lock().map_err(ApiError::storage)?;
            if store.host_has_jobs(&worker).map_err(ApiError::storage)? {
                return Err(ApiError(
                    StatusCode::CONFLICT,
                    "worker has queued or running jobs".into(),
                ));
            }
            app.hf_tokens.reserve(&worker, &store).ok_or_else(|| {
                ApiError(
                    StatusCode::CONFLICT,
                    "worker token mutation in progress".into(),
                )
            })
        })?;
        hf_shared_slot(&app, &host).await?;
        let result = if let Some(token) = token {
            app.dispatcher
                .hf_token(
                    &worker,
                    brewery_worker::hf_download::TokenRequest::Set { token },
                )
                .await
        } else {
            app.dispatcher.remove_hf_token(&worker).await
        };
        app.hosts_changed(&worker);
        result.map_err(|_| {
            ApiError(
                StatusCode::SERVICE_UNAVAILABLE,
                "Hugging Face token storage unavailable or worker busy".into(),
            )
        })
    })
    .await
    .map_err(ApiError::storage)??;
    Ok(Json(json!(hf_tokens::Status { id, configured })))
}

pub(crate) fn read_hf_token_request<T: serde::de::DeserializeOwned>(
    payload: std::result::Result<Json<Box<RawValue>>, JsonRejection>,
) -> Result<T> {
    let invalid = |status| ApiError(status, "invalid token request".into());
    let Json(raw) = payload.map_err(|error| invalid(error.status()))?;
    if !raw.get().starts_with('{') {
        return Err(invalid(StatusCode::UNPROCESSABLE_ENTITY));
    }
    serde_json::from_str(raw.get()).map_err(|_| invalid(StatusCode::UNPROCESSABLE_ENTITY))
}

fn change_hf_token(app: &App, id: &str, token: Option<&str>) -> Result<Json<Value>> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    if !app
        .hosts
        .read()
        .expect("host list lock")
        .iter()
        .any(|host| host.id == id)
    {
        return Err(ApiError::not_found("host"));
    }
    let effective = app.effective_hosts().map_err(ApiError::storage)?;
    let path = app
        .hf_tokens
        .file(id, token.is_none())
        .filter(|_| {
            effective
                .iter()
                .any(|host| host.id == id && host.capabilities["hf_download"])
        })
        .ok_or_else(|| {
            ApiError(
                StatusCode::CONFLICT,
                "worker is not enabled for local Hugging Face token settings".into(),
            )
        })?;
    if store.host_has_jobs(id).map_err(ApiError::storage)? {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "worker has queued or running jobs".into(),
        ));
    }
    let configured = hf_tokens::PrivateFile::open(path)
        .and_then(|file| file.change(token))
        .map_err(|_| {
            ApiError(
                StatusCode::SERVICE_UNAVAILABLE,
                "Hugging Face token storage unavailable".into(),
            )
        })?;
    store.record_hosts_changed(id).map_err(ApiError::storage)?;
    Ok(Json(json!(hf_tokens::Status { id, configured })))
}

async fn events(
    State(app): State<Shared>,
    method: Method,
    headers: HeaderMap,
    uri: Uri,
) -> Result<impl IntoResponse> {
    // Axum implicitly routes HEAD through GET, but HEAD must not subscribe.
    if method != Method::GET {
        return Err(ApiError(
            StatusCode::METHOD_NOT_ALLOWED,
            "HTTP method not allowed".into(),
        ));
    }
    #[derive(serde::Deserialize)]
    struct Cursor {
        after: Option<String>,
    }
    let bad_cursor = || ApiError::bad("event cursor must be a non-negative decimal integer");
    let after = match single(&headers, "last-event-id").map_err(|_| bad_cursor())? {
        Some(header) => Some(header.to_owned()),
        None => {
            let Query(cursor) = Query::<Cursor>::try_from_uri(&uri).map_err(|_| bad_cursor())?;
            cursor.after
        }
    };
    let after = match after {
        Some(value) if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => {
            value.parse::<i64>().map_err(|_| bad_cursor())?
        }
        Some(_) => return Err(bad_cursor()),
        None => app
            .read_store(|store| store.feed_cursor())
            .map_err(ApiError::storage)?,
    };
    let permit = app
        .feed_subscribers
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            ApiError(
                StatusCode::SERVICE_UNAVAILABLE,
                "event stream capacity reached".into(),
            )
        })?;
    let changes = feed::bounded(feed::subscribe(app, permit, after), 2 * feed::HEARTBEAT);
    Ok(Sse::new(changes).keep_alive(KeepAlive::new().interval(feed::HEARTBEAT).text("heartbeat")))
}

async fn add_model(
    State(app): State<Shared>,
    headers: HeaderMap,
    payload: std::result::Result<Json<NewModel>, JsonRejection>,
) -> Result<Response> {
    let (request, submission) = read_submission(&headers, "models", payload)?;
    crate::blocking(|| {
        let mut store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(response) = replay(&store, submission.as_ref())? {
            return Ok(response);
        }
        let model = request.validate().map_err(ApiError::bad)?;
        let path = std::path::Path::new(&model.path);
        if brewery_worker::hgn_edit::private_path(path)
            || brewery_worker::weight_source::scratch::indexed::private_path(path)
        {
            return Err(ApiError::bad(
                "private scratch job output cannot enter the Library",
            ));
        }
        if store.is_scratch_path(path) {
            return Err(ApiError::bad("scratch files require operator approval"));
        }
        if app.agent.protected_path(path) {
            return Err(ApiError::bad(
                "private credential storage cannot enter the Library",
            ));
        }
        if app.local_edit.private_heretic_path(path)
            || store
                .is_private_editor_path(path)
                .map_err(ApiError::storage)?
        {
            return Err(ApiError::bad(
                "private scratch job output cannot enter the Library",
            ));
        }
        if let Some(reason) = manual_registration_blocker(&model.host, &model.kind) {
            return Err(ApiError::bad(reason.text));
        }
        if !app
            .effective_hosts()
            .map_err(ApiError::storage)?
            .iter()
            .any(|host| host.id == model.host)
        {
            return Err(ApiError::bad("unknown worker host"));
        }
        store
            .add_model(&model, submission.as_ref())
            .map_err(ApiError::storage)?;
        Ok((StatusCode::CREATED, Json(model)).into_response())
    })
}

async fn delete_model(State(app): State<Shared>, Path(id): Path<String>) -> Result<StatusCode> {
    if !app
        .with_store(|store| store.delete_model(&id))
        .map_err(ApiError::storage)?
    {
        return Err(ApiError::not_found("model"));
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn add_prompt(
    State(app): State<Shared>,
    headers: HeaderMap,
    payload: std::result::Result<Json<NewPrompt>, JsonRejection>,
) -> Result<Response> {
    let (request, submission) = read_submission(&headers, "prompts", payload)?;
    crate::blocking(|| {
        let mut store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(response) = replay(&store, submission.as_ref())? {
            return Ok(response);
        }
        let prompt = request.validate().map_err(ApiError::bad)?;
        store
            .add_prompt(&prompt, submission.as_ref())
            .map_err(ApiError::storage)?;
        Ok((StatusCode::CREATED, Json(prompt)).into_response())
    })
}

async fn update_prompt(
    State(app): State<Shared>,
    Path(id): Path<String>,
    payload: std::result::Result<Json<NewPrompt>, JsonRejection>,
) -> Result<Json<crate::domain::Prompt>> {
    let prompt = read(payload)?.validate_with_id(id).map_err(ApiError::bad)?;
    if !app
        .with_store(|store| store.update_prompt(&prompt))
        .map_err(ApiError::storage)?
    {
        return Err(ApiError::not_found("prompt"));
    }
    Ok(Json(prompt))
}

async fn delete_prompt(State(app): State<Shared>, Path(id): Path<String>) -> Result<StatusCode> {
    use crate::store::PromptDeletion;
    match app
        .with_store(|store| store.delete_prompt(&id))
        .map_err(ApiError::storage)?
    {
        PromptDeletion::Deleted => Ok(StatusCode::NO_CONTENT),
        PromptDeletion::Missing => Err(ApiError::not_found("prompt")),
        PromptDeletion::InUse(job) => Err(ApiError(
            StatusCode::CONFLICT,
            format!("Job {job} uses this prompt."),
        )),
    }
}

pub(crate) async fn add_job(
    State(app): State<Shared>,
    headers: HeaderMap,
    payload: std::result::Result<Json<NewJob>, JsonRejection>,
) -> Result<Response> {
    let (request, submission) = read_submission(&headers, "jobs", payload)?;
    let (job, mut envelope, intervention, fingerprint) = match crate::blocking(|| {
        let store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(response) = replay(&store, submission.as_ref())? {
            return Ok(Err(response));
        }
        let fingerprint = content_fingerprint(
            &store,
            "jobs",
            &request,
            request.prompt_id.as_deref(),
            &request.input_ids,
        )?;
        let tx = store.submission_transaction().map_err(ApiError::storage)?;
        if let Some(id) = find_duplicate(&headers, &tx, &fingerprint, submission.as_ref())? {
            tx.commit().map_err(ApiError::storage)?;
            return Ok(Err(duplicate_reply(&id, json!({"id": id}))));
        }
        let hosts = app.effective_hosts().map_err(ApiError::storage)?;
        let (mut job, mut envelope) = prepare_job(&app, &store, &hosts, request)?;
        let intervention = if job.kind == trace::JOB {
            crate::interventions::TracePlan::prepare(
                &store,
                &mut job,
                &mut envelope,
                app.trace_policy,
            )?
        } else {
            None
        };
        let Some(intervention) = intervention else {
            return enqueue_job(
                &app,
                &store,
                &hosts,
                tx,
                &fingerprint,
                job,
                envelope,
                submission.as_ref(),
            )
            .map(Err);
        };
        Ok::<_, ApiError>(Ok((job, envelope, intervention, fingerprint)))
    })? {
        Ok(patch) => patch,
        Err(response) => return Ok(response),
    };
    // A patch read can wait on a remote worker. Release the transaction and lock.
    let resolved = intervention.resolve(&app, &mut envelope).await;
    crate::blocking(|| {
        let store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(response) = replay(&store, submission.as_ref())? {
            return Ok(response);
        }
        let tx = store.submission_transaction().map_err(ApiError::storage)?;
        if let Some(id) = find_duplicate(&headers, &tx, &fingerprint, submission.as_ref())? {
            tx.commit().map_err(ApiError::storage)?;
            return Ok(duplicate_reply(&id, json!({"id": id})));
        }
        resolved?;
        let input = &envelope.inputs[0];
        if let Some(digest) = envelope.scratch_pins.get(&input.path) {
            let (_, current) = crate::scratch::jobs::trace_input(&store, &input.id)?;
            if digest != &current {
                return Err(ApiError::bad("scratch GGUF changed during admission"));
            }
        } else if store.model(&input.id).map_err(ApiError::storage)?.is_none() {
            return Err(ApiError::bad("unknown model ID"));
        }
        let hosts = app.effective_hosts().map_err(ApiError::storage)?;
        enqueue_job(
            &app,
            &store,
            &hosts,
            tx,
            &fingerprint,
            job,
            envelope,
            submission.as_ref(),
        )
    })
}

fn prepare_job(
    app: &App,
    store: &Store,
    hosts: &[crate::domain::Host],
    request: NewJob,
) -> Result<(Job, Envelope)> {
    if request.kind == brewery_worker::hf_download::PUBLISH {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "use the operator-only Hugging Face publish route".into(),
        ));
    }
    if request.input_ids.len() > 32 || !KINDS.contains(&request.kind.as_str()) {
        return Err(ApiError::bad("unknown job kind or too many inputs"));
    }
    if brewery_worker::strata::job(&request.kind)
        && request.host.as_deref().is_none_or(|host| host == "auto")
    {
        return Err(ApiError::bad(
            "STRATA jobs require an explicit source worker",
        ));
    }
    let mut scratch_pins = BTreeMap::new();
    let mut direction_editor = None;
    let offline = brewery_worker::runtime_eval::requested(
        &request.kind,
        &Value::Object(request.options.clone()),
    );
    let mut offline_editor = None;
    let mut sensitivity_revision = None;
    let inputs = request
        .input_ids
        .iter()
        .map(|id| {
            let model = if let Some(model) = store.model(id).map_err(ApiError::storage)? {
                model
            } else if request.kind == brewery_worker::behavior_direction::JOB
                && request.input_ids.len() == 1
                && store
                    .scratch(id)
                    .map_err(ApiError::storage)?
                    .is_some_and(|s| s.is_indexed_hf())
            {
                let pin = request
                    .options
                    .get("model_sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::bad("expected the indexed HF tree SHA-256"))?;
                let (model, _, editor) = crate::scratch::indexed::direction_source(store, id, pin)?;
                direction_editor = editor;
                scratch_pins.insert(model.path.clone(), pin.to_owned());
                model
            } else if offline && request.input_ids.len() == 1 {
                let pin = request
                    .options
                    .get("model_sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::bad("expected an indexed scratch SHA-256"))?;
                let (model, editor) = crate::scratch::indexed::gguf_source(store, id, pin)?;
                scratch_pins.insert(model.path.clone(), pin.to_owned());
                offline_editor = Some(editor);
                model
            } else if matches!(
                request.kind.as_str(),
                trace::JOB | sensitivity::JOB | brewery_worker::circuit::JOB
            ) && request.input_ids.len() == 1
                && store.scratch(id).map_err(ApiError::storage)?.is_some()
            {
                let (model, sha) = crate::scratch::jobs::trace_input(store, id)?;
                if request.kind == brewery_worker::circuit::JOB
                    && request.options.get("model_sha256").and_then(Value::as_str)
                        != Some(sha.as_str())
                {
                    return Err(ApiError::bad(
                        "circuit SHA-256 does not match the private GGUF",
                    ));
                }
                scratch_pins.insert(model.path.clone(), sha);
                if request.kind == sensitivity::JOB {
                    sensitivity_revision = store
                        .scratch(id)
                        .map_err(ApiError::storage)?
                        .map(|r| r.sha256);
                }
                model
            } else {
                return Err(ApiError::bad("unknown model ID"));
            };
            if !hosts.iter().any(|host| host.id == model.host) {
                return Err(ApiError::bad("input model's host is no longer configured"));
            }
            Ok(model)
        })
        .collect::<Result<Vec<_>>>()?;
    let host = if request.kind == "hf_download" && request.host.is_none() {
        if !app.backend_download {
            return Err(ApiError(
                StatusCode::CONFLICT,
                "Backend Hugging Face downloads are unavailable".into(),
            ));
        }
        crate::backend_hf::ID
    } else {
        request
            .host
            .as_deref()
            .or_else(|| {
                if matches!(
                    request.kind.as_str(),
                    "cache_cleanup" | "transfer" | "transfer_preview" | "benchmark"
                ) {
                    None
                } else {
                    inputs.first().map(|m| m.host.as_str())
                }
            })
            .ok_or_else(|| ApiError::bad("a destination host is required"))?
    };
    let host = host.to_owned();
    if inputs
        .iter()
        .any(|model| model.host == crate::backend_hf::ID)
    {
        if host != crate::backend_hf::ID
            || !matches!(
                request.kind.as_str(),
                "weight_inspect" | "weight_propose" | "weight_apply" | "weight_tune"
            )
            || inputs.len() != if request.kind == "weight_tune" { 3 } else { 1 }
            || inputs.iter().any(|m| m.host != crate::backend_hf::ID)
        {
            return Err(ApiError::bad("backend files require a local weight job"));
        }
        if !store
            .backend_publication(&inputs[0])
            .map_err(ApiError::storage)?
        {
            return Err(ApiError::bad("backend input has no verified publication"));
        }
        if !matches!(inputs[0].kind.as_str(), "gguf" | "hf" | "safetensors") {
            return Err(ApiError::bad(
                "backend editing requires GGUF, SafeTensors or an indexed Hugging Face checkpoint",
            ));
        }
        if !app.backend_edit_formats.contains(&inputs[0].kind) {
            return Err(ApiError(
                StatusCode::CONFLICT,
                "backend editor does not support this model format".into(),
            ));
        }
        if inputs[1..]
            .iter()
            .any(|m| !crate::backend_calibration::is_managed(app.backend_calibration.as_deref(), m))
        {
            return Err(ApiError::bad(
                "backend tuning requires registered calibration inputs",
            ));
        }
    }
    if host != "auto" || request.kind != "convert" {
        if !app
            .defined_hosts()
            .map_err(ApiError::storage)?
            .iter()
            .any(|entry| entry.id == host)
        {
            return Err(ApiError::bad("unknown worker host"));
        }
        let entry = hosts
            .iter()
            .find(|effective| effective.id == host)
            .ok_or_else(|| ApiError(StatusCode::CONFLICT, "worker unavailable".into()))?;
        let capability = if offline {
            if inputs.first().is_some_and(|input| input.kind == "hf") && !entry.hf_generate_enabled
            {
                return Err(ApiError(
                    StatusCode::CONFLICT,
                    crate::dispatch::HF_OPT_IN_REQUIRED.into(),
                ));
            }
            if offline_editor.is_some() && entry.remote_editor != offline_editor {
                return Err(ApiError(
                    StatusCode::CONFLICT,
                    "Enable the remote editor generation that owns this indexed HF revision."
                        .into(),
                ));
            }
            inputs
                .first()
                .and_then(|input| {
                    crate::domain::offline_capability(&input.kind, offline_editor.is_some())
                })
                .ok_or_else(|| {
                    ApiError::bad("offline inference needs a GGUF or indexed HF input")
                })?
        } else if matches!(inputs.as_slice(), [i] if brewery_worker::qwen4_direction::job(&request.kind, &i.kind))
        {
            brewery_worker::qwen4_direction::CAPABILITY
        } else {
            &request.kind
        };
        if entry.capabilities.get(capability) != Some(&true) {
            let message = if offline || SIMPLE_WORKFLOWS.contains(&request.kind.as_str()) {
                entry.capability_reason(capability).text
            } else {
                entry.reasons.get(capability).cloned().unwrap_or_else(|| {
                    "configure a pinned Qwen4 CPU runtime on the source worker".into()
                })
            };
            return Err(ApiError(StatusCode::CONFLICT, message));
        }
        if request.kind == brewery_worker::gguf_quality::JOB
            && entry.capabilities.get(crate::domain::GGUF_QUALITY_READY) != Some(&true)
        {
            return Err(ApiError(
                StatusCode::CONFLICT,
                entry
                    .capability_reason(crate::domain::GGUF_QUALITY_READY)
                    .text,
            ));
        }
        if request.kind == "benchmark" {
            entry
                .check_benchmark(&request.options)
                .map_err(ApiError::bad)?;
        }
        if let Some(source) = request.options.get("baseline_source")
            && !entry
                .baseline_sources
                .iter()
                .any(|entry| source.as_str() == Some(&entry.id))
        {
            return Err(ApiError::bad(
                "baseline_source is not configured on this host",
            ));
        }
    }
    let prompt = match (&request.prompt_id, &request.prompt) {
        (Some(_), Some(_)) => return Err(ApiError::bad("provide prompt_id or prompt, not both")),
        (Some(id), None) => Some(
            store
                .prompt(id)
                .map_err(ApiError::storage)?
                .ok_or_else(|| ApiError::bad("unknown prompt ID"))?
                .text,
        ),
        (None, prompt) => prompt.clone(),
    };
    // A registered contrast arrives as a name only; the controller pins the
    // tune digest from its own store before validation so callers cannot choose it.
    let request = if request.kind == brewery_worker::behavior_direction::JOB
        && request.options.get("registered").is_some()
    {
        let options =
            crate::registered_evaluation::resolve_registered_pin(store, request.options.clone())
                .map_err(ApiError::bad)?;
        request.with_options(options)
    } else {
        request
    };
    let (mut job, mut envelope) = request.build(host, inputs, prompt).map_err(ApiError::bad)?;
    job.remote_editor = direction_editor.or(offline_editor);
    envelope.scratch_pins = scratch_pins;
    if job.kind == sensitivity::JOB {
        crate::sensitivity::prepare(&mut envelope, sensitivity_revision.as_deref())?;
    }
    Ok((job, envelope))
}

#[allow(clippy::too_many_arguments)]
fn enqueue_job(
    app: &App,
    store: &Store,
    hosts: &[crate::domain::Host],
    tx: crate::store::SubmissionTx<'_>,
    fingerprint: &dedupe::Request,
    job: Job,
    mut envelope: Envelope,
    submission: Option<&Submission<'_>>,
) -> Result<Response> {
    let job = if matches!(
        job.kind.as_str(),
        trace::JOB | sensitivity::JOB | brewery_worker::circuit::JOB
    ) && !envelope.scratch_pins.is_empty()
    {
        crate::scratch::jobs::prepare_enqueue(app, job, &envelope)?
    } else {
        admit_job(app, store, hosts, job, &mut envelope)?
    };
    Store::enqueue(&tx, &job, &envelope, submission).map_err(ApiError::storage)?;
    fingerprint
        .record(&tx, &job.id)
        .map_err(ApiError::storage)?;
    tx.commit().map_err(ApiError::storage)?;
    Ok((StatusCode::CREATED, Json(job)).into_response())
}

fn admit_job(
    app: &App,
    store: &Store,
    hosts: &[crate::domain::Host],
    mut job: Job,
    envelope: &mut Envelope,
) -> Result<Job> {
    if crate::weights::is_kind(&job.kind)
        && let Some(entry) = hosts.iter().find(|entry| entry.id == job.host)
    {
        job.local_edit = entry.local_edit;
        job.remote_editor = entry.remote_editor;
    }
    if job.kind == "weight_apply" {
        let prior_id = job.options["proposal_job_id"]
            .as_str()
            .expect("validated proposal ID");
        let prior = store
            .job(prior_id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("proposal job"))?;
        let saved = store.envelope(prior_id).map_err(ApiError::storage)?;
        if prior.local_edit != job.local_edit || prior.remote_editor != job.remote_editor {
            return Err(ApiError::bad(
                "make a new proposal on the current weight editor",
            ));
        }
        let result = store
            .job_result(prior_id)
            .map_err(ApiError::storage)?
            .unwrap_or(Value::Null);
        let (proposal, checks) =
            crate::weights::apply_inputs(&envelope.inputs[0], &prior, &saved, &result)
                .map_err(ApiError::bad)?;
        envelope.inputs.push(proposal);
        envelope.options = checks.as_object().expect("apply checks").clone();
    }
    if candidates(&job, envelope, hosts).is_empty() {
        let reason = if SIMPLE_WORKFLOWS.contains(&job.kind.as_str()) {
            hosts
                .iter()
                .find(|host| host.id == job.host)
                .and_then(|host| standard_job_host_blocker(host, &job.kind))
                .or_else(|| input_blocker(&job, envelope, hosts))
        } else {
            None
        };
        return Err(ApiError(
            StatusCode::CONFLICT,
            reason.map_or_else(
                || "no eligible worker for the requested job options".into(),
                |reason| reason.text,
            ),
        ));
    }
    if job.local_edit {
        job.directory_revision = app
            .editor_grants(&job, envelope)
            .map_err(ApiError::storage)?
            .ok_or(ApiError(
                StatusCode::CONFLICT,
                "A model directory is not authorized for this editor".into(),
            ))?
            .revision;
    }
    Ok(job)
}

/// A duplicate has the same content, not only the same IDs: an edit can change
/// a saved prompt or a scratch revision while the first job is still active.
fn content_fingerprint(
    store: &Store,
    scope: &'static str,
    request: &impl serde::Serialize,
    prompt_id: Option<&str>,
    input_ids: &[String],
) -> Result<dedupe::Request> {
    let prompt = prompt_id
        .map(|id| store.prompt(id))
        .transpose()
        .map_err(ApiError::storage)?
        .flatten()
        .map(|prompt| prompt.text);
    let scratch = input_ids
        .iter()
        .map(|id| Ok(store.scratch(id)?.map(|revision| revision.sha256)))
        .collect::<std::result::Result<Vec<_>, crate::Error>>()
        .map_err(ApiError::storage)?;
    dedupe::Request::new(scope, &(request, prompt, scratch)).map_err(ApiError::storage)
}

fn find_duplicate(
    headers: &HeaderMap,
    tx: &rusqlite::Transaction<'_>,
    fingerprint: &dedupe::Request,
    submission: Option<&Submission<'_>>,
) -> Result<Option<String>> {
    if single(headers, "brewery-allow-duplicate") == Ok(Some("1")) {
        return Ok(None);
    }
    let matched = fingerprint.find(tx).map_err(ApiError::storage)?;
    if let Some(id) = &matched {
        // Bind a fresh key even when no new work is queued. A lost match
        // response can then replay the same ID after the duplicate window.
        idempotency::record(tx, submission, id).map_err(ApiError::storage)?;
    }
    Ok(matched)
}

fn duplicate_reply(id: &str, mut body: Value) -> Response {
    body["duplicate_of"] = json!(true);
    ([("brewery-duplicate", id)], Json(body)).into_response()
}

pub(crate) fn read_submission<'a, T: serde::Serialize>(
    headers: &'a HeaderMap,
    scope: &'static str,
    payload: std::result::Result<Json<T>, JsonRejection>,
) -> Result<(T, Option<Submission<'a>>)> {
    let invalid = || ApiError::bad("invalid Idempotency-Key");
    let key = single(headers, "idempotency-key").map_err(|_| invalid())?;
    if key.is_some_and(|key| !idempotency::valid_key(key)) {
        return Err(invalid());
    }
    let request = read(payload)?;
    let submission = key
        .map(|key| Submission::new(scope, key, &request))
        .transpose()
        .map_err(ApiError::storage)?;
    Ok((request, submission))
}

pub(crate) fn replay(
    store: &Store,
    submission: Option<&Submission<'_>>,
) -> Result<Option<Response>> {
    let Some(submission) = submission else {
        return Ok(None);
    };
    match store.replay(submission).map_err(ApiError::storage)? {
        Replay::New => Ok(None),
        Replay::Matched(id) => Ok(Some(Json(json!({"id": id})).into_response())),
        Replay::Conflict => Err(ApiError(
            StatusCode::CONFLICT,
            "Idempotency-Key already used for a different request".into(),
        )),
    }
}

async fn job(State(app): State<Shared>, Path(id): Path<String>) -> Result<Json<Value>> {
    app.read_store(|store| {
        let _snapshot = store.snapshot().map_err(ApiError::storage)?;
        store.detail(&id).map_err(ApiError::storage)
    })?
    .map(Json)
    .ok_or_else(|| ApiError::not_found("job"))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TraceQuery {
    #[serde(default)]
    prompt: usize,
    layer: Option<usize>,
    role: Option<trace::Role>,
    start: Option<usize>,
    end: Option<usize>,
}

type TraceQueryResult =
    std::result::Result<Query<TraceQuery>, axum::extract::rejection::QueryRejection>;

async fn trace_manifest(
    State(app): State<Shared>,
    Path(id): Path<String>,
    query: TraceQueryResult,
) -> Result<Json<Value>> {
    trace_slice(app, id, query, View::Manifest).await
}

async fn trace_tensor(
    State(app): State<Shared>,
    Path(id): Path<String>,
    query: TraceQueryResult,
) -> Result<Json<Value>> {
    trace_slice(app, id, query, View::Tensor).await
}

async fn trace_logit_lens(
    State(app): State<Shared>,
    Path(id): Path<String>,
    query: TraceQueryResult,
) -> Result<Json<Value>> {
    trace_slice(app, id, query, View::LogitLens).await
}

async fn trace_model_logits(
    State(app): State<Shared>,
    Path(id): Path<String>,
    query: TraceQueryResult,
) -> Result<Json<Value>> {
    trace_slice(app, id, query, View::ModelLogits).await
}

async fn trace_slice(
    app: Shared,
    id: String,
    query: TraceQueryResult,
    view: View,
) -> Result<Json<Value>> {
    let Query(TraceQuery {
        prompt,
        layer,
        role,
        start,
        end,
    }) = query.map_err(|_| ApiError::bad("invalid trace query"))?;
    let slice = Slice {
        view,
        prompt,
        layer,
        role,
        start,
        end,
    };
    slice.check().map_err(|e| ApiError::bad(e.to_string()))?;
    let job = app
        .read_store(|store| store.job(&id))
        .map_err(ApiError::storage)?
        .filter(|j| j.kind == trace::JOB && j.state == JobState::Succeeded)
        .ok_or_else(|| ApiError::not_found("trace result"))?;
    match app.dispatcher.trace_read(&job, &slice).await.map_err(|e| {
        eprintln!("Trace read failed for {id}: {e}");
        ApiError(
            StatusCode::BAD_GATEWAY,
            "Trace worker could not read the result".into(),
        )
    })? {
        ReadReply::Ok(data) => Ok(Json(data)),
        ReadReply::Missing => Err(ApiError::not_found("trace slice")),
        ReadReply::TooLarge => Err(ApiError(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Select a smaller trace range".into(),
        )),
    }
}

async fn list_profiles(State(app): State<Shared>) -> Result<Json<Vec<crate::profiles::Profile>>> {
    app.read_store(|store| store.profiles())
        .map(Json)
        .map_err(ApiError::storage)
}

async fn profile_export_options(
    State(app): State<Shared>,
    Path(revision): Path<String>,
) -> Result<Json<Value>> {
    use crate::gguf::Format;

    if !crate::profiles::valid_revision(&revision) {
        return Err(ApiError::bad("invalid profile revision"));
    }
    let encoder = app
        .read_store(|store| store.profile(&revision))
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("profile revision"))?
        .format();

    // This describes paths, not a capability check, a proof, or a job request.
    let options = [Format::Hgn, Format::Gguf].map(|format| {
        if format == encoder {
            json!({
                "format": format,
                "admission": "standard_workflow",
                "stock_preservation": "by_design",
                "extension_requirement": "not_required",
                "runtime_proof": "not_assessed"
            })
        } else {
            json!({
                "format": format,
                "admission": "unavailable",
                "stock_preservation": "not_established",
                "extension_requirement": "not_established",
                "experimental_extension": "brewery.cross-container.v1",
                "runtime_proof": "not_assessed"
            })
        }
    });
    Ok(Json(
        json!({"revision": revision, "encoder": encoder, "options": options}),
    ))
}

async fn save_profile(
    State(app): State<Shared>,
    payload: std::result::Result<Json<crate::profiles::NewProfile>, JsonRejection>,
) -> Result<(StatusCode, Json<crate::profiles::Profile>)> {
    let profile = read(payload)?.save().map_err(ApiError::bad)?;
    app.with_store(|store| {
        if store.save_profile(&profile).map_err(ApiError::storage)? {
            return Ok((StatusCode::CREATED, Json(profile)));
        }
        let existing = store
            .profile(profile.revision())
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::storage("profile revision missing after save"))?;
        Ok((StatusCode::OK, Json(existing)))
    })
}

pub(crate) async fn add_conversion(
    State(app): State<Shared>,
    headers: HeaderMap,
    payload: std::result::Result<Json<NewConversion>, JsonRejection>,
) -> Result<Response> {
    let (request, submission) = read_submission(&headers, "conversions", payload)?;
    crate::blocking(|| {
        let store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(submission) = &submission {
            match store.replay(submission).map_err(ApiError::storage)? {
                Replay::New => {}
                Replay::Matched(id) => {
                    let row = store
                        .conversion(&id)
                        .map_err(ApiError::storage)?
                        .ok_or_else(|| ApiError::storage("idempotent conversion is missing"))?;
                    return Ok(Json(row).into_response());
                }
                Replay::Conflict => {
                    return Err(ApiError(
                        StatusCode::CONFLICT,
                        "Idempotency-Key already used for a different request".into(),
                    ));
                }
            }
        }
        let fingerprint =
            content_fingerprint(&store, "conversions", &request, None, &request.input_ids)?;
        let tx = store.submission_transaction().map_err(ApiError::storage)?;
        if let Some(id) = find_duplicate(&headers, &tx, &fingerprint, submission.as_ref())? {
            let row = store
                .conversion(&id)
                .map_err(ApiError::storage)?
                .ok_or_else(|| ApiError::storage("duplicate conversion is missing"))?;
            tx.commit().map_err(ApiError::storage)?;
            return Ok(duplicate_reply(
                &id,
                serde_json::to_value(row).map_err(ApiError::storage)?,
            ));
        }
        let active = store
            .by_state(crate::domain::State::Running)
            .map_err(ApiError::storage)?;
        let (row, job, envelope) = admit_conversion(&app, &store, request, &active)?
            .map_err(|reason| ApiError(StatusCode::CONFLICT, reason.text))?;
        Store::create_conversion(&tx, &row, &job, &envelope, submission.as_ref())
            .map_err(ApiError::storage)?;
        fingerprint
            .record(&tx, &row.id)
            .map_err(ApiError::storage)?;
        tx.commit().map_err(ApiError::storage)?;
        Ok((StatusCode::CREATED, Json(row)).into_response())
    })
}

async fn conversion_eligibility(
    State(app): State<Shared>,
    payload: std::result::Result<Json<NewConversion>, JsonRejection>,
) -> Result<Json<Value>> {
    let request = read(payload)?;
    let admitted = app.read_store(|store| {
        let _snapshot = store.snapshot().map_err(ApiError::storage)?;
        admit_conversion(&app, store, request, &[])
    });
    let decision = match admitted {
        Ok(Ok((row, job, envelope))) => {
            let reason = if crate::gguf::needs_eligibility_probe(&row, &envelope) {
                if envelope.inputs.iter().any(|input| input.host != job.host) {
                    Some("Put the source and imatrix on the destination worker before checking architecture eligibility.".into())
                } else if let Ok(_permit) = app.gguf_eligibility_slot.try_acquire() {
                    match app.dispatcher.gguf_eligibility(&job, &envelope).await {
                        Ok(value) if value["eligible"] == true => None,
                        Ok(value) if value["eligible"] == false => Some(value["reason"].as_str()
                            .filter(|text| text.len() <= 512 && !text.chars().any(char::is_control))
                            .unwrap_or("The worker could not confirm preset eligibility.").to_owned()),
                        _ => Some("The worker could not check GGUF preset eligibility. Check the worker and quantizer.".into()),
                    }
                } else {
                    Some("A GGUF eligibility check is already running. Try again.".into())
                }
            } else {
                None
            };
            eligibility::Entry::new(
                reason
                    .map(|message| Reason::link(&message, "#/convert"))
                    .into_iter()
                    .collect(),
            )
        }
        Ok(Err(reason)) => eligibility::Entry::new(vec![reason]),
        Err(error) if error.0.is_client_error() => {
            eligibility::Entry::new(vec![Reason::link(&error.1, "#/convert")])
        }
        Err(error) => return Err(error),
    };
    Ok(Json(json!(decision)))
}

fn admit_conversion(
    app: &App,
    store: &Store,
    request: NewConversion,
    active: &[Job],
) -> Result<std::result::Result<(Conversion, Job, Envelope), Reason>> {
    if request.options.contains_key(brewery_worker::hy4::OPTION) {
        return Err(ApiError::bad(
            "Hy4 jobs require a single-stage /api/jobs request",
        ));
    }
    if !(1..=5).contains(&request.input_ids.len()) {
        return Err(ApiError::bad(
            "conversion requires one source and up to four auxiliary inputs",
        ));
    }
    let hosts = app.effective_hosts().map_err(ApiError::storage)?;
    if let Some(host) = request.host.as_deref()
        && host != "auto"
        && !hosts.iter().any(|entry| entry.id == host)
    {
        return Err(ApiError::bad("unknown worker host"));
    }
    if let Some(pin) = request.options.get("scratch_sha256") {
        let pin = pin
            .as_str()
            .ok_or_else(|| ApiError::bad("expected an indexed scratch SHA-256"))?;
        let (source, generation) =
            crate::scratch::indexed::gguf_source(store, &request.input_ids[0], pin)?;
        let host = hosts
            .iter()
            .find(|host| host.id == source.host)
            .ok_or_else(|| ApiError::bad("scratch source worker is no longer configured"))?;
        return match Conversion::start_indexed_scratch(request, source, host, generation) {
            Ok(admitted) => Ok(Ok(admitted)),
            Err(StartError::Invalid(message)) => Err(ApiError::bad(message)),
            Err(StartError::Blocked(reason)) => Ok(Err(reason)),
        };
    }
    let inputs = request
        .input_ids
        .iter()
        .map(|id| {
            let model = store
                .model(id)
                .map_err(ApiError::storage)?
                .ok_or_else(|| ApiError::bad("unknown model ID"))?;
            if !hosts.iter().any(|host| host.id == model.host) {
                return Err(ApiError::bad("input model's host is no longer configured"));
            }
            Ok(model)
        })
        .collect::<Result<Vec<_>>>()?;
    let profile = request
        .profile_revision
        .as_deref()
        .map(|revision| {
            if !crate::profiles::valid_revision(revision) {
                return Err(ApiError::bad("invalid profile revision"));
            }
            store
                .profile(revision)
                .map_err(ApiError::storage)?
                .ok_or_else(|| ApiError::not_found("profile revision"))
        })
        .transpose()?;
    match Conversion::start(request, inputs, &hosts, active, profile.as_ref()) {
        Ok(admitted) => Ok(Ok(admitted)),
        Err(StartError::Invalid(message)) => Err(ApiError::bad(message)),
        Err(StartError::Blocked(reason)) => Ok(Err(reason)),
    }
}

async fn list_conversions(State(app): State<Shared>) -> Result<Json<Vec<Conversion>>> {
    app.read_store(|store| store.snapshot_conversions())
        .map(Json)
        .map_err(ApiError::storage)
}

const PAGE_DEFAULT: usize = 50;
const PAGE_MAX: usize = 200;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct JobQuery {
    state: Option<String>,
    kind: Option<String>,
    host: Option<String>,
    prefix: Option<String>,
    input_id: Option<String>,
    limit: Option<usize>,
    cursor: Option<String>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ConversionQuery {
    state: Option<String>,
    format: Option<String>,
    host: Option<String>,
    prefix: Option<String>,
    limit: Option<usize>,
    cursor: Option<String>,
}

fn history_filter<'a>(
    state: Option<&'a str>,
    prefix: Option<&'a str>,
    limit: Option<usize>,
    cursor: Option<&str>,
) -> Result<Filter<'a>> {
    if state.is_some_and(|state| {
        !matches!(
            state,
            "queued" | "running" | "succeeded" | "failed" | "cancelled" | "active" | "ended"
        )
    }) {
        return Err(ApiError::bad("unknown state filter"));
    }
    if prefix.is_some_and(|prefix| {
        !(1..=64).contains(&prefix.len())
            || !prefix
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    }) {
        return Err(ApiError::bad(
            "prefix must be 1 to 64 letters, digits or hyphens",
        ));
    }
    let limit = limit.unwrap_or(PAGE_DEFAULT);
    if !(1..=PAGE_MAX).contains(&limit) {
        return Err(ApiError::bad("limit must be from 1 to 200"));
    }
    let cursor = cursor
        .map(|cursor| {
            cursor
                .parse::<i64>()
                .ok()
                .filter(|cursor| *cursor >= 0)
                .ok_or_else(|| ApiError::bad("cursor must come from next_cursor"))
        })
        .transpose()?;
    Ok(Filter {
        state,
        prefix,
        limit,
        cursor,
        ..Filter::default()
    })
}

async fn list_jobs(
    State(app): State<Shared>,
    query: std::result::Result<Query<JobQuery>, QueryRejection>,
) -> Result<Json<Value>> {
    let Query(query) = query.map_err(|error| ApiError::bad(error.body_text()))?;
    if query.input_id.is_some() && query.kind.is_none() {
        return Err(ApiError::bad("input_id needs a kind filter"));
    }
    let mut filter = history_filter(
        query.state.as_deref(),
        query.prefix.as_deref(),
        query.limit,
        query.cursor.as_deref(),
    )?;
    filter.kind = query.kind.as_deref();
    filter.host = query.host.as_deref();
    filter.input_id = query.input_id.as_deref();
    app.read_store(|store| {
        let _snapshot = store.snapshot().map_err(ApiError::storage)?;
        let page = store.job_page(&filter).map_err(ApiError::storage)?;
        Ok(Json(json!({
            "jobs": page.rows,
            "next_cursor": page.next_cursor.map(|cursor| cursor.to_string()),
            "ended_jobs_total": store.ended_jobs().map_err(ApiError::storage)?,
        })))
    })
}

async fn conversion_history(
    State(app): State<Shared>,
    query: std::result::Result<Query<ConversionQuery>, QueryRejection>,
) -> Result<Json<Value>> {
    let Query(query) = query.map_err(|error| ApiError::bad(error.body_text()))?;
    let mut filter = history_filter(
        query.state.as_deref(),
        query.prefix.as_deref(),
        query.limit,
        query.cursor.as_deref(),
    )?;
    filter.kind = query.format.as_deref();
    filter.host = query.host.as_deref();
    app.read_store(|store| {
        let _snapshot = store.snapshot().map_err(ApiError::storage)?;
        let page = store.conversion_page(&filter).map_err(ApiError::storage)?;
        Ok(Json(json!({
            "conversions": page.rows,
            "next_cursor": page.next_cursor.map(|cursor| cursor.to_string()),
            "ended_conversions_total": store.ended_conversions().map_err(ApiError::storage)?,
        })))
    })
}

async fn get_conversion(
    State(app): State<Shared>,
    Path(id): Path<String>,
    caller: Option<Extension<crate::findings::Caller>>,
) -> Result<Json<Value>> {
    crate::blocking(|| {
        let store = app.store.read();
        let _snapshot = store.snapshot().map_err(ApiError::storage)?;
        let row = store
            .conversion(&id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("conversion"))?;
        let mut data = serde_json::to_value(&row).map_err(ApiError::storage)?;
        if caller.is_some() {
            let mut stages = serde_json::Map::new();
            // At most four primary-key reads. Do not read job receipts or events.
            for (stage, id) in &row.job_ids {
                if let Some(job) = store.job(id).map_err(ApiError::storage)? {
                    let mut progress = json!({"state":job.state, "progress":job.progress});
                    if let Some(detail) = job.progress_detail {
                        progress["progress_detail"] = json!(detail);
                    }
                    stages.insert(stage.clone(), progress);
                }
            }
            data["stage_progress"] = Value::Object(stages);
        }
        Ok(Json(data))
    })
}

async fn cancel_conversion(
    State(app): State<Shared>,
    Path(id): Path<String>,
) -> Result<Json<Conversion>> {
    app.with_store(|store| store.cancel_conversion(&id))
        .map_err(ApiError::storage)?
        .map(Json)
        .ok_or_else(|| ApiError::not_found("conversion"))
}

async fn cancel(State(app): State<Shared>, Path(id): Path<String>) -> Result<impl IntoResponse> {
    app.with_store(|store| {
        let job = store.cancel(&id)?;
        app.local_edit.forget_job(store, &id, false);
        Ok::<_, crate::Error>(job)
    })
    .map_err(ApiError::storage)?
    .map(Json)
    .ok_or_else(|| ApiError::not_found("job"))
}

pub(crate) fn read<T>(payload: std::result::Result<Json<T>, JsonRejection>) -> Result<T> {
    payload
        .map(|Json(body)| body)
        .map_err(|e| ApiError(e.status(), e.body_text()))
}

pub(crate) struct ApiError(pub(crate) StatusCode, pub(crate) String);
impl ApiError {
    pub(crate) fn bad(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, msg.into())
    }
    pub(crate) fn not_found(object: &str) -> Self {
        Self(StatusCode::NOT_FOUND, format!("{object} not found"))
    }
    pub(crate) fn storage(err: impl std::fmt::Display) -> Self {
        eprintln!("controller storage error: {err}");
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            "controller storage error".into(),
        )
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        envelope(self.0, error_code(self.0), &self.1)
    }
}

/// The one JSON error form of the API. `error` is for people; `code` is stable.
pub(crate) fn envelope(status: StatusCode, code: &str, error: &str) -> Response {
    (
        status,
        [("brewery-error", "1")],
        Json(json!({"error":error, "code":code})),
    )
        .into_response()
}

/// The code of a status. A response with a more exact code names it itself.
fn error_code(status: StatusCode) -> &'static str {
    match status.as_u16() {
        401 => "unauthorized",
        403 => "forbidden",
        404 => "not_found",
        405 => "method_not_allowed",
        406 => "not_acceptable",
        409 => "conflict",
        410 => "gone",
        413 => "payload_too_large",
        415 => "unsupported_media_type",
        422 => "invalid_data",
        429 => "busy",
        502 => "bad_gateway",
        503 => "unavailable",
        504 => "timeout",
        500.. => "internal_error",
        _ => "invalid_request",
    }
}

/// A bare `Path`, `Query` or body extractor rejects with plain text. Put that
/// text in the envelope.
pub(crate) async fn json_errors(request: Request, next: Next) -> Response {
    let response = next.run(request).await;
    let status = response.status();
    let plain = response
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|value| value.as_bytes().starts_with(b"text/plain"));
    if !(status.is_client_error() || status.is_server_error()) || !plain {
        return response;
    }
    match axum::body::to_bytes(response.into_body(), 4096).await {
        Ok(text) => envelope(status, error_code(status), &String::from_utf8_lossy(&text)),
        Err(_) => envelope(status, error_code(status), "request rejected"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_json_caches_etag_and_answers_not_modified() {
        static DOC: FixedJson = FixedJson::new(r#"{"ok":true}"#);
        let first_tag = DOC.etag();
        let second_tag = DOC.etag();
        assert!(std::ptr::eq(first_tag, second_tag));
        assert!(first_tag.starts_with("W/\""));

        let response = fixed_json(&HeaderMap::new(), &DOC);
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::ETAG], first_tag);

        let mut headers = HeaderMap::new();
        headers.insert(
            header::IF_NONE_MATCH,
            HeaderValue::from_str(first_tag).unwrap(),
        );
        let cached = fixed_json(&headers, &DOC);
        assert_eq!(cached.status(), StatusCode::NOT_MODIFIED);
    }
}
