mod hosted;
mod judge_call;
pub(crate) use judge_call::{CallError, JudgeProvider};

use crate::{
    App,
    findings::Page,
    hf_tokens::PrivateFile,
    idempotency::Replay,
    mcp::Server,
    web::{ApiError, read_hf_token_request, read_submission},
};
use axum::{
    Extension, Json, Router,
    extract::{DefaultBodyLimit, Path, Query, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post, put},
};
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};
use std::{
    collections::HashMap,
    fs,
    os::unix::fs::DirBuilderExt as _,
    path::{Path as FsPath, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::watch,
    time::{Instant, sleep_until},
};
use uuid::Uuid;

const MAX_KEY: usize = 1024;
const MAX_GOAL: usize = 4096;
const MAX_TOOL_RESULT: usize = 64 * 1024;
const MAX_CONTEXT: usize = 1024 * 1024;
const MAX_OVERHEAD_STEPS: u64 = 64;
const MAX_OVERHEAD_CALLS: u64 = 128;
const AUTH_DIRECTORY: &str = "agent-credentials";
type Result<T> = std::result::Result<T, ApiError>;
type Payload<T> = std::result::Result<Json<T>, JsonRejection>;
type AppState = State<Arc<App>>;

#[derive(Clone, Copy, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Anthropic,
    Openai,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Provider {
    kind: Kind,
    base_url: String,
    model: String,
    max_tokens: u64,
    max_steps: u64,
    max_session_tokens: u64,
    timeout_seconds: u64,
    request_timeout_seconds: u64,
}

#[derive(Serialize)]
struct Settings {
    provider: Option<Provider>,
    key_configured: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    key: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Start {
    goal: String,
    model_id: String,
}

#[derive(Clone, Copy, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Running,
    Completed,
    Cancelled,
    Failed,
    BudgetExhausted,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Summary {
    pub(crate) id: String,
    goal: String,
    model_id: String,
    status: Status,
    steps: u64,
    tokens: u64,
    /// Revisions that this session and its jobs made.
    scratch_ids: Vec<String>,
    /// Jobs that this session queued. They continue after a cancel.
    #[serde(default)]
    job_ids: Vec<String>,
    #[serde(default)]
    conversion_ids: Vec<String>,
    /// The provider and limits of this session. Absent for older sessions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider: Option<Provider>,
    message: Option<String>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Session {
    #[serde(flatten)]
    pub(crate) info: Summary,
    entries: Vec<Entry>,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Entry {
    Assistant {
        text: String,
    },
    ToolCall {
        name: String,
        arguments: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        changes_state: Option<bool>,
    },
    ToolResult {
        name: String,
        result: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        failed: Option<bool>,
    },
}

pub(crate) struct Service {
    auth: Option<PathBuf>,
    // Keep this guard after cancel until the admitted tool (if any) returns.
    active: Mutex<Option<(String, watch::Sender<()>)>>,
}

impl Service {
    pub(crate) fn tool_active(&self) -> bool {
        self.active.lock().map_or(true, |active| active.is_some())
    }

    pub(crate) fn new(data: &FsPath, dist: &FsPath) -> std::io::Result<Self> {
        let root = data.canonicalize()?.join(AUTH_DIRECTORY);
        let dist = dist.canonicalize().or_else(|_| std::path::absolute(dist))?;
        if root.starts_with(&dist) || dist.starts_with(&root) {
            return Err(std::io::Error::other(
                "The web asset directory must not expose agent credential storage",
            ));
        }
        let auth = (|| {
            match fs::DirBuilder::new().mode(0o700).create(&root) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(_) => return None,
            }
            let path = root.join("key");
            PrivateFile::open(&path).ok()?;
            Some(path)
        })();
        Ok(Self {
            auth,
            active: Mutex::new(None),
        })
    }

    fn secret(&self) -> Result<PrivateFile> {
        let path = self.auth.as_ref().ok_or_else(secret_unavailable)?;
        PrivateFile::open(path).map_err(|_| secret_unavailable())
    }

    pub(crate) fn protected_path(&self, path: &FsPath) -> bool {
        self.auth.as_ref().is_some_and(|key| {
            let root = key.parent().unwrap();
            let contains = |path: &FsPath| root.starts_with(path) || path.starts_with(root);
            contains(path) || path.canonicalize().is_ok_and(|path| contains(&path))
        })
    }
}

impl Provider {
    fn validate(&mut self) -> Result<()> {
        let bad_url =
            || ApiError::bad("Use an HTTPS base URL without credentials, a query, or a fragment");
        let url = Url::parse(&self.base_url).map_err(|_| bad_url())?;
        let loopback = url
            .host_str()
            .and_then(|host| {
                host.trim_matches(['[', ']'])
                    .parse::<std::net::IpAddr>()
                    .ok()
            })
            .is_some_and(|ip| ip.is_loopback());
        let path = url.path().trim_end_matches('/');
        if !(url.scheme() == "https" || (url.scheme() == "http" && loopback))
            || url.host().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || self.base_url.len() > 512
            || path.ends_with("/chat/completions")
            || path.ends_with("/messages")
        {
            return Err(bad_url());
        }
        self.base_url = url.as_str().trim_end_matches('/').to_owned();
        self.model = self.model.trim().to_owned();
        if !(1..=200).contains(&self.model.len()) || self.model.chars().any(char::is_control) {
            return Err(ApiError::bad("Enter a model ID of 1 to 200 bytes"));
        }
        if !(1..=16384).contains(&self.max_tokens)
            || !(1..=32).contains(&self.max_steps)
            || !(1..=250000).contains(&self.max_session_tokens)
            || self.max_tokens > self.max_session_tokens
            || !(1..=900).contains(&self.timeout_seconds)
            || !(1..=120).contains(&self.request_timeout_seconds)
        {
            return Err(ApiError::bad(
                "Set provider request and session limits in range",
            ));
        }
        Ok(())
    }

    fn same_endpoint(&self, other: &Self) -> bool {
        self.kind == other.kind && self.base_url == other.base_url
    }

    pub(super) fn uses_max_completion_tokens(&self) -> bool {
        self.kind == Kind::Openai
            && (self.base_url == "https://api.openai.com"
                || self.base_url.starts_with("https://api.openai.com/")
                || is_openai_reasoning_model(&self.model))
    }
}

fn is_openai_reasoning_model(model: &str) -> bool {
    let name = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    ["o1", "o3", "o4", "gpt-5"].iter().any(|prefix| {
        name == *prefix
            || name
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('.'))
    })
}

pub(crate) fn router(app: Arc<App>, mcp: Arc<Server>) -> Router {
    Router::new()
        .route("/settings/agent-provider", get(settings).put(configure))
        .route(
            "/settings/agent-provider/key",
            put(set_key).delete(remove_key),
        )
        .route("/agent/sessions", get(list).post(start))
        .route("/agent/sessions/{id}", get(detail))
        .route("/agent/sessions/{id}/cancel", post(cancel))
        .layer(DefaultBodyLimit::max(8 * 1024))
        .layer(Extension(mcp))
        .with_state(app)
}

fn secret_unavailable() -> ApiError {
    ApiError(
        StatusCode::SERVICE_UNAVAILABLE,
        "Private provider key storage is not available".into(),
    )
}

fn invalid_secret() -> ApiError {
    ApiError::bad("Enter a valid provider API key")
}

fn valid_secret(key: &str) -> bool {
    (8..=MAX_KEY).contains(&key.len()) && key.bytes().all(|b| b.is_ascii_graphic())
}

async fn settings(State(app): AppState) -> Result<Json<Settings>> {
    let provider = app
        .read_store(|store| store.agent_provider())
        .map_err(ApiError::storage)?;
    let key_configured = if provider.is_some() {
        crate::blocking(|| {
            app.agent
                .secret()?
                .configured()
                .map_err(|_| secret_unavailable())
        })?
    } else {
        false
    };
    Ok(Json(Settings {
        provider,
        key_configured,
    }))
}

async fn configure(
    State(app): AppState,
    payload: Payload<Box<RawValue>>,
) -> Result<Json<Settings>> {
    let mut provider: Provider = read_hf_token_request(payload)?;
    provider.validate()?;
    app.with_store(|store| {
        no_active_session(&app)?;
        let secret = app.agent.secret()?;
        let key = secret
            .read(MAX_KEY as u64)
            .map_err(|_| secret_unavailable())?;
        if key.as_deref().is_some_and(|key| {
            valid_secret(key) && (provider.base_url.contains(key) || provider.model.contains(key))
        }) {
            return Err(ApiError::bad("Keep the API key out of the provider fields"));
        }
        let old = store.agent_provider().map_err(ApiError::storage)?;
        let key_configured = if old.is_some_and(|old| provider.same_endpoint(&old)) {
            key.is_some()
        } else {
            // Remove first. A failed settings write must not bind an old key to a new URL.
            secret.change(None).map_err(|_| secret_unavailable())?;
            false
        };
        store
            .put_agent_provider(&provider)
            .map_err(ApiError::storage)?;
        Ok(Json(Settings {
            provider: Some(provider),
            key_configured,
        }))
    })
}

async fn set_key(State(app): AppState, payload: Payload<Box<RawValue>>) -> Result<Json<Settings>> {
    let Key { key } = read_hf_token_request(payload)?;
    if !valid_secret(&key) {
        return Err(invalid_secret());
    }
    change_key(&app, Some(&key))
}

async fn remove_key(State(app): AppState) -> Result<Json<Settings>> {
    change_key(&app, None)
}

fn change_key(app: &App, key: Option<&str>) -> Result<Json<Settings>> {
    app.with_store(|store| {
        no_active_session(app)?;
        let provider = store.agent_provider().map_err(ApiError::storage)?;
        if let Some(key) = key {
            let provider = provider.as_ref().ok_or_else(|| {
                ApiError(
                    StatusCode::CONFLICT,
                    "Save a provider before you set its key".into(),
                )
            })?;
            if provider.base_url.contains(key) || provider.model.contains(key) {
                return Err(ApiError::bad("Keep the API key out of the provider fields"));
            }
        }
        let key_configured = app
            .agent
            .secret()?
            .change(key)
            .map_err(|_| secret_unavailable())?;
        Ok(Json(Settings {
            provider,
            key_configured,
        }))
    })
}

fn no_active_session(app: &App) -> Result<()> {
    if app
        .agent
        .active
        .lock()
        .map_err(ApiError::storage)?
        .is_some()
    {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "Wait for the agent session and its last tool to stop".into(),
        ));
    }
    Ok(())
}

async fn list(State(app): AppState, Query(page): Query<Page>) -> Result<Response> {
    let limit = page.limit()?;
    let cursor = page.cursor.map(|id| id.to_string());
    let rows = app.read_store(|store| -> Result<Vec<Summary>> {
        if let Some(cursor) = &cursor
            && store
                .agent_session(cursor)
                .map_err(ApiError::storage)?
                .is_none()
        {
            return Err(ApiError::bad("unknown cursor"));
        }
        let mut rows = store
            .agent_sessions(cursor.as_deref(), limit + 1)
            .map_err(ApiError::storage)?;
        add_job_outputs(store, &mut rows)?;
        Ok(rows)
    })?;
    Ok(page.respond(rows, limit, |row| &row.id))
}

/// Add what sessions' conversions and jobs made after their tool calls returned.
fn add_job_outputs(store: &crate::store::Store, rows: &mut [Summary]) -> Result<()> {
    let mut conversion_jobs: HashMap<String, Vec<String>> = HashMap::new();
    for info in rows.iter_mut() {
        for id in &info.conversion_ids {
            let jobs = match conversion_jobs.get(id) {
                Some(jobs) => jobs,
                None => {
                    let loaded = store
                        .conversion(id)
                        .map_err(ApiError::storage)?
                        .map(|conversion| conversion.job_ids.into_values().collect())
                        .unwrap_or_default();
                    conversion_jobs.entry(id.clone()).or_insert(loaded)
                }
            };
            for job in jobs {
                if !info.job_ids.iter().any(|existing| existing == job) {
                    info.job_ids.push(job.clone());
                }
            }
        }
    }
    let mut candidates = Vec::new();
    for info in rows.iter() {
        for id in &info.job_ids {
            if !info.scratch_ids.contains(id) {
                candidates.push(id.clone());
            }
        }
    }
    candidates.sort();
    candidates.dedup();
    if candidates.is_empty() {
        return Ok(());
    }
    let existing_scratches = store
        .existing_scratch_ids(&candidates)
        .map_err(ApiError::storage)?;
    for info in rows.iter_mut() {
        // A job that makes a revision gives the revision its own ID.
        for id in &info.job_ids {
            if !info.scratch_ids.contains(id) && existing_scratches.contains(id) {
                info.scratch_ids.push(id.clone());
            }
        }
    }
    Ok(())
}

fn add_job_output(store: &crate::store::Store, info: &mut Summary) -> Result<()> {
    add_job_outputs(store, std::slice::from_mut(info))
}

async fn detail(State(app): AppState, Path(id): Path<Uuid>) -> Result<Json<Session>> {
    Ok(Json(read_session(&app, &id.to_string())?))
}

fn read_session(app: &App, id: &str) -> Result<Session> {
    app.read_store(|store| {
        let mut row = store
            .agent_session(id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("agent session"))?;
        add_job_output(store, &mut row.info)?;
        Ok(row)
    })
}

struct ActiveGuard(Arc<App>);

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if let Ok(mut active) = self.0.agent.active.lock() {
            active.take();
        }
    }
}

async fn start(
    State(app): AppState,
    Extension(mcp): Extension<Arc<Server>>,
    headers: HeaderMap,
    payload: Payload<Box<RawValue>>,
) -> Result<Response> {
    let Json(raw) =
        payload.map_err(|e| ApiError(e.status(), "Enter a valid session request".into()))?;
    let input: Start = serde_json::from_str(raw.get()).map_err(|_| {
        ApiError(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Enter a valid session request".into(),
        )
    })?;
    let (input, submission) = read_submission(&headers, "agent_sessions", Ok(Json(input)))?;
    let started = app.with_store(|store| {
        if let Some(submission) = &submission {
            match store.replay(submission).map_err(ApiError::storage)? {
                Replay::Matched(id) => {
                    let row = store
                        .agent_session(&id)
                        .map_err(ApiError::storage)?
                        .ok_or_else(|| ApiError::not_found("agent session"))?;
                    return Ok(Err(Json(row).into_response()));
                }
                Replay::Conflict => {
                    return Err(ApiError(
                        StatusCode::CONFLICT,
                        "Idempotency-Key already used for a different request".into(),
                    ));
                }
                Replay::New => {}
            }
        }
        if input.goal.trim().is_empty() || input.goal.len() > MAX_GOAL {
            return Err(ApiError::bad("Enter a goal of 1 to 4096 bytes"));
        }
        if store
            .model(&input.model_id)
            .map_err(ApiError::storage)?
            .is_none()
        {
            return Err(ApiError::not_found("Library model"));
        }
        let missing = || {
            ApiError(
                StatusCode::CONFLICT,
                "Set a provider and its API key in Settings".into(),
            )
        };
        let provider = store
            .agent_provider()
            .map_err(ApiError::storage)?
            .ok_or_else(missing)?;
        let key = app
            .agent
            .secret()?
            .read(MAX_KEY as u64)
            .map_err(|_| secret_unavailable())?
            .filter(|key| valid_secret(key))
            .ok_or_else(missing)?;
        if input.goal.contains(&key)
            || input.model_id.contains(&key)
            || headers
                .get("idempotency-key")
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.contains(&key))
        {
            return Err(ApiError::bad(
                "Do not include the provider key in a session",
            ));
        }
        let mut active = app.agent.active.lock().map_err(ApiError::storage)?;
        if active.is_some() {
            return Err(ApiError(
                StatusCode::CONFLICT,
                "An agent session or its last tool is still running".into(),
            ));
        }
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .no_proxy()
            .timeout(Duration::from_secs(provider.request_timeout_seconds))
            .build()
            .map_err(|_| {
                ApiError(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "The provider client is not available".into(),
                )
            })?;
        let id = Uuid::new_v4().to_string();
        let row = Session {
            info: Summary {
                id: id.clone(),
                goal: input.goal,
                model_id: input.model_id,
                status: Status::Running,
                steps: 0,
                tokens: 0,
                scratch_ids: vec![],
                job_ids: vec![],
                conversion_ids: vec![],
                provider: Some(provider.clone()),
                message: None,
            },
            entries: vec![],
        };
        store
            .add_agent_session(&row, submission.as_ref())
            .map_err(ApiError::storage)?;
        let (tx, rx) = watch::channel(());
        *active = Some((id.clone(), tx));
        Ok(Ok((id, row, provider, key, client, rx)))
    })?;
    let (id, row, provider, key, client, rx) = match started {
        Ok(tuple) => tuple,
        Err(replayed) => return Ok(replayed),
    };
    let app = app.clone();
    tokio::spawn(async move {
        let _guard = ActiveGuard(app.clone());
        if run(&app, &mcp, &id, provider, key, client, rx)
            .await
            .is_err()
        {
            let _ = update(&app, &id, |row| {
                finish(row, Status::Failed, "The session could not continue.");
            });
        }
    });
    Ok((StatusCode::CREATED, Json(row)).into_response())
}

async fn cancel(State(app): AppState, Path(id): Path<Uuid>) -> Result<Json<Session>> {
    let id = id.to_string();
    let row = app.with_store(|store| {
        store.stop_agent_session(&id).map_err(ApiError::storage)?;
        let active = app.agent.active.lock().map_err(ApiError::storage)?;
        if let Some((running, tx)) = active.as_ref()
            && *running == id
        {
            let _ = tx.send(());
        }
        let mut row = store
            .agent_session(&id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("agent session"))?;
        add_job_output(store, &mut row.info)?;
        Ok(row)
    })?;
    Ok(Json(row))
}

fn update<T>(app: &App, id: &str, write: impl FnOnce(&mut Session) -> T) -> Result<T> {
    app.with_store(|store| {
        let mut row = store
            .agent_session(id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("agent session"))?;
        let value = write(&mut row);
        store.put_agent_session(&row).map_err(ApiError::storage)?;
        Ok(value)
    })
}

fn finish(row: &mut Session, status: Status, message: &str) {
    if row.info.status == Status::Running {
        row.info.status = status;
        row.info.message = Some(message.into());
    }
}

fn has_secret(value: &Value, secret: &str) -> bool {
    match value {
        Value::String(value) => value.contains(secret),
        Value::Array(items) => items.iter().any(|value| has_secret(value, secret)),
        Value::Object(items) => items
            .iter()
            .any(|(key, value)| key.contains(secret) || has_secret(value, secret)),
        _ => false,
    }
}

const TIME_LIMIT: &str = "The session reached its time limit.";

/// Overhead tool calls (`load_tools` and `get_job` wait polls) do not burn the
/// action step/call budget, while still remaining bounded by separate caps,
/// session token limits, and the wall-clock deadline.
fn is_overhead_call(call: &hosted::Call) -> bool {
    call.name == hosted::LOAD_TOOLS
        || (call.name == "get_job"
            && call
                .arguments
                .get("wait_ms")
                .and_then(Value::as_u64)
                .is_some_and(|ms| ms > 0))
}

fn sanitize_tool_output(
    hosted: &hosted::Conversation,
    mut value: Value,
    mut error: bool,
) -> (Value, bool) {
    if hosted.contains_secret(&value) {
        value = json!({"error":"The tool result contains private data. It was not sent to the provider."});
        error = true;
    } else if serde_json::to_vec(&value).map_or(true, |v| v.len() > MAX_TOOL_RESULT) {
        value =
            json!({"error":"The result is too large for an agent turn. Request a smaller result."});
        error = true;
    }
    (value, error)
}

#[allow(clippy::too_many_arguments)]
async fn run(
    app: &App,
    mcp: &Server,
    id: &str,
    provider: Provider,
    key: String,
    client: Client,
    mut cancel: watch::Receiver<()>,
) -> Result<()> {
    let start = read_session(app, id)?.info;
    let deadline = Instant::now() + Duration::from_secs(provider.timeout_seconds);
    let catalog = mcp.list();
    let mut hosted =
        hosted::Conversation::new(client, provider, key, &catalog, mcp.job_kinds(), &start);
    let mut budget_steps: u64 = 0;
    let mut overhead_steps: u64 = 0;
    let mut calls: u64 = 0;
    let mut overhead_calls: u64 = 0;
    loop {
        let usage = update(app, id, |row| {
            if row.info.status != Status::Running {
                return None;
            }
            if budget_steps >= hosted.provider.max_steps
                || overhead_steps >= MAX_OVERHEAD_STEPS
                || row.info.tokens >= hosted.provider.max_session_tokens
            {
                finish(
                    row,
                    Status::BudgetExhausted,
                    "The session reached its request or token limit.",
                );
                return None;
            }
            if Instant::now() >= deadline {
                finish(row, Status::BudgetExhausted, TIME_LIMIT);
                return None;
            }
            row.info.steps += 1;
            Some(row.info.tokens)
        })?;
        let Some(tokens) = usage else { return Ok(()) };
        let turn = tokio::select! {
            biased;
            _ = cancel.changed() => return Ok(()),
            _ = sleep_until(deadline) => {
                update(app, id, |row| finish(row, Status::BudgetExhausted, TIME_LIMIT))?;
                return Ok(());
            }
            reply = hosted.turn(tokens) => reply,
        };
        let turn = match turn {
            Ok(turn) => turn,
            Err(hosted::Failure::Context) => {
                update(app, id, |row| {
                    finish(
                        row,
                        Status::BudgetExhausted,
                        "The session reached its context size limit.",
                    )
                })?;
                return Ok(());
            }
            Err(hosted::Failure::Provider(message)) => {
                update(app, id, |row| finish(row, Status::Failed, &message))?;
                return Ok(());
            }
        };
        if !turn.calls.is_empty() && turn.calls.iter().all(is_overhead_call) {
            overhead_steps += 1;
        } else {
            budget_steps += 1;
        }
        if !update(app, id, |row| {
            row.info.tokens = row.info.tokens.saturating_add(turn.tokens);
            if row.info.status != Status::Running {
                return false;
            }
            for text in turn.texts {
                row.entries.push(Entry::Assistant { text });
            }
            if row.info.tokens > hosted.provider.max_session_tokens
                || (!turn.calls.is_empty() && row.info.tokens >= hosted.provider.max_session_tokens)
            {
                finish(
                    row,
                    Status::BudgetExhausted,
                    "The session reached its token limit.",
                );
                return false;
            }
            if turn.calls.is_empty() {
                if turn.limited {
                    finish(
                        row,
                        Status::BudgetExhausted,
                        "The provider reached its response token limit.",
                    );
                } else {
                    finish(
                        row,
                        Status::Completed,
                        "The session is complete. Only an operator can approve publish requests.",
                    );
                }
                return false;
            }
            true
        })? {
            return Ok(());
        }
        let mut results = Vec::with_capacity(turn.calls.len());
        let mut pending_calls = turn.calls.into_iter().peekable();
        while let Some(first) = pending_calls.next() {
            let is_concurrent_read =
                first.name != hosted::LOAD_TOOLS && !mcp.changes_state(&first.name);
            if is_concurrent_read {
                let mut batch = vec![first];
                while let Some(next) = pending_calls.peek() {
                    if next.name != hosted::LOAD_TOOLS && !mcp.changes_state(&next.name) {
                        batch.push(pending_calls.next().unwrap());
                    } else {
                        break;
                    }
                }
                // Admit the largest prefix of the read-only batch within budget.
                let mut admitted = Vec::with_capacity(batch.len());
                let mut exceeded = false;
                for call in batch {
                    let overhead = is_overhead_call(&call);
                    if (!overhead && calls >= hosted.provider.max_steps)
                        || (overhead && overhead_calls >= MAX_OVERHEAD_CALLS)
                    {
                        exceeded = true;
                        break;
                    }
                    if overhead {
                        overhead_calls += 1;
                    } else {
                        calls += 1;
                    }
                    admitted.push(call);
                }
                if admitted.is_empty() {
                    update(app, id, |row| {
                        finish(
                            row,
                            Status::BudgetExhausted,
                            "The session reached its tool call limit.",
                        );
                    })?;
                    return Ok(());
                }
                if !update(app, id, |row| {
                    if row.info.status != Status::Running {
                        return false;
                    }
                    if Instant::now() >= deadline {
                        finish(row, Status::BudgetExhausted, TIME_LIMIT);
                        return false;
                    }
                    for call in &admitted {
                        row.entries.push(Entry::ToolCall {
                            name: call.name.clone(),
                            arguments: call.arguments.clone(),
                            changes_state: Some(false),
                        });
                    }
                    true
                })? {
                    return Ok(());
                }
                let futures = admitted.iter().map(|call| {
                    let input = json!({"name": call.name, "arguments": call.arguments});
                    let caller = crate::findings::Caller::Builtin(id.to_owned());
                    async move { mcp.call_as(&input, caller).await }
                });
                // Read-only calls abort immediately on cancel or deadline without
                // holding the active session slot open.
                let replies = tokio::select! {
                    biased;
                    _ = cancel.changed() => return Ok(()),
                    _ = sleep_until(deadline) => {
                        update(app, id, |row| finish(row, Status::BudgetExhausted, TIME_LIMIT))?;
                        return Ok(());
                    }
                    replies = futures_util::future::join_all(futures) => replies,
                };
                let mut batch_entries = Vec::with_capacity(admitted.len());
                for (call, reply) in admitted.into_iter().zip(replies) {
                    let (raw, err) = match reply {
                        Ok(mut value) => {
                            (value["structuredContent"].take(), value["isError"] == true)
                        }
                        Err(message) => (json!({"error": message}), true),
                    };
                    let (value, error) = sanitize_tool_output(&hosted, raw, err);
                    let text = value.to_string();
                    batch_entries.push((call.name, value, error));
                    results.push((call.id, text, error));
                }
                let running = update(app, id, |row| {
                    for (name, value, error) in batch_entries {
                        row.entries.push(Entry::ToolResult {
                            name,
                            result: value,
                            failed: Some(error),
                        });
                    }
                    if exceeded {
                        finish(
                            row,
                            Status::BudgetExhausted,
                            "The session reached its tool call limit.",
                        );
                        return false;
                    }
                    row.info.status == Status::Running
                })?;
                if !running {
                    return Ok(());
                }
                continue;
            }
            let call = first;
            let overhead = is_overhead_call(&call);
            if !update(app, id, |row| {
                if row.info.status != Status::Running {
                    return false;
                }
                let call_limit = (!overhead && calls >= hosted.provider.max_steps)
                    || (overhead && overhead_calls >= MAX_OVERHEAD_CALLS);
                if Instant::now() >= deadline || call_limit {
                    let message = if call_limit {
                        "The session reached its tool call limit."
                    } else {
                        TIME_LIMIT
                    };
                    finish(row, Status::BudgetExhausted, message);
                    return false;
                }
                row.entries.push(Entry::ToolCall {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                    changes_state: Some(mcp.changes_state(&call.name)),
                });
                true
            })? {
                return Ok(());
            }
            if overhead {
                overhead_calls += 1;
            } else {
                calls += 1;
            }
            let (raw, err) = if call.name == hosted::LOAD_TOOLS {
                hosted.load(&call.arguments)
            } else {
                let input = json!({"name":call.name,"arguments":call.arguments});
                let pending = mcp.call_as(&input, crate::findings::Caller::Builtin(id.to_owned()));
                tokio::pin!(pending);
                let reply = tokio::select! {
                    biased;
                    _ = cancel.changed() => return Ok(()),
                    _ = sleep_until(deadline) => {
                        update(app, id, |row| finish(row, Status::BudgetExhausted, TIME_LIMIT))?;
                        return Ok(());
                    },
                    // Once polled, let controller writes finish even if the session stops.
                    first = poll_once(pending.as_mut()) => match first {
                        Some(reply) => reply,
                        None => tokio::select! {
                            _ = cancel.changed() => pending.await,
                            _ = sleep_until(deadline) => {
                                update(app, id, |row| finish(row, Status::BudgetExhausted, TIME_LIMIT))?;
                                pending.await
                            },
                            reply = &mut pending => reply,
                        }
                    }
                };
                match reply {
                    Ok(mut value) => (value["structuredContent"].take(), value["isError"] == true),
                    Err(message) => (json!({"error":message}), true),
                }
            };
            // A later read of a revision or job is not this session's work.
            let made = (!err && mcp.changes_state(&call.name))
                .then(|| Made::by(&call.name, &call.arguments, &raw))
                .flatten();
            let (value, error) = sanitize_tool_output(&hosted, raw, err);
            let text = value.to_string();
            let running = update(app, id, |row| {
                if let Some(made) = made {
                    let (ids, made) = match made {
                        Made::Scratch(made) => (&mut row.info.scratch_ids, made),
                        Made::Job(made) => (&mut row.info.job_ids, made),
                        Made::Conversion(made) => (&mut row.info.conversion_ids, made),
                    };
                    if !ids.contains(&made) {
                        ids.push(made);
                    }
                }
                row.entries.push(Entry::ToolResult {
                    name: call.name,
                    result: value,
                    failed: Some(error),
                });
                row.info.status == Status::Running
            })?;
            if !running {
                return Ok(());
            }
            results.push((call.id, text, error));
        }
        hosted.add_results(results);
    }
}

/// What one successful write tool made.
enum Made {
    Scratch(String),
    Job(String),
    Conversion(String),
}

impl Made {
    fn by(tool: &str, arguments: &Value, result: &Value) -> Option<Self> {
        let id = result["id"].as_str()?;
        if Uuid::parse_str(id).is_err() || tool.starts_with("cancel_") {
            return None;
        }
        if result["job_ids"].is_object() {
            Some(Self::Conversion(id.into()))
        } else if result["input_ids"].is_array() && result["state"].is_string() {
            Some(Self::Job(id.into()))
        } else if result["state"] == "scratch" && arguments["id"] != id {
            Some(Self::Scratch(id.into()))
        } else {
            None
        }
    }
}

async fn poll_once<F: Future>(mut future: std::pin::Pin<&mut F>) -> Option<F::Output> {
    std::future::poll_fn(|cx| {
        std::task::Poll::Ready(match future.as_mut().poll(cx) {
            std::task::Poll::Ready(value) => Some(value),
            std::task::Poll::Pending => None,
        })
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_provider(kind: Kind, base_url: &str, model: &str) -> Provider {
        Provider {
            kind,
            base_url: base_url.into(),
            model: model.into(),
            max_tokens: 1024,
            max_steps: 12,
            max_session_tokens: 20000,
            timeout_seconds: 60,
            request_timeout_seconds: 10,
        }
    }

    #[test]
    fn reasoning_model_detection_covers_openai_and_proxy_prefixes() {
        for model in [
            "o1",
            "o1-mini",
            "o1-preview",
            "o3",
            "o3-mini",
            "o4-mini",
            "gpt-5",
            "gpt-5-mini",
            "gpt-5.2",
            "openai/o3-mini",
            "azure/gpt-5-nano",
            "OPENAI/O4-MINI",
        ] {
            let p = test_provider(Kind::Openai, "https://openrouter.example/api/v1", model);
            assert!(
                p.uses_max_completion_tokens(),
                "expected reasoning model detection for {model}"
            );
        }
        // Standard models on non-OpenAI hosts keep max_tokens.
        for model in ["gpt-4o", "llama-3.3-70b", "qwen2.5-72b", "o10-custom"] {
            let p = test_provider(Kind::Openai, "https://local.example/v1", model);
            assert!(
                !p.uses_max_completion_tokens(),
                "did not expect max_completion_tokens for {model}"
            );
        }
        // api.openai.com always uses max_completion_tokens for OpenAI kind.
        assert!(
            test_provider(Kind::Openai, "https://api.openai.com/v1", "gpt-4o")
                .uses_max_completion_tokens()
        );
        // Anthropic always uses max_tokens.
        assert!(
            !test_provider(Kind::Anthropic, "https://api.anthropic.com/v1", "o3-mini")
                .uses_max_completion_tokens()
        );
    }
}
