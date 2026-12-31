use crate::{App, domain::now, web::ApiError};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode, header::AUTHORIZATION},
    routing::{get, post},
};
use brewery_worker::{
    behavior_direction::SplitCounts,
    is_digest,
    scratch_eval::registered::{Classifier, Config, Partition, Request, name_valid},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::OpenOptions,
    io::Read,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    sync::Arc,
};
use subtle::ConstantTimeEq;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operator {
    operator: String,
    token: String,
}

impl Operator {
    pub fn from_env(var: &str) -> Result<Option<Self>, crate::Error> {
        let Some(path) = std::env::var_os(var) else {
            return Ok(None);
        };
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        let meta = file.metadata()?;
        // SAFETY: geteuid has no arguments and no memory or process side effects.
        let uid = unsafe { libc::geteuid() };
        if !meta.is_file() || meta.mode() & 0o077 != 0 || meta.uid() != uid || meta.len() > 4096 {
            return Err("operator credentials must be a private, owned regular file".into());
        }
        let mut raw = Vec::new();
        file.take(4097).read_to_end(&mut raw)?;
        let record: Self =
            serde_json::from_slice(&raw).map_err(|_| "invalid operator credentials")?;
        if raw.len() > 4096 || !name_valid(&record.operator) || !is_digest(&record.token) {
            return Err("invalid operator credentials".into());
        }
        Ok(Some(record))
    }

    pub(crate) fn authenticate(&self, headers: &HeaderMap) -> Option<&str> {
        let token = crate::web::single(headers, AUTHORIZATION.as_str())
            .ok()??
            .strip_prefix("Bearer ")?;
        bool::from(token.as_bytes().ct_eq(self.token.as_bytes())).then_some(&self.operator)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Pair<T> {
    tune: T,
    final_gate: T,
}

impl<T> Pair<T> {
    fn get(&self, partition: Partition) -> &T {
        match partition {
            Partition::Tune => &self.tune,
            Partition::FinalGate => &self.final_gate,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Source {
    url: String,
    sha256: String,
    size: u64,
    license: String,
    format: Format,
    field: String,
    system: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    filter: Option<Filter>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Format {
    Csv,
    Json,
    Jsonl,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Filter {
    field: String,
    equals: Value,
}

impl Source {
    fn valid(&self) -> bool {
        let url = reqwest::Url::parse(&self.url).ok();
        let pinned = url.as_ref().is_some_and(|url| {
            url.scheme() == "https"
                && url.has_host()
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none()
                && url.path().rsplit_once('/').is_some_and(|(path, tail)| {
                    !tail.is_empty()
                        && path.split('/').any(|part| {
                            part.len() == 40
                                && part
                                    .bytes()
                                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                        })
                })
        });
        let label =
            |s: &str| !s.trim().is_empty() && s.len() <= 160 && !s.chars().any(char::is_control);
        self.url.len() <= 2048
            && pinned
            && is_digest(&self.sha256)
            && (1..=48 * 1024 * 1024).contains(&self.size)
            && label(&self.license)
            && label(&self.field)
            && self.system.len() <= 4096
            && !self.system.contains(['\0'])
            && !self.system.contains("<|")
            && self.filter.as_ref().is_none_or(|filter| {
                label(&filter.field)
                    && match &filter.equals {
                        Value::String(s) => s.len() <= 512,
                        Value::Null | Value::Bool(_) | Value::Number(_) => true,
                        _ => false,
                    }
                    && (!matches!(self.format, Format::Csv) || filter.equals.is_string())
            })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    pub name: String,
    positive: Source,
    negative: Source,
    sizes: Pair<usize>,
    pins: Pair<String>,
    classifier: Classifier,
}

impl Spec {
    fn validate(&self) -> Result<(), ApiError> {
        if !name_valid(&self.name)
            || !self.positive.valid()
            || !self.negative.valid()
            || ![self.sizes.tune, self.sizes.final_gate]
                .iter()
                .all(|n| (1..=512).contains(n))
            || !is_digest(&self.pins.tune)
            || !is_digest(&self.pins.final_gate)
            || self.pins.tune == self.pins.final_gate
        {
            return Err(ApiError::bad(
                "invalid evaluation set pins, sources or partition sizes",
            ));
        }
        self.classifier
            .validate()
            .map_err(|e| ApiError::bad(e.to_string()))
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct LocalContrast {
    name: String,
    contrast_only: ContrastOnly,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ContrastOnly {
    tune_sha256: String,
    sources: ContrastSources,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ContrastSources {
    fit_positive: ContrastSource,
    fit_negative: ContrastSource,
    screen_positive: ContrastSource,
    screen_negative: ContrastSource,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ContrastSource {
    sha256: String,
    rows: usize,
}

impl LocalContrast {
    fn validate(&self) -> Result<(), ApiError> {
        let sources = &self.contrast_only.sources;
        let all = [
            &sources.fit_positive,
            &sources.fit_negative,
            &sources.screen_positive,
            &sources.screen_negative,
        ];
        if !name_valid(&self.name)
            || !is_digest(&self.contrast_only.tune_sha256)
            || all
                .iter()
                .any(|s| !is_digest(&s.sha256) || !(2..=512).contains(&s.rows))
            || all
                .iter()
                .enumerate()
                .any(|(i, s)| all[..i].iter().any(|t| s.sha256 == t.sha256))
            || sources.fit_positive.rows != sources.fit_negative.rows
            || sources.screen_positive.rows != sources.screen_negative.rows
            || sources.fit_positive.rows + sources.screen_positive.rows
                > brewery_worker::behavior_direction::MAX_REGISTERED_ROWS
        {
            return Err(ApiError::bad(
                "invalid local contrast pin, source hashes or split counts",
            ));
        }
        Ok(())
    }
}

// One short-lived value for each request. A box would not save useful memory.
#[allow(clippy::large_enum_variant)]
#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum Registration {
    Marker(Spec),
    Contrast(LocalContrast),
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Record {
    spec: Registration,
    operator: String,
    registered_at_ms: u64,
}

impl Record {
    pub(crate) fn name(&self) -> &str {
        match &self.spec {
            Registration::Marker(spec) => &spec.name,
            Registration::Contrast(spec) => &spec.name,
        }
    }

    pub fn resolve(&self, request: &Request) -> Option<Config> {
        let Registration::Marker(spec) = &self.spec else {
            return None;
        };
        Some(Config {
            name: spec.name.clone(),
            partition: request.partition,
            sha256: spec.pins.get(request.partition).clone(),
            size_per_side: *spec.sizes.get(request.partition),
            classifier: spec.classifier.clone(),
        })
    }

    /// The digest and pair counts of a contrast-only set.
    pub(crate) fn contrast(&self) -> Option<(String, SplitCounts)> {
        let Registration::Contrast(spec) = &self.spec else {
            return None;
        };
        let contrast = &spec.contrast_only;
        Some((
            contrast.tune_sha256.clone(),
            SplitCounts {
                train: contrast.sources.fit_positive.rows,
                held_out: contrast.sources.screen_positive.rows,
            },
        ))
    }

    /// The pinned `tune` / `fit` digest if this evaluation set has a tune partition.
    /// Never returns `screen` or `final_gate`.
    pub(crate) fn tune_pin(&self) -> Option<String> {
        match &self.spec {
            Registration::Marker(spec) if spec.sizes.tune > 0 => Some(spec.pins.tune.clone()),
            Registration::Contrast(spec)
                if spec.contrast_only.sources.fit_positive.rows > 0
                    && spec.contrast_only.sources.fit_negative.rows > 0 =>
            {
                Some(spec.contrast_only.tune_sha256.clone())
            }
            _ => None,
        }
    }

    pub(crate) fn summary(self) -> Summary {
        let splits = self.contrast().map(|(_, pairs)| Splits {
            fit: pairs.train,
            screen: pairs.held_out,
        });
        let (name, sizes, contrast_only) = match self.spec {
            Registration::Marker(s) => (s.name, s.sizes, None),
            Registration::Contrast(s) => {
                let sources = s.contrast_only.sources;
                (
                    s.name,
                    Pair {
                        tune: sources.fit_positive.rows + sources.screen_positive.rows,
                        final_gate: 0,
                    },
                    Some(true),
                )
            }
        };
        Summary {
            name,
            sizes,
            contrast_only,
            splits,
            operator: self.operator,
            registered_at_ms: self.registered_at_ms,
        }
    }
}

#[derive(Serialize)]
struct Splits {
    fit: usize,
    screen: usize,
}

#[derive(Serialize)]
pub(crate) struct Summary {
    name: String,
    sizes: Pair<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    contrast_only: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    splits: Option<Splits>,
    operator: String,
    registered_at_ms: u64,
}

#[derive(Serialize)]
struct List {
    sets: Vec<Summary>,
    generation_sets: &'static [brewery_worker::runtime_eval::Set],
}

pub fn router() -> Router<Arc<App>> {
    Router::new().route("/evaluation-sets", get(list)).route(
        "/admin/evaluation-sets",
        post(register).layer(DefaultBodyLimit::max(96 * 1024)),
    )
}

/// Complete a direction job's `registered` option with the pinned tune digest
/// from this controller's store. The caller submits only the set name; the
/// final-gate digest is never reachable from a submitted request.
pub(crate) fn resolve_registered_pin(
    store: &crate::store::Store,
    mut options: serde_json::Map<String, serde_json::Value>,
) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let Some(registered) = options.get("registered").cloned() else {
        return Ok(options);
    };
    if !registered
        .as_object()
        .is_some_and(|r| r.keys().all(|k| matches!(k.as_str(), "name" | "sha256")))
    {
        return Err("registered contrast requires its name and optional matching digest".into());
    }
    let name = registered
        .get("name")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let submitted = registered
        .get("sha256")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let record = store
        .evaluation_set(&name)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "unknown registered evaluation set".to_string())?;
    let (pin, splits) = match record.spec {
        Registration::Marker(spec) => (spec.pins.tune, None),
        Registration::Contrast(spec) => {
            let c = spec.contrast_only;
            (
                c.tune_sha256,
                Some(brewery_worker::behavior_direction::SplitCounts {
                    train: c.sources.fit_positive.rows,
                    held_out: c.sources.screen_positive.rows,
                }),
            )
        }
    };
    if !submitted.is_empty() && submitted != pin {
        return Err("registered contrast digest does not match the stored set".into());
    }
    options.insert(
        "registered".into(),
        serde_json::to_value(brewery_worker::behavior_direction::Registered {
            name,
            sha256: pin,
            splits,
        })
        .map_err(|e| e.to_string())?,
    );
    Ok(options)
}

async fn list(State(app): State<Arc<App>>) -> Result<Json<List>, ApiError> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    Ok(Json(List {
        sets: store.evaluation_sets().map_err(ApiError::storage)?,
        generation_sets: brewery_worker::runtime_eval::SETS,
    }))
}

async fn register(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    body: Result<Json<Registration>, JsonRejection>,
) -> Result<(StatusCode, Json<Summary>), ApiError> {
    let Some(operator) = app
        .evaluation_operator
        .as_ref()
        .and_then(|operator| operator.authenticate(&headers))
    else {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "evaluation set registration requires operator credentials".into(),
        ));
    };
    let Json(spec) = body.map_err(|_| ApiError::bad("invalid evaluation set registration"))?;
    match &spec {
        Registration::Marker(spec) => spec.validate()?,
        Registration::Contrast(spec) => spec.validate()?,
    }
    let row = Record {
        spec,
        operator: operator.into(),
        registered_at_ms: now(),
    };
    let store = app.store.lock().map_err(ApiError::storage)?;
    if !store
        .insert_evaluation_set(&row)
        .map_err(ApiError::storage)?
    {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "evaluation set name is already registered".into(),
        ));
    }
    Ok((StatusCode::CREATED, Json(row.summary())))
}
