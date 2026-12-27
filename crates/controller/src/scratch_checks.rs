use super::*;
use crate::{
    domain::{Envelope, Job, Model},
    scratch_token_loss,
    web::{read_submission, replay},
};
use axum::response::{IntoResponse, Response};
use brewery_worker::{
    scratch_eval::{self, BehaviorConfig, BehaviorMetric as Metric, BehaviorReport, registered},
    weight_source::{Header, LIMIT as HEADER_LIMIT},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

const SCHEMA: &str = "brewery.scratch-checks.v1";
const BEHAVIOR_SCHEMA: &str = "brewery.scratch-behavior.v1";
const FIXTURES: &str = include_str!("../../eval/data/edit-checks/manifest.json");
const NO_GGUF: &str = "convert both scratch revisions to private GGUF";
const METRICS: &[(&str, &str)] = &[
    ("counterfact_efficacy", "higher"),
    ("counterfact_target_probability", "higher"),
    ("counterfact_target_rank", "lower"),
    ("counterfact_paraphrase", "higher"),
    ("counterfact_paraphrase_probability", "higher"),
    ("counterfact_paraphrase_rank", "lower"),
    ("counterfact_locality_probability", "neither"),
    ("counterfact_locality_rank", "neither"),
    ("zsre_efficacy", "higher"),
    ("zsre_target_probability", "higher"),
    ("zsre_target_rank", "lower"),
    ("zsre_paraphrase", "higher"),
    ("zsre_paraphrase_probability", "higher"),
    ("zsre_paraphrase_rank", "lower"),
    ("zsre_locality_probability", "neither"),
    ("zsre_locality_rank", "neither"),
    ("perplexity", "lower"),
];

#[derive(Deserialize, Serialize)]
#[serde(remote = "Self")]
pub(super) struct Bundle {
    schema: String,
    id: String,
    revision_sha256: String,
    parent_sha256: String,
    created_at_ms: u64,
    qualification: String,
    integrity: Check,
    smoke: Check,
    behavior: Check,
    /// The operator limits that decided smoke and behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    thresholds: Option<Thresholds>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    behavior_direction: Option<BehaviorReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    registered_marker: Option<registered::Report>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hgn_stored: Option<brewery_worker::hgn_checks::Report>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    direction_import: Option<crate::directions::import::Provenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    program_correctness: Option<Check>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    program_cases: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    offline_report: Option<OfflineReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    measured_report: Option<OfflineReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    measured_job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    token_loss: Option<scratch_token_loss::Reference>,
    #[serde(default)]
    job_refs: Vec<JobRef>,
    acknowledged_at_ms: Option<u64>,
}

impl Serialize for Bundle {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        Bundle::serialize(self, s)
    }
}

impl<'de> Deserialize<'de> for Bundle {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let mut bundle = Bundle::deserialize(d)?;
        // Older bundles said `passed` when a report only arrived.
        let limits = bundle.thresholds.clone().unwrap_or_default();
        for (check, limits) in [
            (&mut bundle.smoke, limits.smoke),
            (&mut bundle.behavior, limits.behavior),
        ] {
            if limits.is_empty() && matches!(check, Check::Passed) {
                *check = Check::Measured;
            }
        }
        Ok(bundle)
    }
}

/// Operator limits on the measured values, one list for each judged check.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Thresholds {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    smoke: Vec<Limit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    behavior: Vec<Limit>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Limit {
    metric: String,
    /// Bounds on the child value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max: Option<f64>,
    /// Bounds on the change from the parent value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_increase: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_decrease: Option<f64>,
}

const BEHAVIOR_DIRECTION_METRICS: &[&str] = &[
    "slop_marker_rate",
    "sycophancy_agreement_rate",
    "response_length_tokens",
    "kl_first_token_nats",
    "kl_continuation_nats",
];

impl Thresholds {
    pub(super) fn validate(&self, behavior: Option<&BehaviorConfig>) -> Result<()> {
        let known = |name: &str| {
            METRICS.iter().any(|(metric, _)| *metric == name)
                || behavior.is_some_and(|config| {
                    BEHAVIOR_DIRECTION_METRICS.contains(&name)
                        || name == "benign_refusal_rate"
                            && config.prompt_sets.contains_key("benign_refusal")
                })
        };
        let limits = || self.smoke.iter().chain(&self.behavior);
        if limits().next().is_none()
            || self.smoke.len() > 32
            || self.behavior.len() > 32
            || !limits().all(|limit| {
                let bounds = [limit.min, limit.max, limit.max_increase, limit.max_decrease];
                known(&limit.metric)
                    && bounds.iter().any(Option::is_some)
                    && bounds.iter().flatten().all(|v| v.is_finite())
                    && [limit.max_increase, limit.max_decrease]
                        .iter()
                        .flatten()
                        .all(|v| *v >= 0.)
            })
        {
            return Err(ApiError::bad(
                "thresholds need 1 to 32 limits, each on a measured metric with a finite bound",
            ));
        }
        Ok(())
    }
}

/// `measured` without limits; a metric that is missing fails its limit.
fn judge<'a>(limits: &[Limit], metrics: impl Iterator<Item = &'a Metric> + Clone) -> Check {
    if limits.is_empty() {
        return Check::Measured;
    }
    let mut failures = Vec::new();
    for limit in limits {
        let name = &limit.metric;
        let Some(m) = metrics.clone().find(|m| m.name == *name) else {
            failures.push(format!("{name} was not measured"));
            continue;
        };
        for (broken, bound, value) in [
            (limit.min.is_some_and(|v| m.child < v), "min", limit.min),
            (limit.max.is_some_and(|v| m.child > v), "max", limit.max),
            (
                limit.max_increase.is_some_and(|v| m.child - m.parent > v),
                "max_increase",
                limit.max_increase,
            ),
            (
                limit.max_decrease.is_some_and(|v| m.parent - m.child > v),
                "max_decrease",
                limit.max_decrease,
            ),
        ] {
            if broken {
                failures.push(format!(
                    "{name}: parent {}, child {} breaks {bound} {}",
                    m.parent,
                    m.child,
                    value.unwrap_or_default()
                ));
            }
        }
    }
    if failures.is_empty() {
        Check::Passed
    } else {
        Check::Failed {
            reason: failures.join("; "),
        }
    }
}

impl Bundle {
    pub(super) fn finding_receipt(&self) -> Option<(&str, Value)> {
        let report = self.measured_report.as_ref()?;
        Some((
            self.measured_job_id.as_deref()?,
            json!({
                "check_bundle_id": self.id,
                "artifact_sha256": self.token_loss.as_ref()?.sha256,
                "runner_sha256": report.runner_sha256,
                "fixture_sha256": report.fixture_sha256,
                "parent_gguf_sha256": report.parent_gguf_sha256,
                "revision_gguf_sha256": report.revision_gguf_sha256,
                "revision_sha256": self.revision_sha256,
                "heldout_sha256": scratch_token_loss::heldout_sha256(),
            }),
        ))
    }

    pub(super) fn token_loss(&self) -> Option<(&str, &scratch_token_loss::Reference)> {
        Some((&self.id, self.token_loss.as_ref()?))
    }
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub(super) enum Check {
    Passed,
    /// A report exists and no operator limit judges it.
    Measured,
    Failed {
        reason: String,
    },
    NotRun {
        reason: String,
    },
    Reported {
        reason: String,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Run {
    pub(super) sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) behavior_direction: Option<BehaviorConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) registered_marker: Option<registered::Request>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) thresholds: Option<Thresholds>,
}

#[derive(Clone, Copy, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    Parent,
    Child,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    job_id: String,
    role: Role,
}

#[derive(Deserialize, Serialize)]
struct JobRef {
    #[serde(flatten)]
    reference: Reference,
    kind: String,
    // Legacy, unverified references are retained for existing bundles only.
    verified_revision: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OfflineReport {
    schema: String,
    qualification: String,
    parent_sha256: String,
    revision_sha256: String,
    parent_gguf_sha256: String,
    revision_gguf_sha256: String,
    runner_sha256: String,
    /// The engine adds these. Reports stored before them have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    script_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    interpreter_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    registered_script_sha256: Option<String>,
    fixture_sha256: std::collections::BTreeMap<String, String>,
    metrics: Vec<Metric>,
    parent_generation: String,
    child_generation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    behavior_direction: Option<BehaviorReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    registered_marker: Option<registered::Report>,
}

impl OfflineReport {
    fn validate(&self, row: &Revision) -> Result<()> {
        let fixture_sha256: std::collections::BTreeMap<String, String> =
            serde_json::from_str(FIXTURES).map_err(ApiError::storage)?;
        if self.schema != BEHAVIOR_SCHEMA
            || self.qualification != "not release-qualified"
            || self.parent_sha256 != row.provenance.parent_sha256
            || self.revision_sha256 != row.sha256
            || self.fixture_sha256 != fixture_sha256
            || ![
                &self.parent_gguf_sha256,
                &self.revision_gguf_sha256,
                &self.runner_sha256,
            ]
            .into_iter()
            .chain(self.script_sha256.as_ref())
            .chain(self.interpreter_sha256.as_ref())
            .chain(self.registered_script_sha256.as_ref())
            .all(|sha| brewery_worker::is_digest(sha))
            || self.parent_generation.is_empty()
            || self.child_generation.is_empty()
            || self.parent_generation.len() > 4096
            || self.child_generation.len() > 4096
            || self.metrics.len() != METRICS.len()
        {
            return Err(ApiError::bad(
                "behavior report does not match this revision or protocol",
            ));
        }
        for (name, better) in METRICS {
            let mut found = self.metrics.iter().filter(|m| m.name == *name);
            let Some(m) = found.next() else {
                return Err(ApiError::bad("missing behavior metric"));
            };
            let low = if name.ends_with("_rank") || *name == "perplexity" {
                1.
            } else {
                0.
            };
            let high = if low == 0. { 1. } else { 1e12 };
            if m.better != *better
                || found.next().is_some()
                || ![m.parent, m.child]
                    .into_iter()
                    .all(|v| (low..=high).contains(&v))
            {
                return Err(ApiError::bad("invalid behavior metric"));
            }
        }
        Ok(())
    }
}

pub(super) async fn get(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Json<Bundle>> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    record(&store, &id)?
        .check_bundle
        .map(Json)
        .ok_or_else(|| ApiError::not_found("scratch check bundle"))
}

pub(super) async fn run(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Run>,
) -> Result<Response> {
    let request = read(payload)?;
    if let Some(config) = &request.behavior_direction {
        config
            .validate()
            .map_err(|e| ApiError::bad(e.to_string()))?;
    }
    if let Some(thresholds) = &request.thresholds {
        thresholds.validate(request.behavior_direction.as_ref())?;
    }
    // Keep the existing scratch writer serialization for checks and edits.
    let slot = app.scratch_slots.clone().try_acquire_owned().map_err(|_| {
        ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "scratch editor is busy".into(),
        )
    })?;
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let (_, submission) =
            read_submission(&headers, "scratch-checks", Ok(Json((&id, &request))))?;
        check(&app, id, request, submission.as_ref())
    })
    .await
    .map_err(ApiError::storage)?
}

pub(super) fn check(
    app: &App,
    id: String,
    request: Run,
    key: Option<&Submission<'_>>,
) -> Result<Response> {
    let (row, directory, parent, marker) = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(key) = key
            && let Replay::Matched(ref id) = store.replay(key).map_err(ApiError::storage)?
            && let Some(prior) = store.scratch(id).map_err(ApiError::storage)?
        {
            return Ok((StatusCode::OK, Json(prior)).into_response());
        }
        if let Some(response) = replay(&store, key)? {
            return Ok(response);
        }
        let row = visible(&store, &id)?;
        if row.state != RevisionState::Scratch || row.sha256 != request.sha256 {
            return Err(conflict(
                "run checks for the current hash of an unrequested scratch revision",
            ));
        }
        if row.is_indexed_hf() {
            return Err(conflict("indexed HF scratch does not support check jobs"));
        }
        if request.thresholds.is_some() && (row.is_hgn() || row.is_compiled_program()) {
            return Err(ApiError::bad(
                "thresholds apply to the measured GGUF checks only",
            ));
        }
        if row.is_hgn() {
            if request.registered_marker.is_some() {
                return Err(ApiError::bad(
                    "registered marker checks require GGUF; HGN generation belongs to H6",
                ));
            }
            if request.behavior_direction.is_some() {
                return Err(ApiError::bad(
                    "HGN stored checks do not accept behavior_direction",
                ));
            }
            return hgn_checks::submit(app, &store, &row, key);
        }
        admit(app, &row.provenance.worker)?;
        let root = store.scratch_root();
        if row.is_compiled_program() {
            if request.behavior_direction.is_some() || request.registered_marker.is_some() {
                return Err(ApiError::bad("behavior checks require a language model"));
            }
            let directory = root.join(&id);
            drop(store);
            return program::check(app, row, &directory, key);
        }
        let parent_id = &row.provenance.parent_id;
        let parent = if let Some(parent) = store.scratch(parent_id).map_err(ApiError::storage)? {
            (parent.state != RevisionState::Discarded
                && parent.sha256 == row.provenance.parent_sha256)
                .then(|| jobs::input(&store, &parent, scratch::MODEL, "safetensors"))
        } else if let Some(model) = store.model(parent_id).map_err(ApiError::storage)? {
            let path = FsPath::new(&model.path);
            if model.kind != "safetensors" || model.host != row.provenance.worker {
                return Err(conflict("parent is not the reviewed SafeTensors source"));
            }
            require_source(app, &model.host, path)?;
            Some(model)
        } else {
            None
        };
        let marker = request
            .registered_marker
            .as_ref()
            .map(|marker| {
                if !registered::name_valid(&marker.name) {
                    return Err(ApiError::bad("invalid evaluation set name"));
                }
                store
                    .evaluation_set(&marker.name)
                    .map_err(ApiError::storage)?
                    .ok_or_else(|| ApiError::not_found("evaluation set"))?
                    .resolve(marker)
                    .ok_or_else(|| ApiError::bad("contrast-only sets cannot run marker checks"))
            })
            .transpose()?;
        (row, root.join(&id), parent, marker)
    };
    let integrity = match &parent {
        Some(parent) => integrity(
            &row,
            FsPath::new(&parent.path),
            &directory.join(scratch::MODEL),
        ),
        None => Err("immediate parent is not available".into()),
    };
    let mut store = app.store.lock().map_err(ApiError::storage)?;
    let mut row = visible(&store, &id)?;
    // The parent was chosen before the integrity check, without the lock.
    if let Some(parent) = &parent
        && let Some(prior) = store.scratch(&parent.id).map_err(ApiError::storage)?
    {
        files_present(&prior)?;
    }
    if store
        .scratch_has_jobs(&id, Some(jobs::CHECK))
        .map_err(ApiError::storage)?
    {
        return Err(conflict("checks are already running for this revision"));
    }
    if let (Ok(()), Some(parent)) = (&integrity, parent)
        && let Some((job, envelope)) = plan(
            &store,
            &row,
            parent,
            request.behavior_direction.as_ref(),
            marker.as_ref(),
            request.thresholds.as_ref(),
        )?
    {
        return jobs::enqueue(app, &mut store, job, envelope, key, StatusCode::ACCEPTED);
    }
    if request.behavior_direction.is_some() || marker.is_some() || request.thresholds.is_some() {
        return Err(conflict(integrity.err().as_deref().unwrap_or(NO_GGUF)));
    }
    let failure = integrity.err();
    row.check_bundle = Some(bundle(&row, failure, None));
    write_behavior(&row, &directory).map_err(ApiError::storage)?;
    store
        .update_scratch(&row, RevisionState::Scratch, None, key)
        .map_err(ApiError::storage)?;
    Ok((StatusCode::OK, Json(row)).into_response())
}

fn plan(
    store: &Store,
    row: &Revision,
    parent: Model,
    behavior: Option<&BehaviorConfig>,
    marker: Option<&registered::Config>,
    thresholds: Option<&Thresholds>,
) -> Result<Option<(Job, Envelope)>> {
    if row.gguf.is_none() {
        return Ok(None);
    }
    let (child_gguf, child_pin) = jobs::trace_input(store, &row.id)?;
    let (parent_gguf, parent_pin) = if row.sha256 == row.provenance.parent_sha256 {
        // A byte-identical root copy already has its parent's exact weights.
        (child_gguf.clone(), child_pin.clone())
    } else {
        let scratch_parent = store
            .scratch(&parent.id)
            .map_err(ApiError::storage)?
            .filter(|p| p.gguf.is_some() && p.sha256 == row.provenance.parent_sha256);
        let library_copy = if scratch_parent.is_none() && row.provenance.heretic.is_some() {
            // A Library source's GGUF is acceptable only from a verified
            // byte-identical W3 copy converted through the private GGUF job.
            store
                .scratches()
                .map_err(ApiError::storage)?
                .into_iter()
                .find(|p| {
                    p.state != RevisionState::Discarded
                        && p.gguf.is_some()
                        && p.provenance.method == "copy"
                        && p.provenance.parent_id == parent.id
                        && p.provenance.worker == parent.host
                        && p.sha256 == row.provenance.parent_sha256
                })
        } else {
            None
        };
        let Some(parent) = scratch_parent.or(library_copy) else {
            return Ok(None);
        };
        jobs::trace_input(store, &parent.id)?
    };
    let child = jobs::input(store, row, scratch::MODEL, "safetensors");
    let pins = BTreeMap::from([
        (parent_gguf.path.clone(), parent_pin),
        (child_gguf.path.clone(), child_pin),
        (parent.path.clone(), row.provenance.parent_sha256.clone()),
        (child.path.clone(), row.sha256.clone()),
    ]);
    let mut options = serde_json::Map::new();
    if let Some(config) = behavior {
        options.insert("behavior_direction".into(), json!(config));
    }
    if let Some(config) = marker {
        options.insert("registered_marker".into(), json!(config));
    }
    let (mut job, mut envelope) = jobs::private_job(
        jobs::CHECK,
        vec![parent_gguf, child_gguf, parent, child],
        Value::Object(options),
    );
    if let Some(config) = marker {
        job.options.insert(
            "registered_marker".into(),
            json!({
                "name":config.name, "partition":config.partition
            }),
        );
    }
    // The controller applies the limits. The worker does not receive them.
    if let Some(thresholds) = thresholds {
        job.options.insert("thresholds".into(), json!(thresholds));
    }
    envelope.scratch_pins = pins;
    Ok(Some((job, envelope)))
}

pub(super) fn finish(
    mut row: Revision,
    envelope: &Envelope,
    job: &Job,
    result: &Value,
    directory: &FsPath,
) -> std::result::Result<(Revision, Value), crate::Error> {
    let mut result = result.clone();
    let tokens = result
        .as_object_mut()
        .and_then(|report| report.remove("token_loss"))
        .map(serde_json::from_value::<scratch_token_loss::Sentences>)
        .transpose()?;
    let mut measured: OfflineReport = serde_json::from_value(result)?;
    measured
        .validate(&row)
        .map_err(|_| "invalid scratch behavior protocol or measurements")?;
    if measured.script_sha256.is_none() || measured.interpreter_sha256.is_none() {
        return Err("behavior report does not name its script and interpreter".into());
    }
    let thresholds = job
        .options
        .get("thresholds")
        .map(|value| serde_json::from_value::<Thresholds>(value.clone()))
        .transpose()?;
    for (input, sha) in envelope.inputs.iter().zip([
        &measured.parent_gguf_sha256,
        &measured.revision_gguf_sha256,
        &measured.parent_sha256,
        &measured.revision_sha256,
    ]) {
        if envelope.scratch_pins.get(&input.path) != Some(sha) {
            return Err("worker behavior result does not match the pinned inputs".into());
        }
    }
    let options = scratch_eval::check_options(&json!(envelope.options))?;
    let behavior = measured.behavior_direction.take();
    scratch_eval::validate_behavior(behavior.as_ref(), options.behavior_direction.as_ref())?;
    let marker = measured.registered_marker.take();
    registered::validate_report(marker.as_ref(), options.registered_marker.as_ref())?;
    let perplexity = measured.metrics.iter().find(|m| m.name == "perplexity");
    let (parent, child) = perplexity
        .map(|m| (m.parent, m.child))
        .ok_or("missing perplexity result")?;
    let mut bundle = bundle(&row, None, Some((job.id.clone(), measured)));
    bundle.behavior_direction = behavior;
    bundle.registered_marker = marker;
    let limits = thresholds.clone().unwrap_or_default();
    let metrics = bundle
        .measured_report
        .iter()
        .flat_map(|report| &report.metrics)
        .chain(
            bundle
                .behavior_direction
                .iter()
                .flat_map(|report| &report.metrics),
        );
    let (smoke, behavior) = (
        judge(&limits.smoke, metrics.clone()),
        judge(&limits.behavior, metrics),
    );
    (bundle.smoke, bundle.behavior) = (smoke, behavior);
    bundle.thresholds = thresholds;
    if let Some(tokens) = tokens {
        bundle.token_loss = Some(scratch_token_loss::store(
            directory, &tokens, parent, child,
        )?);
    }
    row.check_bundle = Some(bundle);
    write_behavior(&row, directory)?;
    let safe_result = json!({"scratch_id":row.id, "check_bundle":row.check_bundle});
    Ok((row, safe_result))
}

fn bundle(
    row: &Revision,
    failure: Option<String>,
    measured: Option<(String, OfflineReport)>,
) -> Bundle {
    let (measured_job_id, measured_report) = measured.unzip();
    let not_run = if failure.is_some() {
        "integrity check did not pass"
    } else {
        NO_GGUF
    };
    let measured_status = || {
        if measured_report.is_some() {
            Check::Measured
        } else {
            Check::NotRun {
                reason: not_run.into(),
            }
        }
    };
    Bundle {
        schema: SCHEMA.into(),
        id: crate::domain::id(),
        revision_sha256: row.sha256.clone(),
        parent_sha256: row.provenance.parent_sha256.clone(),
        created_at_ms: now(),
        qualification: "not release-qualified".into(),
        integrity: failure.map_or(Check::Passed, |reason| Check::Failed { reason }),
        smoke: measured_status(),
        behavior: measured_status(),
        thresholds: None,
        behavior_direction: None,
        registered_marker: None,
        hgn_stored: None,
        direction_import: row
            .provenance
            .ablation
            .as_ref()
            .and_then(|a| a.direction_import.clone()),
        program_correctness: None,
        program_cases: None,
        offline_report: None,
        measured_report,
        measured_job_id,
        token_loss: None,
        job_refs: Vec::new(),
        acknowledged_at_ms: None,
    }
}

pub(super) fn hgn_bundle(
    row: &Revision,
    id: String,
    report: brewery_worker::hgn_checks::Report,
) -> Bundle {
    let mut bundle = bundle(row, report.audit_failure(), None);
    bundle.smoke = Check::Measured;
    bundle.behavior = Check::NotRun {
        reason: "HGN behavior gates are not part of the stored-file checks".into(),
    };
    bundle.hgn_stored = Some(report);
    bundle.measured_job_id = Some(id);
    bundle
}

pub(super) fn hgn_failed_bundle(row: &Revision, id: String) -> Bundle {
    let mut bundle = bundle(
        row,
        Some("stored HGN checks did not finish with a verified report; see the worker job".into()),
        None,
    );
    bundle.smoke = Check::NotRun {
        reason: "no verified CPU forward scores".into(),
    };
    bundle.behavior = Check::NotRun {
        reason: "HGN behavior gates are not part of the stored-file checks".into(),
    };
    bundle.measured_job_id = Some(id);
    bundle
}

pub(super) fn program_bundle(
    row: &Revision,
    failure: Option<String>,
    correctness: Check,
    cases: usize,
) -> Bundle {
    let mut result = bundle(row, failure, None);
    result.smoke = if cases > 0 || matches!(correctness, Check::Failed { .. }) {
        Check::Measured
    } else {
        Check::NotRun {
            reason: "integrity check did not pass".into(),
        }
    };
    result.behavior = Check::NotRun {
        reason: "language-model behavior checks do not apply to compiled programs".into(),
    };
    result.program_correctness = Some(correctness);
    result.program_cases = Some(cases);
    result
}

fn write_behavior(row: &Revision, directory: &FsPath) -> std::result::Result<(), crate::Error> {
    #[derive(Serialize)]
    struct Behavior<'a> {
        schema_version: u8,
        parent_id: &'a str,
        child_id: &'a str,
        metrics: Vec<&'a Metric>,
    }
    let behavior = Behavior {
        schema_version: 1,
        parent_id: &row.provenance.parent_id,
        child_id: &row.id,
        metrics: row
            .check_bundle
            .iter()
            .flat_map(|bundle| {
                bundle
                    .measured_report
                    .iter()
                    .flat_map(|report| &report.metrics)
                    .chain(
                        bundle
                            .behavior_direction
                            .iter()
                            .flat_map(|report| &report.metrics),
                    )
            })
            .collect(),
    };
    // Metrics have fixed keys and bounded numbers. Keep the projection below the W5 read limit.
    if serde_json::to_vec(&behavior)?.len() >= 256 * 1024 {
        return Err("scratch behavior result exceeds its size limit".into());
    }
    brewery_worker::atomic(&directory.join("behavior.v1.json"), &behavior)?;
    Ok(())
}

pub(super) fn require_publishable(
    row: &Revision,
    new: RevisionState,
    acknowledgement: Option<&str>,
) -> Result<bool> {
    let bundle = row
        .check_bundle
        .as_ref()
        .filter(|b| {
            b.schema == SCHEMA
                && b.revision_sha256 == row.sha256
                && b.parent_sha256 == row.provenance.parent_sha256
                && matches!(b.integrity, Check::Passed)
        })
        .ok_or_else(|| conflict("passing scratch integrity checks are required for this hash"))?;
    if row.is_compiled_program() && !matches!(bundle.program_correctness, Some(Check::Passed)) {
        return Err(conflict(
            "passing program correctness checks are required for this hash",
        ));
    }
    let judged = [&bundle.smoke, &bundle.behavior];
    // The operator acknowledges a failed check again at approval.
    if new == RevisionState::Approved && judged.iter().any(|c| matches!(c, Check::Failed { .. })) {
        if acknowledgement != Some(bundle.id.as_str()) {
            return Err(conflict(
                "a scratch check failed; acknowledge the current check bundle by ID",
            ));
        }
        return Ok(true);
    }
    if judged
        .iter()
        .all(|c| matches!(c, Check::Passed | Check::Measured))
    {
        return Ok(false);
    }
    if new == RevisionState::PublishRequested && acknowledgement == Some(bundle.id.as_str()) {
        return Ok(true);
    } else if new != RevisionState::Approved || bundle.acknowledged_at_ms.is_none() {
        return Err(conflict(
            "acknowledge the current incomplete scratch check bundle by ID",
        ));
    }
    Ok(false)
}

pub(super) fn acknowledge(row: &mut Revision) {
    if let Some(bundle) = row.check_bundle.as_mut() {
        bundle.acknowledged_at_ms = Some(now());
    }
}

pub(super) fn open_pinned(
    path: &FsPath,
    pin: &str,
    limit: u64,
) -> std::result::Result<(File, Header), String> {
    let mut file = open_regular(path).map_err(|_| "cannot open regular SafeTensors artifact")?;
    let bytes = file
        .metadata()
        .map_err(|_| "cannot read artifact size")?
        .len();
    if bytes > limit {
        return Err("SafeTensors artifact exceeds scratch size limit".into());
    }
    if scratch::file_sha256(&mut file).map_err(|_| "cannot hash artifact")? != pin {
        return Err("SafeTensors hash does not match provenance".into());
    }
    let header = Header::read(&mut file, bytes, HEADER_LIMIT).map_err(|e| e.to_string())?;
    Ok((file, header))
}

fn integrity(row: &Revision, parent: &FsPath, child: &FsPath) -> std::result::Result<(), String> {
    let p = &row.provenance;
    if p.revision_id != row.id
        || p.revision_sha256 != row.sha256
        || row.delta.parent_sha256 != p.parent_sha256
        || row.delta.revision_sha256 != row.sha256
    {
        return Err("revision metadata does not match provenance".into());
    }
    let (mut parent, ph) = open_pinned(parent, &p.parent_sha256, scratch::MAX_FILE)?;
    let (mut child, ch) = open_pinned(child, &row.sha256, scratch::MAX_FILE)?;
    if ph.payload_start != ch.payload_start
        || ph.entries.len() != ch.entries.len()
        || ph.entries.iter().any(|(name, a)| {
            ch.entries.get(name).is_none_or(|b| {
                a.dtype != b.dtype || a.shape != b.shape || a.data_offsets != b.data_offsets
            })
        })
        || p.tensors.iter().any(|t| {
            ch.entries
                .get(&t.name)
                .is_none_or(|actual| actual.dtype != t.dtype || actual.shape != t.shape)
        })
    {
        return Err("SafeTensors headers do not match parent and edit provenance".into());
    }
    finite(&mut parent, &ph)?;
    finite(&mut child, &ch)
}

pub(super) fn finite(file: &mut File, header: &Header) -> std::result::Result<(), String> {
    let mut buf = vec![0; 256 * 1024];
    for (name, t) in &header.entries {
        // C64 contains two F32 components. Inspect exponent bits for each float format.
        let (width, mask) = match t.dtype.as_str() {
            "F8_E4M3" => (1, 0x7f),
            "F8_E5M2" => (1, 0x7c),
            "F8_E8M0" => (1, 0xff),
            "F16" => (2, 0x7c00),
            "BF16" => (2, 0x7f80),
            "F32" | "C64" => (4, 0x7f80_0000),
            "F64" => (8, 0x7ff0_0000_0000_0000),
            _ => continue,
        };
        let [start, end] = t.data_offsets;
        file.seek(SeekFrom::Start(header.payload_start + start))
            .map_err(|_| "cannot seek to SafeTensors payload")?;
        let mut left = end - start;
        while left > 0 {
            let size = left.min(buf.len() as u64) as usize;
            file.read_exact(&mut buf[..size])
                .map_err(|_| "cannot read SafeTensors payload")?;
            if buf[..size].chunks_exact(width).any(|bytes| {
                let mut word = [0; 8];
                word[..width].copy_from_slice(bytes);
                u64::from_le_bytes(word) & mask == mask
            }) {
                return Err(format!("non-finite SafeTensors value in tensor {name}"));
            }
            left -= size as u64;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored(smoke: &str, thresholds: Option<Value>) -> Value {
        let mut bundle = json!({
            "schema":SCHEMA, "id":"b", "revision_sha256":"a", "parent_sha256":"a",
            "created_at_ms":1, "qualification":"not release-qualified",
            "integrity":{"status":"passed"}, "smoke":{"status":smoke},
            "behavior":{"status":smoke}, "acknowledged_at_ms":null
        });
        if let Some(thresholds) = thresholds {
            bundle["thresholds"] = thresholds;
        }
        let bundle: Bundle = serde_json::from_value(bundle).unwrap();
        serde_json::to_value(bundle).unwrap()
    }

    #[test]
    fn stored_passed_without_a_threshold_reads_back_as_measured() {
        let old = stored("passed", None);
        assert_eq!(old["smoke"]["status"], "measured");
        assert_eq!(old["behavior"]["status"], "measured");
        assert_eq!(old["integrity"]["status"], "passed");
        let judged = stored(
            "passed",
            Some(json!({"behavior":[{"metric":"perplexity","max":20.0}]})),
        );
        assert_eq!(judged["behavior"]["status"], "passed");
        assert_eq!(judged["smoke"]["status"], "measured");
    }

    #[test]
    fn a_missing_metric_fails_its_limit() {
        let limit: Limit =
            serde_json::from_value(json!({"metric":"perplexity","max":1.0})).unwrap();
        assert!(matches!(
            judge(&[limit], std::iter::empty()),
            Check::Failed { .. }
        ));
    }
}
