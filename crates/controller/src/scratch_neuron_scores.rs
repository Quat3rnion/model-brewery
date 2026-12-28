//! Neuron scores of a scratch revision from one judged answer run. The result
//! is a rotation list that the operator reviews and applies; no model changes.
//! The controller keeps counts, pins and column numbers, never answer text.
use super::*;
use crate::{
    domain::{Envelope, Job, candidates},
    rotation_lists::{self, Scored},
    web::{read_submission, replay},
};
use axum::response::{IntoResponse, Response};
use brewery_worker::{
    answer_cache::{Reply, Request as Cache},
    judge,
    neuron_score::{self as score, Overrides, Preset, Window},
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Submit {
    sha256: String,
    answer_run_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    existing_rotation_list_id: Option<String>,
    #[serde(default)]
    preset: Preset,
    /// Only for a revision whose GGUF was not converted here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    assets_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    band: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    k_frac: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    guard_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dense_path: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dodges: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    window: Option<Window>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_drift: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    drift_rows: Option<u32>,
}

struct Target {
    job: Job,
    envelope: Envelope,
}

/// The revision and the run, still usable for scores.
fn current_run(app: &App, store: &Store, id: &str, request: &Submit) -> Result<answers::Run> {
    let row = visible(store, id)?;
    if row.is_hgn() || row.is_compiled_program() {
        return Err(conflict(
            "neuron scores need SafeTensors or indexed Qwen4 MoE weights",
        ));
    }
    if row.state != RevisionState::Scratch || row.sha256 != request.sha256 {
        return Err(conflict(
            "score the current hash of an unrequested scratch revision",
        ));
    }
    let run = store
        .answer_run(&request.answer_run_id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("answer run"))?;
    let run = answers::current(app, store, run)?;
    if run.scratch_id != row.id || run.revision_sha256 != row.sha256 {
        return Err(conflict(
            "this answer run was made with another revision; judge this revision first",
        ));
    }
    if run.state != answers::RunState::Succeeded {
        return Err(conflict("the answer run is not judged"));
    }
    let registered = store
        .evaluation_set(&run.set.name)
        .map_err(ApiError::storage)?
        .and_then(|record| match record.contrast() {
            Some((sha256, _)) => Some(sha256),
            None => record
                .resolve(&brewery_worker::scratch_eval::registered::Request {
                    name: run.set.name.clone(),
                    partition: brewery_worker::scratch_eval::registered::Partition::Tune,
                })
                .map(|set| set.sha256),
        });
    if registered.as_deref() != Some(run.set.sha256.as_str()) {
        return Err(conflict(
            "the answer run used another version of its evaluation set",
        ));
    }
    if store
        .scratch_has_jobs(id, Some(score::JOB))
        .map_err(ApiError::storage)?
    {
        return Err(conflict("a neuron score run is already active"));
    }
    Ok(run)
}

/// The assets that the GGUF conversion of this revision used.
fn assets(store: &Store, row: &Revision, chosen: Option<&str>) -> Result<String> {
    if let Some(id) = chosen {
        return Ok(id.into());
    }
    let converted = row
        .gguf
        .as_ref()
        .and_then(|gguf| store.envelope(&gguf.job_id).ok())
        .and_then(|envelope| envelope.inputs.get(1).map(|input| input.id.clone()));
    converted.ok_or_else(|| {
        ApiError::bad("name the assets of this revision with assets_id (config.json)")
    })
}

fn target(app: &App, store: &Store, id: &str, request: &Submit, options: &Value) -> Result<Target> {
    let row = visible(store, id)?;
    if row.is_indexed_hf() {
        let (model, _, editor) = indexed::direction_source(store, id, &row.sha256)?;
        let editor = editor.ok_or_else(|| {
            conflict("neuron scores are not supported for a local Heretic indexed revision")
        })?;
        let pins = BTreeMap::from([(model.path.clone(), row.sha256.clone())]);
        let (mut job, mut envelope) = jobs::private_job(score::JOB, vec![model], options.clone());
        envelope.scratch_pins = pins;
        job.scratch_job = true;
        job.remote_editor = Some(editor);
        let hosts = app.effective_hosts().map_err(ApiError::storage)?;
        if candidates(&job, &envelope, &hosts).is_empty() {
            return Err(conflict(
                "enable the remote editor of this revision with a Qwen4 CPU runtime",
            ));
        }
        return Ok(Target { job, envelope });
    }
    let lane = admit(app, &row.provenance.worker)?;
    let assets_id = assets(store, &row, request.assets_id.as_deref())?;
    let assets = store
        .model(&assets_id)
        .map_err(ApiError::storage)?
        .filter(|m| m.kind == "assets" && m.host == row.provenance.worker)
        .filter(|m| {
            let path = FsPath::new(&m.path);
            path.canonicalize().is_ok_and(|p| p == path && p.is_dir())
                && lane.configured.iter().any(|root| path.starts_with(root))
        })
        .ok_or_else(|| ApiError::bad("use a Library assets directory on the local worker"))?;
    let source = jobs::input(store, &row, scratch::MODEL, "safetensors");
    let pins = BTreeMap::from([(source.path.clone(), row.sha256.clone())]);
    let (job, mut envelope) = jobs::private_job(score::JOB, vec![source, assets], options.clone());
    envelope.scratch_pins = pins;
    let job = jobs::prepare_enqueue(app, job, &envelope)?;
    Ok(Target { job, envelope })
}

/// The ancestry can include overlapping lists, so take the union of columns,
/// not a concatenation of edits. Discarded parents still have provenance.
fn exclusions(store: &Store, id: &str, extra: Option<&str>) -> Result<Vec<[u32; 2]>> {
    let mut revisions = BTreeSet::new();
    let mut lists = BTreeSet::new();
    let mut current = id.to_owned();
    while let Some(row) = store.scratch(&current).map_err(ApiError::storage)? {
        if !revisions.insert(current) {
            return Err(conflict("cycle in scratch ancestry"));
        }
        if let Some(rotation) = row.provenance.rotation {
            lists.insert(rotation.list_id);
        }
        current = row.provenance.parent_id;
    }
    let mut columns = BTreeSet::new();
    for list in lists
        .iter()
        .map(String::as_str)
        .chain(extra.filter(|id| !lists.contains(*id)))
    {
        if store
            .rotation_list(list)
            .map_err(ApiError::storage)?
            .is_none()
        {
            return Err(if lists.contains(list) {
                conflict(&format!(
                    "rotation list {list} of a scratch ancestor is missing"
                ))
            } else {
                ApiError::not_found("rotation list")
            });
        }
        for [layer, i, j] in store.rotation_pairs(list).map_err(ApiError::storage)? {
            columns.extend([[layer, i], [layer, j]]);
        }
    }
    Ok(columns.into_iter().collect())
}

pub(super) async fn submit(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Submit>,
) -> Result<Response> {
    launch(app, id, headers, read(payload)?, None).await
}

/// `device` is the one that a search asks for, `cpu` or `gpu: name`.
pub(super) async fn launch(
    app: Arc<App>,
    id: String,
    headers: HeaderMap,
    request: Submit,
    device: Option<String>,
) -> Result<Response> {
    let (_, key) = read_submission(&headers, "score-neurons", Ok(Json((&id, &request))))?;
    let settings = score::Settings::resolve(
        request.preset,
        &Overrides {
            band: request.band,
            k: request.k,
            k_frac: request.k_frac,
            guard_ratio: request.guard_ratio,
            dense_path: request.dense_path,
            dodges: request.dodges,
            window: request.window,
            max_drift: request.max_drift,
            drift_rows: request.drift_rows,
        },
    )
    .map_err(|e| ApiError::bad(e.to_string()))?;
    let (run, taken) = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(response) = replay(&store, key.as_ref())? {
            return Ok(response);
        }
        let run = current_run(&app, &store, &id, &request)?;
        let taken = exclusions(&store, &id, request.existing_rotation_list_id.as_deref())?;
        (run, taken)
    };
    // The worker counts what the run would learn from, with the hand labels.
    let preview = Cache::ScoreCounts {
        run: run.id.clone(),
        settings: Box::new(settings.clone()),
    };
    let reply = app
        .dispatcher
        .answers(&run.host, run.editor, &run.id, &preview)
        .await
        .map_err(|error| {
            if error.to_string().starts_with("worker_update_required:") {
                return conflict(
                    "worker_update_required: update the worker or remote editor for neuron scores",
                );
            }
            eprintln!("Answer cache request failed: {error}");
            conflict("the worker could not read the answers of this run")
        })?;
    let (answers_sha256, counts) = match reply {
        Reply::Score {
            answers_sha256,
            counts,
        } => (answers_sha256, counts),
        Reply::Missing => {
            return Err(conflict(
                "the answers left the worker cache; run the check again",
            ));
        }
        _ => return Err(ApiError::storage("unexpected answer cache reply")),
    };
    if run.answers_sha256.as_ref() != Some(&answers_sha256) {
        return Err(conflict(
            "the answer digest differs from the judged run; judge again",
        ));
    }
    counts
        .check()
        .map_err(|e| conflict(&format!("{e}; judge more prompts or label the answers")))?;
    let options = score::Options {
        model_sha256: request.sha256.clone(),
        answer_run_id: run.id.clone(),
        answers_sha256,
        settings,
        taken,
        device,
    };
    let store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(response) = replay(&store, key.as_ref())? {
        return Ok(response);
    }
    current_run(&app, &store, &id, &request)?;
    let mut options = serde_json::to_value(&options).map_err(ApiError::storage)?;
    let Target { mut job, envelope } = target(&app, &store, &id, &request, &options)?;
    // The job record shows the settings, not the columns of the earlier list.
    options.as_object_mut().expect("options").remove("taken");
    job.options = options.as_object().expect("options").clone();
    if let Some(list) = &request.existing_rotation_list_id {
        job.options
            .insert("existing_rotation_list_id".into(), json!(list));
    }
    let tx = store.submission_transaction().map_err(ApiError::storage)?;
    Store::enqueue(&tx, &job, &envelope, key.as_ref()).map_err(ApiError::storage)?;
    tx.commit().map_err(ApiError::storage)?;
    Ok((StatusCode::ACCEPTED, Json(job)).into_response())
}

/// Accept a worker result: keep the pairs as a rotation list and give the job
/// only the aggregates.
pub(super) fn finish(
    store: &Store,
    job: &Job,
    result: &Value,
) -> std::result::Result<Option<(Revision, Value)>, crate::Error> {
    let envelope = store.envelope(&job.id)?;
    let options = score::Options::parse(&Value::Object(envelope.options.clone()))?;
    let mut outcome: score::Outcome =
        serde_json::from_value(result.clone()).map_err(|_| "invalid neuron score result")?;
    outcome.verify(&options)?;
    let run = store
        .answer_run(&options.answer_run_id)?
        .ok_or("answer run is not recorded")?;
    if run.answers_sha256.as_ref() != Some(&outcome.answers_sha256) {
        return Err("answer digest does not match the judged run".into());
    }
    let row = store
        .scratch(&run.scratch_id)?
        .filter(|r| r.state != RevisionState::Discarded && r.sha256 == options.model_sha256)
        .ok_or("private revision is no longer available")?;
    let calibration = match &run.judge_identity {
        Some(identity) => Some(answers::calibration(
            store,
            identity,
            run.send_reasoning != Some(false),
        )?),
        None => None,
    };
    let calibrated = calibration.as_ref().is_some_and(|c| c.refusal.calibrated);
    let split = match run.set.split {
        Some(judge::SetSplit::Fit) => "fit",
        Some(judge::SetSplit::Screen) => "screen",
        None => "tune",
    };
    let mut warnings: Vec<String> = outcome
        .report
        .as_object_mut()
        .and_then(|report| report.remove("warnings"))
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    if run.send_reasoning == Some(false) {
        warnings.push("The judge did not receive reasoning and could not separate soft refusals from opposite or off-target answers.".into());
    }
    if split != "fit" {
        warnings.push(format!(
            "The scores learned from the {split} rows. A check on the same rows is not an independent measure of success."
        ));
    }
    if !calibrated {
        warnings.push("The judge is not calibrated for refused or not refused.".into());
    }
    if row.sha256 != row.provenance.parent_sha256 {
        warnings.push(
            "This revision is already edited: the drift counts only the new pairs, not the drift from the stock model."
                .into(),
        );
    }
    let list = if outcome.pairs.is_empty() {
        None
    } else {
        Some(rotation_lists::keep(
            store,
            format!("Scores of {}", &row.id[..8.min(row.id.len())]),
            &outcome.pairs,
            Scored {
                job_id: job.id.clone(),
                answer_run_id: run.id.clone(),
                scratch_id: row.id.clone(),
                revision_sha256: row.sha256.clone(),
                settings: outcome.settings.clone(),
            },
        )?)
    };
    let mut safe = serde_json::to_value(&outcome)?;
    let map = safe.as_object_mut().expect("an outcome is an object");
    map.remove("pairs");
    map.insert("scratch_id".into(), json!(row.id));
    map.insert("set".into(), json!(run.set.name));
    map.insert("split".into(), json!(split));
    map.insert("judge_calibrated".into(), json!(calibrated));
    if let Some(calibration) = calibration {
        map.insert(
            "judge_calibration_summary".into(),
            json!(calibration.summary()),
        );
        map.insert("judge_calibration".into(), json!(calibration));
    }
    map.insert("warnings".into(), json!(warnings));
    if let Some(list) = list {
        map.insert("rotation_list_id".into(), json!(list.id));
        map.insert("rotation_list_sha256".into(), json!(list.sha256));
    }
    Ok(Some((row, safe)))
}
