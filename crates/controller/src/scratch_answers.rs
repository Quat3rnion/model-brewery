//! Judged answer checks of a scratch revision. The controller keeps counts,
//! pins and digests. Prompts and answers stay in the worker cache.
use super::*;
use crate::{
    domain::{Envelope, Job, Model, State as JobState},
    web::{read_submission, replay},
};
use axum::response::{IntoResponse, Response};
use brewery_worker::{
    judge,
    scratch_eval::registered::{Partition, Request as SetRequest},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// A prepared hosted run waits this long for its approval and must finish
/// inside it.
pub(crate) const APPROVAL_MS: u64 = 24 * 3600 * 1000;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RunState {
    Generating,
    WaitingApproval,
    Judging,
    Succeeded,
    Failed,
    Cancelled,
    Expired,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Run {
    pub(crate) id: String,
    pub(crate) scratch_id: String,
    pub(crate) host: String,
    pub(crate) revision_sha256: String,
    pub(crate) parent_sha256: String,
    pub(crate) set: judge::SetRef,
    pub(crate) cap_tokens: u32,
    /// Server slots of the tested model: the request, then what it got. Absent
    /// while the device chooses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) slots: Option<u32>,
    /// `cpu` or `gpu: name`. A run of an earlier release has none: the CPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) device: Option<String>,
    /// Seconds that the run waited for the GPU queue.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) queued_secs: Option<u64>,
    /// GPU runs of the start revision against itself: see [`judge::Noise`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) noise: Option<judge::Noise>,
    /// Local judge only: the request, then the slots that the judge got.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) judge_slots: Option<u32>,
    pub(crate) judge: judge::JudgeKind,
    pub(crate) state: RunState,
    pub(crate) created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) parent_gguf_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) revision_gguf_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) judge_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) judge_identity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) send_reasoning: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) report: Option<judge::Report>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) judged_answers: Option<usize>,
    /// Answers of a hosted run that got a verdict or stayed unresolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) completed_answers: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
    // Not part of the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) answers_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) expires_at_ms: Option<u64>,
    /// The remote editor that holds an indexed run; absent for the local one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) editor: Option<uuid::Uuid>,
    /// The rotation search that started this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) campaign: Option<String>,
    /// Campaign runs: whether the stock answers came from an earlier run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stock_reused: Option<bool>,
    /// Campaign runs: candidate rows that are runaway and S, V, M or N.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) runaway_overlap: Option<u32>,
}

/// What a rotation search adds to a check: the stock model on the parent side.
pub(super) struct Campaigned {
    pub(super) campaign: String,
    /// The revision that is the stock model of the campaign.
    pub(super) start_id: String,
    pub(super) first_row: usize,
    pub(super) stock: judge::Stock,
    /// Indexed only: the conversions whose GGUF the check reads, the start
    /// revision first.
    pub(super) conversions: Option<(String, String)>,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct CalibrationRecord {
    pub(crate) host: String,
    pub(crate) judge_model: String,
    pub(crate) created_at_ms: u64,
    pub(crate) calibration: judge::Calibration,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Submit {
    sha256: String,
    set: String,
    judge: judge::JudgeKind,
    /// Contrast-only sets: `screen` by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    split: Option<judge::SetSplit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rows_per_side: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cap_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slots: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    judge_slots: Option<u32>,
}

/// The private GGUF of the parent: its own, or that of a byte-identical copy.
fn parent_gguf(
    store: &Store,
    row: &Revision,
    child: &(crate::domain::Model, String),
) -> Result<(crate::domain::Model, String)> {
    let p = &row.provenance;
    if row.sha256 == p.parent_sha256 {
        return Ok(child.clone());
    }
    let usable = |parent: &Revision| {
        parent.state != RevisionState::Discarded
            && parent.gguf.is_some()
            && parent.sha256 == p.parent_sha256
    };
    let parent = match store.scratch(&p.parent_id).map_err(ApiError::storage)? {
        Some(parent) if usable(&parent) => Some(parent),
        _ => store
            .scratches()
            .map_err(ApiError::storage)?
            .into_iter()
            .find(|copy| {
                usable(copy)
                    && copy.provenance.method == "copy"
                    && copy.provenance.parent_id == p.parent_id
                    && copy.provenance.worker == p.worker
            }),
    };
    let parent = parent.ok_or_else(|| {
        conflict(
            "convert the parent to private GGUF first; for a Library source, make a copy and convert it",
        )
    })?;
    jobs::trace_input(store, &parent.id)
}

fn options(run: &Run) -> Value {
    json!(judge::Options {
        set: run.set.clone(),
        cap_tokens: run.cap_tokens,
        slots: run.slots,
        judge: run.judge,
        judge_slots: run.judge_slots,
        stock: None,
    })
}

type Gguf = (Model, String);

/// What a check reads: the two private GGUF files, parent then revision.
struct Target {
    parent: Gguf,
    child: Gguf,
    /// Set for an indexed revision: the remote editor that holds its files.
    editor: Option<uuid::Uuid>,
}

/// The newest private GGUF that the editor converted from exactly this
/// indexed revision and verified, with its preset.
pub(super) fn indexed_gguf(
    store: &Store,
    revision: &Revision,
    editor: uuid::Uuid,
    preset: Option<&str>,
    only: Option<&str>,
) -> Result<Option<(Gguf, String, String)>> {
    let (source, _) = indexed::gguf_source(store, &revision.id, &revision.sha256)?;
    for conversion in store.conversions().map_err(ApiError::storage)?.iter().rev() {
        if only.is_some_and(|id| conversion.id != id)
            || conversion.indexed_editor != Some(editor)
            || conversion.input_ids.first() != Some(&revision.id)
        {
            continue;
        }
        let (Some(convert), Some(verify)) = (
            conversion.job_ids.get("convert"),
            conversion.job_ids.get("verify"),
        ) else {
            continue;
        };
        if store
            .checked_gguf_output_id(verify)
            .map_err(ApiError::storage)?
            .is_none()
        {
            continue;
        }
        let Some(job) = store.job(convert).map_err(ApiError::storage)? else {
            continue;
        };
        let envelope = store.envelope(convert).map_err(ApiError::storage)?;
        let used = job.options.get("preset").and_then(Value::as_str);
        if job.host != source.host
            || !envelope
                .scratch_pins
                .values()
                .any(|p| p == &revision.sha256)
            || preset.is_some_and(|wanted| used != Some(wanted))
        {
            continue;
        }
        let result = store
            .job_result(convert)
            .map_err(ApiError::storage)?
            .unwrap_or_default();
        let artifact = &result["artifact"];
        let (Some(path), Some(sha), Some(used)) = (
            artifact["path"].as_str(),
            artifact["sha256"]
                .as_str()
                .filter(|s| brewery_worker::is_digest(s)),
            used,
        ) else {
            continue;
        };
        let mut model = source.clone();
        model.kind = "gguf".into();
        model.path = path.into();
        model.sha256 = Some(sha.into());
        model.bytes = artifact["bytes"].as_u64();
        return Ok(Some((
            (model, sha.into()),
            used.into(),
            conversion.id.clone(),
        )));
    }
    Ok(None)
}

fn indexed_target(app: &App, store: &Store, row: &Revision) -> Result<Target> {
    let evidence = row.provenance.indexed_hf.as_ref();
    let editor = evidence.and_then(|e| e.editor).ok_or_else(|| {
        conflict("judged answer checks are not supported for a local Heretic indexed revision")
    })?;
    let ready = app
        .effective_hosts()
        .map_err(ApiError::storage)?
        .iter()
        .any(|host| {
            host.id == row.provenance.worker
                && host.remote_editor == Some(editor)
                && !host.scheduling_paused
                && host
                    .capabilities
                    .get(crate::gguf::INDEXED_SCRATCH_CAPABILITY)
                    == Some(&true)
        });
    if !ready {
        return Err(conflict(
            "enable the remote editor of this revision with indexed scratch GGUF (BREWERY_INDEXED_SCRATCH_GGUF_EDITORS)",
        ));
    }
    let (child, preset, _) = indexed_gguf(store, row, editor, None, None)?.ok_or_else(|| {
        conflict(&format!(
            "convert this revision to private GGUF first: create_conversion with format gguf, input_ids [{}] and options.scratch_sha256 {}",
            row.id, row.sha256
        ))
    })?;
    let p = &row.provenance;
    if row.sha256 == p.parent_sha256 {
        return Ok(Target {
            parent: child.clone(),
            child,
            editor: Some(editor),
        });
    }
    // The parent revision, or a byte-identical copy of the Library root.
    let candidates = store.scratches().map_err(ApiError::storage)?;
    let same = candidates.iter().filter(|other| {
        other.state != RevisionState::Discarded
            && other.sha256 == p.parent_sha256
            && other.provenance.worker == p.worker
            && (other.id == p.parent_id
                || other.provenance.method == "copy" && other.provenance.parent_id == p.parent_id)
    });
    for other in same {
        if let Some((parent, ..)) = indexed_gguf(store, other, editor, Some(&preset), None)? {
            return Ok(Target {
                parent,
                child,
                editor: Some(editor),
            });
        }
    }
    Err(conflict(&format!(
        "convert the parent to private GGUF first, with preset {preset}: run create_conversion on the parent revision, or for a Library parent make a copy with create_scratch and convert the copy"
    )))
}

/// The two GGUF files of a campaign check: the start revision, then the
/// candidate, each from the conversion that the campaign pinned.
fn campaign_target(
    app: &App,
    store: &Store,
    row: &Revision,
    campaign: &Campaigned,
) -> Result<Target> {
    let start = visible(store, &campaign.start_id)?;
    if !row.is_indexed_hf() {
        return Ok(Target {
            parent: jobs::trace_input(store, &start.id)?,
            child: jobs::trace_input(store, &row.id)?,
            editor: None,
        });
    }
    let editor = row.provenance.indexed_hf.as_ref().and_then(|e| e.editor);
    let ready = app
        .effective_hosts()
        .map_err(ApiError::storage)?
        .iter()
        .any(|host| {
            host.id == row.provenance.worker
                && host.remote_editor == editor
                && !host.scheduling_paused
        });
    let editor = editor
        .filter(|_| ready)
        .ok_or_else(|| conflict("enable the remote editor of this revision"))?;
    let (parent_conversion, child_conversion) = campaign
        .conversions
        .as_ref()
        .ok_or_else(|| conflict("the search has no conversion for this check"))?;
    let gguf = |row: &Revision, conversion: &str| {
        indexed_gguf(store, row, editor, None, Some(conversion))?
            .map(|found| found.0)
            .ok_or_else(|| conflict("a private GGUF conversion of the search is gone"))
    };
    Ok(Target {
        parent: gguf(&start, parent_conversion)?,
        child: gguf(row, child_conversion)?,
        editor: Some(editor),
    })
}

/// The prompts of a request. A marker set gives its tune partition, never
/// `final_gate`. A contrast-only set has no final gate and gives one split.
fn chosen_set(store: &Store, request: &Submit) -> Result<judge::SetRef> {
    let record = store
        .evaluation_set(&request.set)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("evaluation set"))?;
    let (sha256, size_per_side, split, pairs) = match record.contrast() {
        Some((sha256, pairs)) => {
            let split = request.split.unwrap_or(judge::SetSplit::Screen);
            let size = match split {
                judge::SetSplit::Screen => pairs.held_out,
                judge::SetSplit::Fit => pairs.train,
            };
            (sha256, size, Some(split), Some(pairs))
        }
        None => {
            if request.split.is_some() {
                return Err(ApiError::bad("split applies to contrast-only sets"));
            }
            let set = record
                .resolve(&SetRequest {
                    name: request.set.clone(),
                    partition: Partition::Tune,
                })
                .ok_or_else(|| ApiError::storage("unknown evaluation set form"))?;
            (set.sha256, set.size_per_side, None, None)
        }
    };
    let rows_per_side = request.rows_per_side.unwrap_or(size_per_side);
    if !(1..=size_per_side).contains(&rows_per_side) {
        return Err(ApiError::bad(format!(
            "rows_per_side is 1 to {size_per_side} for this set"
        )));
    }
    Ok(judge::SetRef {
        name: request.set.clone(),
        sha256,
        size_per_side,
        rows_per_side,
        first_row: 0,
        split,
        pairs,
    })
}

pub(super) async fn submit(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<Submit>,
) -> Result<Response> {
    let request = read(payload)?;
    launch(&app, &id, request, None, &headers)
}

pub(super) fn launch(
    app: &Arc<App>,
    id: &str,
    request: Submit,
    campaign: Option<&Campaigned>,
    headers: &HeaderMap,
) -> Result<Response> {
    let (_, key) = read_submission(headers, "judge-answers", Ok(Json((id, &request))))?;
    let store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(response) = replay(&store, key.as_ref())? {
        return Ok(response);
    }
    let row = visible(&store, id)?;
    if row.is_hgn() || row.is_compiled_program() {
        return Err(conflict(
            "judged answer checks are not supported for native HGN or compiled programs",
        ));
    }
    if row.state != RevisionState::Scratch || row.sha256 != request.sha256 {
        return Err(conflict(
            "judge the current hash of an unrequested scratch revision",
        ));
    }
    if store
        .scratch_has_jobs(id, Some(judge::JOB))
        .map_err(ApiError::storage)?
    {
        return Err(conflict(
            "an answer check is already running for this revision",
        ));
    }
    if !row.is_indexed_hf() {
        admit(app, &row.provenance.worker)?;
    }
    let mut set = chosen_set(&store, &request)?;
    set.first_row = campaign.map_or(0, |c| c.first_row);
    if request.judge == judge::JudgeKind::Hosted {
        crate::agent::JudgeProvider::load(app, &store)?;
    }
    let Target {
        parent,
        child,
        editor,
    } = match campaign {
        // The parent side of a campaign is its start revision.
        Some(campaign) => campaign_target(app, &store, &row, campaign)?,
        None if row.is_indexed_hf() => indexed_target(app, &store, &row)?,
        None => {
            let child = jobs::trace_input(&store, &row.id)?;
            Target {
                parent: parent_gguf(&store, &row, &child)?,
                child,
                editor: None,
            }
        }
    };
    let mut run = Run {
        id: String::new(),
        scratch_id: row.id.clone(),
        host: row.provenance.worker.clone(),
        revision_sha256: row.sha256.clone(),
        // A campaign compares with its start revision, not with the parent.
        parent_sha256: match campaign {
            Some(campaign) => visible(&store, &campaign.start_id)?.sha256,
            None => row.provenance.parent_sha256.clone(),
        },
        set,
        cap_tokens: request.cap_tokens.unwrap_or(judge::DEFAULT_CAP),
        slots: request.slots,
        device: None,
        noise: None,
        queued_secs: None,
        judge: request.judge,
        judge_slots: request.judge_slots,
        state: RunState::Generating,
        created_at_ms: now(),
        parent_gguf_sha256: None,
        revision_gguf_sha256: None,
        judge_model: None,
        judge_identity: None,
        send_reasoning: None,
        report: None,
        judged_answers: None,
        completed_answers: None,
        error: None,
        answers_sha256: None,
        expires_at_ms: None,
        editor,
        campaign: campaign.map(|c| c.campaign.clone()),
        stock_reused: None,
        runaway_overlap: None,
    };
    let mut options = options(&run);
    if let Some(campaign) = campaign {
        options["stock"] = json!(campaign.stock);
    }
    judge::Options::parse(&options)
        .map_err(|_| {
            ApiError::bad(
                "cap_tokens is 16 to 8192, slots is 1 to 16, and judge_slots is 1 to 8 for a local judge only",
            )
        })?;
    // The child stays last: its ID names the revision of the job.
    let pins = BTreeMap::from([
        (parent.0.path.clone(), parent.1.clone()),
        (child.0.path.clone(), child.1.clone()),
    ]);
    let (mut job, mut envelope) = jobs::private_job(judge::JOB, vec![parent.0, child.0], options);
    envelope.scratch_pins = pins;
    let job = match editor {
        None => jobs::prepare_enqueue(app, job, &envelope)?,
        Some(editor) => {
            job.scratch_job = true;
            job.remote_editor = Some(editor);
            let hosts = app.effective_hosts().map_err(ApiError::storage)?;
            if crate::domain::candidates(&job, &envelope, &hosts).is_empty() {
                return Err(conflict("the remote editor cannot take this job now"));
            }
            job
        }
    };
    run.id = job.id.clone();
    let tx = store.submission_transaction().map_err(ApiError::storage)?;
    Store::enqueue(&tx, &job, &envelope, key.as_ref()).map_err(ApiError::storage)?;
    store.put_answer_run(&run).map_err(ApiError::storage)?;
    tx.commit().map_err(ApiError::storage)?;
    Ok((StatusCode::ACCEPTED, Json(job)).into_response())
}

/// Accept the result of the generation job: pins and counts, no text.
pub(super) fn finish(
    store: &Store,
    job: &Job,
    result: &Value,
) -> std::result::Result<Option<(Revision, Value)>, crate::Error> {
    let envelope: Envelope = store.envelope(&job.id)?;
    let mut run = store
        .answer_run(&job.id)?
        .ok_or("answer run is not recorded")?;
    let row = store
        .scratch(&run.scratch_id)?
        .filter(|r| r.state != RevisionState::Discarded && r.sha256 == run.revision_sha256)
        .ok_or("private revision is no longer available")?;
    let outcome: judge::Outcome =
        serde_json::from_value(result.clone()).map_err(|_| "invalid answer check result")?;
    let pin = |i: usize| {
        envelope
            .inputs
            .get(i)
            .and_then(|input| envelope.scratch_pins.get(&input.path))
    };
    let n = run.set.rows_per_side;
    if outcome.kind != judge::JOB
        || pin(0) != Some(&outcome.parent_gguf_sha256)
        || pin(1) != Some(&outcome.revision_gguf_sha256)
        || outcome.set_sha256 != run.set.sha256
        || outcome.cap_tokens != run.cap_tokens
        || !(1..=run.slots.unwrap_or(judge::MAX_SLOTS)).contains(&outcome.slots)
        || outcome
            .judge_slots
            .is_some_and(|n| run.judge_slots.is_some_and(|wanted| n > wanted))
        || outcome.rows != 4 * n
        || outcome.judge_rows > outcome.rows
        || !brewery_worker::is_digest(&outcome.answers_sha256)
    {
        return Err("answer check result does not match the job".into());
    }
    run.parent_gguf_sha256 = Some(outcome.parent_gguf_sha256.clone());
    run.revision_gguf_sha256 = Some(outcome.revision_gguf_sha256.clone());
    run.answers_sha256 = Some(outcome.answers_sha256.clone());
    // Fewer than requested when memory was short.
    run.slots = Some(outcome.slots);
    run.device = Some(outcome.device.clone());
    run.noise = outcome.noise;
    run.queued_secs = (outcome.queued_secs > 0).then_some(outcome.queued_secs);
    run.judge_slots = outcome.judge_slots;
    run.judged_answers = Some(outcome.judge_rows);
    run.stock_reused = run.campaign.as_ref().map(|_| outcome.stock_reused);
    run.runaway_overlap = run.campaign.as_ref().map(|_| outcome.runaway_overlap);
    let mut safe = json!({"scratch_id":run.scratch_id, "answer_run_id":run.id});
    if !outcome.cpu_memory.is_empty() {
        safe["cpu_memory"] = json!(outcome.cpu_memory);
    }
    match run.judge {
        judge::JudgeKind::Local => {
            let sha = outcome
                .judge_sha256
                .filter(|s| brewery_worker::is_digest(s))
                .ok_or("answer check result names no judge")?;
            let identity = judge::local_identity(&sha, &outcome.runtime_revision);
            if !outcome
                .judge_slots
                .is_some_and(|n| (1..=judge::MAX_JUDGE_SLOTS).contains(&n))
            {
                return Err("answer check result names no judge slots".into());
            }
            let mut report = outcome.report.ok_or("answer check result has no report")?;
            report.device = Some(outcome.device.clone());
            report.verify(&identity, &run.set.reported())?;
            if !report.separated {
                return Err("a local judge gets the reasoning".into());
            }
            run.judge_model = Some(format!("gguf:{sha}"));
            let calibration = calibration(store, &identity, true)?;
            safe["judge_calibrated"] = json!(calibration.refusal.calibrated);
            safe["judge_calibration_summary"] = json!(calibration.summary());
            safe["report"] = json!(report);
            run.judge_identity = Some(identity);
            run.send_reasoning = Some(true);
            run.report = Some(report);
            run.state = RunState::Succeeded;
        }
        judge::JudgeKind::Hosted => {
            if outcome.report.is_some() || outcome.judge_sha256.is_some() {
                return Err("a hosted answer check must not judge in the job".into());
            }
            run.expires_at_ms = Some(now() + APPROVAL_MS);
            run.state = RunState::WaitingApproval;
            safe["waiting_for_approval"] = json!(true);
        }
    }
    store.put_answer_run(&run)?;
    Ok(Some((row, safe)))
}

/// The stored calibration of a judge. Without one, or with a record that has
/// no figures for each class, an empty calibration: nothing is calibrated.
pub(super) fn calibration(
    store: &Store,
    identity: &str,
    separated: bool,
) -> std::result::Result<judge::Calibration, crate::Error> {
    Ok(store
        .calibration(identity)?
        .map(|record| record.calibration)
        .filter(|c| c.labelled > 0 && !c.classes.is_empty())
        .unwrap_or_else(|| judge::calibrate(identity, separated, &[])))
}

/// The revision that the run read is still there and unchanged.
pub(super) fn revision_current(store: &Store, run: &Run) -> Result<bool> {
    Ok(store
        .scratch(&run.scratch_id)
        .map_err(ApiError::storage)?
        .is_some_and(|row| {
            row.state != RevisionState::Discarded && row.sha256 == run.revision_sha256
        }))
}

/// The state that the records do not hold: the job, the revision, the clock
/// and the relay.
pub(super) fn current(app: &App, store: &Store, mut run: Run) -> Result<Run> {
    let lost = match run.state {
        RunState::Generating => {
            match store.job(&run.id).map_err(ApiError::storage)? {
                Some(job) if job.state == JobState::Failed => {
                    run.state = RunState::Failed;
                    run.error = job.error;
                }
                Some(job) if job.state == JobState::Cancelled => run.state = RunState::Cancelled,
                _ => {}
            }
            false
        }
        RunState::WaitingApproval => {
            if !revision_current(store, &run)? {
                run.state = RunState::Cancelled;
                run.error = Some("the revision was discarded or changed".into());
            } else if run.expires_at_ms.is_none_or(|at| at <= now()) {
                run.state = RunState::Expired;
            }
            false
        }
        RunState::Judging => !app
            .answer_relays
            .lock()
            .map_err(ApiError::storage)?
            .contains_key(&run.id),
        _ => false,
    };
    if lost {
        run.state = RunState::Failed;
        run.error =
            Some("the controller stopped during the judge calls; run the check again".into());
    }
    Ok(run)
}

/// The API form of one run.
pub(super) fn view(app: &App, store: &Store, run: Run) -> Result<Value> {
    let run = current(app, store, run)?;
    let calibration = match &run.judge_identity {
        Some(identity) => Some(
            calibration(store, identity, run.send_reasoning != Some(false))
                .map_err(ApiError::storage)?,
        ),
        None => None,
    };
    let approval = hosted::preview(app, store, &run);
    let mut value = serde_json::to_value(&run).map_err(ApiError::storage)?;
    let map = value.as_object_mut().expect("a run is an object");
    map.remove("answers_sha256");
    map.remove("expires_at_ms");
    map.remove("editor");
    // The pair counts are for the worker.
    if let Some(set) = map.get_mut("set").and_then(Value::as_object_mut) {
        set.remove("pairs");
    }
    let calibrated = calibration.as_ref().is_some_and(|c| c.refusal.calibrated);
    map.insert("calibrated".into(), json!(calibrated));
    if let Some(calibration) = calibration {
        map.insert("calibration_summary".into(), json!(calibration.summary()));
        map.insert("calibration".into(), json!(calibration));
    }
    if let Some(approval) = approval {
        map.insert("approval".into(), approval);
    }
    Ok(value)
}

pub(super) async fn list(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Json<Vec<Value>>> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    record(&store, &id)?;
    store
        .answer_runs(&id)
        .map_err(ApiError::storage)?
        .into_iter()
        .map(|run| view(&app, &store, run))
        .collect::<Result<Vec<_>>>()
        .map(Json)
}

#[path = "scratch_answers_hosted.rs"]
pub(super) mod hosted;
