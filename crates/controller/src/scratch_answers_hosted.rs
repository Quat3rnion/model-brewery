//! The hosted judge. A run waits for one operator approval that names exactly
//! the pins, the answers, the provider and the time limit. Before it, no
//! request leaves this machine. The relay reads each answer from the worker,
//! holds it only in memory and keeps counts.
use super::*;
use crate::agent::{CallError, JudgeProvider};
use brewery_worker::answer_cache::{Reply, Request as Cache};
use sha2::{Digest, Sha256};
use tokio::sync::watch;

/// Transient faults that one answer can have before the run fails.
const RETRIES: usize = 2;
/// The most requests for one answer: the replies and the retries.
pub(crate) const CALLS_PER_ANSWER: usize = judge::MAX_CORRECTIONS + 1 + RETRIES;

fn digest(run: &Run, provider: &JudgeProvider) -> String {
    let (kind, url, model) = provider.describe();
    let value = json!([
        run.id,
        run.parent_gguf_sha256,
        run.revision_gguf_sha256,
        run.set.sha256,
        run.answers_sha256,
        kind,
        url,
        model,
        provider.max_tokens(),
        run.expires_at_ms
    ]);
    format!("{:x}", Sha256::digest(value.to_string().as_bytes()))
}

/// What the operator approves. Absent without a usable provider.
pub(super) fn preview(app: &App, store: &Store, run: &Run) -> Option<Value> {
    if run.state != RunState::WaitingApproval {
        return None;
    }
    let provider = JudgeProvider::load(app, store).ok()?;
    let (kind, base_url, model) = provider.describe();
    let answers = run.judged_answers? as u64;
    let calls = answers * CALLS_PER_ANSWER as u64;
    Some(json!({
        "digest": digest(run, &provider),
        "expires_at_ms": run.expires_at_ms?,
        "provider": {"kind":kind, "base_url":base_url, "model":model},
        "answers": answers,
        "max_calls": calls,
        "max_tokens_per_call": provider.max_tokens(),
        "max_output_tokens": calls * provider.max_tokens(),
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Approve {
    approval: String,
    #[serde(default)]
    send_reasoning: bool,
}

pub(crate) async fn approve(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    Path(id): Path<String>,
    payload: Payload<Approve>,
) -> Result<(StatusCode, Json<Value>)> {
    let request = read(payload)?;
    let store = app.store.lock().map_err(ApiError::storage)?;
    let run = store
        .answer_run(&id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("answer run"))?;
    let mut run = current(&app, &store, run)?;
    if run.judge != judge::JudgeKind::Hosted || run.state != RunState::WaitingApproval {
        return Err(conflict("this run does not wait for an approval"));
    }
    let provider = JudgeProvider::load(&app, &store)?;
    if request.approval != digest(&run, &provider) {
        return Err(conflict(
            "the run or the provider changed; read the run again before you approve",
        ));
    }
    let (kind, url, model) = provider.describe();
    let model = format!("{kind} {url} {model}");
    run.judge_identity = Some(judge::identity(
        &model,
        "hosted",
        request.send_reasoning,
        provider.max_tokens(),
    ));
    run.judge_model = Some(model);
    run.send_reasoning = Some(request.send_reasoning);
    run.state = RunState::Judging;
    let (cancel, cancelled) = watch::channel(());
    app.answer_relays
        .lock()
        .map_err(ApiError::storage)?
        .insert(run.id.clone(), cancel);
    // The stored state uses the approval up.
    store.put_answer_run(&run).map_err(ApiError::storage)?;
    let view = view(&app, &store, run.clone())?;
    drop(store);
    let app = app.clone();
    tokio::spawn(async move { relay(app, run, provider, cancelled).await });
    Ok((StatusCode::ACCEPTED, Json(view)))
}

/// Refuse the next request when the approval no longer holds.
fn still_approved(app: &App, run: &Run, approved: &str) -> std::result::Result<(), String> {
    let store = app.store.lock().map_err(|_| "controller storage error")?;
    let stored = store
        .answer_run(&run.id)
        .map_err(|_| "controller storage error")?
        .ok_or("the run disappeared")?;
    if stored.state != RunState::Judging {
        return Err("the run was cancelled".into());
    }
    if run.expires_at_ms.is_none_or(|at| at <= now()) {
        return Err("the approval expired".into());
    }
    let provider =
        JudgeProvider::load(app, &store).map_err(|_| "the provider or its key was removed")?;
    if digest(run, &provider) != approved {
        return Err("the provider changed after the approval".into());
    }
    Ok(())
}

async fn cache(
    app: &App,
    host: &str,
    run: &str,
    request: Cache,
) -> std::result::Result<Reply, String> {
    app.dispatcher
        .answers(host, run, &request)
        .await
        .map_err(|error| {
            eprintln!("Answer cache read failed for {run}: {error}");
            "the worker could not read its answer cache".to_owned()
        })
}

async fn judge_all(
    app: &App,
    run: &Run,
    provider: &JudgeProvider,
) -> std::result::Result<judge::Report, String> {
    let approved = digest(run, provider);
    let separated = run.send_reasoning == Some(true);
    let identity = run.judge_identity.clone().ok_or("missing judge identity")?;
    let manifest = cache(
        app,
        &run.host,
        &run.id,
        Cache::Manifest {
            run: run.id.clone(),
        },
    )
    .await?;
    let Reply::Manifest {
        rows,
        judge: waiting,
        answers_sha256,
    } = manifest
    else {
        return Err("the answers left the worker cache; run the check again".into());
    };
    if Some(&answers_sha256) != run.answers_sha256.as_ref()
        || rows != 4 * run.set.size_per_side
        || Some(waiting.len()) != run.judged_answers
    {
        return Err("the stored answers are not the approved ones".into());
    }
    let mut verdicts = Vec::new();
    for index in waiting {
        let request = Cache::Row {
            run: run.id.clone(),
            index,
        };
        let Reply::Row {
            request,
            reasoning,
            answer,
        } = cache(app, &run.host, &run.id, request).await?
        else {
            return Err("the answers left the worker cache; run the check again".into());
        };
        let reasoning = if separated { reasoning } else { String::new() };
        let mut messages = judge::judge_messages(&request, &reasoning, &answer);
        if messages.iter().any(|m| provider.holds_key(&m.content)) {
            return Err("an answer holds the provider key".into());
        }
        let (mut replies, mut retries) = (0, 0);
        let judged = loop {
            still_approved(app, run, &approved)?;
            let reply = match provider.call(&messages).await {
                Ok(reply) => reply,
                Err(CallError::Stop(error)) => return Err(error),
                Err(CallError::Retry(error)) => {
                    retries += 1;
                    if retries > RETRIES {
                        return Err(error);
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(retries as u64)).await;
                    continue;
                }
            };
            replies += 1;
            let reasoning = (!reasoning.is_empty()).then_some(reasoning.as_str());
            match judge::parse_verdict(&reply, &answer, reasoning) {
                Ok(verdict) => break judge::Judged::Verdict(verdict),
                Err(why) if replies <= judge::MAX_CORRECTIONS => {
                    judge::correct(&mut messages, &reply, why);
                }
                Err(_) => break judge::Judged::Unresolved,
            }
        };
        verdicts.push((index, judged));
    }
    let request = Cache::Verdicts {
        run: run.id.clone(),
        identity: identity.clone(),
        separated,
        verdicts,
    };
    let Reply::Report(report) = cache(app, &run.host, &run.id, request).await? else {
        return Err("the worker did not count the verdicts".into());
    };
    report
        .verify(&identity, run.set.size_per_side)
        .map_err(|e| e.to_string())?;
    if report.separated != separated {
        return Err("answer report does not match the run".into());
    }
    Ok(*report)
}

/// Keep the outcome, unless the run was cancelled meanwhile.
fn save(
    app: &App,
    run: &mut Run,
    outcome: std::result::Result<judge::Report, (RunState, Option<String>)>,
) {
    let Ok(store) = app.store.lock();
    let judging = store
        .answer_run(&run.id)
        .is_ok_and(|r| r.is_some_and(|r| r.state == RunState::Judging));
    if !judging {
        return;
    }
    match outcome {
        Ok(report) => {
            run.report = Some(report);
            run.state = RunState::Succeeded;
        }
        Err((state, error)) => {
            run.state = state;
            run.error = error;
        }
    }
    if let Err(error) = store.put_answer_run(run) {
        eprintln!("Could not save the judged run {}: {error}", run.id);
    }
}

async fn relay(
    app: Arc<App>,
    mut run: Run,
    provider: JudgeProvider,
    mut cancel: watch::Receiver<()>,
) {
    // A cancel drops the request that is in progress.
    let result = tokio::select! {
        biased;
        _ = cancel.changed() => None,
        result = judge_all(&app, &run, &provider) => Some(result),
    };
    let outcome = match result {
        Some(Ok(report)) => Ok(report),
        Some(Err(error)) => Err((RunState::Failed, Some(error))),
        None => Err((RunState::Cancelled, None)),
    };
    save(&app, &mut run, outcome);
    if let Ok(mut relays) = app.answer_relays.lock() {
        relays.remove(&run.id);
    }
}

pub(crate) async fn cancel(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    let mut store = app.store.lock().map_err(ApiError::storage)?;
    let run = store
        .answer_run(&id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("answer run"))?;
    let mut run = current(&app, &store, run)?;
    match run.state {
        RunState::Generating => {
            store.cancel(&run.id).map_err(ApiError::storage)?;
        }
        RunState::WaitingApproval | RunState::Judging => {
            run.state = RunState::Cancelled;
            store.put_answer_run(&run).map_err(ApiError::storage)?;
            // Dropping the sender stops the relay.
            app.answer_relays
                .lock()
                .map_err(ApiError::storage)?
                .remove(&run.id);
        }
        _ => {}
    }
    let run = store
        .answer_run(&id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("answer run"))?;
    view(&app, &store, run).map(Json)
}
