use super::*;
use crate::{
    domain::{Job, Model},
    web::{read_submission, replay},
};
use axum::response::Response;
use brewery_worker::heretic::{self, Invocation, Options};
use brewery_worker::weight_source::scratch::indexed as hf;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Run {
    pub(crate) parent_id: String,
    pub(crate) base_sha256: String,
    pub(crate) profile: String,
    pub(crate) trials: u8,
    pub(crate) trial_index: u8,
    pub(crate) seed: u32,
    pub(crate) assets_id: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Reproduce {
    parent_id: String,
    base_sha256: String,
    manifest: Value,
    assets_id: Option<String>,
}

pub(crate) async fn run(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    payload: Payload<Run>,
) -> Result<Response> {
    let body = read(payload)?;
    let invocation = Invocation {
        profile: body.profile.clone(),
        trials: body.trials,
        trial_index: body.trial_index,
        seed: body.seed,
    };
    invocation
        .validate()
        .map_err(|e| ApiError::bad(e.to_string()))?;
    let (_, submission) = read_submission(&headers, "scratch-heretic", Ok(Json(&body)))?;
    submit(
        &app,
        &body.parent_id,
        &body.base_sha256,
        body.assets_id.as_deref(),
        json!(invocation),
        None,
        submission.as_ref(),
    )
}

pub(super) async fn reproduce(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    payload: Payload<Reproduce>,
) -> Result<Response> {
    let body = read(payload)?;
    let (_, submission) = read_submission(&headers, "scratch-heretic-reproduce", Ok(Json(&body)))?;
    let manifest = &body.manifest;
    submit(
        &app,
        &body.parent_id,
        &body.base_sha256,
        body.assets_id.as_deref(),
        Value::Null,
        Some(manifest.clone()),
        submission.as_ref(),
    )
}

fn hf_commit(store: &Store, parent: &Model, base: &str, manifest: &Value) -> Result<String> {
    let Some(job_id) = parent.job_id.as_deref() else {
        return Err(conflict(
            "community reproduction requires a verified Hugging Face base download",
        ));
    };
    let receipt = store
        .job_result(job_id)
        .map_err(ApiError::storage)?
        .unwrap_or_default();
    let artifact = &receipt["artifact"];
    let commit = receipt["commit"]
        .as_str()
        .ok_or_else(|| conflict("missing verified Hugging Face base commit"))?;
    if receipt["kind"] != "hf_download"
        || receipt["verified"] != true
        || receipt["library_model_id"] != parent.id
        || receipt["repo_id"] != manifest["settings"]["model"]
        || manifest["settings"]["model_commit"] != commit
        || artifact["path"] != parent.path
        || artifact["kind"] != "safetensors"
        || artifact["sha256"] != base
        || parent.sha256.as_deref() != Some(base)
    {
        return Err(conflict(
            "community manifest and Library base commit or SafeTensors SHA-256 do not match",
        ));
    }
    Ok(commit.to_owned())
}

fn submit(
    app: &App,
    parent_id: &str,
    base_sha256: &str,
    assets_id: Option<&str>,
    invocation: Value,
    manifest: Option<Value>,
    submission: Option<&Submission<'_>>,
) -> Result<Response> {
    if !brewery_worker::is_digest(base_sha256) {
        return Err(ApiError::bad(
            "expected a lowercase base file or HF tree SHA-256",
        ));
    }
    let mut store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(response) = replay(&store, submission)? {
        return Ok(response);
    }
    let (parent, scratch_parent) = parent(&store, parent_id, base_sha256, manifest.is_some())?;
    let indexed = parent.kind == "hf";
    if indexed && assets_id.is_some() {
        return Err(ApiError::bad(
            "indexed Heretic inputs must supply their own assets",
        ));
    }
    let lane = admit(app, &parent.host)?;
    let runs = lane
        .heretic_runs()
        .filter(|_| lane.scratch_gpu_allowed())
        .ok_or_else(|| {
            conflict(
                "configure the pinned Heretic runtime and a GPU queue wrapper on the local worker",
            )
        })?;
    let path = FsPath::new(&parent.path);
    if scratch_parent.is_none() {
        require_source(app, &parent.host, path)?;
    }
    if path.canonicalize().ok().as_deref() != Some(path)
        || (!indexed && path.extension().is_none_or(|ext| ext != "safetensors"))
        || parent
            .sha256
            .as_deref()
            .is_some_and(|sha| sha != base_sha256)
    {
        return Err(conflict(
            "use the current SHA-256 of a canonical base file or indexed HF tree",
        ));
    }
    if store.scratch_reserved().map_err(ApiError::storage)? >= LIMIT {
        return Err(conflict("scratch revision limit reached"));
    }
    let bytes = if indexed {
        hf::bytes(path).map_err(|e| ApiError::bad(e.to_string()))?
    } else {
        open_regular(path)
            .and_then(|f| Ok(f.metadata()?.len()))
            .map_err(ApiError::storage)?
    };
    let scratch_root = store.scratch_root();
    private_root(scratch_root)?;
    let reserve = lane
        .scratch_disk_reserve()
        .saturating_add(scratch::MERGE_DELTA_OVERHEAD);
    let output_bytes = if indexed
        && fs::metadata(&runs).map_err(ApiError::storage)?.dev()
            == fs::metadata(scratch_root).map_err(ApiError::storage)?.dev()
    {
        bytes
    } else {
        0
    };
    if (!indexed && bytes > scratch::MAX_FILE)
        || brewery_worker::available(scratch_root).map_err(ApiError::storage)?
            < bytes
                .saturating_mul(2)
                .saturating_add(output_bytes)
                .saturating_add(reserve)
    {
        return Err(conflict(
            "not enough disk space for the Heretic scratch child and delta",
        ));
    }
    let commit = manifest
        .as_ref()
        .map(|manifest| hf_commit(&store, &parent, base_sha256, manifest))
        .transpose()?;
    let kind = if manifest.is_some() {
        heretic::REPRODUCE
    } else {
        heretic::RUN
    };
    let options = json!(Options {
        kind: kind.to_owned(),
        base_sha256: base_sha256.into(),
        base_hf_commit: commit,
        invocation,
        manifest
    });
    Options::parse(kind, &options).map_err(|e| ApiError::bad(e.to_string()))?;
    let pins = BTreeMap::from([(parent.path.clone(), base_sha256.to_owned())]);
    let mut inputs = vec![parent];
    if let Some(id) = assets_id {
        let assets = store
            .model(id)
            .map_err(ApiError::storage)?
            .filter(|assets| assets.host == inputs[0].host && assets.kind == "assets")
            .filter(|assets| {
                let path = FsPath::new(&assets.path);
                path.canonicalize().is_ok_and(|p| p == path && p.is_dir())
                    && lane.configured.iter().any(|root| path.starts_with(root))
            })
            .ok_or_else(|| {
                ApiError::bad("use a Library assets directory on the same local worker")
            })?;
        inputs.push(assets);
    }
    let (job, mut envelope) = jobs::private_job(kind, inputs, options);
    envelope.scratch_pins = pins;
    envelope.heretic_runs = Some(runs);
    jobs::enqueue(
        app,
        &mut store,
        job,
        envelope,
        submission,
        StatusCode::ACCEPTED,
    )
}

fn parent(
    store: &Store,
    id: &str,
    pin: &str,
    reproduce: bool,
) -> Result<(Model, Option<indexed::Evidence>)> {
    if !reproduce && let Some(row) = store.scratch(id).map_err(ApiError::storage)? {
        if row.state != RevisionState::Scratch || row.sha256 != pin {
            return Err(conflict(
                "use the current tree SHA-256 of an unrequested indexed HF scratch revision",
            ));
        }
        let input = jobs::input(store, &row, hf::PRIVATE, "hf");
        let evidence = row
            .provenance
            .indexed_hf
            .filter(|e| e.editor.is_none())
            .ok_or_else(|| {
                conflict("select an indexed HF scratch revision on the local Heretic worker")
            })?;
        return Ok((input, Some(evidence)));
    }
    let model = store
        .model(id)
        .map_err(ApiError::storage)?
        .filter(|m| m.kind == "safetensors" || (!reproduce && m.kind == "hf"))
        .ok_or_else(|| {
            ApiError::bad("select a Library SafeTensors file or an indexed HF revision")
        })?;
    Ok((model, None))
}

/// A verified receipt and the pinned base of the child that it describes.
pub(super) struct Plan {
    options: Options,
    base: Model,
    indexed: bool,
    scratch_parent: Option<indexed::Evidence>,
    output: std::path::PathBuf,
}

/// The imported child. The store lock is not held while it is hashed and copied.
pub(crate) struct Built {
    guard: Uncommitted,
    sha256: String,
    tensors: Vec<TensorInfo>,
    delta: Summary,
    indexed_hf: Option<indexed::Evidence>,
}

/// The reported run directory, if it is one of this job's runtime runs. The
/// controller removes it after any outcome, accepted or not.
pub(crate) fn run_directory(store: &Store, job: &Job, result: &Value) -> Option<PathBuf> {
    let runs = store.envelope(&job.id).ok()?.heretic_runs?;
    let path = PathBuf::from(result["run_directory"].as_str()?);
    (heretic::run_name(&path)
        && path.parent() == Some(runs.as_path())
        && fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()))
    .then_some(path)
}

pub(super) fn plan(
    store: &Store,
    job: &Job,
    result: &Value,
) -> std::result::Result<Plan, crate::Error> {
    let envelope = store.envelope(&job.id)?;
    let options = Options::parse(&job.kind, &Value::Object(envelope.options))?;
    let base = envelope
        .inputs
        .first()
        .ok_or("missing Heretic Library base")?;
    let (current, scratch_parent) = parent(
        store,
        &base.id,
        &options.base_sha256,
        options.manifest.is_some(),
    )
    .map_err(|_| "Heretic base changed during the job")?;
    let current = Some(current).filter(|m| {
        m.kind == base.kind
            && m.host == base.host
            && m.path == base.path
            && m.sha256
                .as_deref()
                .is_none_or(|sha| sha == options.base_sha256)
    });
    if envelope.scratch_pins.get(&base.path) != Some(&options.base_sha256) || job.host != base.host
    {
        return Err("Heretic Library base changed during the job".into());
    }
    let current = current.ok_or("Heretic Library base changed during the job")?;
    if let Some(manifest) = &options.manifest {
        hf_commit(store, &current, &options.base_sha256, manifest).map_err(|e| e.1)?;
    }
    let runs = envelope
        .heretic_runs
        .as_deref()
        .ok_or("missing private Heretic runs root")?;
    let output = options.verify(result, Some(runs))?;
    let output_meta = fs::symlink_metadata(&output)?;
    if !output_meta.is_dir()
        || output_meta.uid() != unsafe { libc::geteuid() }
        || output_meta.mode() & 0o7777 != 0o700
        || output.canonicalize()? != output
    {
        return Err("Heretic run output is not a canonical private directory".into());
    }
    if store.scratch_count()? >= LIMIT || store.scratch(&job.id)?.is_some() {
        return Err("scratch revision limit reached or Heretic job already imported".into());
    }
    Ok(Plan {
        indexed: current.kind == "hf",
        base: base.clone(),
        options,
        scratch_parent,
        output,
    })
}

pub(super) fn build(
    root: &FsPath,
    id: &str,
    plan: &Plan,
    result: &Value,
) -> std::result::Result<Built, crate::Error> {
    remove(root, id).map_err(|e| e.1)?;
    let guard = Uncommitted::new(root.join(id)).map_err(|e| e.1)?;
    let (sha256, tensors, delta, indexed_hf) = if plan.indexed {
        if result["journal"]["source_format"] != "indexed_hf" {
            return Err("missing indexed Heretic export".into());
        }
        let report = hf::import_export(
            FsPath::new(&plan.base.path),
            &plan.options.base_sha256,
            &plan.output.join("export"),
            result["export_sha256"].as_str().unwrap(),
            &guard.path,
            512 << 20,
            || Ok(()),
        )?;
        let (root_model, root_sha256) = plan
            .scratch_parent
            .clone()
            .map(|e| (e.root_model, e.root_sha256))
            .unwrap_or_else(|| (plan.base.id.clone(), plan.options.base_sha256.clone()));
        let evidence = indexed::Evidence {
            root_model,
            root_sha256,
            editor: None,
            parent_files: report.parent,
            revision_files: report.child,
        };
        (
            report.revision_sha256,
            report.tensors,
            report.delta,
            Some(evidence),
        )
    } else {
        let built = scratch::import(
            FsPath::new(&plan.base.path),
            &plan.options.base_sha256,
            &plan.output.join(scratch::MODEL),
            result["export_sha256"].as_str().unwrap(),
            &guard.path,
        )?;
        if built.delta.changed_tensors == 0 {
            return Err("Heretic export has no changed weights".into());
        }
        (built.sha256, built.tensors, built.delta, None)
    };
    Ok(Built {
        guard,
        sha256,
        tensors,
        delta,
        indexed_hf,
    })
}

pub(crate) fn finish(
    store: &Store,
    job: &Job,
    result: &Value,
    built: Option<Built>,
) -> std::result::Result<(Revision, Value, Uncommitted), crate::Error> {
    // Check the rows again: the state can change while the files are written.
    let plan = plan(store, job, result)?;
    let root = store.scratch_root();
    let Built {
        guard,
        sha256,
        tensors,
        delta,
        indexed_hf,
    } = match built {
        Some(built) => built,
        None => build(root, &job.id, &plan, result)?,
    };
    let Plan { options, base, .. } = plan;
    let journal = &result["journal"];
    let provenance = Provenance {
        indexed_hf,
        ablation: None,
        schema: "brewery.scratch-provenance.v1".into(),
        parent_id: base.id.clone(),
        parent_sha256: options.base_sha256,
        revision_id: job.id.clone(),
        revision_sha256: sha256.clone(),
        worker: job.host.clone(),
        method: job.kind.clone(),
        operations: Vec::new(),
        merge: None,
        pruning: None,
        pruning_trace: None,
        tensors,
        tool: "Heretic (separate AGPL-3.0-or-later program)".into(),
        tool_version: format!("2.1.0+{}", heretic::COMMIT),
        runtime_version: journal["runtime"]["environment_sha256"]
            .as_str()
            .unwrap()
            .into(),
        heretic: Some(journal.clone()),
        locate_edit: None,
        contrastive_lora: None,
        created_at_ms: now(),
        compiled_program: None,
        rotation: None,
    };
    brewery_worker::atomic(&guard.path.join(PROVENANCE), &provenance)?;
    File::open(root)?.sync_all()?;
    let result = json!({"scratch_id":job.id,"sha256":sha256,"method":job.kind,
                        "qualification":"not release-qualified"});
    let child = Revision {
        id: job.id.clone(),
        kind: "scratch".into(),
        state: RevisionState::Scratch,
        sha256,
        qualification: "not release-qualified".into(),
        library_model_id: None,
        provenance,
        delta,
        files_discarded_at_ms: None,
        files_removed_by: None,
        check_bundle: None,
        gguf: None,
    };
    Ok((child, result, guard))
}
