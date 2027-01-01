//! Export model modifications (scratch revisions or Rogue rotation lists) as LoRA adapters.
use super::*;
use crate::{
    domain::{Envelope, Job, Model, NewModel, candidates},
    web::{read_submission, replay},
};
use axum::response::{IntoResponse, Response};
use brewery_worker::weight_source::scratch::{indexed as native_indexed, lora as worker_lora};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use uuid::Uuid;

pub(crate) const MAX_EXPORTS: u32 = 256;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LoraExport {
    pub id: String,
    pub schema: String,
    pub qualification: String,
    pub source_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratch_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_list_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_run_id: Option<String>,
    pub base_model_id: String,
    pub host: String,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(default)]
    pub library_model_ids: BTreeMap<String, String>,
    pub report: worker_lora::Report,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScratchRequest {
    pub(crate) sha256: String,
    #[serde(default)]
    pub(crate) format: worker_lora::Format,
    #[serde(default)]
    pub(crate) baseline: worker_lora::Baseline,
    #[serde(default = "default_rank")]
    pub(crate) max_rank: usize,
    #[serde(default)]
    pub(crate) dtype: worker_lora::DType,
    #[serde(default = "default_energy")]
    pub(crate) energy_threshold: f64,
    #[serde(default)]
    pub(crate) non_matrix_policy: worker_lora::NonMatrixPolicy,
    #[serde(default)]
    pub(crate) exact_only: bool,
    #[serde(default)]
    pub(crate) seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) architecture: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RotationRequest {
    rotation_list_sha256: String,
    base_model_id: String,
    base_sha256: String,
    #[serde(default)]
    format: worker_lora::Format,
    #[serde(default = "default_rank")]
    max_rank: usize,
    #[serde(default)]
    dtype: worker_lora::DType,
    #[serde(default = "default_energy")]
    energy_threshold: f64,
    #[serde(default)]
    exact_only: bool,
    #[serde(default)]
    seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    architecture: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RegisterRequest {
    manifest_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    formats: Option<Vec<String>>,
}

#[derive(Deserialize, Serialize)]
struct Bound {
    source_kind: String,
    scratch_id: Option<String>,
    rotation_list_id: Option<String>,
    base_model_id: String,
    request: worker_lora::Request,
}

fn default_rank() -> usize {
    64
}
fn default_energy() -> f64 {
    1.0
}

impl ScratchRequest {
    fn options(&self) -> worker_lora::Options {
        worker_lora::Options {
            format: self.format,
            baseline: self.baseline,
            max_rank: self.max_rank,
            dtype: self.dtype,
            energy_threshold: self.energy_threshold,
            non_matrix_policy: self.non_matrix_policy,
            exact_only: self.exact_only,
            seed: self.seed,
            architecture: self.architecture.clone(),
        }
    }
}

impl RotationRequest {
    fn options(&self) -> worker_lora::Options {
        worker_lora::Options {
            format: self.format,
            baseline: worker_lora::Baseline::Root,
            max_rank: self.max_rank,
            dtype: self.dtype,
            energy_threshold: self.energy_threshold,
            non_matrix_policy: worker_lora::NonMatrixPolicy::Error,
            exact_only: self.exact_only,
            seed: self.seed,
            architecture: self.architecture.clone(),
        }
    }
}

pub(super) async fn list_all(State(app): State<Arc<App>>) -> Result<Json<Value>> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    let exports = store.lora_exports().map_err(ApiError::storage)?;
    Ok(Json(json!({"lora_exports": exports})))
}

pub(super) async fn get_one(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Json<LoraExport>> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    let export = store
        .lora_export(&id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("LoRA export"))?;
    Ok(Json(export))
}

pub(super) async fn list_for_scratch(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    let _ = record(&store, &id)?;
    let exports = store
        .lora_exports_for_scratch(&id)
        .map_err(ApiError::storage)?;
    Ok(Json(json!({"lora_exports": exports})))
}

pub(crate) async fn export_from_scratch(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Payload<ScratchRequest>,
) -> Result<Response> {
    let body = read(payload)?;
    let options = body.options();
    options
        .validate()
        .map_err(|e| ApiError::bad(e.to_string()))?;
    if !brewery_worker::is_digest(&body.sha256) {
        return Err(ApiError::bad("expected a lowercase revision SHA-256"));
    }
    let ((id, body), submission) =
        read_submission(&headers, "scratch-export-lora", Ok(Json((id, body))))?;

    let (row, baseline_info, root_model, editor) = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(response) = replay(&store, submission.as_ref())? {
            return Ok(response);
        }
        if store.lora_export_count().map_err(ApiError::storage)? >= MAX_EXPORTS {
            return Err(conflict("LoRA export limit reached"));
        }
        let row = visible(&store, &id)?;
        if row.is_hgn() || row.is_compiled_program() {
            return Err(conflict(
                "LoRA export requires standalone SafeTensors or indexed Hugging Face weights",
            ));
        }
        if row
            .provenance
            .contrastive_lora
            .as_ref()
            .and_then(|v| v.get("merge"))
            .and_then(Value::as_bool)
            == Some(false)
        {
            return Err(conflict(
                "unmerged contrastive_lora revision has no merged scratch weights to factorize; re-run with merge=true or use its PEFT adapter directly",
            ));
        }
        if row.sha256 != body.sha256 {
            return Err(conflict("pin the current SHA-256 of this scratch revision"));
        }
        files_present(&row)?;

        if row.is_indexed_hf() {
            let ev = row
                .provenance
                .indexed_hf
                .as_ref()
                .ok_or_else(|| conflict("missing indexed HF provenance"))?;
            let root = store
                .model(&ev.root_model)
                .map_err(ApiError::storage)?
                .ok_or_else(|| conflict("indexed HF Library root is no longer registered"))?;
            let (base_sha, base_producer) = match options.baseline {
                worker_lora::Baseline::Root => (ev.root_sha256.clone(), None),
                worker_lora::Baseline::Parent => {
                    let parent_is_scratch = store
                        .scratch(&row.provenance.parent_id)
                        .map_err(ApiError::storage)?
                        .is_some();
                    (
                        row.provenance.parent_sha256.clone(),
                        parent_is_scratch.then(|| row.provenance.parent_id.clone()),
                    )
                }
            };
            let editor = ev.editor;
            (
                row,
                (base_sha, base_producer, PathBuf::from(&root.path)),
                root,
                editor,
            )
        } else {
            let (base_path, base_sha, root_model) =
                resolve_standalone_baseline(&store, &row, options.baseline)?;
            (row, (base_sha, None, base_path), root_model, None)
        }
    };

    if row.is_indexed_hf() {
        let (base_sha, base_producer, _) = baseline_info;
        if let Some(editor_id) = editor {
            return enqueue_remote_lora(
                &app,
                root_model,
                editor_id,
                Bound {
                    source_kind: "scratch_indexed_hf".into(),
                    scratch_id: Some(row.id.clone()),
                    rotation_list_id: None,
                    base_model_id: root_model_id_from(&row),
                    request: worker_lora::Request {
                        base_sha256: base_sha,
                        revision_sha256: row.sha256.clone(),
                        base_producer,
                        revision_producer: Some(row.id.clone()),
                        rotation: None,
                        options,
                    },
                },
                submission.as_ref(),
            );
        }
        // Local Heretic indexed HF scratch lives under store.scratch_root().
        let rev_dir = {
            let store = app.store.lock().map_err(ApiError::storage)?;
            store
                .scratch_root()
                .join(&row.id)
                .join(native_indexed::PRIVATE)
        };
        let base_dir = if let Some(parent_id) = base_producer {
            let store = app.store.lock().map_err(ApiError::storage)?;
            store
                .scratch_root()
                .join(parent_id)
                .join(native_indexed::PRIVATE)
        } else {
            PathBuf::from(&root_model.path)
        };
        return run_local_lora(
            &app,
            submission.as_ref(),
            "scratch_indexed_hf",
            Some(row.id.clone()),
            None,
            root_model.id.clone(),
            row.provenance.worker.clone(),
            move |out_dir| {
                worker_lora::export_indexed(
                    &base_dir,
                    &base_sha,
                    &rev_dir,
                    &row.sha256,
                    out_dir,
                    &options,
                    || Ok(()),
                )
            },
        )
        .await;
    }

    // Standalone SafeTensors scratch on local editor.
    let (base_sha, _, base_path) = baseline_info;
    let rev_path = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        store.scratch_root().join(&row.id).join(scratch::MODEL)
    };
    let rev_sha = row.sha256.clone();
    let config_json = read_sibling_config(&base_path);
    run_local_lora(
        &app,
        submission.as_ref(),
        "scratch_standalone",
        Some(row.id.clone()),
        None,
        root_model.id,
        row.provenance.worker.clone(),
        move |out_dir| {
            worker_lora::export_standalone(
                &base_path,
                &base_sha,
                &rev_path,
                &rev_sha,
                config_json.as_ref(),
                out_dir,
                &options,
                || Ok(()),
            )
        },
    )
    .await
}

pub(super) async fn export_from_rotation_list(
    State(app): State<Arc<App>>,
    Path(list_id): Path<String>,
    headers: HeaderMap,
    payload: Payload<RotationRequest>,
) -> Result<Response> {
    let body = read(payload)?;
    let options = body.options();
    options
        .validate()
        .map_err(|e| ApiError::bad(e.to_string()))?;
    if !brewery_worker::is_digest(&body.base_sha256)
        || !brewery_worker::is_digest(&body.rotation_list_sha256)
    {
        return Err(ApiError::bad(
            "expected lowercase base_sha256 and rotation_list_sha256",
        ));
    }
    let ((list_id, body), submission) =
        read_submission(&headers, "rotation-export-lora", Ok(Json((list_id, body))))?;

    let (rotation, model, remote_editor) = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        if let Some(response) = replay(&store, submission.as_ref())? {
            return Ok(response);
        }
        if store.lora_export_count().map_err(ApiError::storage)? >= MAX_EXPORTS {
            return Err(conflict("LoRA export limit reached"));
        }
        let list = store
            .rotation_list(&list_id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("rotation list"))?;
        if list.sha256 != body.rotation_list_sha256 {
            return Err(ApiError::bad("rotation list SHA-256 mismatch"));
        }
        let pairs = store.rotation_pairs(&list.id).map_err(ApiError::storage)?;
        let model = store
            .model(&body.base_model_id)
            .map_err(ApiError::storage)?
            .ok_or_else(|| ApiError::not_found("base model"))?;
        if !matches!(model.kind.as_str(), "safetensors" | "hf") {
            return Err(ApiError::bad(
                "base_model_id must be a standalone safetensors or indexed hf Library model",
            ));
        }
        if model
            .sha256
            .as_deref()
            .is_some_and(|sha| sha != body.base_sha256)
        {
            return Err(conflict("base_sha256 does not match the registered model"));
        }
        let hosts = app.effective_hosts().map_err(ApiError::storage)?;
        let editor = hosts
            .iter()
            .find(|h| h.id == model.host)
            .and_then(|h| h.remote_editor);
        (
            brewery_worker::weight_source::scratch::rotation::Rotation {
                list_sha256: list.sha256,
                pairs,
            },
            model,
            editor,
        )
    };

    if model.kind == "hf" {
        if let Some(editor_id) = remote_editor {
            let base_model_id = model.id.clone();
            return enqueue_remote_lora(
                &app,
                model,
                editor_id,
                Bound {
                    source_kind: "rotation_list_indexed_hf".into(),
                    scratch_id: None,
                    rotation_list_id: Some(list_id),
                    base_model_id,
                    request: worker_lora::Request {
                        base_sha256: body.base_sha256.clone(),
                        revision_sha256: body.base_sha256,
                        base_producer: None,
                        revision_producer: None,
                        rotation: Some(rotation),
                        options,
                    },
                },
                submission.as_ref(),
            );
        }
        let _ = admit(&app, &model.host)?;
        let base_dir = PathBuf::from(&model.path);
        require_source(&app, &model.host, &base_dir)?;
        let base_sha = body.base_sha256;
        return run_local_lora(
            &app,
            submission.as_ref(),
            "rotation_list_indexed_hf",
            None,
            Some(list_id),
            model.id,
            model.host,
            move |out_dir| {
                worker_lora::export_rotation_indexed(
                    &base_dir,
                    &base_sha,
                    &rotation,
                    out_dir,
                    &options,
                    || Ok(()),
                )
            },
        )
        .await;
    }

    // Standalone SafeTensors base model.
    let _ = admit(&app, &model.host)?;
    let base_path = PathBuf::from(&model.path);
    require_source(&app, &model.host, &base_path)?;
    let base_sha = body.base_sha256;
    let config_json = read_sibling_config(&base_path);
    run_local_lora(
        &app,
        submission.as_ref(),
        "rotation_list_standalone",
        None,
        Some(list_id),
        model.id,
        model.host,
        move |out_dir| {
            worker_lora::export_rotation_standalone(
                &base_path,
                &base_sha,
                &rotation,
                config_json.as_ref(),
                out_dir,
                &options,
                || Ok(()),
            )
        },
    )
    .await
}

pub(super) async fn register(
    State(app): State<Arc<App>>,
    Path(export_id): Path<String>,
    payload: Payload<RegisterRequest>,
) -> Result<Json<Value>> {
    let body = read(payload)?;
    if !brewery_worker::is_digest(&body.manifest_sha256) {
        return Err(ApiError::bad("expected a lowercase manifest_sha256"));
    }
    let mut store = app.store.lock().map_err(ApiError::storage)?;
    let (mut export, dir) = store
        .lora_export_with_dir(&export_id)
        .map_err(ApiError::storage)?
        .ok_or_else(|| ApiError::not_found("LoRA export"))?;
    if export.report.manifest_sha256 != body.manifest_sha256 {
        return Err(conflict("manifest_sha256 does not match this LoRA export"));
    }

    let wanted: Vec<String> = match body.formats {
        Some(list) => {
            if list.is_empty() {
                return Err(ApiError::bad("formats must be nonempty when specified"));
            }
            for item in &list {
                if !matches!(item.as_str(), "peft" | "gguf") {
                    return Err(ApiError::bad("format must be \"peft\" or \"gguf\""));
                }
            }
            list
        }
        None => {
            let mut v = Vec::new();
            if export.report.peft_dir.is_some() {
                v.push("peft".into());
            }
            if export.report.gguf_file.is_some() {
                v.push("gguf".into());
            }
            v
        }
    };

    let mut created = Vec::<Model>::new();
    for fmt in wanted {
        if export.library_model_ids.contains_key(&fmt) {
            continue;
        }
        let (kind, rel_path, primary_file) = match fmt.as_str() {
            "peft" => {
                let Some(rel) = export.report.peft_dir.as_deref() else {
                    return Err(conflict("this export does not contain a PEFT adapter"));
                };
                let primary = export
                    .report
                    .files
                    .iter()
                    .find(|f| f.path == format!("{rel}/adapter_model.safetensors"));
                ("lora", rel, primary)
            }
            "gguf" => {
                let Some(rel) = export.report.gguf_file.as_deref() else {
                    return Err(conflict("this export does not contain a GGUF LoRA"));
                };
                let primary = export.report.files.iter().find(|f| f.path == rel);
                ("lora-gguf", rel, primary)
            }
            _ => unreachable!(),
        };
        let full_path = PathBuf::from(&dir).join(rel_path);
        let default_name = match &body.name {
            Some(prefix)
                if export.report.peft_dir.is_some() && export.report.gguf_file.is_some() =>
            {
                format!("{prefix} ({fmt})")
            }
            Some(prefix) => prefix.clone(),
            None => format!("LoRA {} ({})", export.id, fmt),
        };
        let mut model = NewModel {
            name: Some(default_name),
            host: export.host.clone(),
            path: full_path.to_string_lossy().into_owned(),
            kind: kind.into(),
        }
        .validate()
        .map_err(ApiError::bad)?;
        if let Some(f) = primary_file {
            model.sha256 = Some(f.sha256.clone());
            model.bytes = Some(f.bytes);
        }
        model.job_id = export.job_id.clone();
        store.add_model(&model, None).map_err(ApiError::storage)?;
        export.library_model_ids.insert(fmt, model.id.clone());
        created.push(model);
    }

    store
        .update_lora_export(&export)
        .map_err(ApiError::storage)?;
    Ok(Json(json!({"lora_export": export, "models": created})))
}

fn root_model_id_from(row: &Revision) -> String {
    row.provenance
        .indexed_hf
        .as_ref()
        .map(|ev| ev.root_model.clone())
        .unwrap_or_else(|| row.provenance.parent_id.clone())
}

fn resolve_standalone_baseline(
    store: &Store,
    row: &Revision,
    baseline: worker_lora::Baseline,
) -> Result<(PathBuf, String, Model)> {
    // Walk up the scratch chain to locate the Library root model.
    let mut current_parent = row.provenance.parent_id.clone();
    let mut current_sha = row.provenance.parent_sha256.clone();
    let mut immediate_parent_path: Option<(PathBuf, String)> = None;
    let mut hops = 0usize;
    loop {
        hops += 1;
        if hops > 128 {
            return Err(conflict("scratch lineage depth limit exceeded"));
        }
        if let Some(parent_row) = store.scratch(&current_parent).map_err(ApiError::storage)? {
            if immediate_parent_path.is_none() {
                files_present(&parent_row)?;
                immediate_parent_path = Some((
                    store
                        .scratch_root()
                        .join(&parent_row.id)
                        .join(scratch::MODEL),
                    parent_row.sha256.clone(),
                ));
            }
            current_parent = parent_row.provenance.parent_id;
            current_sha = parent_row.provenance.parent_sha256;
        } else {
            let model = store
                .model(&current_parent)
                .map_err(ApiError::storage)?
                .ok_or_else(|| conflict("root Library model is no longer registered"))?;
            let (path, sha) = match (baseline, immediate_parent_path) {
                (worker_lora::Baseline::Parent, Some(p)) => p,
                _ => (PathBuf::from(&model.path), current_sha),
            };
            return Ok((path, sha, model));
        }
    }
}

fn read_sibling_config(base_path: &FsPath) -> Option<Value> {
    let dir = base_path.parent()?;
    let cfg_path = dir.join("config.json");
    let bytes = fs::read(cfg_path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn enqueue_remote_lora(
    app: &App,
    model: Model,
    editor: Uuid,
    bound: Bound,
    submission: Option<&Submission<'_>>,
) -> Result<Response> {
    let store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(response) = replay(&store, submission)? {
        return Ok(response);
    }
    let hosts = app.effective_hosts().map_err(ApiError::storage)?;
    let (mut job, envelope) = jobs::private_job(worker_lora::JOB, vec![model], json!(bound));
    job.scratch_job = true;
    job.remote_editor = Some(editor);
    job.options.clear();
    if candidates(&job, &envelope, &hosts).is_empty() {
        return Err(conflict(
            "enable the remote SafeTensors editor on the source worker",
        ));
    }
    let tx = store.submission_transaction().map_err(ApiError::storage)?;
    Store::enqueue(&tx, &job, &envelope, submission).map_err(ApiError::storage)?;
    tx.commit().map_err(ApiError::storage)?;
    Ok((StatusCode::ACCEPTED, Json(job)).into_response())
}

#[allow(clippy::too_many_arguments)]
async fn run_local_lora<F>(
    app: &App,
    submission: Option<&Submission<'_>>,
    source_kind: &'static str,
    scratch_id: Option<String>,
    rotation_list_id: Option<String>,
    base_model_id: String,
    host: String,
    work_fn: F,
) -> Result<Response>
where
    F: FnOnce(&FsPath) -> anyhow::Result<worker_lora::Report> + Send + 'static,
{
    let export_id = id();
    let out_dir = {
        let store = app.store.lock().map_err(ApiError::storage)?;
        let root = store.scratch_root();
        private_root(root)?;
        let exports_root = root.join("lora-exports");
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&exports_root)
            .map_err(ApiError::storage)?;
        let dir = exports_root.join(&export_id);
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(ApiError::storage)?;
        dir
    };

    let out_dir_clone = out_dir.clone();
    let built = tokio::task::spawn_blocking(move || work_fn(&out_dir_clone))
        .await
        .map_err(ApiError::storage)?;
    let report = match built {
        Ok(report) => report,
        Err(err) => {
            let _ = fs::remove_dir_all(&out_dir);
            return Err(conflict(&err.to_string()));
        }
    };

    let export = LoraExport {
        id: export_id,
        schema: worker_lora::SCHEMA.into(),
        qualification: "not release-qualified".into(),
        source_kind: source_kind.into(),
        scratch_id,
        rotation_list_id,
        live_session_id: None,
        live_run_id: None,
        base_model_id,
        host,
        created_at_ms: now(),
        job_id: None,
        library_model_ids: BTreeMap::new(),
        report,
    };

    let store = app.store.lock().map_err(ApiError::storage)?;
    if let Some(response) = replay(&store, submission)? {
        let _ = fs::remove_dir_all(&out_dir);
        return Ok(response);
    }
    let dir_str = out_dir.to_string_lossy().into_owned();
    let tx = store.submission_transaction().map_err(ApiError::storage)?;
    Store::insert_lora_export_tx(&tx, &export, &dir_str).map_err(ApiError::storage)?;
    idempotency::record(&tx, submission, &export.id).map_err(ApiError::storage)?;
    tx.commit().map_err(ApiError::storage)?;
    Ok((StatusCode::CREATED, Json(export)).into_response())
}

pub(crate) fn wire(envelope: &Envelope) -> std::result::Result<Vec<u8>, crate::Error> {
    let bound: Bound = serde_json::from_value(json!(envelope.options))?;
    Ok(serde_json::to_vec(&json!({
        "kind": worker_lora::JOB,
        "inputs": envelope.inputs,
        "options": bound.request,
    }))?)
}

pub(crate) fn finish(
    store: &Store,
    job: &Job,
    result: &Value,
) -> std::result::Result<(LoraExport, String, Value), crate::Error> {
    let envelope = store.envelope(&job.id)?;
    let bound: Bound = serde_json::from_value(json!(envelope.options))?;
    if result["kind"] != worker_lora::JOB {
        return Err("LoRA export worker receipt kind mismatch".into());
    }
    let work_dir = result["work_dir"]
        .as_str()
        .filter(|p| p.starts_with('/') && !p.contains(".."))
        .ok_or("LoRA export receipt missing valid work_dir")?
        .to_owned();
    let report: worker_lora::Report = serde_json::from_value(result["report"].clone())?;
    report.verify(
        &bound.request.base_sha256,
        &bound.request.revision_sha256,
        &bound.request.options,
    )?;
    let export = LoraExport {
        id: job.id.clone(),
        schema: worker_lora::SCHEMA.into(),
        qualification: "not release-qualified".into(),
        source_kind: bound.source_kind,
        scratch_id: bound.scratch_id,
        rotation_list_id: bound.rotation_list_id,
        live_session_id: None,
        live_run_id: None,
        base_model_id: bound.base_model_id,
        host: job.host.clone(),
        created_at_ms: now(),
        job_id: Some(job.id.clone()),
        library_model_ids: BTreeMap::new(),
        report: report.clone(),
    };
    let safe_result = json!({
        "export_id": export.id,
        "manifest_sha256": report.manifest_sha256,
        "all_exact": report.all_exact,
        "max_rank_used": report.max_rank_used,
        "tensors": report.tensors.len(),
        "total_parameters": report.total_parameters,
        "qualification": "not release-qualified",
    });
    Ok((export, work_dir, safe_result))
}
