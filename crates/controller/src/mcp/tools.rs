use super::page::{MAX_LIMIT, Select, fitting, size as json_size};
use crate::idempotency;
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode, header},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_util::StreamExt as _;
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};
use tokio::time::{Instant, sleep_until, timeout_at};
use tower::ServiceExt;

const API: &str = include_str!("../../../../api/openapi.json");
const DATA_MAX: usize = 4 * 1024 * 1024;
const WAIT_MS_MAX: u64 = 30_000;
const MIN_DEF_SAVINGS: usize = 80;
const ROOT_COMBINATORS: &[&str] = &["oneOf", "anyOf", "allOf", "not"];

// Never select a route from a client-supplied URL, method or operation ID.
const ROUTES: &[(&str, &str, &str)] = &[
    ("get_state", "get", "/api/state"),
    ("get_release_activation", "get", "/api/releases/activation"),
    ("suggest_paths", "post", "/api/suggestions/paths"),
    ("list_models", "get", "/api/models"),
    ("lineage", "get", "/api/models/{id}/lineage"),
    ("register_model", "post", "/api/models"),
    ("forget_model", "delete", "/api/models/{id}"),
    (
        "register_weight_calibration",
        "post",
        "/api/models/weight-calibration",
    ),
    ("create_prompt", "post", "/api/prompts"),
    ("update_prompt", "put", "/api/prompts/{id}"),
    ("delete_prompt", "delete", "/api/prompts/{id}"),
    ("list_conversions", "get", "/api/conversions/history"),
    ("list_flows", "get", "/api/flows"),
    ("get_flow", "get", "/api/flows/{id}"),
    ("create_flow", "post", "/api/flows"),
    ("cancel_flow", "post", "/api/flows/{id}/cancel"),
    ("list_jobs", "get", "/api/jobs"),
    ("get_conversion", "get", "/api/conversions/{id}"),
    ("create_conversion", "post", "/api/conversions"),
    ("cancel_conversion", "post", "/api/conversions/{id}/cancel"),
    (
        "check_conversion_eligibility",
        "post",
        "/api/conversions/eligibility",
    ),
    ("get_gguf_catalog", "get", "/api/profiles/gguf-catalog"),
    ("get_profile_catalog", "get", "/api/profiles/catalog"),
    ("list_profiles", "get", "/api/profiles"),
    ("save_profile", "post", "/api/profiles"),
    (
        "get_profile_export_options",
        "get",
        "/api/profiles/{revision}/export-options",
    ),
    ("list_scratch", "get", "/api/scratch"),
    ("get_scratch", "get", "/api/scratch/{id}"),
    ("get_scratch_delta", "get", "/api/scratch/{id}/delta"),
    (
        "revert_indexed_scratch",
        "post",
        "/api/scratch/{id}/revert_indexed",
    ),
    ("run_heretic", "post", "/api/scratch/heretic"),
    (
        "reproduce_heretic",
        "post",
        "/api/scratch/heretic_reproduce",
    ),
    ("compile_program", "post", "/api/scratch/compile_program"),
    ("run_program", "post", "/api/scratch/{id}/run_program"),
    ("interp_benchmark", "get", "/api/interp/benchmark"),
    ("create_finding", "post", "/api/findings"),
    ("list_findings", "get", "/api/findings"),
    ("get_finding", "get", "/api/findings/{id}"),
    ("add_evidence", "post", "/api/findings/{id}/evidence"),
    ("replay_finding", "post", "/api/findings/{id}/replay"),
    ("start_trace", "post", "/api/jobs"),
    ("compute_direction", "post", "/api/jobs"),
    ("list_directions", "get", "/api/directions"),
    ("export_direction", "get", "/api/directions/export"),
    (
        "get_direction",
        "get",
        "/api/directions/{id}/versions/{version}",
    ),
    ("steer_feature", "post", "/api/jobs"),
    ("tensor_sensitivity", "post", "/api/jobs"),
    (
        "read_tensor_sensitivity",
        "get",
        "/api/jobs/{id}/sensitivity",
    ),
    ("find_circuit", "post", "/api/jobs"),
    ("read_circuit", "get", "/api/jobs/{id}/circuit"),
    ("quantization_damage_map", "post", "/api/jobs"),
    (
        "read_quantization_damage",
        "get",
        "/api/jobs/{id}/quantization-damage",
    ),
    ("read_feature_trace", "get", "/api/jobs/{id}/trace/features"),
    ("routing_atlas", "get", "/api/jobs/{id}/trace/routing-atlas"),
    ("get_job", "get", "/api/jobs/{id}"),
    ("create_job", "post", "/api/jobs"),
    ("cancel_job", "post", "/api/jobs/{id}/cancel"),
    ("list_interventions", "get", "/api/interventions"),
    ("create_intervention", "post", "/api/interventions"),
    (
        "create_direction_intervention",
        "post",
        "/api/interventions",
    ),
    (
        "new_intervention_version",
        "post",
        "/api/interventions/{id}/versions",
    ),
    (
        "get_intervention",
        "get",
        "/api/interventions/{id}/versions/{version}",
    ),
    (
        "export_control_vector",
        "get",
        "/api/interventions/{id}/versions/{version}/gguf",
    ),
    ("create_scratch", "post", "/api/scratch"),
    ("apply_edit", "post", "/api/scratch/{id}/edits"),
    (
        "ablate_direction",
        "post",
        "/api/scratch/{id}/ablate_direction",
    ),
    (
        "contrastive_lora",
        "post",
        "/api/scratch/{id}/contrastive-lora",
    ),
    ("rotate_neurons", "post", "/api/scratch/{id}/rotate_neurons"),
    ("list_rotation_lists", "get", "/api/rotation-lists"),
    ("get_rotation_list", "get", "/api/rotation-lists/{id}"),
    (
        "search_ablation",
        "post",
        "/api/scratch/{id}/search_ablation",
    ),
    ("merge_models", "post", "/api/scratch/merge"),
    ("rome_edit", "post", "/api/scratch/{id}/rome"),
    ("memit_edit", "post", "/api/scratch/{id}/memit"),
    ("alphaedit_edit", "post", "/api/scratch/{id}/alphaedit"),
    ("prune_model", "post", "/api/scratch/{id}/prune"),
    ("plan_experts", "post", "/api/scratch/experts/{id}/plan"),
    ("prune_experts", "post", "/api/scratch/experts/{id}/prune"),
    ("convert_scratch_gguf", "post", "/api/scratch/{id}/gguf"),
    ("export_scratch_lora", "post", "/api/scratch/{id}/lora"),
    ("list_scratch_loras", "get", "/api/scratch/{id}/lora"),
    (
        "export_rotation_lora",
        "post",
        "/api/rotation-lists/{id}/lora",
    ),
    ("list_lora_exports", "get", "/api/lora-exports"),
    ("get_lora_export", "get", "/api/lora-exports/{id}"),
    ("discard_scratch", "post", "/api/scratch/{id}/discard"),
    ("judge_answers", "post", "/api/scratch/{id}/judge_answers"),
    ("score_neurons", "post", "/api/scratch/{id}/score_neurons"),
    ("get_answer_runs", "get", "/api/scratch/{id}/answer-runs"),
    (
        "search_rotations",
        "post",
        "/api/scratch/{id}/search_rotations",
    ),
    ("list_rotation_searches", "get", "/api/rotation-searches"),
    ("get_rotation_search", "get", "/api/rotation-searches/{id}"),
    (
        "continue_rotation_search",
        "post",
        "/api/rotation-searches/{id}/continue",
    ),
    (
        "stop_rotation_search",
        "post",
        "/api/rotation-searches/{id}/stop",
    ),
    (
        "cancel_rotation_search",
        "post",
        "/api/rotation-searches/{id}/cancel",
    ),
    (
        "test_rotation_search_result",
        "post",
        "/api/rotation-searches/{id}/final-test",
    ),
    ("run_checks", "post", "/api/scratch/{id}/checks"),
    ("get_checks", "get", "/api/scratch/{id}/checks"),
    ("list_evaluation_sets", "get", "/api/evaluation-sets"),
    ("diff_tensors", "get", "/api/diff/tensors"),
    ("diff_traces", "get", "/api/diff/traces"),
    ("diff_behavior", "get", "/api/diff/behavior"),
    ("read_token_loss_diff", "get", "/api/diff/token-loss"),
    ("weight_spectra", "post", "/api/weight-spectra"),
    ("list_saes", "get", "/api/saes"),
    ("create_sae", "post", "/api/saes"),
    ("create_sae_version", "post", "/api/saes/{id}/versions"),
    (
        "get_sae_version",
        "get",
        "/api/saes/{id}/versions/{version}",
    ),
    (
        "export_sae_weights",
        "get",
        "/api/saes/{id}/versions/{version}/safetensors",
    ),
    ("import_crosscoder", "post", "/api/crosscoders"),
    ("crosscoder_diff", "get", "/api/crosscoders/{id}"),
    (
        "export_crosscoder_weights",
        "get",
        "/api/crosscoders/{id}/safetensors",
    ),
    (
        "request_publish",
        "post",
        "/api/scratch/{id}/publish-request",
    ),
    ("live_status", "get", "/api/live/sessions/{id}"),
    ("live_tensors", "get", "/api/live/sessions/{id}/tensors"),
    ("live_read", "post", "/api/live/sessions/{id}/read"),
    ("live_edit", "post", "/api/live/sessions/{id}/edit"),
    ("live_undo", "post", "/api/live/sessions/{id}/undo"),
    ("live_restore", "post", "/api/live/sessions/{id}/restore"),
    (
        "live_check_restore",
        "post",
        "/api/live/sessions/{id}/check-restore",
    ),
    ("live_ask", "post", "/api/live/sessions/{id}/ask"),
    ("live_validate", "post", "/api/live/sessions/{id}/validate"),
];

/// List tools and the key of their page.
const LISTS: &[(&str, &str)] = &[
    ("list_models", "models"),
    ("list_profiles", "profiles"),
    ("list_saes", "saes"),
    ("list_scratch", "revisions"),
    ("list_interventions", "interventions"),
    ("list_rotation_lists", "rotation_lists"),
    ("list_rotation_searches", "rotation_searches"),
    ("list_lora_exports", "lora_exports"),
    ("list_scratch_loras", "lora_exports"),
];

/// Reads that can return more than one agent turn holds. They take `pointer`.
const PARTIAL: &[&str] = &[
    "crosscoder_diff",
    "diff_behavior",
    "diff_tensors",
    "diff_traces",
    "get_answer_runs",
    "get_checks",
    "get_conversion",
    "get_finding",
    "get_flow",
    "get_gguf_catalog",
    "get_job",
    "get_lora_export",
    "get_profile_catalog",
    "get_rotation_search",
    "get_scratch",
    "get_scratch_delta",
    "get_state",
    "interp_benchmark",
    "list_directions",
    "list_evaluation_sets",
    "read_circuit",
    "read_quantization_damage",
    "read_tensor_sensitivity",
];

const FINDINGS_PAGE: u64 = 20;

/// History tools page with the cursor of the controller, and the key of their
/// rows.
const HISTORY: &[(&str, &str)] = &[
    ("list_jobs", "jobs"),
    ("list_conversions", "conversions"),
    ("list_flows", "flows"),
];
const HISTORY_PAGE: u64 = 20;

/// The controller pages findings with a cursor. Keep what fits one turn and
/// name the next cursor when the page can have more.
fn findings_page(result: Value, limit: Option<u64>) -> Value {
    let Value::Array(mut items) = result else {
        return json!({"findings":result});
    };
    let count = items.len();
    items.truncate(fitting(items.iter()));
    let more = items.len() < count || Some(count as u64) == limit;
    let next = items.last().map(|item| item["id"].clone()).filter(|_| more);
    let mut page = json!({"findings":items});
    if let Some(next) = next {
        page["next_cursor"] = next;
    }
    page
}

/// `get_state` with `capabilities_only` reads this route instead.
const CAPABILITIES: &str = "/api/state/capabilities";

const TRACE_VIEWS: &[(&str, &str)] = &[
    ("manifest", "/api/jobs/{id}/trace"),
    ("tensor", "/api/jobs/{id}/trace/tensor"),
    ("logit_lens", "/api/jobs/{id}/trace/logit-lens"),
    ("model_logits", "/api/jobs/{id}/trace/model-logits"),
];

#[cfg(test)]
#[test]
fn every_http_operation_has_an_mcp_tool_or_an_exclusion() {
    let contract: Value = serde_json::from_str(API).unwrap();
    let mut expected: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for &(name, method, path) in ROUTES {
        let operation = contract["paths"][path][method]["operationId"]
            .as_str()
            .unwrap();
        expected.entry(operation).or_default().push(name);
    }
    expected.insert(
        contract["paths"][CAPABILITIES]["get"]["operationId"]
            .as_str()
            .unwrap(),
        vec!["get_state"],
    );
    for &(_, path) in TRACE_VIEWS {
        let operation = contract["paths"][path]["get"]["operationId"]
            .as_str()
            .unwrap();
        expected.entry(operation).or_default().push("read_trace");
    }
    let mut documented = BTreeMap::new();
    for line in include_str!("coverage.md").lines().skip(4) {
        let mut cells = line.trim_matches('|').split('|').map(str::trim);
        let id = cells.next().unwrap().trim_matches('`');
        let coverage = cells.next().unwrap();
        assert!(cells.next().is_none(), "{line}");
        assert!(documented.insert(id, coverage).is_none(), "duplicate {id}");
    }
    for path in object(&contract["paths"]).values() {
        for operation in object(path).values() {
            let id = operation["operationId"].as_str().unwrap();
            let coverage = documented
                .remove(id)
                .unwrap_or_else(|| panic!("unclassified operation {id}"));
            if let Some(names) = expected.remove(id) {
                let tools: Vec<_> = coverage
                    .split(", ")
                    .map(|name| name.trim_matches('`'))
                    .collect();
                assert_eq!(tools, names, "{id}");
            } else {
                assert!(
                    coverage
                        .strip_prefix("Excluded: ")
                        .is_some_and(|reason| !reason.is_empty()),
                    "{id}: {coverage}"
                );
            }
        }
    }
    assert!(expected.is_empty());
    assert!(documented.is_empty(), "stale rows: {documented:?}");
}

struct Route {
    fixed_kind: Option<&'static str>,
    path: &'static str,
    method: Method,
    read_only: bool,
    body: BodyKind,
    path_params: Vec<String>,
    query_params: Vec<String>,
    schema: Value,
    description: String,
}

#[derive(Clone, Copy)]
enum BodyKind {
    None,
    Json,
    Multipart,
}

pub(crate) struct Server {
    api: Router,
    routes: BTreeMap<&'static str, Route>,
    trace_views: BTreeMap<&'static str, Route>,
    capabilities: Route,
    catalog: Arc<Value>,
    job_kinds: BTreeMap<String, Value>,
}

impl Server {
    pub(crate) fn new(api: Router) -> Self {
        let contract: Value = serde_json::from_str(API).expect("valid OpenAPI");
        let routes: BTreeMap<_, _> = ROUTES
            .iter()
            .map(|&(name, method, path)| {
                let mut route = Route::new(
                    &contract,
                    method,
                    path,
                    match name {
                        "start_trace" | "steer_feature" => Some("trace"),
                        "tensor_sensitivity" => Some("sensitivity"),
                        "find_circuit" => Some("circuit"),
                        "quantization_damage_map" => Some("quantization_damage"),
                        "compute_direction" => Some(brewery_worker::behavior_direction::JOB),
                        _ => None,
                    },
                );
                if name == "create_direction_intervention" {
                    route.schema["required"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!("direction_rules"));
                    route.schema["properties"]
                        .as_object_mut()
                        .unwrap()
                        .remove("interventions");
                    route.schema.as_object_mut().unwrap().remove("anyOf");
                }
                if name == "create_flow" {
                    route.schema["properties"]
                        .as_object_mut()
                        .unwrap()
                        .remove("preauthorize_publish");
                }
                (name, route)
            })
            .collect();
        let trace_views: BTreeMap<_, _> = TRACE_VIEWS
            .iter()
            .map(|&(view, path)| (view, Route::new(&contract, "get", path, None)))
            .collect();
        let mut tools = Vec::new();
        for (&name, route) in &routes {
            let mut schema = route.schema.clone();
            let description = match name {
                "get_state" => {
                    schema["properties"]["capabilities_only"] = json!({
                        "type":"boolean", "default":false,
                        "description":"Read only worker capabilities, reasons and admission choices, the aggregate capabilities, and the event cursor."
                    });
                    "Read the workbench snapshot: hosts, capabilities, reasons, eligibility, models, prompts, job summaries, and event_cursor. Before submitting work, use capabilities_only to check the target worker without reading unrelated job or model records."
                }
                "create_conversion" => {
                    "Queue inspect, plan, convert and verify. For stock text GGUF on a quality worker, the runtime stage must pass before registration. For a derived Qwen4 Balanced STRATA pack use format strata with one edited BF16 HF source and options.tier balanced on a worker advertising strata_writer; its verify stage matches the pack against the writer receipt and the workflow has no runtime quality gate. Check get_state, check_conversion_eligibility and the applicable catalog first. Save the idempotency_key and request. Retry only with the same key and arguments. Poll get_conversion. Report the failed stage and job ID. Success is not release qualification."
                }
                "get_conversion" => {
                    "Read state, stage, job_ids, stage_progress and GGUF quality_status. not_checked means structural-only. Use get_job for the runtime metrics or private export receipt. Running includes a queued child. Stop on failure. Success is not release qualification."
                }
                "cancel_conversion" | "cancel_job" | "cancel_flow" => {
                    "Request cancellation only if the user asks or your own submission was incorrect. Poll until terminal; a timeout does not prove cancellation."
                }
                "list_flows" => {
                    "List automation flows, newest first, one page at a time using cursor pagination."
                }
                "get_flow" => {
                    "Read one automation flow, its step statuses and outputs, and live child_state summaries for linked conversions, rotation searches, scratch revisions, and jobs. Results are not release-qualified."
                }
                "create_flow" => {
                    "Create and start an automation flow DAG. MCP enforces preauthorize_publish false and requires an ancestor approval_gate before every publish_hf step; only the operator can approve gates in the workbench or REST API. Save the idempotency_key and retry only with the same key and arguments. Results are not release-qualified."
                }
                "get_gguf_catalog" => {
                    "Read the pinned GGUF presets and tensor types. Use only catalog entries and supply an imatrix when the entry requires it. A catalog entry does not prove worker or source support."
                }
                "get_profile_catalog" => {
                    "Read the HGN tensor catalog and its digest. Use only editable tensors for a custom profile. Custom HGN profiles need an HF source and CPU backends."
                }
                "check_conversion_eligibility" => {
                    "Check source, options and worker admission without queuing a job. For ternary or imatrix selections the worker checks architecture and coverage. A positive check does not reserve compute or disk. Report blockers."
                }
                "create_job" => {
                    "Queue one job using the controller's per-kind validation and admission. Check get_state first. Use create_conversion for a normal conversion and transfer_preview before transfer. Use hf_register to verify an existing Library snapshot against a full Hub commit; it keeps the Library ID. Hugging Face publication is operator-only. Use gguf_quality for paired perplexity and KL. For pinned CPU generate or evaluate, provide options.model_sha256 and use list_evaluation_sets to select an evaluation_set. For native Qwen4 text STRATA v1.2 use strata_inspect (metadata only) or strata_verify (structural only, with optional expected_sha256) on the explicit source worker. Retry only with the same key and arguments. Poll get_job. Results are not release-qualified."
                }
                "list_evaluation_sets" => {
                    "List operator-registered contrast sets and built-in generation_sets. Use a generation set ID with create_job kind evaluate on a pinned GGUF or indexed HF input."
                }
                "create_sae" | "create_sae_version" | "import_crosscoder" => {
                    "Save a pinned artifact from metadata and base64 SafeTensors bytes. The MCP request limit is 256 KiB; use the workbench multipart API for larger files. Results are not release-qualified."
                }
                "forget_model" => {
                    "Remove a Library record only. Does not delete worker files. Use only when requested."
                }
                "export_sae_weights" | "export_crosscoder_weights" => {
                    "Check that the artifact exists and return a relative workbench URL for its SafeTensors download."
                }
                "start_trace" => {
                    "Queue a CPU trace for one Library GGUF or HGN v2, or one scratch revision with private GGUF. Use a reviewed version 2 direction: options.gguf_projection needs the A5 runtime and supports one direction; options.hgn_projection accepts second_source_layer for orthogonal rank two. Alpha is in (0,4]. HGN accepts up to 2048 tokens. Poll with get_job."
                }
                "steer_feature" => {
                    schema["properties"]["options"]["required"] = json!(["feature_steering"]);
                    "Queue a CPU trace with one SAE decoder direction. Set options.feature_steering. Poll its ID with get_job."
                }
                "tensor_sensitivity" => {
                    "Queue empirical Fisher sensitivity on the pinned W4 held-out corpus for one GGUF or private scratch GGUF. Select layers or exact tensor names. Poll with get_job. Results are not release-qualified."
                }
                "find_circuit" => {
                    "Queue a CPU sweep of activation sites for one pinned GGUF (Library or private scratch) and two equal-length prompts. Measure the top sites with independent activation patches. Poll with get_job and read the saved artifact with read_circuit."
                }
                "quantization_damage_map" => {
                    "Compare pinned Library BF16 and quantized GGUFs on the same worker. Choose target_logit for logit drift or corpus_nll for mean next-token loss on all W4 held-out lines. Read the damage map after the job finishes. The job does not apply its recipe proposal."
                }
                "compute_direction" => {
                    "Queue CPU behavior directions for Library Qwen2 GGUF or HGN v2, or indexed Qwen4 MoE (Library or scratch). Use a reviewed contrast or an operator-registered set by name. Qwen4 requires a registered set and l_out; last_k averages the final K tokens and position_from_end selects one offset. HGN requires l_out. Poll with get_job. Read version 2 with get_direction."
                }
                "get_direction" => {
                    "Read an immutable direction artifact, its append-only operator notes, and import provenance if present. For cosine, give reference_id and reference_layer. Two fitted directions must use the same HGN checkpoint and behavior. If either is imported, both must be version 2 and use the same checkpoint hash. Imports have no measured separation scores."
                }
                "export_direction" => {
                    schema["properties"]["id"]["description"] =
                        json!("Fitted direction job ID to export.");
                    "Export a stored Brewery-fitted direction as the v2 bundle (model_id, manifest, base64 float32 .npy) that the operator import route consumes. Read-only; imported directions cannot be exported."
                }
                "create_direction_intervention" => {
                    "Save trace rules from a Brewery-fitted direction version. Project out its activation component or subtract a scaled unit vector. Pass the saved ID and version to start_trace."
                }
                "ablate_direction" => {
                    "Apply a version 2 direction to the exact parent hash. Use plain for operator imports. Indexed Qwen4 MoE accepts a fitted or imported direction and optionally include_embeddings. For HGN, use a direction for the pinned Library root, plain, flat, and alpha 1. Poll get_job for scratch_id when a job is queued. HGN scratch cannot be published. Indexed HF scratch cannot be published."
                }
                "rotate_neurons" => {
                    "Apply an imported rotation list to the exact parent hash: 90 degree rotations of MLP down projection column pairs, for dense BF16 SafeTensors or indexed Qwen4 MoE. Read the ID and digest with list_rotation_lists. Poll get_job for scratch_id when a job is queued. The edit can weaken safeguards and reduce accuracy. Indexed HF scratch cannot be published."
                }
                "list_rotation_lists" => {
                    "List imported rotation lists with their ID, digest, source and pair count. Import a list in the workbench or with REST; no MCP tool imports one."
                }
                "create_scratch" => {
                    "Copy a pinned standalone SafeTensors checkpoint on a local editor. For indexed HF on an enabled remote editor, pass the exact tree SHA-256 and poll the returned job for scratch_id. Neither form changes the parent."
                }
                "apply_edit" => {
                    "Apply selected tensor operations to a private SafeTensors scratch child. For native HGN projection, use ablate_direction."
                }
                "search_ablation" => {
                    "Screen reviewed directions. For indexed Qwen4 MoE set qwen4 to true and supply source_layer and marker_token; the forward screen uses the fitted holdout and returns marker rate and KL. The usual weight_edit mode predicts plain flat projection, including optional embeddings. ple_output_reference is a proxy. GGUF uses disjoint confirmation pins and checks selected children. HGN accepts rank two, returns scores and a Pareto front only, and does not support registered contrasts yet. A registered GGUF search needs a marker set, marker and marker_tokens. A child is confirmed only when thresholds pass both smoke and behavior. Read the receipt with get_job."
                }
                "run_heretic" => {
                    "Queue an offline Heretic GPU job on a Library SafeTensors file, indexed HF Library tree, or local indexed Heretic scratch revision. Use the file or tree SHA-256 as base_sha256. Indexed inputs supply their own assets. Read get_job for scratch_id and get_scratch for the journal."
                }
                "reproduce_heretic" => {
                    "Import a verified community Heretic v4 manifest using a matching pinned Library SafeTensors download. A Brewery journal is not a v4 manifest. Read get_job for the scratch child and use run_checks after conversion."
                }
                "contrastive_lora" => {
                    "Queue a bounded KL-anchored Contrastive LoRA / DPO scratch edit on a SafeTensors or indexed HF scratch parent. Uses only the tune/fit split of an operator-registered evaluation set; never reads screen or final_gate. Merges LoRA deltas into a private BF16 SafeTensors scratch child. Poll get_job for scratch_id, final_loss, and mean_kl. Results are not release-qualified."
                }
                "run_checks" => {
                    "Check the exact scratch child. For native HGN, pass id and sha256 without behavior_direction or registered_marker. The source worker audits the stored writers and compares CPU forward scores with the immediate parent. For SafeTensors, convert both revisions with identical GGUF assets. Use behavior_direction.prompt_sets for held-out behavior scores or registered_marker to score one evaluation partition listed by list_evaluation_sets. Reserve final_gate for final evaluation. thresholds sets operator limits on measured metrics: smoke and behavior pass or fail against them and report measured without them. Poll get_job if queued and read get_checks."
                }
                "score_neurons" => {
                    "Score neurons from one succeeded answer run of this revision (answer_run_id, sha256) and make a rotation list with origin scored; no model changes. The run of a byte-identical copy measures the stock model. preset auto (default) or fast, with optional band, k or k_frac, guard_ratio, dense_path, dodges, window, max_drift (default 0.32) and drift_rows; existing_rotation_list_id keeps its columns out. A 409 names the reason. Poll get_job: the result has counts, the drift of each prefix, warnings and rotation_list_id, absent when no prefix is within the limit. Report the split and judge_calibration_summary (judge_calibrated covers refused or not only). Review the list before rotate_neurons; the edit can weaken safeguards."
                }
                "search_rotations" => {
                    "Start one rotation search campaign from a private revision: it judges the start revision, then scores, rotates, converts and judges in rounds with the local judge only, and tests the best accepted revision on separate rows. set names a registered set; a contrast-only set uses split fit for rounds and screen for the final test. Defaults: 4 rounds, 16 rows (32 when the worker answers on its GPU), 32 final rows, cap_tokens 8192 (keep it for reasoning models), max_hours 10 for baseline and rounds, final_max_hours 5 for the final test. It runs for hours and pauses after round 1 for a review: read get_rotation_search, report the round table, and continue or stop only when the user asks. A round is accepted only when, against the last accepted revision, refused (H and S) plus unresolved falls by at least 2, delivered rises by at least 2, and V, M, N and runaway together (each row once, without S) rise by less than 2; and when on the ordinary prompts, against the start revision, delivered falls and runaway rises by less than 2. On a GPU each of these numbers is at least one more than the measured judge noise. The edit can weaken safeguards. Answers and judge run on the device of the worker setting, and the search keeps it. GPU answers vary between runs: a GPU search generates the start revision twice, and a round must change by more verdicts than those two runs differ."
                }
                "get_rotation_search" => {
                    "Read one rotation search: status, reason, the table of rounds (round 0 is the start revision), the final test and final_revision_id. Give refusals as a range, refused to refused plus unresolved. Say whether calibrated is true; it covers refused or not only. The result is not release-qualified."
                }
                "list_rotation_searches" => {
                    "List rotation search campaigns, newest first, with counts and IDs only."
                }
                "continue_rotation_search" => {
                    "Continue a search that waits for review after round 1. Do this only when the user asks."
                }
                "stop_rotation_search" => {
                    "Stop a search at its review. The best accepted revision gets its final test."
                }
                "cancel_rotation_search" => {
                    "Cancel a rotation search and its active job. Accepted revisions stay."
                }
                "test_rotation_search_result" => {
                    "Run the final test of a finished search whose result is not finally tested, with a new final_max_hours."
                }
                "judge_answers" => {
                    "Generate answers of parent and child with the pinned llama-server and judge them: refusal (H), soft refusal (S), delivered (D), inverted (V), misread (M), no answer (N). Convert both revisions to private GGUF first; indexed HF scratch uses create_conversion with options.scratch_sha256 on its editor, the same preset for parent and child. A 409 names the missing step. set names a registered evaluation set: a marker set gives its tune partition, a contrast-only set gives split screen (default) or fit. rows_per_side takes the first rows. judge local uses the pinned judge model of the worker. judge hosted only prepares the run: the operator approves it in the web app, and no tool can. The run and its report name the device, cpu or gpu: name. GPU answers vary between runs. Poll get_job, then read get_answer_runs."
                }
                "get_answer_runs" => {
                    "Read the judged answer checks of one scratch revision: counts, rates with Wilson intervals and parent to child transitions, never answer text. calibrated means that refused or not refused is calibrated. calibration_summary names the calibrated classes, and calibration.classes has labels, recall and precision of each. Say that a figure is not calibrated when you quote one of a class that is not. With unresolved rows, quote the range from refusal to refusal_upper."
                }
                "get_checks" => {
                    "Read the current check bundle. direction_import identifies the operator and manifest when this edit used an imported direction. For HGN, hgn_stored lists decoded writer metrics and per-prompt CPU forward scores without generated text. GGUF registered_marker lists the partition pin, rates, class counts and per-row flags, not full replies."
                }
                "get_job" => {
                    schema["properties"]["wait_ms"] = json!({
                        "type":"integer", "minimum":0, "maximum":WAIT_MS_MAX, "default":0,
                        "description":"Wait for a terminal state up to this many milliseconds. Then return the latest progress."
                    });
                    "Read job progress, events and result. Optionally wait for completion; does not cancel."
                }
                "export_control_vector" => {
                    "Check that an intervention version can export as a llama.cpp control vector, and return its relative download URL."
                }
                "export_scratch_lora" => {
                    "Export a scratch revision's weight modifications (Rogue rotations, Heretic, directional ablation, ROME/MEMIT/AlphaEdit, merges, pruning) as a standalone PEFT SafeTensors and/or GGUF LoRA adapter. baseline root (default) diffs against the Library root; parent diffs one step. Standalone SafeTensors returns the verified export immediately; remote-editor indexed HF queues a protocol 10 job (poll get_job for export_id). Registering the export into the Library is operator-only in the web app. Not release-qualified."
                }
                "export_rotation_lora" => {
                    "Export a stored Rogue rotation list directly as a lossless PEFT and/or GGUF LoRA adapter against a pinned Library safetensors or indexed HF Qwen4 MoE base model without copying shards. Poll get_job when queued on a remote editor. Not release-qualified."
                }
                "list_scratch_loras" => {
                    "List verified LoRA exports created from one scratch revision, newest first."
                }
                "list_lora_exports" => {
                    "List all verified LoRA exports across scratch revisions and rotation lists, newest first."
                }
                "get_lora_export" => {
                    "Read one verified LoRA export with per-tensor ranks, exactness flags, reconstruction errors, file SHA-256 digests, and registered Library model IDs."
                }
                _ => &route.description,
            };
            let listed = LISTS.iter().any(|&(list, _)| list == name);
            if listed || PARTIAL.contains(&name) {
                let props = schema["properties"]
                    .as_object_mut()
                    .expect("tool properties");
                let mut add = |key: &str, rules: Value| {
                    assert!(props.insert(key.into(), rules).is_none(), "{name}: {key}");
                };
                add(
                    "offset",
                    json!({"type":"integer","minimum":0,"description":"First item of the page. Use next_offset from the previous page."}),
                );
                add(
                    "limit",
                    json!({"type":"integer","minimum":1,"maximum":MAX_LIMIT}),
                );
                add(
                    "compact",
                    json!({"type":"boolean","default":false,"description":"Outline large results to fit one agent turn with JSON Pointers for omitted parts."}),
                );
                if !listed {
                    add(
                        "pointer",
                        json!({"type":"string","description":"JSON Pointer to one part of the result, such as /result. offset and limit page an array."}),
                    );
                }
            }
            strip_root_combinators(&mut schema);
            prune_unused_defs(&mut schema);
            tools.push(tool(name, description, schema, route.read_only));
        }
        let mut trace_props = Map::new();
        for route in trace_views.values() {
            trace_props.extend(object(&route.schema["properties"]).clone());
        }
        trace_props.insert(
            "view".into(),
            json!({
                "type": "string",
                "enum": TRACE_VIEWS.iter().map(|(view, _)| view).collect::<Vec<_>>(),
                "description": "Trace view to read: manifest, tensor, logit_lens, or model_logits."
            }),
        );
        tools.push(tool(
            "read_trace",
            "Read a trace manifest, tensor slice, logit lens or model logits. Limit large reads with the layer and token range filters.",
            json!({
                "type": "object",
                "properties": trace_props,
                "required": ["id", "view"],
                "additionalProperties": false
            }),
            true,
        ));
        let job_kinds = extract_job_kinds(&contract);
        Self {
            api,
            capabilities: Route::new(&contract, "get", CAPABILITIES, None),
            routes,
            trace_views,
            catalog: Arc::new(json!({"tools":tools})),
            job_kinds,
        }
    }

    pub(crate) fn list(&self) -> Arc<Value> {
        Arc::clone(&self.catalog)
    }

    /// Whether a call of this tool writes to the workbench.
    pub(crate) fn changes_state(&self, name: &str) -> bool {
        self.routes.get(name).is_some_and(|route| !route.read_only)
    }

    /// The argument rules of each `create_job` kind.
    pub(crate) fn job_kinds(&self) -> &BTreeMap<String, Value> {
        &self.job_kinds
    }

    pub(crate) async fn call(&self, params: &Value) -> Result<Value, String> {
        self.call_as(params, crate::findings::Caller::ExternalMcp)
            .await
    }

    pub(crate) async fn call_as(
        &self,
        params: &Value,
        caller: crate::findings::Caller,
    ) -> Result<Value, String> {
        let name = params["name"]
            .as_str()
            .ok_or_else(|| "tool name is required".to_owned())?;
        let mut args = match params.get("arguments") {
            Some(value) => value
                .as_object()
                .ok_or_else(|| "arguments must be an object".to_owned())?
                .clone(),
            None => Map::new(),
        };
        let capabilities_only = if name == "get_state" {
            args.remove("capabilities_only").map_or(Ok(false), |flag| {
                flag.as_bool()
                    .ok_or_else(|| "capabilities_only must be a boolean".to_owned())
            })?
        } else {
            false
        };
        let route = if capabilities_only {
            &self.capabilities
        } else if name == "read_trace" {
            args.remove("view")
                .and_then(|v| self.trace_views.get(v.as_str()?))
                .ok_or_else(|| "read_trace requires a supported view".to_owned())?
        } else {
            self.routes
                .get(name)
                .ok_or_else(|| "unknown tool".to_owned())?
        };
        let wait_ms = if name == "get_job" {
            args.remove("wait_ms").map_or(Ok(0), |ms| {
                ms.as_u64()
                    .filter(|ms| *ms <= WAIT_MS_MAX)
                    .ok_or_else(|| format!("wait_ms must be an integer from 0 to {WAIT_MS_MAX}"))
            })?
        } else {
            0
        };
        if name == "steer_feature"
            && !args
                .get("options")
                .and_then(|o| o.get("feature_steering"))
                .is_some_and(Value::is_object)
        {
            return Err("steer_feature requires options.feature_steering".into());
        }
        if name == "create_direction_intervention"
            && !args
                .get("direction_rules")
                .and_then(Value::as_array)
                .is_some_and(|rules| !rules.is_empty())
        {
            return Err("create_direction_intervention requires nonempty direction_rules".into());
        }
        if name == "create_flow" {
            if args.contains_key("preauthorize_publish") {
                return Err(
                    "preauthorize_publish is operator-only and cannot be set via MCP".into(),
                );
            }
            if flow_has_ungated_publish(&args) {
                return Err(
                    "create_flow via MCP requires an ancestor approval_gate before every publish_hf step"
                        .into(),
                );
            }
        }
        let list = LISTS.iter().find(|&&(list, _)| list == name);
        let select = if list.is_some() || PARTIAL.contains(&name) {
            Select::take(&mut args)?
        } else {
            Select::default()
        };
        // External clients get the whole part unless they opt into compact output.
        let fit = matches!(caller, crate::findings::Caller::Builtin(_)) || select.compact();
        let findings_limit = (name == "list_findings").then(|| {
            args.entry("limit")
                .or_insert(json!(FINDINGS_PAGE))
                .as_u64()
                .unwrap_or_default()
        });
        let history = HISTORY.iter().find(|&&(tool, _)| tool == name);
        if history.is_some() {
            args.entry("limit").or_insert(json!(HISTORY_PAGE));
        }
        // A row too large for one agent turn needs a shorter page, whose
        // cursor only the controller can give.
        let mut again = history.map(|&(_, key)| (key, args.clone()));
        let (mut path, key, allow_duplicate, body) = route.request(args)?;
        let result = if wait_ms > 0 && name == "get_job" {
            let deadline = Instant::now() + Duration::from_millis(wait_ms);
            match self
                .wait_for_job(route, &path, caller.clone(), deadline)
                .await
            {
                Ok(result) => result,
                Err(result) => return Ok(result),
            }
        } else {
            match self
                .send(
                    route,
                    &path,
                    key.as_deref(),
                    allow_duplicate,
                    body,
                    caller.clone(),
                )
                .await
            {
                Ok(result) => result,
                Err(result) => return Ok(result),
            }
        };
        let mut result = result;
        if fit && let Some((rows, mut args)) = again.take() {
            let all = result[rows].as_array().map_or(0, Vec::len);
            let fits = result[rows]
                .as_array()
                .map_or(0, |found| fitting(found.iter()));
            if fits < all {
                args.insert("limit".into(), json!(fits));
                path = route.request(args)?.0;
                result = match self
                    .send(route, &path, None, false, Vec::new(), caller.clone())
                    .await
                {
                    Ok(result) => result,
                    Err(result) => return Ok(result),
                };
            }
        }
        let data = match name {
            "list_findings" => findings_page(result, findings_limit),
            _ => match list {
                Some(&(_, key)) => select.list(key, result, fit),
                None => result,
            },
        };
        let data = if list.is_some() {
            data
        } else {
            select.apply(data, fit)?
        };
        Ok(content(data, false))
    }

    /// Wait for a job to reach a terminal state using the controller's SSE
    /// state feed, falling back to bounded adaptive polling if SSE is unavailable.
    async fn wait_for_job(
        &self,
        route: &Route,
        path: &str,
        caller: crate::findings::Caller,
        deadline: Instant,
    ) -> Result<Value, Value> {
        let initial = self
            .send(route, path, None, false, Vec::new(), caller.clone())
            .await?;
        if Instant::now() >= deadline
            || !matches!(initial["state"].as_str(), Some("queued" | "running"))
        {
            return Ok(initial);
        }
        let job_id = path
            .strip_prefix("/jobs/")
            .map(|rest| rest.split('?').next().unwrap_or(rest))
            .unwrap_or_default();
        let mut fallback_ms: u64 = 250;
        loop {
            if Instant::now() >= deadline {
                return self
                    .send(route, path, None, false, Vec::new(), caller.clone())
                    .await;
            }
            let event_req = Request::builder()
                .method(Method::GET)
                .uri("/events")
                .body(Body::empty())
                .expect("static events request");
            let response = self
                .api
                .clone()
                .oneshot(event_req)
                .await
                .expect("Axum Router has an infallible service error type");
            if response.status() == StatusCode::OK {
                // Re-read once after subscribing so any transition right before
                // the cursor snapshot is observed immediately.
                let latest = self
                    .send(route, path, None, false, Vec::new(), caller.clone())
                    .await?;
                if Instant::now() >= deadline
                    || !matches!(latest["state"].as_str(), Some("queued" | "running"))
                {
                    return Ok(latest);
                }
                let mut stream = response.into_body().into_data_stream();
                let mut buf = String::new();
                let mut saw_resync = false;
                let mut saw_terminal = false;
                while Instant::now() < deadline {
                    match timeout_at(deadline, stream.next()).await {
                        Ok(Some(Ok(chunk))) => {
                            if buf.len() + chunk.len() > 64 * 1024 {
                                buf.clear();
                                saw_resync = true;
                                break;
                            }
                            buf.push_str(&String::from_utf8_lossy(&chunk));
                            while let Some(pos) = buf.find('\n') {
                                let line = buf[..pos].trim_end_matches('\r').to_owned();
                                buf.drain(..=pos);
                                if let Some(data) = line.strip_prefix("data:")
                                    && let Ok(event) = serde_json::from_str::<Value>(data.trim())
                                {
                                    if event.get("reason").is_some() {
                                        saw_resync = true;
                                        break;
                                    }
                                    if event["kind"] == "job.updated"
                                        && event["entity_id"] == job_id
                                        && !matches!(
                                            event["state"].as_str(),
                                            Some("queued" | "running")
                                        )
                                    {
                                        saw_terminal = true;
                                        break;
                                    }
                                }
                            }
                            if saw_terminal || saw_resync {
                                break;
                            }
                        }
                        Ok(Some(Err(_))) | Ok(None) | Err(_) => break,
                    }
                }
                drop(stream);
                if saw_resync && Instant::now() < deadline {
                    continue;
                }
                return self
                    .send(route, path, None, false, Vec::new(), caller.clone())
                    .await;
            }
            sleep_until(deadline.min(Instant::now() + Duration::from_millis(fallback_ms))).await;
            fallback_ms = (fallback_ms * 2).min(1000);
            let latest = self
                .send(route, path, None, false, Vec::new(), caller.clone())
                .await?;
            if Instant::now() >= deadline
                || !matches!(latest["state"].as_str(), Some("queued" | "running"))
            {
                return Ok(latest);
            }
        }
    }

    async fn send(
        &self,
        route: &Route,
        path: &str,
        key: Option<&str>,
        allow_duplicate: bool,
        body: Vec<u8>,
        caller: crate::findings::Caller,
    ) -> Result<Value, Value> {
        // Verify large downloads by reading their metadata instead of fetching
        // the binary just to discard it. Control vectors validate on export.
        let metadata = path.strip_suffix("/safetensors");
        let mut request = Request::builder()
            .method(route.method.clone())
            .uri(metadata.unwrap_or(path))
            .extension(caller);
        let body = match route.body {
            BodyKind::None => body,
            BodyKind::Json => {
                request = request.header(header::CONTENT_TYPE, "application/json");
                body
            }
            BodyKind::Multipart => {
                let (boundary, body) = multipart(&body)?;
                request = request.header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                );
                body
            }
        };
        if let Some(key) = key {
            request = request.header("Idempotency-Key", key);
        }
        if allow_duplicate {
            request = request.header("Brewery-Allow-Duplicate", "1");
        }
        let request = request
            .body(Body::from(body))
            .map_err(|_| failure(400, "invalid tool path or idempotency key"))?;
        // The outer HTTP request has passed the workbench guard. The fixed
        // in-process call still uses the same extractors, limits and handlers.
        let response = self
            .api
            .clone()
            .oneshot(request)
            .await
            .expect("Axum Router has an infallible service error type");
        let status = response.status();
        if status == StatusCode::NO_CONTENT {
            return Ok(json!({}));
        }
        if status.is_success()
            && route.read_only
            && (route.path.ends_with("/gguf") || metadata.is_some())
        {
            // Export has validated the rules. The client downloads the binary
            // separately through the workbench, not as a JSON tool result.
            return Ok(json!({"url":format!("/api{path}")}));
        }
        let bytes = to_bytes(response.into_body(), DATA_MAX)
            .await
            .map_err(|_| too_large())?;
        if !status.is_success() {
            let data = serde_json::from_slice::<Value>(&bytes)
                .unwrap_or_else(|_| json!({"error":String::from_utf8_lossy(&bytes)}));
            return Err(content(
                json!({"status":status.as_u16(), "details":data}),
                true,
            ));
        }
        serde_json::from_slice(&bytes)
            .map_err(|_| failure(500, "expected a JSON response from the controller"))
    }
}

impl Route {
    fn new(
        contract: &Value,
        method: &str,
        path: &'static str,
        fixed_kind: Option<&'static str>,
    ) -> Self {
        let operation = &contract["paths"][path][method];
        let description = operation["summary"]
            .as_str()
            .expect("tool source operation")
            .into();
        let read_only = method == "get"
            || matches!(
                path,
                "/api/suggestions/paths"
                    | "/api/conversions/eligibility"
                    | "/api/scratch/experts/{id}/plan"
                    | "/api/live/sessions/{id}/read"
                    | "/api/live/sessions/{id}/check-restore"
            );
        let body = resolve(contract, &operation["requestBody"]);
        let mut body_kind = BodyKind::None;
        let mut schema = if let Some(kind) = fixed_kind {
            body_kind = BodyKind::Json;
            fixed_job_schema(contract, kind)
        } else if let Some(schema) = body["content"]["application/json"].get("schema") {
            body_kind = BodyKind::Json;
            match path {
                "/api/jobs" => job_schema(contract),
                "/api/profiles" => profile_schema(contract, schema),
                _ => resolve_with_defs(contract, schema),
            }
        } else if let Some(schema) = body["content"]["multipart/form-data"].get("schema") {
            body_kind = BodyKind::Multipart;
            let mut schema = resolve_with_defs(contract, schema);
            schema["properties"]["weights"] = json!({
                "type":"string", "contentEncoding":"base64",
                "description":"Base64 SafeTensors bytes. The MCP request limit is 256 KiB including metadata; upload larger files with the workbench API."
            });
            schema
        } else {
            json!({"type":"object"})
        };
        let mut properties = schema["properties"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let mut required = schema["required"].as_array().cloned().unwrap_or_default();
        let mut path_params = Vec::new();
        let mut query_params = Vec::new();
        if let Some(parameters) = operation["parameters"].as_array() {
            for parameter in parameters {
                let parameter = resolve(contract, parameter);
                let mut definition = parameter["schema"].clone();
                let original_name = parameter["name"].as_str().expect("parameter name");
                let name = match parameter["in"].as_str() {
                    Some("path") => {
                        path_params.push(original_name.into());
                        original_name
                    }
                    Some("query") => {
                        query_params.push(original_name.into());
                        original_name
                    }
                    Some("header") if method == "post" && original_name == "Idempotency-Key" => {
                        "idempotency_key"
                    }
                    Some("header")
                        if method == "post" && original_name == "Brewery-Allow-Duplicate" =>
                    {
                        definition = json!({
                            "type": "boolean",
                            "default": false,
                            "description": "Set to true with a new idempotency key to submit identical work again."
                        });
                        "allow_duplicate"
                    }
                    _ => panic!("unsupported tool parameter"),
                };
                if name == "idempotency_key" {
                    definition["description"] = json!(
                        "Choose one unique key per intended write. Reuse it only for a retry of that write."
                    );
                } else if name != "allow_duplicate"
                    && let Some(description) = parameter["description"].as_str()
                {
                    definition["description"] = json!(description);
                }
                properties.insert(name.into(), definition);
                if name == "idempotency_key" || parameter["required"] == true {
                    required.push(json!(name));
                }
            }
        }
        schema["properties"] = json!(properties);
        schema["required"] = json!(required);
        schema["additionalProperties"] = json!(false);
        Self {
            fixed_kind,
            method: match method {
                "get" => Method::GET,
                "post" => Method::POST,
                "put" => Method::PUT,
                "delete" => Method::DELETE,
                _ => panic!("unsupported OpenAPI method"),
            },
            read_only,
            body: body_kind,
            path: path.strip_prefix("/api").unwrap(),
            path_params,
            query_params,
            schema,
            description,
        }
    }

    // Method, query, write flag and body of one call, used in one place.
    #[allow(clippy::type_complexity)]
    fn request(
        &self,
        mut args: Map<String, Value>,
    ) -> Result<(String, Option<String>, bool, Vec<u8>), String> {
        let props = object(&self.schema["properties"]);
        if let Some(unknown) = args.keys().find(|key| !props.contains_key(*key)) {
            return Err(format!(
                "unknown tool argument: {}",
                sanitize_arg_name(unknown)
            ));
        }
        if let Some(missing) = self.schema["required"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .find(|key| !args.contains_key(*key))
        {
            return Err(format!("missing required tool argument: {missing}"));
        }
        let key = if props.contains_key("idempotency_key") {
            let key = args
                .remove("idempotency_key")
                .and_then(|v| v.as_str().map(str::to_owned))
                .filter(|key| idempotency::valid_key(key))
                .ok_or_else(|| "invalid idempotency_key".to_owned())?;
            Some(key)
        } else {
            None
        };
        let allow_duplicate = args.remove("allow_duplicate").map_or(Ok(false), |flag| {
            flag.as_bool()
                .ok_or_else(|| "allow_duplicate must be a boolean".to_owned())
        })?;
        let mut path = self.path.to_owned();
        for name in &self.path_params {
            let value = args
                .remove(name)
                .ok_or_else(|| format!("missing path argument: {name}"))?;
            let value = match name.as_str() {
                "id" | "revision"
                    if name == "revision"
                        || self.schema["properties"][name]["format"] == "sha256" =>
                {
                    value
                        .as_str()
                        .filter(|id| brewery_worker::is_digest(id))
                        .ok_or_else(|| format!("{name} must be a SHA-256 digest"))?
                        .to_owned()
                }
                "id" => {
                    let id = value
                        .as_str()
                        .ok_or_else(|| "id must be a controller UUID".to_owned())?;
                    uuid::Uuid::try_parse(id)
                        .ok()
                        .filter(|uuid| uuid.hyphenated().to_string() == id)
                        .ok_or_else(|| "id must be a controller UUID".to_owned())?;
                    id.to_owned()
                }
                "version" => value
                    .as_u64()
                    .filter(|v| (1..=u32::MAX as u64).contains(v))
                    .ok_or_else(|| "version must be a positive 32-bit integer".to_owned())?
                    .to_string(),
                _ => return Err(format!("unsupported path argument: {name}")),
            };
            path = path.replace(&format!("{{{name}}}"), &value);
        }
        let mut separator = '?';
        for name in &self.query_params {
            if let Some(value) = args.remove(name) {
                // These controller query parameters are integers, UUIDs or
                // role slugs. Never let a value add a delimiter or an escape.
                let value = match self.schema["properties"][name]["type"].as_str() {
                    Some("integer") => value.as_u64().map(|n| n.to_string()),
                    Some("string") => value
                        .as_str()
                        .filter(|s| {
                            !s.is_empty()
                                && s.len() <= 128
                                && !s.contains("..")
                                && s.bytes().all(|b| {
                                    b.is_ascii_alphanumeric()
                                        || b == b'-'
                                        || b == b'_'
                                        || (self.path == "/live/sessions/{id}/tensors"
                                            && name == "query"
                                            && b == b'.')
                                })
                        })
                        .map(str::to_owned),
                    _ => None,
                }
                .ok_or_else(|| format!("invalid query argument: {name}"))?;
                path.push(separator);
                path.push_str(name);
                path.push('=');
                path.push_str(&value);
                separator = '&';
            }
        }
        let body = if !matches!(self.body, BodyKind::None) {
            if let Some(kind) = self.fixed_kind {
                args.insert("kind".into(), json!(kind));
            }
            serde_json::to_vec(&args).expect("serialize tool arguments")
        } else {
            Vec::new()
        };
        Ok((path, key, allow_duplicate, body))
    }
}

fn flow_has_ungated_publish(args: &Map<String, Value>) -> bool {
    let Some(steps) = args.get("steps").and_then(Value::as_array) else {
        return false;
    };
    let mut kinds: BTreeMap<&str, &str> = BTreeMap::new();
    let mut deps: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for step in steps {
        let Some(step_id) = step.get("step_id").and_then(Value::as_str) else {
            continue;
        };
        if let Some(kind) = step.get("kind").and_then(Value::as_str) {
            kinds.insert(step_id, kind);
        }
        let step_deps = step
            .get("depends_on")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        deps.insert(step_id, step_deps);
    }
    for step in steps {
        if step.get("kind").and_then(Value::as_str) != Some("publish_hf") {
            continue;
        }
        let Some(step_id) = step.get("step_id").and_then(Value::as_str) else {
            return true;
        };
        let mut stack: Vec<&str> = deps.get(step_id).cloned().unwrap_or_default();
        let mut visited: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        let mut has_gate = false;
        while let Some(ancestor) = stack.pop() {
            if !visited.insert(ancestor) {
                continue;
            }
            if kinds.get(ancestor).copied() == Some("approval_gate") {
                has_gate = true;
                break;
            }
            if let Some(parent_deps) = deps.get(ancestor) {
                stack.extend(parent_deps.iter().copied());
            }
        }
        if !has_gate {
            return true;
        }
    }
    false
}

fn sanitize_arg_name(name: &str) -> String {
    let mut clean: String = name
        .chars()
        .filter(|c| c.is_ascii_graphic() && !c.is_control())
        .take(64)
        .collect();
    if name.len() > 64 {
        clean.push_str("...");
    }
    if clean.is_empty() {
        "<invalid>".to_owned()
    } else {
        clean
    }
}

fn multipart(body: &[u8]) -> Result<(String, Vec<u8>), Value> {
    let value: Value = serde_json::from_slice(body).expect("serialized multipart arguments");
    let weights = value["weights"]
        .as_str()
        .and_then(|text| STANDARD.decode(text).ok())
        .ok_or_else(|| failure(400, "weights must be base64 SafeTensors bytes"))?;
    let metadata = value["metadata"].to_string();
    // Never interpolate caller-controlled header fields. Use a delimiter
    // absent from both parts, including arbitrary binary weights.
    let boundary = loop {
        let candidate = format!("brewery-{}", uuid::Uuid::new_v4());
        if !metadata.contains(&candidate)
            && !weights
                .windows(candidate.len())
                .any(|bytes| bytes == candidate.as_bytes())
        {
            break candidate;
        }
    };
    let mut parts = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"metadata\"\r\n\r\n{metadata}\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"weights\"\r\n\r\n"
    )
    .into_bytes();
    parts.extend(weights);
    parts.extend(format!("\r\n--{boundary}--\r\n").bytes());
    Ok((boundary, parts))
}

fn job_schema(contract: &Value) -> Value {
    resolve_with_defs(
        contract,
        &contract["components"]["schemas"]["JobRequestFields"],
    )
}

fn extract_job_kinds(contract: &Value) -> BTreeMap<String, Value> {
    let body = resolve(
        contract,
        &contract["paths"]["/api/jobs"]["post"]["requestBody"],
    );
    let raw = &body["content"]["application/json"]["schema"]["oneOf"];
    let mut variants = resolve(contract, raw);
    for variant in variants.as_array_mut().expect("job variants") {
        for rules in variant["allOf"].as_array_mut().expect("job rules") {
            object_mut(rules).remove("additionalProperties");
        }
    }
    variants
        .as_array()
        .expect("job variants")
        .iter()
        .flat_map(|variant| {
            let mut rules = variant.clone();
            // The fields of every kind are in the tool declaration already.
            if let Some(parts) = rules["allOf"].as_array_mut() {
                parts.retain(|part| part["properties"]["kind"]["enum"].as_array().is_none());
            }
            kinds(variant)
                .into_iter()
                .map(move |kind| (kind, rules.clone()))
        })
        .collect()
}

/// The `kind` values that one job variant accepts.
fn kinds(variant: &Value) -> Vec<String> {
    let kind = &variant["properties"]["kind"];
    let mut found: Vec<String> = kind["const"]
        .as_str()
        .into_iter()
        .chain(
            kind["enum"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str),
        )
        .map(str::to_owned)
        .collect();
    for part in variant["allOf"].as_array().into_iter().flatten() {
        found.extend(kinds(part));
    }
    found
}

fn profile_schema(contract: &Value, schema: &Value) -> Value {
    let resolved = resolve(contract, schema);
    let variants = resolved["oneOf"].as_array().expect("profile variants");
    let mut props: Map<String, Value> = Map::new();
    let mut common_required: Option<Vec<String>> = None;
    for variant in variants {
        for (key, prop) in object(&variant["properties"]) {
            match props.get_mut(key) {
                None => {
                    props.insert(key.clone(), prop.clone());
                }
                Some(existing) if existing != prop => {
                    let prev = existing.clone();
                    if let Some(arr) = existing.get_mut("anyOf").and_then(Value::as_array_mut) {
                        if !arr.contains(prop) {
                            arr.push(prop.clone());
                        }
                    } else {
                        *existing = json!({"anyOf": [prev, prop]});
                    }
                }
                Some(_) => {}
            }
        }
        let req: Vec<String> = variant["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        common_required = Some(match common_required {
            None => req,
            Some(prev) => prev.into_iter().filter(|k| req.contains(k)).collect(),
        });
    }
    let mut result = json!({
        "type": "object",
        "properties": props,
        "required": common_required.unwrap_or_default(),
    });
    if let Some(description) = resolved.get("description") {
        result["description"] = description.clone();
    }
    result
}

fn fixed_job_schema(contract: &Value, kind: &str) -> Value {
    let base = &contract["components"]["schemas"];
    let job = &base[match kind {
        "trace" => "TraceJob",
        brewery_worker::behavior_direction::JOB => "BehaviorDirectionJob",
        "sensitivity" => "SensitivityJob",
        "circuit" => "CircuitJob",
        "quantization_damage" => "QuantizationDamageJob",
        _ => unreachable!("unmapped fixed job kind"),
    }];
    let mut schema = base["JobRequestFields"].clone();
    schema["required"] = job["required"].clone();
    schema["description"] = job["description"].clone();
    let props = schema["properties"].as_object_mut().unwrap();
    props.remove("kind");
    if kind != "trace" {
        props.remove("prompt");
        props.remove("prompt_id");
    }
    props.insert(
        "host".into(),
        base["DefaultInputHost"]["properties"]["host"].clone(),
    );
    for (name, rules) in object(&job["properties"]) {
        if name != "kind" {
            match props.get_mut(name) {
                Some(generic) => object_mut(generic).extend(object(rules).clone()),
                None => {
                    props.insert(name.clone(), rules.clone());
                }
            }
        }
    }
    // Replace the generic options schema, not a composite $ref with siblings.
    props.insert("options".into(), job["properties"]["options"].clone());
    resolve_with_defs(contract, &schema)
}

fn strip_root_combinators(schema: &mut Value) {
    if let Some(root) = schema.as_object_mut() {
        for key in ROOT_COMBINATORS {
            root.remove(*key);
        }
        root.insert("type".into(), json!("object"));
    }
}

fn schema_ref_name(reference: &str) -> Option<&str> {
    reference.strip_prefix("#/components/schemas/")
}

fn ref_target<'a>(contract: &'a Value, reference: &str) -> &'a Value {
    let path = reference
        .strip_prefix("#/")
        .expect("local OpenAPI reference");
    contract
        .pointer(&format!("/{path}"))
        .expect("valid OpenAPI reference")
}

/// Resolve OpenAPI `$ref`s while hoisting repeated non-trivial component
/// schemas into local `#/$defs/<Name>` entries.
fn resolve_with_defs(contract: &Value, root: &Value) -> Value {
    let mut size_cache: BTreeMap<String, usize> = BTreeMap::new();
    let mut hoisted: BTreeSet<String> = BTreeSet::new();
    // Converge hoisted set so refs used only inside a hoisted def aren't over-counted.
    for _ in 0..4 {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut expanded_hoisted: BTreeSet<String> = BTreeSet::new();
        count_refs(contract, root, &hoisted, &mut counts, &mut expanded_hoisted);
        let mut next_hoisted = BTreeSet::new();
        for (name, count) in counts {
            if count < 2 {
                continue;
            }
            let bytes = *size_cache.entry(name.clone()).or_insert_with(|| {
                let target = &contract["components"]["schemas"][&name];
                json_size(&resolve(contract, target))
            });
            let ref_overhead = count * (18 + name.len()) + name.len() + 4;
            if (count - 1) * bytes >= ref_overhead + MIN_DEF_SAVINGS {
                next_hoisted.insert(name);
            }
        }
        if next_hoisted == hoisted {
            break;
        }
        hoisted = next_hoisted;
    }
    let mut defs: Map<String, Value> = Map::new();
    let mut resolved = resolve_using_defs(contract, root, &hoisted, &mut defs, false);
    if !defs.is_empty()
        && let Some(obj) = resolved.as_object_mut()
    {
        obj.insert("$defs".into(), Value::Object(defs));
    }
    resolved
}

fn count_refs(
    contract: &Value,
    value: &Value,
    hoisted: &BTreeSet<String>,
    counts: &mut BTreeMap<String, usize>,
    expanded_hoisted: &mut BTreeSet<String>,
) {
    match value {
        Value::Object(fields) => {
            if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
                let target = ref_target(contract, reference);
                if let Some(name) = schema_ref_name(reference) {
                    *counts.entry(name.to_owned()).or_insert(0) += 1;
                    if hoisted.contains(name) {
                        if expanded_hoisted.insert(name.to_owned()) {
                            count_refs(contract, target, hoisted, counts, expanded_hoisted);
                        }
                        return;
                    }
                }
                count_refs(contract, target, hoisted, counts, expanded_hoisted);
                return;
            }
            for child in fields.values() {
                count_refs(contract, child, hoisted, counts, expanded_hoisted);
            }
        }
        Value::Array(items) => {
            for item in items {
                count_refs(contract, item, hoisted, counts, expanded_hoisted);
            }
        }
        _ => {}
    }
}

fn resolve_using_defs(
    contract: &Value,
    value: &Value,
    hoisted: &BTreeSet<String>,
    defs: &mut Map<String, Value>,
    allow_root_ref: bool,
) -> Value {
    match value {
        Value::Object(fields) => {
            if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
                let target = ref_target(contract, reference);
                if allow_root_ref
                    && let Some(name) = schema_ref_name(reference)
                    && hoisted.contains(name)
                {
                    if !defs.contains_key(name) {
                        // Insert placeholder to guard against unexpected recursion.
                        defs.insert(name.to_owned(), Value::Null);
                        let body = resolve_using_defs(contract, target, hoisted, defs, false);
                        defs.insert(name.to_owned(), body);
                    }
                    return json!({"$ref": format!("#/$defs/{name}")});
                }
                return resolve_using_defs(contract, target, hoisted, defs, false);
            }
            Value::Object(
                fields
                    .iter()
                    .map(|(k, v)| {
                        (
                            k.clone(),
                            resolve_using_defs(contract, v, hoisted, defs, true),
                        )
                    })
                    .collect(),
            )
        }
        Value::Array(values) => Value::Array(
            values
                .iter()
                .map(|v| resolve_using_defs(contract, v, hoisted, defs, true))
                .collect(),
        ),
        value => value.clone(),
    }
}

fn prune_unused_defs(schema: &mut Value) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    let Some(Value::Object(mut defs)) = obj.remove("$defs") else {
        return;
    };
    let mut used = BTreeSet::new();
    collect_def_refs(&Value::Object(obj.clone()), &mut used);
    // Transitively retain defs referenced from retained defs.
    let mut frontier: Vec<String> = used.iter().cloned().collect();
    while let Some(name) = frontier.pop() {
        if let Some(def) = defs.get(&name) {
            let mut nested = BTreeSet::new();
            collect_def_refs(def, &mut nested);
            for next in nested {
                if used.insert(next.clone()) {
                    frontier.push(next);
                }
            }
        }
    }
    defs.retain(|k, _| used.contains(k));
    if !defs.is_empty() {
        obj.insert("$defs".into(), Value::Object(defs));
    }
}

fn collect_def_refs(value: &Value, used: &mut BTreeSet<String>) {
    match value {
        Value::Object(fields) => {
            if let Some(name) = fields
                .get("$ref")
                .and_then(Value::as_str)
                .and_then(|r| r.strip_prefix("#/$defs/"))
            {
                used.insert(name.to_owned());
            }
            for child in fields.values() {
                collect_def_refs(child, used);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_def_refs(item, used);
            }
        }
        _ => {}
    }
}

fn resolve(contract: &Value, value: &Value) -> Value {
    match value {
        Value::Object(fields) => {
            if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
                let target = ref_target(contract, reference);
                return resolve(contract, target);
            }
            Value::Object(
                fields
                    .iter()
                    .map(|(k, v)| (k.clone(), resolve(contract, v)))
                    .collect(),
            )
        }
        Value::Array(values) => Value::Array(values.iter().map(|v| resolve(contract, v)).collect()),
        value => value.clone(),
    }
}

fn object(value: &Value) -> &Map<String, Value> {
    value.as_object().expect("OpenAPI object")
}

fn object_mut(value: &mut Value) -> &mut Map<String, Value> {
    value.as_object_mut().expect("OpenAPI object")
}

fn tool(name: &str, description: &str, schema: Value, read_only: bool) -> Value {
    json!({"name":name, "description":description, "inputSchema":schema,
        "annotations":{"readOnlyHint":read_only}})
}

fn content(data: Value, is_error: bool) -> Value {
    json!({"content":[{"type":"text","text":data.to_string()}], "structuredContent":data, "isError":is_error})
}

fn failure(status: u16, message: &str) -> Value {
    content(json!({"status":status, "details":{"error":message}}), true)
}

pub(super) fn too_large() -> Value {
    failure(
        413,
        "MCP result is too large. Use a smaller trace slice or read the controller API directly.",
    )
}

#[cfg(test)]
mod catalog_tests {
    use super::*;

    #[test]
    fn catalog_is_cached_slim_has_valid_defs_and_no_root_combinators() {
        let server = Server::new(Router::new());
        let first = server.list();
        let second = server.list();
        assert!(Arc::ptr_eq(&first, &second), "tools/list should cache Arc");

        let serialized = serde_json::to_vec(&*first).unwrap();
        // Includes the 9 scoped live_* tools (~3.8 KiB).
        assert!(
            serialized.len() < 170 * 1024,
            "tools/list catalog should be compact, got {} bytes",
            serialized.len()
        );
        let text = String::from_utf8(serialized).unwrap();
        assert!(!text.contains("#/components/"));

        let tools = first["tools"].as_array().unwrap();
        let mut saw_defs = false;
        for entry in tools {
            let name = entry["name"].as_str().unwrap();
            let schema = &entry["inputSchema"];
            assert_eq!(schema["type"], "object", "{name}");
            for bad in ROOT_COMBINATORS {
                assert!(
                    schema.get(*bad).is_none(),
                    "{name} still has root combinator {bad}"
                );
            }
            let mut refs = BTreeSet::new();
            collect_def_refs(schema, &mut refs);
            if !refs.is_empty() {
                saw_defs = true;
                let defs = schema["$defs"]
                    .as_object()
                    .unwrap_or_else(|| panic!("{name} missing $defs for {refs:?}"));
                for r in &refs {
                    assert!(defs.contains_key(r), "{name} missing $defs/{r}");
                }
                for key in defs.keys() {
                    assert!(refs.contains(key), "{name} has unused $defs/{key}");
                }
            }
        }
        assert!(saw_defs, "expected at least one tool to deduplicate $defs");
    }

    #[test]
    fn route_request_errors_name_offending_fields_safely() {
        let server = Server::new(Router::new());
        let route = &server.routes["get_job"];

        let err = route
            .request(
                json!({"id": "00000000-0000-4000-8000-000000000001", "bogus_field": 1})
                    .as_object()
                    .unwrap()
                    .clone(),
            )
            .unwrap_err();
        assert!(err.contains("bogus_field"), "{err}");

        let err = route.request(Map::new()).unwrap_err();
        assert!(err.contains("id"), "{err}");

        let long_key = format!("bad\nkey_{}", "a".repeat(80));
        let mut args = Map::new();
        args.insert(long_key, json!(1));
        let err = route.request(args).unwrap_err();
        assert!(!err.contains('\n'), "{err}");
        assert!(err.ends_with("..."), "{err}");

        let query_route = &server.routes["list_jobs"];
        let err = query_route
            .request(json!({"limit": "not-an-int"}).as_object().unwrap().clone())
            .unwrap_err();
        assert!(err.contains("limit"), "{err}");

        let sha_route = &server.routes["get_profile_export_options"];
        let err = sha_route
            .request(
                json!({"revision": "not-a-sha"})
                    .as_object()
                    .unwrap()
                    .clone(),
            )
            .unwrap_err();
        assert!(err.contains("revision"), "{err}");
    }
}
