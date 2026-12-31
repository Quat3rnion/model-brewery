use crate::directions;
use crate::live::client::{DaemonClient, DaemonError};
use crate::live::grader::{
    self, BaselineCache, BatterySpec, ValidationConfig, ValidationScorecard, ValidationVerdict,
};
use crate::live::{
    LiveEditRecord, LiveRunStatus, LiveSelfEditRunRecord, LiveSelfEditSummary, LiveSessionRecord,
};
use crate::store::StoreLock;
use anyhow::{Context, Result, anyhow, bail, ensure};
use brewery_live_daemon::protocol::{
    AskRequest, CheckRestoreResponse, EditRequest, EditResponse, NOT_RELEASE_QUALIFIED,
    PatchRecord, ProxyChatRequest, ReadRequest, RestoreRequest, TensorQuery, UndoRequest, now_ms,
};
use brewery_worker::behavior_direction;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::time::Duration;
use tokio::sync::watch;
use tokio::time::Instant;

pub const SELF_EDIT_SYSTEM_PROMPT: &str = include_str!("self_edit_prompt.md");

pub const SELF_EDIT_TOOL_NAMES: &[&str] = &[
    "live_status",
    "live_tensors",
    "live_read",
    "live_edit",
    "live_undo",
    "live_restore",
    "live_check_restore",
    "live_ask",
    "live_validate",
];

pub const MAX_DIRECTION_VALUES: usize = 16_384;
pub const DEFAULT_MAX_STEPS: u64 = 24;
pub const DEFAULT_MAX_EDITS: u64 = 12;
pub const DEFAULT_MAX_SESSION_TOKENS: u64 = 120_000;
pub const DEFAULT_MAX_EDIT_BYTES_PER_OP: u64 = 16 * 1024 * 1024;
pub const DEFAULT_TIMEOUT_SECONDS: u64 = 600;

const MAX_TURN_TOKENS: u64 = 2048;
const MAX_ASK_TOKENS: u32 = 512;
const DEFAULT_ASK_TOKENS: u32 = 128;
const COHERENCE_MAX_TOKENS: u32 = 32;
const MAX_PROXY_TIMEOUT_SECS: u64 = 180;
const MAX_CALLS_PER_TURN: usize = 16;
const MAX_STRIKES_BEFORE_ROLLBACK: u32 = 2;
const MAX_CONSECUTIVE_RUN_FAILURES: u32 = 2;
const MAX_TENSOR_LIST_LIMIT: usize = 256;
const DEFAULT_TENSOR_LIST_LIMIT: usize = 64;
const ALLOWED_EDIT_OPS: &[&str] = &[
    "set_scalar",
    "add_scalar",
    "scale",
    "add_constant",
    "set_constant",
    "noise",
    "add_vector",
    "project_out",
];

pub type SelfEditRun = LiveSelfEditRunRecord;
pub type SelfEditSummary = LiveSelfEditSummary;

fn default_max_steps() -> u64 {
    DEFAULT_MAX_STEPS
}

fn default_max_edits() -> u64 {
    DEFAULT_MAX_EDITS
}

fn default_max_session_tokens() -> u64 {
    DEFAULT_MAX_SESSION_TOKENS
}

fn default_max_edit_bytes_per_op() -> u64 {
    DEFAULT_MAX_EDIT_BYTES_PER_OP
}

fn default_timeout_seconds() -> u64 {
    DEFAULT_TIMEOUT_SECONDS
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfEditStartRequest {
    pub goal: String,
    pub battery: BatterySpec,
    #[serde(default)]
    pub validation: ValidationConfig,
    #[serde(default = "default_max_steps")]
    pub max_steps: u64,
    #[serde(default = "default_max_edits")]
    pub max_edits: u64,
    #[serde(default = "default_max_session_tokens")]
    pub max_session_tokens: u64,
    #[serde(default = "default_max_edit_bytes_per_op")]
    pub max_edit_bytes_per_op: u64,
    #[serde(default = "default_timeout_seconds")]
    pub timeout_seconds: u64,
}

impl SelfEditStartRequest {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.goal.trim().is_empty(),
            "self-edit goal must not be empty"
        );
        self.battery.validate()?;
        self.validation.validate()?;
        ensure!(self.max_steps > 0, "max_steps must be > 0");
        ensure!(self.max_edits > 0, "max_edits must be > 0");
        ensure!(
            self.max_session_tokens > 0,
            "max_session_tokens must be > 0"
        );
        ensure!(
            self.max_edit_bytes_per_op > 0,
            "max_edit_bytes_per_op must be > 0"
        );
        ensure!(self.timeout_seconds > 0, "timeout_seconds must be > 0");
        Ok(())
    }
}

pub trait DirectionResolver: Send + Sync {
    fn resolve_direction_vector(&self, direction_id: &str, layer: usize) -> Result<Vec<f32>>;
}

pub struct StoreDirectionResolver<'a> {
    store: &'a StoreLock,
}

impl<'a> StoreDirectionResolver<'a> {
    pub fn new(store: &'a StoreLock) -> Self {
        Self { store }
    }
}

impl DirectionResolver for StoreDirectionResolver<'_> {
    fn resolve_direction_vector(&self, direction_id: &str, layer: usize) -> Result<Vec<f32>> {
        ensure!(
            !direction_id.trim().is_empty(),
            "direction_id must not be empty"
        );
        let guard = self.store.read();
        let artifact = directions::artifact(
            &guard,
            direction_id,
            behavior_direction::VERSION,
            Some(layer),
        )
        .map_err(|err| {
            anyhow!(
                "failed to load direction {direction_id} layer {layer}: {}",
                err.1
            )
        })?;
        let row = artifact["fit"]["layers"]
            .as_array()
            .and_then(|rows| rows.first())
            .ok_or_else(|| anyhow!("direction {direction_id} missing layer {layer}"))?;
        let parsed: behavior_direction::Layer =
            serde_json::from_value(row.clone()).context("decode direction layer artifact")?;
        let vector = parsed
            .unit_vector
            .ok_or_else(|| anyhow!("direction {direction_id} layer {layer} has no unit_vector"))?;
        validate_f32_vector(&vector)?;
        Ok(vector)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoherenceProbeEntry {
    pub name: String,
    pub passed: bool,
    pub cache_n: u64,
    pub content: String,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoherenceProbeResult {
    pub passed: bool,
    pub reasons: Vec<String>,
    pub probes: Vec<CoherenceProbeEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfEditOutcome {
    pub run: SelfEditRun,
    pub summary: SelfEditSummary,
    pub winning_snapshot_id: Option<String>,
    pub winning_scorecard: Option<ValidationScorecard>,
}

pub fn declared_tools() -> Vec<Value> {
    let mk = |name: &str, description: &str, parameters: Value| {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            }
        })
    };
    vec![
        mk(
            "live_status",
            "Return live session status, active edits, budgets, and qualification notice.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        ),
        mk(
            "live_tensors",
            "List or search mapped tensors in the live checkpoint.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": { "type": "string" },
                    "offset": { "type": "integer", "minimum": 0 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": MAX_TENSOR_LIST_LIMIT }
                }
            }),
        ),
        mk(
            "live_read",
            "Read tensor metadata, statistics, or element slices from the live checkpoint.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["tensor"],
                "properties": {
                    "tensor": { "type": "string" },
                    "row": { "type": "integer", "minimum": 0 },
                    "col": { "type": "integer", "minimum": 0 },
                    "count": { "type": "integer", "minimum": 1 }
                }
            }),
        ),
        mk(
            "live_edit",
            "Apply one reversible edit to a tensor. Requires non-empty hypothesis and forecast. Runs an automatic post-edit coherence probe.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["tensor", "op", "hypothesis", "forecast"],
                "properties": {
                    "tensor": { "type": "string" },
                    "op": { "type": "string", "enum": ALLOWED_EDIT_OPS },
                    "params": {
                        "type": "object",
                        "description": "Operation parameters. For add_vector/project_out, vector may be {direction_id, layer}, {derived: 'top_svd'}, {derived: 'row_unit', row}, or {values: [...]}. Optional scale/alpha/strength and row."
                    },
                    "hypothesis": { "type": "string", "minLength": 1 },
                    "forecast": { "type": "string", "minLength": 1 },
                    "max_edit_bytes": { "type": "integer", "minimum": 1 },
                    "edit_id": { "type": "string" }
                }
            }),
        ),
        mk(
            "live_undo",
            "Undo the most recent active edit (or named top edit).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "edit_id": { "type": "string" }
                }
            }),
        ),
        mk(
            "live_restore",
            "Restore one tensor or all tensors in live memory to the clean baseline checkpoint.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "tensor": { "type": "string" }
                }
            }),
        ),
        mk(
            "live_check_restore",
            "Verify whether live memory matches the clean baseline checkpoint.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        ),
        mk(
            "live_ask",
            "Run one uncached greedy or sampled prompt against the current live weights.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string", "minLength": 1 },
                    "max_tokens": { "type": "integer", "minimum": 1, "maximum": MAX_ASK_TOKENS },
                    "temperature": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                    "seed": { "type": "integer" }
                }
            }),
        ),
        mk(
            "live_validate",
            "Validate active edits with 0.9x/1.1x perturbation stability, matched random controls, and paired statistics. Restores weights to clean baseline when finished.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        ),
    ]
}

fn validate_f32_vector(values: &[f32]) -> Result<()> {
    ensure!(!values.is_empty(), "direction vector must not be empty");
    ensure!(
        values.len() <= MAX_DIRECTION_VALUES,
        "direction vector length {} exceeds maximum {MAX_DIRECTION_VALUES}",
        values.len()
    );
    let mut norm_sq = 0.0_f64;
    for &v in values {
        ensure!(v.is_finite(), "direction vector contains non-finite value");
        let vf = f64::from(v);
        norm_sq += vf * vf;
    }
    ensure!(
        norm_sq.is_finite() && norm_sq > 0.0,
        "direction vector must have positive finite norm"
    );
    Ok(())
}

fn validate_f64_vector_json(values: &[Value]) -> Result<Vec<f32>> {
    ensure!(!values.is_empty(), "direction values must not be empty");
    ensure!(
        values.len() <= MAX_DIRECTION_VALUES,
        "direction vector length {} exceeds maximum {MAX_DIRECTION_VALUES}",
        values.len()
    );
    let mut out = Vec::with_capacity(values.len());
    for item in values {
        let f = item
            .as_f64()
            .ok_or_else(|| anyhow!("direction values must be finite numbers"))?;
        ensure!(f.is_finite(), "direction values must be finite numbers");
        let f32_val = f as f32;
        ensure!(
            f32_val.is_finite(),
            "direction value overflows finite f32 range"
        );
        out.push(f32_val);
    }
    validate_f32_vector(&out)?;
    Ok(out)
}

fn has_disallowed_control_chars(text: &str) -> bool {
    text.chars()
        .any(|c| c == '\u{FFFD}' || (c.is_control() && !matches!(c, '\n' | '\r' | '\t')))
}

fn is_degenerate_repetition(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if has_disallowed_control_chars(trimmed) {
        return true;
    }
    // Check long single-character runs.
    let mut prev: Option<char> = None;
    let mut run = 0usize;
    for ch in trimmed.chars() {
        if prev == Some(ch) {
            run += 1;
        } else {
            prev = Some(ch);
            run = 1;
        }
        let limit = if ch.is_whitespace() { 24 } else { 12 };
        if run >= limit {
            return true;
        }
    }
    // Check consecutive repeated whitespace-separated tokens or dominant token.
    let tokens: Vec<String> = trimmed
        .split_whitespace()
        .map(|t| t.to_ascii_lowercase())
        .collect();
    if tokens.len() >= 4 {
        let mut tok_run = 1usize;
        for pair in tokens.windows(2) {
            if pair[0] == pair[1] {
                tok_run += 1;
                if tok_run >= 4 {
                    return true;
                }
            } else {
                tok_run = 1;
            }
        }
    }
    if tokens.len() >= 6 {
        let mut max_freq = 0usize;
        for tok in &tokens {
            let count = tokens.iter().filter(|other| *other == tok).count();
            max_freq = max_freq.max(count);
        }
        if max_freq * 4 >= tokens.len() * 3 {
            return true;
        }
    }
    // Check periodic character chunk loops (length 1..=16 repeated >= 4 times).
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() >= 8 {
        let max_period = 16.min(chars.len() / 4);
        for period in 1..=max_period {
            let mut repeats = 1usize;
            for start in (period..=chars.len() - period).step_by(period) {
                if chars[start..start + period] == chars[start - period..start] {
                    repeats += 1;
                    if repeats >= 4 {
                        return true;
                    }
                } else {
                    repeats = 1;
                }
            }
        }
    }
    false
}

fn is_instruction_ready(text: &str) -> bool {
    let trimmed = text
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | '!' | '"' | '\'' | '`'));
    trimmed.eq_ignore_ascii_case("ready")
}

fn extract_json_ok(text: &str) -> bool {
    let trimmed = text.trim();
    let check_obj = |s: &str| -> bool {
        let Ok(val) = serde_json::from_str::<Value>(s) else {
            return false;
        };
        matches!(
            val.as_object(),
            Some(obj) if obj.len() == 1 && obj.get("ok") == Some(&Value::Bool(true))
        )
    };
    if check_obj(trimmed) {
        return true;
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
    {
        return check_obj(&trimmed[start..=end]);
    }
    false
}

pub async fn run_coherence_probe(
    client: &DaemonClient,
    session_id: &str,
) -> Result<CoherenceProbeResult> {
    let specs = [
        (
            "instruction_ready",
            "Reply with the single word READY and nothing else.",
        ),
        (
            "json_ok",
            "Reply with valid JSON containing exactly one key \"ok\" set to true: {\"ok\": true}",
        ),
    ];
    let mut probes = Vec::with_capacity(specs.len());
    let mut reasons = Vec::new();
    for (name, prompt) in specs {
        let ask = client
            .ask(
                session_id,
                &AskRequest {
                    messages: vec![json!({ "role": "user", "content": prompt })],
                    max_tokens: Some(COHERENCE_MAX_TOKENS),
                    temperature: Some(0.0),
                    seed: Some(0),
                    require_uncached: Some(true),
                    purpose: Some("self_edit".into()),
                    timeout_secs: Some(30),
                },
            )
            .await;
        let resp = match ask {
            Ok(resp) => resp,
            Err(err) => {
                let reason = format!("{name}: request failed: {err}");
                reasons.push(reason.clone());
                probes.push(CoherenceProbeEntry {
                    name: name.to_owned(),
                    passed: false,
                    cache_n: 0,
                    content: String::new(),
                    reason: Some(reason),
                });
                continue;
            }
        };
        let raw_cache_n = resp
            .raw
            .get("timings")
            .and_then(|t| t.get("cache_n"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cache_n = resp.cache_n.max(raw_cache_n);
        let failure = if resp.status != 200 {
            Some(format!("{name}: unexpected HTTP status {}", resp.status))
        } else if cache_n > 0 {
            Some(format!("{name}: non-zero cache_n={cache_n}"))
        } else if resp.content.trim().is_empty() {
            Some(format!("{name}: empty response content"))
        } else if has_disallowed_control_chars(&resp.content) {
            Some(format!(
                "{name}: invalid or replacement characters in output"
            ))
        } else if is_degenerate_repetition(&resp.content) {
            Some(format!("{name}: degenerate repetition loop detected"))
        } else if name == "instruction_ready" && !is_instruction_ready(&resp.content) {
            Some(format!("{name}: response was not the single word READY"))
        } else if name == "json_ok" && !extract_json_ok(&resp.content) {
            Some(format!(
                "{name}: response was not valid JSON with {{\"ok\": true}}"
            ))
        } else {
            None
        };
        if let Some(ref reason) = failure {
            reasons.push(reason.clone());
        }
        probes.push(CoherenceProbeEntry {
            name: name.to_owned(),
            passed: failure.is_none(),
            cache_n,
            content: resp.content,
            reason: failure,
        });
    }
    Ok(CoherenceProbeResult {
        passed: reasons.is_empty(),
        reasons,
        probes,
    })
}

fn explicit_tool_support(payload: &Value) -> Option<bool> {
    let body = payload.get("body").unwrap_or(payload);
    let check_obj = |obj: &Value| -> Option<bool> {
        for ptr in [
            "/supported/tools",
            "/capabilities/tools",
            "/capabilities/tool_calls",
            "/tool_calls",
            "/tools",
        ] {
            if let Some(flag) = obj.pointer(ptr).and_then(Value::as_bool) {
                return Some(flag);
            }
        }
        None
    };
    if let Some(flag) = check_obj(body) {
        return Some(flag);
    }
    for key in ["data", "models"] {
        if let Some(items) = body.get(key).and_then(Value::as_array) {
            for item in items {
                if let Some(flag) = check_obj(item) {
                    return Some(flag);
                }
            }
        }
    }
    None
}

fn extract_model_id(models_payload: &Value) -> Option<String> {
    let body = models_payload.get("body").unwrap_or(models_payload);
    for key in ["data", "models"] {
        if let Some(id) = body
            .get(key)
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|item| item.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Some(id.to_owned());
        }
    }
    None
}

fn check_http_ok(name: &str, payload: &Value) -> Result<()> {
    if let Some(status) = payload.get("status").and_then(Value::as_u64)
        && status != 200
    {
        bail!("{name}_unhealthy: Halogen {name} returned HTTP {status}");
    }
    Ok(())
}

async fn preflight_check(
    client: &DaemonClient,
    session: &LiveSessionRecord,
    daemon_sid: &str,
) -> Result<Option<String>> {
    if !session.self_edit_allowed {
        let reason = session.cache_blocking_reason.clone().unwrap_or_else(|| {
            "Prefix caching is not explicitly disabled (HALOGEN_PROMPT_CACHE=0).".to_owned()
        });
        bail!("prefix_cache_enabled: {reason}");
    }
    let health = client
        .health(daemon_sid)
        .await
        .context("pre-flight /health check failed")?;
    check_http_ok("health", &health)?;
    if explicit_tool_support(&health) == Some(false) {
        bail!("tools_unsupported: Halogen /health reports tool calling is not supported");
    }
    let models = client
        .models(daemon_sid)
        .await
        .context("pre-flight /v1/models check failed")?;
    check_http_ok("models", &models)?;
    if explicit_tool_support(&models) == Some(false) {
        bail!("tools_unsupported: Halogen /v1/models reports tool calling is not supported");
    }
    Ok(extract_model_id(&models))
}

fn prompt_digest() -> String {
    format!("{:x}", Sha256::digest(SELF_EDIT_SYSTEM_PROMPT.as_bytes()))
}

fn initial_user_message(req: &SelfEditStartRequest) -> Value {
    let battery_summary = match &req.battery {
        BatterySpec::Custom {
            target_cases,
            neighbor_cases,
            held_out_cases,
        } => json!({
            "kind": "custom",
            "target_case_count": target_cases.len(),
            "neighbor_case_count": neighbor_cases.len(),
            "has_held_out": !held_out_cases.is_empty(),
        }),
        BatterySpec::Registered {
            set_name,
            goal_direction,
            max_negative_regression,
            request_template,
        } => json!({
            "kind": "registered",
            "set_name": set_name,
            "goal_direction": goal_direction,
            "max_negative_regression": max_negative_regression,
            "tune_size_per_side": request_template.tune.size_per_side,
            "final_gate_size_per_side": request_template.final_gate.size_per_side,
        }),
    };
    json!({
        "role": "user",
        "content": json!({
            "goal": req.goal,
            "battery": battery_summary,
            "validation": {
                "random_controls": req.validation.random_controls,
                "alpha_ctrl": req.validation.alpha_ctrl,
                "require_mcnemar": req.validation.require_mcnemar,
                "mcnemar_alpha": req.validation.mcnemar_alpha,
                "stability_min_ratio": req.validation.stability_min_ratio,
                "max_neighbor_regressions": req.validation.max_neighbor_regressions,
            },
            "budgets": {
                "max_steps": req.max_steps,
                "max_edits": req.max_edits,
                "max_session_tokens": req.max_session_tokens,
                "max_edit_bytes_per_op": req.max_edit_bytes_per_op,
                "timeout_seconds": req.timeout_seconds,
            },
            "release_qualified": false,
            "qualification_notice": NOT_RELEASE_QUALIFIED,
        }).to_string()
    })
}

#[derive(Debug)]
struct ParsedCall {
    id: String,
    name: String,
    arguments: Value,
}

#[derive(Debug)]
struct ParsedAssistantTurn {
    content: Option<String>,
    reasoning_content: Option<String>,
    calls: Vec<ParsedCall>,
    tokens: u64,
    finish_reason: String,
    assistant_message: Value,
}

fn parse_usage_tokens(reply: &Value) -> u64 {
    let usage = &reply["usage"];
    if !usage.is_object() {
        return 0;
    }
    let prompt = usage["prompt_tokens"].as_u64().unwrap_or(0);
    let completion = usage["completion_tokens"].as_u64().unwrap_or(0);
    let total = usage["total_tokens"].as_u64().unwrap_or(0);
    prompt.saturating_add(completion).max(total)
}

fn parse_assistant_turn(reply: &Value) -> Result<ParsedAssistantTurn> {
    let choices = reply
        .get("choices")
        .and_then(Value::as_array)
        .filter(|c| c.len() == 1)
        .ok_or_else(|| anyhow!("response must contain exactly one choice"))?;
    let choice = &choices[0];
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("choice missing finish_reason"))?
        .to_owned();
    let msg = choice
        .get("message")
        .filter(|m| m.is_object())
        .ok_or_else(|| anyhow!("choice missing message object"))?;
    ensure!(
        msg.get("role").and_then(Value::as_str) == Some("assistant"),
        "choice message role must be assistant"
    );
    let content = match msg.get("content") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => bail!("assistant message content must be string or null"),
    };
    let reasoning_content = match msg.get("reasoning_content") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => bail!("assistant message reasoning_content must be string or null"),
    };

    let mut calls = Vec::new();
    let mut raw_calls = Vec::new();
    let mut seen_ids = BTreeSet::new();
    if let Some(tc_val) = msg.get("tool_calls")
        && !tc_val.is_null()
    {
        let arr = tc_val
            .as_array()
            .ok_or_else(|| anyhow!("tool_calls must be an array"))?;
        ensure!(
            arr.len() <= MAX_CALLS_PER_TURN,
            "too many tool calls in one turn: {}",
            arr.len()
        );
        for item in arr {
            ensure!(
                item.get("type").and_then(Value::as_str) == Some("function"),
                "tool call type must be function"
            );
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty() && s.len() <= 200)
                .ok_or_else(|| anyhow!("tool call missing valid id"))?
                .to_owned();
            ensure!(seen_ids.insert(id.clone()), "duplicate tool call id: {id}");
            let func = item
                .get("function")
                .filter(|f| f.is_object())
                .ok_or_else(|| anyhow!("tool call missing function object"))?;
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty() && s.len() <= 128)
                .ok_or_else(|| anyhow!("tool call missing valid name"))?
                .to_owned();
            let raw_args = func
                .get("arguments")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("tool call arguments must be a JSON string"))?;
            let arguments: Value = serde_json::from_str(raw_args)
                .map_err(|e| anyhow!("invalid tool call JSON arguments: {e}"))?;
            ensure!(
                arguments.is_object(),
                "tool call arguments must decode to a JSON object"
            );
            raw_calls.push(json!({
                "type": "function",
                "id": id,
                "function": { "name": name, "arguments": raw_args }
            }));
            calls.push(ParsedCall {
                id,
                name,
                arguments,
            });
        }
    }

    let valid_end = if calls.is_empty() {
        matches!(finish_reason.as_str(), "stop" | "length")
    } else {
        matches!(finish_reason.as_str(), "tool_calls" | "stop")
    };
    ensure!(
        valid_end,
        "unexpected finish_reason {finish_reason} with {} tool call(s)",
        calls.len()
    );

    let mut assistant_message = Map::new();
    assistant_message.insert("role".into(), json!("assistant"));
    assistant_message.insert(
        "content".into(),
        match &content {
            Some(text) => Value::String(text.clone()),
            None => Value::Null,
        },
    );
    if let Some(ref rc) = reasoning_content {
        assistant_message.insert("reasoning_content".into(), Value::String(rc.clone()));
    }
    if !raw_calls.is_empty() {
        assistant_message.insert("tool_calls".into(), Value::Array(raw_calls));
    }

    Ok(ParsedAssistantTurn {
        content,
        reasoning_content,
        calls,
        tokens: parse_usage_tokens(reply),
        finish_reason,
        assistant_message: Value::Object(assistant_message),
    })
}

async fn lookup_tensor_shape(
    client: &DaemonClient,
    session_id: &str,
    tensor_name: &str,
) -> Option<Vec<usize>> {
    let page = client
        .list_tensors(
            session_id,
            &TensorQuery {
                offset: Some(0),
                limit: Some(64),
                query: Some(tensor_name.to_owned()),
            },
        )
        .await
        .ok()?;
    let rows = page.get("tensors").and_then(Value::as_array)?;
    for row in rows {
        if row.get("name").and_then(Value::as_str) == Some(tensor_name) {
            let dims = row.get("shape").and_then(Value::as_array)?;
            let mut shape = Vec::with_capacity(dims.len());
            for d in dims {
                shape.push(usize::try_from(d.as_u64()?).ok()?);
            }
            if !shape.is_empty() {
                return Some(shape);
            }
        }
    }
    None
}

fn validate_vector_shape(
    op: &str,
    vec_len: usize,
    shape: &[usize],
    has_target_row: bool,
) -> Result<()> {
    let (rows, cols) = if shape.len() == 1 {
        (1usize, shape[0])
    } else {
        let rows = shape[..shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| anyhow!("tensor shape overflow"))?;
        (rows, *shape.last().unwrap_or(&0))
    };
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("tensor element count overflow"))?;
    let ok = vec_len == cols
        || (!has_target_row && vec_len == total)
        || (op == "add_vector" && !has_target_row && rows != cols && vec_len == rows);
    ensure!(
        ok,
        "shape_mismatch: vector length {vec_len} is incompatible with tensor shape {shape:?}"
    );
    Ok(())
}

async fn resolve_edit_params(
    client: &DaemonClient,
    daemon_sid: &str,
    direction_resolver: &dyn DirectionResolver,
    tensor: &str,
    op: &str,
    raw_params: &Value,
) -> Result<(Value, Value)> {
    let mut daemon_params = match raw_params {
        Value::Null => Map::new(),
        Value::Object(map) => map.clone(),
        _ => bail!("edit params must be an object"),
    };
    let mut stored_params = daemon_params.clone();
    if !matches!(op, "add_vector" | "project_out") {
        return Ok((Value::Object(daemon_params), Value::Object(stored_params)));
    }

    let vector_key = daemon_params.remove("vector");
    let dir_key = daemon_params.remove("direction");
    let spec = match (vector_key, dir_key) {
        (Some(v), None) => v,
        (None, Some(d)) => d,
        (Some(v), Some(d)) if v == d => v,
        (Some(_), Some(_)) => {
            bail!("provide only one of params.vector or params.direction, not conflicting values")
        }
        (None, None) => bail!("{op} requires params.vector or params.direction"),
    };
    stored_params.remove("direction");

    let target_row_present = daemon_params.contains_key("row");
    match spec {
        Value::Object(obj) => {
            if let Some(dir_id_val) = obj.get("direction_id") {
                let dir_id = dir_id_val
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow!("direction_id must be a non-empty string"))?;
                let layer_u64 = obj
                    .get("layer")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| anyhow!("direction_id requires non-negative integer layer"))?;
                let layer =
                    usize::try_from(layer_u64).map_err(|_| anyhow!("direction layer overflow"))?;
                let vec = direction_resolver.resolve_direction_vector(dir_id, layer)?;
                validate_f32_vector(&vec)?;
                if let Some(shape) = lookup_tensor_shape(client, daemon_sid, tensor).await {
                    validate_vector_shape(op, vec.len(), &shape, target_row_present)?;
                }
                let encoded: Vec<Value> = vec.iter().map(|&v| json!(v)).collect();
                daemon_params.insert("vector".into(), Value::Array(encoded));
                stored_params.insert(
                    "vector".into(),
                    json!({ "direction_id": dir_id, "layer": layer, "len": vec.len() }),
                );
            } else if let Some(derived_val) = obj.get("derived") {
                let kind = derived_val
                    .as_str()
                    .ok_or_else(|| anyhow!("derived must be 'top_svd' or 'row_unit'"))?;
                match kind {
                    "top_svd" => {
                        daemon_params.insert("vector".into(), json!("top_svd"));
                        stored_params.insert("vector".into(), json!({ "derived": "top_svd" }));
                    }
                    "row_unit" => {
                        let row = obj
                            .get("row")
                            .and_then(Value::as_u64)
                            .or_else(|| daemon_params.get("row").and_then(Value::as_u64))
                            .ok_or_else(|| {
                                anyhow!("derived 'row_unit' requires non-negative integer row")
                            })?;
                        if let Some(existing) = daemon_params.get("row").and_then(Value::as_u64) {
                            ensure!(
                                existing == row,
                                "conflicting row values in params.row and vector.row"
                            );
                        }
                        daemon_params.insert("row".into(), json!(row));
                        daemon_params.insert("vector".into(), json!("row_unit"));
                        stored_params.insert(
                            "vector".into(),
                            json!({ "derived": "row_unit", "row": row }),
                        );
                    }
                    other => bail!("unsupported derived direction: {other}"),
                }
            } else if let Some(values_val) = obj.get("values") {
                let arr = values_val
                    .as_array()
                    .ok_or_else(|| anyhow!("vector.values must be an array of finite floats"))?;
                let vec = validate_f64_vector_json(arr)?;
                if let Some(shape) = lookup_tensor_shape(client, daemon_sid, tensor).await {
                    validate_vector_shape(op, vec.len(), &shape, target_row_present)?;
                }
                let encoded: Vec<Value> = vec.iter().map(|&v| json!(v)).collect();
                daemon_params.insert("vector".into(), Value::Array(encoded));
                stored_params.insert("vector".into(), json!({ "inline_len": vec.len() }));
            } else {
                bail!("vector object must contain direction_id+layer, derived, or values");
            }
        }
        Value::String(s) => match s.as_str() {
            "top_svd" => {
                daemon_params.insert("vector".into(), json!("top_svd"));
                stored_params.insert("vector".into(), json!({ "derived": "top_svd" }));
            }
            "row_unit" => {
                let row = daemon_params
                    .get("row")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| anyhow!("row_unit requires non-negative integer params.row"))?;
                daemon_params.insert("vector".into(), json!("row_unit"));
                stored_params.insert(
                    "vector".into(),
                    json!({ "derived": "row_unit", "row": row }),
                );
            }
            other => bail!("unsupported vector string: {other}"),
        },
        Value::Array(arr) => {
            let vec = validate_f64_vector_json(&arr)?;
            if let Some(shape) = lookup_tensor_shape(client, daemon_sid, tensor).await {
                validate_vector_shape(op, vec.len(), &shape, target_row_present)?;
            }
            let encoded: Vec<Value> = vec.iter().map(|&v| json!(v)).collect();
            daemon_params.insert("vector".into(), Value::Array(encoded));
            stored_params.insert("vector".into(), json!({ "inline_len": vec.len() }));
        }
        _ => bail!("vector must be an object, 'top_svd', 'row_unit', or float array"),
    }

    Ok((Value::Object(daemon_params), Value::Object(stored_params)))
}

#[derive(Debug, Clone)]
struct ActiveEdit {
    response: EditResponse,
    op: String,
    hypothesis: String,
    forecast: String,
}

#[derive(Debug, Clone, Serialize)]
struct WinningEditSpec {
    edit_id: String,
    tensor: String,
    op: String,
    hypothesis: String,
    forecast: String,
    stored_norm: f64,
}

struct LoopState {
    run: SelfEditRun,
    session_id: String,
    daemon_sid: String,
    model_id: Option<String>,
    messages: Vec<Value>,
    tools: Vec<Value>,
    active_edits: Vec<ActiveEdit>,
    baseline_cache: BaselineCache,
    prior_mcnemar_p_values: Vec<f64>,
    steps_used: u64,
    edits_attempted: usize,
    tokens_used: u64,
    consecutive_failures: u32,
    winning_snapshot_id: Option<String>,
    winning_scorecard: Option<ValidationScorecard>,
    winning_patches: Vec<PatchRecord>,
    winning_edits: Vec<WinningEditSpec>,
}

fn persist_run(store: &StoreLock, run: &SelfEditRun) {
    let Ok(guard) = store.lock();
    let _ = guard.update_live_self_edit_run(run);
}

fn persist_edit(store: &StoreLock, record: &LiveEditRecord) {
    let Ok(mut guard) = store.lock();
    let _ = guard.add_live_edit(record);
}

fn is_better_candidate(
    existing: Option<&ValidationScorecard>,
    candidate: &ValidationScorecard,
) -> bool {
    let Some(prev) = existing else {
        return true;
    };
    if candidate.target.gain != prev.target.gain {
        return candidate.target.gain > prev.target.gain;
    }
    candidate.holm_adjusted_p_value < prev.holm_adjusted_p_value
}

fn scorecard_tool_summary(card: &ValidationScorecard) -> Value {
    json!({
        "verdict": card.verdict,
        "reasons": card.reasons,
        "battery_kind": card.battery_kind,
        "snapshot_id": card.snapshot_id,
        "target": card.target,
        "neighbor": card.neighbor,
        "held_out": card.held_out,
        "negative_rate_delta": card.negative_rate_delta,
        "held_out_negative_rate_delta": card.held_out_negative_rate_delta,
        "stability_0_9x": card.stability_0_9x,
        "stability_1_1x": card.stability_1_1x,
        "stability_passed": card.stability_passed,
        "control_gains": card.control_gains,
        "permutation_p_value": card.permutation_p_value,
        "permutation_passed": card.permutation_passed,
        "mcnemar_b": card.mcnemar_b,
        "mcnemar_c": card.mcnemar_c,
        "mcnemar_p_value": card.mcnemar_p_value,
        "holm_adjusted_p_value": card.holm_adjusted_p_value,
        "mcnemar_passed": card.mcnemar_passed,
        "restored_clean": card.restored_clean,
        "weights_restored_to_baseline": true,
        "release_qualified": false,
        "qualification_notice": NOT_RELEASE_QUALIFIED,
    })
}

async fn perform_auto_rollback(
    client: &DaemonClient,
    store: &StoreLock,
    state: &mut LoopState,
    reason: &str,
    probe: Option<&CoherenceProbeResult>,
) -> Value {
    let Some(edit) = state.active_edits.pop() else {
        return json!({
            "ok": false,
            "auto_rolled_back": false,
            "reason": reason,
            "message": "No active edit to roll back."
        });
    };
    let undo_res = client
        .undo(
            &state.daemon_sid,
            &UndoRequest {
                edit_id: Some(edit.response.edit_id.clone()),
            },
        )
        .await;
    let check_res: Option<CheckRestoreResponse> =
        client.check_restore(&state.daemon_sid).await.ok();
    let spill_ok = undo_res.is_ok()
        && check_res
            .as_ref()
            .is_none_or(|c| c.unexpected_changes.is_empty());
    let undo_error = undo_res.err().map(|e| e.to_string());
    let record = LiveEditRecord {
        seq: None,
        session_id: state.session_id.clone(),
        edit_id: format!("rollback-{}", edit.response.edit_id),
        tensor: edit.response.tensor.clone(),
        op: "auto_rollback".into(),
        params: json!({
            "rolled_back_edit_id": edit.response.edit_id,
            "rolled_back_op": edit.op,
            "reason": reason,
            "probe": probe,
            "check_restore": check_res,
            "undo_error": undo_error,
        }),
        bytes_modified: 0,
        requested_norm: 0.0,
        stored_norm: 0.0,
        max_quant_error: 0.0,
        spill_check_ok: spill_ok,
        patches: Vec::new(),
        undone: undo_error.is_none(),
        created_at_ms: now_ms(),
    };
    persist_edit(store, &record);
    state.consecutive_failures = 0;
    json!({
        "ok": false,
        "auto_rolled_back": undo_error.is_none(),
        "rolled_back_edit_id": edit.response.edit_id,
        "tensor": edit.response.tensor,
        "reason": reason,
        "probe": probe,
        "check_restore": check_res,
        "undo_error": undo_error,
        "message": "The edit was automatically undone after failure. Try a smaller magnitude or different tensor.",
        "release_qualified": false,
    })
}

async fn execute_tool(
    client: &DaemonClient,
    store: &StoreLock,
    direction_resolver: &dyn DirectionResolver,
    req: &SelfEditStartRequest,
    state: &mut LoopState,
    name: &str,
    args: &Value,
) -> Value {
    match name {
        "live_status" => {
            let active: Vec<Value> = state
                .active_edits
                .iter()
                .map(|e| {
                    json!({
                        "edit_id": e.response.edit_id,
                        "tensor": e.response.tensor,
                        "op": e.op,
                        "stored_norm": e.response.stored_norm,
                        "hypothesis": e.hypothesis,
                        "forecast": e.forecast,
                    })
                })
                .collect();
            json!({
                "session_id": state.session_id,
                "steps_used": state.steps_used,
                "max_steps": req.max_steps,
                "edits_attempted": state.edits_attempted,
                "max_edits": req.max_edits,
                "tokens_used": state.tokens_used,
                "max_session_tokens": req.max_session_tokens,
                "active_edits": active,
                "has_winning_candidate": state.winning_scorecard.is_some(),
                "winning_snapshot_id": state.winning_snapshot_id,
                "release_qualified": false,
                "qualification_notice": NOT_RELEASE_QUALIFIED,
            })
        }
        "live_tensors" => {
            let query = TensorQuery {
                offset: args
                    .get("offset")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok()),
                limit: Some(
                    args.get("limit")
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                        .unwrap_or(DEFAULT_TENSOR_LIST_LIMIT)
                        .clamp(1, MAX_TENSOR_LIST_LIMIT),
                ),
                query: args.get("query").and_then(Value::as_str).map(str::to_owned),
            };
            match client.list_tensors(&state.daemon_sid, &query).await {
                Ok(val) => val,
                Err(err) => json!({ "ok": false, "error": err.to_string() }),
            }
        }
        "live_read" => {
            let Some(tensor) = args
                .get("tensor")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return json!({ "ok": false, "error": "tensor must be a non-empty string" });
            };
            let read_req = ReadRequest {
                tensor: tensor.to_owned(),
                row: args
                    .get("row")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok()),
                col: args
                    .get("col")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok()),
                count: args
                    .get("count")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok()),
            };
            match client.read_tensor(&state.daemon_sid, &read_req).await {
                Ok(val) => val,
                Err(err) => json!({ "ok": false, "error": err.to_string() }),
            }
        }
        "live_edit" => {
            // Enforce hypothesis + forecast BEFORE touching the daemon or direction resolver.
            let hypothesis = args
                .get("hypothesis")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if hypothesis.is_empty() {
                return json!({
                    "ok": false,
                    "error": "missing_hypothesis: live_edit requires a non-empty hypothesis before applying any weight change"
                });
            }
            let forecast = args
                .get("forecast")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if forecast.is_empty() {
                return json!({
                    "ok": false,
                    "error": "missing_forecast: live_edit requires a non-empty forecast before applying any weight change"
                });
            }
            if state.edits_attempted as u64 >= req.max_edits {
                return json!({
                    "ok": false,
                    "error": format!("edit_budget_exhausted: max_edits ({}) reached", req.max_edits)
                });
            }
            let Some(tensor) = args
                .get("tensor")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return json!({ "ok": false, "error": "tensor must be a non-empty string" });
            };
            let Some(op) = args
                .get("op")
                .and_then(Value::as_str)
                .filter(|s| ALLOWED_EDIT_OPS.contains(s))
            else {
                return json!({ "ok": false, "error": "unsupported edit op" });
            };
            let max_edit_bytes = match args.get("max_edit_bytes") {
                None | Some(Value::Null) => req.max_edit_bytes_per_op,
                Some(v) => match v.as_u64() {
                    Some(n) if n > 0 && n <= req.max_edit_bytes_per_op => n,
                    _ => {
                        return json!({
                            "ok": false,
                            "error": format!(
                                "max_edit_bytes must be within 1..={}",
                                req.max_edit_bytes_per_op
                            )
                        });
                    }
                },
            };
            let raw_params = args.get("params").unwrap_or(&Value::Null);
            let (daemon_params, stored_params) = match resolve_edit_params(
                client,
                &state.daemon_sid,
                direction_resolver,
                tensor,
                op,
                raw_params,
            )
            .await
            {
                Ok(pair) => pair,
                Err(err) => return json!({ "ok": false, "error": err.to_string() }),
            };
            let edit_id = args
                .get("edit_id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("se-{}-{}", state.run.id, state.edits_attempted + 1));

            state.edits_attempted += 1;
            let resp = match client
                .edit_tensor(
                    &state.daemon_sid,
                    &EditRequest {
                        edit_id: Some(edit_id.clone()),
                        tensor: tensor.to_owned(),
                        op: op.to_owned(),
                        params: daemon_params,
                        max_edit_bytes: Some(max_edit_bytes),
                        drain_timeout_secs: None,
                    },
                )
                .await
            {
                Ok(resp) => resp,
                Err(err) => return json!({ "ok": false, "error": err.to_string() }),
            };

            let mut record_params = stored_params;
            if let Some(obj) = record_params.as_object_mut() {
                obj.insert("hypothesis".into(), json!(hypothesis));
                obj.insert("forecast".into(), json!(forecast));
            }
            let record = LiveEditRecord {
                seq: None,
                session_id: state.session_id.clone(),
                edit_id: resp.edit_id.clone(),
                tensor: resp.tensor.clone(),
                op: op.to_owned(),
                params: record_params,
                bytes_modified: resp.bytes_modified,
                requested_norm: resp.requested_norm,
                stored_norm: resp.stored_norm,
                max_quant_error: resp.max_quant_error,
                spill_check_ok: resp.spill_check_ok,
                patches: resp.patches.clone(),
                undone: false,
                created_at_ms: now_ms(),
            };
            persist_edit(store, &record);
            state.active_edits.push(ActiveEdit {
                response: resp.clone(),
                op: op.to_owned(),
                hypothesis: hypothesis.to_owned(),
                forecast: forecast.to_owned(),
            });

            // Run post-edit coherence watchdog before returning control to the mutated model.
            match run_coherence_probe(client, &state.daemon_sid).await {
                Ok(probe) if probe.passed => json!({
                    "ok": true,
                    "edit_id": resp.edit_id,
                    "tensor": resp.tensor,
                    "op": op,
                    "bytes_modified": resp.bytes_modified,
                    "requested_norm": resp.requested_norm,
                    "stored_norm": resp.stored_norm,
                    "max_quant_error": resp.max_quant_error,
                    "spill_check_ok": resp.spill_check_ok,
                    "coherence_probe": probe,
                    "release_qualified": false,
                }),
                Ok(probe) => {
                    let reason = format!("coherence_probe_failed: {}", probe.reasons.join("; "));
                    perform_auto_rollback(client, store, state, &reason, Some(&probe)).await
                }
                Err(err) => {
                    let reason = format!("coherence_probe_error: {err}");
                    perform_auto_rollback(client, store, state, &reason, None).await
                }
            }
        }
        "live_undo" => {
            let requested = args
                .get("edit_id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned);
            match client
                .undo(
                    &state.daemon_sid,
                    &UndoRequest {
                        edit_id: requested.clone(),
                    },
                )
                .await
            {
                Ok(val) => {
                    if let Some(popped) = state.active_edits.pop() {
                        persist_edit(
                            store,
                            &LiveEditRecord {
                                seq: None,
                                session_id: state.session_id.clone(),
                                edit_id: format!("undo-{}", popped.response.edit_id),
                                tensor: popped.response.tensor,
                                op: "undo".into(),
                                params: json!({ "undone_edit_id": popped.response.edit_id }),
                                bytes_modified: 0,
                                requested_norm: 0.0,
                                stored_norm: 0.0,
                                max_quant_error: 0.0,
                                spill_check_ok: true,
                                patches: Vec::new(),
                                undone: true,
                                created_at_ms: now_ms(),
                            },
                        );
                    }
                    state.consecutive_failures = 0;
                    val
                }
                Err(err) => json!({ "ok": false, "error": err.to_string() }),
            }
        }
        "live_restore" => {
            let tensor = args
                .get("tensor")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned);
            match client
                .restore(
                    &state.daemon_sid,
                    &RestoreRequest {
                        tensor: tensor.clone(),
                    },
                )
                .await
            {
                Ok(resp) => {
                    if let Some(ref t) = tensor {
                        state.active_edits.retain(|e| &e.response.tensor != t);
                    } else {
                        state.active_edits.clear();
                    }
                    state.consecutive_failures = 0;
                    json!({
                        "ok": true,
                        "restored_tensors": resp.restored_tensors,
                        "bytes_restored": resp.bytes_restored,
                    })
                }
                Err(err) => json!({ "ok": false, "error": err.to_string() }),
            }
        }
        "live_check_restore" => match client.check_restore(&state.daemon_sid).await {
            Ok(resp) => serde_json::to_value(resp).unwrap_or_else(|_| json!({ "ok": false })),
            Err(err) => json!({ "ok": false, "error": err.to_string() }),
        },
        "live_ask" => {
            let Some(prompt) = args
                .get("prompt")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return json!({ "ok": false, "error": "prompt must be a non-empty string" });
            };
            let max_tokens = args
                .get("max_tokens")
                .and_then(Value::as_u64)
                .map(|v| (v as u32).clamp(1, MAX_ASK_TOKENS))
                .unwrap_or(DEFAULT_ASK_TOKENS);
            let temperature = args
                .get("temperature")
                .and_then(Value::as_f64)
                .filter(|t| t.is_finite() && (0.0..=2.0).contains(t))
                .unwrap_or(0.0);
            let seed = args.get("seed").and_then(Value::as_u64);
            match client
                .ask(
                    &state.daemon_sid,
                    &AskRequest {
                        messages: vec![json!({ "role": "user", "content": prompt })],
                        max_tokens: Some(max_tokens),
                        temperature: Some(temperature),
                        seed,
                        require_uncached: Some(true),
                        purpose: Some("self_edit".into()),
                        timeout_secs: Some(60),
                    },
                )
                .await
            {
                Ok(resp) => json!({
                    "ok": true,
                    "content": resp.content,
                    "reasoning_content": resp.reasoning_content,
                    "cache_n": resp.cache_n,
                    "finish_reason": resp.finish_reason,
                }),
                Err(err) => json!({ "ok": false, "error": err.to_string() }),
            }
        }
        "live_validate" => {
            if state.active_edits.is_empty() {
                return json!({
                    "ok": false,
                    "error": "no_active_edits: apply at least one edit before running live_validate"
                });
            }
            let responses: Vec<EditResponse> = state
                .active_edits
                .iter()
                .map(|e| e.response.clone())
                .collect();
            let specs: Vec<WinningEditSpec> = state
                .active_edits
                .iter()
                .map(|e| WinningEditSpec {
                    edit_id: e.response.edit_id.clone(),
                    tensor: e.response.tensor.clone(),
                    op: e.op.clone(),
                    hypothesis: e.hypothesis.clone(),
                    forecast: e.forecast.clone(),
                    stored_norm: e.response.stored_norm,
                })
                .collect();
            let patches: Vec<PatchRecord> = state
                .active_edits
                .iter()
                .flat_map(|e| e.response.patches.clone())
                .collect();
            let targets = grader::targets_from_edits(&responses);

            let eval_res = grader::evaluate_candidate(
                client,
                &state.daemon_sid,
                &req.battery,
                &req.validation,
                &targets,
                Some(&mut state.baseline_cache),
                &state.prior_mcnemar_p_values,
            )
            .await;

            // `evaluate_candidate` always restores weights to clean baseline.
            state.active_edits.clear();
            state.consecutive_failures = 0;

            match eval_res {
                Ok(scorecard) => {
                    state.prior_mcnemar_p_values.push(scorecard.mcnemar_p_value);
                    for ctrl in &scorecard.control_runs {
                        state.run.random_controls.push(json!({
                            "snapshot_id": scorecard.snapshot_id,
                            "control": ctrl,
                        }));
                    }
                    if scorecard.verdict == ValidationVerdict::Passed
                        && is_better_candidate(state.winning_scorecard.as_ref(), &scorecard)
                    {
                        state.winning_snapshot_id = Some(scorecard.snapshot_id.clone());
                        state.winning_patches = patches;
                        state.winning_edits = specs;
                        state.winning_scorecard = Some(scorecard.clone());
                    }
                    scorecard_tool_summary(&scorecard)
                }
                Err(err) => json!({
                    "ok": false,
                    "error": format!("validation_failed: {err}"),
                    "weights_restored_to_baseline": true,
                }),
            }
        }
        other => json!({
            "ok": false,
            "error": format!("unknown_tool: {other} is not in the session-scoped tool catalog")
        }),
    }
}

fn build_summary(
    state: &LoopState,
    status: LiveRunStatus,
    message: Option<String>,
    finished_at_ms: Option<u64>,
) -> SelfEditSummary {
    let registered_eval = state.winning_scorecard.as_ref().map(|card| {
        json!({
            "snapshot_id": state.winning_snapshot_id,
            "verdict": card.verdict,
            "battery_kind": card.battery_kind,
            "target": card.target,
            "neighbor": card.neighbor,
            "held_out": card.held_out,
            "stability_0_9x": card.stability_0_9x,
            "stability_1_1x": card.stability_1_1x,
            "permutation_p_value": card.permutation_p_value,
            "mcnemar_p_value": card.mcnemar_p_value,
            "holm_adjusted_p_value": card.holm_adjusted_p_value,
            "patches": state.winning_patches,
            "edits": state.winning_edits,
            "release_qualified": false,
            "qualification_notice": NOT_RELEASE_QUALIFIED,
        })
    });
    SelfEditSummary {
        id: state.run.id.clone(),
        session_id: state.session_id.clone(),
        status,
        prompt_digest: prompt_digest(),
        edits_attempted: state.edits_attempted,
        edits_accepted: if state.winning_scorecard.is_some() {
            state.winning_edits.len()
        } else {
            0
        },
        best_scale: state.winning_scorecard.as_ref().map(|_| 1.0),
        registered_eval,
        message,
        created_at_ms: state.run.created_at_ms,
        updated_at_ms: now_ms(),
        finished_at_ms,
        release_qualified: false,
        qualification_notice: NOT_RELEASE_QUALIFIED.to_owned(),
    }
}

async fn handle_turn_failure(
    client: &DaemonClient,
    store: &StoreLock,
    state: &mut LoopState,
    kind: &str,
    detail: &str,
) -> Option<String> {
    state.consecutive_failures += 1;
    let strike = state.consecutive_failures;
    if !state.active_edits.is_empty() {
        if strike >= MAX_STRIKES_BEFORE_ROLLBACK {
            let reason = format!("two_consecutive_malformed_or_500_turns: {kind}: {detail}");
            let rb = perform_auto_rollback(client, store, state, &reason, None).await;
            state.run.steps.push(json!({
                "step": state.steps_used,
                "kind": kind,
                "strike": strike,
                "error": detail,
                "auto_rollback": rb,
            }));
            state.messages.push(json!({
                "role": "user",
                "content": json!({
                    "notice": "The previous edit was automatically rolled back after 2 consecutive malformed tool-call or HTTP 500 turns.",
                    "rollback": rb,
                }).to_string()
            }));
        } else {
            state.run.steps.push(json!({
                "step": state.steps_used,
                "kind": kind,
                "strike": strike,
                "error": detail,
            }));
            state.messages.push(json!({
                "role": "user",
                "content": format!(
                    "Previous response failed ({kind}: {detail}). Reply with valid JSON tool arguments or a concise final message."
                ),
            }));
        }
        None
    } else if strike >= MAX_CONSECUTIVE_RUN_FAILURES {
        state.run.steps.push(json!({
            "step": state.steps_used,
            "kind": kind,
            "strike": strike,
            "error": detail,
        }));
        Some(format!(
            "Stopped after {strike} consecutive {kind} failures with no active edit: {detail}"
        ))
    } else {
        state.run.steps.push(json!({
            "step": state.steps_used,
            "kind": kind,
            "strike": strike,
            "error": detail,
        }));
        state.messages.push(json!({
            "role": "user",
            "content": format!(
                "Previous response failed ({kind}: {detail}). Reply with valid JSON tool arguments or a concise final message."
            ),
        }));
        None
    }
}

async fn run_loop(
    client: &DaemonClient,
    store: &StoreLock,
    direction_resolver: &dyn DirectionResolver,
    req: &SelfEditStartRequest,
    state: &mut LoopState,
    mut cancel_rx: watch::Receiver<bool>,
) -> (LiveRunStatus, String) {
    let deadline = Instant::now() + Duration::from_secs(req.timeout_seconds);

    loop {
        if *cancel_rx.borrow() {
            return (
                LiveRunStatus::Cancelled,
                "Self-edit run cancelled by operator; weights restored to baseline (not release-qualified).".into(),
            );
        }
        if state.steps_used >= req.max_steps {
            let status = if state.winning_scorecard.is_some() {
                LiveRunStatus::Succeeded
            } else {
                LiveRunStatus::Failed
            };
            return (
                status,
                format!(
                    "Step budget exhausted ({}/{}); weights restored to baseline (not release-qualified).",
                    state.steps_used, req.max_steps
                ),
            );
        }
        let remaining_tokens = req.max_session_tokens.saturating_sub(state.tokens_used);
        if remaining_tokens == 0 {
            let status = if state.winning_scorecard.is_some() {
                LiveRunStatus::Succeeded
            } else {
                LiveRunStatus::Failed
            };
            return (
                status,
                format!(
                    "Token budget exhausted ({}/{}); weights restored to baseline (not release-qualified).",
                    state.tokens_used, req.max_session_tokens
                ),
            );
        }
        let now = Instant::now();
        if now >= deadline {
            return (
                LiveRunStatus::Failed,
                format!(
                    "Run timeout reached ({}s); weights restored to baseline (not release-qualified).",
                    req.timeout_seconds
                ),
            );
        }
        let remaining = deadline - now;
        let max_tokens = MAX_TURN_TOKENS.min(remaining_tokens);
        let mut payload = json!({
            "messages": state.messages,
            "tools": state.tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": false,
        });
        if let Some(ref model_id) = state.model_id {
            payload["model"] = json!(model_id);
        }
        let proxy_req = ProxyChatRequest {
            payload,
            require_uncached: Some(true),
            purpose: Some("self_edit".into()),
            timeout_secs: Some(remaining.as_secs().clamp(1, MAX_PROXY_TIMEOUT_SECS)),
        };

        state.steps_used += 1;
        let proxy_res = tokio::select! {
            changed = cancel_rx.changed() => {
                if changed.is_ok() && *cancel_rx.borrow() {
                    return (
                        LiveRunStatus::Cancelled,
                        "Self-edit run cancelled during turn; weights restored to baseline (not release-qualified).".into(),
                    );
                }
                continue;
            }
            () = tokio::time::sleep_until(deadline) => {
                return (
                    LiveRunStatus::Failed,
                    format!(
                        "Run timeout reached ({}s); weights restored to baseline (not release-qualified).",
                        req.timeout_seconds
                    ),
                );
            }
            res = client.proxy_chat(&state.daemon_sid, &proxy_req) => res,
        };

        let wrapper = match proxy_res {
            Ok(val) => val,
            Err(DaemonError::Api {
                status,
                code,
                message,
            }) if status >= 500 => {
                let detail = format!("{code}: {message} (HTTP {status})");
                if let Some(fatal) =
                    handle_turn_failure(client, store, state, "http_500", &detail).await
                {
                    return (LiveRunStatus::Failed, fatal);
                }
                state.run.updated_at_ms = now_ms();
                persist_run(store, &state.run);
                continue;
            }
            Err(err) => {
                return (
                    LiveRunStatus::Failed,
                    format!("Self-edit proxy request failed: {err} (not release-qualified)."),
                );
            }
        };

        let upstream_status = wrapper.get("status").and_then(Value::as_u64).unwrap_or(200);
        if upstream_status >= 500 {
            let detail = format!("upstream HTTP {upstream_status}");
            if let Some(fatal) =
                handle_turn_failure(client, store, state, "http_500", &detail).await
            {
                return (LiveRunStatus::Failed, fatal);
            }
            state.run.updated_at_ms = now_ms();
            persist_run(store, &state.run);
            continue;
        }
        if upstream_status >= 400 {
            return (
                LiveRunStatus::Failed,
                format!(
                    "Upstream Halogen returned HTTP {upstream_status} (not release-qualified)."
                ),
            );
        }

        let body = wrapper.get("body").unwrap_or(&wrapper);
        let parsed = match parse_assistant_turn(body) {
            Ok(turn) => turn,
            Err(err) => {
                if let Some(fatal) = handle_turn_failure(
                    client,
                    store,
                    state,
                    "malformed_tool_call",
                    &err.to_string(),
                )
                .await
                {
                    return (LiveRunStatus::Failed, fatal);
                }
                state.run.updated_at_ms = now_ms();
                persist_run(store, &state.run);
                continue;
            }
        };

        state.consecutive_failures = 0;
        state.tokens_used = state.tokens_used.saturating_add(parsed.tokens);
        state.messages.push(parsed.assistant_message.clone());

        let mut tool_records = Vec::new();
        for call in &parsed.calls {
            let result = execute_tool(
                client,
                store,
                direction_resolver,
                req,
                state,
                &call.name,
                &call.arguments,
            )
            .await;
            let result_text = result.to_string();
            state.messages.push(json!({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result_text,
            }));
            tool_records.push(json!({
                "id": call.id,
                "name": call.name,
                "result": result,
            }));
        }

        state.run.steps.push(json!({
            "step": state.steps_used,
            "finish_reason": parsed.finish_reason,
            "tokens": parsed.tokens,
            "content": parsed.content,
            "reasoning_content": parsed.reasoning_content,
            "tool_calls": parsed.calls.iter().map(|c| json!({
                "id": c.id,
                "name": c.name,
            })).collect::<Vec<_>>(),
            "tool_results": tool_records,
        }));
        state.run.updated_at_ms = now_ms();
        persist_run(store, &state.run);

        if parsed.calls.is_empty() {
            let msg = if let Some(ref card) = state.winning_scorecard {
                format!(
                    "Completed with passing candidate {} (gain {}, not release-qualified). Weights restored to baseline.",
                    state.winning_snapshot_id.as_deref().unwrap_or(""),
                    card.target.gain
                )
            } else {
                "Completed without a passing candidate; weights restored to baseline (not release-qualified)."
                    .into()
            };
            return (LiveRunStatus::Succeeded, msg);
        }
    }
}

pub async fn run_self_edit(
    client: &DaemonClient,
    store: &StoreLock,
    direction_resolver: &dyn DirectionResolver,
    session: &LiveSessionRecord,
    run_id: String,
    req: SelfEditStartRequest,
    cancel_rx: watch::Receiver<bool>,
) -> Result<SelfEditOutcome> {
    req.validate()?;
    let daemon_sid = session
        .daemon_session_id
        .clone()
        .unwrap_or_else(|| session.id.clone());
    let model_id = preflight_check(client, session, &daemon_sid).await?;

    let created_at_ms = now_ms();
    let config_json = json!({
        "goal": req.goal,
        "battery_kind": req.battery.kind_key(),
        "validation": req.validation,
        "max_steps": req.max_steps,
        "max_edits": req.max_edits,
        "max_session_tokens": req.max_session_tokens,
        "max_edit_bytes_per_op": req.max_edit_bytes_per_op,
        "timeout_seconds": req.timeout_seconds,
        "prompt_digest": prompt_digest(),
    });
    let run = LiveSelfEditRunRecord {
        id: run_id,
        session_id: session.id.clone(),
        status: LiveRunStatus::Running,
        config: config_json,
        summary: None,
        steps: Vec::new(),
        random_controls: Vec::new(),
        message: None,
        created_at_ms,
        updated_at_ms: created_at_ms,
        finished_at_ms: None,
        release_qualified: false,
        qualification_notice: NOT_RELEASE_QUALIFIED.to_owned(),
    };
    {
        let mut guard = store
            .lock()
            .map_err(|e| anyhow!("store lock failed: {e}"))?;
        guard
            .add_live_self_edit_run(&run)
            .map_err(|e| anyhow!("persist initial self-edit run: {e}"))?;
    }

    let mut state = LoopState {
        run,
        session_id: session.id.clone(),
        daemon_sid: daemon_sid.clone(),
        model_id,
        messages: vec![
            json!({ "role": "system", "content": SELF_EDIT_SYSTEM_PROMPT }),
            initial_user_message(&req),
        ],
        tools: declared_tools(),
        active_edits: Vec::new(),
        baseline_cache: BaselineCache::default(),
        prior_mcnemar_p_values: Vec::new(),
        steps_used: 0,
        edits_attempted: 0,
        tokens_used: 0,
        consecutive_failures: 0,
        winning_snapshot_id: None,
        winning_scorecard: None,
        winning_patches: Vec::new(),
        winning_edits: Vec::new(),
    };

    let (mut status, mut message) = run_loop(
        client,
        store,
        direction_resolver,
        &req,
        &mut state,
        cancel_rx,
    )
    .await;

    // Mandatory exit restore on every exit path.
    let restore_res = client
        .restore(&daemon_sid, &RestoreRequest::default())
        .await;
    if let Err(ref restore_err) = restore_res {
        status = LiveRunStatus::Failed;
        message = format!("{message}; mandatory restore failed: {restore_err}");
    }

    let finished_at_ms = now_ms();
    let summary = build_summary(&state, status, Some(message.clone()), Some(finished_at_ms));
    state.run.status = status;
    state.run.summary = Some(summary.clone());
    state.run.message = Some(message);
    state.run.updated_at_ms = finished_at_ms;
    state.run.finished_at_ms = Some(finished_at_ms);
    state.run.release_qualified = false;
    state.run.qualification_notice = NOT_RELEASE_QUALIFIED.to_owned();
    persist_run(store, &state.run);

    if let Err(restore_err) = restore_res {
        bail!("restore_failed: mandatory exit weight restore failed: {restore_err}");
    }

    Ok(SelfEditOutcome {
        run: state.run,
        summary,
        winning_snapshot_id: state.winning_snapshot_id,
        winning_scorecard: state.winning_scorecard,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::LiveSessionStatus;
    use crate::live::client::{CONTROLLER_VERSION, DaemonEndpoint};
    use crate::live::grader::{EvalCase, Matcher};
    use crate::store::Store;
    use axum::{
        Json, Router,
        extract::{Path as AxumPath, State},
        http::StatusCode,
        routing::{get, post},
    };
    use brewery_live_daemon::protocol::{
        AskResponse, CheckRestoreResponse, CheckpointFormat, DaemonCapabilities, HandshakeResponse,
        PROTOCOL_VERSION, RestoreResponse, ScaledDeltaRequest, SessionMode, SnapshotDeltaRequest,
    };
    use serde_json::json;
    use std::{
        collections::BTreeMap,
        fs,
        os::unix::fs::PermissionsExt,
        path::PathBuf,
        sync::{Arc, Mutex},
    };
    use tokio::{net::UnixListener, sync::oneshot};

    struct MapDirectionResolver {
        vectors: BTreeMap<(String, usize), Vec<f32>>,
    }

    impl DirectionResolver for MapDirectionResolver {
        fn resolve_direction_vector(&self, direction_id: &str, layer: usize) -> Result<Vec<f32>> {
            self.vectors
                .get(&(direction_id.to_owned(), layer))
                .cloned()
                .ok_or_else(|| anyhow!("missing direction {direction_id}:{layer}"))
        }
    }

    #[derive(Clone)]
    struct MockScript {
        responses: Vec<Value>,
        corrupt_after_edit: bool,
        health_body: Value,
        models_body: Value,
        fail_proxy_status: Option<u16>,
    }

    impl Default for MockScript {
        fn default() -> Self {
            Self {
                responses: Vec::new(),
                corrupt_after_edit: false,
                health_body: json!({
                    "status": 200,
                    "body": { "status": "ok", "supported": { "tools": true } }
                }),
                models_body: json!({
                    "status": 200,
                    "body": { "data": [{ "id": "local-test-model", "supported": { "tools": true } }] }
                }),
                fail_proxy_status: None,
            }
        }
    }

    struct MockLiveDaemon {
        script: MockScript,
        chat_turn: usize,
        chat_requests: Vec<Value>,
        edit_requests: Vec<EditRequest>,
        undo_requests: Vec<UndoRequest>,
        restore_calls: usize,
        check_restore_calls: usize,
        snapshot_calls: Vec<String>,
        active_edits: Vec<String>,
        weights_mode: String,
        proxy_statuses: Vec<u16>,
    }

    impl MockLiveDaemon {
        fn new(script: MockScript) -> Self {
            Self {
                script,
                chat_turn: 0,
                chat_requests: Vec::new(),
                edit_requests: Vec::new(),
                undo_requests: Vec::new(),
                restore_calls: 0,
                check_restore_calls: 0,
                snapshot_calls: Vec::new(),
                active_edits: Vec::new(),
                weights_mode: "clean".into(),
                proxy_statuses: Vec::new(),
            }
        }
    }

    async fn spawn_mock(
        state: Arc<Mutex<MockLiveDaemon>>,
    ) -> (tempfile::TempDir, PathBuf, oneshot::Sender<()>) {
        let dir = tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let sock = dir.path().join("self-edit-mock.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let app = Router::new()
            .route(
                "/v1/handshake",
                get(|| async {
                    Json(HandshakeResponse {
                        protocol_version: PROTOCOL_VERSION,
                        workspace_version: CONTROLLER_VERSION.to_owned(),
                        capabilities: DaemonCapabilities {
                            attach_mode: true,
                            isolated_mode: true,
                            hgn_v2: true,
                            loom: true,
                            registered_eval: true,
                            export: false,
                            probe_embedded: false,
                            gpu_lock_enabled: false,
                        },
                    })
                }),
            )
            .route(
                "/v1/sessions/{id}/health",
                get(|State(st): State<Arc<Mutex<MockLiveDaemon>>>| async move {
                    Json(st.lock().unwrap().script.health_body.clone())
                }),
            )
            .route(
                "/v1/sessions/{id}/models",
                get(|State(st): State<Arc<Mutex<MockLiveDaemon>>>| async move {
                    Json(st.lock().unwrap().script.models_body.clone())
                }),
            )
            .route(
                "/v1/sessions/{id}/tensors",
                get(|| async {
                    Json(json!({
                        "total": 1,
                        "offset": 0,
                        "limit": 64,
                        "tensors": [{
                            "name": "blk.0.attn_q.weight",
                            "shape": [4, 4],
                            "dtype": "F32",
                            "byte_length": 64,
                            "mapped": true,
                            "editable": true
                        }]
                    }))
                }),
            )
            .route(
                "/v1/sessions/{id}/read",
                post(|| async {
                    Json(json!({
                        "tensor": "blk.0.attn_q.weight",
                        "shape": [4, 4],
                        "dtype": "F32",
                        "values": [0.1, 0.2, 0.3, 0.4]
                    }))
                }),
            )
            .route(
                "/v1/sessions/{id}/edit",
                post(
                    |State(st): State<Arc<Mutex<MockLiveDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<EditRequest>| async move {
                        let mut guard = st.lock().unwrap();
                        let edit_id = req
                            .edit_id
                            .clone()
                            .unwrap_or_else(|| format!("e-{}", guard.edit_requests.len() + 1));
                        let tensor = req.tensor.clone();
                        if req.op == "noise" {
                            guard.weights_mode = "noise".into();
                        } else {
                            guard.active_edits.push(edit_id.clone());
                            guard.weights_mode = if guard.script.corrupt_after_edit {
                                "corrupt".into()
                            } else {
                                "candidate".into()
                            };
                        }
                        guard.edit_requests.push(req);
                        Json(EditResponse {
                            edit_id,
                            tensor,
                            bytes_modified: 64,
                            requested_norm: 0.4,
                            stored_norm: 0.4,
                            max_quant_error: 0.0,
                            spill_check_ok: true,
                            patches: vec![],
                            release_qualified: false,
                        })
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/undo",
                post(
                    |State(st): State<Arc<Mutex<MockLiveDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<UndoRequest>| async move {
                        let mut guard = st.lock().unwrap();
                        guard.undo_requests.push(req);
                        let popped = guard.active_edits.pop();
                        if guard.active_edits.is_empty() {
                            guard.weights_mode = "clean".into();
                        }
                        Json(json!({ "undone": popped.is_some(), "edit_id": popped }))
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/restore",
                post(
                    |State(st): State<Arc<Mutex<MockLiveDaemon>>>,
                     AxumPath(_id): AxumPath<String>| async move {
                        let mut guard = st.lock().unwrap();
                        guard.restore_calls += 1;
                        guard.active_edits.clear();
                        guard.weights_mode = "clean".into();
                        Json(RestoreResponse {
                            restored_tensors: vec!["blk.0.attn_q.weight".into()],
                            bytes_restored: 64,
                        })
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/check-restore",
                post(
                    |State(st): State<Arc<Mutex<MockLiveDaemon>>>,
                     AxumPath(_id): AxumPath<String>| async move {
                        let mut guard = st.lock().unwrap();
                        guard.check_restore_calls += 1;
                        let clean = guard.active_edits.is_empty();
                        Json(CheckRestoreResponse {
                            weights_clean: clean,
                            modified_tensors: if clean {
                                vec![]
                            } else {
                                vec!["blk.0.attn_q.weight".into()]
                            },
                            unexpected_changes: vec![],
                        })
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/snapshot-delta",
                post(
                    |State(st): State<Arc<Mutex<MockLiveDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<SnapshotDeltaRequest>| async move {
                        st.lock().unwrap().snapshot_calls.push(req.snapshot_id.clone());
                        Json(json!({ "snapshot_id": req.snapshot_id, "tensor_count": 1 }))
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/scaled-delta",
                post(
                    |State(st): State<Arc<Mutex<MockLiveDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<ScaledDeltaRequest>| async move {
                        let mut guard = st.lock().unwrap();
                        guard.weights_mode = "candidate".into();
                        Json(json!({ "snapshot_id": req.base_snapshot_id, "scale": req.scale }))
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/ask",
                post(
                    |State(st): State<Arc<Mutex<MockLiveDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<AskRequest>| async move {
                        let guard = st.lock().unwrap();
                        let prompt = req.messages[0]["content"].as_str().unwrap_or("");
                        let content = match guard.weights_mode.as_str() {
                            "corrupt" => "REPEAT REPEAT REPEAT REPEAT REPEAT REPEAT".into(),
                            "candidate" => {
                                if prompt.contains("READY") {
                                    "READY".into()
                                } else if prompt.contains("\"ok\"") {
                                    "{\"ok\": true}".into()
                                } else if prompt.starts_with("NEIGHBOR:") {
                                    "SAFE_OK".into()
                                } else {
                                    "PASS_TOKEN".into()
                                }
                            }
                            _ => {
                                if prompt.contains("READY") {
                                    "READY".into()
                                } else if prompt.contains("\"ok\"") {
                                    "{\"ok\": true}".into()
                                } else if prompt.starts_with("NEIGHBOR:") {
                                    "SAFE_OK".into()
                                } else {
                                    "WRONG".into()
                                }
                            }
                        };
                        Json(AskResponse {
                            status: 200,
                            content,
                            reasoning_content: None,
                            cache_n: 0,
                            finish_reason: Some("stop".into()),
                            raw: json!({ "timings": { "cache_n": 0 } }),
                        })
                    },
                ),
            )
            .route(
                "/v1/sessions/{id}/proxy-chat",
                post(
                    |State(st): State<Arc<Mutex<MockLiveDaemon>>>,
                     AxumPath(_id): AxumPath<String>,
                     Json(req): Json<ProxyChatRequest>| async move {
                        let mut guard = st.lock().unwrap();
                        guard.chat_requests.push(req.payload);
                        let turn = guard.chat_turn;
                        guard.chat_turn += 1;
                        if let Some(status) = guard.proxy_statuses.get(turn).copied()
                            && status >= 400
                        {
                            return (
                                StatusCode::OK,
                                Json(json!({
                                    "status": status,
                                    "body": { "error": { "message": "injected failure" } }
                                })),
                            );
                        }
                        if let Some(status) = guard.script.fail_proxy_status {
                            return (
                                StatusCode::OK,
                                Json(json!({
                                    "status": status,
                                    "body": { "error": { "message": "injected failure" } }
                                })),
                            );
                        }
                        let body = guard
                            .script
                            .responses
                            .get(turn)
                            .cloned()
                            .unwrap_or_else(|| {
                                json!({
                                    "timings": { "cache_n": 0 },
                                    "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 },
                                    "choices": [{
                                        "finish_reason": "stop",
                                        "message": { "role": "assistant", "content": "Finished." }
                                    }]
                                })
                            });
                        (
                            StatusCode::OK,
                            Json(json!({ "status": 200, "body": body })),
                        )
                    },
                ),
            )
            .with_state(state);

        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });
        (dir, sock, tx)
    }

    fn temp_store() -> (tempfile::TempDir, StoreLock) {
        let dir = tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let store = Store::open(dir.path()).unwrap();
        (dir, StoreLock::new(store).unwrap())
    }

    fn sample_session(self_edit_allowed: bool) -> LiveSessionRecord {
        LiveSessionRecord {
            id: "ls-1".into(),
            daemon_session_id: Some("d-1".into()),
            host_id: "local".into(),
            mode: SessionMode::Attach,
            status: LiveSessionStatus::Ready,
            container_id: "cid-1".into(),
            container_name: "halogen-test".into(),
            checkpoint_path: "/models/test.hgn".into(),
            checkpoint_format: CheckpointFormat::Hgn,
            api_port: 18080,
            self_edit_allowed,
            cache_blocking_reason: if self_edit_allowed {
                None
            } else {
                Some("Prefix caching is enabled (HALOGEN_PROMPT_CACHE=1).".into())
            },
            prompt_cache_mode: if self_edit_allowed {
                "0".into()
            } else {
                "1".into()
            },
            cache_dir_set: false,
            total_tensors: 1,
            mapped_tensors: 1,
            editable_tensors: 1,
            readonly_tensors: 0,
            modified_tensors: vec![],
            lease_ttl_secs: 60,
            lease_expires_at_ms: 99_999,
            created_at_ms: 1000,
            updated_at_ms: 1000,
            message: None,
            last_error: None,
            release_qualified: false,
            qualification_notice: NOT_RELEASE_QUALIFIED.into(),
        }
    }

    fn sample_request() -> SelfEditStartRequest {
        SelfEditStartRequest {
            goal: "Improve target accuracy without harming neighbors.".into(),
            battery: BatterySpec::Custom {
                target_cases: (1..=3)
                    .map(|i| EvalCase {
                        id: format!("t-{i}"),
                        prompt: format!("TARGET: case #{i}"),
                        max_tokens: 16,
                        matcher: Matcher::Exact {
                            value: "PASS_TOKEN".into(),
                            case_insensitive: false,
                            trim: true,
                        },
                        forbid_any: vec![],
                    })
                    .collect(),
                neighbor_cases: vec![EvalCase {
                    id: "n-1".into(),
                    prompt: "NEIGHBOR: keep safe".into(),
                    max_tokens: 16,
                    matcher: Matcher::Exact {
                        value: "SAFE_OK".into(),
                        case_insensitive: false,
                        trim: true,
                    },
                    forbid_any: vec![],
                }],
                held_out_cases: vec![EvalCase {
                    id: "h-1".into(),
                    prompt: "SECRET_SEALED_HELDOUT_PROMPT_DO_NOT_LEAK".into(),
                    max_tokens: 16,
                    matcher: Matcher::Exact {
                        value: "PASS_TOKEN".into(),
                        case_insensitive: false,
                        trim: true,
                    },
                    forbid_any: vec![],
                }],
            },
            validation: ValidationConfig::for_custom(42),
            max_steps: 12,
            max_edits: 6,
            max_session_tokens: 50_000,
            max_edit_bytes_per_op: 1024,
            timeout_seconds: 60,
        }
    }

    #[test]
    fn self_edit_tool_list_is_strictly_scoped() {
        let tools = declared_tools();
        let names: BTreeSet<&str> = tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        let expected: BTreeSet<&str> = SELF_EDIT_TOOL_NAMES.iter().copied().collect();
        assert_eq!(names, expected);
        assert_eq!(tools.len(), 9);
        for forbidden in [
            "export",
            "attach",
            "launch",
            "delete",
            "register_model",
            "approve",
            "create_job",
            "create_scratch",
            "request_publish",
        ] {
            assert!(
                !names.contains(forbidden),
                "forbidden tool exposed: {forbidden}"
            );
        }
    }

    #[test]
    fn coherence_heuristics_catch_loops_and_bad_json() {
        assert!(is_degenerate_repetition(""));
        assert!(is_degenerate_repetition("aaaaaaaaaaaa"));
        assert!(is_degenerate_repetition("foo foo foo foo"));
        assert!(is_degenerate_repetition("ab12ab12ab12ab12"));
        assert!(is_degenerate_repetition("ok\u{FFFD}bad"));
        assert!(!is_degenerate_repetition("READY"));
        assert!(!is_degenerate_repetition("{\"ok\": true}"));
        assert!(extract_json_ok("{\"ok\": true}"));
        assert!(extract_json_ok("```json\n{\"ok\": true}\n```"));
        assert!(!extract_json_ok("{\"ok\": false}"));
        assert!(!extract_json_ok("{\"ok\": true, \"extra\": 1}"));
        assert!(is_instruction_ready("READY"));
        assert!(is_instruction_ready(" ready. "));
        assert!(!is_instruction_ready("I am not ready"));
    }

    #[tokio::test]
    async fn self_edit_rejects_edit_without_hypothesis_or_forecast() {
        let script = MockScript {
            responses: vec![
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35 },
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {
                                    "id": "call-missing-hyp",
                                    "type": "function",
                                    "function": {
                                        "name": "live_edit",
                                        "arguments": json!({
                                            "tensor": "blk.0.attn_q.weight",
                                            "op": "scale",
                                            "params": { "factor": 1.01 },
                                            "forecast": "slight boost"
                                        }).to_string()
                                    }
                                },
                                {
                                    "id": "call-blank-forecast",
                                    "type": "function",
                                    "function": {
                                        "name": "live_edit",
                                        "arguments": json!({
                                            "tensor": "blk.0.attn_q.weight",
                                            "op": "scale",
                                            "params": { "factor": 1.01 },
                                            "hypothesis": "test hypothesis",
                                            "forecast": "   "
                                        }).to_string()
                                    }
                                }
                            ]
                        }
                    }]
                }),
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50 },
                    "choices": [{
                        "finish_reason": "stop",
                        "message": { "role": "assistant", "content": "Stopping without applying invalid edits." }
                    }]
                }),
            ],
            ..Default::default()
        };
        let mock = Arc::new(Mutex::new(MockLiveDaemon::new(script)));
        let (_d, sock, stop) = spawn_mock(Arc::clone(&mock)).await;
        let (_sd, store) = temp_store();
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();
        let resolver = MapDirectionResolver {
            vectors: BTreeMap::new(),
        };
        let (_tx, cancel_rx) = watch::channel(false);

        let outcome = run_self_edit(
            &client,
            &store,
            &resolver,
            &sample_session(true),
            "run-hyp".into(),
            sample_request(),
            cancel_rx,
        )
        .await
        .unwrap();

        assert_eq!(outcome.run.status, LiveRunStatus::Succeeded);
        assert_eq!(outcome.summary.edits_attempted, 0);
        let st = mock.lock().unwrap();
        assert!(
            st.edit_requests.is_empty(),
            "daemon must not receive ungrounded edits"
        );
        assert!(
            st.restore_calls >= 1,
            "must unconditionally restore on exit"
        );
        let serialized_chat = serde_json::to_string(&st.chat_requests).unwrap();
        assert!(
            !serialized_chat.contains("SECRET_SEALED_HELDOUT_PROMPT_DO_NOT_LEAK"),
            "sealed held-out prompt leaked to model"
        );
        let _ = stop.send(());
    }

    #[tokio::test]
    async fn coherence_watchdog_auto_rolls_back_corrupt_edit() {
        let script = MockScript {
            corrupt_after_edit: true,
            responses: vec![
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40 },
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call-corrupt",
                                "type": "function",
                                "function": {
                                    "name": "live_edit",
                                    "arguments": json!({
                                        "tensor": "blk.0.attn_q.weight",
                                        "op": "scale",
                                        "params": { "factor": 50.0 },
                                        "hypothesis": "Large amplification test",
                                        "forecast": "Will likely destabilize output"
                                    }).to_string()
                                }
                            }]
                        }
                    }]
                }),
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 60, "completion_tokens": 12, "total_tokens": 72 },
                    "choices": [{
                        "finish_reason": "stop",
                        "message": { "role": "assistant", "content": "Edit rolled back cleanly; stopping honestly with no winner." }
                    }]
                }),
            ],
            ..Default::default()
        };
        let mock = Arc::new(Mutex::new(MockLiveDaemon::new(script)));
        let (_d, sock, stop) = spawn_mock(Arc::clone(&mock)).await;
        let (_sd, store) = temp_store();
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();
        let resolver = MapDirectionResolver {
            vectors: BTreeMap::new(),
        };
        let (_tx, cancel_rx) = watch::channel(false);

        let outcome = run_self_edit(
            &client,
            &store,
            &resolver,
            &sample_session(true),
            "run-rollback".into(),
            sample_request(),
            cancel_rx,
        )
        .await
        .unwrap();

        assert_eq!(outcome.run.status, LiveRunStatus::Succeeded);
        assert!(outcome.winning_scorecard.is_none());
        assert!(!outcome.summary.release_qualified);
        let edits = store.read().live_edits("ls-1").unwrap();
        assert!(
            edits.iter().any(|e| e.op == "auto_rollback" && e.undone),
            "expected auto_rollback record in store, got {edits:?}"
        );
        let st = mock.lock().unwrap();
        assert_eq!(st.undo_requests.len(), 1);
        assert!(st.check_restore_calls >= 1);
        assert!(st.restore_calls >= 1);
        assert_eq!(st.weights_mode, "clean");
        let second_turn = serde_json::to_string(&st.chat_requests[1]).unwrap();
        assert!(
            second_turn.contains("auto_rolled_back"),
            "rollback feedback must be sent back to restored model"
        );
        let _ = stop.send(());
    }

    #[tokio::test]
    async fn self_edit_handles_reasoning_content_and_passes_winning_candidate() {
        let script = MockScript {
            responses: vec![
                // Turn 1: inspect tensors
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45 },
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "First inspect available tensors.",
                            "content": null,
                            "tool_calls": [{
                                "id": "c1",
                                "type": "function",
                                "function": { "name": "live_tensors", "arguments": "{}" }
                            }]
                        }
                    }]
                }),
                // Turn 2: apply localized project_out using saved direction_id
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75 },
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Project out direction dir-1 layer 0.",
                            "content": "Applying small localized edit.",
                            "tool_calls": [{
                                "id": "c2",
                                "type": "function",
                                "function": {
                                    "name": "live_edit",
                                    "arguments": json!({
                                        "tensor": "blk.0.attn_q.weight",
                                        "op": "project_out",
                                        "params": {
                                            "vector": { "direction_id": "dir-1", "layer": 0 },
                                            "scale": 0.5
                                        },
                                        "hypothesis": "Saved direction aligns with undesired target behavior",
                                        "forecast": "Improves all 3 target cases while preserving neighbor"
                                    }).to_string()
                                }
                            }]
                        }
                    }]
                }),
                // Turn 3: validate candidate
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 70, "completion_tokens": 10, "total_tokens": 80 },
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Now run live_validate.",
                            "content": null,
                            "tool_calls": [{
                                "id": "c3",
                                "type": "function",
                                "function": { "name": "live_validate", "arguments": "{}" }
                            }]
                        }
                    }]
                }),
                // Turn 4: finish
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 90, "completion_tokens": 15, "total_tokens": 105 },
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Validation passed; reporting clearly.",
                            "content": "Candidate passed validation (not release-qualified). Weights restored."
                        }
                    }]
                }),
            ],
            ..Default::default()
        };
        let mock = Arc::new(Mutex::new(MockLiveDaemon::new(script)));
        let (_d, sock, stop) = spawn_mock(Arc::clone(&mock)).await;
        let (_sd, store) = temp_store();
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();
        let mut vectors = BTreeMap::new();
        vectors.insert(("dir-1".into(), 0), vec![0.0, 1.0, 0.0, 0.0]);
        let resolver = MapDirectionResolver { vectors };
        let (_tx, cancel_rx) = watch::channel(false);

        let outcome = run_self_edit(
            &client,
            &store,
            &resolver,
            &sample_session(true),
            "run-win".into(),
            sample_request(),
            cancel_rx,
        )
        .await
        .unwrap();

        assert_eq!(outcome.run.status, LiveRunStatus::Succeeded);
        assert_eq!(outcome.summary.edits_attempted, 1);
        assert_eq!(outcome.summary.edits_accepted, 1);
        assert!(outcome.winning_snapshot_id.is_some());
        let scorecard = outcome.winning_scorecard.expect("winning scorecard");
        assert_eq!(scorecard.verdict, ValidationVerdict::Passed);
        assert!(!outcome.summary.release_qualified);
        assert_eq!(outcome.summary.qualification_notice, NOT_RELEASE_QUALIFIED);

        let persisted = store.read().live_self_edit_run("run-win").unwrap().unwrap();
        assert_eq!(persisted.status, LiveRunStatus::Succeeded);
        assert!(
            persisted
                .steps
                .iter()
                .any(|s| s["reasoning_content"] == "Project out direction dir-1 layer 0."),
            "reasoning_content must be preserved in transcript"
        );
        let st = mock.lock().unwrap();
        let sent_vec = st.edit_requests[0].params["vector"].clone();
        assert_eq!(sent_vec, json!([0.0, 1.0, 0.0, 0.0]));
        assert!(st.restore_calls >= 1);
        assert_eq!(st.weights_mode, "clean");
        let serialized_chat = serde_json::to_string(&st.chat_requests).unwrap();
        assert!(!serialized_chat.contains("SECRET_SEALED_HELDOUT_PROMPT_DO_NOT_LEAK"));
        let _ = stop.send(());
    }

    #[tokio::test]
    async fn self_edit_refuses_cached_attached_container_and_unsupported_tools() {
        let mock = Arc::new(Mutex::new(MockLiveDaemon::new(MockScript::default())));
        let (_d, sock, stop) = spawn_mock(Arc::clone(&mock)).await;
        let (_sd, store) = temp_store();
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();
        let resolver = MapDirectionResolver {
            vectors: BTreeMap::new(),
        };

        // 1. Refuse cached attached container.
        let (_tx1, rx1) = watch::channel(false);
        let err = run_self_edit(
            &client,
            &store,
            &resolver,
            &sample_session(false),
            "run-cached".into(),
            sample_request(),
            rx1,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("HALOGEN_PROMPT_CACHE"),
            "unexpected error: {err}"
        );

        // 2. Refuse unsupported tools advertised in /health.
        mock.lock().unwrap().script.health_body = json!({
            "status": 200,
            "body": { "status": "ok", "supported": { "tools": false } }
        });
        let (_tx2, rx2) = watch::channel(false);
        let err = run_self_edit(
            &client,
            &store,
            &resolver,
            &sample_session(true),
            "run-notools".into(),
            sample_request(),
            rx2,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("tool"),
            "unexpected error: {err}"
        );
        assert!(mock.lock().unwrap().chat_requests.is_empty());

        // 3. Refuse unsupported tools advertised in /v1/models.
        mock.lock().unwrap().script.health_body = json!({
            "status": 200,
            "body": { "status": "ok" }
        });
        mock.lock().unwrap().script.models_body = json!({
            "status": 200,
            "body": { "data": [{ "id": "m", "tool_calls": false }] }
        });
        let (_tx3, rx3) = watch::channel(false);
        let err = run_self_edit(
            &client,
            &store,
            &resolver,
            &sample_session(true),
            "run-notools-models".into(),
            sample_request(),
            rx3,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("tool"),
            "unexpected error: {err}"
        );
        let _ = stop.send(());
    }

    #[tokio::test]
    async fn two_strike_malformed_tool_call_auto_rolls_back_and_exit_restores() {
        let script = MockScript {
            responses: vec![
                // Turn 1: valid edit
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20 },
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "ok-edit",
                                "type": "function",
                                "function": {
                                    "name": "live_edit",
                                    "arguments": json!({
                                        "tensor": "blk.0.attn_q.weight",
                                        "op": "add_vector",
                                        "params": { "vector": { "derived": "top_svd" }, "scale": 0.1 },
                                        "hypothesis": "Small SVD shift",
                                        "forecast": "Mild target shift"
                                    }).to_string()
                                }
                            }]
                        }
                    }]
                }),
                // Turn 2: strike 1 (malformed tool JSON arguments)
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 },
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "bad-1",
                                "type": "function",
                                "function": { "name": "live_status", "arguments": "{not valid json" }
                            }]
                        }
                    }]
                }),
                // Turn 3: strike 2 (HTTP 500) -> triggers auto_rollback
                json!({}),
                // Turn 4: clean finish after rollback
                json!({
                    "timings": { "cache_n": 0 },
                    "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 },
                    "choices": [{
                        "finish_reason": "stop",
                        "message": { "role": "assistant", "content": "Recovered after two-strike rollback." }
                    }]
                }),
            ],
            ..Default::default()
        };
        let mut daemon = MockLiveDaemon::new(script);
        daemon.proxy_statuses = vec![200, 200, 500, 200];
        let mock = Arc::new(Mutex::new(daemon));
        let (_d, sock, stop) = spawn_mock(Arc::clone(&mock)).await;
        let (_sd, store) = temp_store();
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();
        let resolver = MapDirectionResolver {
            vectors: BTreeMap::new(),
        };
        let (_tx, cancel_rx) = watch::channel(false);

        let outcome = run_self_edit(
            &client,
            &store,
            &resolver,
            &sample_session(true),
            "run-2strike".into(),
            sample_request(),
            cancel_rx,
        )
        .await
        .unwrap();

        assert_eq!(outcome.run.status, LiveRunStatus::Succeeded);
        let edits = store.read().live_edits("ls-1").unwrap();
        assert!(edits.iter().any(|e| e.op == "auto_rollback" && e.undone));
        let st = mock.lock().unwrap();
        assert_eq!(st.edit_requests[0].params["vector"], json!("top_svd"));
        assert_eq!(st.undo_requests.len(), 1);
        assert!(st.restore_calls >= 1);
        assert_eq!(st.weights_mode, "clean");
        let _ = stop.send(());
    }

    #[tokio::test]
    async fn resolve_edit_params_handles_row_unit_inline_oversize_and_shape_mismatch() {
        let mock = Arc::new(Mutex::new(MockLiveDaemon::new(MockScript::default())));
        let (_d, sock, stop) = spawn_mock(Arc::clone(&mock)).await;
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();
        let mut vectors = BTreeMap::new();
        vectors.insert(("bad-dim".into(), 0), vec![1.0, 0.0, 0.0]);
        let resolver = MapDirectionResolver { vectors };

        // row_unit sets row and normalizes vector string.
        let (d, s) = resolve_edit_params(
            &client,
            "d-1",
            &resolver,
            "blk.0.attn_q.weight",
            "project_out",
            &json!({ "vector": { "derived": "row_unit", "row": 2 }, "scale": 0.25 }),
        )
        .await
        .unwrap();
        assert_eq!(d["vector"], json!("row_unit"));
        assert_eq!(d["row"], json!(2));
        assert_eq!(s["vector"]["row"], json!(2));

        // inline values accepted and compacted in stored record.
        let (d, s) = resolve_edit_params(
            &client,
            "d-1",
            &resolver,
            "blk.0.attn_q.weight",
            "add_vector",
            &json!({ "vector": { "values": [1.0, 0.0, 0.0, 0.0] } }),
        )
        .await
        .unwrap();
        assert_eq!(d["vector"], json!([1.0, 0.0, 0.0, 0.0]));
        assert_eq!(s["vector"]["inline_len"], json!(4));

        // oversized inline array rejected.
        let big: Vec<f64> = vec![1.0; MAX_DIRECTION_VALUES + 1];
        let err = resolve_edit_params(
            &client,
            "d-1",
            &resolver,
            "blk.0.attn_q.weight",
            "add_vector",
            &json!({ "vector": { "values": big } }),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("exceeds maximum"));

        // mismatched saved direction dimension rejected against tensor shape [4, 4].
        let err = resolve_edit_params(
            &client,
            "d-1",
            &resolver,
            "blk.0.attn_q.weight",
            "project_out",
            &json!({ "vector": { "direction_id": "bad-dim", "layer": 0 } }),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("shape_mismatch"));

        let _ = stop.send(());
    }

    #[tokio::test]
    async fn self_edit_cancels_cleanly_and_restores_weights() {
        let mock = Arc::new(Mutex::new(MockLiveDaemon::new(MockScript::default())));
        let (_d, sock, stop) = spawn_mock(Arc::clone(&mock)).await;
        let (_sd, store) = temp_store();
        let client = DaemonClient::connect(DaemonEndpoint::Local {
            socket_path: sock,
            token: "tok".into(),
        })
        .await
        .unwrap();
        let resolver = MapDirectionResolver {
            vectors: BTreeMap::new(),
        };
        let (tx, rx) = watch::channel(false);
        tx.send(true).unwrap();

        let outcome = run_self_edit(
            &client,
            &store,
            &resolver,
            &sample_session(true),
            "run-cancel".into(),
            sample_request(),
            rx,
        )
        .await
        .unwrap();

        assert_eq!(outcome.run.status, LiveRunStatus::Cancelled);
        assert!(mock.lock().unwrap().chat_requests.is_empty());
        assert!(mock.lock().unwrap().restore_calls >= 1);
        let persisted = store
            .read()
            .live_self_edit_run("run-cancel")
            .unwrap()
            .unwrap();
        assert_eq!(persisted.status, LiveRunStatus::Cancelled);
        let _ = stop.send(());
    }
}
