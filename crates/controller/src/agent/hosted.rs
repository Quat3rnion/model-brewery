use super::{Kind, MAX_CONTEXT, Provider, Summary, has_secret};
use reqwest::{Client, header::HeaderValue};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};
use uuid::Uuid;

const SYSTEM: &str = include_str!("system_prompt.md");
const MALFORMED: &str = "The provider returned an unsupported tool-use response.";
const SECRET: &str = "The provider returned private data. The session stopped.";
const RESPONSE_BYTES: usize = 128 * 1024;
const MAX_CALLS_PER_TURN: usize = 16;
const ERROR_BYTES: usize = 4 * 1024;
const ERROR_CHARS: usize = 500;
const MAX_ATTEMPTS: usize = 3;
const RETRY_BASE_MS: u64 = 250;
const MAX_RETRY_AFTER_SECS: u64 = 5;
const COMPACT_THRESHOLD: usize = MAX_CONTEXT * 3 / 4;
const COMPACT_MIN_BYTES: usize = 512;
const KEY_PREFIXES: &[&str] = &[
    "sk-ant-api03-",
    "sk-ant-api01-",
    "sk-ant-",
    "sk-proj-",
    "sk-svcacct-",
    "sk-admin-",
    "sk-or-v1-",
    "sk-",
    "gsk_",
    "xai-",
    "hf_",
];
/// The agent-only tool that declares more of the MCP catalog to the provider.
pub(super) const LOAD_TOOLS: &str = "load_tools";
/// Declared in each request. `load_tools` declares all others on demand.
const CORE_TOOLS: &[&str] = &["get_state", "list_models", "get_job"];
const MAX_LOAD: usize = 8;
const CACHE_DIVISOR: u64 = 10;
/// Schema keywords that hosted providers reject at the root of a tool schema.
const ROOT_RULES: [&str; 5] = ["oneOf", "anyOf", "allOf", "enum", "not"];

#[cfg(test)]
#[test]
fn system_prompt_uses_catalog_tools_and_reserves_approval_for_operator() {
    const OPERATOR_ONLY: &str = "Approval and deployment are operator-only.";
    let catalog = crate::mcp::Server::new(axum::Router::new()).list();
    let mut tools: BTreeSet<_> = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    tools.insert(LOAD_TOOLS);

    // Backticks mark tools and the exact field names and values below.
    let schema_terms = BTreeSet::from([
        "all",
        "alphas",
        "behavior_direction",
        "dense",
        "direction_import",
        "experts",
        "final_gate",
        "flat",
        "job_kind",
        "l_out",
        "local",
        "last_k",
        "last_k_direction_id",
        "marker",
        "options.gguf_projection",
        "options.hgn_projection",
        "plain",
        "registered",
        "registered_marker",
        "reference_id",
        "reference_layer",
        "residual",
        "second_source_layer",
        "tune",
    ]);
    let parts: Vec<_> = SYSTEM.split('`').collect();
    assert_eq!(parts.len() % 2, 1, "unpaired backtick in system prompt");
    let referenced: BTreeSet<_> = parts.iter().skip(1).step_by(2).copied().collect();
    assert!(tools.is_disjoint(&schema_terms));
    assert_eq!(
        referenced,
        tools.union(&schema_terms).copied().collect(),
        "prompt tool or schema terms differ from the expected catalog"
    );
    for part in parts.iter().step_by(2) {
        assert!(!part.contains('_'), "unmarked identifier in system prompt");
    }

    assert_eq!(
        SYSTEM.lines().filter(|line| *line == OPERATOR_ONLY).count(),
        1
    );
    for word in SYSTEM
        .lines()
        .filter(|line| *line != OPERATOR_ONLY)
        .flat_map(|line| line.split(|c: char| !c.is_ascii_alphanumeric()))
    {
        let word = word.to_ascii_lowercase();
        assert!(
            !word.starts_with("approv") && !word.starts_with("deploy"),
            "operator action outside the operator-only line: {word}"
        );
    }
}

pub(super) struct Conversation {
    pub provider: Provider,
    client: Client,
    key: String,
    messages: Vec<Value>,
    /// Provider-safe declarations of the whole MCP catalog, by tool name.
    catalog: BTreeMap<String, Value>,
    job_kinds: BTreeMap<String, Value>,
    loaded: Vec<String>,
}

#[derive(Debug)]
pub(super) enum Failure {
    Context,
    Provider(String),
}

pub(super) struct Turn {
    pub texts: Vec<String>,
    pub calls: Vec<Call>,
    pub tokens: u64,
    pub limited: bool,
}

pub(super) struct Call {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

fn malformed() -> Failure {
    Failure::Provider(MALFORMED.into())
}

fn refused(message: &str) -> Failure {
    Failure::Provider(message.into())
}

/// One MCP tool in the form that hosted providers accept. The controller
/// still checks the full rule when the call arrives.
fn declaration(kind: Kind, name: &str, description: &str, mut schema: Value) -> Value {
    let mut description = description.to_owned();
    if let Some(root) = schema.as_object_mut() {
        let rules: Map<_, _> = ROOT_RULES
            .iter()
            .filter_map(|&key| Some((key.to_owned(), root.remove(key)?)))
            .collect();
        let rules = Value::Object(rules).to_string();
        // Large variant lists are not worth their tokens.
        if rules.len() > 2 && rules.len() <= 1024 {
            description.push_str(" Argument rule that the server checks: ");
            description.push_str(&rules);
        }
        root.insert("type".into(), json!("object"));
    }
    require_items(&mut schema);
    match kind {
        Kind::Anthropic => {
            json!({"name":name, "description":description, "input_schema":schema})
        }
        Kind::Openai => json!({
            "type":"function",
            "function":{"name":name, "description":description, "parameters":schema}
        }),
    }
}

fn require_items(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if map.get("type").is_some_and(|kind| kind == "array") && !map.contains_key("items") {
                map.insert("items".into(), json!({}));
            }
            map.values_mut().for_each(require_items);
        }
        Value::Array(items) => items.iter_mut().for_each(require_items),
        _ => {}
    }
}

impl Conversation {
    pub fn new(
        client: Client,
        provider: Provider,
        key: String,
        catalog: &Value,
        job_kinds: &BTreeMap<String, Value>,
        input: &Summary,
    ) -> Self {
        let mut messages = Vec::new();
        if provider.kind == Kind::Openai {
            messages.push(json!({"role":"system","content":SYSTEM}));
        }
        let task = json!({"goal":input.goal,"target_model_id":input.model_id}).to_string();
        messages.push(json!({"role":"user","content":task}));
        let mut catalog: BTreeMap<_, _> = catalog["tools"]
            .as_array()
            .expect("MCP tool catalog")
            .iter()
            .map(|tool| {
                let name = tool["name"].as_str().expect("tool name");
                let mut description = tool["description"].as_str().unwrap_or_default();
                let mut schema = tool["inputSchema"].clone();
                // The options of all job kinds are too large for each request.
                if name == "create_job" {
                    description = "Queue one job. The controller checks the options of the kind. Read them first with load_tools and job_kind. Check get_state first. Retry only with the same idempotency_key and arguments. Poll get_job.";
                    let fields = &schema["properties"];
                    schema = json!({"type":"object","additionalProperties":false,
                        "required":["kind","idempotency_key"],
                        "properties":{
                            "kind":{"type":"string","enum":job_kinds.keys().collect::<Vec<_>>()},
                            "host":{"type":"string"},
                            "input_ids":{"type":"array","items":{"type":"string"}},
                            "options":{"type":"object"},
                            "prompt":{"type":"string"},
                            "prompt_id":{"type":"string"},
                            "idempotency_key":fields["idempotency_key"],
                            "allow_duplicate":fields["allow_duplicate"]
                        }});
                }
                (
                    name.to_owned(),
                    declaration(provider.kind, name, description, schema),
                )
            })
            .collect();
        let load = json!({"type":"object","additionalProperties":false,"properties":{
            "names":{"type":"array","maxItems":MAX_LOAD,
                "items":{"type":"string","enum":catalog.keys().collect::<Vec<_>>()}},
            "job_kind":{"type":"string","description":"A create_job kind. Returns the rules of its arguments."}
        }});
        let load = declaration(
            provider.kind,
            LOAD_TOOLS,
            "Declare more workbench tools, so that you can call them in the next turn. All tools are listed in names.",
            load,
        );
        catalog.insert(LOAD_TOOLS.into(), load);
        Self {
            provider,
            client,
            key,
            messages,
            catalog,
            job_kinds: job_kinds.clone(),
            loaded: Vec::new(),
        }
    }

    /// Run `load_tools`. Returns the tool result and whether it failed.
    pub fn load(&mut self, args: &Value) -> (Value, bool) {
        let failed = |message: &str| (json!({"error":message}), true);
        let names = match args.get("names") {
            None => Vec::new(),
            Some(Value::Array(names)) if names.len() <= MAX_LOAD => {
                match names
                    .iter()
                    .map(|name| {
                        name.as_str()
                            .filter(|name| self.catalog.contains_key(*name))
                            .map(str::to_owned)
                    })
                    .collect::<Option<Vec<_>>>()
                {
                    Some(names) => names,
                    None => return failed("unknown tool name"),
                }
            }
            Some(_) => return failed("names must be an array of at most 8 tool names"),
        };
        let mut result = json!({"loaded":names});
        if let Some(kind) = args.get("job_kind") {
            match kind.as_str().and_then(|kind| self.job_kinds.get(kind)) {
                Some(schema) => result["job_kind_schema"] = schema.clone(),
                None => return failed("unknown job_kind"),
            }
        }
        for name in names {
            if name != LOAD_TOOLS
                && !CORE_TOOLS.contains(&name.as_str())
                && !self.loaded.contains(&name)
            {
                self.loaded.push(name);
            }
        }
        (result, false)
    }

    fn tools(&self) -> Vec<Value> {
        let mut tools: Vec<Value> = std::iter::once(LOAD_TOOLS)
            .chain(CORE_TOOLS.iter().copied())
            .chain(self.loaded.iter().map(String::as_str))
            .filter_map(|name| self.catalog.get(name).cloned())
            .collect();
        if self.provider.kind == Kind::Anthropic {
            // Cache the fixed core tools even after `load_tools` appends new
            // tools, and cache the full tool prefix at the end.
            let core_end = CORE_TOOLS.len();
            if !self.loaded.is_empty()
                && let Some(core_last) = tools.get_mut(core_end).and_then(Value::as_object_mut)
            {
                core_last.insert("cache_control".into(), json!({"type":"ephemeral"}));
            }
            if let Some(last) = tools.last_mut().and_then(Value::as_object_mut) {
                last.insert("cache_control".into(), json!({"type":"ephemeral"}));
            }
        }
        tools
    }

    fn build_request_body(&self, max: u64) -> Value {
        let provider = &self.provider;
        let limit = if provider.uses_max_completion_tokens() {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        let mut messages = self.messages.clone();
        if provider.kind == Kind::Anthropic
            && messages.len() > 1
            && let Some(last) = messages.last_mut()
            && last["role"] == "user"
            && let Some(blocks) = last["content"].as_array_mut()
            && let Some(last_block) = blocks.last_mut().and_then(Value::as_object_mut)
        {
            last_block.insert("cache_control".into(), json!({"type":"ephemeral"}));
        }
        let mut body = json!({"model":provider.model,"messages":messages,"tools":self.tools()});
        body[limit] = json!(max);
        if provider.kind == Kind::Anthropic {
            // Cache the tools and the system prompt, which do not change
            // between turns.
            body["system"] = json!([
                {"type":"text","text":SYSTEM,"cache_control":{"type":"ephemeral"}}
            ]);
        }
        body
    }

    /// Compact oldest large tool results into concise stubs while keeping the
    /// most recent turn intact. Returns `true` if any message was shortened.
    fn compact_oldest_tool_results(&mut self, target_bytes: usize, max: u64) -> bool {
        let last_assistant_idx = self
            .messages
            .iter()
            .rposition(|msg| msg["role"] == "assistant");
        let Some(keep_from) = last_assistant_idx else {
            return false;
        };
        let mut changed = false;
        let mut current = serde_json::to_vec(&self.build_request_body(max))
            .map_or(usize::MAX, |bytes| bytes.len());
        if current <= target_bytes {
            return false;
        }
        for msg in &mut self.messages[..keep_from] {
            if current <= target_bytes {
                break;
            }
            match self.provider.kind {
                Kind::Anthropic => {
                    if msg["role"] != "user" {
                        continue;
                    }
                    let Some(blocks) = msg["content"].as_array_mut() else {
                        continue;
                    };
                    for block in blocks {
                        if current <= target_bytes {
                            break;
                        }
                        if block["type"] != "tool_result" {
                            continue;
                        }
                        let Some(old) = block["content"].as_str() else {
                            continue;
                        };
                        if old.len() < COMPACT_MIN_BYTES {
                            continue;
                        }
                        let stub = compact_tool_result(old);
                        if stub.len() < old.len() {
                            current = current.saturating_sub(old.len() - stub.len());
                            block["content"] = Value::String(stub);
                            changed = true;
                        }
                    }
                }
                Kind::Openai => {
                    if msg["role"] != "tool" {
                        continue;
                    }
                    let Some(old) = msg["content"].as_str() else {
                        continue;
                    };
                    if old.len() < COMPACT_MIN_BYTES {
                        continue;
                    }
                    let stub = compact_tool_result(old);
                    if stub.len() < old.len() {
                        current = current.saturating_sub(old.len() - stub.len());
                        msg["content"] = Value::String(stub);
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    pub fn contains_secret(&self, value: &Value) -> bool {
        has_secret(value, &self.key)
    }

    pub async fn turn(&mut self, used: u64) -> Result<Turn, Failure> {
        let max = self
            .provider
            .max_tokens
            .min(self.provider.max_session_tokens.saturating_sub(used));
        let mut bytes =
            serde_json::to_vec(&self.build_request_body(max)).map_err(|_| malformed())?;
        if bytes.len() > COMPACT_THRESHOLD
            && self.compact_oldest_tool_results(COMPACT_THRESHOLD, max)
        {
            bytes = serde_json::to_vec(&self.build_request_body(max)).map_err(|_| malformed())?;
        }
        if bytes.len() > MAX_CONTEXT {
            return Err(Failure::Context);
        }
        let provider = &self.provider;
        let (suffix, auth, header) = match provider.kind {
            Kind::Anthropic => ("/messages", self.key.clone(), "x-api-key"),
            Kind::Openai => (
                "/chat/completions",
                format!("Bearer {}", self.key),
                "authorization",
            ),
        };
        let mut auth =
            HeaderValue::from_str(&auth).map_err(|_| refused("Set a valid provider API key."))?;
        auth.set_sensitive(true);
        let url = format!("{}{suffix}", provider.base_url);
        let transport_error = |error: reqwest::Error| {
            refused(if error.is_timeout() {
                "The provider request reached its time limit."
            } else {
                "The controller could not contact the provider."
            })
        };

        let mut response_bytes = Vec::new();
        for attempt in 0..MAX_ATTEMPTS {
            let mut request = self
                .client
                .post(&url)
                .header(header, auth.clone())
                .header("Content-Type", "application/json")
                .body(bytes.clone());
            if provider.kind == Kind::Anthropic {
                request = request.header("anthropic-version", "2023-06-01");
            }
            let mut reply = match request.send().await {
                Ok(reply) => reply,
                Err(error) => {
                    if attempt + 1 < MAX_ATTEMPTS {
                        tokio::time::sleep(retry_delay(attempt, None)).await;
                        continue;
                    }
                    return Err(transport_error(error));
                }
            };
            if !reply.status().is_success() {
                let status = reply.status();
                let code = status.as_u16();
                if matches!(code, 408 | 429 | 500..=599) && attempt + 1 < MAX_ATTEMPTS {
                    let retry_after = parse_retry_after(reply.headers());
                    tokio::time::sleep(retry_delay(attempt, retry_after)).await;
                    continue;
                }
                let message = match code {
                    // These texts can echo part of the key. Do not read them.
                    401 | 403 => {
                        return Err(refused(
                            "The provider rejected the API key or access to the model.",
                        ));
                    }
                    429 => "The provider reached a request limit",
                    _ => "The provider rejected the request",
                };
                // Never follow or show a redirect.
                let detail = if status.is_redirection() {
                    None
                } else {
                    error_text(&mut reply, &self.key).await
                };
                return Err(Failure::Provider(match detail {
                    Some(detail) => format!("{message} (HTTP {code}): {detail}"),
                    None => format!("{message}."),
                }));
            }
            if reply
                .content_length()
                .is_some_and(|len| len > RESPONSE_BYTES as u64)
            {
                return Err(Failure::Context);
            }
            response_bytes.clear();
            let mut read_error = None;
            while let Some(chunk) = match reply.chunk().await {
                Ok(chunk) => chunk,
                Err(error) => {
                    read_error = Some(error);
                    None
                }
            } {
                if response_bytes.len() + chunk.len() > RESPONSE_BYTES {
                    return Err(Failure::Context);
                }
                response_bytes.extend_from_slice(&chunk);
            }
            if let Some(error) = read_error {
                if attempt + 1 < MAX_ATTEMPTS {
                    tokio::time::sleep(retry_delay(attempt, None)).await;
                    continue;
                }
                return Err(transport_error(error));
            }
            break;
        }
        let response: Value = serde_json::from_slice(&response_bytes).map_err(|_| malformed())?;
        if self.contains_secret(&response) {
            return Err(refused(SECRET));
        }
        let (turn, assistant) = match provider.kind {
            Kind::Anthropic => anthropic(&response)?,
            Kind::Openai => openai(&response)?,
        };
        if turn
            .calls
            .iter()
            .any(|call| self.contains_secret(&call.arguments))
        {
            return Err(refused(SECRET));
        }
        let mut ids = BTreeSet::new();
        if turn.calls.len() > MAX_CALLS_PER_TURN
            || turn.calls.iter().any(|call| {
                call.id.is_empty()
                    || call.id.len() > 200
                    || !ids.insert(&call.id)
                    || call.name.is_empty()
                    || call.name.len() > 128
                    || !call.arguments.is_object()
            })
        {
            return Err(malformed());
        }
        self.messages.push(assistant);
        Ok(turn)
    }

    pub fn add_results(&mut self, results: Vec<(String, String, bool)>) {
        match self.provider.kind {
            Kind::Anthropic => {
                let content: Vec<_> = results
                    .into_iter()
                    .map(|(id, text, error)| {
                        json!({
                            "type":"tool_result","tool_use_id":id,"content":text,"is_error":error,
                        })
                    })
                    .collect();
                self.messages.push(json!({"role":"user","content":content}));
            }
            Kind::Openai => {
                self.messages
                    .extend(results.into_iter().map(|(id, text, _)| {
                        json!({
                            "role":"tool","tool_call_id":id,"content":text,
                        })
                    }));
            }
        }
    }
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(|secs| Duration::from_secs(secs.min(MAX_RETRY_AFTER_SECS)))
}

fn retry_delay(attempt: usize, retry_after: Option<Duration>) -> Duration {
    if let Some(wait) = retry_after {
        return wait;
    }
    let base_ms = RETRY_BASE_MS.saturating_mul(1u64 << attempt.min(4));
    let jitter_ms = u64::from(Uuid::new_v4().as_bytes()[0]) % (base_ms / 2).max(1);
    Duration::from_millis(base_ms + jitter_ms)
}

fn compact_tool_result(text: &str) -> String {
    let mut stub = Map::new();
    stub.insert("compacted".into(), Value::Bool(true));
    stub.insert("original_bytes".into(), json!(text.len()));
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(map)) => {
            const KEYS: &[&str] = &[
                "id",
                "state",
                "status",
                "stage",
                "kind",
                "model_id",
                "scratch_id",
                "sha256",
                "artifact_model_id",
                "rotation_list_id",
                "final_revision_id",
                "total",
                "next_offset",
                "next_cursor",
                "qualification",
                "calibrated",
            ];
            for &key in KEYS {
                if let Some(val) = map.get(key)
                    && !val.is_null()
                    && (val.is_string() || val.is_number() || val.is_boolean())
                {
                    stub.insert(key.into(), val.clone());
                }
            }
            for &key in &["error", "progress"] {
                if let Some(val) = map.get(key).and_then(Value::as_str) {
                    let short: String = val.chars().take(200).collect();
                    stub.insert(key.into(), Value::String(short));
                }
            }
            if let Some(job_ids) = map.get("job_ids")
                && job_ids.is_object()
                && serde_json::to_vec(job_ids).is_ok_and(|bytes| bytes.len() <= 512)
            {
                stub.insert("job_ids".into(), job_ids.clone());
            }
            if let Some(err) = map
                .get("details")
                .and_then(|d| d.get("error"))
                .and_then(Value::as_str)
            {
                let short: String = err.chars().take(200).collect();
                stub.entry("error").or_insert_with(|| Value::String(short));
            }
            if let Some(result) = map.get("result").and_then(Value::as_object) {
                for &key in &["id", "scratch_id", "rotation_list_id"] {
                    if let Some(val) = result.get(key).filter(|v| v.is_string()) {
                        stub.entry(key).or_insert_with(|| val.clone());
                    }
                }
            }
        }
        Ok(Value::Array(items)) => {
            stub.insert("items".into(), json!(items.len()));
        }
        _ => {}
    }
    Value::Object(stub).to_string()
}

fn text(value: &Value) -> Result<&str, Failure> {
    value.as_str().ok_or_else(malformed)
}

fn count(usage: &Value, input: &str, output: &str) -> Result<u64, Failure> {
    let a = usage[input].as_u64().ok_or_else(malformed)?;
    let b = usage[output].as_u64().ok_or_else(malformed)?;
    a.checked_add(b).ok_or_else(malformed)
}

fn optional_u64(value: &Value) -> Result<u64, Failure> {
    if value.is_null() {
        Ok(0)
    } else {
        value.as_u64().ok_or_else(malformed)
    }
}

/// True when `message` echoes the full key or a meaningful substring of its
/// secret body, without falsely matching generic provider key prefixes such as
/// `sk-proj-` or `sk-ant-api03-`.
fn echoes_secret(message: &str, key: &str) -> bool {
    if message.contains(key) {
        return true;
    }
    let body = KEY_PREFIXES
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
        .filter(|rest| rest.len() >= 8)
        .unwrap_or(key);
    let window_len = body.len().min(10);
    if window_len < 8 || message.len() < window_len {
        return false;
    }
    body.as_bytes().windows(window_len).any(|part| {
        message
            .as_bytes()
            .windows(window_len)
            .any(|window| window == part)
    })
}

/// The provider's own error message, bounded, and never with part of the key.
async fn error_text(reply: &mut reqwest::Response, key: &str) -> Option<String> {
    let mut bytes = Vec::new();
    while bytes.len() < ERROR_BYTES {
        match reply.chunk().await {
            Ok(Some(chunk)) => bytes.extend_from_slice(&chunk),
            _ => break,
        }
    }
    bytes.truncate(ERROR_BYTES);
    let text = String::from_utf8_lossy(&bytes);
    // A long message can be cut in the middle of the JSON document.
    let message = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|value| {
            value["error"]["message"]
                .as_str()
                .or_else(|| value["error"].as_str())
                .or_else(|| value["message"].as_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| text.into_owned());
    let echoes_key = echoes_secret(&message, key);
    let message: String = message
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(ERROR_CHARS)
        .collect();
    (!echoes_key && !message.trim().is_empty()).then(|| message.trim().to_owned())
}

fn anthropic(reply: &Value) -> Result<(Turn, Value), Failure> {
    let usage = &reply["usage"];
    // A cache read costs about a tenth of new input, so it counts a tenth.
    let tokens = [
        usage["cache_creation_input_tokens"].as_u64().unwrap_or(0),
        usage["cache_read_input_tokens"].as_u64().unwrap_or(0) / CACHE_DIVISOR,
    ]
    .into_iter()
    .try_fold(
        count(usage, "input_tokens", "output_tokens")?,
        |sum, part| sum.checked_add(part).ok_or_else(malformed),
    )?;
    let reason = text(&reply["stop_reason"])?;
    let mut turn = Turn {
        texts: vec![],
        calls: vec![],
        tokens,
        limited: reason == "max_tokens",
    };
    let mut content = Vec::new();
    for block in reply["content"].as_array().ok_or_else(malformed)? {
        match text(&block["type"])? {
            "text" => {
                let text = text(&block["text"])?;
                turn.texts.push(text.to_owned());
                content.push(json!({"type":"text","text":text}));
            }
            "tool_use" => {
                let call = Call {
                    id: text(&block["id"])?.to_owned(),
                    name: text(&block["name"])?.to_owned(),
                    arguments: block["input"].clone(),
                };
                content.push(
                    json!({"type":"tool_use","id":call.id,"name":call.name,"input":call.arguments}),
                );
                turn.calls.push(call);
            }
            "thinking" => {
                text(&block["thinking"])?;
                if !block["signature"].is_null() {
                    text(&block["signature"])?;
                }
                content.push(block.clone());
            }
            "redacted_thinking" => {
                text(&block["data"])?;
                content.push(block.clone());
            }
            // Ignore non-tool metadata blocks safely instead of failing the session.
            _ => {}
        }
    }
    validate_end(
        &turn,
        reason,
        &["tool_use"],
        &["end_turn", "stop_sequence", "max_tokens"],
    )?;
    Ok((turn, json!({"role":"assistant","content":content})))
}

fn openai(reply: &Value) -> Result<(Turn, Value), Failure> {
    let usage = &reply["usage"];
    let tokens = if usage.is_null() {
        0
    } else if usage.is_object() {
        let prompt = optional_u64(&usage["prompt_tokens"])?;
        let completion = optional_u64(&usage["completion_tokens"])?;
        let total = optional_u64(&usage["total_tokens"])?;
        let cached = usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or_default()
            .min(prompt);
        prompt
            .checked_add(completion)
            .ok_or_else(malformed)?
            .max(total)
            - (cached - cached / CACHE_DIVISOR)
    } else {
        return Err(malformed());
    };
    let choice = &reply["choices"]
        .as_array()
        .filter(|choices| choices.len() == 1)
        .ok_or_else(malformed)?[0];
    let reason = text(&choice["finish_reason"])?;
    let message = &choice["message"];
    if message["role"] != "assistant" {
        return Err(malformed());
    }
    let mut turn = Turn {
        texts: vec![],
        calls: vec![],
        tokens,
        limited: reason == "length",
    };
    if !message["content"].is_null() {
        turn.texts.push(text(&message["content"])?.to_owned());
    }
    let mut assistant = json!({"role":"assistant","content":message["content"]});
    if !message["tool_calls"].is_null() {
        let mut calls = Vec::new();
        for block in message["tool_calls"].as_array().ok_or_else(malformed)? {
            if block["type"] != "function" {
                return Err(malformed());
            }
            let arguments = text(&block["function"]["arguments"])?;
            let call = Call {
                id: text(&block["id"])?.to_owned(),
                name: text(&block["function"]["name"])?.to_owned(),
                arguments: serde_json::from_str(arguments).map_err(|_| malformed())?,
            };
            calls.push(json!({
                "type":"function","id":call.id,"function":{"name":call.name,"arguments":arguments},
            }));
            turn.calls.push(call);
        }
        if !calls.is_empty() {
            assistant["tool_calls"] = json!(calls);
        }
    }
    validate_end(&turn, reason, &["tool_calls", "stop"], &["stop", "length"])?;
    Ok((turn, assistant))
}

fn validate_end(
    turn: &Turn,
    reason: &str,
    tool_reasons: &[&str],
    endings: &[&str],
) -> Result<(), Failure> {
    if (turn.calls.is_empty() && endings.contains(&reason))
        || (!turn.calls.is_empty() && tool_reasons.contains(&reason))
    {
        Ok(())
    } else {
        Err(malformed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_preserves_thinking_and_redacted_thinking_blocks() {
        let reply = json!({
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 50, "output_tokens": 20},
            "content": [
                {"type": "thinking", "thinking": "Step 1: check state", "signature": "sig_abc"},
                {"type": "redacted_thinking", "data": "opaque_blob"},
                {"type": "server_metadata", "info": 1},
                {"type": "text", "text": "Checking state."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_state", "input": {"capabilities_only": true}}
            ]
        });
        let (turn, assistant) = anthropic(&reply).unwrap();
        assert_eq!(turn.texts, vec!["Checking state."]);
        assert_eq!(turn.calls.len(), 1);
        let blocks = assistant["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 4);
        assert_eq!(blocks[0]["type"], "thinking");
        assert_eq!(blocks[0]["signature"], "sig_abc");
        assert_eq!(blocks[1]["type"], "redacted_thinking");
        assert_eq!(blocks[1]["data"], "opaque_blob");
        assert_eq!(blocks[2]["type"], "text");
        assert_eq!(blocks[3]["type"], "tool_use");
    }

    #[test]
    fn openai_accepts_missing_usage_and_stop_finish_reason_with_tool_calls() {
        let reply = json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "type": "function",
                        "id": "call_1",
                        "function": {"name": "list_models", "arguments": "{}"}
                    }]
                }
            }]
        });
        let (turn, assistant) = openai(&reply).unwrap();
        assert_eq!(turn.tokens, 0);
        assert_eq!(turn.calls.len(), 1);
        assert_eq!(turn.calls[0].name, "list_models");
        assert_eq!(assistant["tool_calls"].as_array().unwrap().len(), 1);

        // Empty tool_calls array on a final text message should not attach empty array.
        let final_reply = json!({
            "usage": {},
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Done.", "tool_calls": []}
            }]
        });
        let (turn, assistant) = openai(&final_reply).unwrap();
        assert_eq!(turn.tokens, 0);
        assert!(turn.calls.is_empty());
        assert!(assistant.get("tool_calls").is_none());
    }

    #[test]
    fn echoes_secret_allows_generic_prefixes_but_blocks_secret_body() {
        let openai_key = ["sk-proj-", "fixture-alpha-body-do-not-copy"].concat();
        assert!(!echoes_secret(
            "Invalid project key format; project keys start with sk-proj-",
            &openai_key
        ));
        assert!(echoes_secret(
            "Rejected key fixture-alpha-body",
            &openai_key
        ));
        assert!(echoes_secret(&format!("leaked {openai_key}"), &openai_key));

        let anthropic_key = ["sk-ant-api03-", "fixture-beta-body-do-not-copy"].concat();
        assert!(!echoes_secret(
            "Anthropic API keys use prefix sk-ant-api03- or sk-ant-a",
            &anthropic_key
        ));
        assert!(echoes_secret("bad fixture-beta-body", &anthropic_key));

        let test_token = "test-credential-do-not-copy";
        assert!(echoes_secret(
            &format!("bad {}", &test_token[..12]),
            test_token
        ));
        assert!(!echoes_secret("tools.3: unsupported schema", test_token));
    }

    #[test]
    fn compact_tool_result_preserves_key_ids_and_status() {
        let large = json!({
            "id": "11111111-1111-4111-8111-111111111111",
            "state": "succeeded",
            "stage": "verify",
            "scratch_id": "22222222-2222-4222-8222-222222222222",
            "job_ids": {"inspect": "33333333-3333-4333-8333-333333333333"},
            "blob": "x".repeat(5000)
        })
        .to_string();
        let stub: Value = serde_json::from_str(&compact_tool_result(&large)).unwrap();
        assert_eq!(stub["compacted"], true);
        assert_eq!(stub["id"], "11111111-1111-4111-8111-111111111111");
        assert_eq!(stub["state"], "succeeded");
        assert_eq!(stub["scratch_id"], "22222222-2222-4222-8222-222222222222");
        assert_eq!(
            stub["job_ids"]["inspect"],
            "33333333-3333-4333-8333-333333333333"
        );
        assert!(stub.to_string().len() < 512);
    }

    #[test]
    fn conversation_compacts_oldest_results_while_keeping_latest_turn() {
        let server = crate::mcp::Server::new(axum::Router::new());
        let catalog = server.list();
        let provider = Provider {
            kind: Kind::Anthropic,
            base_url: "https://example.invalid/v1".into(),
            model: "claude-test".into(),
            max_tokens: 1024,
            max_steps: 12,
            max_session_tokens: 20000,
            timeout_seconds: 60,
            request_timeout_seconds: 10,
        };
        let summary = Summary {
            id: "00000000-0000-4000-8000-000000000001".into(),
            goal: "Compact old results".into(),
            model_id: "00000000-0000-4000-8000-000000000002".into(),
            status: super::super::Status::Running,
            steps: 0,
            tokens: 0,
            scratch_ids: vec![],
            job_ids: vec![],
            conversion_ids: vec![],
            provider: None,
            message: None,
        };
        let mut conv = Conversation::new(
            Client::new(),
            provider,
            "test-credential-do-not-copy".into(),
            &catalog,
            server.job_kinds(),
            &summary,
        );
        conv.messages.push(json!({"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"get_state","input":{}}]}));
        conv.add_results(vec![(
            "t1".into(),
            json!({"id":"job-1","state":"succeeded","data":"a".repeat(20_000)}).to_string(),
            false,
        )]);
        conv.messages.push(json!({"role":"assistant","content":[{"type":"tool_use","id":"t2","name":"get_job","input":{}}]}));
        let recent = json!({"id":"job-2","state":"succeeded","data":"b".repeat(2000)}).to_string();
        conv.add_results(vec![("t2".into(), recent.clone(), false)]);

        let before = serde_json::to_vec(&conv.build_request_body(1024))
            .unwrap()
            .len();
        assert!(conv.compact_oldest_tool_results(before - 10_000, 1024));
        let after = serde_json::to_vec(&conv.build_request_body(1024))
            .unwrap()
            .len();
        assert!(after < before - 10_000, "before={before} after={after}");
        let old_res: Value =
            serde_json::from_str(conv.messages[2]["content"][0]["content"].as_str().unwrap())
                .unwrap();
        assert_eq!(old_res["compacted"], true);
        assert_eq!(old_res["id"], "job-1");
        // Latest tool result stays intact.
        assert_eq!(conv.messages[4]["content"][0]["content"], recent);
    }

    #[test]
    fn anthropic_request_places_cache_control_on_tools_system_and_latest_user_block() {
        let server = crate::mcp::Server::new(axum::Router::new());
        let catalog = server.list();
        let provider = Provider {
            kind: Kind::Anthropic,
            base_url: "https://example.invalid/v1".into(),
            model: "claude-test".into(),
            max_tokens: 1024,
            max_steps: 12,
            max_session_tokens: 20000,
            timeout_seconds: 60,
            request_timeout_seconds: 10,
        };
        let summary = Summary {
            id: "00000000-0000-4000-8000-000000000001".into(),
            goal: "Cache check".into(),
            model_id: "00000000-0000-4000-8000-000000000002".into(),
            status: super::super::Status::Running,
            steps: 0,
            tokens: 0,
            scratch_ids: vec![],
            job_ids: vec![],
            conversion_ids: vec![],
            provider: None,
            message: None,
        };
        let mut conv = Conversation::new(
            Client::new(),
            provider,
            "test-credential-do-not-copy".into(),
            &catalog,
            server.job_kinds(),
            &summary,
        );
        let (_, err) = conv.load(&json!({"names": ["create_scratch"]}));
        assert!(!err);
        conv.messages.push(json!({"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"load_tools","input":{}}]}));
        conv.add_results(vec![("t1".into(), "{}".into(), false)]);
        let body = conv.build_request_body(1024);
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(
            tools[CORE_TOOLS.len()]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert_eq!(
            tools.last().unwrap()["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert_eq!(
            body["messages"].as_array().unwrap().last().unwrap()["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        // Stored messages must remain unmutated so breakpoints do not accumulate.
        assert!(
            conv.messages.last().unwrap()["content"][0]
                .get("cache_control")
                .is_none()
        );
    }
}
