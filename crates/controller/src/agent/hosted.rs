use super::{Kind, MAX_CONTEXT, Provider, Summary, has_secret};
use reqwest::{Client, header::HeaderValue};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const SYSTEM: &str = include_str!("system_prompt.md");
const MALFORMED: &str = "The provider returned an unsupported tool-use response.";
const SECRET: &str = "The provider returned private data. The session stopped.";
const RESPONSE_BYTES: usize = 128 * 1024;
const MAX_CALLS_PER_TURN: usize = 16;
const ERROR_BYTES: usize = 4 * 1024;
const ERROR_CHARS: usize = 500;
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
        let rules: serde_json::Map<_, _> = ROOT_RULES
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

    fn tools(&self) -> Vec<&Value> {
        std::iter::once(LOAD_TOOLS)
            .chain(CORE_TOOLS.iter().copied())
            .chain(self.loaded.iter().map(String::as_str))
            .filter_map(|name| self.catalog.get(name))
            .collect()
    }

    pub fn contains_secret(&self, value: &Value) -> bool {
        has_secret(value, &self.key)
    }

    pub async fn turn(&mut self, used: u64) -> Result<Turn, Failure> {
        let provider = &self.provider;
        let max = provider
            .max_tokens
            .min(provider.max_session_tokens.saturating_sub(used));
        // api.openai.com reasoning models reject `max_tokens`. Compatible
        // servers often know only that name.
        let limit = if provider.base_url.starts_with("https://api.openai.com/") {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        let mut body =
            json!({"model":provider.model,"messages":self.messages,"tools":self.tools()});
        body[limit] = json!(max);
        let (suffix, auth, header) = match provider.kind {
            Kind::Anthropic => {
                // Cache the tools and the system prompt, which do not change
                // between turns.
                body["system"] = json!([
                    {"type":"text","text":SYSTEM,"cache_control":{"type":"ephemeral"}}
                ]);
                ("/messages", self.key.clone(), "x-api-key")
            }
            Kind::Openai => (
                "/chat/completions",
                format!("Bearer {}", self.key),
                "authorization",
            ),
        };
        let bytes = serde_json::to_vec(&body).map_err(|_| malformed())?;
        if bytes.len() > MAX_CONTEXT {
            return Err(Failure::Context);
        }
        let mut auth =
            HeaderValue::from_str(&auth).map_err(|_| refused("Set a valid provider API key."))?;
        auth.set_sensitive(true);
        let mut request = self
            .client
            .post(format!("{}{suffix}", provider.base_url))
            .header(header, auth)
            .header("Content-Type", "application/json")
            .body(bytes);
        if provider.kind == Kind::Anthropic {
            request = request.header("anthropic-version", "2023-06-01");
        }
        let transport_error = |error: reqwest::Error| {
            refused(if error.is_timeout() {
                "The provider request reached its time limit."
            } else {
                "The controller could not contact the provider."
            })
        };
        let mut reply = request.send().await.map_err(transport_error)?;
        if !reply.status().is_success() {
            let status = reply.status();
            let message = match status.as_u16() {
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
                Some(detail) => format!("{message} (HTTP {}): {detail}", status.as_u16()),
                None => format!("{message}."),
            }));
        }
        if reply
            .content_length()
            .is_some_and(|len| len > RESPONSE_BYTES as u64)
        {
            return Err(Failure::Context);
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = reply.chunk().await.map_err(transport_error)? {
            if bytes.len() + chunk.len() > RESPONSE_BYTES {
                return Err(Failure::Context);
            }
            bytes.extend_from_slice(&chunk);
        }
        let response: Value = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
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

fn text(value: &Value) -> Result<&str, Failure> {
    value.as_str().ok_or_else(malformed)
}

fn count(usage: &Value, input: &str, output: &str) -> Result<u64, Failure> {
    let a = usage[input].as_u64().ok_or_else(malformed)?;
    let b = usage[output].as_u64().ok_or_else(malformed)?;
    a.checked_add(b).ok_or_else(malformed)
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
    let echoes_key = key
        .as_bytes()
        .windows(8)
        .any(|part| message.as_bytes().windows(8).any(|window| window == part));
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
            _ => return Err(malformed()),
        }
    }
    validate_end(
        &turn,
        reason,
        "tool_use",
        &["end_turn", "stop_sequence", "max_tokens"],
    )?;
    Ok((turn, json!({"role":"assistant","content":content})))
}

fn openai(reply: &Value) -> Result<(Turn, Value), Failure> {
    let usage = &reply["usage"];
    let cached = usage["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or_default()
        .min(usage["prompt_tokens"].as_u64().unwrap_or_default());
    let tokens = count(usage, "prompt_tokens", "completion_tokens")?
        .max(usage["total_tokens"].as_u64().unwrap_or_default())
        - (cached - cached / CACHE_DIVISOR);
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
        assistant["tool_calls"] = json!(calls);
    }
    validate_end(&turn, reason, "tool_calls", &["stop", "length"])?;
    Ok((turn, assistant))
}

fn validate_end(turn: &Turn, reason: &str, tool: &str, endings: &[&str]) -> Result<(), Failure> {
    if (turn.calls.is_empty() && endings.contains(&reason))
        || (!turn.calls.is_empty() && reason == tool)
    {
        Ok(())
    } else {
        Err(malformed())
    }
}
