//! Each reply that a test reads from a controller is checked against
//! api/openapi.json: the status must be documented and a JSON body must fit
//! its schema.

use serde_json::{Map, Value, json};
use std::{
    collections::HashMap,
    io::Read,
    net::TcpStream,
    ops::Deref,
    sync::{Arc, LazyLock, Mutex},
};

/// A connection that checks the reply when the test has read all of it.
pub struct Checked {
    conn: TcpStream,
    method: String,
    target: String,
    seen: Vec<u8>,
}

impl Checked {
    pub fn new(conn: TcpStream, method: &str, target: &str) -> Self {
        Self {
            conn,
            method: method.into(),
            target: target.into(),
            seen: Vec::new(),
        }
    }
}

impl Deref for Checked {
    type Target = TcpStream;
    fn deref(&self) -> &TcpStream {
        &self.conn
    }
}

impl std::ops::DerefMut for Checked {
    fn deref_mut(&mut self) -> &mut TcpStream {
        &mut self.conn
    }
}

impl Read for Checked {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let length = self.conn.read(out)?;
        self.seen.extend_from_slice(&out[..length]);
        if length == 0 && !out.is_empty() {
            let seen = std::mem::take(&mut self.seen);
            if let Some(split) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&seen[..split]);
                check(&self.method, &self.target, &head, &seen[split + 4..]);
            }
        }
        Ok(length)
    }
}

pub static DOCUMENT: LazyLock<Value> =
    LazyLock::new(|| serde_json::from_str(include_str!("../../../../api/openapi.json")).unwrap());

/// Records with each field named. An unknown key is a renamed or an
/// undocumented field, although a client accepts it.
const COMPLETE: &[&str] = &["Job", "JobDetail", "Conversion"];

type Compiled = Arc<jsonschema::Validator>;
static VALIDATORS: LazyLock<Mutex<HashMap<String, Compiled>>> = LazyLock::new(Default::default);

fn compiled(schema: &Value) -> Compiled {
    VALIDATORS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .entry(schema.to_string())
        .or_insert_with(|| {
            let root = json!({"allOf": [schema], "components": DOCUMENT["components"]});
            Arc::new(jsonschema::draft202012::new(&root).expect("a valid schema"))
        })
        .clone()
}

/// Every error of `value`, with the place of each.
pub fn errors(schema: &Value, value: &Value) -> Vec<String> {
    compiled(schema)
        .iter_errors(value)
        .take(8)
        .map(|error| {
            let mut text = format!("{}: {error}", error.instance_path());
            text.truncate(400);
            text
        })
        .collect()
}

fn resolve<'a>(value: &'a Value) -> &'a Value {
    match value["$ref"].as_str() {
        Some(reference) => DOCUMENT
            .pointer(reference.trim_start_matches('#'))
            .expect("a resolved reference"),
        None => value,
    }
}

/// The documented path that serves `path`: the one with the most fixed parts.
fn template(path: &str) -> Option<&'static str> {
    let parts: Vec<_> = path.split('/').collect();
    DOCUMENT["paths"]
        .as_object()
        .unwrap()
        .keys()
        .filter_map(|template| {
            let names: Vec<_> = template.split('/').collect();
            let fits = names.len() == parts.len()
                && names
                    .iter()
                    .zip(&parts)
                    .all(|(name, part)| name.starts_with('{') && !part.is_empty() || name == part);
            fits.then(|| {
                let fixed = names.iter().filter(|name| !name.starts_with('{')).count();
                (fixed, template.as_str())
            })
        })
        .max()
        .map(|(_, template)| template)
}

/// Keys that `value` has and that no branch of `schema` names.
fn unnamed(schema: &Value, value: &Map<String, Value>) -> Vec<String> {
    fn names<'a>(schema: &'a Value, found: &mut Vec<&'a str>) {
        let schema = resolve(schema);
        if let Some(properties) = schema["properties"].as_object() {
            found.extend(properties.keys().map(String::as_str));
        }
        for part in schema["allOf"].as_array().into_iter().flatten() {
            names(part, found);
        }
    }
    let mut known = Vec::new();
    names(schema, &mut known);
    value
        .keys()
        .filter(|key| !known.contains(&key.as_str()))
        .cloned()
        .collect()
}

fn check_body(schema: &Value, value: &Value, at: &str) {
    // The controller passes a worker's result through. The fixture dispatcher
    // answers with stand-ins, so there is no server shape to check there.
    let mut checked = value.clone();
    if let Some(job) = checked.as_object_mut()
        && job.contains_key("has_result")
    {
        job.remove("result");
    }
    let value = &checked;
    let found = errors(schema, value);
    assert!(
        found.is_empty(),
        "{at}: the reply does not fit the contract: {found:#?}\n{value:.2000}"
    );
    let (schema, items) = match schema["type"].as_str() {
        Some("array") => (&schema["items"], value.as_array().map(Vec::as_slice)),
        _ => (schema, None),
    };
    let complete = schema["$ref"]
        .as_str()
        .and_then(|reference| reference.strip_prefix("#/components/schemas/"))
        .is_some_and(|name| COMPLETE.contains(&name));
    if complete {
        for row in items.unwrap_or(std::slice::from_ref(value)) {
            if let Some(row) = row.as_object() {
                let extra = unnamed(schema, row);
                assert!(
                    extra.is_empty(),
                    "{at}: fields not in the contract: {extra:?}"
                );
            }
        }
    }
    // The snapshot holds the same records.
    if schema["$ref"] == "#/components/schemas/WorkbenchState" {
        let jobs = &DOCUMENT["components"]["schemas"]["WorkbenchState"]["properties"]["jobs"];
        check_body(jobs, &value["jobs"], at);
    }
}

/// `target` is the request target; `head` is the reply's status line and
/// headers; `body` is the reply body.
pub fn check(method: &str, target: &str, head: &str, body: &[u8]) {
    let path = target.split('?').next().unwrap();
    if !(path.starts_with("/api/") || path == "/mcp") || method == "HEAD" {
        return;
    }
    let status = head.split_whitespace().nth(1).unwrap();
    let head = head.to_ascii_lowercase();
    if head.contains("content-encoding:") {
        return;
    }
    let json_body = head
        .lines()
        .any(|line| line.starts_with("content-type: application/json"));
    let at = format!("{method} {target} -> {status}");
    let error = &json!({"$ref": "#/components/schemas/Error"});
    let parse = || -> Value {
        serde_json::from_slice(body)
            .unwrap_or_else(|cause| panic!("{at}: the reply is not JSON: {cause}"))
    };
    let operation =
        template(path).and_then(|name| DOCUMENT["paths"][name].get(method.to_ascii_lowercase()));
    let Some(operation) = operation else {
        // Only the guard, the router fallbacks and the drain answer here.
        assert!(
            matches!(status, "403" | "404" | "405" | "415" | "503"),
            "{at}: an undocumented operation answered"
        );
        if path != "/mcp" {
            check_body(error, &parse(), &at);
        }
        return;
    };
    let response = operation["responses"].get(status);
    let response = resolve(response.unwrap_or_else(|| {
        panic!(
            "{at}: the status is not documented: {}",
            String::from_utf8_lossy(body)
        )
    }));
    // Trace reads are the worker's data too, apart from their status.
    if status == "200" && path.starts_with("/api/jobs/") && path.contains("/trace") {
        return;
    }
    let content = &response["content"]["application/json"]["schema"];
    if !content.is_null() {
        assert!(json_body, "{at}: the reply must be application/json");
        check_body(content, &parse(), &at);
    } else if json_body && path != "/mcp" && status.starts_with(['4', '5']) {
        check_body(error, &parse(), &at);
    }
}
