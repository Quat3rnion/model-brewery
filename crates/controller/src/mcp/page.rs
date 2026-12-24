//! Keep tool results small enough for one agent turn.
use serde_json::{Map, Value, json};

/// Below the 64 KiB result cap of the hosted agent, with room for the page fields.
const PAGE_BYTES: usize = 48 * 1024;
const DEFAULT_LIMIT: usize = 50;
pub(super) const MAX_LIMIT: u64 = 200;

/// Which part of a result to return.
#[derive(Default)]
pub(super) struct Select {
    pointer: Option<String>,
    offset: usize,
    limit: Option<usize>,
}

impl Select {
    pub(super) fn take(args: &mut Map<String, Value>) -> Result<Self, &'static str> {
        let number = |value: Value| value.as_u64().map(|n| n.min(usize::MAX as u64) as usize);
        let pointer = args
            .remove("pointer")
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or("pointer must be a JSON Pointer string")
            })
            .transpose()?;
        let offset = args.remove("offset").map_or(Ok(0), |value| {
            number(value).ok_or("offset must be a non-negative integer")
        })?;
        let limit = args
            .remove("limit")
            .map(|value| {
                number(value)
                    .filter(|limit| (1..=MAX_LIMIT as usize).contains(limit))
                    .ok_or("limit must be an integer from 1 to 200")
            })
            .transpose()?;
        Ok(Self {
            pointer,
            offset,
            limit,
        })
    }

    /// The result, or the part that `pointer`, `offset` and `limit` name. With
    /// `fit`, parts that do not fit one agent turn are left out and named.
    pub(super) fn apply(&self, mut value: Value, fit: bool) -> Result<Value, &'static str> {
        let pointer = self.pointer.as_deref().unwrap_or_default();
        if !pointer.is_empty() {
            value = value
                .pointer_mut(pointer)
                .map(Value::take)
                .ok_or("pointer does not name a part of the result")?;
        }
        if value.is_array() && (self.offset > 0 || self.limit.is_some()) {
            let limit = self.limit.unwrap_or(MAX_LIMIT as usize);
            return Ok(page("items", value, self.offset, limit, fit));
        }
        Ok(if fit { outline(value, pointer) } else { value })
    }

    /// One page of a list tool, as `{key: [...]}`.
    pub(super) fn list(&self, key: &str, items: Value, fit: bool) -> Value {
        page(
            key,
            items,
            self.offset,
            self.limit.unwrap_or(DEFAULT_LIMIT),
            fit,
        )
    }
}

fn size(value: &Value) -> usize {
    serde_json::to_vec(value).map_or(usize::MAX, |bytes| bytes.len())
}

/// How many of the items fit one page. Always at least one.
pub(super) fn fitting<'a>(items: impl Iterator<Item = &'a Value>) -> usize {
    let mut used = 0;
    items
        .take_while(|item| {
            let first = used == 0;
            used += size(item) + 1;
            first || used <= PAGE_BYTES
        })
        .count()
}

/// Add `total` and `next_offset` only when the page is not the whole list.
fn page(key: &str, items: Value, offset: usize, limit: usize, fit: bool) -> Value {
    let Value::Array(items) = items else {
        return json!({key: items});
    };
    let total = items.len();
    let offset = offset.min(total);
    let mut selected: Vec<_> = items.into_iter().skip(offset).take(limit).collect();
    selected.truncate(fitting(selected.iter()));
    if fit {
        selected = selected
            .into_iter()
            .enumerate()
            .map(|(n, item)| outline(item, &format!("/{}", offset + n)))
            .collect();
    }
    let next = offset + selected.len();
    let mut result = json!({key: selected});
    if next < total || offset > 0 {
        result["total"] = json!(total);
    }
    if next < total {
        result["next_offset"] = json!(next);
    }
    result
}

/// Replace the largest parts with their size and pointer until the value fits.
fn outline(mut value: Value, pointer: &str) -> Value {
    let mut total = size(&value);
    if total <= PAGE_BYTES {
        return value;
    }
    match &mut value {
        Value::Object(fields) => {
            let mut sizes: Vec<_> = fields
                .iter()
                .map(|(key, value)| (size(value), key.clone()))
                .collect();
            sizes.sort_unstable_by(|a, b| b.cmp(a));
            for (bytes, key) in sizes {
                if total <= PAGE_BYTES || bytes < 256 {
                    break;
                }
                let path = format!("{pointer}/{}", key.replace('~', "~0").replace('/', "~1"));
                let stub = json!({"omitted_bytes":bytes, "pointer":path});
                total = total - bytes + size(&stub);
                fields.insert(key, stub);
            }
            if total > PAGE_BYTES {
                return json!({"omitted_bytes":total, "pointer":pointer,
                    "keys":fields.len()});
            }
            value
        }
        Value::Array(_) => {
            let mut result = page("items", value, 0, MAX_LIMIT as usize, true);
            result["pointer"] = json!(pointer);
            result
        }
        Value::String(text) => {
            let mut end = PAGE_BYTES / 2;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            json!({"omitted_bytes":total, "pointer":pointer, "start":&text[..end]})
        }
        _ => value,
    }
}
