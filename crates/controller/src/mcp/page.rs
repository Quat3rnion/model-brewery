//! Keep tool results small enough for one agent turn.
use serde_json::{Map, Value, json};
use std::io;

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
    compact: bool,
}

impl Select {
    pub(super) fn take(args: &mut Map<String, Value>) -> Result<Self, String> {
        let number = |value: Value| value.as_u64().map(|n| n.min(usize::MAX as u64) as usize);
        let pointer = args
            .remove("pointer")
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "pointer must be a JSON Pointer string".to_owned())
            })
            .transpose()?;
        let offset = args.remove("offset").map_or(Ok(0), |value| {
            number(value).ok_or_else(|| "offset must be a non-negative integer".to_owned())
        })?;
        let limit = args
            .remove("limit")
            .map(|value| {
                number(value)
                    .filter(|limit| (1..=MAX_LIMIT as usize).contains(limit))
                    .ok_or_else(|| "limit must be an integer from 1 to 200".to_owned())
            })
            .transpose()?;
        let compact = args.remove("compact").map_or(Ok(false), |value| {
            value
                .as_bool()
                .ok_or_else(|| "compact must be a boolean".to_owned())
        })?;
        Ok(Self {
            pointer,
            offset,
            limit,
            compact,
        })
    }

    pub(super) fn compact(&self) -> bool {
        self.compact
    }

    /// The result, or the part that `pointer`, `offset` and `limit` name. With
    /// `fit`, parts that do not fit one agent turn are left out and named.
    pub(super) fn apply(&self, mut value: Value, fit: bool) -> Result<Value, String> {
        let pointer = self.pointer.as_deref().unwrap_or_default();
        if !pointer.is_empty() {
            value = value
                .pointer_mut(pointer)
                .map(Value::take)
                .ok_or_else(|| "pointer does not name a part of the result".to_owned())?;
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

struct CountingWriter(usize);

impl io::Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn json_char_bytes(c: char) -> usize {
    match c {
        '"' | '\\' | '\u{08}' | '\u{0C}' | '\n' | '\r' | '\t' => 2,
        c if (c as u32) < 0x20 => 6,
        c => c.len_utf8(),
    }
}

fn json_string_size(text: &str) -> usize {
    if text.bytes().all(|b| b >= 0x20 && b != b'"' && b != b'\\') {
        return text.len() + 2;
    }
    2 + text.chars().map(json_char_bytes).sum::<usize>()
}

/// Exact compact JSON byte length without allocating a serialization buffer.
pub(super) fn size(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(true) => 4,
        Value::Bool(false) => 5,
        Value::Number(number) => {
            let mut counter = CountingWriter(0);
            serde_json::to_writer(&mut counter, number).map_or(usize::MAX, |()| counter.0)
        }
        Value::String(text) => json_string_size(text),
        Value::Array(items) => {
            let inner: usize = items.iter().map(size).sum();
            2 + inner + items.len().saturating_sub(1)
        }
        Value::Object(fields) => {
            let inner: usize = fields
                .iter()
                .map(|(k, v)| json_string_size(k) + 1 + size(v))
                .sum();
            2 + inner + fields.len().saturating_sub(1)
        }
    }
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
    let mut selected = Vec::new();
    let mut used = 0;
    for item in items.into_iter().skip(offset).take(limit) {
        let item_size = size(&item);
        let first = selected.is_empty();
        if !first && used + item_size + 1 > PAGE_BYTES {
            break;
        }
        used += item_size + 1;
        selected.push((item, item_size));
    }
    let selected: Vec<Value> = selected
        .into_iter()
        .enumerate()
        .map(|(n, (item, item_size))| {
            if fit && item_size > PAGE_BYTES {
                outline(item, &format!("/{}", offset + n))
            } else {
                item
            }
        })
        .collect();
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
    match &mut value {
        Value::Object(fields) => {
            let mut total = 2 + fields.len().saturating_sub(1);
            let mut sizes = Vec::with_capacity(fields.len());
            for (key, val) in fields.iter() {
                let bytes = size(val);
                total += json_string_size(key) + 1 + bytes;
                sizes.push((bytes, key.clone()));
            }
            if total <= PAGE_BYTES {
                return value;
            }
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
            if size(&value) <= PAGE_BYTES {
                return value;
            }
            let mut result = page("items", value, 0, MAX_LIMIT as usize, true);
            result["pointer"] = json!(pointer);
            result
        }
        Value::String(text) => {
            let total = json_string_size(text);
            if total <= PAGE_BYTES {
                return value;
            }
            let overhead = size(&json!({"omitted_bytes":total, "pointer":pointer, "start":""}));
            let budget = PAGE_BYTES.saturating_sub(overhead);
            let mut used = 0;
            let mut end = 0;
            for (idx, ch) in text.char_indices() {
                let ch_bytes = json_char_bytes(ch);
                if used + ch_bytes > budget {
                    break;
                }
                used += ch_bytes;
                end = idx + ch.len_utf8();
            }
            json!({"omitted_bytes":total, "pointer":pointer, "start":&text[..end]})
        }
        _ => value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_size_matches_serde_json_to_vec() {
        let samples = vec![
            json!(null),
            json!(true),
            json!(false),
            json!(0),
            json!(-42),
            json!(3.125),
            json!("plain ascii text"),
            json!("quotes \" and \\ backslash\nnewline\r\t\x00\x1f\u{0008}\u{000c}"),
            json!("unicode: cafe\u{0301} \u{1F680}"),
            json!([]),
            json!([1, "a\nb", {"k\"": [true, null]}]),
            json!({"a": 1, "b": {"nested": "x\\y", "empty": {}}}),
        ];
        for sample in samples {
            assert_eq!(
                size(&sample),
                serde_json::to_vec(&sample).unwrap().len(),
                "{sample}"
            );
        }
    }

    #[test]
    fn outline_string_with_heavy_json_escaping_fits_page_bytes() {
        // 12,000 NUL bytes: raw len < PAGE_BYTES / 2, but JSON size is 72,002 bytes.
        let control = "\x00".repeat(12_000);
        let outlined = outline(Value::String(control), "/log");
        let serialized = serde_json::to_vec(&outlined).unwrap();
        assert!(
            serialized.len() <= PAGE_BYTES,
            "escaped string exceeded PAGE_BYTES: {}",
            serialized.len()
        );
        assert_eq!(outlined["omitted_bytes"], 72_002);
        assert_eq!(outlined["pointer"], "/log");

        // Quotes and newlines (2x expansion) plus multi-byte UTF-8.
        let escaped = "\"\n\u{1F680}".repeat(15_000);
        let outlined = outline(Value::String(escaped), "/trace");
        let serialized = serde_json::to_vec(&outlined).unwrap();
        assert!(
            serialized.len() <= PAGE_BYTES,
            "mixed escaped string exceeded PAGE_BYTES: {}",
            serialized.len()
        );
    }

    #[test]
    fn outline_large_object_stubs_largest_fields_single_pass() {
        let value = json!({
            "small": "ok",
            "big": "a".repeat(PAGE_BYTES + 1000),
            "medium": "b".repeat(1024),
        });
        let outlined = outline(value, "");
        assert_eq!(outlined["small"], "ok");
        assert_eq!(outlined["big"]["pointer"], "/big");
        assert!(serde_json::to_vec(&outlined).unwrap().len() <= PAGE_BYTES);
    }

    #[test]
    fn select_parses_compact_flag() {
        let mut args = json!({"compact": true, "pointer": "/a"})
            .as_object()
            .unwrap()
            .clone();
        let select = Select::take(&mut args).unwrap();
        assert!(select.compact());
        assert!(args.is_empty());

        let mut bad = json!({"compact": "yes"}).as_object().unwrap().clone();
        assert!(Select::take(&mut bad).is_err());
    }
}
