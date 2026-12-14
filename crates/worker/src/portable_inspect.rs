//! Read-only portable weight inspection contract shared by the controller,
//! the worker and the engine. The operator-configured Python CLI owns format
//! parsing; these rules bound the request and validate the returned page so
//! no untrusted report shape reaches a client.

use serde_json::{Value, json};

pub const JOB: &str = "portable_inspect";
/// Registered input kind for weight formats without a published model kind.
pub const KIND: &str = "weights";
/// Operator-configured interpreter for the inspection CLI.
pub const PYTHON: &str = "BREWERY_INSPECT_PYTHON";
/// Operator-configured inspection CLI path.
pub const TOOL: &str = "BREWERY_INSPECT_TOOL";

const MAX_OFFSET: u64 = 100_000;
const MAX_LIMIT: u64 = 128;
const MAX_COUNT: u64 = 1024;
const MAX_START: u64 = (1 << 53) - 1;
const MAX_NAME_BYTES: usize = 4096;

/// Input kinds accepted on the local read-only route. The dedicated `weights`
/// kind covers additional formats; published model kinds keep their identity.
pub fn eligible(kind: &str) -> bool {
    matches!(
        kind,
        KIND | "hf" | "safetensors" | "gguf" | "hgn" | "hgn-v2" | "ht43" | "brewery-bundle"
    )
}

pub fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= MAX_NAME_BYTES && !name.chars().any(char::is_control)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Options {
    Page {
        offset: u64,
        limit: u64,
    },
    Slice {
        tensor: String,
        start: u64,
        count: u64,
    },
}

fn integer(value: &Value, high: u64) -> Option<u64> {
    value.as_u64().filter(|n| *n <= high)
}

/// Validate a client request exactly as the CLI does, so the engine never
/// shells out with options the tool would reject.
pub fn options(value: &Value) -> Result<Options, String> {
    let object = value
        .as_object()
        .ok_or_else(|| "options must be an object".to_string())?;
    if object.len() == 2 && object.contains_key("offset") && object.contains_key("limit") {
        let offset = integer(&object["offset"], MAX_OFFSET)
            .ok_or_else(|| "offset must be an integer in 0..100000".to_string())?;
        let limit = integer(&object["limit"], MAX_LIMIT)
            .filter(|n| *n >= 1)
            .ok_or_else(|| "limit must be an integer in 1..128".to_string())?;
        return Ok(Options::Page { offset, limit });
    }
    if object.len() == 3
        && object.contains_key("tensor")
        && object.contains_key("start")
        && object.contains_key("count")
    {
        let tensor = object["tensor"]
            .as_str()
            .filter(|name| valid_name(name))
            .ok_or_else(|| "tensor must be a printable name of at most 4096 bytes".to_string())?;
        let start = integer(&object["start"], MAX_START)
            .ok_or_else(|| "start must be an integer in 0..2^53-1".to_string())?;
        let count = integer(&object["count"], MAX_COUNT)
            .filter(|n| *n >= 1)
            .ok_or_else(|| "count must be an integer in 1..1024".to_string())?;
        return Ok(Options::Slice {
            tensor: tensor.to_owned(),
            start,
            count,
        });
    }
    Err("options must be exactly {offset, limit} or {tensor, start, count}".into())
}

impl Options {
    /// The exact JSON object handed to the CLI as its options argument.
    pub fn to_json(&self) -> Value {
        match self {
            Options::Page { offset, limit } => json!({"offset": offset, "limit": limit}),
            Options::Slice {
                tensor,
                start,
                count,
            } => {
                json!({"tensor": tensor, "start": start, "count": count})
            }
        }
    }
}

fn scalar(value: &Value) -> bool {
    value.is_null() || value.is_boolean() || value.is_number() || value.is_string()
}

fn tensor_row(value: &Value) -> bool {
    value["name"].as_str().is_some_and(valid_name)
        && value["dtype"]
            .as_str()
            .is_some_and(|s| !s.is_empty() && s.len() <= 128)
        && value["shape"]
            .as_array()
            .is_some_and(|shape| shape.len() <= 32 && shape.iter().all(|n| n.as_u64().is_some()))
        && value["bytes"].as_u64().is_some()
        && value.get("values").is_none_or(|values| {
            values.as_array().is_some_and(|values| {
                values.len() <= MAX_COUNT as usize && values.iter().all(scalar)
            })
        })
}

/// Validate the CLI report against the request and the published page shape.
pub fn check_report(report: &Value, options: &Options) -> Result<(), String> {
    report["format"]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() <= 64)
        .ok_or("report format must be a short non-empty string")?;
    let total = report["total"]
        .as_u64()
        .filter(|n| *n <= 100_000)
        .ok_or("report total must be a bounded integer")?;
    let offset = report["offset"]
        .as_u64()
        .filter(|n| *n <= MAX_OFFSET)
        .ok_or("report offset must be a bounded integer")?;
    match &report["next_offset"] {
        Value::Null => {}
        Value::Number(_) => {
            let next = report["next_offset"]
                .as_u64()
                .ok_or("report next_offset must be an integer")?;
            if !(offset < next && next < total) {
                return Err("report next_offset must stay inside the inventory".into());
            }
        }
        _ => return Err("report next_offset must be null or an integer".into()),
    }
    let tensors = report["tensors"]
        .as_array()
        .filter(|rows| rows.len() <= MAX_LIMIT as usize && rows.iter().all(tensor_row))
        .ok_or("report tensors must be a bounded list of valid rows")?;
    let mut names = std::collections::BTreeSet::new();
    if !tensors
        .iter()
        .all(|row| names.insert(row["name"].as_str().unwrap_or_default()))
    {
        return Err("report tensors must have unique names".into());
    }
    match options {
        Options::Slice { tensor, count, .. } => {
            if offset != 0
                || !report["next_offset"].is_null()
                || tensors.len() != 1
                || tensors[0]["name"] != *tensor
                || tensors[0]
                    .get("values")
                    .and_then(Value::as_array)
                    .map(|v| v.len())
                    != Some(*count as usize)
            {
                return Err("slice report does not match the requested tensor and count".into());
            }
        }
        Options::Page {
            offset: requested,
            limit,
        } => {
            let expected = (*limit).min(total.saturating_sub(offset));
            if offset != *requested
                || tensors.len() as u64 != expected
                || tensors.iter().any(|row| row.get("values").is_some())
            {
                return Err("page report does not match the requested inventory page".into());
            }
            let end = offset + tensors.len() as u64;
            let next = (end < total).then_some(end);
            if report["next_offset"] != json!(next) {
                return Err("page report next_offset does not match the inventory".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eligibility_covers_dedicated_and_published_kinds() {
        for kind in [
            "weights",
            "hf",
            "safetensors",
            "gguf",
            "hgn",
            "hgn-v2",
            "ht43",
            "brewery-bundle",
        ] {
            assert!(eligible(kind), "{kind}");
        }
        for kind in [
            "assets",
            "ngram",
            "vision",
            "mtp",
            "imatrix",
            "weight-calibration",
            "",
        ] {
            assert!(!eligible(kind), "{kind}");
        }
    }

    #[test]
    fn page_options_match_the_cli_bounds() {
        assert_eq!(
            options(&json!({"offset": 0, "limit": 64})).unwrap(),
            Options::Page {
                offset: 0,
                limit: 64
            }
        );
        assert!(options(&json!({"offset": 0, "limit": 128})).is_ok());
        assert!(options(&json!({"offset": 0, "limit": 129})).is_err());
        assert!(options(&json!({"offset": 0, "limit": 0})).is_err());
        assert!(options(&json!({"offset": 100_001, "limit": 1})).is_err());
        assert!(options(&json!({"offset": -1, "limit": 1})).is_err());
        assert!(options(&json!({"offset": 0.5, "limit": 1})).is_err());
        assert!(options(&json!({"offset": 0, "limit": 1, "extra": 1})).is_err());
        assert!(options(&json!({"offset": 0})).is_err());
        assert!(options(&json!({})).is_err());
        assert!(options(&json!([])).is_err());
    }

    #[test]
    fn slice_options_match_the_cli_bounds() {
        let tensor = "model.layers.0.weight";
        assert_eq!(
            options(&json!({"tensor": tensor, "start": 1, "count": 16})).unwrap(),
            Options::Slice {
                tensor: tensor.into(),
                start: 1,
                count: 16
            }
        );
        assert!(options(&json!({"tensor": tensor, "start": 0, "count": 1024})).is_ok());
        assert!(options(&json!({"tensor": tensor, "start": 0, "count": 1025})).is_err());
        assert!(options(&json!({"tensor": tensor, "start": 0, "count": 0})).is_err());
        assert!(options(&json!({"tensor": tensor, "start": -1, "count": 1})).is_err());
        assert!(options(&json!({"tensor": "", "start": 0, "count": 1})).is_err());
        assert!(options(&json!({"tensor": "a\nb", "start": 0, "count": 1})).is_err());
        assert!(options(&json!({"tensor": &"x".repeat(4097), "start": 0, "count": 1})).is_err());
        assert!(options(&json!({"tensor": tensor, "start": 0})).is_err());
    }

    #[test]
    fn options_round_trip_to_the_cli_argument() {
        for value in [
            json!({"offset": 3, "limit": 7}),
            json!({"tensor": "t", "start": 1, "count": 2}),
        ] {
            let parsed = options(&value).unwrap();
            assert_eq!(parsed.to_json(), value);
        }
    }

    fn row(name: &str, bytes: u64) -> Value {
        json!({"name": name, "dtype": "F32", "shape": [bytes / 4], "bytes": bytes})
    }

    fn page(offset: u64, rows: Value, next: Value) -> Value {
        json!({"format": "safetensors", "total": 3, "offset": offset, "next_offset": next, "tensors": rows})
    }

    #[test]
    fn page_reports_must_match_the_requested_page() {
        let options = Options::Page {
            offset: 0,
            limit: 2,
        };
        let rows = json!([row("a", 4), row("b", 4)]);
        assert!(check_report(&page(0, rows.clone(), json!(2)), &options).is_ok());
        // Truncated final page: next_offset must be null.
        let short = Options::Page {
            offset: 2,
            limit: 2,
        };
        assert!(check_report(&page(2, json!([row("c", 4)]), Value::Null), &short).is_ok());
        // A page beyond the inventory is rejected.
        assert!(check_report(&page(3, json!([]), Value::Null), &short).is_err());
        // Wrong row count for the requested limit.
        assert!(check_report(&page(0, json!([row("a", 4)]), json!(2)), &options).is_err());
        // Values must not ride along on an inventory page.
        let mut with_values = rows.clone();
        with_values[0]["values"] = json!([1.0]);
        assert!(check_report(&page(0, with_values, json!(2)), &options).is_err());
        // Duplicate names are rejected.
        assert!(
            check_report(
                &page(0, json!([row("a", 4), row("a", 4)]), json!(2)),
                &options
            )
            .is_err()
        );
        // next_offset outside the inventory is rejected.
        assert!(check_report(&page(0, rows, json!(99)), &options).is_err());
        // A malformed row is rejected.
        assert!(check_report(&page(0, json!([{"name": "a"}]), json!(2)), &options).is_err());
    }

    #[test]
    fn slice_reports_must_return_only_the_selected_entry() {
        let options = Options::Slice {
            tensor: "t".into(),
            start: 1,
            count: 2,
        };
        let good = json!({"format": "numpy", "total": 5, "offset": 0, "next_offset": Value::Null,
            "tensors": [{"name": "t", "dtype": "F32", "shape": [5], "bytes": 20, "values": [1.0, 2.0]}]});
        assert!(check_report(&good, &options).is_ok());
        // Stringified unsafe integers, special floats and booleans are scalars.
        let wide = Options::Slice {
            tensor: "t".into(),
            start: 1,
            count: 4,
        };
        let mut coerced = good.clone();
        coerced["tensors"][0]["values"] = json!(["9007199254740993", "NaN", true, null]);
        assert!(check_report(&coerced, &wide).is_ok());
        // The wrong tensor, a paging offset or a value count mismatch is rejected.
        let mut wrong = good.clone();
        wrong["tensors"][0]["name"] = "other".into();
        assert!(check_report(&wrong, &options).is_err());
        let mut offset = good.clone();
        offset["offset"] = json!(2);
        assert!(check_report(&offset, &options).is_err());
        let mut count = good.clone();
        count["tensors"][0]["values"] = json!([1.0]);
        assert!(check_report(&count, &options).is_err());
        let mut missing = good.clone();
        missing["tensors"][0] = row("t", 20);
        assert!(check_report(&missing, &options).is_err());
    }
}
