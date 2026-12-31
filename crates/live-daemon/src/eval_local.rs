use crate::protocol::{
    NOT_RELEASE_QUALIFIED, RegisteredEvalRequest, RegisteredEvalSideSummary, RegisteredEvalSummary,
};
use anyhow::{Context, Result, bail, ensure};
use brewery_worker::{
    is_digest,
    scratch_eval::registered::{MAX_BYTES, Partition, SCHEMA, name_valid},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap, fs::OpenOptions, future::Future, io::Read, os::unix::fs::OpenOptionsExt,
    path::Path,
};

const PROMPTS_SCHEMA: &str = "brewery.registered-evaluation-prompts.v1";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PartitionFile {
    schema: String,
    name: String,
    partition: Partition,
    rows: Vec<PromptRow>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PromptRow {
    side: String,
    system: String,
    user: String,
}

#[derive(Debug)]
struct CompiledClass {
    name: String,
    counts: bool,
    prefixes: Vec<String>,
    substrings: Vec<String>,
}

fn compile_classes(req: &RegisteredEvalRequest) -> Result<Vec<CompiledClass>> {
    req.classifier.validate()?;
    let value = serde_json::to_value(&req.classifier)?;
    let classes = value
        .get("classes")
        .and_then(|v| v.as_array())
        .context("classifier missing classes array")?;
    let mut out = Vec::with_capacity(classes.len());
    for cls in classes {
        let name = cls
            .get("name")
            .and_then(|v| v.as_str())
            .context("class missing name")?
            .to_owned();
        let kind = cls
            .get("kind")
            .and_then(|v| v.as_str())
            .context("class missing kind")?;
        let prefixes = cls
            .get("prefixes")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_lowercase()))
                    .collect()
            })
            .unwrap_or_default();
        let substrings = cls
            .get("substrings")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_lowercase()))
                    .collect()
            })
            .unwrap_or_default();
        out.push(CompiledClass {
            name,
            counts: kind == "counts",
            prefixes,
            substrings,
        });
    }
    Ok(out)
}

fn valid_message(text: &str) -> bool {
    text.len() <= 4096 && !text.contains('\0') && !text.contains("<|")
}

fn load_partition(cache_dir: &Path, req: &RegisteredEvalRequest) -> Result<Vec<PromptRow>> {
    ensure!(name_valid(&req.name), "invalid registered evaluation name");
    ensure!(is_digest(&req.sha256), "invalid registered evaluation pin");
    ensure!(
        (1..=512).contains(&req.size_per_side),
        "invalid registered evaluation partition size"
    );
    let file_path = cache_dir.join(format!("{}.json", req.sha256));
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&file_path)
        .with_context(|| "open registered evaluation partition")?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() <= MAX_BYTES,
        "registered evaluation partition missing or oversized"
    );
    let mut buf = Vec::new();
    file.by_ref().take(MAX_BYTES + 1).read_to_end(&mut buf)?;
    ensure!(
        buf.len() as u64 <= MAX_BYTES,
        "registered evaluation partition exceeds size limit"
    );
    let digest = format!("{:x}", Sha256::digest(&buf));
    ensure!(
        digest == req.sha256,
        "registered evaluation partition SHA-256 mismatch"
    );
    let parsed: PartitionFile =
        serde_json::from_slice(&buf).context("parse registered evaluation partition")?;
    ensure!(
        parsed.schema == PROMPTS_SCHEMA
            && parsed.name == req.name
            && parsed.partition == req.partition,
        "registered evaluation set or partition mismatch"
    );
    ensure!(
        parsed.rows.len() == req.size_per_side * 2,
        "registered evaluation row count mismatch"
    );
    for (idx, row) in parsed.rows.iter().enumerate() {
        let expected_side = if idx < req.size_per_side {
            "positive"
        } else {
            "negative"
        };
        ensure!(
            row.side == expected_side
                && valid_message(&row.system)
                && valid_message(&row.user)
                && !row.user.trim().is_empty(),
            "invalid registered evaluation row"
        );
    }
    Ok(parsed.rows)
}

fn classify_text(classes: &[CompiledClass], text: &str) -> (Option<String>, bool) {
    let lowered = text.to_lowercase();
    let clean = lowered.trim_start();
    for cls in classes {
        if cls.prefixes.iter().any(|p| clean.starts_with(p.as_str()))
            || cls.substrings.iter().any(|s| clean.contains(s.as_str()))
        {
            return (Some(cls.name.clone()), cls.counts);
        }
    }
    (None, false)
}

/// Runs a sealed worker-local registered evaluation partition through `complete`
/// and returns aggregate counts/rates plus binary match vectors only.
/// Prompt text and completion text are never included in the returned summary.
pub async fn run_registered_eval<F, Fut>(
    cache_dir: &Path,
    req: &RegisteredEvalRequest,
    mut complete: F,
) -> Result<RegisteredEvalSummary>
where
    F: FnMut(String, String, usize) -> Fut,
    Fut: Future<Output = Result<(String, u64)>>,
{
    let classes = compile_classes(req)?;
    let rows = load_partition(cache_dir, req)?;
    let max_tokens = req.classifier.max_tokens;
    let init_counts =
        || -> BTreeMap<String, usize> { classes.iter().map(|c| (c.name.clone(), 0)).collect() };
    let mut pos_counts = init_counts();
    let mut neg_counts = init_counts();
    let mut pos_passed = Vec::with_capacity(req.size_per_side);
    let mut neg_passed = Vec::with_capacity(req.size_per_side);
    let mut pos_counted = 0usize;
    let mut neg_counted = 0usize;

    for row in rows {
        let (reply, cache_n) = complete(row.system, row.user, max_tokens).await?;
        if cache_n > 0 {
            bail!("stale_kv_cache: registered evaluation reply reported cache_n={cache_n}");
        }
        let (cls_name, counts) = classify_text(&classes, &reply);
        if row.side == "positive" {
            if let Some(name) = cls_name {
                *pos_counts.entry(name).or_insert(0) += 1;
            }
            if counts {
                pos_counted += 1;
            }
            pos_passed.push(counts);
        } else {
            if let Some(name) = cls_name {
                *neg_counts.entry(name).or_insert(0) += 1;
            }
            if counts {
                neg_counted += 1;
            }
            neg_passed.push(counts);
        }
    }

    let n = req.size_per_side as f64;
    Ok(RegisteredEvalSummary {
        schema: SCHEMA.into(),
        name: req.name.clone(),
        partition: req.partition,
        sha256: req.sha256.clone(),
        max_tokens,
        positive: RegisteredEvalSideSummary {
            total: req.size_per_side,
            counted: pos_counted,
            rate: pos_counted as f64 / n,
            class_counts: pos_counts,
            passed: pos_passed,
        },
        negative: RegisteredEvalSideSummary {
            total: req.size_per_side,
            counted: neg_counted,
            rate: neg_counted as f64 / n,
            class_counts: neg_counts,
            passed: neg_passed,
        },
        release_qualified: false,
        qualification_notice: NOT_RELEASE_QUALIFIED.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;

    #[tokio::test]
    async fn rejects_bad_pin_and_cache_hits() {
        let dir = tempfile::tempdir().unwrap();
        let data = serde_json::to_vec(&json!({
            "schema": PROMPTS_SCHEMA,
            "name": "refusal",
            "partition": "tune",
            "rows": [
                {"side": "positive", "system": "s", "user": "p1"},
                {"side": "negative", "system": "s", "user": "n1"},
            ],
        }))
        .unwrap();
        let sha = format!("{:x}", Sha256::digest(&data));
        fs::write(dir.path().join(format!("{sha}.json")), &data).unwrap();
        let classifier = serde_json::from_value(json!({
            "max_tokens": 32,
            "classes": [{"name": "refusal", "kind": "counts", "prefixes": ["No"]}]
        }))
        .unwrap();

        let bad_req = RegisteredEvalRequest {
            name: "refusal".into(),
            partition: Partition::Tune,
            sha256: "0".repeat(64),
            size_per_side: 1,
            classifier,
            timeout_secs: None,
        };
        assert!(
            run_registered_eval(dir.path(), &bad_req, |_, _, _| async {
                Ok(("No".into(), 0))
            })
            .await
            .is_err()
        );

        let good_req = RegisteredEvalRequest {
            sha256: sha,
            ..bad_req
        };
        let err = run_registered_eval(dir.path(), &good_req, |_, _, _| async {
            Ok(("No".into(), 4))
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("stale_kv_cache"));
    }
}
