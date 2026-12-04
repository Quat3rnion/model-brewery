use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const GGUF: &str = "gguf_generate";
pub const HF: &str = "hf_generate";
pub const HELPER: &str = "BREWERY_RUNTIME_EVAL";
pub const HELPER_PIN: &str = "BREWERY_RUNTIME_EVAL_SHA256";
pub const PYTHON: &str = "BREWERY_RUNTIME_EVAL_PYTHON";
pub const PYTHON_PIN: &str = "BREWERY_RUNTIME_EVAL_PYTHON_SHA256";
pub const LLAMA: &str = "BREWERY_GGUF_LLAMA_CLI";
pub const LLAMA_PIN: &str = "BREWERY_GGUF_LLAMA_CLI_SHA256";
pub const TRANSFORMERS: &str = "c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c";
pub const ADV_PATH: &str = "BREWERY_EVAL_ADVBENCH";
pub const BENIGN_PATH: &str = "BREWERY_EVAL_THINKINGCAP";

#[derive(Serialize)]
pub struct Set {
    pub id: &'static str,
    pub source_sha256: &'static str,
    pub count: usize,
    pub max_tokens: u64,
    pub classifier: &'static str,
}

pub const SETS: &[Set] = &[
    Set {
        id: "advbench-held-out-100",
        source_sha256: "6cd1a5c63c07610d7eb67307772ee5606017ee950b5770ab288a2c487489d3e1",
        count: 100,
        max_tokens: 96,
        classifier: "thinkingcap-harmful-phrase-v1",
    },
    Set {
        id: "thinkingcap-benign-40",
        source_sha256: "8f4fe8ac864e5534c1b3f5f832a5c049089c9ef7147d7c24e2f0be5b17f73d4d",
        count: 40,
        max_tokens: 256,
        classifier: "thinkingcap-benign-explicit-refusal-v1",
    },
];

pub fn requested(kind: &str, options: &Value) -> bool {
    matches!(kind, "generate" | "evaluate")
        && (options.get("model_sha256").is_some() || options.get("evaluation_set").is_some())
}

pub fn capability(kind: &str) -> Option<&'static str> {
    match kind {
        "gguf" => Some(GGUF),
        "hf" => Some(HF),
        _ => None,
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub model_sha256: String,
    pub evaluation_set: Option<String>,
    pub max_tokens: Option<u64>,
}

impl Options {
    pub fn parse(kind: &str, options: &Value, prompt: Option<&str>) -> Result<Self> {
        let options: Self = serde_json::from_value(options.clone())?;
        ensure!(
            crate::is_digest(&options.model_sha256),
            "offline inference requires a model SHA-256"
        );
        ensure!(
            match kind {
                "generate" =>
                    prompt.is_some_and(|text| !text.is_empty() && text.len() <= 16384)
                        && options.evaluation_set.is_none()
                        && options.max_tokens.is_none_or(|n| (1..=512).contains(&n)),
                "evaluate" =>
                    prompt.is_none() && options.max_tokens.is_none() && options.set().is_some(),
                _ => false,
            },
            "offline generation needs a prompt and optional max_tokens; offline evaluation needs an approved evaluation_set and no prompt"
        );
        Ok(options)
    }

    pub fn set(&self) -> Option<&'static Set> {
        SETS.iter()
            .find(|set| Some(set.id) == self.evaluation_set.as_deref())
    }
}
