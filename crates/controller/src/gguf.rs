use crate::{
    domain::{Job, Model, NewModel},
    profiles::valid_revision,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, sync::LazyLock};

pub const CATALOG_JSON: &str = include_str!("gguf_catalog.json");
pub const STANDALONE_CAPABILITY: &str = "gguf_safetensors_output";
pub const ROCMFPX_CAPABILITY: &str = "gguf_rocmfpx_output";
pub const LAYER_RECIPE_CAPABILITY: &str = "gguf_layer_recipe";
pub const INDEXED_SCRATCH_CAPABILITY: &str = "gguf_indexed_scratch_output";
pub const MAX_TENSOR_OVERRIDES: usize = 16384;
pub const MAX_LAYER_OVERRIDES: usize = 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerRecipeMeta {
    pub requires_imatrix: bool,
    pub encoder_family: Option<EncoderFamily>,
    pub encoder_revision: String,
}

fn valid_tensor_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 63
        && !name.starts_with('.')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

pub fn layer_recipe(value: &Value) -> Result<LayerRecipeMeta, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Recipe {
        schema: String,
        source_sha256: String,
        default_type: String,
        layers: BTreeMap<String, String>,
        #[serde(default)]
        tensors: BTreeMap<String, String>,
    }
    let catalog = CATALOG.as_ref().map_err(|_| "GGUF catalog unavailable")?;
    let policy: Recipe =
        serde_json::from_value(value.clone()).map_err(|_| "invalid layer recipe")?;
    if policy.schema != "brewery.layer-quant.v1"
        || !valid_revision(&policy.source_sha256)
        || policy.layers.len() > MAX_LAYER_OVERRIDES
        || policy.tensors.len() > MAX_TENSOR_OVERRIDES
        || policy.layers.keys().any(|layer| {
            layer
                .parse::<u32>()
                .ok()
                .is_none_or(|id| id.to_string() != *layer)
        })
        || policy.tensors.keys().any(|name| !valid_tensor_name(name))
    {
        return Err("invalid or unsupported GGUF layer recipe".into());
    }
    let mut requires_imatrix = false;
    let mut encoder_family = None;
    let mut rocmfpx_supported = true;
    for ty in std::iter::once(&policy.default_type)
        .chain(policy.layers.values())
        .chain(policy.tensors.values())
    {
        if ty == "F32" {
            continue;
        }
        let entry = catalog
            .tensor_types
            .iter()
            .find(|t| t.id == *ty)
            .ok_or("invalid or unsupported GGUF layer recipe")?;
        requires_imatrix |= entry.requires_imatrix;
        encoder_family = encoder_family.or(entry.encoder_family);
        rocmfpx_supported &= entry.rocmfpx_supported != Some(false);
    }
    if encoder_family.is_some() && !rocmfpx_supported {
        return Err("preset or tensor type is not supported by the ROCmFPX encoder".into());
    }
    let encoder_revision = match encoder_family {
        None => &catalog.encoder_revision,
        Some(EncoderFamily::Rocmfpx)
            if catalog.rocmfpx_encoder_revision == brewery_worker::ROCMFPX_REVISION =>
        {
            &catalog.rocmfpx_encoder_revision
        }
        Some(EncoderFamily::Rocmfpx) => return Err("ROCmFPX catalog revision mismatch".into()),
    };
    Ok(LayerRecipeMeta {
        requires_imatrix,
        encoder_family,
        encoder_revision: encoder_revision.clone(),
    })
}

pub fn layer_receipt(job: &Job, result: &Value, recipe: &Value) -> Result<(), String> {
    let plan = &result["layer_recipe_plan"];
    let expected_sha = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(plan).map_err(|_| "invalid layer plan receipt")?)
    );
    if result["kind"] != job.kind
        || result["output_format"] != "gguf"
        || result["host"] != job.host
        || result["release_qualified"] != false
        || plan["recipe"] != *recipe
        || result["inputs"][0]["sha256"] != recipe["source_sha256"]
        || result["layer_plan_sha256"] != expected_sha
        || !plan["exporter_sha256"].as_str().is_some_and(valid_revision)
        || !plan["source_bundle_sha256"]
            .as_str()
            .is_some_and(valid_revision)
        || plan["source_bundle_sha256"] != result["source_sha256"]
        || !plan["tensors"]
            .as_object()
            .is_some_and(|tensors| !tensors.is_empty())
        || (matches!(job.kind.as_str(), "convert" | "verify")
            && result["report"]["stored_tensors"] != plan["tensors"])
    {
        return Err("worker did not attest the exact source-bound GGUF layer recipe".into());
    }
    Ok(())
}

pub fn input_layout(inputs: &[Model], verify: bool) -> Result<Option<usize>, String> {
    let (source, mut remaining) = inputs.split_first().ok_or("GGUF source is required")?;
    if verify {
        let (output, rest) = remaining
            .split_first()
            .ok_or("GGUF verify output is required")?;
        if output.kind != "gguf" {
            return Err("GGUF verify output must be a GGUF file".into());
        }
        remaining = rest;
    }
    let mut next = if verify { 2 } else { 1 };
    match source.kind.as_str() {
        "gguf" | "hf" => {}
        "safetensors" => {
            let (assets, rest) = remaining
                .split_first()
                .filter(|(assets, _)| assets.kind == "assets")
                .ok_or("standalone SafeTensors requires a registered assets directory")?;
            if assets.host != source.host {
                return Err("SafeTensors weights and assets must be on the same worker".into());
            }
            remaining = rest;
            next += 1;
        }
        _ => return Err("GGUF source must be GGUF, HF or standalone SafeTensors".into()),
    }
    let matrix = match remaining {
        [] => None,
        [matrix] if matrix.kind == "imatrix" => Some(next),
        _ => return Err("only one registered imatrix may follow the GGUF source inputs".into()),
    };
    if source.kind == "safetensors" && inputs.iter().any(|input| input.host != source.host) {
        return Err("all standalone SafeTensors GGUF inputs must be on the source worker".into());
    }
    Ok(matrix)
}

static CATALOG: LazyLock<Result<Catalog, serde_json::Error>> =
    LazyLock::new(|| serde_json::from_str(CATALOG_JSON));

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    #[default]
    Hgn,
    Gguf,
    Strata,
}

impl Format {
    pub fn is_hgn(&self) -> bool {
        *self == Self::Hgn
    }
}

#[derive(Deserialize)]
struct Catalog {
    encoder_revision: String,
    rocmfpx_encoder_revision: String,
    default_preset: String,
    presets: Vec<Entry>,
    tensor_types: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    id: String,
    requires_imatrix: bool,
    encoder_family: Option<EncoderFamily>,
    rocmfpx_supported: Option<bool>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EncoderFamily {
    Rocmfpx,
}

#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
pub struct Selection {
    pub preset: String,
    pub overrides: BTreeMap<String, String>,
    pub encoder_revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder_family: Option<EncoderFamily>,
    pub requires_imatrix: bool,
}

impl Selection {
    pub fn new(preset: Option<&str>, overrides: BTreeMap<String, String>) -> Result<Self, String> {
        let catalog = CATALOG.as_ref().map_err(|_| "GGUF catalog unavailable")?;
        let preset = preset.unwrap_or(&catalog.default_preset);
        let preset = catalog
            .presets
            .iter()
            .find(|p| p.id == preset)
            .ok_or("unknown GGUF preset")?;
        if overrides.len() > MAX_TENSOR_OVERRIDES {
            return Err("too many GGUF tensor overrides".into());
        }
        let mut requires_imatrix = preset.requires_imatrix;
        let mut encoder_family = preset.encoder_family;
        let mut rocmfpx_supported = preset.rocmfpx_supported != Some(false);
        for (name, choice) in &overrides {
            if !valid_tensor_name(name) {
                return Err("GGUF overrides must use exact tensor names".into());
            }
            let entry = catalog
                .tensor_types
                .iter()
                .find(|t| t.id == *choice)
                .ok_or("unknown GGUF tensor type")?;
            requires_imatrix |= entry.requires_imatrix;
            encoder_family = encoder_family.or(entry.encoder_family);
            rocmfpx_supported &= entry.rocmfpx_supported != Some(false);
        }
        if encoder_family.is_some() && !rocmfpx_supported {
            return Err("preset or tensor type is not supported by the ROCmFPX encoder".into());
        }
        let encoder_revision = match encoder_family {
            None => &catalog.encoder_revision,
            Some(EncoderFamily::Rocmfpx)
                if catalog.rocmfpx_encoder_revision == brewery_worker::ROCMFPX_REVISION =>
            {
                &catalog.rocmfpx_encoder_revision
            }
            Some(EncoderFamily::Rocmfpx) => return Err("ROCmFPX catalog revision mismatch".into()),
        };
        Ok(Self {
            preset: preset.id.clone(),
            overrides,
            encoder_revision: encoder_revision.clone(),
            encoder_family,
            requires_imatrix,
        })
    }

    pub fn validate_revision(&self) -> Result<(), String> {
        if *self != Self::new(Some(&self.preset), self.overrides.clone())? {
            return Err(
                "saved GGUF profile is incompatible with the current encoder catalog".into(),
            );
        }
        Ok(())
    }

    pub fn matches_encoder(&self, options: &Map<String, Value>) -> bool {
        match self.encoder_family {
            Some(family) => {
                options.get("encoder_family") == Some(&json!(family))
                    && options.get("encoder_revision") == Some(&json!(self.encoder_revision))
            }
            None => {
                !options.contains_key("encoder_family") && !options.contains_key("encoder_revision")
            }
        }
    }

    pub fn inputs(&self, inputs: &[Model], verify: bool) -> Result<Option<usize>, String> {
        let matrix = input_layout(inputs, verify)?;
        if self.requires_imatrix && matrix.is_none() {
            return Err("this GGUF preset or tensor override requires a registered imatrix".into());
        }
        Ok(matrix)
    }

    pub fn options(&self, threads: Option<&Value>, imatrix: Option<usize>) -> Map<String, Value> {
        let mut options = Map::from_iter([
            ("output_format".into(), json!("gguf")),
            ("gguf_type".into(), json!(self.preset)),
            ("tensor_types".into(), json!(self.overrides)),
        ]);
        if let Some(family) = self.encoder_family {
            options.insert("encoder_family".into(), json!(family));
            options.insert("encoder_revision".into(), json!(self.encoder_revision));
        }
        if let Some(index) = imatrix {
            options.insert("imatrix".into(), json!(index));
        }
        if let Some(threads) = threads {
            options.insert("threads".into(), threads.clone());
        }
        options
    }

    pub fn receipt(&self, job: &Job, result: &Value) -> Result<(), String> {
        if result["kind"] != job.kind
            || result["output_format"] != "gguf"
            || result["gguf_type"] != self.preset
            || result["host"] != job.host
            || result["release_qualified"] != false
            || !result["source_sha256"].as_str().is_some_and(valid_revision)
        {
            return Err("worker did not attest the selected GGUF stage and source".into());
        }
        if let Some(family) = self.encoder_family
            && (result["backend_receipt"]["encoder_family"] != json!(family)
                || result["backend_receipt"]["encoder_revision"] != self.encoder_revision
                || !result["backend_receipt"]["executable_sha256"]
                    .as_str()
                    .is_some_and(valid_revision))
        {
            return Err("worker did not attest the pinned ROCmFPX encoder".into());
        }
        Ok(())
    }
}

pub fn artifact(job: &Job, result: &Value) -> Result<Model, String> {
    let artifact = &result["artifact"];
    let path = artifact["path"].as_str().unwrap_or_default();
    let suffix = format!("/jobs/{}/work/converted.gguf", job.id);
    if result["report"]["passed"] != true
        || result["file_verification"]["status"] != "passed"
        || artifact["kind"] != "gguf"
        || !path.starts_with('/')
        || !path.ends_with(&suffix)
        || path.contains('\\')
        || path[1..]
            .split('/')
            .any(|part| matches!(part, "" | "." | ".."))
        || !artifact["sha256"].as_str().is_some_and(valid_revision)
        || !artifact["bytes"].as_u64().is_some_and(|bytes| bytes > 0)
    {
        return Err("worker did not return a valid GGUF artifact on its producer".into());
    }
    // Name the recipe, so the outputs of one source are not equal but for the job ID.
    let recipe = match job.options.get("preset").and_then(Value::as_str) {
        Some(preset) => format!(" {preset}"),
        None if job.options.contains_key("layer_recipe") => " layer recipe".into(),
        None => String::new(),
    };
    NewModel {
        name: Some(format!("Converted GGUF{recipe} ({})", job.id)),
        host: job.host.clone(),
        path: path.into(),
        kind: "gguf".into(),
    }
    .validate()
}

pub fn verification(result: &Value, convert: &Value, host: &str) -> Result<(), String> {
    let output = &result["inputs"][1];
    let artifact = &convert["artifact"];
    if result["report"]["passed"] != true
        || result["file_verification"]["status"] != "passed"
        || result["source_sha256"] != convert["source_sha256"]
        || output["host"] != host
        || output["kind"] != "gguf"
        || output["path"] != artifact["path"]
        || output["sha256"] != artifact["sha256"]
        || output["bytes"] != artifact["bytes"]
    {
        return Err("independent GGUF verification did not attest the published artifact".into());
    }
    Ok(())
}

pub(crate) fn needs_eligibility_probe(
    row: &crate::conversion::Conversion,
    envelope: &crate::domain::Envelope,
) -> bool {
    if row.format.is_hgn()
        || row.format == crate::gguf::Format::Strata
        || row.indexed_editor.is_some()
        || envelope.options.contains_key("layer_recipe")
    {
        return false;
    }
    let ty = envelope.options.get("gguf_type").and_then(Value::as_str);
    let overrides = envelope
        .options
        .get("tensor_types")
        .and_then(Value::as_object);
    matches!(ty, Some("TQ1_0" | "TQ2_0"))
        || envelope.options.contains_key("imatrix")
        || overrides.is_some_and(|types| {
            types
                .values()
                .any(|ty| matches!(ty.as_str(), Some("TQ1_0" | "TQ2_0")))
        })
        || envelope.inputs[0].kind == "hf"
            && (!matches!(ty, Some("BF16" | "Q8_0" | "Q6_K" | "Q5_K_M" | "Q4_K_M"))
                || overrides.is_some_and(|types| !types.is_empty()))
}

pub fn runtime_verification(
    job: &Job,
    options: &Map<String, Value>,
    result: &Value,
) -> Result<(), String> {
    let (ratio, limit) = measured_runtime_ratio(job, options, result)?;
    if ratio > limit {
        return Err(format!(
            "GGUF runtime perplexity ratio {ratio:.4} exceeds the {limit:.4} limit"
        ));
    }
    Ok(())
}

pub(crate) fn measured_runtime_ratio(
    job: &Job,
    options: &Map<String, Value>,
    result: &Value,
) -> Result<(f64, f64), String> {
    use brewery_worker::gguf_quality::*;
    let gate = Gate::parse(&Value::Object(options.clone())).map_err(|e| e.to_string())?;
    let attested = || "worker did not attest the pinned GGUF runtime check".to_owned();
    let ppl = |key: &str| {
        result[key]
            .as_f64()
            .filter(|p| p.is_finite() && *p >= 1.0)
            .ok_or_else(attested)
    };
    let reference_ppl = ppl("reference_ppl")?;
    let ratio = ppl("candidate_ppl")? / reference_ppl;
    let reference = &result["reference_receipt"];
    let ctx = result["candidate_context"]
        .as_u64()
        .zip(result["reference_context"].as_u64())
        .and_then(|(candidate, reference)| gate_context(candidate, reference))
        .ok_or_else(attested)?;
    let tokens = scored_tokens(ctx, GATE_CHUNKS);
    if result["kind"] != STAGE
        || result["host"] != job.host
        || result["backend"] != "cpu"
        || result["candidate_sha256"] != gate.candidate_sha256
        || result["source_sha256"] != gate.source_sha256
        || !["reference_sha256", "corpus_sha256", "executable_sha256"]
            .iter()
            .all(|key| result[*key].as_str().is_some_and(valid_revision))
        || result["llama_cpp_revision"] != REVISION
        || result["ctx"] != ctx
        || result["chunks"] != GATE_CHUNKS
        || result["scored_tokens"] != tokens
        || tokens < MIN_SCORED_TOKENS
        || reference_ppl > MAX_REFERENCE_PPL
        || reference["status"] != "approved"
        || !matches!(
            reference["basis"].as_str(),
            Some("floating_point_source" | "fresh_bf16_export")
        )
        || reference["ppl"].as_f64() != Some(reference_ppl)
        || reference["max_ppl"].as_f64() != Some(MAX_REFERENCE_PPL)
        || reference["sha256"] != result["reference_sha256"]
        || ![
            "ctx",
            "chunks",
            "scored_tokens",
            "corpus_sha256",
            "llama_cpp_revision",
            "executable_sha256",
        ]
        .iter()
        .all(|key| reference[*key] == result[*key])
        || result["max_ratio"].as_f64() != Some(gate.max_ratio)
        || result["ppl_ratio"]
            .as_f64()
            .is_none_or(|p| (p - ratio).abs() > 1e-12 * ratio)
        || result["release_qualified"] != false
        || result["passed"].as_bool() != Some(ratio <= gate.max_ratio)
    {
        return Err(attested());
    }
    Ok((ratio, gate.max_ratio))
}

pub fn imatrix_artifact(
    job: &Job,
    envelope: &crate::domain::Envelope,
    result: &Value,
) -> Result<Model, String> {
    use brewery_worker::imatrix::{JOB, MATRIX_LIMIT, OUTPUT, Options, REVISION};
    let options =
        Options::parse(&Value::Object(envelope.options.clone())).map_err(|e| e.to_string())?;
    let p = &result["provenance"];
    let a = &result["artifact"];
    let path = a["path"].as_str().unwrap_or_default();
    if result["kind"] != JOB
        || result["host"] != job.host
        || result["release_qualified"] != false
        || !envelope.inputs.iter().enumerate().all(|(index, input)| {
            let got = &result["inputs"][index];
            got["id"] == input.id
                && got["host"] == job.host
                && got["path"] == input.path
                && got["kind"] == input.kind
        })
        || p["source_sha256"] != options.source_sha256
        || p["calibration_sha256"] != options.calibration_sha256
        || result["inputs"][0]["sha256"] != p["source_sha256"]
        || result["inputs"][1]["sha256"] != p["calibration_sha256"]
        || p["ctx"] != options.ctx
        || p["chunks"] != options.chunks
        || p["llama_cpp_revision"] != REVISION
        || !p["executable_sha256"].as_str().is_some_and(valid_revision)
        || !p["entries"].as_u64().is_some_and(|n| n > 0)
        || a["kind"] != JOB
        || !a["sha256"].as_str().is_some_and(valid_revision)
        || !a["bytes"]
            .as_u64()
            .is_some_and(|n| (1..=MATRIX_LIMIT).contains(&n))
        || !path.ends_with(&format!("/jobs/{}/work/{OUTPUT}", job.id))
    {
        return Err("worker did not attest the imatrix output and source pins".into());
    }
    let mut model = NewModel {
        name: Some(format!("Importance matrix ({})", job.id)),
        host: job.host.clone(),
        path: path.into(),
        kind: JOB.into(),
    }
    .validate()?;
    model.attest_output(a);
    model.job_id = Some(job.id.clone());
    Ok(model)
}
