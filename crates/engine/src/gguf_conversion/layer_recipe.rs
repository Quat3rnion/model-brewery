use super::{
    child_threads, converter, escape_exact, export, integrity, report_artifact, write_json, Model,
    Namespace, Tool, IMATRIX_REQUIRED,
};
use crate::{finalise, progress::Progress, Job};
use anyhow::{bail, ensure, Context, Result};
use brewery_worker::ROCMFPX_REVISION;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    output_format: String,
    layer_recipe: Value,
    layer_plan_sha256: Option<String>,
    imatrix: Option<usize>,
    encoder_family: Option<String>,
    encoder_revision: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct StoredTensor {
    shape: Vec<u64>,
    ggml_type: u64,
}

#[derive(Deserialize)]
struct Compiled {
    kind: String,
    architecture: String,
    #[serde(default)]
    gguf_architecture: Option<String>,
    source_format: String,
    source_sha256: String,
    assets_sha256: Option<String>,
    layer_recipe: Value,
    expected_gguf_tensors: BTreeMap<String, Vec<u64>>,
    expected_ggml_types: BTreeMap<String, u64>,
}

fn hf_to_gguf_arch(arch: &str) -> Option<&'static str> {
    match arch {
        "GPT2LMHeadModel" => Some("gpt2"),
        "Qwen2ForCausalLM" => Some("qwen2"),
        "Qwen2MoeForCausalLM" => Some("qwen2moe"),
        "Qwen3ForCausalLM" => Some("qwen3"),
        "Qwen3MoeForCausalLM" => Some("qwen3moe"),
        "Qwen4MoeForConditionalGeneration"
        | "Qwen4ExpForConditionalGeneration"
        | "Qwen4ExpForCausalLM" => Some("qwen4exp"),
        "LlamaForCausalLM" | "MistralForCausalLM" | "MixtralForCausalLM" => Some("llama"),
        "GemmaForCausalLM" => Some("gemma"),
        "Gemma2ForCausalLM" => Some("gemma2"),
        "Gemma3ForCausalLM" | "Gemma3ForConditionalGeneration" => Some("gemma3"),
        "Phi3ForCausalLM" => Some("phi3"),
        "PhiForCausalLM" => Some("phi2"),
        "DeepseekV2ForCausalLM" | "DeepseekV3ForCausalLM" => Some("deepseek2"),
        "CohereForCausalLM" => Some("command-r"),
        "Cohere2ForCausalLM" => Some("cohere2"),
        "Starcoder2ForCausalLM" => Some("starcoder2"),
        "GraniteForCausalLM" | "GraniteMoeForCausalLM" => Some("granite"),
        "OlmoForCausalLM" => Some("olmo"),
        "Olmo2ForCausalLM" => Some("olmo2"),
        "Glm4ForCausalLM" => Some("glm4"),
        "InternLM2ForCausalLM" => Some("internlm2"),
        "GPTNeoXForCausalLM" => Some("gptneox"),
        "FalconForCausalLM" => Some("falcon"),
        "BloomForCausalLM" => Some("bloom"),
        "OPTForCausalLM" => Some("opt"),
        "StableLmForCausalLM" => Some("stablelm"),
        "ExaoneForCausalLM" => Some("exaone"),
        _ => None,
    }
}

fn direct_export_type(ty: u64) -> bool {
    matches!(ty, 0 | 1 | 8 | 30)
}

struct ParsedRecipe {
    default_name: String,
    default_id: u64,
    layers: BTreeMap<String, (String, u64)>,
    tensor_overrides: BTreeMap<String, (String, u64)>,
    needs_imatrix: bool,
}

fn parse_recipe_maps(recipe: &Value, namespace: Namespace) -> Result<ParsedRecipe> {
    let default_name = recipe["default_type"]
        .as_str()
        .context("layer recipe requires a supported default type")?
        .to_owned();
    let default_id = namespace
        .recipe_dtype(&default_name)
        .context("layer recipe requires a supported default type")?;
    let layers_obj = recipe["layers"]
        .as_object()
        .context("layer recipe requires layer assignments")?;
    ensure!(layers_obj.len() <= 1024, "too many GGUF layer overrides");
    let mut layers = BTreeMap::new();
    let mut needs_imatrix = IMATRIX_REQUIRED.contains(&default_name.as_str());
    for (id, value) in layers_obj {
        ensure!(
            id.parse::<u32>().ok().is_some_and(|n| n.to_string() == *id),
            "invalid GGUF layer ID"
        );
        let name = value
            .as_str()
            .context("unsupported GGUF layer assignment")?;
        let ty = namespace
            .recipe_dtype(name)
            .context("unsupported GGUF layer assignment")?;
        needs_imatrix |= IMATRIX_REQUIRED.contains(&name);
        layers.insert(id.clone(), (name.to_owned(), ty));
    }
    let mut tensor_overrides = BTreeMap::new();
    if let Some(tensors_obj) = recipe.get("tensors") {
        let map = tensors_obj
            .as_object()
            .context("layer recipe tensors must be an object")?;
        ensure!(map.len() <= 16384, "too many GGUF tensor overrides");
        for (tensor_name, value) in map {
            ensure!(
                super::inventory::valid_name(tensor_name),
                "invalid GGUF tensor override name"
            );
            let name = value
                .as_str()
                .context("unsupported GGUF tensor assignment")?;
            let ty = namespace
                .recipe_dtype(name)
                .context("unsupported GGUF tensor assignment")?;
            needs_imatrix |= IMATRIX_REQUIRED.contains(&name);
            tensor_overrides.insert(tensor_name.clone(), (name.to_owned(), ty));
        }
    }
    Ok(ParsedRecipe {
        default_name,
        default_id,
        layers,
        tensor_overrides,
        needs_imatrix,
    })
}

fn plan_tensors<'a>(
    entries: impl Iterator<Item = (&'a String, &'a [u64], Option<u64>)>,
    architecture: &str,
    default_id: u64,
    layers: &BTreeMap<String, (String, u64)>,
    tensor_overrides: &BTreeMap<String, (String, u64)>,
    namespace: Namespace,
    verify_compiler_types: Option<&BTreeMap<String, u64>>,
) -> Result<BTreeMap<String, StoredTensor>> {
    let mut used_layers = BTreeSet::new();
    let mut used_tensors = BTreeSet::new();
    let mut out = BTreeMap::new();
    for (name, shape, source_ty) in entries {
        ensure!(
            super::inventory::valid_name(name)
                && (1..=4).contains(&shape.len())
                && shape.iter().all(|dim| *dim > 0),
            "invalid GGUF layer tensor plan"
        );
        let ty = if let Some((_, override_ty)) = tensor_overrides.get(name) {
            used_tensors.insert(name.as_str());
            *override_ty
        } else if source_ty.is_some_and(|t| matches!(t, 24..=27)) {
            source_ty.unwrap()
        } else if shape.len() == 1 || (architecture == "gpt2" && name == "position_embd.weight") {
            source_ty.unwrap_or(0)
        } else {
            let layer = name
                .strip_prefix("blk.")
                .and_then(|tail| tail.split_once('.'))
                .map(|(i, _)| i);
            if let Some((layer_key, (_, layer_ty))) = layer.and_then(|id| layers.get_key_value(id))
            {
                used_layers.insert(layer_key.as_str());
                *layer_ty
            } else {
                default_id
            }
        };
        if let Some(expected_types) = verify_compiler_types {
            ensure!(
                expected_types.get(name) == Some(&ty),
                "GGUF compiler did not apply the reviewed policy to {name}"
            );
        }
        // Validate block-size divisibility for every planned tensor.
        let check = super::inventory::Tensor {
            offset: 0,
            shape: shape.to_vec(),
            ty,
        };
        check.bytes(ty, namespace)?;
        out.insert(
            name.clone(),
            StoredTensor {
                shape: shape.to_vec(),
                ggml_type: ty,
            },
        );
    }
    ensure!(!out.is_empty(), "GGUF layer plan contains no tensors");
    ensure!(
        used_layers.len() == layers.len(),
        "GGUF recipe selected an unknown decoder layer"
    );
    ensure!(
        used_tensors.len() == tensor_overrides.len(),
        "GGUF recipe selected an unknown tensor override"
    );
    Ok(out)
}

fn base_quantize_preset(default_name: &str, fork: bool) -> &'static str {
    if fork {
        return match default_name {
            "Q4_0_ROCMFP4" => "Q4_0_ROCMFP4",
            "Q4_0_ROCMFP4_FAST" => "Q4_0_ROCMFP4_FAST",
            "Q6_0_ROCMFPX" => "Q6_0_ROCMFPX",
            "Q8_0_ROCMFPX" => "Q8_0_ROCMFPX",
            "Q3_0_ROCMFPX" => "Q3_0_ROCMFPX",
            _ => "Q4_0_ROCMFP4",
        };
    }
    match default_name {
        "F16" => "F16",
        "BF16" => "BF16",
        "Q4_0" => "Q4_0",
        "Q4_1" => "Q4_1",
        "Q5_0" => "Q5_0",
        "Q5_1" => "Q5_1",
        "Q8_0" => "Q8_0",
        "Q2_K" => "Q2_K",
        "Q3_K" => "Q3_K",
        "Q4_K" => "Q4_K",
        "Q5_K" => "Q5_K",
        "Q6_K" => "Q6_K",
        "IQ1_S" => "IQ1_S",
        "IQ1_M" => "IQ1_M",
        "IQ2_XXS" => "IQ2_XXS",
        "IQ2_XS" => "IQ2_XS",
        "IQ2_S" => "IQ2_S",
        "IQ3_XXS" => "IQ3_XXS",
        "IQ3_S" => "IQ3_S",
        "IQ4_NL" => "IQ4_NL",
        "IQ4_XS" => "IQ4_XS",
        "TQ1_0" => "TQ1_0",
        "TQ2_0" => "TQ2_0",
        "Q1_0" => "Q1_0",
        "Q2_0" => "Q2_0",
        _ => "Q8_0",
    }
}

pub(super) fn run(job: &Job, cwd: &Path, progress: &Progress) -> Result<Value> {
    let options: Options =
        serde_json::from_value(job.options.clone()).context("invalid GGUF layer recipe options")?;
    let verify = job.kind == "verify";
    ensure!(
        env::var("BREWERY_GGUF_LAYER_RECIPE").as_deref() == Ok("1")
            && env::var_os("BREWERY_EXPECTED_SOURCE_SHA256").is_none(),
        "GGUF layer recipes are not configured on this worker"
    );
    ensure!(
        matches!(job.kind.as_str(), "inspect" | "plan" | "convert" | "verify")
            && job.prompt.is_none()
            && options.output_format == "gguf"
            && options.layer_plan_sha256.is_none() == (job.kind == "inspect"),
        "invalid GGUF layer recipe stage"
    );
    let namespace = match (
        options.encoder_family.as_deref(),
        options.encoder_revision.as_deref(),
    ) {
        (None, None) => Namespace::Stock,
        (Some("rocmfpx"), Some(ROCMFPX_REVISION)) => Namespace::RocmFpx,
        _ => bail!("unsupported GGUF encoder family or revision"),
    };
    let fork = namespace == Namespace::RocmFpx;
    let ParsedRecipe {
        default_name,
        default_id,
        layers,
        tensor_overrides,
        needs_imatrix,
    } = parse_recipe_maps(&options.layer_recipe, namespace)?;
    ensure!(
        !needs_imatrix || options.imatrix.is_some(),
        "this GGUF layer recipe requires a registered imatrix"
    );

    let source = job
        .inputs
        .first()
        .context("missing GGUF layer recipe source")?;
    let standalone = source.kind == "safetensors";
    let direct_gguf = source.kind == "gguf";
    let assets_index = 1 + usize::from(verify);
    let base_inputs = assets_index + usize::from(standalone);
    ensure!(
        (standalone || source.kind == "hf" || direct_gguf)
            && job.inputs.len() == base_inputs + usize::from(options.imatrix.is_some())
            && options.imatrix.is_none_or(|idx| idx == base_inputs)
            && (!standalone || job.inputs[assets_index].kind == "assets")
            && (!verify || job.inputs[1].kind == "gguf")
            && job.inputs.iter().all(|input| input.host == source.host
                && input
                    .source_host
                    .as_ref()
                    .is_none_or(|host| *host == source.host)
                && input.integrity_basis.is_none()
                && !cwd.starts_with(&input.path)),
        "GGUF layer recipe requires direct inputs in order"
    );

    let mut roles = vec![("source", 0)];
    if standalone {
        roles.push(("assets", assets_index));
    }
    let imatrix = if let Some(index) = options.imatrix {
        let input = &job.inputs[index];
        let meta = integrity::canonical(&input.path)?;
        ensure!(
            input.kind == "imatrix"
                && meta.is_file()
                && (1..=if direct_gguf {
                    brewery_worker::imatrix::MATRIX_LIMIT
                } else {
                    256 << 20
                })
                    .contains(&meta.len()),
            "expected a bounded registered imatrix file"
        );
        roles.push(("imatrix", index));
        Some((index, input.path.as_path()))
    } else {
        None
    };

    let ids = integrity::check_inputs(&job.inputs, progress)?;
    let original_sha = &ids[0].sha256;
    let assets_sha = standalone.then(|| &ids[assets_index].bundle_sha256);
    ensure!(
        options.layer_recipe["source_sha256"].as_str() == Some(original_sha),
        "layer recipe source SHA-256 mismatch"
    );
    let source_sha = integrity::source_hash(&job.inputs, &ids, &roles);
    let scratch = tempfile::Builder::new()
        .prefix(".gguf-layers-")
        .tempdir_in(cwd)?;
    let work = scratch.path();
    let threads = child_threads(None)?;

    let (architecture, tensors, direct_export, exporter_tool, quantizer_tool) = if direct_gguf {
        let fp = Model::open(&source.path, Namespace::Stock)?;
        fp.check_stock_source()?;
        ensure!(
            fp.tensors
                .values()
                .all(|tensor| matches!(tensor.ty, 0 | 1 | 24..=27 | 30)),
            "source GGUF must contain only F32/F16/BF16 weights and integral tensors"
        );
        let tensors = plan_tensors(
            fp.tensors
                .iter()
                .map(|(n, t)| (n, t.shape.as_slice(), Some(t.ty))),
            &fp.architecture,
            default_id,
            &layers,
            &tensor_overrides,
            namespace,
            None,
        )?;
        let quantizer = if fork {
            Tool::rocmfpx(work)?
        } else if fp.architecture == "qwen4exp" && env::var_os("BREWERY_QWEN4_QUANTIZER").is_some()
        {
            Tool::pinned(
                work,
                "BREWERY_QWEN4_QUANTIZER",
                "BREWERY_QWEN4_QUANTIZER_SHA256",
                "qwen4-quantize",
                "Qwen4 quantizer",
            )?
        } else {
            Tool::open("BREWERY_GGUF_QUANTIZER")?
        };
        (fp.architecture, tensors, false, None, Some(quantizer))
    } else {
        let recipe = work.join("recipe.json");
        write_json(&recipe, &options.layer_recipe)?;
        let tool = Tool::open("BREWERY_GGUF_HF_EXPORTER")?;
        let mut cmd = tool.command(work, threads);
        for name in [
            "BREWERY_GGUF_PYTHON",
            "BREWERY_LLAMA_CPP",
            "BREWERY_QWEN4_LLAMA_CPP",
            "BREWERY_QWEN4_PYTHON",
            "BREWERY_QWEN4_PYTHON_BASE",
            "BREWERY_QWEN4_PYTHON_SHA256",
        ] {
            if let Some(value) = env::var_os(name) {
                if name != "BREWERY_QWEN4_PYTHON_SHA256" {
                    ensure!(Path::new(&value).is_absolute(), "{name} must be absolute");
                }
                cmd.env(name, value);
            }
        }
        cmd.arg("compile-layer-recipe")
            .arg("--source")
            .arg(&source.path)
            .arg("--recipe")
            .arg(&recipe);
        if standalone {
            cmd.arg("--assets").arg(&job.inputs[assets_index].path);
        }
        let (receipt, _) = tool.capture(&mut cmd, work)?;
        let compiled: Compiled =
            serde_json::from_slice(&receipt).context("invalid GGUF layer compile receipt")?;
        ensure!(
            compiled.kind == "compile-layer-recipe"
                && compiled.source_format == source.kind
                && compiled.source_sha256 == *original_sha
                && compiled.assets_sha256.as_ref() == assets_sha
                && compiled.layer_recipe == options.layer_recipe,
            "GGUF layer compiler did not attest pinned source and recipe"
        );
        let architecture = compiled
            .gguf_architecture
            .clone()
            .or_else(|| hf_to_gguf_arch(&compiled.architecture).map(str::to_owned))
            .context("unsupported GGUF layer recipe architecture")?;
        ensure!(
            super::inventory::valid_name(&architecture),
            "invalid GGUF layer recipe architecture"
        );
        let all_direct_types = direct_export_type(default_id)
            && layers.values().all(|(_, ty)| direct_export_type(*ty))
            && tensor_overrides
                .values()
                .all(|(_, ty)| direct_export_type(*ty));
        let direct_export = !fork
            && imatrix.is_none()
            && tensor_overrides.is_empty()
            && all_direct_types
            && matches!(
                compiled.architecture.as_str(),
                "GPT2LMHeadModel" | "Qwen2ForCausalLM"
            );
        ensure!(
            !compiled.expected_gguf_tensors.is_empty()
                && compiled.expected_gguf_tensors.len() == compiled.expected_ggml_types.len(),
            "GGUF layer compiler returned an incomplete tensor plan"
        );
        let tensors = plan_tensors(
            compiled
                .expected_gguf_tensors
                .iter()
                .map(|(n, s)| (n, s.as_slice(), None)),
            &architecture,
            default_id,
            &layers,
            &tensor_overrides,
            namespace,
            if direct_export {
                Some(&compiled.expected_ggml_types)
            } else {
                None
            },
        )?;
        let quantizer = if direct_export {
            None
        } else if fork {
            Some(Tool::rocmfpx(work)?)
        } else if architecture == "qwen4exp" && env::var_os("BREWERY_QWEN4_QUANTIZER").is_some() {
            Some(Tool::pinned(
                work,
                "BREWERY_QWEN4_QUANTIZER",
                "BREWERY_QWEN4_QUANTIZER_SHA256",
                "qwen4-quantize",
                "Qwen4 quantizer",
            )?)
        } else {
            Some(Tool::open("BREWERY_GGUF_QUANTIZER")?)
        };
        (architecture, tensors, direct_export, Some(tool), quantizer)
    };

    let estimated = tensors.values().try_fold(0u64, |total, tensor| {
        let t = super::inventory::Tensor {
            offset: 0,
            shape: tensor.shape.clone(),
            ty: tensor.ggml_type,
        };
        total
            .checked_add(t.bytes(t.ty, namespace)?)
            .context("GGUF plan extent overflow")
    })?;
    let source_bytes = roles.iter().try_fold(0u64, |total, (_, i)| {
        total
            .checked_add(ids[*i].bytes)
            .context("GGUF source size overflow")
    })?;
    let scratch_bytes = estimated
        .checked_mul(2)
        .and_then(|n| n.checked_add(source_bytes))
        .and_then(|n| n.checked_add(128 << 20))
        .context("GGUF disk estimate overflow")?;
    let disk = converter::disk_preflight(cwd, scratch_bytes)?;
    let tool_sha = exporter_tool
        .as_ref()
        .or(quantizer_tool.as_ref())
        .map(|t| t.sha.as_str())
        .context("missing layer recipe tool identity")?;
    let mut plan = json!({
        "recipe": options.layer_recipe,
        "assets_sha256": assets_sha,
        "source_bundle_sha256": source_sha,
        "architecture": architecture,
        "tensors": tensors,
        "exporter_sha256": tool_sha,
    });
    if exporter_tool.is_some() {
        if let Some(q) = &quantizer_tool {
            plan["quantizer_sha256"] = json!(q.sha);
        }
    }
    let plan_sha = format!("{:x}", Sha256::digest(serde_json::to_vec(&plan)?));
    ensure!(
        options
            .layer_plan_sha256
            .as_ref()
            .is_none_or(|pinned| *pinned == plan_sha),
        "GGUF layer plan SHA-256 changed since inspection"
    );
    let mut report = json!({
        "architecture": architecture,
        "output_gguf_bytes_estimate": estimated,
        "planned_tensors": tensors,
    });
    let mut file_verification = Value::Null;
    let mut pending = None;
    let artifact = if job.kind == "convert" || verify {
        let staging = work.join("staged");
        let path = if verify {
            job.inputs[1].path.clone()
        } else {
            staging.join("model.gguf")
        };
        let identified = if verify {
            None
        } else {
            ensure!(
                disk["fits"] == true,
                "insufficient disk for GGUF layer recipe"
            );
            if direct_export {
                let tool = exporter_tool.as_ref().unwrap();
                let recipe = work.join("recipe.json");
                let mut cmd = tool.command(work, threads);
                for name in ["BREWERY_GGUF_PYTHON", "BREWERY_LLAMA_CPP"] {
                    if let Some(value) = env::var_os(name) {
                        ensure!(Path::new(&value).is_absolute(), "{name} must be absolute");
                        cmd.env(name, value);
                    }
                }
                cmd.arg("export-layer-recipe")
                    .arg("--source")
                    .arg(&source.path)
                    .arg("--recipe")
                    .arg(&recipe)
                    .arg("--output")
                    .arg(&staging);
                if standalone {
                    cmd.arg("--assets").arg(&job.inputs[assets_index].path);
                }
                let (receipt, _) = tool.capture(&mut cmd, work)?;
                let emitted: Value = serde_json::from_slice(&receipt)
                    .context("invalid GGUF layer export receipt")?;
                ensure!(
                    emitted["kind"] == "export-layer-recipe"
                        && emitted["source_sha256"].as_str() == Some(original_sha)
                        && emitted["assets_sha256"] == json!(assets_sha)
                        && emitted["layer_recipe"] == plan["recipe"]
                        && emitted["gguf_inventory"] == plan["tensors"]
                        && emitted["artifact"]["path"] == json!(path),
                    "exporter did not attest the complete GGUF layer recipe"
                );
                let identified = integrity::identify_output(&path, progress)?;
                ensure!(
                    emitted["artifact"]["sha256"] == identified.sha256
                        && emitted["artifact"]["bytes"] == identified.bytes,
                    "GGUF layer exporter output identity mismatch"
                );
                Some(identified)
            } else {
                fs::create_dir_all(&staging)?;
                let fp_path = if direct_gguf {
                    source.path.clone()
                } else {
                    let tool = exporter_tool.as_ref().context("missing HF exporter")?;
                    let export_dir = work.join("hf-export");
                    export(
                        tool,
                        work,
                        threads,
                        &source.path,
                        standalone.then_some(job.inputs[assets_index].path.as_path()),
                        Some(&export_dir),
                        false,
                        None,
                        (architecture == "qwen4exp").then_some(original_sha.as_str()),
                    )?;
                    let exported = export_dir.join("model.gguf");
                    ensure!(
                        integrity::canonical(&exported)?.is_file()
                            && fs::read_dir(&export_dir)?.count() == 1,
                        "HF exporter must emit exactly one regular model.gguf"
                    );
                    exported
                };
                let staged_imatrix = if let Some((index, matrix_path)) = imatrix {
                    let dest = work.join("imatrix.data");
                    fs::copy(matrix_path, &dest)?;
                    let (copy, _) = integrity::file_digest(&dest, "imatrix".into())?;
                    ensure!(
                        copy.sha256 == ids[index].sha256 && copy.bytes == ids[index].bytes,
                        "staged imatrix does not match the verified input"
                    );
                    ids[index].check()?;
                    Some(Path::new("imatrix.data"))
                } else {
                    None
                };
                let quantizer = quantizer_tool
                    .as_ref()
                    .context("GGUF quantizer is missing")?;
                let mut cmd = quantizer.command(work, threads);
                if let Some(matrix_path) = staged_imatrix {
                    cmd.arg("--imatrix").arg(matrix_path);
                }
                for (name, tensor) in &tensors {
                    let ty_name = namespace.spec(tensor.ggml_type)?.1;
                    let ty_arg = if fork {
                        ty_name.to_ascii_lowercase()
                    } else {
                        ty_name.to_owned()
                    };
                    cmd.arg("--tensor-type")
                        .arg(format!("^{}$={ty_arg}", escape_exact(name)));
                }
                cmd.arg(&fp_path)
                    .arg(&path)
                    .arg(base_quantize_preset(&default_name, fork))
                    .arg(threads.to_string());
                let (stdout, stderr) = quantizer.capture(&mut cmd, work)?;
                let log = String::from_utf8([stdout, stderr].concat())
                    .context("invalid GGUF tool log encoding")?;
                let rejected = log.lines().find(|line| {
                    let lower = line.to_ascii_lowercase();
                    [
                        "falling back to",
                        "required fallback quantization",
                        "will require an imatrix",
                        "missing importance matrix",
                    ]
                    .iter()
                    .any(|s| lower.contains(s))
                });
                if let Some(line) = rejected {
                    bail!(
                        "GGUF quantizer reported a fallback or missing importance matrix: {line}"
                    );
                }
                ensure!(
                    fs::symlink_metadata(&path)?.is_file(),
                    "quantizer did not emit a regular GGUF"
                );
                Some(integrity::identify_output(&path, progress)?)
            }
        };
        let pinned_output = identified.as_ref().unwrap_or_else(|| &ids[1]);
        pinned_output.check()?;
        let actual = Model::open(&path, namespace)?;
        let stored = actual
            .tensors
            .iter()
            .map(|(name, t)| {
                (
                    name.clone(),
                    StoredTensor {
                        shape: t.shape.clone(),
                        ggml_type: t.ty,
                    },
                )
            })
            .collect::<BTreeMap<_, _>>();
        ensure!(
            actual.architecture == architecture && stored == tensors,
            "independent GGUF inventory differs from the reviewed layer plan"
        );
        report["stored_tensors"] = json!(stored);
        report["gguf_tensors"] = actual.summary(&BTreeMap::new(), namespace);
        report["passed"] = json!(true);
        report["tensor_payloads_read"] = json!(true);
        file_verification = json!({"status":"passed","scope":"physical SHA-256, GGUF architecture, complete tensor inventory, shapes, payload bounds and exact planned types; no numerical or runtime check"});
        ids.iter().try_for_each(integrity::Identity::check)?;
        pinned_output.check()?;
        if let Some(output) = identified {
            let destination = cwd.join("converted.gguf");
            let artifact = output.artifact(&destination, "gguf");
            pending = Some((path.clone(), destination));
            artifact
        } else {
            report_artifact(cwd, progress, &report, &job.kind)?
        }
    } else {
        report_artifact(cwd, progress, &report, &job.kind)?
    };
    ids.iter().try_for_each(integrity::Identity::check)?;
    if let Some((path, destination)) = pending {
        // Last, so that a failed job leaves no output.
        finalise::publish(&path, &destination)?;
    }
    let mut backend_receipt = json!({
        "tool": if direct_export { "gguf-export-hf" } else { "llama-quantize" },
        "executable_sha256": quantizer_tool.as_ref().or(exporter_tool.as_ref()).map(|t| &t.sha),
    });
    if let Some(exp) = &exporter_tool {
        backend_receipt["hf_exporter_sha256"] = json!(exp.sha);
    }
    if fork {
        backend_receipt["encoder_family"] = json!("rocmfpx");
        backend_receipt["encoder_revision"] = json!(ROCMFPX_REVISION);
        backend_receipt["stock_runtime_compatible"] = json!(false);
    }
    Ok(json!({
        "kind": job.kind,
        "host": source.host,
        "output_format": "gguf",
        "source_sha256": source_sha,
        "source_digest_scope": "role-qualified physical source bundles",
        "inputs": ids.iter().zip(&job.inputs).map(|(id, input)| id.input(input)).collect::<Vec<_>>(),
        "layer_plan_sha256": plan_sha,
        "layer_recipe_plan": plan,
        "artifact": artifact,
        "report": report,
        "disk_preflight": disk,
        "file_verification": file_verification,
        "backend_receipt": backend_receipt,
        "release_qualified": false,
    }))
}
