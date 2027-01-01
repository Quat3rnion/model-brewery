//! Map Hugging Face tensor names and architectures to llama.cpp GGUF LoRA names.
use serde_json::Value;

/// Map a Hugging Face `config.json` `model_type` to a llama.cpp `general.architecture`.
pub fn gguf_architecture(config: &Value) -> Option<String> {
    let model_type = config.get("model_type").and_then(Value::as_str)?;
    let arch = match model_type {
        "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text" => "qwen4exp",
        "qwen3_5" | "qwen3_5_text" => "qwen35",
        "qwen3_5_moe" => "qwen35moe",
        "qwen3_moe" => "qwen3moe",
        "qwen3" => "qwen3",
        "qwen2_moe" => "qwen2moe",
        "qwen2" => "qwen2",
        "llama" | "mistral" | "mixtral" => "llama",
        "gemma" => "gemma",
        "gemma2" => "gemma2",
        "gemma3" | "gemma3_text" => "gemma3",
        "gpt2" => "gpt2",
        "phi3" => "phi3",
        "deepseek_v2" | "deepseek_v3" => "deepseek2",
        other if is_valid_arch(other) => other,
        _ => return None,
    };
    Some(arch.to_owned())
}

pub fn is_valid_arch(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Map a Hugging Face SafeTensors weight name to the corresponding GGUF base tensor name.
///
/// The caller appends `.lora_a` or `.lora_b` to the returned string.
pub fn hf_to_gguf_base(name: &str) -> Option<String> {
    // Strip optional multimodal/text prefix.
    let stripped = name
        .strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("model."))
        .unwrap_or(name);

    match stripped {
        "embed_tokens.weight" | "wte.weight" => return Some("token_embd.weight".into()),
        "lm_head.weight" => return Some("output.weight".into()),
        _ => {}
    }

    if let Some(rest) = stripped.strip_prefix("layers.")
        && let Some((layer, tail)) = rest.split_once('.')
        && !layer.is_empty()
        && layer.bytes().all(|b| b.is_ascii_digit())
    {
        let mapped = match tail {
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "mlp.gate_proj.weight" => "ffn_gate.weight",
            "mlp.up_proj.weight" => "ffn_up.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            "mlp.gate_up_proj.weight" => "ffn_gate_up.weight",
            "mlp.shared_expert.gate_proj.weight" => "ffn_gate_shexp.weight",
            "mlp.shared_expert.up_proj.weight" => "ffn_up_shexp.weight",
            "mlp.shared_expert.down_proj.weight" => "ffn_down_shexp.weight",
            "mlp.shared_expert.gate_up_proj.weight" => "ffn_gate_up_shexp.weight",
            "mlp.shared_expert_gate.weight" => "ffn_gate_inp_shexp.weight",
            "mlp.gate.weight" => "ffn_gate_inp.weight",
            "mlp.experts.down_proj" | "mlp.experts.down_proj.weight" => "ffn_down_exps.weight",
            "mlp.experts.gate_proj" | "mlp.experts.gate_proj.weight" => "ffn_gate_exps.weight",
            "mlp.experts.up_proj" | "mlp.experts.up_proj.weight" => "ffn_up_exps.weight",
            "mlp.experts.gate_up_proj" | "mlp.experts.gate_up_proj.weight" => {
                "ffn_gate_up_exps.weight"
            }
            "linear_attn.in_proj_qkv.weight" => "attn_qkv.weight",
            "linear_attn.in_proj_z.weight" => "attn_gate.weight",
            "linear_attn.out_proj.weight" => "ssm_out.weight",
            _ => return None,
        };
        return Some(format!("blk.{layer}.{mapped}"));
    }

    // GPT-2 style blocks (`h.{L}.*` or `transformer.h.{L}.*`).
    let gpt = stripped.strip_prefix("transformer.").unwrap_or(stripped);
    if let Some(rest) = gpt.strip_prefix("h.")
        && let Some((layer, tail)) = rest.split_once('.')
        && !layer.is_empty()
        && layer.bytes().all(|b| b.is_ascii_digit())
    {
        let mapped = match tail {
            "attn.c_attn.weight" => "attn_qkv.weight",
            "attn.c_proj.weight" => "attn_output.weight",
            "mlp.c_fc.weight" => "ffn_up.weight",
            "mlp.c_proj.weight" => "ffn_down.weight",
            _ => return None,
        };
        return Some(format!("blk.{layer}.{mapped}"));
    }

    None
}

/// Convert a 2D weight tensor name (`foo.bar.weight`) to its PEFT module stem (`foo.bar`).
pub fn peft_module_stem(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}
