use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Command, Output, Stdio},
};

fn stage(root: &Path, kind: &str, options: Value, inputs: Vec<Value>, exe: &Path) -> Output {
    let work = root.join(kind);
    fs::create_dir(&work).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
        .env("BREWERY_GGUF_QUANTIZER", exe)
        .env("BREWERY_GGUF_HF_EXPORTER", root.join("exporter"))
        .env_remove("BREWERY_EXPECTED_SOURCE_SHA256")
        .current_dir(work)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    write!(
        child.stdin.take().unwrap(),
        "{}",
        json!({"kind":kind,"inputs":inputs,"options":options})
    )
    .unwrap();
    child.wait_with_output().unwrap()
}

fn private_quantizer(root: &Path) -> std::path::PathBuf {
    let quantizer = root.join("quantizer");
    fs::write(&quantizer, "#!/bin/sh\nexit 1\n").unwrap();
    fs::set_permissions(&quantizer, fs::Permissions::from_mode(0o700)).unwrap();
    quantizer
}

#[test]
fn eligible_hf_exports_accept_registered_imatrices() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let work = root.join("work");
    let hf = root.join("snapshot");
    let qwen4 = root.join("qwen4");
    let weights = root.join("model.safetensors");
    let matrix = root.join("imatrix.data");
    let exporter = root.join("exporter");
    fs::create_dir(&work).unwrap();
    fs::create_dir(&hf).unwrap();
    fs::create_dir(&qwen4).unwrap();
    fs::write(&weights, b"weights").unwrap();
    let write_gguf = |path: &Path, is_matrix: bool, width: u64| {
        fn string(out: &mut Vec<u8>, value: &str) {
            out.extend((value.len() as u64).to_le_bytes());
            out.extend(value.as_bytes());
        }
        let tensors = if is_matrix {
            vec![
                ("blk.0.attn_q.weight.in_sum2", vec![width]),
                ("blk.0.attn_q.weight.counts", vec![1]),
            ]
        } else {
            vec![("blk.0.attn_q.weight", vec![256, 256])]
        };
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend(1u64.to_le_bytes());
        string(
            &mut out,
            if is_matrix {
                "general.type"
            } else {
                "general.architecture"
            },
        );
        out.extend(8u32.to_le_bytes());
        string(&mut out, if is_matrix { "imatrix" } else { "qwen2" });
        let mut payload = 0u64;
        for (name, shape) in tensors {
            string(&mut out, name);
            out.extend((shape.len() as u32).to_le_bytes());
            for dim in &shape {
                out.extend(dim.to_le_bytes());
            }
            out.extend(0u32.to_le_bytes());
            out.extend(payload.to_le_bytes());
            payload += (4 * shape.iter().product::<u64>()).next_multiple_of(32);
        }
        out.resize(out.len().next_multiple_of(32) + payload as usize, 0);
        fs::write(path, out).unwrap();
    };
    write_gguf(&root.join("reference.gguf"), false, 256);
    write_gguf(&matrix, true, 256);
    fs::write(
        &exporter,
        r#"#!/bin/sh
set -eu
action=$1
case "$3" in
  *.safetensors) arch=GPT2LMHeadModel; format=safetensors ;;
  */qwen4) arch=Qwen4MoeForConditionalGeneration; format=hf ;;
  *) arch=Qwen2ForCausalLM; format=hf ;;
esac
if [ "$action" = export ]; then
    while [ "$1" != --output ]; do shift; done
    mkdir -p "$2"
    cp "$(dirname "$0")/reference.gguf" "$2/model.gguf"
fi
printf '{"source_format":"%s","export_supported":true,"architecture":"%s","llama_cpp_commit":"72a780e6a6b5e64aee96379f67765760003d7948","expected_gguf_tensors":{"blk.0.attn_q.weight":[256,256]}}\n' "$format" "$arch"
"#,
    )
    .unwrap();
    fs::set_permissions(&exporter, fs::Permissions::from_mode(0o700)).unwrap();
    let quantizer = private_quantizer(root);
    fs::write(&quantizer, "#!/bin/sh\nprintf '%s\\n' '[1/1] blk.0.attn_q.weight - [256, 256], type = f32, size = 1 -> 1 (iq2_xxs)'\n").unwrap();
    let probe = |mut inputs: Vec<Value>, preset: &str, with_matrix: bool| {
        let matrix_index = with_matrix.then(|| {
            let index = inputs.len();
            inputs.push(json!({"kind":"imatrix","host":"fixture","path":matrix}));
            index
        });
        let mut child = Command::new(env!("CARGO_BIN_EXE_brewery-engine"))
            .arg("--gguf-eligibility")
            .env("BREWERY_GGUF_HF_EXPORTER", &exporter)
            .env("BREWERY_GGUF_QUANTIZER", &quantizer)
            .env_remove("BREWERY_EXPECTED_SOURCE_SHA256")
            .current_dir(&work)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        write!(
            child.stdin.take().unwrap(),
            "{}",
            json!({"kind":"inspect","inputs":inputs,"options":{
                "output_format":"gguf","gguf_type":preset,"imatrix":matrix_index
            }})
        )
        .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "{output:?}");
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    for inputs in [
        vec![json!({"kind":"hf","host":"fixture","path":hf})],
        vec![
            json!({"kind":"safetensors","host":"fixture","path":weights}),
            json!({"kind":"assets","host":"fixture","path":hf}),
        ],
    ] {
        assert_eq!(
            probe(inputs.clone(), "IQ2_XXS", true),
            json!({"eligible":true})
        );
        for (preset, with_matrix, reason) in [
            ("IQ2_XXS", false, "requires a registered imatrix"),
            ("TQ2_0", true, "ternary"),
        ] {
            let denied = probe(inputs.clone(), preset, with_matrix);
            assert_eq!(denied["eligible"], false, "{denied}");
            assert!(
                denied["reason"].as_str().unwrap().contains(reason),
                "{denied}"
            );
        }
    }
    let qwen4 = vec![json!({"kind":"hf","host":"fixture","path":qwen4})];
    assert_eq!(
        probe(qwen4.clone(), "Q4_K_M", false),
        json!({"eligible":true})
    );
    let denied = probe(qwen4, "Q4_K_M", true);
    assert_eq!(denied["eligible"], false, "{denied}");
    assert!(
        denied["reason"]
            .as_str()
            .unwrap()
            .contains("without overrides or imatrix"),
        "{denied}"
    );
    write_gguf(&matrix, true, 128);
    let denied = probe(
        vec![json!({"kind":"hf","host":"fixture","path":hf})],
        "IQ2_XXS",
        true,
    );
    assert_eq!(denied["eligible"], false, "{denied}");
    assert!(
        denied["reason"]
            .as_str()
            .unwrap()
            .contains("missing imatrix coverage"),
        "{denied}"
    );
}

#[test]
fn gguf_route_requires_a_dedicated_quantizer_before_reading_the_model() {
    let tmp = tempfile::tempdir().unwrap();
    let source = tmp.path().join("source.gguf");
    fs::write(&source, b"GGUF").unwrap();
    let out = stage(
        tmp.path(),
        "inspect",
        json!({"output_format":"gguf","gguf_type":"Q8_0"}),
        vec![json!({"kind":"gguf","host":"fixture","path":source})],
        Path::new("inherited-command"),
    );
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("BREWERY_GGUF_QUANTIZER must be absolute")
    );
}

#[test]
fn imatrix_refuses_inputs_that_do_not_match_their_pins() {
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("model.gguf");
    let text = tmp.path().join("calibration.txt");
    fs::write(&model, b"GGUF").unwrap();
    fs::write(&text, b"calibration text").unwrap();
    let out = stage(
        tmp.path(),
        "imatrix",
        json!({"source_sha256":"0".repeat(64),"calibration_sha256":"1".repeat(64),
               "ctx":128,"chunks":2}),
        vec![
            json!({"kind":"gguf","host":"fixture","path":model}),
            json!({"kind":"imatrix-calibration","host":"fixture","path":text}),
        ],
        &private_quantizer(tmp.path()),
    );
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("imatrix source SHA-256 mismatch"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn scratch_conversion_routes_to_the_standalone_gguf_converter() {
    let tmp = tempfile::tempdir().unwrap();
    let weights = tmp.path().join("scratch.safetensors");
    let assets = tmp.path().join("assets");
    fs::write(&weights, b"weights").unwrap();
    fs::create_dir(&assets).unwrap();
    let out = stage(
        tmp.path(),
        "scratch_gguf",
        json!({"output_format":"gguf","gguf_type":"BF16"}),
        vec![
            json!({"kind":"safetensors","host":"fixture","path":weights,"sha256":"0".repeat(64)}),
            json!({"kind":"assets","host":"fixture","path":assets}),
        ],
        &private_quantizer(tmp.path()),
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("SHA-256 mismatch"), "{stderr}");
}

#[test]
fn scratch_conversion_enables_private_exporter_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let weights = tmp.path().join("scratch.safetensors");
    let assets = tmp.path().join("assets");
    fs::write(&weights, b"abc").unwrap();
    fs::create_dir(&assets).unwrap();
    fs::write(assets.join("config.json"), b"{}").unwrap();
    let exporter = tmp.path().join("exporter");
    fs::write(
        &exporter,
        "#!/bin/sh\nfor arg; do\n if [ \"$arg\" = --scratch-private ]; then\n echo 'private mode selected' >&2\n fi\ndone\nexit 1\n",
    ).unwrap();
    fs::set_permissions(&exporter, fs::Permissions::from_mode(0o700)).unwrap();
    let out = stage(
        tmp.path(),
        "scratch_gguf",
        json!({"output_format":"gguf","gguf_type":"BF16"}),
        vec![
            json!({"kind":"safetensors","host":"fixture","path":weights,
                "sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}),
            json!({"kind":"assets","host":"fixture","path":assets}),
        ],
        &private_quantizer(tmp.path()),
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("private mode selected"), "{stderr}");
}

#[test]
fn standalone_inspect_passes_explicit_assets_and_attests_their_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let weights = root.join("weights");
    let assets = root.join("assets");
    fs::create_dir(&weights).unwrap();
    fs::create_dir(&assets).unwrap();
    let source = weights.join("explicit.safetensors");
    fs::write(&source, b"fixture weights").unwrap();
    fs::write(weights.join("config.json"), b"not selected").unwrap();
    fs::write(assets.join("config.json"), b"selected").unwrap();
    let quantizer = root.join("quantizer");
    fs::write(&quantizer, "#!/bin/sh\nexit 1\n").unwrap();
    fs::set_permissions(&quantizer, fs::Permissions::from_mode(0o700)).unwrap();
    let exporter = root.join("exporter");
    fs::write(
        &exporter,
        r#"#!/bin/sh
set -eu
test "$#" = 7
test "$1" = inspect
test "$2" = --source
test "${3##*/}" = explicit.safetensors
test "$(cat "$3")" = "fixture weights"
test "$4 $5 $6" = "--outtype bf16 --assets"
test "${7##*/}" = assets
test -f "$7/config.json"
printf '%s\n' '{"source_format":"safetensors","export_supported":true,"expected_gguf_tensors":{"output.weight":[2,2]}}'
"#,
    )
    .unwrap();
    fs::set_permissions(&exporter, fs::Permissions::from_mode(0o700)).unwrap();
    let inputs = vec![
        json!({"kind":"safetensors","host":"fixture","path":source}),
        json!({"kind":"assets","host":"fixture","path":assets}),
    ];
    let inspect = |inputs: Vec<Value>, preset: &str| {
        let output = stage(
            root,
            "inspect",
            json!({"output_format":"gguf","gguf_type":preset}),
            inputs,
            &quantizer,
        );
        fs::remove_dir_all(root.join("inspect")).unwrap();
        output
    };
    let digest = || {
        let output = inspect(inputs.clone(), "Q8_0");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(result["report"]["source_format"], "safetensors");
        assert_eq!(result["inputs"][1]["kind"], "assets");
        assert!(result["report"].get("quality_warning").is_none());
        result["source_sha256"].clone()
    };
    let initial = digest();
    fs::write(weights.join("config.json"), b"changed unselected sibling").unwrap();
    assert_eq!(digest(), initial);
    fs::write(assets.join("config.json"), b"changed explicit metadata").unwrap();
    assert_ne!(digest(), initial);
    for preset in ["Q1_0", "TQ1_0", "TQ2_0"] {
        let output = inspect(inputs.clone(), preset);
        assert!(output.status.success());
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(
            result["report"]["quality_warning"]
                .as_str()
                .is_some_and(|warning| warning.contains("checkpoint was not trained")),
            "missing quality warning for {preset}"
        );
    }
    let mut bad_pin = inputs;
    bad_pin[1]["bundle_sha256"] = json!("a".repeat(64));
    let output = inspect(bad_pin, "Q8_0");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("bundle SHA-256 mismatch"));
}

#[test]
#[ignore = "requires an explicitly selected tiny local fixture and CPU llama-quantize"]
fn real_cpu_quantizer_plan_convert_and_verify_exact_tensor_types() {
    let executable = std::env::var("BREWERY_TEST_LLAMA_QUANTIZE").unwrap();
    let source_path = std::env::var("BREWERY_TEST_TINY_GGUF").unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let input = json!({"kind":"gguf","host":"fixture","path":source_path});
    let options = json!({"output_format":"gguf","gguf_type":"Q8_0",
        "tensor_types":{"token_embd.weight":"F16"},"threads":1});
    let mut converted = Value::Null;
    for kind in ["inspect", "plan", "convert", "verify"] {
        let mut inputs = vec![input.clone()];
        if kind == "verify" {
            inputs.push(
                json!({"kind":"gguf","host":"fixture","path":converted["artifact"]["path"],
                "sha256":converted["artifact"]["sha256"]}),
            );
        }
        let out = stage(
            tmp.path(),
            kind,
            options.clone(),
            inputs,
            Path::new(&executable),
        );
        assert!(
            out.status.success(),
            "{kind}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let body: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(body["output_format"], "gguf");
        assert_eq!(body["release_qualified"], false);
        if kind == "convert" {
            assert_eq!(body["artifact"]["kind"], "gguf");
            converted = body;
        } else if kind == "verify" {
            assert_eq!(body["report"]["passed"], true);
            assert_eq!(body["source_sha256"], converted["source_sha256"]);
        }
    }
    let wrong = tmp.path().join("wrong");
    fs::create_dir(&wrong).unwrap();
    let different = json!({"output_format":"gguf","gguf_type":"Q8_0","tensor_types":{"token_embd.weight":"Q8_0"}});
    let out = stage(
        &wrong,
        "verify",
        different,
        vec![
            input,
            json!({"kind":"gguf","host":"fixture","path":converted["artifact"]["path"]}),
        ],
        Path::new(&executable),
    );
    assert!(!out.status.success() && out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("tensor type mismatch"));
}
