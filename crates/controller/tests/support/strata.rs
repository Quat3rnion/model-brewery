use super::*;
use sha2::{Digest, Sha256};
use std::{fs::File, os::unix::fs::FileExt, path::Path};

const PAGE: u64 = 16384;
const S1: u64 = PAGE;
const TRUNK_BYTES: u64 = 2732539904;
const PREKNOWING_BYTES: u64 = 169050112;
const S2: u64 = S1 + TRUNK_BYTES;
const S4: u64 = S2 + PREKNOWING_BYTES;
const BODY: u32 = 720896;
const EXPERTS: u64 = 40 * 256;
const S3: u64 = S4 + EXPERTS * BODY as u64;
const S5: u64 = S3 + EXPERTS * 32;
// An unsectioned page before S0 exercises the whole-file checksum.
const S0: u64 = S5 + 2 * PAGE;

fn fixture(path: &Path, malformed_directory: bool) {
    fixture_with(path, malformed_directory, |_| {});
}

fn fixture_with(path: &Path, malformed_directory: bool, edit: impl FnOnce(&mut Value)) {
    fixture_with_codec(path, malformed_directory, edit, [1, 1]);
}

fn fixture_with_codec(
    path: &Path,
    malformed_directory: bool,
    edit: impl FnOnce(&mut Value),
    first: [u8; 2],
) {
    let mut m = fixture_manifest();
    edit(&mut m);
    let mut s0 = zstd::bulk::compress(&serde_json::to_vec(&m).unwrap(), 1).unwrap();
    assert!(s0.len() + 8 < PAGE as usize);
    let pad = PAGE as usize - s0.len() - 8;
    s0.extend_from_slice(&[0x50, 0x2a, 0x4d, 0x18]);
    s0.extend_from_slice(&(pad as u32).to_le_bytes());
    s0.resize(PAGE as usize, 0);
    let mut s3 = vec![0; (EXPERTS * 32) as usize];
    let mut offset = 0u64;
    for (i, entry) in s3.chunks_exact_mut(32).enumerate() {
        let [gu, dn] = if i == 0 { first } else { [1, 1] };
        let scale_bytes = [48u32, 58];
        let down = 1024 + 8192 * scale_bytes[gu as usize];
        let raw = down + 4096 * scale_bytes[dn as usize];
        let slab_bytes = raw.next_multiple_of(PAGE as u32);
        entry[..2].copy_from_slice(&((i % 256) as u16).to_le_bytes());
        entry[2..4].copy_from_slice(&[gu, dn]);
        entry[6..8].copy_from_slice(&1u16.to_le_bytes());
        entry[8..16].copy_from_slice(&offset.to_le_bytes());
        entry[16..20].copy_from_slice(&slab_bytes.to_le_bytes());
        entry[20..24].copy_from_slice(&down.to_le_bytes());
        offset += u64::from(slab_bytes);
    }
    if malformed_directory {
        s3[20..24].copy_from_slice(&477184u32.to_le_bytes());
    }

    let s3_at = S4 + offset;
    let s5_at = s3_at + EXPERTS * 32;
    let s0_at = s5_at + 2 * PAGE;
    let info: [(u64, u64, u32, [u8; 32]); 6] = [
        (s0_at, PAGE, 0, Sha256::digest(&s0).into()),
        (
            S1,
            TRUNK_BYTES,
            1,
            decode_hash("ec4606b47ad6ea06b3c8d69c2783c285e6f5b859042fd20adf91e8d889f3ee5d"),
        ),
        (
            S2,
            PREKNOWING_BYTES,
            1,
            decode_hash("d22ecbb4b38d4c7814cc803a64835e4a01c8843a37fc137ca28d1d9142fa655b"),
        ),
        (s3_at, EXPERTS * 32, 0, Sha256::digest(&s3).into()),
        (
            S4,
            offset,
            1,
            decode_hash("d3f0fc4304cfd296b9a41db36387c70e9cf277079fe6bbe2bd6fb46dd86934e5"),
        ),
        (s5_at, PAGE, 0, Sha256::digest([0; PAGE as usize]).into()),
    ];
    let mut header = [0; PAGE as usize];
    header[..8].copy_from_slice(b"STRATA\0\x01");
    header[8] = 1;
    header[14] = 6;
    header[16] = 1;
    for (i, (off, len, flags, hash)) in info.into_iter().enumerate() {
        let entry = &mut header[32 + i * 64..][..64];
        entry[..8].copy_from_slice(&off.to_le_bytes());
        entry[8..16].copy_from_slice(&len.to_le_bytes());
        entry[16..48].copy_from_slice(&hash);
        entry[48..52].copy_from_slice(&(i as u32).to_le_bytes());
        entry[52..56].copy_from_slice(&flags.to_le_bytes());
    }
    let f = File::create(path).unwrap();
    f.set_len(s0_at + PAGE).unwrap();
    f.write_all_at(&header, 0).unwrap();
    f.write_all_at(&s3, s3_at).unwrap();
    f.write_all_at(&[0xa5], s0_at - 1).unwrap();
    f.write_all_at(&s0, s0_at).unwrap();
}

// Metadata-only geometry from the pinned Compact pack (e41f3637); payload
// sections are sparse zeroes. Do not use production geometry to build tests.
fn fixture_manifest() -> Value {
    let mut trunk = Vec::new();
    let mut offset = 0u64;
    for line in include_str!("strata-trunk.tsv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let mut columns = line.split('\t');
        let pattern = columns.next().unwrap();
        let format = columns.next().unwrap();
        let shape: Vec<u64> = columns
            .next()
            .unwrap()
            .split(',')
            .map(|n| n.parse().unwrap())
            .collect();
        let n = shape.iter().product::<u64>();
        let bytes = match format {
            "S6_K" => n / 256 * 198,
            "S8_K" => n / 256 * 262,
            "F32" => n * 4,
            "BF16" | "I16" => n * 2,
            "U8" | "BIN" => n,
            _ => panic!("unknown fixture format"),
        };
        let names = if let Some((layers, suffix)) = pattern.split_once(':') {
            (0..40)
                .filter(|i| match layers {
                    "all" => true,
                    "full" => i % 4 == 3,
                    "linear" => i % 4 != 3,
                    "ple" => *i == 1,
                    _ => panic!("unknown fixture layer set"),
                })
                .map(|i| format!("model.language_model.layers.{i}.{suffix}"))
                .collect()
        } else {
            vec![pattern.to_owned()]
        };
        for name in names {
            trunk.push(
                json!({"name":name,"format":format,"shape":shape,"offset":offset,"bytes":bytes}),
            );
            offset = (offset + bytes).next_multiple_of(256);
        }
    }
    assert_eq!(trunk.len(), 894);
    assert!(offset <= TRUNK_BYTES);
    let mut offset = 0;
    let preknowing = [
        ("alpha_stream_bf16", 655360),
        ("embed_lookahead_L0_L5_s8k", 3219456),
        ("hc_lookahead_k2_s8k", 20389888),
        ("hc_lookahead_k4_s8k", 19316736),
        ("hc_lookahead_k6_s8k", 18243584),
        ("top64k_screen_ids_i32", 262144),
        ("dfly_screen_head_s4k", 70254592),
        ("ple_hot_seed_ids_u32", 1048576),
        ("ple_hot_seed_q8_0", 35651584),
    ]
    .map(|(name, bytes)| {
        let region = json!({"name":name,"offset":offset,"bytes":bytes});
        offset += bytes;
        region
    });
    let layer_types = (1..=40)
        .map(|i| {
            if i % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect::<Vec<_>>();
    json!({"format":"strata_v1.2","tier":"compact","geometry":"q4_lite",
        "fwht_block":128,"page_align_bytes":PAGE,"trunk_tensors":trunk,"section2_preknowing":preknowing,
        "config":{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text",
            "num_hidden_layers":40,"num_experts":256,"num_experts_per_tok":8,
            "hidden_size":2048,"moe_intermediate_size":512,"vocab_size":248320,
            "shared_expert_intermediate_size":512,"num_attention_heads":16,"num_key_value_heads":2,
            "head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32,
            "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
            "hc_count":4,"hc_lowrank":256,"indexer_n_heads":4,"indexer_kv_heads":1,
            "indexer_head_dim":128,"indexer_compress_ratio":4,"ple_embed_dim":2048,
            "ple_conv_kernel_size":4,"ple_layer_ids":[2],"layer_types":layer_types}}
    })
}

fn decode_hash(s: &str) -> [u8; 32] {
    std::array::from_fn(|i| u8::from_str_radix(&s[i * 2..][..2], 16).unwrap())
}

fn binaries() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_brewery")).parent().unwrap()
}

fn app() -> Fixture {
    app_with(|_, _| {})
}

fn app_with(configure: impl FnOnce(&Fixture, &mut Value)) -> Fixture {
    let mut app = Fixture::new();
    let bin = binaries();
    for name in ["brewery-worker", "brewery-dispatch", "brewery-engine"] {
        assert!(
            bin.join(name).is_file(),
            "build {name} beside the controller"
        );
    }
    let worker = app.path("worker.json");
    fs::create_dir(app.path("approved")).unwrap();
    let mut config = json!({
            "root": app.path("worker"), "source_roots": [app.path("approved")],
            "engine":bin.join("brewery-engine"), "disk_reserve_bytes": 0
    });
    configure(&app, &mut config);
    fs::write(&worker, config.to_string()).unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{
            "local":true,"worker":bin.join("brewery-worker"),"config":worker,
            "capabilities":{"strata_inspect":true,"strata_verify":true}
        }}})
        .to_string(),
    )
    .unwrap();
    app.launch_with(&[("BREWERY_DISPATCH", bin.join("brewery-dispatch"))]);
    app
}

fn terminal(app: &Fixture, job: &Value) -> Value {
    wait_for_timeout(Duration::from_secs(90), || {
        let detail = app.detail(id(job));
        matches!(detail["state"].as_str(), Some("succeeded" | "failed")).then_some(detail)
    })
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_verify_expected_sha_is_in_request_and_job_response_contract() {
    let app = app();
    let bad = app.path("approved/contract.strata");
    fs::write(&bad, vec![0; PAGE as usize]).unwrap();
    let model = app.register("alpha", "strata", bad.to_str().unwrap());
    let options = json!({"expected_sha256":"a".repeat(64)});
    let queued = app.json(
        "POST",
        "/api/jobs",
        Some(json!({
            "kind":"strata_verify","host":"alpha","input_ids":[model],"options":options
        })),
        201,
    );
    assert_eq!(queued["options"], options);
    assert_eq!(app.detail(id(&queued))["options"], options);

    let contract = app.json("GET", "/api/openapi.json", None, 200);
    let schemas = &contract["components"]["schemas"];
    let schema = &schemas["StrataVerifyJob"]["properties"]["options"];
    assert!(
        schemas["Job"]["properties"]["options"]["anyOf"]
            .as_array()
            .unwrap()
            .contains(schema),
        "job response does not allow the verify request options"
    );
    let key = schema["$ref"].as_str().unwrap().rsplit('/').next().unwrap();
    assert_eq!(
        schemas[key]["properties"]["expected_sha256"]["$ref"],
        "#/components/schemas/Sha256"
    );
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_rejects_a_lookalike_trunk_with_a_missing_native_tensor() {
    let app = app();
    for (name, tensor, key, value) in [
        (
            "name",
            "lm_head.weight",
            "name",
            json!("model.language_model.fake_head.weight"),
        ),
        ("shape", "lm_head.weight", "shape", json!([2048, 248320])),
        (
            "format",
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            "format",
            json!("BF16"),
        ),
    ] {
        let path = app.path(&format!("approved/lookalike-{name}.strata"));
        fixture_with(&path, false, |manifest| {
            let row = manifest["trunk_tensors"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|t| t["name"] == tensor)
                .unwrap();
            row[key] = value;
            if key == "format" {
                row["bytes"] = json!(16384);
            }
        });
        let model = app.register("alpha", "strata", path.to_str().unwrap());
        let job = app.enqueue(json!({"kind":"strata_inspect","host":"alpha","input_ids":[model]}));
        let failed = terminal(&app, &json!({"id":job}));
        assert_eq!(failed["state"], "failed", "{name}: {failed}");
        assert!(
            failed["error"]
                .as_str()
                .unwrap()
                .contains("STRATA tensor tables invalid"),
            "{name}: {failed}"
        );
    }
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_rejects_a_lookalike_preknowing_region() {
    let app = app();
    for (name, index, key, value) in [
        // A look-alike rename satisfies the generic name rules but is not one
        // of the nine native preknowing regions.
        ("rename", 0usize, "name", json!("alpha_stream_bf17")),
        // One byte shorter, one byte later: the extent and non-overlap rules
        // still hold (section 2 carries 8 KiB of padding); only the fixed
        // native table rejects these.
        ("bytes", 8, "bytes", json!(35651583u64)),
        ("offset", 8, "offset", json!(133390337u64)),
    ] {
        let path = app.path(&format!("approved/lookalike-preknowing-{name}.strata"));
        fixture_with(&path, false, |manifest| {
            let region = manifest["section2_preknowing"]
                .as_array_mut()
                .unwrap()
                .get_mut(index)
                .unwrap();
            region[key] = value;
        });
        let model = app.register("alpha", "strata", path.to_str().unwrap());
        let job = app.enqueue(json!({"kind":"strata_inspect","host":"alpha","input_ids":[model]}));
        let failed = terminal(&app, &json!({"id":job}));
        assert_eq!(failed["state"], "failed", "{name}: {failed}");
        assert!(
            failed["error"]
                .as_str()
                .unwrap()
                .contains("STRATA tensor tables invalid"),
            "{name}: {failed}"
        );
    }
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_rejects_codec_zero_in_either_expert_matrix() {
    let app = app();
    for (name, first) in [("gate-up", [0, 1]), ("down", [1, 0])] {
        let path = app.path(&format!("approved/{name}.strata"));
        fixture_with_codec(&path, false, |_| {}, first);
        let model = app.register("alpha", "strata", path.to_str().unwrap());
        let job = app.enqueue(json!({"kind":"strata_inspect","host":"alpha","input_ids":[model]}));
        let failed = terminal(&app, &json!({"id":job}));
        assert_eq!(failed["state"], "failed", "{name}: {failed}");
        assert!(
            failed["error"]
                .as_str()
                .unwrap()
                .contains("STRATA expert directory invalid"),
            "{name}: {failed}"
        );
    }
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_never_uses_gpu_admission() {
    let app = app_with(|app, cfg| {
        let wrapper = app.path("gpu-wrapper");
        fs::write(
            &wrapper,
            format!(
                "#!/bin/sh\ntouch '{}'\nexit 73\n",
                app.path("gpu-wrapper-used").display()
            ),
        )
        .unwrap();
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o700)).unwrap();
        cfg["admission"] = json!(wrapper);
        let engine = app.path("engine-start-gate");
        fs::write(&engine, format!(
            "#!/bin/sh\nfor i in $(seq 1 50); do [ -e '{}' ] && break; sleep 0.1; done\nexec '{}'\n",
            app.path("engine-release").display(), binaries().join("brewery-engine").display()
        )).unwrap();
        fs::set_permissions(&engine, fs::Permissions::from_mode(0o700)).unwrap();
        cfg["engine"] = json!(engine);
    });
    let path = app.path("approved/cpu.strata");
    fs::write(&path, vec![0; PAGE as usize]).unwrap();
    let model = app.register("alpha", "strata", path.to_str().unwrap());
    for (kind, stage) in [
        ("strata_inspect", "Inspecting STRATA metadata"),
        ("strata_verify", "Verifying STRATA structure"),
    ] {
        let release = app.path("engine-release");
        if release.exists() {
            fs::remove_file(&release).unwrap();
        }
        let job = app.enqueue(json!({"kind":kind,"host":"alpha","input_ids":[model]}));
        let active = app.await_job(&job, |detail| {
            detail["progress"].as_str().is_some_and(|progress| {
                progress.starts_with(stage) || progress.starts_with("Starting admission wrapper")
            }) || detail["state"] == "failed"
        });
        fs::write(release, []).unwrap();
        assert!(
            active["progress"].as_str().unwrap().starts_with(stage),
            "{active}"
        );
        let failed = terminal(&app, &json!({"id":job}));
        assert!(
            failed["error"]
                .as_str()
                .unwrap()
                .contains("STRATA header invalid"),
            "{failed}"
        );
    }
    assert!(!app.path("gpu-wrapper-used").exists());
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_rejects_malformed_header_through_real_worker() {
    let app = app();
    let path = app.path("approved/not-a-pack.strata");
    fs::write(&path, vec![0; 16384]).unwrap();
    let model = app.register("alpha", "strata", path.to_str().unwrap());
    let job = app.json(
        "POST",
        "/api/jobs",
        Some(json!({
            "kind":"strata_inspect","host":"alpha","input_ids":[model]
        })),
        201,
    );
    let failed = terminal(&app, &job);
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(
        failed["error"].as_str().unwrap().contains("STRATA header"),
        "{failed}"
    );
    assert!(failed["result"].is_null());
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_mcp_and_http_distinguish_metadata_and_structural_coverage() {
    let app = app();
    let path = app.path("approved/compact.strata");
    fixture(&path, false);
    let register = mcp::call(
        &app,
        "register_model",
        json!({
            "idempotency_key":"strata-register", "kind":"strata","host":"alpha","path":path
        }),
    );
    assert_eq!(register["result"]["isError"], false, "{register}");
    let model = id(&register["result"]["structuredContent"]);
    let http = app.json("GET", "/api/openapi.json", None, 200);
    assert_eq!(
        http["components"]["schemas"]["NewJob"]["discriminator"]["mapping"]["strata_verify"],
        "#/components/schemas/StrataVerifyJob"
    );
    let inspect = mcp::call(
        &app,
        "create_job",
        json!({
            "idempotency_key":"strata-inspect","kind":"strata_inspect","host":"alpha","input_ids":[model]
        }),
    );
    assert_eq!(inspect["result"]["isError"], false, "{inspect}");
    let inspect = terminal(&app, &inspect["result"]["structuredContent"]);
    assert_eq!(inspect["state"], "succeeded", "{inspect}");
    let metadata = &inspect["result"];
    assert_eq!(metadata["coverage"], "metadata_only");
    assert_eq!(metadata["whole_file_hashed"], false);
    assert_eq!(metadata["verified_sections"], json!([0, 3]));
    assert_eq!(metadata["sha256"], Value::Null);
    assert_eq!(metadata["trunk_tensors"], 894);
    assert_eq!(metadata["routed_experts"], 10240);
    assert_eq!(metadata["expert_matrix_codecs"], json!({"S1.5":20480}));

    let verify = |options| {
        terminal(
            &app,
            &app.json(
                "POST",
                "/api/jobs",
                Some(json!({
                    "kind":"strata_verify","host":"alpha","input_ids":[model],"options":options
                })),
                201,
            ),
        )
    };
    let checked = verify(json!({}));
    assert_eq!(checked["state"], "succeeded", "{checked}");
    let result = &checked["result"];
    assert_eq!(result["coverage"], "structural_only");
    assert_eq!(result["whole_file_hashed"], true);
    assert_eq!(result["verified_sections"], json!([0, 1, 2, 3, 4, 5]));
    assert_eq!(result["runtime_status"], "unmeasured");
    assert_eq!(result["release_qualified"], false);
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(&path).unwrap(), &mut hash).unwrap();
    let independent_digest = format!("{:x}", hash.finalize());
    assert_eq!(result["sha256"], independent_digest);

    // Change padding only; all six section hashes are still correct.
    let f = fs::OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0xb5], S0 - 1).unwrap();
    let mismatch = mcp::call(
        &app,
        "create_job",
        json!({"kind":"strata_verify","host":"alpha","input_ids":[model],
            "idempotency_key":"strata-wrong-pin","options":{"expected_sha256":independent_digest}}),
    );
    assert_eq!(mismatch["result"]["isError"], false, "{mismatch}");
    let failed = terminal(&app, &mismatch["result"]["structuredContent"]);
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("STRATA whole-file SHA-256 mismatch"),
        "{failed}"
    );
    assert!(failed["result"].is_null());
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_rejects_section_corruption_and_invalid_expert_bounds() {
    let app = app();
    for (name, corrupt_directory, kind, error) in [
        (
            "trunk",
            false,
            "strata_verify",
            "STRATA section digest mismatch",
        ),
        (
            "directory",
            true,
            "strata_inspect",
            "STRATA expert directory invalid",
        ),
        (
            "manifest",
            false,
            "strata_inspect",
            "STRATA section digest mismatch",
        ),
    ] {
        let path = app.path(&format!("approved/{name}.strata"));
        fixture(&path, corrupt_directory);
        if name != "directory" {
            fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .write_all_at(&[0xff], if name == "trunk" { S1 } else { S0 })
                .unwrap();
        }
        let model = app.register("alpha", "strata", path.to_str().unwrap());
        let job = app.json(
            "POST",
            "/api/jobs",
            Some(json!({
                "kind":kind,"host":"alpha","input_ids":[model]
            })),
            201,
        );
        let failed = terminal(&app, &job);
        assert_eq!(failed["state"], "failed", "{failed}");
        assert!(
            failed["error"].as_str().unwrap().contains(error),
            "{failed}"
        );
        assert!(failed["result"].is_null());
    }
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_requires_an_explicit_worker_and_does_not_follow_source_symlinks() {
    let app = app();
    let outside = app.path("outside.strata");
    let link = app.path("approved/link.strata");
    fs::write(&outside, [0; 64]).unwrap();
    std::os::unix::fs::symlink(&outside, &link).unwrap();
    for path in [&outside, &link] {
        let model = app.register("alpha", "strata", path.to_str().unwrap());
        let mut body = json!({"kind":"strata_inspect","input_ids":[model]});
        app.json("POST", "/api/jobs", Some(body.clone()), 400);
        body["host"] = json!("alpha");
        let job = app.json("POST", "/api/jobs", Some(body), 201);
        let failed = terminal(&app, &job);
        assert_eq!(failed["state"], "failed", "{failed}");
        assert!(
            failed["error"]
                .as_str()
                .unwrap()
                .contains("Source input unavailable"),
            "{failed}"
        );
    }
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_rejects_replacement_after_worker_resolution() {
    reject_source_after_resolve(false);
}

#[test]
#[ignore = "requires matching brewery-dispatch, brewery-worker and brewery-engine"]
fn strata_rejects_roots_revoked_after_worker_resolution() {
    reject_source_after_resolve(true);
}

fn reject_source_after_resolve(revoke: bool) {
    let app = app();
    let path = app.path("approved/pinned.strata");
    fixture(&path, false);
    let rpc = |request: Value| {
        let bin = binaries().join("brewery-worker");
        let mut child = Command::new(bin)
            .arg("rpc")
            .env("BREWERY_WORKER_CONFIG", app.path("worker.json"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        serde_json::to_writer(child.stdin.take().unwrap(), &request).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "{output:?}");
        let mut reply = serde_json::from_slice::<Value>(&output.stdout).unwrap();
        assert!(reply.get("ok").is_some(), "{reply}");
        reply["ok"].take()
    };
    let input = json!({"kind":"strata","host":"alpha","path":path});
    let prepared = rpc(json!({"op":"prepare","action":"start","id":"replacement",
        "job":{"kind":"strata_inspect","inputs":[input]}}));
    assert_eq!(prepared["state"], "queued", "{prepared}");
    let resolved = rpc(json!({"op":"resolve","id":"replacement","index":0,"input":input}));
    assert_eq!(resolved["kind"], "strata", "{resolved}");
    let error = if revoke {
        let cfg = app.path("worker.json");
        let mut updated: Value = serde_json::from_slice(&fs::read(&cfg).unwrap()).unwrap();
        updated["source_roots"] = json!([]);
        fs::write(cfg, updated.to_string()).unwrap();
        "Source input unavailable"
    } else {
        fs::rename(&path, app.path("approved/original.strata")).unwrap();
        fixture(&path, false);
        "STRATA source changed"
    };
    rpc(json!({"op":"start","id":"replacement"}));
    let failed = wait_for_timeout(Duration::from_secs(10), || {
        let detail = rpc(json!({"op":"status","id":"replacement"}));
        matches!(detail["state"].as_str(), Some("succeeded" | "failed")).then_some(detail)
    });
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(
        failed["error"].as_str().unwrap().contains(error),
        "{failed}"
    );
}

#[test]
#[ignore = "requires matching worker binaries and loopback OpenSSH"]
fn strata_pinned_publication_policy_denials_are_terminal() {
    let mut app = app_with(|app, cfg| {
        cfg["pinned_publication"] = json!({
            "source":app.path("approved/snapshot"), "receipt":app.path("snapshot-receipt.json"),
            "repo_id":"test/model","revision":"a".repeat(40),"bundle_sha256":"b".repeat(64)
        });
    });
    app.stop();
    let ssh = loopback_transport(&app);
    app.launch_with(&[("BREWERY_DISPATCH", binaries().join("brewery-dispatch"))]);
    let path = app.path("approved/denied.strata");
    fs::write(&path, vec![0; PAGE as usize]).unwrap();
    let model = app.register("alpha", "strata", path.to_str().unwrap());
    let job = app.enqueue(json!({"kind":"strata_inspect","host":"alpha","input_ids":[model]}));
    let failed = app.await_job(&job, |detail| {
        matches!(detail["state"].as_str(), Some("failed" | "succeeded"))
            || detail["progress"] == "Worker unavailable; keeping the compute slot"
    });
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("standard worker"),
        "{failed}"
    );
    let state = app.path(&format!("worker/jobs/{job}/state.json"));
    let durable: Value = serde_json::from_slice(&fs::read(state).unwrap()).unwrap();
    assert_eq!(durable["reply"]["state"], "failed");
    drop(ssh);
}

fn loopback_transport(app: &Fixture) -> LoopbackSsh {
    let reservation = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = reservation.local_addr().unwrap().port();
    for name in ["ssh-host", "ssh-client"] {
        let output = Command::new("ssh-keygen")
            .args(["-q", "-t", "ed25519", "-N", "", "-f"])
            .arg(app.path(name))
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
    }
    let host_key = fs::read_to_string(app.path("ssh-host.pub")).unwrap();
    fs::write(app.path("known_hosts"), format!("alpha {host_key}")).unwrap();
    let user = std::process::Command::new("id")
        .arg("-un")
        .output()
        .unwrap();
    let user = std::str::from_utf8(&user.stdout).unwrap().trim();
    fs::write(app.path("ssh-client.config"), format!(
        "Host alpha\nHostName 127.0.0.1\nPort {port}\nUser {user}\nHostKeyAlias alpha\nIdentityFile {}\nIdentitiesOnly yes\nUserKnownHostsFile {}\nGlobalKnownHostsFile /dev/null\n",
        app.path("ssh-client").display(), app.path("known_hosts").display(),
    )).unwrap();
    fs::write(app.path("ssh-server.config"), format!(
        "ListenAddress 127.0.0.1\nPort {port}\nHostKey {}\nAuthorizedKeysFile {}\n\
        PidFile {}\nStrictModes no\nUsePAM no\nPasswordAuthentication no\nKbdInteractiveAuthentication no\n",
        app.path("ssh-host").display(), app.path("ssh-client.pub").display(), app.path("ssh-server.pid").display(),
    )).unwrap();
    let log = app.path("sshd.log");
    drop(reservation);
    let mut ssh = LoopbackSsh(
        Command::new(hf_tokens::sshd_executable())
            .args(["-D", "-e", "-f"])
            .arg(app.path("ssh-server.config"))
            .stderr(File::create(&log).unwrap())
            .spawn()
            .unwrap(),
    );
    wait_for(|| {
        let log = fs::read_to_string(&log).unwrap();
        assert!(ssh.0.try_wait().unwrap().is_none(), "{log}");
        log.contains("Server listening on").then_some(())
    });
    let worker = app.path("brewery-worker");
    std::os::unix::fs::symlink(binaries().join("brewery-worker"), &worker).unwrap();
    fs::write(
        app.path("dispatch.json"),
        json!({"hosts":{"alpha":{
            "ssh":"alpha","ssh_config":app.path("ssh-client.config"),
            "remote_worker":worker,"remote_config":app.path("worker.json"),
            "capabilities":{"strata_inspect":true,"strata_verify":true}
        }}})
        .to_string(),
    )
    .unwrap();
    ssh
}

struct LoopbackSsh(Child);

impl Drop for LoopbackSsh {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
