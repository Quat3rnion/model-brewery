//! Exact 90 degree column rotations of MLP down projections.
//!
//! The reference behaviour and several cases follow the tests of Rogue
//! (tests/test_core.py and tests/test_adaptive.py, Apache-2.0); see NOTICE.
use brewery_worker::{
    Entry, tree_digest,
    weight_source::scratch::{self, indexed, rotation},
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Negative zero, zeros, subnormals, the extremes, infinities and a NaN,
/// then distinct words.
fn pattern(count: usize, seed: u16) -> Vec<u16> {
    const EDGE: [u16; 10] = [
        0x8000, 0x0000, 0x0001, 0x807f, 0x7f7f, 0xff7f, 0x0080, 0x7f80, 0xff80, 0x7fc0,
    ];
    (0..count)
        .map(|n| {
            EDGE.get(n)
                .copied()
                .unwrap_or_else(|| (n as u16).wrapping_mul(211).wrapping_add(seed))
        })
        .collect()
}

/// The signed permutation, written independently of the editor:
/// new[i] = -old[j] and new[j] = old[i] as BF16 words.
fn reference(old: &[u16], cols: usize, pairs: &[(usize, usize)]) -> Vec<u16> {
    let mut new = old.to_vec();
    for row in 0..old.len() / cols {
        for &(i, j) in pairs {
            new[row * cols + i] = old[row * cols + j] ^ 0x8000;
            new[row * cols + j] = old[row * cols + i];
        }
    }
    new
}

fn rotation(pairs: &[[u32; 3]]) -> rotation::Rotation {
    rotation::Rotation {
        list_sha256: rotation::digest(pairs),
        pairs: pairs.to_vec(),
    }
}

#[test]
fn a_rotation_list_keeps_order_and_orientation_and_has_one_digest() {
    let pairs = vec![[3, 7, 2], [0, 1, 5]];
    let canonical = concat!(
        r#"{"schema":"brewery.rotation-list.v1","edits":"#,
        r#"[["r",3,[7,2],90],["r",0,[1,5],90]]}"#
    );
    for file in [
        canonical.to_owned(),
        // Rogue edits.json and rogue_edits.json: a bare list with float angles.
        "[[\"r\", 3, [7, 2], 90.0], [\"r\", 0, [1, 5], 90.0]]\n".into(),
    ] {
        assert_eq!(rotation::parse(file.as_bytes()).unwrap(), pairs, "{file}");
    }
    assert_eq!(rotation::digest(&pairs), sha(canonical.as_bytes()));
    assert_ne!(
        rotation::digest(&pairs),
        rotation::digest(&[[3, 2, 7], [0, 1, 5]])
    );
}

#[test]
fn a_rotation_list_refuses_what_it_cannot_apply() {
    for (file, reason) in [
        (r#"[["n",0,1,-1.0]]"#, "only kind \"r\""),
        (r#"[["r",0,[1,2],45.0]]"#, "only the angle 90"),
        (r#"[["r",0,[1,2],180]]"#, "only the angle 90"),
        (r#"[["r",0,[1,2],90],["r",0,[2,3],90]]"#, "column 2 twice"),
        (r#"[["r",0,[4,4],90]]"#, "column 4 twice"),
        (r#"[["r",0,[1,2.5],90]]"#, "integer"),
        (r#"[["r",0,[1,-2],90]]"#, "integer"),
        (r#"[["r",-1,[1,2],90]]"#, "integer"),
        (r#"[["r",4096,[1,2],90]]"#, "layer"),
        (r#"[["r",0,[1,2147483648],90]]"#, "column"),
        (r#"[["r",0,[1],90]]"#, "two columns"),
        (r#"[["r",0,[1,2]]]"#, "rotation list"),
        ("[]", "1 to 200000"),
        (r#"{"edits":[["r",0,[1,2],90]]}"#, "rotation list"),
        (
            r#"{"schema":"brewery.rotation-list.v2","edits":[["r",0,[1,2],90]]}"#,
            "schema",
        ),
        (
            r#"{"schema":"brewery.rotation-list.v1","edits":[["r",0,[1,2],90]],"x":1}"#,
            "rotation list",
        ),
    ] {
        let error = rotation::parse(file.as_bytes())
            .expect_err(file)
            .to_string();
        assert!(error.contains(reason), "{file}: {error}");
    }
    let many = |count: u32| {
        let edits: Vec<_> = (0..count)
            .map(|n| format!("[\"r\",{},[0,1],90]", n % 4096))
            .collect();
        format!("[{}]", edits.join(","))
    };
    // The same column in another layer is not an overlap.
    assert_eq!(rotation::parse(many(2).as_bytes()).unwrap().len(), 2);
    let pairs: Vec<_> = (0..200_001u32)
        .map(|n| [n % 4096, 2 * n, 2 * n + 1])
        .collect();
    assert!(rotation::check(&pairs).is_err());
    assert!(rotation::check(&pairs[..200_000]).is_ok());
    let mut wrong = rotation(&[[0, 1, 2]]);
    wrong.pairs[0] = [0, 2, 1];
    assert!(wrong.verify().unwrap_err().to_string().contains("SHA-256"));
}

/// A single-file SafeTensors checkpoint.
fn checkpoint(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
    let mut header = Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let offsets = [payload.len(), payload.len() + bytes.len()];
        header.insert(
            (*name).into(),
            json!({"dtype":dtype,"shape":shape,"data_offsets":offsets}),
        );
        payload.extend_from_slice(bytes);
    }
    let header = serde_json::to_vec(&header).unwrap();
    [
        (header.len() as u64).to_le_bytes().as_slice(),
        &header,
        &payload,
    ]
    .concat()
}

fn dense(layer: usize) -> String {
    format!("model.layers.{layer}.mlp.down_proj.weight")
}

#[test]
fn a_dense_rotation_is_a_signed_permutation_and_reverts_exactly() {
    const HIDDEN: usize = 5;
    const COLS: usize = 8;
    let first = pattern(HIDDEN * COLS, 3);
    let second = pattern(HIDDEN * COLS, 900);
    let other = pattern(HIDDEN * COLS, 17);
    let tensor = |name: &str, values: &[u16]| (name.to_owned(), words(values));
    let names = [dense(0), dense(1), dense(2)];
    let tensors: Vec<_> = [
        tensor(&names[0], &first),
        tensor(&names[1], &second),
        tensor(&names[2], &other),
    ]
    .into();
    let original = checkpoint(
        &tensors
            .iter()
            .map(|(name, bytes)| (name.as_str(), "BF16", vec![HIDDEN, COLS], bytes.clone()))
            .collect::<Vec<_>>(),
    );
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let path = root.join("source.safetensors");
    fs::write(&path, &original).unwrap();
    let pairs = [[1, 6, 0], [0, 0, 7], [0, 2, 3]];
    let out = root.join("child");
    fs::create_dir(&out).unwrap();
    let result = scratch::build_rotated(&path, &sha(&original), &out, &rotation(&pairs)).unwrap();
    let child = fs::read(out.join(scratch::MODEL)).unwrap();
    assert_eq!(sha(&child), result.sha256);
    let expected = checkpoint(&[
        (
            &names[0],
            "BF16",
            vec![HIDDEN, COLS],
            words(&reference(&first, COLS, &[(0, 7), (2, 3)])),
        ),
        (
            &names[1],
            "BF16",
            vec![HIDDEN, COLS],
            words(&reference(&second, COLS, &[(6, 0)])),
        ),
        (&names[2], "BF16", vec![HIDDEN, COLS], words(&other)),
    ]);
    // Every untouched byte, header included, is equal.
    assert_eq!(child, expected);
    assert_eq!(
        result
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>(),
        [&names[0], &names[1]]
    );
    let restored = root.join("restored.safetensors");
    scratch::revert(
        &out.join(scratch::MODEL),
        &out.join(scratch::DELTA),
        &restored,
    )
    .unwrap();
    assert_eq!(sha(&fs::read(restored).unwrap()), sha(&original));
    assert_eq!(fs::read(path).unwrap(), original);
}

#[test]
fn a_dense_rotation_refuses_unsupported_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let weight = words(&pattern(8, 1));
    let name = dense(0);
    let attempt = |label: &str, bytes: &[u8], pin: Option<&str>, pairs: &[[u32; 3]]| {
        let path = root.join(format!("{label}.safetensors"));
        fs::write(&path, bytes).unwrap();
        let out = root.join(label);
        fs::create_dir(&out).unwrap();
        let pin = pin.map_or_else(|| sha(bytes), str::to_owned);
        scratch::build_rotated(&path, &pin, &out, &rotation(pairs))
            .err()
            .expect(label)
            .to_string()
    };
    let good = checkpoint(&[(&name, "BF16", vec![2, 4], weight.clone())]);
    let refused = [
        (attempt("column", &good, None, &[[0, 0, 4]]), "out of range"),
        (attempt("layer", &good, None, &[[1, 0, 1]]), "missing"),
        (
            attempt("parent", &good, Some(&"0".repeat(64)), &[[0, 0, 1]]),
            "parent SHA-256",
        ),
        (
            attempt(
                "dtype",
                &checkpoint(&[(&name, "F16", vec![2, 4], weight.clone())]),
                None,
                &[[0, 0, 1]],
            ),
            "BF16",
        ),
        (
            attempt(
                "bias",
                &checkpoint(&[
                    (&name, "BF16", vec![2, 4], weight.clone()),
                    (
                        "model.layers.0.mlp.down_proj.bias",
                        "BF16",
                        vec![2],
                        vec![0; 4],
                    ),
                ]),
                None,
                &[[0, 0, 1]],
            ),
            "biased",
        ),
        (
            attempt(
                "shape",
                &checkpoint(&[(&name, "BF16", vec![8], weight.clone())]),
                None,
                &[[0, 0, 1]],
            ),
            "matrix",
        ),
    ];
    for (error, reason) in refused {
        assert!(error.contains(reason), "{reason}: {error}");
    }
}

// ---- Indexed Qwen4 MoE ----

const HIDDEN: usize = 3;
const EXPERTS: usize = 2;
const WIDTH: usize = 4;
const SHARED: usize = 6;

type Tensor = (String, &'static str, Vec<usize>, Vec<u8>);
type Tensors = Vec<Tensor>;

/// Write an HF tree with one shard; return its tree SHA-256.
fn tree(dir: &Path, config: &Value, tensors: &Tensors) -> String {
    fs::create_dir(dir).unwrap();
    let shard = checkpoint(
        &tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                (name.as_str(), *dtype, shape.clone(), bytes.clone())
            })
            .collect::<Vec<_>>(),
    );
    let index: Map<_, _> = tensors
        .iter()
        .map(|(name, ..)| (name.clone(), json!("model.safetensors")))
        .collect();
    let files = [
        ("config.json", config.to_string().into_bytes()),
        ("model.safetensors", shard),
        (
            "model.safetensors.index.json",
            json!({ "weight_map": index }).to_string().into_bytes(),
        ),
    ];
    let manifest: Vec<_> = files
        .iter()
        .map(|(path, bytes)| {
            fs::write(dir.join(path), bytes).unwrap();
            Entry {
                path: (*path).into(),
                bytes: bytes.len() as u64,
                sha256: sha(bytes),
            }
        })
        .collect();
    tree_digest(&manifest)
}

fn config() -> Value {
    json!({"model_type":"qwen4_moe","text_config":{
        "hidden_size":HIDDEN,"num_hidden_layers":2,"num_experts":EXPERTS,
        "layer_types":["full_attention","full_attention"]}})
}

fn mlp(layer: usize, name: &str) -> String {
    format!("model.language_model.layers.{layer}.mlp.{name}")
}

fn moe(routed: &[Vec<u16>; 2], shared: &[Vec<u16>; 2]) -> Tensors {
    (0..2)
        .flat_map(|layer| {
            [
                (
                    mlp(layer, "experts.down_proj"),
                    "BF16",
                    vec![EXPERTS, HIDDEN, WIDTH],
                    words(&routed[layer]),
                ),
                (
                    mlp(layer, "shared_expert.down_proj.weight"),
                    "BF16",
                    vec![HIDDEN, SHARED],
                    words(&shared[layer]),
                ),
            ]
        })
        .collect()
}

fn weights() -> ([Vec<u16>; 2], [Vec<u16>; 2]) {
    let routed = [3, 500].map(|seed| pattern(EXPERTS * HIDDEN * WIDTH, seed));
    let shared = [70, 900].map(|seed| pattern(HIDDEN * SHARED, seed));
    (routed, shared)
}

fn request(parent: &str, pairs: &[[u32; 3]]) -> indexed::Request {
    indexed::Request {
        parent_sha256: parent.into(),
        producer: None,
        edit: None,
        rotation: Some(rotation(pairs)),
        revert: false,
    }
}

#[test]
fn an_indexed_rotation_edits_each_expert_and_the_shared_expert_and_reverts() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("library");
    let (routed, shared) = weights();
    let pin = tree(&source, &config(), &moe(&routed, &shared));
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let base = (EXPERTS * WIDTH) as u32;
    // Expert 0 and expert 1 of layer 1, and the shared expert across the width
    // of one expert.
    let pairs = [
        [1, 3, 0],
        [1, WIDTH as u32 + 1, WIDTH as u32 + 2],
        [1, base + 5, base],
    ];
    let edit = request(&pin, &pairs);
    let report = indexed::build(&source, &work, &edit, None, 0, || Ok(())).unwrap();
    report.verify(&edit).unwrap();

    let size = HIDDEN * WIDTH;
    let mut fused = routed[1].clone();
    fused[..size].copy_from_slice(&reference(&routed[1][..size], WIDTH, &[(3, 0)]));
    fused[size..].copy_from_slice(&reference(&routed[1][size..], WIDTH, &[(1, 2)]));
    let expected = dir.path().join("expected");
    let want = tree(
        &expected,
        &config(),
        &moe(
            &[routed[0].clone(), fused],
            &[shared[0].clone(), reference(&shared[1], SHARED, &[(5, 0)])],
        ),
    );
    let child = work.join(indexed::PRIVATE);
    assert_eq!(
        fs::read(child.join("model.safetensors")).unwrap(),
        fs::read(expected.join("model.safetensors")).unwrap()
    );
    assert_eq!(report.revision_sha256, want);
    assert_eq!(
        report
            .tensors
            .iter()
            .map(|t| t.name.clone())
            .collect::<Vec<_>>(),
        [
            mlp(1, "experts.down_proj"),
            mlp(1, "shared_expert.down_proj.weight")
        ]
    );

    let restored = dir.path().join("restored");
    fs::create_dir(&restored).unwrap();
    let revert = indexed::Request {
        parent_sha256: report.revision_sha256.clone(),
        producer: Some("scratch".into()),
        edit: None,
        rotation: None,
        revert: true,
    };
    let back = indexed::build(
        &child,
        &restored,
        &revert,
        Some((&work, &report)),
        0,
        || Ok(()),
    )
    .unwrap();
    assert_eq!(back.revision_sha256, pin);
}

#[test]
fn an_indexed_rotation_refuses_unsupported_inputs_and_stops_on_cancel() {
    let dir = tempfile::tempdir().unwrap();
    let (routed, shared) = weights();
    let good = moe(&routed, &shared);
    let base = (EXPERTS * WIDTH) as u32;
    let mut count = 0;
    let mut attempt = |config: &Value, tensors: &Tensors, pairs: &[[u32; 3]]| {
        count += 1;
        let source = dir.path().join(format!("source-{count}"));
        let pin = tree(&source, config, tensors);
        let work = dir.path().join(format!("work-{count}"));
        fs::create_dir(&work).unwrap();
        indexed::build(&source, &work, &request(&pin, pairs), None, 0, || Ok(()))
            .err()
            .expect("a refusal")
            .to_string()
    };
    let changed = |index: usize, change: &dyn Fn(&mut Tensor)| {
        let mut tensors = good.clone();
        change(&mut tensors[index]);
        tensors
    };
    let mut biased = good.clone();
    biased.push((
        mlp(0, "experts.down_proj.bias"),
        "BF16",
        vec![EXPERTS, HIDDEN],
        vec![0; EXPERTS * HIDDEN * 2],
    ));
    let mut dense_model = config();
    dense_model["model_type"] = json!("qwen2");
    for (error, reason) in [
        (attempt(&config(), &good, &[[0, 3, 4]]), "two experts"),
        (
            attempt(&config(), &good, &[[0, base - 1, base]]),
            "two experts",
        ),
        (
            attempt(&config(), &good, &[[0, base, base + SHARED as u32]]),
            "out of range",
        ),
        (attempt(&config(), &good, &[[2, 0, 1]]), "layer"),
        (
            attempt(&config(), &changed(0, &|t| t.1 = "F16"), &[[0, 0, 1]]),
            "BF16",
        ),
        (
            attempt(
                &config(),
                &changed(1, &|t| t.0 = "model.other.weight".into()),
                &[[0, base, base + 1]],
            ),
            "missing",
        ),
        (attempt(&config(), &biased, &[[0, 0, 1]]), "biased"),
        (attempt(&dense_model, &good, &[[0, 0, 1]]), "Qwen4"),
    ] {
        assert!(error.contains(reason), "{reason}: {error}");
    }

    let source = dir.path().join("cancel");
    let pin = tree(&source, &config(), &good);
    let work = dir.path().join("cancel-work");
    fs::create_dir(&work).unwrap();
    let mut checks = 0;
    let error = indexed::build(
        &source,
        &work,
        &request(&pin, &[[0, 0, 1]]),
        None,
        0,
        || {
            checks += 1;
            anyhow::ensure!(checks < 3, "cancel requested");
            Ok(())
        },
    )
    .err()
    .expect("a cancelled job")
    .to_string();
    assert!(error.contains("cancel requested"), "{error}");

    let mut wrong = request(&pin, &[[0, 0, 1]]);
    wrong.rotation.as_mut().unwrap().list_sha256 = "0".repeat(64);
    assert!(wrong.plan().is_err());
    wrong = request(&pin, &[[0, 0, 1]]);
    wrong.revert = true;
    wrong.producer = Some("scratch".into());
    assert!(wrong.plan().is_err());
}

/// Compare with Rogue's own apply on torch. Set `ROGUE_SRC` to the `src`
/// directory of a Rogue checkout and `BREWERY_TORCH_PYTHON` to a Python with
/// torch, then run with `--ignored`.
#[test]
#[ignore = "needs torch and a Rogue checkout"]
fn rogue_apply_gives_the_same_words() {
    let source = std::env::var("ROGUE_SRC").expect("ROGUE_SRC");
    let python = std::env::var("BREWERY_TORCH_PYTHON").expect("BREWERY_TORCH_PYTHON");
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    const ROWS: usize = 64;
    const COLS: usize = 32;
    // Finite normal values of one scale. Rogue rotates in float32, where the
    // cosine of 90 degrees is not exactly zero.
    let values: Vec<u16> = (0..ROWS * COLS)
        .map(|n| {
            let sign = if n % 3 == 0 { 0x8000 } else { 0 };
            sign | (0x3f00 + (n as u16).wrapping_mul(37) % 0x100)
        })
        .collect();
    let pairs: [[u32; 3]; 3] = [[0, 0, 5], [0, 31, 2], [0, 9, 10]];
    let original = checkpoint(&[(&dense(0), "BF16", vec![ROWS, COLS], words(&values))]);
    let path = root.join("source.safetensors");
    fs::write(&path, &original).unwrap();
    fs::write(root.join("words"), words(&values)).unwrap();
    scratch::build_rotated(&path, &sha(&original), &root, &rotation(&pairs)).unwrap();
    let script = r#"
import sys, torch
sys.path.insert(0, sys.argv[1])
from rogue import ops
raw = bytearray(open(sys.argv[2], "rb").read())
w = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(64, 32).clone()
for i, j in ((0, 5), (31, 2), (9, 10)):
    ops.apply_column_edit_(w, ["r", 0, [i, j], 90.0])
sys.stdout.buffer.write(w.view(torch.uint16).numpy().tobytes())
"#;
    let run = std::process::Command::new(python)
        .args(["-B", "-c", script, &source])
        .arg(root.join("words"))
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let child = fs::read(root.join(scratch::MODEL)).unwrap();
    assert_eq!(&child[child.len() - run.stdout.len()..], run.stdout);
    assert_eq!(run.stdout.len(), ROWS * COLS * 2);
}
