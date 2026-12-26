use brewery_worker::{Entry, tree_digest, weight_source::scratch::indexed};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, os::unix::fs::MetadataExt, path::Path};

/// Write an HF tree with one BF16 shard; return its tree SHA-256.
fn tree(dir: &Path, config: Value, tensors: &[(&str, Vec<usize>, Vec<u8>)]) -> String {
    fs::create_dir(dir).unwrap();
    let mut header = serde_json::Map::new();
    let mut index = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, bytes) in tensors {
        let offsets = [payload.len(), payload.len() + bytes.len()];
        header.insert(
            (*name).into(),
            json!({"dtype":"BF16","shape":shape,"data_offsets":offsets}),
        );
        index.insert((*name).into(), json!("model.safetensors"));
        payload.extend_from_slice(bytes);
    }
    let header = Value::Object(header).to_string();
    let shard = [
        (header.len() as u64).to_le_bytes().as_slice(),
        header.as_bytes(),
        &payload,
    ]
    .concat();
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
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        })
        .collect();
    tree_digest(&manifest)
}

fn request(parent: &str, edit: Option<indexed::Edit>, revert: bool) -> indexed::Request {
    indexed::Request {
        parent_sha256: parent.into(),
        producer: revert.then(|| "scratch".into()),
        edit,
        rotation: None,
        revert,
    }
}

// On a file system with reflink support the clone is a separate inode; without
// it the worker must copy, never hard-link, a file outside private scratch.
#[test]
fn an_indexed_scratch_never_links_the_library_files() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("library");
    let pin = tree(&source, json!({}), &[("weight", vec![1], vec![1, 2])]);
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let request = request(&pin, None, false);
    let report = indexed::build(&source, &work, &request, None, 0, || Ok(())).unwrap();
    assert_eq!(report.revision_sha256, pin);
    for name in ["config.json", "model.safetensors"] {
        let original = source.join(name);
        assert_eq!(original.metadata().unwrap().nlink(), 1, "{name}");
        assert_eq!(
            fs::read(work.join(indexed::PRIVATE).join(name)).unwrap(),
            fs::read(original).unwrap()
        );
    }
}

#[test]
fn an_edit_that_changes_no_weight_makes_no_child() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("library");
    // Every writer is zero on output axis 1, the direction of the edit.
    let weight: Vec<u8> = [1.0f32, 2.0, 0.0, 0.0]
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let writers = [
        (
            "model.language_model.layers.0.self_attn.o_proj.weight",
            vec![2, 2],
        ),
        (
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
            vec![2, 2],
        ),
        (
            "model.language_model.layers.0.mlp.experts.down_proj",
            vec![1, 2, 2],
        ),
    ]
    .map(|(name, shape)| (name, shape, weight.clone()));
    let config = json!({"model_type":"qwen4_moe","text_config":{
        "hidden_size":2,"num_hidden_layers":1,"num_experts":1,"layer_types":["full_attention"]}});
    let pin = tree(&source, config, &writers);
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let edit = serde_json::from_value(json!({"direction":[0.0, 1.0],"settings":{
        "first_layer":0,"last_layer":0,"variant":"plain","alpha":1.0,
        "kernel":{"shape":"gaussian","peak":0,"width":1.0,"min_weight":0.0}}}))
    .unwrap();
    let error = indexed::build(
        &source,
        &work,
        &request(&pin, Some(edit), false),
        None,
        0,
        || Ok(()),
    )
    .err()
    .expect("an unchanged child")
    .to_string();
    assert!(error.contains("changed no weight"), "{error}");
}

#[test]
fn an_import_of_a_large_matrix_can_be_reverted() {
    let dir = tempfile::tempdir().unwrap();
    let (rows, cols) = (1024, 17_000); // 33 MiB of BF16, above one tile.
    let stock = dir.path().join("library");
    let export = dir.path().join("export");
    let tensor = |byte| [("weight", vec![rows, cols], vec![byte; rows * cols * 2])];
    let pin = tree(&stock, json!({}), &tensor(0));
    let exported = tree(&export, json!({}), &tensor(1));
    let first = dir.path().join("first");
    let second = dir.path().join("second");
    fs::create_dir(&first).unwrap();
    fs::create_dir(&second).unwrap();
    let imported =
        indexed::import_export(&stock, &pin, &export, &exported, &first, 0, || Ok(())).unwrap();
    let restored = indexed::build(
        &first.join(indexed::PRIVATE),
        &second,
        &request(&imported.revision_sha256, None, true),
        Some((&first, &imported)),
        0,
        || Ok(()),
    )
    .unwrap();
    assert_eq!(restored.revision_sha256, pin);
}
