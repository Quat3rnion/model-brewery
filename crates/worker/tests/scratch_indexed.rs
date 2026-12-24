use brewery_worker::{Entry, tree_digest, weight_source::scratch::indexed};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, os::unix::fs::MetadataExt, path::Path};

/// A two-file HF tree in sorted member order, and its tree SHA-256.
fn snapshot(dir: &Path) -> String {
    fs::create_dir(dir).unwrap();
    let header =
        json!({"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}).to_string();
    let shard = [
        (header.len() as u64).to_le_bytes().as_slice(),
        header.as_bytes(),
        &1.0f32.to_le_bytes(),
    ]
    .concat();
    let index = json!({"weight_map":{"weight":"model.safetensors"}}).to_string();
    let files = [
        ("config.json", b"{}".to_vec()),
        ("model.safetensors", shard),
        ("model.safetensors.index.json", index.into_bytes()),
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

// On a file system with reflink support the clone is a separate inode; without
// it the worker must copy, never hard-link, a file outside private scratch.
#[test]
fn an_indexed_scratch_never_links_the_library_files() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("library");
    let pin = snapshot(&source);
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let request = indexed::Request {
        parent_sha256: pin.clone(),
        producer: None,
        edit: None,
        revert: false,
    };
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
