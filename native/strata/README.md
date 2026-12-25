# Qwen4 Balanced STRATA v1.2 writer

Derived, text-only Balanced writer for the native Qwen4-35B-A3B STRATA v1.2
layout. It is the pinned conversion target behind the `strata` conversion
format (`options.tier: "balanced"`) and the `strata_inspect`/`strata_verify`
structural jobs.

**Not release-qualified. Do not use this writer for full generation or
release.** Its only target is the pinned CUDA/HIP `strata-q4-lite` non-draft
text path with the verified same-source external PLE. Section 2 contains zero
placeholders, not the stock pre-knowing data. Native full-model inference has
not run. No SC117 data, stock text weight bytes, private calibration, or Hy4
encoder is used.

## Provenance

`writer.py` and `direct_hash.py` are the project's own work, under Apache-2.0.
`writer.py` is vendored from the production Balanced writer that wrote the
published pack: `qwen4-balanced-requal-t7bdc3384/writer.py`,
SHA-256 `618d4973a0e5497bfe82fd4205af0430df52f5290a3bd2dfbd43cfafc78771f6`.
It is the direct-I/O hardened requalification writer of the same prototype
lineage developed in `qwen4-balanced-writer`. The vendored copy is
not that file. These parts differ:

- the added read-only subcommands `plan` and `check`;
- `write`: the opt-in source manifest (`read_source_manifest`, `Safetensors`,
  `verify_ple`, `provenance`), the output probe (`probe_output`), the
  publication record message and the SIGTERM handler;
- `prepare`: a geometry parameter for the miniature test and the section 0
  size check.

The vendored hashes are:

- `writer.py`: `f154a280fc9ba16f82879999146ca006ef48716575639ac01ea155aa89717c08`
- `direct_hash.py`: `a34a4055adf6ba7677c7e4ca68148e67e073ba71f24a03dc914fc74d09d0dcaa`

The engine holds the same two files from its build and refuses a configured
writer that differs.

`direct_hash.py` (next to `writer.py` and inside `evidence/native-ple/`) is
the production file, SHA-256
`a34a4055adf6ba7677c7e4ca68148e67e073ba71f24a03dc914fc74d09d0dcaa`.
`evidence/native-ple/ple_direct.py`, SHA-256
`e3b8eab58e9f5bf1e12644761718dfa1387cb230f7113691dbc3d8e6f37c7536`, was
changed with the manifest mode (the `--spec-fd` option) and pinned again, so it
is not the production verifier.
`evidence/native-ple/ple.py` and `native-spec.json` are the unchanged
`t_69a880f1` snapshot. `layout/` holds the exact pinned Balanced metadata
ranges from `strata-engine/Qwen4-35B-A3B-Strata` at
`e41f3637798568c4e0f7844bf14c217bbbe0f69e`. `qwen4_strata_reader.py` is the
independent public reader used as the test oracle.

The production receipt for the published Balanced pack is
`qwen4-balanced-requal-t7bdc3384/PRODUCTION.md`:
`Qwen4-35B-A3B-Balanced-derived.strata`, 22,636,199,936 bytes, SHA-256
`b88db27a6cf32561d47610f9dd87ac88ef3ff6aac804eafaaeb92d85cd09a9ab`. The
`plan` subcommand predicts that size from the pinned layout. `write` refuses a
manifest that does not fill section 0 of the template, so the size is exact.

## Inputs and output

The writer only uses local files. It does not fetch data.

- Source: `Quat3rnion/Qwen4-35B-A3B-BF16-abliterated` at
  `ef7fef290f00f6ee7677fd324508a32acf41d4d1`, from `Qwen/Qwen4-35B-A3B` at
  `c06f0c19d9411aba77f8d5948f69ae825c7161cb`. All 33 files
  `model-00001-of-00033.safetensors` through `model-00033-of-00033.safetensors`
  (113,646,722,552 bytes total), `model.safetensors.index.json`, `config.json`
  and `edit-record.json`. The writer validates exact SHA-256 pins for all
  these files.
- Layout: `Balanced.header`, `Balanced.s0` and `Balanced.s3` from `layout/`.
  `evidence/official.Balanced.s5` holds the 49,152-byte ranged S5.
- Companion: the same-source native PLE GGUF, its schema 1 `mode: "native"`
  receipt, and the exact 32,050,688,320-byte donor
  `Qwen4-35B-A3B-abliterated-IQ4_NL.gguf`, SHA-256
  `dcc16c47c0638ae491c94611bcfe5253fd2012f3ce3a38cb6ef4299e2dd6fbb8`.
  Stock Hub companions, engineering and fixture receipts are not accepted.
  The receipt must carry the `publication` record (device, inode, bytes,
  mtime) of the companion as published; the writer re-checks it against the
  held file and rejects any replacement. Btrfs can give a subvolume another
  device number after a reboot; publish the receipt again in that case. Companion and receipt use the
  canonical production names `Qwen4-35B-A3B-owned-PLE-Q4.gguf` and
  `ple-receipt.json`.
- Host: little-endian Linux with procfs. The PLE trio, all 33 shards and the
  output are read with guarded direct I/O. Each of these files must belong to
  the user that runs the writer, on a file system with `O_DIRECT` and FIEMAP,
  with no compressed, encrypted, inline, delayed-allocation or unwritten
  extents. `write` probes the output directory with one page before any work. The production
  route pinned Python 3.14.10, NumPy 2.5.5 and `zstandard` 0.25.0 for byte
  reproducibility. Allow at least 22.64 GB free on the output filesystem. No
  GPU is needed.

## Commands

```sh
cd native/strata
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1

# Tier plan from the pinned layout; no source or PLE reads.
python3 writer.py plan --layout-dir layout

# Verify every input (PLE trio, 33 BF16 shards and metadata, layout) without
# writing. Used by the conversion inspect stage.
python3 writer.py check --source-dir DIR --layout-dir layout \
  --ple COMPANION.gguf --ple-receipt RECEIPT.json --ple-donor DONOR.gguf

# Write the pack and print the writer receipt with per-section SHA-256.
python3 writer.py write OUTPUT.strata --source-dir DIR --layout-dir layout \
  --ple COMPANION.gguf --ple-receipt RECEIPT.json --ple-donor DONOR.gguf \
  --accept-native-nondraft-only > writer-receipt.json

# Tiny non-model engineering example.
python3 writer.py fixture OUT.strata > receipt.json
```

## Opt-in per-source manifests

By default the writer verifies the one pinned source (`SOURCE@REV` plus
`edit-record.json`). `--source-manifest MANIFEST.json` (on `check` and
`write`) replaces that binding for one compatible edited Qwen4-35B-A3B
source that has no edit record. The manifest is strict JSON, schema
version 1, with exactly these keys:

```json
{
  "schema_version": 1,
  "source": {"repo": "...", "revision": "<40 hex>", "tree_sha256": "<64 hex>"},
  "files": {
    "model.safetensors.index.json": {"size": 0, "sha256": "<64 hex>"},
    "config.json": {"size": 0, "sha256": "<64 hex>"},
    "model-00001-of-00033.safetensors": {"size": 0, "sha256": "<64 hex>"}
  },
  "ple": {
    "source": {"repo": "...", "revision": "<40 hex>", "tree_sha256": "<64 hex>"},
    "donor": {"repo": "...", "revision": "...", "path": "...", "sha256": "<64 hex>",
              "size_bytes": 0, "shape": [128, 0], "data_start": 0, "tensor_offset": 0},
    "coverage": {"alignment_rows": 0, "emitted_rows": 0, "padding_rows": 0,
                 "shard_count": 0, "shard_rows": 0, "source_rows": 0},
    "hash_arrays": {"layer_multipliers": [], "head_offsets": [], "head_vocab_sizes": []},
    "witnesses": {"<row>": "<64 hex>"},
    "evidence": {}
  }
}
```

Replace the placeholders and zero sizes with actual values. Include all 33
shard entries. The writer verifies every listed file against its size and SHA-256 pin,
needs no `edit-record.json`, and keeps all other checks (33 shards, index
consistency, BF16 shapes, strict layout and config comparison) unchanged.
`ple` is genuine per-source PLE evidence: a native-spec-shaped record whose
`source` must equal the manifest `source`. The writer verifies the companion,
donor and receipt against that record with the pinned verifier (the per-source
spec is passed to the isolated verifier on a descriptor), so the PLE data is
bound to this actual source, never to the fixed pinned donor. Reusing an
unrelated pinned PLE record for a different source is rejected. Any mismatch
exits 1 before the pack is written. The receipt records
`source_manifest: {sha256, source}` and reports the manifest's `source`
with `shards: 33`; `metadata_pins_verified` then lists only the index and
config. The packed provenance carries `source_manifest_sha256` and claims
no MTP support. Without the flag the legacy checkpoint pins still apply.

### Integration contract for the engine

- The worker sets `BREWERY_STRATA_SOURCE_MANIFEST` in `engine_env`. The
  engine checks the tree digest against the registered source before launch. The
  engine passes `--source-manifest` only when the operator opted in.
- A manifest binds one source directory; it never relaxes layout pins and
  never claims MTP or draft support.
- `check`/`write` receipts keep their existing shape. In manifest mode
  `source.repo/revision/tree_sha256` come from the manifest and a
  `source_manifest.sha256` field identifies the exact manifest bytes;
  the engine's existing receipt validation (hex forms, `shards == 33`)
  still applies.
- Compatibility is the operator's attestation: the edited source must keep
  the pinned architecture, and the inline `ple` record must describe the
  per-source donor/companion evidence for that source. The writer verifies
  the pins, original I64 hash arrays, the record binding and the PLE data against that record, not
  embedding equality against the BF16 weights.

The writer computes and reads back all six section hashes, computes the
whole-file SHA-256, checks input identity again, and links the completed file
into place without replacing an existing file. Use the receipt's SHA-256 as
`options.expected_sha256` for structural verification of the registered pack.
Structural checks prove bytes and layout only; they do not verify inference,
source provenance beyond the pins, or Section 2 semantics.

## Checks

```sh
cd native/strata
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
python3 -m unittest -v test_writer
BREWERY_ENGINE=/abs/path/to/brewery-engine python3 -B -m unittest -v test_brewery
```

`test_brewery.py` feeds writer-planned metadata to the engine's structural
verifier as a 22.64 GB logical sparse file (under 1 MB allocated), checks the
section and whole-file hashes against the file it built, and rejects a tampered
manifest. `unittest` reports it as skipped unless `BREWERY_ENGINE` names a
`brewery-engine`.

## Boundary with Brewery

The engine runs this writer as the pinned converter for `format: "strata"`
conversions and reports the writer receipt and the independently recomputed
per-section SHA-256 values. The worker supplies the writer, Python, layout and
PLE paths from its `strata_writer` configuration. The writer itself is the
only component that reads model bytes; the controller never touches them.
