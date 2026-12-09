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

`writer.py` is vendored from the production Balanced writer that wrote the
published pack: `Frame:/arboretum/qwen4-balanced-requal-t7bdc3384/writer.py`,
SHA-256 `618d4973a0e5497bfe82fd4205af0430df52f5290a3bd2dfbd43cfafc78771f6`.
It is the direct-I/O hardened requalification writer of the same prototype
lineage developed at `/arboretum/qwen4-balanced-writer`. The vendored copy
adds two read-only subcommands for the conversion workflow, `plan` and
`check`; `fixture` and `write` are unchanged. `direct_hash.py` (next to
`writer.py` and inside `evidence/native-ple/`) and
`evidence/native-ple/ple_direct.py` are the production verification stack at
their pinned hashes `a34a4055adf6ba7677c7e4ca68148e67e073ba71f24a03dc914fc74d09d0dcaa`
and `866228bfdedd53cab0d8cdd34d230a9609535f176ced68b7e9a75fa5fda31357`;
`evidence/native-ple/ple.py` and `native-spec.json` are the unchanged
`t_69a880f1` snapshot. `layout/` holds the exact pinned Balanced metadata
ranges from `strata-engine/Qwen4-35B-A3B-Strata` at
`e41f3637798568c4e0f7844bf14c217bbbe0f69e`. `qwen4_strata_reader.py` is the
independent public reader used as the test oracle.

The production receipt for the published Balanced pack is
`Frame:/arboretum/qwen4-balanced-requal-t7bdc3384/PRODUCTION.md`:
`Qwen4-35B-A3B-Balanced-derived.strata`, 22,636,199,936 bytes, SHA-256
`b88db27a6cf32561d47610f9dd87ac88ef3ff6aac804eafaaeb92d85cd09a9ab`. The
`plan` subcommand predicts exactly that size from the pinned layout.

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
  held file and rejects any replacement. Companion and receipt use the
  canonical production names `Qwen4-35B-A3B-owned-PLE-Q4.gguf` and
  `ple-receipt.json`.
- Host: little-endian Linux with procfs and O_DIRECT-capable storage for the
  PLE trio; the verifier reads it with guarded direct I/O. The production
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
BREWERY_ENGINE=/abs/path/to/brewery-engine python3 -B test_brewery.py
```

`test_brewery.py` feeds writer-planned metadata to the engine's structural
verifier as a 22.64 GB logical sparse file (under 1 MB allocated), checks all
section and whole-file hashes against a pinned digest, and rejects a tampered
manifest. It skips unless `BREWERY_ENGINE` names a `brewery-engine` built from
a branch that contains the STRATA structural reader.

## Boundary with Brewery

The engine runs this writer as the pinned converter for `format: "strata"`
conversions and reports the writer receipt and the independently recomputed
per-section SHA-256 values. The worker supplies the writer, Python, layout and
PLE paths from its `strata_writer` configuration. The writer itself is the
only component that reads model bytes; the controller never touches them.