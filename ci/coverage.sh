#!/usr/bin/env bash
# Measure Rust line coverage and web line and branch coverage, then compare
# them with coverage-policy.json.
#
# Most integration tests stop the controller with SIGKILL. A process that ends
# this way writes a profile only in the continuous mode (%c), which needs
# -runtime-counter-relocation.
set -euo pipefail
cd "$(dirname "$0")/.."

llvm_cov=$(ci/tool.sh cargo-llvm-cov)
PATH=$(dirname "$llvm_cov"):$PATH
rustup component add llvm-tools-preview

# The instrumented build does not share files with the normal build.
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PWD/target}/coverage-build
export RUSTFLAGS="${RUSTFLAGS:-} -Cllvm-args=-runtime-counter-relocation"
eval "$(cargo llvm-cov show-env --export-prefix)"
export LLVM_PROFILE_FILE="$CARGO_TARGET_DIR/brewery-%p-%16m%c.profraw"

out=$PWD/target/coverage
rm -rf "$out"
mkdir -p "$out"
cargo llvm-cov clean --workspace
cargo test --workspace --locked
cargo llvm-cov report --json --summary-only --output-path "$out/rust.json"
cargo llvm-cov report --cobertura --output-path "$out/rust-cobertura.xml"
(cd web && npm test -- --coverage)

python3 ci/coverage.py --policy coverage-policy.json \
  --rust "$out/rust.json" --web "$out/web/coverage-summary.json"
