#!/usr/bin/env bash
# Exercise the probe drivers without a compiler, a GPU or a ggml installation.
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT

expect() {
    local code=$1 message=$2 status=0 output
    shift 2
    output=$("$@" 2>&1) || status=$?
    if [[ $status != "$code" || $output != *"$message"* ]]; then
        printf 'FAIL: %s: expected %s (%s), got %s: %s\n' \
            "$*" "$code" "$message" "$status" "$output" >&2
        exit 1
    fi
}

cp trellis-ref/glq_test.sh "$root/"
cat > "$root/turn" <<'EOF'
#!/usr/bin/env bash
echo "test launch: $*"
exit 42
EOF
chmod +x "$root/turn"
export BUILD_GATE=true GPU_TURN="$root/turn"
for target in gfx1151 sm_120; do
    expect 3 'BUILT ONLY (not run)' env RUN_GPU=0 bash "$root/glq_test.sh" "$target"
    expect 42 "test_glq_$target" env RUN_GPU=1 bash "$root/glq_test.sh" "$target"
done

probe=$root/native/gguf
catalog=$root/crates/controller/src/gguf_catalog.json
mkdir -p "$probe" "$(dirname "$catalog")"
cp gguf/{build,run}.sh "$probe/"
cp ../crates/controller/src/gguf_catalog.json "$catalog"
pin=$(jq -er .encoder_revision "$catalog")
touch "$root"/libggml{,-base,-cpu}.a
cat > "$root/cxx" <<'EOF'
#!/usr/bin/env bash
set -eu
while [[ $1 != -o ]]; do shift; done
printf '#!/bin/sh\necho %s\n' "$PIN" > "$2"
chmod +x "$2"
EOF
chmod +x "$root/cxx"
export CXX=$root/cxx PIN=$pin
expect 0 '' "$probe/build.sh" stock cpu "$root" "$root" "$pin"
for backend in cuda hip; do
    out=$probe/.build/stock-$backend
    touch "$out" "$out.revision"
    expect 2 "static ggml" "$probe/build.sh" stock "$backend" "$root" "$root" "$pin"
    [[ ! -e $out && ! -e $out.revision ]]
done

jq '.tensor_types[0].encoder_family = "rocmfpx"' ../crates/controller/src/gguf_catalog.json > "$catalog"
expect 1 'stock: expected 27 tensor types, got 26' "$probe/run.sh" stock cpu
jq '.tensor_types[].rocmfpx_supported = false' ../crates/controller/src/gguf_catalog.json > "$catalog"
expect 1 'rocmfpx: expected 31 tensor types, got 0' "$probe/run.sh" rocmfpx cpu
jq 'del(.tensor_types[-1])' ../crates/controller/src/gguf_catalog.json > "$catalog"
expect 1 'invalid GGUF catalog' "$probe/run.sh" rocmfpx cpu
