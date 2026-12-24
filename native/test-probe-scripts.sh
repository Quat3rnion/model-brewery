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
