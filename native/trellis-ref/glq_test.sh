#!/usr/bin/env bash
# GPU targets exit 3 after compilation unless RUN_GPU=1 requests a test.
# Regenerate the fixture with: python3 -B glq_oracle.py PINNED_SOURCE glq_vectors.bin
set -euo pipefail
cd "$(dirname "$0")"

target=${1:-cpu}
case "$target" in
    cpu|sm_120|sm_89|gfx1036|gfx1151) ;;
    *)
        echo "usage: bash glq_test.sh [cpu|sm_120|sm_89|gfx1036|gfx1151]" >&2
        exit 2
        ;;
esac
sdk=${ROCM_PATH:-/opt/rocm}
gate=${BUILD_GATE:-build-gate.sh}
turn=${GPU_TURN:-gpu-turn.sh}
holder=${TRELLIS_HOLDER:-trellis-ref-glq}
vectors=${GLQ_VECTORS:-glq_vectors.bin}
mkdir -p .glq-build
export TMPDIR="$PWD/.glq-build"
export BUILD_GATE_NAME="$holder" BUILD_MAX_HOLD=90

output=".glq-build/test_glq_$target"
prefix=()
case "$target" in
    cpu)
        "$gate" build "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror \
            glq.cpp test_glq.cpp -o "$output"
        "$output" "$vectors"
        exit 0
        ;;
    sm_120|sm_89)
        "$gate" build "${NVCC:-nvcc}" -std=c++17 -O2 -arch="$target" \
            -DGLQ_TEST_GPU -x cu glq.cpp glq_gpu.cu test_glq.cpp -o "$output"
        ;;
    gfx1036|gfx1151)
        "$gate" build "${CLANGXX:-clang++}" --offload-arch="$target" --rocm-path="$sdk" \
            --hip-device-lib-path="$sdk/amdgcn/bitcode" -std=c++17 -O2 -Werror \
            -DGLQ_TEST_GPU -x hip glq.cpp glq_gpu.cu test_glq.cpp \
            -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" \
            -Wl,-rpath-link,"$sdk/lib${HIP_RUNTIME_DEPS:+:$HIP_RUNTIME_DEPS}" -lamdhip64 -o "$output"
        prefix=(env LD_LIBRARY_PATH="$sdk/lib${HIP_RUNTIME_DEPS:+:$HIP_RUNTIME_DEPS}")
        ;;
esac
if [[ ${RUN_GPU:-0} != 1 ]]; then
    echo "$target: BUILT ONLY (not run). Set RUN_GPU=1 to run the test." >&2
    exit 3
fi
"$turn" "$holder" 45 "${prefix[@]}" "$output" "$vectors"
