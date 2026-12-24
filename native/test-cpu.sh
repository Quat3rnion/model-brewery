#!/usr/bin/env bash
# Build and run every native CPU check that this checkout can run. Needs a C++17
# compiler, make, pkg-config and json-c. Builds go to a private TMPDIR
# directory. A check that needs an external source tree or library says SKIP.
# The STRATA checks in native/strata are Python and are not run here.
set -euo pipefail
cd -- "$(dirname -- "$0")"

work=$(mktemp -d "${TMPDIR:-/tmp}/brewery-native.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work"
cxx=${CXX:-c++}
flags=(-std=c++17 -O2 -Wall -Wextra)

run() { printf '== %s\n' "$1"; }
skip() { printf 'SKIP %s: %s\n' "$1" "$2"; }

run exl3
make -s -C exl3 BUILD="$work/exl3" test-cpu

run hgn
make -s -C hgn BUILD="$work/hgn" cpu
"$work/hgn/probe-cpu" cpu

run trellis-ref/glq
"$cxx" "${flags[@]}" -Werror trellis-ref/glq.cpp trellis-ref/test_glq.cpp -o "$work/glq"
"$work/glq" trellis-ref/glq_vectors.bin

run trellis-ref/qtip
"$cxx" "${flags[@]}" trellis-ref/qtip.cpp trellis-ref/qtip_test.cpp -o "$work/qtip"
"$work/qtip"

if [[ -n ${GYRO_UPSTREAM:-} ]]; then
    run gyro
    make -s -C gyro BUILD="$work/gyro" UPSTREAM="$GYRO_UPSTREAM" test-cpu
else
    skip gyro "set GYRO_UPSTREAM to the pinned Agention archive root"
fi

if [[ -n ${IK_GGML_INCLUDE:-} && -n ${IK_GGML_LIB:-} ]]; then
    run ik-kt
    OUT="$work/ik-kt" GGML_INCLUDE="$IK_GGML_INCLUDE" GGML_LIB="$IK_GGML_LIB" bash ik-kt/build.sh cpu
    "$work/ik-kt/cpu"
else
    skip ik-kt "set IK_GGML_INCLUDE and IK_GGML_LIB to the pinned ik_llama.cpp ggml"
fi

if [[ -n ${TERNARY_GGML_INCLUDE:-} && -n ${TERNARY_GGML_LIB:-} ]]; then
    run gguf-ternary
    OUT="$work/ternary" GGML_INCLUDE="$TERNARY_GGML_INCLUDE" GGML_LIB="$TERNARY_GGML_LIB" \
        bash gguf-ternary/build.sh cpu
    "$work/ternary/cpu"
else
    skip gguf-ternary "set TERNARY_GGML_INCLUDE and TERNARY_GGML_LIB to the pinned static ggml"
fi

skip gguf "gguf/build.sh needs a pinned ggml build and its catalog revision"
echo "native CPU checks passed"
