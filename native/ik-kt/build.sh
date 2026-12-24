#!/usr/bin/env bash
# Build the IQ*_KT CPU check against the pinned ik_llama.cpp ggml. Only the CPU
# check has a script; the GPU build of kt_gpu.cu and test_gpu.cu is manual.
set -euo pipefail
cd -- "$(dirname -- "$0")"
: "${OUT:?set scratch output directory}" "${GGML_INCLUDE:?}" "${GGML_LIB:?pinned static archive directory}"
[[ ${1:-} == cpu ]] || { echo 'usage: bash build.sh cpu' >&2; exit 2; }
mkdir -p "$OUT"
"${CXX:-c++}" -std=c++17 -O2 -I"$GGML_INCLUDE" test_kt.cpp kt_matvec.cpp \
    -Wl,--start-group "$GGML_LIB"/libggml{,-base,-cpu}.a -Wl,--end-group \
    -lgomp -ldl -pthread -o "$OUT/cpu"
