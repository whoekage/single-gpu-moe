#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA="${LLAMA_DIR:-$ROOT/llama.cpp}"
BUILD="${LLAMA_BUILD:-$LLAMA/build-cuda}"
mkdir -p "$ROOT/viz/bin"

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
CUDA_LIB="$CUDA_HOME/targets/x86_64-linux/lib"
[[ -d "$CUDA_LIB" ]] || CUDA_LIB="/usr/local/cuda/targets/x86_64-linux/lib"

"${CXX:-c++}" -O3 -DNDEBUG -std=c++17 \
    -I"$LLAMA/include" \
    -I"$LLAMA/ggml/include" \
    -I"$LLAMA/common" \
    -I"$LLAMA/vendor" \
    "$ROOT/viz/llama_trace.cpp" \
    -o "$ROOT/viz/bin/llama-trace" \
    -Wl,-rpath,"$CUDA_LIB" \
    "$BUILD/common/libllama-common.a" \
    "$BUILD/vendor/cpp-httplib/libcpp-httplib.a" \
    "$BUILD/common/libllama-common-base.a" \
    "$BUILD/vendor/hash/libvendor-hash.a" \
    "$BUILD/src/libllama.a" \
    "$BUILD/ggml/src/libggml.a" \
    "$BUILD/ggml/src/libggml-cpu.a" \
    "$BUILD/ggml/src/ggml-cuda/libggml-cuda.a" \
    "$BUILD/ggml/src/libggml-base.a" \
    -lgomp -lpthread -lm \
    "$CUDA_LIB/libcudart.so" \
    "$CUDA_LIB/libcublas.so" \
    "$CUDA_LIB/libculibos.a" \
    "$CUDA_LIB/libcublasLt.so" \
    "$CUDA_LIB/stubs/libcuda.so" \
    -ldl -lrt

ls -lh "$ROOT/viz/bin/llama-trace"
