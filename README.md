# single-gpu-moe

Custom 2.5–3.75 bpw vector-quantization (`VQ4_8`, `VQ4_10`, `VQ4_12`, `VQ4_15`) CUDA kernels for `llama.cpp`, speculative-decoding graph-slot caching (`LLAMA_GRAPH_SLOTS=1`), formal Lean 4 verification of bit-packing and shared KV-bank bounds, native PyTorch LoRA + online RL tools, and a C++ MoE/Engram activation tracer — built to run 26B–35B MoE reasoning agents at 95K–131K context on a single 24 GiB RTX 4090.

Read the full write-up: **[https://whoekage.github.io](https://whoekage.github.io)**

## Contents

- `patches/0001-llama-graph-slots.patch` — Standalone 74-LOC patch caching CUDA graphs per draft verification batch size (`LLAMA_GRAPH_SLOTS=1`), eliminating ~3.5 ms/step rebuild overhead during confidence-gated speculative decoding.
- `patches/0002-vq4-cuda-kernels-and-tools.patch` — Full `VQ4_8/10/12/15` + `VQ8_12` CPU/CUDA (`MMVQ` + `MMQ`) implementation for `llama.cpp` plus differential verifiers and logit tools.
- `proofs/` — Lean 4 + Mathlib formal proofs (`VQ15.lean`, `KVBank.lean`, `KVRead.lean` — 93 theorems/lemmas).
- `viz/llama_trace.cpp` — Zero-overhead C++ `cb_eval` tracer for MoE router entropy, active experts, SwiGLU/ReLU² sparsity, and Engram gates.
- `lb/` — Bit-allocation analysis, LoRA adapters & offline `Q8_0` merging, on-policy RL training, shared KV-bank refitting, and 95K VRAM/throughput probing scripts.
- `eval/` — Reproducible benchmark runners (`HumanEval+`, `AIME`, `GPQA`, `LiveCodeBench`, execution-verified 1-turn `self_repair.py`) and integrity checks.

## Reproducing the `llama.cpp` build

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout e58e01624
git apply /path/to/patches/0002-vq4-cuda-kernels-and-tools.patch
cmake -B build-cuda -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build-cuda -j
```

## Formal Verification (Lean 4)

```bash
cd proofs
lake build
```

## License

Code in `lb/`, `eval/`, `proofs/`, `viz/` is released under the MIT License (unless noted otherwise). Patches to `llama.cpp` follow `llama.cpp`'s MIT License.
