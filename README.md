# single-gpu-moe

[![CI](https://github.com/whoekage/single-gpu-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/whoekage/single-gpu-moe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Custom 2.5–3.75 bpw vector-quantization (`VQ4_8`, `VQ4_10`, `VQ4_12`, `VQ4_15`) CUDA kernels for `llama.cpp`, speculative-decoding graph-slot caching (`LLAMA_GRAPH_SLOTS=1`), formal Lean 4 verification of bit-packing and shared KV-bank bounds, native PyTorch LoRA + online RL training scripts, a C++ MoE/Engram activation tracer, and an isolated Docker evaluation harness — built to run 26B–35B MoE coding agents (`Inkling-2-Mini` — 26B looped MoE with 24 physical blocks / 48 passes / 128 experts — and `Qwen4-35B-A3B`) at 95K–131K context on a single 24 GiB RTX 4090.

Read the full technical write-up: **[https://whoekage.github.io](https://whoekage.github.io)** · Strictly stock-weight HF releases (`Inkling-2-Mini-VQ4-GGUF`, `Qwen4-35B-A3B-VQ4-GGUF`): **[https://huggingface.co/whoekage](https://huggingface.co/whoekage)**

## Architecture Overview

1. **Cognition-First VQ4 MoE Compression (`patches/`, `lb/`):** Keep attention, SSM/GatedDeltaNet, routers, embeddings, and draft layers at high precision (`Q8_0`/`Q6_K`), while compressing routed MoE experts to 2.50–3.75 bpw (`VQ4_10`/`VQ4_12`/`VQ4_15`) with custom `MMVQ` and `MMQ` CUDA kernels and per-row `F32` scales.
2. **Speculative-Decoding Graph-Slot Caching (`patches/0001-llama-graph-slots.patch`):** Standalone 74-LOC patch for `llama.cpp` (`LLAMA_GRAPH_SLOTS=1`) that caches CUDA graphs per verification batch size, removing ~3.5 ms/step graph-rebuild latency under confidence-gated speculative decoding.
3. **Formal Verification (`proofs/`):** Lean 4 + Mathlib proofs (93 theorems/lemmas, zero `sorry`) verifying `VQ4_15` bit-packing injectivity/round-trip bounds and shared KV-bank read-map algebra.
4. **Native LoRA, On-Policy RL & Activation Diagnostics (`lb/`, `viz/`):** PyTorch forward/backward over packed GGUF weights, attention+gate & MoE-expert LoRA with offline `Q8_0` merging, multi-step GRPO/DAPO RL, thinking-stop hazard diagnostics, and a zero-overhead C++ `cb_eval` tracer.
5. **Isolated Sandboxed Evaluation (`eval/`):** Network-isolated Docker execution wrapper (`eval/box.sh` with `--network none`), frozen benchmark integrity hashing (`eval/meter_guard.py`), standard benchmark runner (`eval/global_bench.py`), and execution-verified 1-turn self-repair (`eval/self_repair.py`).

## Repository Map

> **Note:** The `lb/` directory name is a historical package prefix kept for import stability across Python scripts and `llama.cpp` companion tools.

| Path | Purpose |
|---|---|
| `patches/0001-llama-graph-slots.patch` | Standalone 74-LOC `LLAMA_GRAPH_SLOTS=1` patch for `llama.cpp` (`e58e01624`) |
| `patches/0002-vq4-cuda-kernels-and-tools.patch` | Full `VQ4_8/10/12/15` + `VQ8_12` CPU/CUDA (`MMVQ` + `MMQ`) stack, `gguf-py` codecs, and verification tools |
| `proofs/Proofs/VQ15.lean` | Lean 4 proofs for `VQ4_15` 15-bit index packing and decoding (9 theorems) |
| `proofs/Proofs/KVBank.lean` | Lean 4 proofs for shared KV-bank error bounds across loop passes (13 theorems) |
| `proofs/Proofs/KVRead.lean` | Lean 4 proofs for shared KV-bank read-map refitting (71 theorems) |
| `viz/llama_trace.cpp` | C++ `cb_eval` tracer for MoE router entropy, active experts, SwiGLU/ReLU² sparsity, and Engram gates |
| `viz/build_tracer.sh` | Portable build script for `viz/llama_trace.cpp` against a built `llama.cpp` CUDA tree |
| `lb/ink_model.py` | Differentiable PyTorch implementation of `Inkling-2-Mini` (26B looped MoE: 24 physical blocks, blocks 6–17 looped ×3 = 48 passes, 128 experts/block) with packed GGUF/VQ codecs |
| `lb/lb_export.py` | GGUF exporter, VQ codebook table generator (`ggml-vq-tables.h`, `vq_tables.npz`), and quantization utilities |
| `lb/vq_qwen4.py` | Cognition-First VQ4 MoE compressor (+ optional 2D LoRA GGUF merger) for Qwen4-35B-A3B |
| `lb/ink_alloc.py` | Per-layer MoE bit-allocation solver under a fixed VRAM budget |
| `lb/ink_diag.py` | Forward-pass KL error propagation and layer/KV diagnostics |
| `lb/hyp_h1_stop.py` | Thinking-span stop-hazard analysis, Cox hazard ratio estimator, and `output.weight` row scaling |
| `lb/hyp_h3_codebook.py` | Codebook geometry and rate-distortion measurements at fixed bitrate |
| `lb/ink_lora.py` | Native PyTorch Attention+Gate & MoE LoRA hooks with fast `*.lora.gguf` export |
| `lb/merge_lora.py` | Exact offline merge of dense LoRA adapters into GGUF tensors (0% inference overhead) |
| `lb/rl_train.py` | Multi-step online GRPO/DAPO and Cold-SFT trainer over packed weights + LoRA |
| `lb/kv_refit.py` | Shared K/V bank read-map refitting for looped transformer passes |
| `lb/vram_probe.py` | Long-context (26K–95K) VRAM and decode throughput probe for `llama-server` |
| `eval/box.sh` | Network-isolated (`--network none`), read-only Docker sandbox for executing model-generated code |
| `eval/global_bench.py` | Unified benchmark runner (`HumanEval+`, `AIME`, `GPQA`, `LiveCodeBench`) |
| `eval/self_repair.py` | Execution-verified 1-turn self-repair evaluator for coding benchmarks |
| `eval/meter_guard.py` | Frozen evaluation release SHA-256 manifest builder and integrity checker |

## Quickstart

### 1. Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export INK_GGUF_REF=/path/to/Inkling-2-Mini-Q4_K_M.gguf
```

### 2. Reproducing the `llama.cpp` Build

Both patches apply cleanly to upstream `ggml-org/llama.cpp` at commit `e58e01624`:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout e58e01624

# Option A: Standalone graph-slot caching patch only (74 LOC)
git apply /path/to/single-gpu-moe/patches/0001-llama-graph-slots.patch

# Option B: Full VQ4 CUDA kernels + graph slots + verification tools
git apply /path/to/single-gpu-moe/patches/0002-vq4-cuda-kernels-and-tools.patch

cmake -B build-cuda -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build-cuda -j
```

### 3. Building the C++ Activation Tracer

```bash
LLAMA_DIR=/path/to/llama.cpp ./viz/build_tracer.sh
```

### 4. Checking Formal Proofs (Lean 4)

```bash
cd proofs
lake build
```

### 5. Running Sandboxed Code Evaluation

```bash
MODELS=/path/to/models INK_GGUF_REF=/path/to/model.gguf \
  ./eval/box.sh python3 eval/global_bench.py --help
```

## License

Code in `lb/`, `eval/`, `proofs/`, and `viz/` is released under the [MIT License](LICENSE). Patches to `llama.cpp` follow `llama.cpp`'s MIT License.
