# single-gpu-moe

[![CI](https://github.com/whoekage/single-gpu-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/whoekage/single-gpu-moe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Run 26B–35B MoE coding agents at **95K–131K context** on a single 24 GiB RTX 4090: `Inkling-2-Mini` (26B looped MoE: 24 physical blocks / 48 passes / 128 experts) in **10.42 GB** (`111.0 tok/s @ 95K`, `+7.9 GiB` free) and `Qwen4-35B-A3B` in **14.35 GB** (`195–206 tok/s @ 131K`, `+7.0 GiB` free).

**Write-up:** [whoekage.github.io](https://whoekage.github.io) · **Stock HF Releases** (`Inkling-2-Mini-VQ4-GGUF`, `Qwen4-35B-A3B-VQ4-GGUF`): [huggingface.co/whoekage](https://huggingface.co/whoekage)

## Quickstart

### 1. Build Patched `llama.cpp` (base commit `e58e01624`)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout e58e01624

# Option A: Standalone graph-slot cache only (74 LOC)
git apply /path/to/single-gpu-moe/patches/0001-llama-graph-slots.patch

# Option B: Full VQ4 CUDA kernels + graph slots + verification tools
git apply /path/to/single-gpu-moe/patches/0002-vq4-cuda-kernels-and-tools.patch

cmake -B build-cuda -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build-cuda -j
```

### 2. Set Up Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export INK_GGUF_REF=/path/to/Inkling-2-Mini-Q4_K_M.gguf
```

### 3. Build the C++ Activation Tracer

```bash
LLAMA_DIR=/path/to/llama.cpp ./viz/build_tracer.sh
```

### 4. Verify Lean 4 Proofs (93 theorems, 0 `sorry`)

```bash
cd proofs
lake build
```

### 5. Run Sandboxed Evaluation

```bash
MODELS=/path/to/models INK_GGUF_REF=/path/to/model.gguf \
  ./eval/box.sh python3 eval/global_bench.py --help
```

## Five Core Components

1. **VQ4 MoE Kernels (`patches/`, `lb/`):** 2.50–3.75 bpw `VQ4_8/10/12/15` + `VQ8_12` CPU/CUDA (`MMVQ` + `MMQ`) with per-row `F32` scales; attention, SSM/GatedDeltaNet, routers, embeddings, and draft layers stay in `Q8_0`/`Q6_K`.
2. **Graph-Slot Caching (`patches/0001-llama-graph-slots.patch`):** 74-LOC `LLAMA_GRAPH_SLOTS=1` patch caching CUDA graphs per verification batch size; cuts ~3.5 ms/step rebuild overhead under confidence-gated speculative decoding.
3. **Formal Proofs (`proofs/`):** 93 Lean 4 + Mathlib theorems/lemmas (0 `sorry`) proving `VQ4_15` bit-packing round-trip/rounding bounds and shared KV-bank read-map algebra.
4. **Native LoRA, RL & X-Ray (`lb/`, `viz/`):** PyTorch forward/backward over packed GGUF weights, offline `Q8_0` LoRA merge (0% speed penalty), multi-step GRPO/DAPO RL, stop-hazard diagnostics, and zero-overhead C++ `cb_eval` tracing.
5. **Isolated Eval (`eval/`):** `--network none` Docker sandbox (`eval/box.sh`), SHA-256 release guard (`eval/meter_guard.py`), benchmark runner (`eval/global_bench.py`), and 1-turn self-repair (`eval/self_repair.py`).

## Repository Map

> `lb/` is kept as a historical package prefix for import stability across Python scripts and `llama.cpp` tools.

| Path | Purpose |
|---|---|
| `patches/0001-llama-graph-slots.patch` | 74-LOC `LLAMA_GRAPH_SLOTS=1` patch for `llama.cpp` (`e58e01624`) |
| `patches/0002-vq4-cuda-kernels-and-tools.patch` | `VQ4_8/10/12/15` + `VQ8_12` CPU/CUDA (`MMVQ` + `MMQ`), `gguf-py` codecs, verification tools |
| `proofs/Proofs/VQ15.lean` | `VQ4_15` 15-bit index packing and decoding proofs (9 theorems) |
| `proofs/Proofs/KVBank.lean` | Shared KV-bank error bounds across loop passes (13 theorems) |
| `proofs/Proofs/KVRead.lean` | Shared KV-bank read-map refitting proofs (71 theorems) |
| `viz/llama_trace.cpp` | C++ `cb_eval` tracer for MoE router entropy, active experts, SwiGLU/ReLU² sparsity, Engram gates |
| `viz/build_tracer.sh` | Portable build script for `viz/llama_trace.cpp` against a CUDA `llama.cpp` tree |
| `lb/ink_model.py` | Differentiable PyTorch `Inkling-2-Mini` (24 physical blocks, blocks 6–17 looped ×3 = 48 passes, 128 experts/block) with packed GGUF/VQ codecs |
| `lb/lb_export.py` | GGUF exporter, VQ codebook table generator (`ggml-vq-tables.h`, `vq_tables.npz`), quantization utilities |
| `lb/vq_qwen4.py` | Cognition-First VQ4 MoE compressor (+ optional 2D LoRA GGUF merger) for `Qwen4-35B-A3B` |
| `lb/ink_alloc.py` | Per-layer MoE bit-allocation solver under a fixed VRAM budget |
| `lb/ink_diag.py` | Forward-pass KL error propagation and layer/KV diagnostics |
| `lb/hyp_h1_stop.py` | Thinking-span stop-hazard analysis, Cox hazard ratio estimator, `output.weight` row scaling |
| `lb/hyp_h3_codebook.py` | Codebook geometry and rate-distortion measurements at fixed bitrate |
| `lb/ink_lora.py` | Native PyTorch Attention+Gate & MoE LoRA hooks with `*.lora.gguf` export |
| `lb/merge_lora.py` | Offline merge of dense LoRA adapters into GGUF tensors (0% inference overhead) |
| `lb/rl_train.py` | Multi-step online GRPO/DAPO and Cold-SFT trainer over packed weights + LoRA |
| `lb/kv_refit.py` | Shared K/V bank read-map refitting for looped transformer passes |
| `lb/vram_probe.py` | Long-context (26K–95K) VRAM and decode throughput probe for `llama-server` |
| `eval/box.sh` | `--network none`, read-only Docker sandbox for executing model-generated code |
| `eval/global_bench.py` | Unified benchmark runner (`HumanEval+`, `AIME`, `GPQA`, `LiveCodeBench`) |
| `eval/self_repair.py` | Execution-verified 1-turn self-repair evaluator for coding benchmarks |
| `eval/meter_guard.py` | Frozen evaluation release SHA-256 manifest builder and integrity checker |

## License

`lb/`, `eval/`, `proofs/`, and `viz/`: [MIT License](LICENSE). `llama.cpp` patches follow `llama.cpp`'s MIT License.
