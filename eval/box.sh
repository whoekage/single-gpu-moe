#!/usr/bin/env bash
# Runs a command of the stand / gym inside an isolated container: everything the model writes (HumanEval, agent tasks,
# gym, agent prompts of chatgen) executes there, never on the host.
#   eval/box.sh python3 eval/stand.py all --model gg/vq_V2.gguf --name vq-V2-s50
#   eval/box.sh python3 eval/gym.py run --split dev --model X.gguf --name N --slots 8   (llama-server inside, on loopback)
#   BOX_GPU=0 eval/box.sh python3 eval/gym.py selftest     (no GPU, no lock)
#   BOX_LOCK_HELD=1 eval/box.sh ...                         (the caller already holds gpu.busy, e.g. lb/ink_chat.sh traj)
#   BOX_CPUS=0-7,10-31 eval/box.sh ...                      (docker --cpuset-cpus: the container does not follow the CPU set of the calling unit)
#   LB_BIN=$PWD/llama.cpp-vq15/build-cuda/bin eval/box.sh ...   (stand.py takes the binaries of another llama.cpp tree inside the repo)
# Isolation: no network at all (--network none; loopback only), uid 1000 without capabilities, no-new-privileges,
# read-only root fs, the repo / models / CUDA mounted read-only; writable only eval/out, eval/FRONTIER.md,
# eval/LEDGER.jsonl and a tmpfs /tmp. Unless BOX_LOCK_HELD=1, gpu.busy is taken here on the host (owner "box").
# The body is a function called on the last line, so editing this file while it runs cannot break a running copy.
main() {
  set -euo pipefail
  local ROOT IMG=lb-box:1 MODELS="${MODELS:-$HOME/models}" CUDA="${CUDA:-/usr/local/cuda}" GPU="${BOX_GPU:-1}"
  BOX_CPUS="${BOX_CPUS:-}"
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

  if ! docker image inspect "$IMG" >/dev/null 2>&1; then
    docker build -q -t "$IMG" - <<'EOF'
FROM ubuntu:26.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-numpy libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/* && ln -s /usr/bin/python3 /usr/local/bin/python
EOF
  fi

  mkdir -p "$ROOT/eval/out"; touch "$ROOT/eval/LEDGER.jsonl"
  LOCK="$ROOT/gpu.busy"
  local GPUARGS=() gpu_t0="" gpu_logged=0 rc=0
  _log_gpu_box() {
    if [ "$GPU" = 1 ] && [ "${BOX_LOCK_HELD:-0}" != 1 ] && [ -n "$gpu_t0" ] && [ "$gpu_logged" = 0 ]; then
      gpu_logged=1
      python3 "$ROOT/eval/gpu_budget.py" record \
        --cat "${LB_GPU_CAT:-auto}" \
        --subtag "${LB_GPU_SUBTAG:-}" \
        --release "${LB_GPU_RELEASE:-}" \
        --owner "box" \
        --rc "${rc:-0}" \
        --start-ts "$gpu_t0" \
        --end-ts "$(date +%s)" \
        --cmd "$*" >/dev/null 2>&1 || true
    fi
  }
  if [ "$GPU" = 1 ]; then
    if [ "${BOX_LOCK_HELD:-0}" != 1 ]; then
      if command -v nvidia-smi >/dev/null 2>&1; then
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1)
        if [ "${used:-0}" -ge 4000 ]; then echo "GPU busy: ${used} MiB used" >&2; exit 1; fi
      fi
      ( set -o noclobber; echo "box $$" > "$LOCK" ) 2>/dev/null || { echo "GPU busy: $(cat "$LOCK" 2>/dev/null)" >&2; exit 1; }
      gpu_t0="$(date +%s)"
      trap '_log_gpu_box "$@"; [ "$(cat "$LOCK" 2>/dev/null)" = "box $$" ] && rm -f "$LOCK"' EXIT
    fi
    GPUARGS=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
  fi

  [ -n "${BOX_CPUS:-}" ] && GPUARGS+=(--cpuset-cpus "$BOX_CPUS")      # e.g. BOX_CPUS=0-7,10-31 keeps the container off one CPU core
  set +e
  docker run --rm -i --init --name "lb-box-$$" "${GPUARGS[@]}" \
    --network none --user 1000:1000 --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,exec,size=16g --shm-size 2g --pids-limit 4096 --memory 48g \
    -v "$ROOT:$ROOT:ro" -v "$ROOT/eval/out:$ROOT/eval/out:rw" -v "$ROOT/eval/FRONTIER.md:$ROOT/eval/FRONTIER.md:rw" \
    -v "$ROOT/eval/LEDGER.jsonl:$ROOT/eval/LEDGER.jsonl:rw" -v "$MODELS:$MODELS:ro" -v "$CUDA:$CUDA:ro" -v /etc/localtime:/etc/localtime:ro \
    -e HOME=/tmp -e STAND_LOCK_HELD=1 -e LB_BOX=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e INK_GGUF_REF="${INK_GGUF_REF:-$MODELS/Inkling-2-Mini/Inkling-2-Mini-Q4_K_M.gguf}" \
    -e LD_LIBRARY_PATH="$CUDA/targets/x86_64-linux/lib" \
    ${LB_BIN:+-e LB_BIN="$LB_BIN"} \
    ${LB_LC_GRADER:+-e LB_LC_GRADER="$LB_LC_GRADER"} \
    ${LB_RELEASE:+-e LB_RELEASE="$LB_RELEASE"} \
    ${LB_CHAT_KWARGS:+-e LB_CHAT_KWARGS="$LB_CHAT_KWARGS"} ${LB_CTX:+-e LB_CTX="$LB_CTX"} ${LB_SERVER_EXTRA:+-e LB_SERVER_EXTRA="$LB_SERVER_EXTRA"} ${LLAMA_GRAPH_SLOTS:+-e LLAMA_GRAPH_SLOTS="$LLAMA_GRAPH_SLOTS"} \
    -w "$ROOT" "$IMG" "$@"
  rc=$?
  set -e

  if [ "$GPU" = 1 ] && [ "${BOX_LOCK_HELD:-0}" != 1 ] && [ "$(cat "$LOCK" 2>/dev/null || true)" = "box $$" ]; then
    _log_gpu_box "$@"
    rm -f "$LOCK"
    trap - EXIT
  fi

  if [ "${AUDIT_AUTODRAIN:-1}" = 1 ] && [ -s "$ROOT/eval/out/audits/queue.jsonl" ] && [ -f "$ROOT/runs/post_train_audit.sh" ]; then
    mkdir -p "$ROOT/eval/out/audits"
    setsid bash "$ROOT/runs/post_train_audit.sh" --drain --no-llm >>"$ROOT/eval/out/audits/drain.log" 2>&1 </dev/null &
  fi
  return "$rc"
}
main "$@"; exit $?
