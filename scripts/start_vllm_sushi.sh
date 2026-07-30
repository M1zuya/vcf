#!/usr/bin/env bash
set -euo pipefail

PORT="${LLM_PORT:-18081}"
GPU="${LLM_GPU:-1}"
SERVED_NAME="${LLM_MODEL:-qwen2.5-7b-instruct}"
HF_CACHE="${HF_HOME:-/home/houkunchi/project/new_vcf/models/hf_cache}"
# Use the verified local snapshot by default.  This keeps restarts independent
# of HuggingFace network availability; LLM_MODEL_PATH remains an override.
MODEL="${LLM_MODEL_PATH:-$HF_CACHE/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}"
LOG="${LLM_LOG:-/tmp/sushi_vllm_qwen25_7b_${PORT}.log}"
PY="/home/houkunchi/miniconda3/envs/llmserve/bin/python"

mkdir -p "$HF_CACHE"

if ss -ltn | grep -q ":${PORT} "; then
  echo "Port ${PORT} is already in use."
  exit 1
fi

PATH="/home/houkunchi/miniconda3/envs/llmserve/bin:$PATH" \
VLLM_USE_FLASHINFER_SAMPLER=0 \
HF_HOME="$HF_CACHE" \
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" \
CUDA_VISIBLE_DEVICES="$GPU" \
nohup "$PY" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --max-model-len "${LLM_MAX_MODEL_LEN:-8192}" \
  --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.78}" \
  --max-num-seqs "${LLM_MAX_NUM_SEQS:-1}" \
  --enable-prefix-caching \
  > "$LOG" 2>&1 &

echo $! > "/tmp/sushi_vllm_${PORT}.pid"
echo "Started vLLM pid=$(cat /tmp/sushi_vllm_${PORT}.pid), port=${PORT}, gpu=${GPU}, log=${LOG}"

for i in $(seq 1 240); do
  if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "READY http://127.0.0.1:${PORT}/v1"
    exit 0
  fi
  if ! kill -0 "$(cat /tmp/sushi_vllm_${PORT}.pid)" 2>/dev/null; then
    echo "vLLM exited during startup; tailing log:"
    tail -80 "$LOG" || true
    exit 1
  fi
  sleep 1
done

echo "Timed out waiting for vLLM; tailing log:"
tail -80 "$LOG" || true
exit 1
