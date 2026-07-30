#!/usr/bin/env bash
# Dedicated real-time avatar launcher: Qwen3 MoE in direct-answer mode.
set -euo pipefail

PORT="${LLM_PORT:-18082}"
GPU="${LLM_GPU:-2,3}"
MODEL="${LLM_MODEL_PATH:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}"
SERVED_NAME="${LLM_MODEL:-qwen3-30b-a3b-instruct-2507-fp8}"
LLM_DISABLE_THINKING="${LLM_DISABLE_THINKING:-0}"
HF_CACHE="${HF_HOME:-/home/houkunchi/project/new_vcf/models/hf_cache}"
LOG="${LLM_LOG:-/home/houkunchi/project/new_vcf/logs/vllm-qwen3-30b-a3b-${PORT}.log}"
PY="${LLM_PYTHON:-/home/houkunchi/miniconda3/envs/llmserve/bin/python}"

if ss -ltn | grep -q ":${PORT} "; then
  echo "Port ${PORT} is already in use."
  exit 1
fi

mkdir -p "$HF_CACHE" "$(dirname "$LOG")"
PATH="$(dirname "$PY"):$PATH" \
VLLM_USE_FLASHINFER_SAMPLER=0 \
HF_HOME="$HF_CACHE" \
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
HF_HUB_DISABLE_XET=1 \
LLM_DISABLE_THINKING="$LLM_DISABLE_THINKING" \
CUDA_VISIBLE_DEVICES="$GPU" \
nohup "$PY" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size 2 \
  --max-model-len "${LLM_MAX_MODEL_LEN:-8192}" \
  --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.86}" \
  --max-num-seqs "${LLM_MAX_NUM_SEQS:-1}" \
  --enable-prefix-caching \
  > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "/tmp/vllm_qwen3_30b_a3b_${PORT}.pid"

for _ in $(seq 1 240); do
  if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
    break
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    tail -80 "$LOG" || true
    exit 1
  fi
  sleep 1
done

if ! curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
  echo "Timed out waiting for vLLM; tailing log:"
  tail -80 "$LOG" || true
  exit 1
fi

# Compile/warm the direct-answer route now; never burden the first user turn.
"$PY" - "$PORT" "$SERVED_NAME" <<'PY'
import sys
import requests

port, model = sys.argv[1:]
payload = {
    "model": model,
    "stream": False,
    "temperature": 0.42,
    "top_p": 0.88,
    "max_tokens": 24,
    "messages": [
        {"role": "system", "content": "你是中文数字角色。自然、简洁回答。"},
        {"role": "user", "content": "请用一句话打招呼。"},
    ],
}
if __import__("os").environ.get("LLM_DISABLE_THINKING", "0") == "1":
    payload["chat_template_kwargs"] = {"enable_thinking": False}
evidence = "资料片段：苏轼重视真实、通达与民生；回答应以自然口语表达，并在资料不足时坦诚说明。"
for rag_context in ("", (evidence * 32)[:1200]):
    request_payload = dict(payload)
    request_payload["messages"] = list(payload["messages"])
    if rag_context:
        request_payload["messages"].insert(1, {"role": "system", "content": rag_context})
    for _ in range(3):
        response = requests.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json=request_payload,
            timeout=60,
        )
        response.raise_for_status()
PY

echo "READY http://127.0.0.1:${PORT}/v1 (warm, non-thinking)"
