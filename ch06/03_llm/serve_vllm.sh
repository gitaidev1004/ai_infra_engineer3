#!/usr/bin/env bash
# vLLM OpenAI 호환 서버를 띄우는 스크립트
set -euo pipefail
MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen2.5-1.5B-Instruct}"
SERVED_NAME="${SERVED_NAME:-Qwen2.5-1.5B-Instruct}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.85}"       # GPU 메모리를 몇 할까지 쓸지
MAX_LEN="${MAX_LEN:-4096}"         # 한 요청이 다룰 최대 토큰 수
if [ ! -d "$MODEL_PATH" ]; then
  echo "모델 폴더가 없다: $MODEL_PATH" >&2
  echo "먼저 python download_model.py 를 실행한다." >&2
  exit 1
fi
echo "모델 $MODEL_PATH / 포트 $PORT / GPU 사용률 $GPU_UTIL"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --host 0.0.0.0 --port "$PORT" \
  --dtype float16 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs 16 \
  --disable-log-requests
