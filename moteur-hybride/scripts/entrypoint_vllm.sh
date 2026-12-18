#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${ANYLIFE_TRONC_MODELE:-Qwen/Qwen3.5-9B}"
PORT="${PORT:-8090}"
USE_FP8="${ANYLIFE_FP8:-1}"

LORA_ARGS=()
if [ -n "${ANYLIFE_ALORA_PEFT_URL:-}" ]; then
  mkdir -p /tmp/alora_peft
  curl -fsSL "$ANYLIFE_ALORA_PEFT_URL" -o /tmp/alora_peft.tar.gz
  tar -xzf /tmp/alora_peft.tar.gz -C /tmp/alora_peft
  LORA_ARGS=(--enable-lora --max-loras 2 --max-lora-rank 32 --lora-modules ecriture=/tmp/alora_peft)
fi

QUANT_ARGS=(--dtype bfloat16)
if [ "$USE_FP8" = "1" ]; then
  QUANT_ARGS=(--quantization fp8 --kv-cache-dtype fp8)
fi

exec vllm serve "$MODEL_ID" \
  --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 1 \
  "${QUANT_ARGS[@]}" \
  --language-model-only \
  --enable-prefix-caching \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.88 \
  "${LORA_ARGS[@]}"
