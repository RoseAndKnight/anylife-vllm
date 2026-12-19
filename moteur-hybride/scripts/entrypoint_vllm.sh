#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${ANYLIFE_TRONC_MODELE:-Qwen/Qwen3.5-9B}"
SERVED_NAME="${ANYLIFE_SERVED_MODEL_NAME:-}"
PORT="${PORT:-8090}"
USE_FP8="${ANYLIFE_FP8:-1}"

LORA_ARGS=()
if [ -n "${ANYLIFE_MERGED_MODEL_MANIFEST_URL:-}" ]; then
  # Modèle BF16 déjà fusionné (Qwen3.5-9B + LoRA ecriture) : zéro conflit d'échelles BF16/FP8 dans vLLM
  MERGED_DIR="/tmp/merged_model"
  if [ -d "/workspace" ] && [ -w "/workspace" ]; then
    MERGED_DIR="/workspace/models/qwen35-9b-ecriture-bf16"
  fi
  mkdir -p "$MERGED_DIR"
  python3 - "$ANYLIFE_MERGED_MODEL_MANIFEST_URL" "$MERGED_DIR" << 'PY'
import json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

manifest_url, dst = sys.argv[1], sys.argv[2]
req = urllib.request.Request(manifest_url, headers={"User-Agent": "anylife-vllm/1.0"})
manifest = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
items = list(manifest.items())
t0 = time.monotonic()

def dl(pair):
    name, url = pair
    out = os.path.join(dst, name)
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return
    tmp = out + ".part"
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "20", "-o", tmp, url],
        check=True,
    )
    os.replace(tmp, out)
    print(f"Downloaded {name} ({os.path.getsize(out) / 1e6:.1f} MB)", flush=True)

with ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(dl, items))
print(f"Merged model ready in {dst} ({len(items)} files in {time.monotonic() - t0:.1f}s)", flush=True)
PY
  MODEL_ID="$MERGED_DIR"
  SERVED_NAME="${SERVED_NAME:-ecriture}"
elif [ -n "${ANYLIFE_ALORA_PEFT_URL:-}" ]; then
  mkdir -p /tmp/alora_peft
  curl -fsSL "$ANYLIFE_ALORA_PEFT_URL" -o /tmp/alora_peft.tar.gz
  tar -xzf /tmp/alora_peft.tar.gz -C /tmp/alora_peft
  LORA_ARGS=(--enable-lora --max-loras 2 --max-lora-rank 32 --lora-modules ecriture=/tmp/alora_peft)
fi

SERVED_ARGS=()
if [ -n "$SERVED_NAME" ]; then
  SERVED_ARGS=(--served-model-name "$SERVED_NAME")
fi

QUANT_ARGS=(--dtype bfloat16)
if [ "$USE_FP8" = "1" ]; then
  QUANT_ARGS=(--quantization fp8 --kv-cache-dtype fp8)
fi

AUTH_ARGS=()
if [ -n "${ANYLIFE_GPU_INTERNAL_TOKEN:-}" ]; then
  AUTH_ARGS=(--api-key "${ANYLIFE_GPU_INTERNAL_TOKEN}")
fi

exec vllm serve "$MODEL_ID" \
  "${SERVED_ARGS[@]}" \
  --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 1 \
  "${QUANT_ARGS[@]}" \
  --language-model-only \
  --enable-prefix-caching \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.88 \
  "${AUTH_ARGS[@]}" \
  "${LORA_ARGS[@]}"
