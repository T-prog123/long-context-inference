#!/usr/bin/env bash
# Serve the cached reference model locally from the editable SGLang install.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-sglang/bin/activate
revision=c202236235762e1c871ad0ccb60c8ee5ba337b9a
snapshot="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--Qwen--Qwen3.5-9B/snapshots/$revision"
if [[ ! -s "$snapshot/model.safetensors.index.json" ]]; then
    echo "Missing Qwen3.5-9B checkpoint in $snapshot" >&2
    exit 1
fi

export MAX_JOBS="${MAX_JOBS:-6}"
exec sglang serve \
    --model-path "$snapshot" --revision "$revision" \
    --served-model-name Qwen/Qwen3.5-9B \
    --host 127.0.0.1 --port 30000 \
    --dtype bfloat16 --context-length 102400 \
    --mem-fraction-static 0.80 --max-running-requests 1 --reasoning-parser qwen3
