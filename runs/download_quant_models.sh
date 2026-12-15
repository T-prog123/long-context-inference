#!/usr/bin/env bash
# Download the four pinned 4-bit Qwen3.5-9B checkpoints (~38 GB total).
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/workspace/.hf_home
export UV_HTTP_TIMEOUT=600
models=(
  "RedHatAI/Qwen3.5-9B-quantized.w4a16 bc9c6d5d9bf95c1072b4c245a861d24f3848b6ea"
  "Intel/Qwen3.5-9B-int4-AutoRound 29688b8959bebb6d019ddd8f174a5b4bfd670456"
  "AxionML/Qwen3.5-9B-NVFP4 97aef92393f126bf649f310cd40861be8dad3279"
  "cyankiwi/Qwen3.5-9B-AWQ-4bit e4d2d39cede8c5d1716d824cd843e2889c648083"
)
for entry in "${models[@]}"; do
  read -r repo rev <<<"$entry"
  echo "=== $repo @ $rev"
  .venv-eval/bin/hf download "$repo" --revision "$rev"
  .venv-eval/bin/hf cache verify "$repo" --revision "$rev" --fail-on-missing-files
done
