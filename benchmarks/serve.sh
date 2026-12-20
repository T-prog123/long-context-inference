#!/usr/bin/env bash
# Serve one pinned Qwen3.5-9B checkpoint for MCB and perf runs. Runs in the foreground.
# Usage: benchmarks/serve.sh {bf16|redhat-w4a16|intel-autoround|axion-nvfp4|cyankiwi-awq}
# Pools are capped so memory reflects a 100K request, not "all the GPU we were given":
#   KV_TOKENS   KV cache slots          (default 102400 = context window)
#   MAMBA_SLOTS recurrent-state slots   (default 8, ~0.43 GiB total; stock picked 66 = ~3.2 GiB)
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-sglang/bin/activate
case "${1:-}" in
  bf16)            repo=Qwen/Qwen3.5-9B;                    rev=c202236235762e1c871ad0ccb60c8ee5ba337b9a ;;
  redhat-w4a16)    repo=RedHatAI/Qwen3.5-9B-quantized.w4a16; rev=bc9c6d5d9bf95c1072b4c245a861d24f3848b6ea ;;
  intel-autoround) repo=Intel/Qwen3.5-9B-int4-AutoRound;     rev=29688b8959bebb6d019ddd8f174a5b4bfd670456 ;;
  axion-nvfp4)     repo=AxionML/Qwen3.5-9B-NVFP4;            rev=97aef92393f126bf649f310cd40861be8dad3279 ;;
  cyankiwi-awq)    repo=cyankiwi/Qwen3.5-9B-AWQ-4bit;        rev=e4d2d39cede8c5d1716d824cd843e2889c648083 ;;
  *) echo "usage: $0 {bf16|redhat-w4a16|intel-autoround|axion-nvfp4|cyankiwi-awq}" >&2; exit 2 ;;
esac
snapshot="${HF_HOME:-/workspace/.hf_home}/hub/models--${repo/\//--}/snapshots/$rev"
[[ -s "$snapshot/config.json" ]] || { echo "Missing $repo in $snapshot (run runs/download_quant_models.sh)" >&2; exit 1; }

export MAX_JOBS="${MAX_JOBS:-6}"
exec sglang serve \
    --model-path "$snapshot" --revision "$rev" --served-model-name "$repo" \
    --host 127.0.0.1 --port "${PORT:-30000}" \
    --context-length "${CONTEXT_LENGTH:-102400}" --max-running-requests 1 \
    --max-total-tokens "${KV_TOKENS:-102400}" --max-mamba-cache-size "${MAMBA_SLOTS:-8}" \
    --mem-fraction-static "${MEM_FRACTION:-0.80}" --reasoning-parser qwen3 \
    "${@:2}"
