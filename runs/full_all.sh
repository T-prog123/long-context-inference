#!/usr/bin/env bash
# Full MCB + perf run for each 4-bit checkpoint, one after another (~2-3 h).
# A failed model is reported and skipped; the rest still run.
# Add BF16 under the same settings with: runs/full_all.sh bf16
cd "$(dirname "$0")/.."
models=(cyankiwi-awq intel-autoround redhat-w4a16 axion-nvfp4 "$@")
failed=()
for m in "${models[@]}"; do
  echo "########## $m  $(date -u +%H:%M:%S)"
  ./runs/eval_model.sh "$m" full || failed+=("$m")
done
echo "Done $(date -u +%H:%M:%S). Failed: ${failed[*]:-none}"
