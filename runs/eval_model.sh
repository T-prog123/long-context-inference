#!/usr/bin/env bash
# Launch one checkpoint, test it, stop it.
# Usage: runs/eval_model.sh <bf16|redhat-w4a16|intel-autoround|axion-nvfp4|cyankiwi-awq> [smoke|full]
#   smoke: server boots, one chat answer, tiny perf run   (~5 min, mostly startup)
#   full:  MCB quality suite + full perf benchmark        (~25-40 min)
# Stop the supervisor BF16 server first: supervisorctl stop lci-qwen-bf16
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/workspace/.hf_home
key=${1:?model key}; mode=${2:-smoke}
case $key in
  bf16) repo=Qwen/Qwen3.5-9B ;; redhat-w4a16) repo=RedHatAI/Qwen3.5-9B-quantized.w4a16 ;;
  intel-autoround) repo=Intel/Qwen3.5-9B-int4-AutoRound ;; axion-nvfp4) repo=AxionML/Qwen3.5-9B-NVFP4 ;;
  cyankiwi-awq) repo=cyankiwi/Qwen3.5-9B-AWQ-4bit ;; *) echo "unknown model $key" >&2; exit 2 ;;
esac
curl -fsS -o /dev/null http://127.0.0.1:30000/health 2>/dev/null && { echo "Port 30000 busy: stop the other server first" >&2; exit 1; }

stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p benchmarks/results
log=benchmarks/results/server-$key-$stamp.log
exec > >(tee "benchmarks/results/run-$key-$mode-$stamp.log") 2>&1
benchmarks/serve.sh "$key" >"$log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null || true' EXIT
echo "Server log: $log"
until curl -fsS -o /dev/null http://127.0.0.1:30000/health 2>/dev/null; do
  kill -0 $server 2>/dev/null || { echo "Server died; see $log" >&2; tail -n 30 "$log"; exit 1; }
  sleep 5
done
grep -E "Load weight end|Mamba Cache is allocated|KV Cache is allocated|max_total_num_tokens" "$log" | cut -c1-200

echo "--- chat check"
curl -fsS http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d "{
  \"model\": \"$repo\", \"temperature\": 0, \"max_tokens\": 64,
  \"chat_template_kwargs\": {\"enable_thinking\": false},
  \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 * 23? Answer with the number only.\"}]}" \
  | .venv-eval/bin/python -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'

perf=(.venv-sglang/bin/python benchmarks/perf.py --label "$key" --server-log "$log")
if [[ $mode == smoke ]]; then
  "${perf[@]}" --lengths 4096 --runs 1 --max-new 100 --e2e-length 0 --results benchmarks/results/perf-smoke
else
  .venv-eval/bin/python benchmarks/mcb.py run --model "$repo"
  "${perf[@]}"
fi
