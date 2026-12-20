#!/usr/bin/env bash
# Run from a prepared Linux GPU host. See README section 5.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/.hf_home}" PORT=30000 MEM_FRACTION=0.80
eval_py=.venv-eval/bin/python
gpu_py=.venv-sglang/bin/python
base=http://127.0.0.1:$PORT

if (( $# != 0 )) && ! [[ $# == 3 && $1 == capacity && $2 =~ ^(checkpoint|final)$ && $3 =~ ^[1-9][0-9]{0,5}$ ]]; then
    echo "Usage: bash runs/benchmark.sh [capacity checkpoint|final INPUT_TOKENS]" >&2
    exit 2
fi
if (( $# == 3 && ${3:-0} > 261644 )); then
    echo "Leave 500 output tokens within the 262144-token model window." >&2
    exit 2
fi

mkdir -p benchmarks/results
root=$(mktemp -d "benchmarks/results/comparison-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Reports: $root"
server=
stop_server() {
    if [[ -n $server ]]; then
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
        server=
    fi
}
trap stop_server EXIT
trap 'exit 130' INT TERM

run_config() {
    local config=$1 length=${2:-0} key=intel-autoround model=Intel/Qwen3.5-9B-int4-AutoRound
    local dir="$root/$config" flags=(--tool-call-parser qwen3_coder) ref=()
    export LCI_CUSTOM_KERNELS=0 MAMBA_SLOTS=8 CONTEXT_LENGTH=102400
    if [[ $config == final ]]; then
        export LCI_CUSTOM_KERNELS=1 MAMBA_SLOTS=5
        flags+=(--chunked-prefill-size 2048 --disable-prefill-cuda-graph --kv-cache-dtype fp8_e4m3)
    else
        flags+=(--chunked-prefill-size 4096)
        if [[ $config == bf16 ]]; then
            key=bf16
            model=Qwen/Qwen3.5-9B
        fi
    fi
    if (( length )); then
        dir="$root/capacity-$config-$length"
        # Reserve a small margin for alignment, capped at the native window.
        CONTEXT_LENGTH=$(( (length + 500 + 1023) / 1024 * 1024 ))
    fi
    export KV_TOKENS=$CONTEXT_LENGTH
    mkdir "$dir"
    "$eval_py" -c 'import socket; socket.create_server(("127.0.0.1", 30000)).close()'
    echo "Starting $dir"
    bash benchmarks/serve.sh "$key" "${flags[@]}" >"$dir/server.log" 2>&1 &
    server=$!
    local deadline=$((SECONDS + 1200))
    until curl -fsS --max-time 5 "$base/health" >/dev/null 2>&1; do
        if ! kill -0 "$server" 2>/dev/null || (( SECONDS >= deadline )); then
            tail -n 35 "$dir/server.log" >&2
            return 1
        fi
        sleep 5
    done
    curl -fsS "$base/server_info" >"$dir/server.json"
    local perf=("$gpu_py" benchmarks/perf.py --label "$config" --server-log "$dir/server.log" --results "$dir/perf")
    if (( length )); then
        "${perf[@]}" --lengths "$length" --runs 1 --max-new 500 --e2e-length 0
        "$eval_py" -c 'import json, sys
row = json.load(open(sys.argv[1]))["rows"][0]
peak = row["peak_gpu_gib"]
print(row["input_tokens"], "+ 500 tokens:", peak, "GiB", "within budget" if 0 < peak <= 16 else "outside budget")' "$dir"/perf/*.json
    else
        if [[ $config != bf16 ]]; then
            ref=(--baseline "$root/bf16/tools/summary.json")
        fi
        "$eval_py" benchmarks/tool_calling.py run --model "$model" --results "$dir/tools" "${ref[@]}"
        "${perf[@]}"
        "$eval_py" benchmarks/mcb.py run --retrieval-only --model "$model" --results "$dir/retrieval"
    fi
    stop_server
}

if (( $# )); then
    run_config "$2" "$3"
else
    "$eval_py" benchmarks/tool_calling.py prepare
    "$eval_py" benchmarks/mcb.py check
    for config in bf16 checkpoint final; do
        run_config "$config"
    done
    # Extra capacity probes use larger pools. BF16 weights alone exceed 16 GiB.
    run_config checkpoint 120000
    run_config final 261000
fi
