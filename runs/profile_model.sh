#!/usr/bin/env bash
# Start one checkpoint with profiling enabled, capture traces, stop it.
# Usage: runs/profile_model.sh [model key, default intel-autoround]
# Traces land in profiling/traces/<model>-<time>/{ctx100k,ctx4k}/; open them in ui.perfetto.dev.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/workspace/.hf_home
key=${1:-intel-autoround}
curl -fsS -o /dev/null http://127.0.0.1:30000/health 2>/dev/null && { echo "Port 30000 busy: stop the other server first" >&2; exit 1; }

out=profiling/traces/$key-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
export SGLANG_ADMIN_API_KEY=$(openssl rand -hex 16)
export SGLANG_TORCH_PROFILER_DIR=$PWD/$out
benchmarks/serve.sh "$key" >"$out/server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null || true' EXIT
echo "Server log: $out/server.log"
until curl -fsS -o /dev/null http://127.0.0.1:30000/health 2>/dev/null; do
  kill -0 $server 2>/dev/null || { echo "Server died; see $out/server.log" >&2; tail -n 30 "$out/server.log"; exit 1; }
  sleep 5
done
.venv-sglang/bin/python profiling/profile.py --out "$out"
