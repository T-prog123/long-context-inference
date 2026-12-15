# Minimal Correctness Benchmark

Run from the repository root with Python 3.12. The evaluation client needs no GPU.
It never installs or launches SGLang.

## Set up once

```bash
uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/bin/python -r benchmarks/requirements.txt
.venv-eval/bin/python benchmarks/mcb.py prepare
```

Preparation uses the pinned Qwen3.5-9B tokenizer, the sgl-eval RULER2 generator
and the first 150 GSM8K test questions in upstream order. RULER2 uses seed 42
and generates 20 single-needle examples at each target length. The targets
are raw token budgets. The rendered chat length varies slightly by example.

The generated inputs live under `benchmarks/data/`. Keep the same Hugging Face
cache location between preparation and evaluation. The RULER2 cache key includes
the tokenizer path. The runner checks each file against `checksums.json` before
evaluation. If a file is damaged, move that file aside and run `prepare` again.
Keep the pinned sgl-eval version because preparation uses its internal loaders.

## Verify without inference

```bash
.venv-eval/bin/python benchmarks/mcb.py check
.venv-eval/bin/python benchmarks/test_mcb.py
```

The tests simulate HTTP responses and exercise both real graders. They write
only temporary reports. Their scores say nothing about model quality.

## Start the local BF16 server

The separate GPU environment uses an editable build of `sglang/python`.
With the Rust toolchain, CUDA toolkit and pinned checkpoint already present,
the following commands reproduce the local build from the repository root.

```bash
source "$HOME/.cargo/env"
uv venv --python 3.12 .venv-sglang
source .venv-sglang/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu134 torch==2.15.0
uv pip install 'setuptools-rust>=1.11' 'setuptools-scm>=8.0' wheel ninja
CARGO_BUILD_JOBS=6 CARGO_TARGET_DIR="$PWD/.venv-sglang/cargo-target" \
  uv pip install --prerelease=allow --no-build-isolation -e ./sglang/python
# Resolve the inner Python package even when the working directory contains sglang/.
printf '%s\n' "$PWD/sglang/python" > .venv-sglang/lib/python3.12/site-packages/lci-source.pth
```

On this instance, Supervisor manages `benchmarks/serve_bf16.sh`. Use
`supervisorctl status lci-qwen-bf16` to check the process and
`supervisorctl start lci-qwen-bf16` if it is stopped. Inspect
`/var/log/lci-qwen-bf16.log` during startup. Stop it with
`supervisorctl stop lci-qwen-bf16` to release the GPU.

On a host without that Supervisor entry, run `benchmarks/serve_bf16.sh`
in the foreground with `HF_HOME` pointing to the model cache.
Wait for `curl -fsS http://127.0.0.1:30000/health` to succeed.

## Run against a warm server

For the BF16 reference, serve Qwen/Qwen3.5-9B in BF16 from revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a` with the same tokenizer.
Allow room beyond 100,000 tokens for the chat template and answer.
The launcher sets a 102,400-token window, one active request and an 80%
static memory fraction. Check the startup log for the actual KV cache capacity
and dtype. The configured window alone does not guarantee enough KV slots.

```bash
.venv-eval/bin/python benchmarks/mcb.py run
```

The defaults are `--base-url http://127.0.0.1:30000/v1` and
`--model Qwen/Qwen3.5-9B`. Use the server's advertised model ID if different.
Each example gets one greedy answer with thinking disabled and concurrency one.
Generation stops naturally or at 128 new tokens for retrieval and 2,048 for GSM8K.
Check the truncation counts before interpreting accuracy.

Each run creates a timestamped folder in `benchmarks/results/` with
`summary.md`, `summary.json`, native metrics and per-example predictions.
The 30-minute target covers all five rows after preparation and server checks.
A request failure or interruption leaves an incomplete report. Only compare
complete runs with matching input hashes and generation settings.
