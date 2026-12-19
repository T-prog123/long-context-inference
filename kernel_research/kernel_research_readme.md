# Qwen3.5-9B kernel research

**Goal** — reproduce the five highest-priority GPU operations from the Intel
AutoRound run on a single RTX 5090. Each baseline runs in one process with
synthetic inputs. No checkpoint, evaluation dataset, HTTP server or model
download is needed. The GPU environment must already contain the libraries
and CUDA tooling described below.

**Status** — All 43 baseline cases passed launch identity and numerical
checks on the RTX 5090. The [seven-operation comparison](custom/README.md)
adds K2 and K4, expands the pooled decode lengths, and tests 94 shapes
against stock, including both attention layouts. Run it from the
repository root with `python kernel_research/compare.py` in the GPU environment.

## Quick start

Run from the repository root. To see the case names, ordered launches and
trace medians on any machine with Python 3.11 or later, use

```bash
python kernel_research/run_baselines.py --list
python kernel_research/test_offline.py
```

The numerical tests use PyTorch on CPU and skip if PyTorch is absent. Neither
command imports SGLang or launches a CUDA kernel.

On the **remote Linux RTX 5090 host**, use the existing editable SGLang
environment from [the setup guide](../setup_guide.txt). Use an idle GPU.
Start with one operation, then run all 43 cases.

```bash
source .venv-sglang/bin/activate
python kernel_research/run_baselines.py --case K3-1x12288x4096 --keep-traces
python kernel_research/run_baselines.py --all
```

To run a single family, use `--kernel K1`, `--kernel K3`, `--kernel K5`,
`--kernel K6` or `--kernel K7`. For example, `--case K5-100000` selects
the last prefill chunk, while `--case K6-100001` selects one decode step
after 100K prompt tokens. The runner never changes GPU power limits.

| ID | Isolated operation | Cases | Implementation |
|---|---|---:|---|
| K1 | Prefill, INT4 weights × BF16 activations | 10 | [Marlin](baselines/marlin.py) |
| K3 | Single-token decode, same weight format | 5 | [Marlin](baselines/marlin.py) |
| K5 | Causal prefill over paged BF16 KV | 25 | [FlashInfer](baselines/flashinfer_attention.py) |
| K6 | Paged decode including the split-KV merge | 2 | [FlashInfer](baselines/flashinfer_attention.py) |
| K7 | BF16 vocabulary projection | 1 | [PyTorch / cuBLAS](baselines/lm_head.py) |

## What counts as a reproduction?

Each run writes `results/<UTC timestamp>/summary.json` after every case.
`--keep-traces` also saves a Chrome trace per case. Results are ignored by
Git. A run interrupted between cases retains `complete: false`. Exit code
zero requires all requested cases to pass both identity and numerical checks.
Timing warnings are independent.

1. **Identity.** A separate profiled invocation must match the full ordered
   list of CUDA names, template arguments, grid, block, shared bytes and
   launch counts in [expected_kernels.json](reference/expected_kernels.json).
   Only whitespace in the names is ignored. Extra launches, missing kernels
   and missing profiler metadata fail this check. Identical names alone cannot
   establish which weights or input data were used.
2. **Numerics.** Compare all BF16 outputs against FP32 computations on the
   same synthetic data. Reject shape or dtype mismatches and nonfinite values.
   Initial tolerances are 2% worst-row relative L2 error and 3% maximum absolute
   error relative to the reference peak. These are engineering thresholds for
   this fixture. They do not measure model accuracy.
3. **Timing.** Compare the median CUDA-event time against the median sum of
   kernel durations per operation in the original model traces. A difference
   above 25% in either direction prints a warning. Isolated replay and profiler
   durations can differ due to launch gaps, concurrency, clock speed and cache
   residency. The original measurements used a 450 W limit.

Defaults are five warmups, 20 timed calls, seed 42, one CUDA graph replay per
call and a 256 MiB cache sweep before each event interval. Packing, planning,
compilation, verification and profile export are outside the timed interval.
The sweep reduces reuse of a single small weight across calls. It cannot
replicate the entire model's cache behavior. Use `--hot-cache` to quantify
reuse or `--eager` to diagnose graph capture issues. K6 retains its fixed
FlashInfer metadata buffers in either mode. Record these choices with results.
Other controls include `--warmup`, `--repeats`, `--seed`, `--tolerance-pct`
and `--results`.

## Reference environment

- RTX 5090, SM120, 170 SMs, 32 GiB, 1,792 GB/s, driver 610.57.04.
- Python 3.12.3, PyTorch 2.15.0+cu134, CUDA runtime 13.4 and toolkit 13.3.
- [FlashInfer 0.7.7](../sglang/python/pyproject.toml#L41) is the repository
  pin. Check the installed version in the run report.
- SGLang tree `fc793a54fd70cb64c2e5944b51c6b674a128727c`, including
  `sgl_kernel`, Marlin JIT sources and the test packing helper. The editable
  build reported version `0.0.0.dev0`. Verify with `git rev-parse HEAD:sglang`.
- Intel/Qwen3.5-9B-int4-AutoRound at `29688b8959bebb6d019ddd8f174a5b4bfd670456`.
  Single request, BF16 KV, 102,400 slots, eight recurrent-state slots.
  The original server used full decode graphs and breakable prefill graphs.
  We isolate one operation per graph.

## Handoff

Read [kernel identification](reference/kernel_identification.md) for layouts,
source entry points and dispatch details. [Profiling results](reference/profiling_results.md)
connects each kernel to the original latency measurements.

The committed manifest is sufficient to run the suite. If the four original
traces are available locally, check their contents with

```bash
python kernel_research/reference/extract_reference.py
```

The default source is `profiling/traces/intel-autoround-20261215T220753Z/`.
Use `--source PATH` for another location containing `ctx4k/` and `ctx100k/`.
The extractor is specific to this workload. Only `--write` replaces the
manifest. Do not regenerate it from an isolated run to silence a mismatch.

**Troubleshooting** — If identity
fails, inspect `observed` and `identity_errors` in the report, compare versions
and rerun that case with `--keep-traces`. Empty kernel lists can indicate
a CUPTI or CUDA graph tracing issue. Retain the original evidence. Put future
implementations in [custom/](custom/), reuse the same inputs and numerical
reference, and compare performance under identical settings. A custom kernel
will have its own identity. Only the baseline must match the stock signature.
Measure the end-to-end effect and quality separately before claiming a gain.
