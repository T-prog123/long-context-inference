"""Measure one prepared GPU operation. Never time the profiler or the reference."""

import statistics
import tempfile
import traceback
from pathlib import Path

from utils.verification import (
    compare_output, fingerprint, kernel_events, summarize_timing, verify_identity,
)


def profile_once(call, path):
    import torch

    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        call()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    events = sorted(kernel_events(path), key=lambda e: e["ts"])
    return [dict(**fingerprint(e), duration_us=e["dur"]) for e in events]


def measure(call, repeats, cold_cache):
    import torch

    # A single isolated weight can fit in L2. Sweep a larger buffer between
    # samples to approximate streaming through many layers during inference.
    sweep = torch.zeros(64 * 1024**2, device="cuda", dtype=torch.float32) if cold_cache else None
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(repeats)]
    # Initialize events before starting the first sample.
    for begin, end in pairs:
        begin.record()
        end.record()
    torch.cuda.synchronize()
    for begin, end in pairs:
        if sweep is not None:
            sweep.add_(1)  # actual reads and writes, outside the event interval
        begin.record()
        call()
        end.record()
    torch.cuda.synchronize()
    return [round(begin.elapsed_time(end) * 1000, 4) for begin, end in pairs]


def check_run(call, trace_path, expected, output, reference):
    """Keep either check's evidence if the other check raises an exception."""
    observed = []
    try:
        observed = profile_once(call, trace_path)
        errors = verify_identity(expected, observed)
    except Exception:
        errors = [traceback.format_exc()]
    try:
        numeric = compare_output(output, reference())
    except Exception:
        numeric = dict(passed=False, error=traceback.format_exc())
    return dict(observed=observed, identity_errors=errors, numerical=numeric,
                passed=not errors and numeric["passed"])


def run_case(case, signatures, args, folder, bandwidth_gbs):
    import torch

    if case["kernel"] in ("K1", "K3"):
        from baselines.marlin import prepare
    elif case["kernel"] in ("K5", "K6"):
        from baselines.flashinfer_attention import prepare
    else:
        from baselines.lm_head import prepare

    torch.manual_seed(args.seed)
    invoke, reference = prepare(case)
    for _ in range(args.warmup):
        invoke()
    torch.cuda.synchronize()

    # Each graph contains one complete invocation, which can include multiple
    # Marlin splits or a separate attention merge. Keep inputs and output alive.
    if args.eager:
        call = invoke
    else:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = invoke()

        def call():
            graph.replay()
            return captured

    output = call()
    torch.cuda.synchronize()
    samples = measure(call, args.repeats, not args.hot_cache)
    latency = statistics.median(samples)
    timing = summarize_timing(latency, case["reference_us"], args.tolerance_pct)
    timing["samples_us"] = samples
    if "m" in case:
        m, k, n = case["m"], case["k"], case["n"]
        timing["tflops"] = round(2 * m * k * n / (latency * 1e6), 3)
        bytes_per_weight = 2 if case["kernel"] == "K7" else 0.5 + 2 / 128
        if m == 1:
            timing["effective_weight_gbs"] = round(k * n * bytes_per_weight / (latency * 1e3), 2)
            if bandwidth_gbs:
                timing["weight_bw_pct"] = round(100 * timing["effective_weight_gbs"] / bandwidth_gbs, 1)
    expected = [signatures[key] for key in case["launches"]]
    if args.keep_traces:
        checks = check_run(call, folder / (case["id"] + ".json"), expected, output, reference)
    else:
        with tempfile.TemporaryDirectory() as temp:
            checks = check_run(call, Path(temp) / "trace.json", expected, output, reference)
    return dict(case=case, timing=timing, **checks)



def kernel_times(call, repeats, cold_cache=True):
    """GPU kernel time per call from CUPTI timestamps, in microseconds.

    CUDA events on the reference VM advance in 2.048 us steps, too coarse
    for 10 us kernels. CUPTI records each kernel with 32 ns resolution, as in
    the original model traces. Each value sums the kernels one call launches,
    excluding launch gaps and the cache sweep before the call.

    The cold sweep only reads 256 MiB. A sweep that writes, like measure(),
    leaves L2 full of dirty lines whose write-back slows the next
    memory-bound kernel by 1-2 us. During decode, L2 mostly holds clean weights.
    """
    import os
    import torch

    def trace(n, sweep):
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                if sweep is not None:
                    sweep.sum(0, keepdim=True)
                call()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "trace.json")
            prof.export_chrome_trace(path)
            return sorted(kernel_events(path), key=lambda e: e["ts"])

    per_call = len(trace(1, None))
    sweep = torch.ones(64 * 1024**2, device="cuda", dtype=torch.float32) if cold_cache else None
    events = trace(repeats, sweep)
    stride = per_call + (sweep is not None)
    if len(events) != repeats * stride:
        raise RuntimeError(f"expected {repeats * stride} kernels, saw {len(events)}")
    return [round(sum(e["dur"] for e in events[i + (sweep is not None):i + stride]), 3)
            for i in range(0, len(events), stride)]
