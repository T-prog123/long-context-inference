"""Compare shape-specific candidates to the same inputs and stock GPU launches."""
import argparse
import json
from importlib import import_module
from datetime import datetime, timezone
from statistics import mean, median

import torch

from baselines import marlin, lm_head, flashinfer_attention
from comparison_cases import all_cases, layout_cases, result_key
from run_baselines import ROOT, REFERENCE, environment
from utils.benchmark import measure, profile_once
from utils.verification import compare_output, verify_identity

KERNEL_DIRS = {
    "K1": "K1_int4_prefill",
    "K2": "K2_int4_prefill_ba",
    "K3": "K3_int4_decode",
    "K4": "K4_int4_decode_ba",
    "K5": "K5_attention_prefill",
    "K6": "K6_attention_decode",
    "K7": "K7_lm_head",
}
VERSION = "v1"


def capture(fn):
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()

    result.fill_(float("nan"))  # Detect missed output stores on first replay.

    def replay():
        graph.replay()
        return result

    return replay


def benchmark(case, manifest, folder, seed, sweep):
    torch.manual_seed(seed)
    key = case["kernel"]
    label = result_key(case)
    module = {"K5": flashinfer_attention, "K6": flashinfer_attention,
              "K7": lm_head}.get(key, marlin)
    stock, reference, inputs = module.prepare(case, with_inputs=True)
    ref = reference()
    baseline = capture(stock)
    observed = profile_once(baseline, folder / f"{label}-stock.json")
    errors = verify_identity([manifest["signatures"][k] for k in case["launches"]], observed)
    numeric = compare_output(baseline(), ref)
    if errors or not numeric["passed"]:
        raise RuntimeError((errors, numeric))
    print(label, "stock", median(measure(baseline, 10, True)), flush=True)
    results = {}
    winner = None
    implementation = import_module(f"custom.{KERNEL_DIRS[key]}.{VERSION}.kernel")
    pick = implementation.pick(*inputs) if hasattr(implementation, "pick") else implementation.PICK
    for name, fn in implementation.candidates(*inputs):
        if not sweep and name != pick:
            continue
        trial = capture(fn)
        check = compare_output(trial(), ref)
        samples = measure(trial, 10, True)
        results[name] = dict(numerical=check, samples_us=samples)
        print(name, round(median(samples), 3), check["passed"], flush=True)
        if check["passed"] and (winner is None or median(samples) < winner[0]):
            winner = (median(samples), name, fn)
        if not sweep:
            break
    if winner is None:
        raise RuntimeError(f"No valid candidate for {key}")
    _, name, fn = winner
    trial = capture(fn)
    selected = profile_once(trial, folder / f"{label}-candidate.json")
    if not selected:
        raise RuntimeError("Empty candidate trace")
    # Independent validation, alternating which implementation runs first.
    rounds = []
    calls = {"stock": baseline, "candidate": trial}
    for i in range(6):
        order = list(calls)[::1 if i % 2 == 0 else -1]
        rounds.append({k: measure(calls[k], 10, True) for k in order})
    check = compare_output(trial(), ref)
    if not check["passed"]:
        raise RuntimeError(check)
    times = {k: median(t for r in rounds for t in r[k]) for k in calls}
    means = {k: mean(t for r in rounds for t in r[k]) for k in calls}
    speedup = times["stock"] / times["candidate"]
    print(label, name, times, f"{speedup:.3f}x", flush=True)
    return dict(case=case, version=VERSION, stock_numerical=numeric, stock_trace=observed,
                trials=results, selected=name, candidate_trace=selected,
                numerical=check, rounds=rounds, median_us=times, mean_us=means, speedup=speedup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    manifest = json.loads(REFERENCE.read_text())
    cases = all_cases(manifest)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--kernels", nargs="+", choices=list(KERNEL_DIRS))
    target.add_argument("--case", nargs="+", choices=[c["id"] for c in cases], metavar="ID")
    parser.add_argument("--list", action="store_true", help="list selected cases without CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sweep", action="store_true", help="time every candidate before validation")
    parser.add_argument("--version", default=VERSION, help="custom/<kernel>/<version> to compare")
    args = parser.parse_args()
    VERSION = args.version
    if args.kernels:
        cases = [c for c in cases if c["kernel"] in args.kernels]
    if args.case:
        cases = [c for c in cases if c["id"] in args.case]
    jobs = list(layout_cases(cases))
    if args.list:
        for c in cases:
            print(c["id"])
        print(f"{len(cases)} shapes, {len(jobs)} comparisons including shuffled attention")
        raise SystemExit(0)
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        parser.error("These experiments target the RTX 5090")
    torch.set_float32_matmul_precision("highest")
    dest = ROOT / "results" / datetime.now(timezone.utc).strftime("compare-%Y%m%dT%H%M%S.%fZ")
    dest.mkdir(parents=True)
    print(dest, flush=True)
    report = dict(environment=environment(torch), seed=args.seed, requested=[result_key(c) for c in jobs],
                  sweep=args.sweep, complete=False, results={})
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        # Enable CUPTI once before graph capture. Otherwise the profiler
        # can misclassify the first graph's output memset as a kernel.
        profile_once(lambda: torch.zeros(1, device="cuda"), dest / "profiler-warmup.json")
        for i, case in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {result_key(case)}", flush=True)
            result = benchmark(case, manifest, dest, args.seed, args.sweep)
            report["results"][result_key(case)] = result
            report["complete"] = i == len(jobs)
            tmp = dest / "summary.tmp"
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
            tmp.replace(dest / "summary.json")
