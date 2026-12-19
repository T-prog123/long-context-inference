"""Precise per-shape kernel times for stock and each version's selected candidate.

    python kernel_research/kernel_times.py --kernels K3 --versions v1 v2

Uses CUPTI kernel durations (32 ns resolution) after a clean 256 MiB L2 sweep,
see utils.benchmark.kernel_times. Prints a Markdown table of median microseconds.
compare.py remains the reference for launch identity and numerical checks.
"""
import argparse
import json
from importlib import import_module
from statistics import median

import torch

from baselines import flashinfer_attention, lm_head, marlin
from compare import KERNEL_DIRS, capture
from comparison_cases import all_cases, layout_cases, result_key
from run_baselines import REFERENCE
from utils.benchmark import kernel_times

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernels", nargs="+", choices=list(KERNEL_DIRS), required=True)
    parser.add_argument("--versions", nargs="+", default=["v1"])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    cases = [c for c in all_cases(json.loads(REFERENCE.read_text())) if c["kernel"] in args.kernels]
    print("| Case | Stock | " + " | ".join(args.versions) + " | "
          + " | ".join(f"{v} speedup" for v in args.versions) + " |")
    print("|---|---:|" + "---:|" * 2 * len(args.versions))
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for case in layout_cases(cases):
            torch.manual_seed(args.seed)
            module = {"K5": flashinfer_attention, "K6": flashinfer_attention,
                      "K7": lm_head}.get(case["kernel"], marlin)
            stock, _, inputs = module.prepare(case, with_inputs=True)
            times = [median(kernel_times(capture(stock), args.repeats))]
            for version in args.versions:
                impl = import_module(f"custom.{KERNEL_DIRS[case['kernel']]}.{version}.kernel")
                pick = impl.pick(*inputs) if hasattr(impl, "pick") else impl.PICK
                fn = dict(impl.candidates(*inputs))[pick]
                times.append(median(kernel_times(capture(fn), args.repeats)))
            print(f"| {result_key(case)} | " + " | ".join(f"{t:,.2f}" for t in times) + " | "
                  + " | ".join(f"{times[0] / t:.3f}×" for t in times[1:]) + " |", flush=True)
