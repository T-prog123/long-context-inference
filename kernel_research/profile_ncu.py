"""Run one case under Nsight Compute and report each kernel against hardware peaks.

    python kernel_research/profile_ncu.py --case K3-1x4096x4096
    python kernel_research/profile_ncu.py --case K3-1x4096x4096 --version v2 --impl all
    python kernel_research/profile_ncu.py --case K5-98304 --impl pick --set full

Each implementation is launched eagerly, three warmups and then one profiled
call. Nsight Compute flushes all caches before every kernel, the cold-cache
setting. The clock stays unlocked, as in compare.py, so durations are
comparable to the CUDA-event timings rather than to ncu's base-clock default.
Reports are saved under results/ncu-<UTC time>/ for the Nsight Compute GUI.
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from importlib import import_module

ROOT = os.path.dirname(os.path.abspath(__file__))
METRICS = {
    "gpu__time_duration.sum": "us",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "DRAM %",
    "dram__bytes_read.sum": "read MB",
    "sm__cycles_elapsed.avg.per_second": "SM GHz",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "SM %",
    "sm__pipe_tensor_subpipe_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed": "tensor %",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "mem %",
    "launch__grid_size": "grid",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy %",
}


def child(case_id, impls, seed, layout, version):
    """Prepare the case and bracket one call per implementation with the profiler range."""
    import torch
    from compare import KERNEL_DIRS
    from comparison_cases import all_cases
    from baselines import flashinfer_attention, lm_head, marlin

    manifest = json.load(open(os.path.join(ROOT, "reference", "expected_kernels.json")))
    case = next(c for c in all_cases(manifest) if c["id"] == case_id)
    if layout:
        case = dict(case, page_layout=layout)
    module = {"K5": flashinfer_attention, "K6": flashinfer_attention, "K7": lm_head}.get(
        case["kernel"], marlin)
    torch.manual_seed(seed)
    with torch.inference_mode():
        stock, _, inputs = module.prepare(case, with_inputs=True)
        impl = import_module(f"custom.{KERNEL_DIRS[case['kernel']]}.{version}.kernel")
        found = dict(impl.candidates(*inputs))
        pick = impl.pick(*inputs) if hasattr(impl, "pick") else impl.PICK
        if impls == ["all"]:
            impls = ["stock", *found]
        for name in impls:
            fn = stock if name == "stock" else found[pick if name == "pick" else name]
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(name)
            torch.cuda.profiler.start()
            fn()
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            torch.cuda.nvtx.range_pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True)
    parser.add_argument("--impl", nargs="+", default=["stock", "pick"],
                        help="stock, pick (the version's selected candidate), all, or candidate names")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--layout", choices=["non-shuffled", "shuffled"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--set", default=None, help="extra ncu section set, e.g. full")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return child(args.case, args.impl, args.seed, args.layout, args.version)

    out = os.path.join(ROOT, "results", datetime.now(timezone.utc).strftime("ncu-%Y%m%dT%H%M%SZ"))
    os.makedirs(out)
    rep = os.path.join(out, args.case + (f"-{args.layout}" if args.layout else ""))
    cmd = ["ncu", "--profile-from-start", "off", "--clock-control", "none",
           "--cache-control", "all", "--nvtx", "-f", "-o", rep,
           "--metrics", ",".join(METRICS)]
    if args.set:
        cmd += ["--set", args.set]
    cmd += [sys.executable, os.path.abspath(__file__), "--child", "--case", args.case,
            "--seed", str(args.seed), "--version", args.version, "--impl", *args.impl]
    if args.layout:
        cmd += ["--layout", args.layout]
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    raw = subprocess.run(["ncu", "-i", rep + ".ncu-rep", "--csv", "--page", "raw", "--metrics",
                          ",".join(METRICS)], check=True, capture_output=True, text=True).stdout
    table = list(csv.reader(io.StringIO(raw)))
    header, units, rows = table[0], table[1], table[2:]
    scale = {"ns": 1e-3, "us": 1, "ms": 1e3, "byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1, "Gbyte": 1e3,
             "hz": 1e-9, "Khz": 1e-6, "Mhz": 1e-3, "Ghz": 1}
    print(f"{'impl':<24} {'kernel':<26}" + "".join(f"{v:>12}" for v in METRICS.values()))
    for row in rows:
        rec = dict(zip(header, row))
        unit = dict(zip(header, units))
        label = next((v for k, v in rec.items() if "Push/Pop_Range" in k), "")
        label = label.split(":")[1] if ":" in label else label
        vals = []
        for key in METRICS:
            try:
                vals.append(f"{float(rec[key].replace(',', '')) * scale.get(unit[key], 1):.2f}")
            except (KeyError, ValueError):
                vals.append("-")
        print(f"{label[:24]:<24} {rec['Kernel Name'][:25]:<26}" + "".join(f"{v:>12}" for v in vals))
    print("report:", rep + ".ncu-rep")


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    main()
