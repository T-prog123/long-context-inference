"""Run isolated AutoRound kernel baselines on the reference CUDA host."""

import argparse
import importlib.metadata
import json
import math
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference" / "expected_kernels.json"


def select_cases(cases, args):
    return [case for case in cases if args.all or case["kernel"] == args.kernel
            or case["id"] == args.case]


def parse_args(cases):
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true", help="run all saved input shapes")
    target.add_argument("--kernel", choices=sorted({c["kernel"] for c in cases}))
    target.add_argument("--case", choices=[c["id"] for c in cases], metavar="ID")
    target.add_argument("--list", action="store_true", help="list cases offline")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eager", action="store_true", help="disable CUDA graph replay")
    parser.add_argument("--hot-cache", action="store_true", help="skip the L2 sweep between samples")
    parser.add_argument("--tolerance-pct", type=float, default=25.0, help="timing warning threshold")
    parser.add_argument("--keep-traces", action="store_true", help="retain isolated Chrome traces")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    if args.tolerance_pct < 0 or not math.isfinite(args.tolerance_pct):
        parser.error("tolerance must be finite and nonnegative")
    return args


def environment(torch):
    versions = {}
    for package in ("flashinfer-python", "sglang", "triton"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    def query(*cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, text=True, timeout=10,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    return dict(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                torch=torch.__version__, cuda=torch.version.cuda, python=sys.version.split()[0],
                packages=versions, repo_sglang_tree=query("git", "rev-parse", "HEAD:sglang"),
                driver_and_power_limits=query("nvidia-smi", "--query-gpu=name,driver_version,power.limit",
                                              "--format=csv,noheader"))


def main():
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    args = parse_args(ref["cases"])
    if args.list:
        print(f"{'Case (M x K x N or KV length)':<31} {'Launches':<19} Median (us)")
        for case in ref["cases"]:
            print(f"{case['id']:<31} {','.join(case['launches']):<19} {case['reference_us']:>10.2f}")
        return 0

    import torch
    from utils.benchmark import run_case

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. Run on the remote GPU host or use --list offline.")
    torch.set_float32_matmul_precision("highest")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = args.results / stamp
    folder.mkdir(parents=True, exist_ok=False)
    cases = select_cases(ref["cases"], args)
    env = environment(torch)
    bandwidth = ref["bandwidth_gbs"] if env["gpu"] == ref["gpu"] else None
    report = dict(timestamp=stamp, environment=env, reference=ref["source"],
                  bandwidth_gbs=bandwidth,
                  settings={**vars(args), "results": str(args.results)},
                  requested=[c["id"] for c in cases], complete=False, results=[])
    dest = folder / "summary.json"
    print(f"GPU: {env['gpu']} | PyTorch {env['torch']} | FlashInfer {env['packages']['flashinfer-python']}")
    if env["gpu"] != ref["gpu"] or env["repo_sglang_tree"] != ref["sglang_tree"]:
        print("WARNING: GPU or repository SGLang tree differs from the reference.")
    if env["torch"] != "2.15.0+cu134" or env["packages"]["flashinfer-python"] != "0.7.7":
        print("WARNING: check package versions against the pinned GPU environment.")
    print(f"Report: {dest}", flush=True)

    def save():
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(dest)

    save()
    # A non-default stream is required for warmup before graph capture.
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for case in cases:
            print(f"\n{case['id']}  expected {', '.join(case['launches'])}", flush=True)
            try:
                result = run_case(case, ref["signatures"], args, folder, bandwidth)
                numeric, timing = result["numerical"], result["timing"]
                print("  identity:", "FAIL" if result["identity_errors"] else "PASS")
                for error in result["identity_errors"]:
                    print("   ", error)
                if "error" in numeric:
                    print("  numerical: FAIL", numeric["error"])
                else:
                    print("  numerical:", "PASS" if numeric["passed"] else "FAIL",
                          f"(worst row relative L2 {numeric['max_row_rel_l2']:.3g}, "
                          f"peak-relative error {numeric['peak_relative']:.3g})")
                print(f"  {timing['median_us']:.2f} us vs {timing['reference_us']:.2f} us "
                      f"({timing['delta_pct']:+.1f}%)", "TIMING WARNING" if timing["warning"] else "")
                if "effective_weight_gbs" in timing:
                    suffix = f" ({timing['weight_bw_pct']}% of peak)" if bandwidth else ""
                    print(f"  {timing['effective_weight_gbs']:.1f} effective weight GB/s{suffix}")
                elif "tflops" in timing:
                    print(f"  {timing['tflops']:.2f} TFLOP/s")
            except Exception:
                result = dict(case=case, passed=False, error=traceback.format_exc())
                print(result["error"], file=sys.stderr)
            report["results"].append(result)
            save()
    report["complete"] = True
    failed = sum(not r["passed"] for r in report["results"])
    warnings = sum(r.get("timing", {}).get("warning", False) for r in report["results"])
    report.update(failed=failed, timing_warnings=warnings)
    save()
    print(f"\n{len(cases) - failed}/{len(cases)} passed, {warnings} timing warnings. {dest}")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
