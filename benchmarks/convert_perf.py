"""Write GiB copies of the original mixed-unit perf and perf-smoke JSON reports."""

import argparse
import json
from pathlib import Path

from perf import GB, GIB, ROOT, add_memory_metrics


def convert(report):
    """Convert one legacy JSON object in memory, rejecting already converted reports."""
    memory = report["memory"]
    if "static_reservation_gb" not in memory or "static_reservation_gib" in memory:
        raise ValueError("Expected a legacy perf report with static_reservation_gb")
    # Only the two NVML measurements used decimal GB. SGLang already supplied GiB.
    memory["static_reservation_gib"] = round(memory.pop("static_reservation_gb") * GB / GIB, 6)
    for name in ("weights", "kv_cache", "recurrent_state", "cuda_graphs"):
        if name + "_gb" in memory:
            memory[name + "_gib"] = memory.pop(name + "_gb")
    for row in report["rows"]:
        row["peak_gpu_gib"] = round(row.pop("peak_gpu_gb") * GB / GIB, 6)
        row.pop("bandwidth_util_pct", None)
        add_memory_metrics(memory, row)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing perf/ and/or perf-smoke/")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "gib")
    args = parser.parse_args()
    files = sorted(
        path for group in ("perf", "perf-smoke") for path in (args.source / group).glob("*.json")
    )
    if not files:
        parser.error("No perf or perf-smoke reports found")
    for path in files:
        dest = args.out / path.parent.name / path.name
        if dest.resolve() == path.resolve():
            parser.error("Choose a separate output directory to preserve the originals")
        report = convert(json.loads(path.read_text(encoding="utf-8")))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(dest)


if __name__ == "__main__":
    main()
