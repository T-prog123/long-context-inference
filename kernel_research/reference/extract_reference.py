"""Rebuild or check expected_kernels.json from the four saved AutoRound traces."""

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.verification import fingerprint, kernel_events

REFERENCE = ROOT / "reference" / "expected_kernels.json"
DEFAULT_SOURCE = ROOT.parent / "profiling" / "traces" / "intel-autoround-20261215T220753Z"


def classify(event, decode):
    name = event["name"]
    if "marlin::Marlin<" in name:
        if event["args"]["block"][0] == 128:
            return "K4" if decode else "K2"
        return "K3" if decode else "K1"
    if "BatchPrefillWithPagedKVCacheKernel<" in name:
        if decode:
            return "K6"
        return "K5" if event["args"]["grid"][0] == 256 else "K5_tail"
    if "PersistentVariableLengthMergeStatesKernel<" in name:
        return "K6_merge"
    if "internal::gemvx::kernel<" in name:
        return "K7"
    if "sglang::act_and_mul_kernel<" in name:
        return "silu"
    if "gated_delta_rule" in name and ("packed_decode" in name or "fwd_kernel_h" in name):
        return "gdn"
    return "other"


def extract(source):
    signatures, traces, cases = {}, {}, {}
    samples = collections.defaultdict(list)
    for length in (4096, 100000):
        for decode in (False, True):
            stage = "DECODE" if decode else "EXTEND"
            folder = source / ("ctx4k" if length == 4096 else "ctx100k")
            path, = folder.glob(f"*-{stage}.trace.json.gz")
            counts, durations = collections.Counter(), collections.Counter()
            timeline = []
            for event in kernel_events(path):
                kind = classify(event, decode)
                counts[kind] += 1
                durations[kind] += event["dur"]
                if kind.startswith("K"):
                    sig = fingerprint(event)
                    if None in sig.values() or signatures.setdefault(kind, sig) != sig:
                        raise ValueError(f"{path.name}: inconsistent {kind} launch geometry/signature")
                # The small BA projection can overlap QKVZ on a second stream.
                if kind not in ("K2", "K4", "other"):
                    timeline.append((event["ts"], kind, event["dur"]))
            timeline.sort()
            pos = 0

            def take(kind, count=1):
                nonlocal pos
                events = timeline[pos:pos + count]
                if len(events) != count or any(e[1] != kind for e in events):
                    raise ValueError(f"{path.name}: expected {count} {kind} at {pos}, saw {events}")
                pos += count
                return sum(e[2] for e in events)

            def record(key, kernel, launches, duration, **params):
                case = dict(id=key, kernel=kernel, launches=launches, **params)
                if cases.setdefault(key, case) != case:
                    raise ValueError(f"Inconsistent case {key}")
                samples[key].append(duration)

            # Trace events inside graph replay have no GEMM shapes. Recover them
            # from the pinned layer order, validating GDN / attention / SiLU markers.
            linear = "K3" if decode else "K1"
            steps = 25 if decode else (length + 4095) // 4096
            for step in range(steps):
                q_len = 1 if decode else min(4096, length - step * 4096)
                m = 1792 if q_len == 1696 else q_len  # graph bucket, only for Marlin

                def projection(k, n):
                    # gptq_marlin.cuh splits wide N into chunks of up to 1024 rows.
                    launches = (m + 1023) // 1024 if n > 4096 else 1
                    record(f"{linear}-{m}x{k}x{n}", linear, [linear] * launches,
                           take(linear, launches), m=m, k=k, n=n)

                for layer in range(32):
                    full = layer % 4 == 3
                    projection(4096, 10240 if full else 12288)
                    if not full:
                        take("gdn")
                    elif decode:
                        # The trace covers 25 adjacent KV lengths. Use the first
                        # length for an isolated call and pool timings across steps.
                        record(f"K6-{length + 1}", "K6", ["K6", "K6_merge"],
                               take("K6") + take("K6_merge"), q_len=1, kv_len=length + 1)
                    else:
                        end = step * 4096 + q_len
                        tag = "K5" if q_len == 4096 else "K5_tail"
                        record(f"K5-{end}", "K5", [tag], take(tag), q_len=q_len, kv_len=end)
                    projection(4096, 4096)
                    projection(4096, 24576)
                    take("silu")
                    projection(12288, 4096)
                record("K7-head", "K7", ["K7"], take("K7"), m=1, k=4096, n=248320)

            if pos != len(timeline) or counts["K4" if decode else "K2"] != 24 * steps:
                raise ValueError(f"{path.name}: unexpected model launch counts")
            traces[path.name] = dict(steps=steps, launches=dict(sorted(counts.items())),
                                     summed_us={k: round(v, 3) for k, v in sorted(durations.items())})
    for key, case in cases.items():
        times = samples[key]
        case.update(reference_us=round(statistics.median(times), 4), observations=len(times))
    return dict(source=source.name, sglang_tree="fc793a54fd70cb64c2e5944b51c6b674a128727c",
                gpu="NVIDIA GeForce RTX 5090", bandwidth_gbs=1792, traces=traces,
                signatures=dict(sorted(signatures.items())),
                cases=sorted(cases.values(), key=lambda c: (c["kernel"], c.get("kv_len", 0), c["id"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--write", action="store_true", help="replace the committed reference")
    args = parser.parse_args()
    result = extract(args.source)
    if args.write:
        REFERENCE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif result != json.loads(REFERENCE.read_text(encoding="utf-8")):
        raise SystemExit("FAIL: extracted data differs from expected_kernels.json")
    print(f"{'Wrote' if args.write else 'Verified'} {len(result['cases'])} cases from four traces")


if __name__ == "__main__":
    main()
