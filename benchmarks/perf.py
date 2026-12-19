"""Single-stream efficiency benchmark (guidelines section 7) against a running SGLang server.

Measures TTFT (cold and cached prefix), decode throughput, ITL p50/p95, end-to-end latency,
GPU memory (static reservation and peak) and decode energy. Run with the .venv-sglang
interpreter (needs httpx + pynvml). Prompts are seeded synthetic token ids: a long context
followed by a short question, identical across configurations.
"""

import argparse
import json
import random
import re
import statistics
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUESTION = 32  # tokens appended after the long context
VOCAB = (1000, 100000)  # ordinary text-token id range in the Qwen tokenizer
GIB = 1 << 30  # bytes per GiB of VRAM
GB = 10**9  # bytes per decimal GB of bandwidth
BANDWIDTH_GBS = 1792  # RTX 5090 theoretical memory bandwidth


def tokens(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(*VOCAB) for _ in range(n)]


class GpuSampler:
    """Polls device memory and power in the background; energy comes from NVML's counter."""

    def __init__(self, index=0, period=0.02):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.period = period
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def used_gib(self):
        return self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / GIB

    def energy_j(self):
        return self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1e3

    def _loop(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)
            time.sleep(self.period)

    def reset_peak(self):
        self.peak = 0

    def peak_gib(self):
        return self.peak / GIB

    def info(self):
        return dict(
            gpu=self.nvml.nvmlDeviceGetName(self.handle),
            power_limit_w=self.nvml.nvmlDeviceGetPowerManagementLimit(self.handle) / 1e3,
            driver=self.nvml.nvmlSystemGetDriverVersion(),
        )


def generate(client, base, ids, max_new, sampler):
    """Stream one request; return per-token arrival times and decode energy."""
    body = dict(
        input_ids=ids,
        stream=True,
        sampling_params=dict(max_new_tokens=max_new, temperature=0, ignore_eos=True),
    )
    times, sizes, meta = [], [], {}
    done = 0
    start = time.perf_counter()
    with client.stream("POST", f"{base}/generate", json=body, timeout=None) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            now = time.perf_counter()
            meta = json.loads(line[5:])["meta_info"]
            new = meta["completion_tokens"] - done
            if new <= 0:
                continue
            if not times:
                energy_first = sampler.energy_j()
            done = meta["completion_tokens"]
            times.append(now)
            sizes.append(new)
    energy_last = sampler.energy_j()
    if done != max_new:
        raise RuntimeError(f"expected {max_new} tokens, got {done}")
    itl = []
    for prev, cur, k in zip(times, times[1:], sizes[1:]):
        itl += [(cur - prev) / k] * k  # spread a multi-token chunk evenly
    decode_s = times[-1] - times[0]
    decode_j = energy_last - energy_first
    # NVML's energy counter updates periodically, so short decodes can read 0 J.
    tokens_per_j = (done - 1) / decode_j if done > 1 and decode_j > 0 and decode_s >= 1 else None
    return dict(
        prompt_tokens=meta["prompt_tokens"],
        cached_tokens=meta.get("cached_tokens", 0),
        ttft_s=times[0] - start,
        e2e_s=times[-1] - start,
        decode_tps=(done - 1) / decode_s if done > 1 else None,
        decode_j=decode_j,
        tokens_per_j=tokens_per_j,
        multi_token_chunks=sum(k > 1 for k in sizes[1:]),
        itl_s=itl,
    )


def flush(client, base):
    client.post(f"{base}/flush_cache", timeout=60).raise_for_status()


def parse_server_log(path):
    """This SGLang revision prints GiB as 'GB' for every component below."""
    text = Path(path).read_text(errors="replace")
    text = text.rpartition("server_args=")[2]
    out = {}
    if m := re.search(r"Load weight end.*?mem usage=([\d.]+) GB", text):
        out["weights_gib"] = float(m[1])
    if m := re.search(r"Mamba Cache is allocated.*?max_mamba_cache_size: (\d+), "
                      r"conv_state size: ([\d.]+)GB, ssm_state size: ([\d.]+)GB", text):
        out["mamba_slots"] = int(m[1])
        out["recurrent_state_gib"] = float(m[2]) + float(m[3])
    if m := re.search(r"KV Cache is allocated.*?dtype: (\S+), #tokens: (\d+), "
                      r"K size: ([\d.]+) GB, V size: ([\d.]+) GB", text):
        out["kv_dtype"] = m[1].rstrip(",")
        out["kv_tokens"] = int(m[2])
        out["kv_cache_gib"] = float(m[3]) + float(m[4])
    graphs = re.findall(r"CUDA graph end.*?mem usage=([\d.]+) GB", text)
    out["cuda_graphs_gib"] = round(sum(map(float, graphs)), 2)
    return out


def add_memory_metrics(memory, row):
    """Estimate traffic from loaded weights and active KV, without hardware counters."""
    components = ("weights_gib", "kv_cache_gib", "recurrent_state_gib", "cuda_graphs_gib")
    if all(key in memory for key in components):
        row["other_overhead_gib"] = round(
            row["peak_gpu_gib"] - sum(memory[key] for key in components), 6
        )
    if (
        "weights_gib" in memory and "kv_cache_gib" in memory
        and memory.get("kv_tokens") and row["decode_tps"]
    ):
        kv_gib = memory["kv_cache_gib"] * row["input_tokens"] / memory["kv_tokens"]
        # Full weight residency overcounts text-only reads, so this proxy can exceed 100%.
        bytes_per_token = (memory["weights_gib"] + kv_gib) * GIB
        row["bandwidth_util_pct"] = round(
            100 * row["decode_tps"] * bytes_per_token / (BANDWIDTH_GBS * GB), 1
        )


def summarize(runs, key):
    values = [r[key] for r in runs if r[key] is not None]
    return round(statistics.median(values), 4) if values else None


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q / 100 * (len(values) - 1))))]


def main():
    import httpx

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--label", required=True, help="configuration name, e.g. bf16")
    p.add_argument("--lengths", default="4096,32768,65536,100000")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--max-new", type=int, default=500)
    p.add_argument("--e2e-length", type=int, default=32768)
    p.add_argument("--e2e-new", type=int, default=300)
    p.add_argument("--server-log", help="SGLang log for the startup memory breakdown")
    p.add_argument("--results", type=Path, default=ROOT / "results" / "perf")
    args = p.parse_args()
    base = args.base_url.rstrip("/")
    lengths = [int(x) for x in args.lengths.split(",") if x]

    sampler = GpuSampler()
    client = httpx.Client()
    server = client.get(f"{base}/server_info", timeout=10).raise_for_status().json()
    memory = dict(static_reservation_gib=round(sampler.used_gib(), 6))
    if args.server_log:
        memory.update(parse_server_log(args.server_log))
    sampler.thread.start()

    # Warm up kernels and CUDA graphs so the first timed run is not an outlier.
    flush(client, base)
    generate(client, base, tokens(0, 512), 16, sampler)

    rows = []
    for length in lengths:
        context = tokens(length, length - QUESTION)
        cold, cached = [], []
        sampler.reset_peak()
        for run in range(args.runs):
            flush(client, base)
            cold.append(generate(client, base, context + tokens(1, QUESTION), args.max_new, sampler))
            # The default mamba radix strategy (no_buffer) saves recurrent state only where a
            # request ends, so cache the context on its own before asking a new question.
            generate(client, base, context, 1, sampler)
            cached.append(generate(client, base, context + tokens(2 + run, QUESTION), 1, sampler))
        itl = [x for r in cold for x in r["itl_s"]]
        rows.append(
            dict(
                input_tokens=length,
                runs=args.runs,
                ttft_cold_s=summarize(cold, "ttft_s"),
                ttft_cached_s=summarize(cached, "ttft_s"),
                cached_tokens=summarize(cached, "cached_tokens"),
                decode_tps=summarize(cold, "decode_tps"),
                itl_p50_ms=round(1e3 * pct(itl, 50), 3),
                itl_p95_ms=round(1e3 * pct(itl, 95), 3),
                tokens_per_j=summarize(cold, "tokens_per_j"),
                peak_gpu_gib=round(sampler.peak_gib(), 6),
                multi_token_chunks=sum(r["multi_token_chunks"] for r in cold),
            )
        )
        add_memory_metrics(memory, rows[-1])
        print(json.dumps(rows[-1]), flush=True)

    e2e = []
    if args.e2e_length:
        context = tokens(args.e2e_length, args.e2e_length - QUESTION)
        for _ in range(args.runs):
            flush(client, base)
            e2e.append(generate(client, base, context + tokens(1, QUESTION), args.e2e_new, sampler))

    result = dict(
        label=args.label,
        timestamp=datetime.now(timezone.utc).isoformat(),
        server={k: server.get(k) for k in ("model_path", "quantization", "kv_cache_dtype",
                                            "max_total_tokens", "max_mamba_cache_size",
                                            "mem_fraction_static", "context_length", "version")},
        hardware=sampler.info(),
        settings=dict(runs=args.runs, max_new=args.max_new, question_tokens=QUESTION,
                      e2e_length=args.e2e_length, e2e_new=args.e2e_new),
        memory=memory,
        rows=rows,
        e2e=dict(input_tokens=args.e2e_length, output_tokens=args.e2e_new,
                 median_s=summarize(e2e, "e2e_s")) if e2e else None,
    )
    out = args.results / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("memory", "e2e")}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
