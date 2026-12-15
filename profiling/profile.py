"""Capture PyTorch profiler traces of prefill and decode on a running SGLang server.

Scenarios: prefill + decode at 100K context, and decode at 4K for comparison. Uses the same
seeded synthetic prompts as benchmarks/perf.py. The server must have SGLANG_ADMIN_API_KEY set.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from perf import QUESTION, tokens  # noqa: E402

SCENARIOS = {"ctx100k": 100000, "ctx4k": 4096}
# 100K prefill runs as 25 chunks of 4,096 tokens, so 25 steps cover all of it.
STEPS = 25


def generate(client, base, ids, max_new):
    body = dict(input_ids=ids, sampling_params=dict(max_new_tokens=max_new, temperature=0, ignore_eos=True))
    return client.post(f"{base}/generate", json=body, timeout=600).raise_for_status().json()


def wait_for_traces(directory, count, timeout=300):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        traces = sorted(directory.glob("*.trace.json.gz"))
        if len(traces) >= count:
            time.sleep(5)  # let the last file finish writing
            return traces
        time.sleep(2)
    raise TimeoutError(f"only found {len(list(directory.glob('*.trace.json.gz')))} traces in {directory}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenarios", default=",".join(SCENARIOS))
    args = p.parse_args()
    base = args.base_url.rstrip("/")
    admin = {"Authorization": f"Bearer {os.environ['SGLANG_ADMIN_API_KEY']}"}
    client = httpx.Client()

    generate(client, base, tokens(0, 512), 16)  # warm-up outside any trace
    for name in args.scenarios.split(","):
        length = SCENARIOS[name]
        directory = (args.out / name).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        client.post(f"{base}/flush_cache", headers=admin, timeout=60).raise_for_status()
        client.post(
            f"{base}/start_profile",
            headers=admin,
            timeout=60,
            json=dict(
                output_dir=str(directory),
                num_steps=STEPS,
                profile_by_stage=True,
                activities=["CPU", "GPU"],
                record_shapes=True,
                profile_prefix=name,
            ),
        ).raise_for_status()
        start = time.monotonic()
        ids = tokens(length, length - QUESTION) + tokens(1, QUESTION)
        out = generate(client, base, ids, STEPS + 5)
        print(f"{name}: {out['meta_info']['prompt_tokens']} prompt tokens, "
              f"request {time.monotonic() - start:.1f} s", flush=True)
        for trace in wait_for_traces(directory, 2):
            print(f"  {trace.name}  {trace.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
