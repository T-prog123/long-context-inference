"""Extra GPU correctness checks outside the stock trace buckets.

These use the same FP32 references as compare.py. There is no recorded
launch signature for these synthetic shapes, so they are not timed.
"""
from importlib import import_module

import torch

from baselines import flashinfer_attention, marlin
from compare import KERNEL_DIRS, VERSION, capture
from utils.verification import compare_output


def check(key, **params):
    module = marlin if key in ("K1", "K2") else flashinfer_attention
    case = dict(kernel=key, page_layout="shuffled", **params)
    _, reference, inputs = module.prepare(case, with_inputs=True)
    ref = reference()
    impl = import_module(f"custom.{KERNEL_DIRS[key]}.{VERSION}.kernel")
    for name, invoke in impl.candidates(*inputs):
        replay = capture(invoke)
        for _ in range(2):
            metrics = compare_output(replay(), ref)
            if not metrics["passed"]:
                raise RuntimeError((case, name, metrics))
    print(key, params, "passed", flush=True)


if __name__ == "__main__":
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise SystemExit("These checks target the RTX 5090")
    torch.manual_seed(456)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check("K1", m=65, k=4096, n=4096)
        check("K1", m=1696, k=12288, n=4096)
        check("K2", m=65, k=4096, n=64)
        check("K2", m=1696, k=4096, n=64)
        check("K5", q_len=73, kv_len=4099)
        check("K5", q_len=1, kv_len=102400)
        check("K6", q_len=1, kv_len=1)
        check("K6", q_len=1, kv_len=32769)
        check("K6", q_len=1, kv_len=102400)
