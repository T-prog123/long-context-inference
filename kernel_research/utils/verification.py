"""Trace identity and numerical checks. Offline functions use only the standard library."""

import gzip
import json
import math
import re
from pathlib import Path


def kernel_events(path):
    """Stream Chrome trace events. The largest saved profile expands to hundreds of MB."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    decoder = json.JSONDecoder()
    with opener(path, "rt", encoding="utf-8") as f:
        buf = f.read(1 << 20)
        start = re.search(r'"traceEvents"\s*:\s*\[', buf)
        if not start:
            raise ValueError(f"{path}: missing Chrome traceEvents header")
        pos = start.end()
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                event, pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                more = f.read(1 << 20)
                if not more or len(buf) - pos > 32 << 20:
                    raise ValueError(f"{path}: truncated or malformed trace event")
                buf, pos = buf[pos:] + more, 0
                continue
            if event.get("cat") == "kernel" and event.get("ph") == "X":
                yield event


def fingerprint(event):
    args = event["args"]
    return dict(name=event["name"], grid=args.get("grid"), block=args.get("block"),
                shared_bytes=args.get("shared memory"))


def verify_identity(expected, observed):
    """Require the full ordered sequence, including repeats and split-KV merges."""
    errors = []
    if len(expected) != len(observed):
        errors.append(f"launch count: expected {len(expected)}, saw {len(observed)}")
    for i, (want, got) in enumerate(zip(expected, observed), 1):
        for key in ("name", "grid", "block", "shared_bytes"):
            a, b = want[key], got.get(key)
            if key == "name" and b is not None:
                # Compiler whitespace in template lists isn't part of the signature.
                a, b = re.sub(r"\s+", "", a), re.sub(r"\s+", "", b)
            if a != b:
                errors.append(f"launch {i} {key}: expected {a}, saw {b}")
    return errors


def summarize_timing(measured_us, reference_us, tolerance_pct):
    if not (math.isfinite(measured_us) and measured_us > 0 and reference_us > 0):
        raise ValueError("Invalid kernel timing")
    delta = 100 * (measured_us / reference_us - 1)
    return dict(median_us=measured_us, reference_us=reference_us,
                delta_pct=round(delta, 2), warning=abs(delta) > tolerance_pct)


def compare_output(output, reference):
    """Compare every output value to FP32, limiting intermediate memory."""
    import torch

    if output.dtype != torch.bfloat16 or output.shape != reference.shape:
        raise ValueError(f"Expected BF16 {reference.shape}, got {output.dtype} {output.shape}")
    # Rows may have very different magnitudes, especially in causal attention.
    # Check relative L2 per output vector and a global peak-relative error.
    cols = output.shape[-1]
    result = output.reshape(-1, cols)
    ref = reference.reshape(-1, cols)
    maxima = torch.zeros(3, device=output.device)
    for begin in range(0, len(ref), 512):
        target = ref[begin:begin + 512].float()
        diff = result[begin:begin + 512].float() - target
        rel = torch.linalg.vector_norm(diff, dim=1) / torch.linalg.vector_norm(
            target, dim=1
        ).clamp_min(1e-12)
        maxima = torch.maximum(maxima, torch.stack([
            rel.amax(), diff.abs().amax(), target.abs().amax()
        ]))
    worst_row, max_abs, scale = maxima.tolist()
    if not all(map(math.isfinite, (worst_row, max_abs, scale))):
        raise ValueError("Non-finite reference or output")
    peak_relative = max_abs / max(scale, 1e-12)
    return dict(max_row_rel_l2=worst_row, max_abs=max_abs, peak_relative=peak_relative,
                passed=worst_row <= 0.02 and peak_relative <= 0.03)
