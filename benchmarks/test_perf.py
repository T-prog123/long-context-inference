"""Offline tests for memory accounting. No GPU or server required."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from convert_perf import convert
from perf import GpuSampler, add_memory_metrics, parse_server_log


class MemoryTests(unittest.TestCase):
    def test_nvml_bytes(self):
        nvml = Mock()
        nvml.nvmlDeviceGetMemoryInfo.return_value.used = 16 * 1024**3
        with patch.dict(sys.modules, pynvml=nvml):
            sampler = GpuSampler()
            self.assertEqual(sampler.used_gib(), 16)
            sampler.peak = 15 * 1024**3
            self.assertEqual(sampler.peak_gib(), 15)

    def test_sglang_log_and_legacy_report_agree(self):
        log = """server_args=old
Load weight end. mem usage=17.62 GB
server_args=current
Load weight end. mem usage=8.11 GB
Mamba Cache is allocated. max_mamba_cache_size: 8, conv_state size: 0.01GB, ssm_state size: 0.42GB
KV Cache is allocated. dtype: torch.bfloat16, #tokens: 102400, K size: 1.56 GB, V size: 1.56 GB
Capture target prefill CUDA graph end. mem usage=0.99 GB
Capture target decode CUDA graph end. mem usage=0.02 GB
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            path.write_text(log)
            memory = parse_server_log(path)
        row = dict(input_tokens=100000, decode_tps=144.7821, peak_gpu_gib=15.283935)
        add_memory_metrics(memory, row)
        self.assertEqual(row["other_overhead_gib"], 2.613935)
        self.assertEqual(row["bandwidth_util_pct"], 96.8)

        report = convert(dict(
            memory=dict(static_reservation_gb=16.411, weights_gb=8.11, kv_cache_gb=3.12,
                        kv_tokens=102400, kv_dtype="torch.bfloat16", mamba_slots=8,
                        recurrent_state_gb=0.43, cuda_graphs_gb=1.01),
            rows=[dict(input_tokens=100000, decode_tps=144.7821, peak_gpu_gb=16.411,
                       bandwidth_util_pct=90.1)],
        ))
        self.assertEqual(report["memory"], dict(memory, static_reservation_gib=15.283935))
        self.assertEqual(report["rows"], [row])
        with self.assertRaises(ValueError):
            convert(report)

    def test_no_log_and_partial_log(self):
        row = dict(input_tokens=4096, decode_tps=206.9844, peak_gpu_gib=15.28)
        add_memory_metrics({}, row)
        self.assertNotIn("bandwidth_util_pct", row)
        add_memory_metrics(dict(weights_gib=8.11, kv_cache_gib=3.12, kv_tokens=102400), row)
        self.assertNotIn("other_overhead_gib", row)
        self.assertEqual(row["bandwidth_util_pct"], 102.1)


if __name__ == "__main__":
    unittest.main()
