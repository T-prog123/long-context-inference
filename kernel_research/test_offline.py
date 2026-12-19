"""Run with python kernel_research/test_offline.py. No CUDA, SGLang or network."""

import collections
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from comparison_cases import all_cases, layout_cases, result_key
from run_baselines import REFERENCE
from utils.benchmark import check_run
from utils.verification import (
    compare_output, fingerprint, kernel_events, summarize_timing, verify_identity,
)

try:
    import torch
except ImportError:
    torch = None


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads(REFERENCE.read_text(encoding="utf-8"))

    def test_inventory(self):
        cases = self.ref["cases"]
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        self.assertEqual(collections.Counter(c["kernel"] for c in cases),
                         dict(K1=10, K3=5, K5=25, K6=2, K7=1))
        for case in cases:
            self.assertTrue(case["reference_us"] > 0)
            self.assertGreater(case["observations"], 0)
            for tag in case["launches"]:
                self.assertIn(tag, self.ref["signatures"])
        by_id = {c["id"]: c for c in cases}
        self.assertEqual(by_id["K5-100000"]["q_len"], 1696)
        self.assertEqual(by_id["K1-4096x4096x24576"]["launches"], ["K1"] * 4)
        self.assertEqual(by_id["K1-1792x4096x24576"]["launches"], ["K1"] * 2)
        self.assertEqual(by_id["K6-100001"]["launches"], ["K6", "K6_merge"])
        self.assertEqual(by_id["K7-head"]["n"], 248320)

    def test_v1_comparison_coverage(self):
        cases = all_cases(self.ref)
        by_id = {c["id"]: c for c in cases}
        self.assertEqual(len(by_id), len(cases))
        for original in self.ref["cases"]:
            self.assertEqual(by_id[original["id"]], original)
        self.assertEqual(collections.Counter(c["kernel"] for c in cases),
                         dict(K1=10, K2=2, K3=5, K4=1, K5=25, K6=50, K7=1))
        self.assertEqual({c["kv_len"] for c in cases if c["kernel"] == "K6"},
                         set(range(4097, 4122)) | set(range(100001, 100026)))
        self.assertEqual(by_id["K2-1792x4096x64"]["m"], 1792)
        jobs = list(layout_cases(cases))
        self.assertEqual(len(jobs), 169)
        self.assertEqual(len(set(map(result_key, jobs))), len(jobs))
        for case in cases:
            layouts = {j.get("page_layout") for j in jobs if j["id"] == case["id"]}
            self.assertEqual(layouts, {"non-shuffled", "shuffled"}
                             if case["kernel"] in ("K5", "K6") else {None})

    def test_launch_accounting(self):
        # Each grouped sample must account for exactly its original GPU launches.
        samples = collections.Counter()
        for case in self.ref["cases"]:
            for name in case["launches"]:
                samples[name] += case["observations"]
        raw = collections.Counter()
        for trace in self.ref["traces"].values():
            raw.update(trace["launches"])
        self.assertEqual(dict(samples), {key: raw[key] for key in samples})
        self.assertEqual(sum(sum(t["launches"].values()) for t in self.ref["traces"].values()), 44022)

    def test_identity_rejects_mismatches(self):
        k6, merge = [self.ref["signatures"][k] for k in ("K6", "K6_merge")]
        self.assertEqual(verify_identity([k6, merge], [k6, merge]), [])
        for bad in ([], [k6], [merge, k6], [k6, merge, merge]):
            self.assertTrue(verify_identity([k6, merge], bad))
        for field in ("name", "grid", "block", "shared_bytes"):
            self.assertTrue(verify_identity([k6], [dict(k6, **{field: "wrong"})]))

    def test_chrome_json_and_gzip_across_buffer_boundary(self):
        gpu = dict(name="test", cat="kernel", ph="X", ts=1, dur=12,
                   args={"grid": [1, 1, 1], "block": [32, 1, 1], "shared memory": 0})
        data = json.dumps({"traceEvents": [{"cat": "cpu_op", "name": "a" * 1048576}, gpu]})
        with tempfile.TemporaryDirectory() as tmp:
            for name, opener in (("x.json", open), ("x.json.gz", gzip.open)):
                path = Path(tmp) / name
                with opener(path, "wt", encoding="utf-8") as f:
                    f.write(data)
                event, = kernel_events(path)
                self.assertEqual(fingerprint(event)["shared_bytes"], 0)
            broken = Path(tmp) / "broken.json"
            broken.write_text(data[:-3])
            with self.assertRaises(ValueError):
                list(kernel_events(broken))

    def test_timing_warning_is_two_sided(self):
        self.assertFalse(summarize_timing(23.41, 23.02, 25)["warning"])
        for us in (12, 45):
            self.assertTrue(summarize_timing(us, 23.02, 25)["warning"])

    def test_independent_check_failures(self):
        launches = [self.ref["signatures"]["K7"]]
        with patch("utils.benchmark.profile_once", return_value=launches):
            def broken_reference():
                raise ValueError("bad output")

            result = check_run(None, None, launches, None, broken_reference)
            self.assertFalse(result["passed"])
            self.assertEqual(result["observed"], launches)
            self.assertEqual(result["identity_errors"], [])
            self.assertIn("bad output", result["numerical"]["error"])
        with patch("utils.benchmark.profile_once", side_effect=RuntimeError("no CUPTI")), \
                patch("utils.benchmark.compare_output", return_value={"passed": True}):
            result = check_run(None, None, launches, None, lambda: None)
            self.assertFalse(result["passed"])
            self.assertIn("no CUPTI", result["identity_errors"][0])
            self.assertTrue(result["numerical"]["passed"])


@unittest.skipIf(torch is None, "optional CPU PyTorch tests")
class TestNumerics(unittest.TestCase):
    def test_shuffled_kv_preserves_logical_tokens(self):
        from baselines.flashinfer_attention import page_ids

        torch.manual_seed(42)
        k = torch.arange(24).reshape(12, 2, 1)
        v = k + 100
        seq = page_ids(k, v, 10, "non-shuffled")
        self.assertEqual(seq.tolist(), list(range(1, 11)))
        pools = (k.clone(), v.clone())
        ids = page_ids(*pools, 10, "shuffled")
        self.assertEqual(ids.dtype, torch.int32)
        self.assertFalse(torch.equal(ids, seq))
        self.assertTrue(torch.equal(ids.sort().values, seq))
        for actual, original in zip(pools, (k, v)):
            torch.testing.assert_close(actual[ids], original[seq])
            torch.testing.assert_close(actual[[0, 11]], original[[0, 11]])

    def test_attention_prefill_and_decode(self):
        from baselines.flashinfer_attention import reference_attention

        torch.manual_seed(42)
        k, v = [torch.randn(12, 2, 8, dtype=torch.bfloat16) for _ in range(2)]
        ids = torch.tensor([6, 3, 5, 2, 9, 1, 7], dtype=torch.int32)
        for nq in (1, 5, 7):
            q = torch.randn(nq, 8, 8, dtype=torch.bfloat16)
            actual = reference_attention(q, k, v, ids, chunk=2)
            # Direct head-by-head calculation on a nonsequential page table.
            for i in range(nq):
                pages = ids[:len(ids) - nq + i + 1]
                for h in range(8):
                    score = k[pages, h // 4].float() @ q[i, h].float() / (8 ** 0.5)
                    want = score.softmax(0) @ v[pages, h // 4].float()
                    torch.testing.assert_close(actual[i, h], want)

    def test_head_and_numerical_rejection(self):
        from baselines.lm_head import reference_mm

        x = torch.randn(1, 16, dtype=torch.bfloat16)
        w = torch.randn(31, 16, dtype=torch.bfloat16)
        ref = reference_mm(x, w, rows=7)
        torch.testing.assert_close(ref, x.float() @ w.float().T)
        self.assertTrue(compare_output(ref.bfloat16(), ref)["passed"])
        self.assertFalse(compare_output(torch.zeros_like(ref).bfloat16(), ref)["passed"])
        with self.assertRaises(ValueError):
            compare_output(ref, ref)
        with self.assertRaises(ValueError):
            compare_output(ref.bfloat16().fill_(float("nan")), ref)


if __name__ == "__main__":
    unittest.main()
