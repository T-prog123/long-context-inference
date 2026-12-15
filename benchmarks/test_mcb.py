"""Offline integration tests. Run after mcb.py prepare."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import httpx

import mcb


class TestMCB(unittest.TestCase):
    def test_short_window(self):
        with patch(
            "httpx.get",
            return_value=httpx.Response(
                200,
                json={"data": [{"id": mcb.MODEL, "max_model_len": 100000}]},
                request=httpx.Request("GET", "http://localhost/v1/models"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "too small"):
                mcb.server_info("http://localhost/v1", mcb.MODEL)

    def test_failed_row_is_not_reported_as_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            mcb, "server_info", return_value={}
        ), patch.object(mcb, "run_row", side_effect=ValueError("request error")), redirect_stdout(
            io.StringIO()
        ):
            with self.assertRaisesRegex(ValueError, "request error"):
                mcb.run("mock", {}, "http://localhost/v1", mcb.MODEL, Path(tmp))
            summary = json.loads(next(Path(tmp).glob("*/summary.json")).read_text())
            self.assertEqual(summary["status"], "Incomplete")
            self.assertEqual(summary["rows"], [])

    def test_offline_suite(self):
        tokenizer = mcb.tokenizer_path(offline=True)
        hashes = mcb.verify(tokenizer)
        answers = {}
        for label, path, count in mcb.datasets(tokenizer):
            for i, line in enumerate(path.read_text().splitlines()):
                row = json.loads(line)
                question = row.get("question") or row["problem"]
                expected = row["expected_answer"]
                if label != "GSM8K":
                    (expected,) = expected
                # One deliberately wrong answer per row of the table.
                answers[question] = str(expected) if i else "-987654321"
        seen = []

        def send(request, **kwargs):
            route = request.url.path
            if route == "/v1/models":
                data = {"data": [{"id": mcb.MODEL, "max_model_len": 110000}]}
            elif route in ("/server_info", "/get_model_info"):
                data = {"version": "mock", "context_length": 110000}
            elif route == "/v1/chat/completions":
                body = json.loads(request.content)
                seen.append(body)
                question = body["messages"][-1]["content"]
                if question in answers:
                    text = answers[question]
                else:
                    value = next((v for q, v in answers.items() if question.endswith(q)), "unknown")
                    text = f"\\boxed{{{value}}}"
                data = {
                    "id": "offline",
                    "model": mcb.MODEL,
                    "created": 0,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": text},
                        }
                    ],
                }
            else:
                raise AssertionError(route)
            return httpx.Response(200, json=data, request=request)

        with tempfile.TemporaryDirectory() as tmp, patch("httpx.Client.send", side_effect=send):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                mcb.run(tokenizer, hashes, "http://localhost/v1", mcb.MODEL, Path(tmp))
            summary = json.loads(next(Path(tmp).glob("*/summary.json")).read_text())
            self.assertEqual(summary["status"], "Complete")
            self.assertEqual([row["correct"] for row in summary["rows"]], [19] * 4 + [149])
            self.assertEqual(len(seen), 230)
            self.assertEqual([body["max_tokens"] for body in seen], [128] * 80 + [2048] * 150)
            markdown = next(Path(tmp).glob("*/summary.md")).read_text()
            self.assertEqual(markdown.count("19/20 | 95.00%"), 4)
            self.assertIn("149/150 | 99.33%", markdown)
            for request in seen:
                self.assertEqual(request["temperature"], 0)
                self.assertIs(request["chat_template_kwargs"]["enable_thinking"], False)
            self.assertEqual(sum(1 for _ in Path(tmp).rglob("output-rs0.jsonl")), 5)


if __name__ == "__main__":
    unittest.main()
