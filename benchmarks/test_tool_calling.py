"""CPU-only tests. Run tool_calling.py prepare once before this file."""

import json
from pathlib import Path
import tempfile
import unittest

import httpx
from jsonschema import Draft7Validator

import tool_calling as tools


def reference(values):
    """Choose one allowed value per field and omit optional arguments."""
    return {k: reference(v[0]) if isinstance(v[0], dict) else v[0]
            for k, v in values.items() if "" not in v}


def call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = list(tools.examples())

    def test_reference_calls(self):
        self.assertEqual(len(self.items), 100)
        for item in self.items:
            with self.subTest(item=item["id"]):
                for tool in item["tools"]:
                    Draft7Validator.check_schema(tool["function"]["parameters"])
                args = json.dumps(reference(item["expected"]))
                self.assertTrue(tools.grade(item, [call(item["target"], args)])["correct"])

    def test_error_rates(self):
        item = self.items[0]
        name = item["target"]
        good = call(name, '{"side1":5,"side2":4,"side3":3}')
        self.assertTrue(tools.grade(item, [])["missing_call"])
        self.assertFalse(tools.grade(item, [good, good])["correct"])
        self.assertTrue(tools.grade(item, [call("unknown", "{}")])["invalid_name"])
        for args in ["{", "[]", "{}", '{"side1":true,"side2":4,"side3":3}',
                     '{"side1":5,"side2":4,"side3":3,"extra":1}']:
            self.assertTrue(tools.grade(item, [call(name, args)])["malformed_arguments"])
        for wrong in [call(name, '{"side1":6,"side2":4,"side3":3}'),
                      call("circle_properties_get", '{"radius":5}')]:
            result = tools.grade(item, [wrong])
            self.assertFalse(result["correct"] or result["invalid_name"] or result["malformed_arguments"])

    def test_reports(self):
        def reply(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            body = json.loads(request.content)
            self.assertEqual(body["tools"], self.items[0]["tools"])
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            self.assertNotIn("expected", body)
            calls = [call(self.items[0]["target"], '{"side1":5,"side2":4,"side3":3}')]
            if body["model"] == "candidate":
                calls = []
            choice = dict(finish_reason="stop", message=dict(tool_calls=calls))
            return httpx.Response(200, json=dict(choices=[choice]))

        with tempfile.TemporaryDirectory() as tmp, httpx.Client(
            base_url="http://localhost/v1", transport=httpx.MockTransport(reply)
        ) as client:
            base = Path(tmp) / "base"
            other = Path(tmp) / "other"
            tools.evaluate(client, self.items[:1], "base", base)
            tools.evaluate(client, self.items[:1], "candidate", other, base / "summary.json")
            summary = json.loads((other / "summary.json").read_text())
            self.assertEqual(summary["accuracy_delta_pp"], -100)
            self.assertEqual(summary["rates_pct"]["missing_call"], 100)
            self.assertEqual(json.loads((other / "predictions.jsonl").read_text())["id"], "multiple_0")


if __name__ == "__main__":
    unittest.main()
