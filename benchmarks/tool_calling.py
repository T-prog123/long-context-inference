"""BFCL v3 multiple-choice tool selection. Local strict grader, no tools executed."""

import argparse
import hashlib
import json
from pathlib import Path

import httpx
from jsonschema import Draft7Validator

REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
URL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard"
DATA = Path(__file__).resolve().parent / "data" / "bfcl"
HASHES = {
    "BFCL_v3_multiple.json": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "possible_answer/BFCL_v3_multiple.json": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
}
SETTINGS = dict(temperature=0, max_tokens=512, tool_choice="auto",
                chat_template_kwargs={"enable_thinking": False})


def load_file(name, download):
    path = DATA / name
    if download and not path.exists():
        response = httpx.get(f"{URL}/resolve/{REVISION}/{name}", follow_redirects=True, timeout=60)
        raw = response.raise_for_status().content
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(f"BFCL checksum mismatch: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return {row["id"]: row for row in map(json.loads, raw.splitlines())}


def schema(spec):
    """Translate BFCL's Python types to the JSON Schema subset used by these items."""
    result = {k: v for k, v in spec.items() if k != "optional"}
    kind = spec["type"]
    result["type"] = {"dict": "object", "tuple": "array", "float": "number"}.get(kind, kind)
    if "properties" in spec:
        result["properties"] = {k: schema(v) for k, v in spec["properties"].items()}
        result["additionalProperties"] = False
    if "items" in spec:
        result["items"] = schema(spec["items"])
    return result


def examples(download=False):
    questions, answers = [load_file(name, download) for name in HASHES]
    for i in range(100):
        key = f"multiple_{i}"
        question = questions[key]
        messages, = question["question"]
        truth, = answers[key]["ground_truth"]
        (name, expected), = truth.items()
        tools = []
        for fn in question["function"]:
            # The OpenAI tool-name alphabet excludes periods.
            function = dict(fn, name=fn["name"].replace(".", "_"), parameters=schema(fn["parameters"]))
            tools.append(dict(type="function", function=function))
        names = {t["function"]["name"] for t in tools}
        target = name.replace(".", "_")
        if len(names) != len(tools) or target not in names:
            raise ValueError(f"Ambiguous tool names for {key}")
        yield dict(id=key, messages=messages, tools=tools, target=target, expected=expected)


def matches(args, expected):
    # BFCL lists acceptable alternatives for each field. "" allows omission.
    if not isinstance(args, dict) or args.keys() - expected.keys():
        return False
    for key, choices in expected.items():
        if key not in args:
            if "" not in choices:
                return False
        elif not any(matches(args[key], v) if isinstance(v, dict) else args[key] == v
                     for v in choices if v != ""):
            return False
    return True


def reject_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def grade(item, calls):
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in item["tools"]}
    invalid_name = malformed = correct = False
    for call in calls:
        fn = call.get("function") or {}
        name = fn.get("name")
        invalid_name |= name not in schemas
        try:
            args = json.loads(fn.get("arguments"), parse_constant=reject_constant)
        except (ValueError, TypeError):
            malformed = True
            continue
        if not isinstance(args, dict) or (name in schemas and not Draft7Validator(schemas[name]).is_valid(args)):
            malformed = True
            continue
        correct = len(calls) == 1 and name == item["target"] and matches(args, item["expected"])
    return dict(correct=correct, invalid_name=invalid_name, malformed_arguments=malformed,
                missing_call=not calls, multiple_calls=len(calls) > 1)


def evaluate(client, items, model, out, baseline=None):
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    with (out / "predictions.jsonl").open("x", encoding="utf-8") as log:
        for item in items:
            response = client.post("/chat/completions", json=dict(
                model=model, messages=item["messages"], tools=item["tools"], **SETTINGS))
            choice = response.raise_for_status().json()["choices"][0]
            if choice["finish_reason"] in ("error", "abort"):
                raise RuntimeError(f"Server failed on {item['id']}: {choice}")
            score = grade(item, choice["message"].get("tool_calls") or [])
            score["truncated"] = choice["finish_reason"] == "length"
            if score["truncated"]:
                score["correct"] = False
            scores.append(score)
            print(json.dumps(dict(id=item["id"], target=item["target"], expected=item["expected"],
                                  prediction=choice, score=score)), file=log, flush=True)

    counts = {k: sum(s[k] for s in scores) for k in scores[0]}
    rates = {k: 100 * v / len(scores) for k, v in counts.items()}
    result = dict(model=model, revision=REVISION, hashes=HASHES, settings=SETTINGS,
                  samples=len(scores), counts=counts, rates_pct=rates)
    if baseline:
        ref = json.loads(baseline.read_text())
        if any(result[k] != ref[k] for k in ("hashes", "samples", "settings")):
            raise ValueError("BF16 reference used different inputs or settings")
        result["accuracy_delta_pp"] = rates["correct"] - ref["rates_pct"]["correct"]
    print(model, rates, "delta vs BF16 (pp)", result.get("accuracy_delta_pp", "reference"))
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--model")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    args = parser.parse_args()
    items = list(examples(download=args.action == "prepare"))
    if args.action == "prepare":
        print(f"Verified {len(items)} BFCL examples at {REVISION}")
    else:
        if not args.model or not args.results:
            parser.error("run requires --model and --results")
        with httpx.Client(base_url=args.base_url, timeout=180, trust_env=False) as client:
            evaluate(client, items, args.model, args.results, args.baseline)
