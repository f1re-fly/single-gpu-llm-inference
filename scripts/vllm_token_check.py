"""Capture and compare actual output token IDs from vLLM servers."""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from engine.comparison import first_difference
from optimizer.experiments import digest, read_json, save_json


ROUTES = {"chat": "/v1/chat/completions", "completion": "/v1/completions"}


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def load_workload(path):
    rows = []
    ids = set()
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id, prompt, output_tokens = row["id"], row["prompt"], row["output_tokens"]
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in ids:
            raise ValueError("Workload sample IDs must be nonempty and unique")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing prompt for {sample_id}")
        if type(output_tokens) is not int or output_tokens <= 0:
            raise ValueError(f"Invalid output token cap for {sample_id}")
        rows.append({"id": sample_id, "prompt": prompt, "output_tokens": output_tokens})
        ids.add(sample_id)
    if not rows:
        raise ValueError("Workload is empty")
    return rows


def request_json(url, timeout, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    api_key = os.environ.get("VLLM_API_KEY")
    if api_key:
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def parse_output(response, route):
    choices = response["choices"]
    if len(choices) != 1:
        raise ValueError("Expected exactly one completion")
    choice = choices[0]
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        raise ValueError("Output token IDs unavailable. Enable logprobs in the server configuration.")
    names = [entry["token"] for entry in logprobs["content"]] if route == "chat" else logprobs["tokens"]
    token_ids = []
    for name in names:
        match = re.fullmatch(r"token_id:([0-9]+)", name)
        if match is None:
            raise ValueError("Expected a token_id:N entry from vLLM")
        token_ids.append(int(match[1]))
    if len(token_ids) != response["usage"]["completion_tokens"]:
        raise ValueError("Token ID count differs from completion usage")
    if not isinstance(choice["finish_reason"], str) or not choice["finish_reason"]:
        raise ValueError("Missing completion finish reason")
    return {"token_ids": token_ids, "request_id": response["id"],
            "finish_reason": choice["finish_reason"], "stop_reason": choice.get("stop_reason")}


def capture(args):
    workload = load_workload(args.workload)
    base_url = args.base_url.rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("Use an HTTP or HTTPS vLLM server URL")
    version = request_json(base_url + "/version", args.timeout)["version"]
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Missing vLLM server version")
    settings = {"n": 1, "stream": False, "temperature": 0.0, "top_p": 1.0,
                "seed": args.seed, "ignore_eos": args.ignore_eos, "return_tokens_as_token_ids": True}
    if args.route == "chat":
        settings.update(logprobs=True, top_logprobs=0)
    else:
        settings["logprobs"] = 0

    def submit(job):
        repeat, row = job
        record = {"id": row["id"], "repeat": repeat}
        body = {**settings, "model": args.model, "max_tokens": row["output_tokens"]}
        if args.route == "chat":
            body["messages"] = [{"role": "user", "content": row["prompt"]}]
        else:
            body["prompt"] = row["prompt"]
        try:
            reply = request_json(base_url + ROUTES[args.route], args.timeout, body)
            return {**record, **parse_output(reply, args.route)}
        except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
            return {**record, "error": str(error)}

    jobs = ((repeat, row) for repeat in range(args.repeats) for row in workload)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        records = list(pool.map(submit, jobs))
    return {"schema": 1, "variant": args.variant,
            "protocol": {"vllm_version": version, "model": args.model, "route": args.route,
                         "workload_sha256": digest(workload), "sample_ids": [row["id"] for row in workload],
                         "concurrency": args.concurrency, "repeats": args.repeats, "request_settings": settings},
            "records": records}


def index_capture(capture_result, expected):
    records = {}
    for record in capture_result["records"]:
        key = record["id"], record["repeat"]
        if type(record["repeat"]) is not int or key not in expected or key in records:
            raise ValueError(f"Unexpected or duplicate sample/repeat in capture: {key}")
        if "error" not in record:
            tokens = record["token_ids"]
            if not isinstance(tokens, list) or any(type(token) is not int or token < 0 for token in tokens):
                raise ValueError(f"Invalid output token IDs for {key}")
            if not isinstance(record["finish_reason"], str) or not record["finish_reason"]:
                raise ValueError(f"Missing finish reason for {key}")
        records[key] = record
    return records


def compare_captures(reference, candidate):
    if reference["schema"] != 1 or candidate["schema"] != 1 or reference["protocol"] != candidate["protocol"]:
        raise ValueError("Captures must use the same vLLM version, model, workload and request settings")
    protocol = reference["protocol"]
    jobs = [(sample_id, repeat) for repeat in range(protocol["repeats"]) for sample_id in protocol["sample_ids"]]
    expected = set(jobs)
    if not jobs or len(expected) != len(jobs):
        raise ValueError("Capture plan must have nonempty, unique sample/repeat pairs")
    reference_records = index_capture(reference, expected)
    candidate_records = index_capture(candidate, expected)
    exact = 0
    issues = []
    for sample_id, repeat in jobs:
        key = sample_id, repeat
        left = reference_records.get(key)
        right = candidate_records.get(key)
        job = {"id": sample_id, "repeat": repeat}
        if left is None or right is None:
            issues.append({**job, "status": "missing", "reference_present": left is not None,
                           "candidate_present": right is not None})
        elif "error" in left or "error" in right:
            issues.append({**job, "status": "request_error", "reference_error": left.get("error"),
                           "candidate_error": right.get("error")})
        else:
            different_at = first_difference(left["token_ids"], right["token_ids"])
            left_stop = (left["finish_reason"], left.get("stop_reason"))
            right_stop = (right["finish_reason"], right.get("stop_reason"))
            if different_at is None and left_stop == right_stop:
                exact += 1
            else:
                issues.append({**job, "status": "mismatch", "first_difference": different_at,
                               "reference_request_id": left["request_id"], "candidate_request_id": right["request_id"],
                               "reference_finish": left_stop, "candidate_finish": right_stop})
    return {"reference": reference["variant"], "candidate": candidate["variant"], "protocol": protocol,
            "complete": not issues, "expected_pairs": len(jobs), "exact_pairs": exact, "issues": issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("capture", help="Capture a single server configuration")
    collect.add_argument("--workload", type=Path, required=True)
    collect.add_argument("--variant", choices=("ordinary", "native", "project"), required=True)
    collect.add_argument("--model", required=True, help="Model name served by vLLM")
    collect.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server URL without /v1")
    collect.add_argument("--route", choices=ROUTES, default="chat")
    collect.add_argument("--concurrency", type=positive_int, default=1)
    collect.add_argument("--repeats", type=positive_int, default=1)
    collect.add_argument("--seed", type=int, default=0)
    collect.add_argument("--ignore-eos", action="store_true")
    collect.add_argument("--timeout", type=positive_int, default=180)
    collect.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare", help="Compare two paired captures")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = (args.workload,) if args.command == "capture" else (args.reference, args.candidate)
    if any(args.output.resolve() == source.resolve() for source in inputs):
        parser.error("The output path must differ from input paths")
    try:
        if args.command == "capture":
            result = capture(args)
        else:
            result = compare_captures(read_json(args.reference), read_json(args.candidate))
        save_json(args.output, result)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.command == "compare":
        print(f"Matched {result['exact_pairs']}/{result['expected_pairs']} pairs: {args.output}")
        return int(not result["complete"])
    errors = sum("error" in record for record in result["records"])
    print(f"Captured {len(result['records'])} requests with {errors} errors: {args.output}")
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())
