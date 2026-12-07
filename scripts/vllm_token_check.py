"""Capture actual output token IDs from a vLLM OpenAI-compatible server."""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from optimizer.experiments import digest, save_json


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
    args = parser.parse_args()
    if args.output.resolve() == args.workload.resolve():
        parser.error("The output path must differ from the input workload")
    try:
        result = capture(args)
        save_json(args.output, result)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    errors = sum("error" in record for record in result["records"])
    print(f"Captured {len(result['records'])} requests with {errors} errors: {args.output}")
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())
