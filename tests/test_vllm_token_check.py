import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.vllm_token_check import capture, compare_captures, parse_output


class VllmCaptureTests(unittest.TestCase):
    def test_capture_requests_real_token_ids_and_keeps_request_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            workload = Path(directory) / "workload.jsonl"
            rows = [{"id": "public-a", "prompt": "first", "output_tokens": 4},
                    {"id": "public-b", "prompt": "second", "output_tokens": 8}]
            workload.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            args = SimpleNamespace(workload=workload, base_url="http://127.0.0.1:8000", timeout=5,
                                   variant="project", model="qwen", route="chat", seed=0,
                                   ignore_eos=False, repeats=2, concurrency=2)

            def request(url, timeout, payload=None):
                self.assertEqual(timeout, 5)
                if payload is None:
                    self.assertTrue(url.endswith("/version"))
                    return {"version": "0.8.5"}
                self.assertTrue(url.endswith("/v1/chat/completions"))
                self.assertTrue(payload["return_tokens_as_token_ids"])
                self.assertTrue(payload["logprobs"])
                self.assertEqual(payload["top_logprobs"], 0)
                if payload["messages"][0]["content"] == "second":
                    self.assertEqual(payload["max_tokens"], 8)
                    return {"choices": [{"logprobs": None}]}
                self.assertEqual(payload["max_tokens"], 4)
                return {"id": "response-id", "usage": {"completion_tokens": 1},
                        "choices": [{"finish_reason": "stop", "stop_reason": 10,
                                     "logprobs": {"content": [{"token": "token_id:10"}]}}]}

            with patch("scripts.vllm_token_check.request_json", side_effect=request):
                result = capture(args)
            self.assertEqual(result["protocol"]["vllm_version"], "0.8.5")
            self.assertEqual([(row["id"], row["repeat"]) for row in result["records"]],
                             [("public-a", 0), ("public-b", 0), ("public-a", 1), ("public-b", 1)])
            self.assertEqual(result["records"][0]["token_ids"], [10])
            self.assertIn("Output token IDs unavailable", result["records"][1]["error"])

    def test_completion_ids_must_match_reported_usage(self):
        reply = {"id": "response-id", "usage": {"completion_tokens": 2},
                 "choices": [{"finish_reason": "length", "logprobs": {"tokens": ["token_id:7", "token_id:8"]}}]}
        self.assertEqual(parse_output(reply, "completion")["token_ids"], [7, 8])
        reply["usage"]["completion_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "differs from completion usage"):
            parse_output(reply, "completion")


class VllmComparisonTests(unittest.TestCase):
    def test_reports_first_token_difference_and_retains_incomplete_pairs(self):
        protocol = {"sample_ids": ["exact", "different", "stop", "missing", "error"], "repeats": 1}
        reference = {"schema": 1, "variant": "ordinary", "protocol": protocol,
                     "records": [{"id": sample_id, "repeat": 0, "request_id": f"ordinary-{sample_id}",
                                  "finish_reason": "stop", "stop_reason": 30, "token_ids": [1, 30]}
                                 for sample_id in protocol["sample_ids"]]}
        exact, different, stop, _, _ = reference["records"]
        candidate = {"schema": 1, "variant": "project", "protocol": protocol,
                     "records": [{**different, "token_ids": [1, 2, 30]}, {**stop, "stop_reason": None}, exact,
                                 {"id": "error", "repeat": 0, "error": "Output token IDs unavailable"}]}
        result = compare_captures(reference, candidate)
        self.assertFalse(result["complete"])
        self.assertEqual((result["exact_pairs"], result["expected_pairs"]), (1, 5))
        self.assertEqual([(row["id"], row["status"]) for row in result["issues"]],
                         [("different", "mismatch"), ("stop", "mismatch"),
                          ("missing", "missing"), ("error", "request_error")])
        self.assertEqual(result["issues"][0]["first_difference"], 1)
        self.assertIsNone(result["issues"][1]["first_difference"])
        candidate["records"] = reference["records"]
        self.assertTrue(compare_captures(reference, candidate)["complete"])

    def test_rejects_different_workloads_and_duplicate_results(self):
        protocol = {"sample_ids": ["a"], "repeats": 1, "workload_sha256": "one"}
        record = {"id": "a", "repeat": 0, "request_id": "result", "finish_reason": "stop", "token_ids": [1]}
        reference = {"schema": 1, "variant": "ordinary", "protocol": protocol, "records": [record]}
        candidate = {**reference, "variant": "native", "protocol": {**protocol, "workload_sha256": "two"}}
        with self.assertRaisesRegex(ValueError, "same vLLM version, model, workload and request settings"):
            compare_captures(reference, candidate)
        with self.assertRaisesRegex(ValueError, "duplicate sample/repeat"):
            compare_captures(reference, {**candidate, "protocol": protocol, "records": [record, record]})


if __name__ == "__main__":
    unittest.main()
