"""Public request contract without model downloads or GPU dependencies."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from engine.generation import generate_request
from engine.speculation import DecodeResult


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.runtime = SimpleNamespace(
            tokenizer=SimpleNamespace(decode=lambda ids, **kw: str(ids)),
            target=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[9, 10])))

    def test_ordinary_and_builtin_preserve_tokens_and_stop_reason(self):
        for mode in ("ordinary", "builtin"):
            with patch("engine.generation.generate", return_value=[2, 9]) as generate:
                result = generate_request(self.runtime, {}, None, mode=mode)
                self.assertEqual(result["token_ids"], [2, 9])
                self.assertEqual(result["stop_reason"], "eos")
                self.assertEqual(result["rounds"], [])
                self.assertEqual(result["text"], "[2, 9]")
                self.assertEqual(generate.call_args.kwargs["assisted"], mode == "builtin")

    def test_custom_events_are_preserved(self):
        decoded = DecodeResult([3], [{"accepted_tokens": 0}], "length")
        for mode, function in (("manual", "engine.full_cache_session.generate_manual"),
                               ("adaptive", "optimizer.generation.run")):
            policy = object() if mode == "adaptive" else None
            with patch(function, return_value=decoded):
                result = generate_request(self.runtime, {}, None, mode=mode, policy=policy)
                self.assertEqual(result["rounds"], decoded.rounds)
                self.assertEqual(result["stop_reason"], "length")

    def test_invalid_routing_is_rejected_before_model_execution(self):
        for kwargs in ({"mode": "unknown"}, {"mode": "adaptive"}, {"policy": object()}):
            with self.assertRaises(ValueError):
                generate_request(self.runtime, {}, None, **kwargs)
