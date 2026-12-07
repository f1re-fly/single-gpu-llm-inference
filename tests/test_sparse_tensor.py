"""Real small Qwen tensor tests, CPU capable, no weight downloads."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    AVAILABLE = True
except ImportError:
    AVAILABLE = False

from optimizer.cache import DraftCache, switch_budget
from optimizer.generation import run
from optimizer.policy import Policy
from engine.generation import generate_ordinary


@unittest.skipUnless(AVAILABLE, "Requires torch/transformers; cloud verification required")
class SparseTensorTests(unittest.TestCase):
    def build(self, backend="eager"):
        torch.manual_seed(91)
        config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                            max_position_embeddings=256, use_sliding_window=False, sliding_window=None,
                            bos_token_id=1, eos_token_id=None, pad_token_id=0, attention_dropout=0.0)
        config._attn_implementation = backend
        target, draft = Qwen2ForCausalLM(config).eval(), Qwen2ForCausalLM(config).eval()
        for model in (target, draft):
            model.generation_config.repetition_penalty = 1.1
        return SimpleNamespace(target=target, draft=draft, device="cpu",
                               tokenizer=SimpleNamespace(pad_token_id=0))

    def test_sparse_multi_token_mask_matches_sequential_forward(self):
        for backend in ("eager", "sdpa"):
            runtime = self.build(backend)
            prefix = [1, 5, 7, 9, 11, 13, 15, 17]
            left, right = DraftCache(runtime.draft, 4, 1), DraftCache(runtime.draft, 4, 1)
            left.prefill(prefix); right.prefill(prefix)
            self.assertEqual(left.positions, [0, 4, 5, 6])
            with torch.inference_mode():
                left_logits = left._forward(prefix + [19])[0, -1]
                right._forward(prefix)
                right_logits = right._forward(prefix + [19])[0, -1]
            torch.testing.assert_close(left_logits, right_logits, atol=1e-5, rtol=1e-5)

    def test_long_prefill_prunes_to_budget_but_keeps_logical_positions(self):
        runtime = self.build()
        prefix = [1] + [5 + (i % 20) for i in range(39)]
        cache = DraftCache(runtime.draft, 6, 2)
        cache.prefill(prefix)
        self.assertEqual(cache.cached_length, len(prefix) - 1)
        self.assertEqual(cache.positions, [0, 1, 35, 36, 37, 38])
        self.assertEqual(cache.stats()["retained_positions"], 6)
        self.assertEqual(cache.stats()["processed_tokens"], len(prefix) - 1)
        self.assertGreater(cache.stats()["draft_kv_bytes"], 0)

    def test_rejected_suffix_rollback_then_continue_matches_fresh_prefix(self):
        runtime = self.build()
        confirmed = [1, 3, 5, 7, 9, 11, 13, 15]
        cache = DraftCache(runtime.draft, 4, 1)
        cache.prefill(confirmed)
        speculative = confirmed + [17, 19, 21]
        with torch.inference_mode():
            cache._forward(speculative)
        rollback_to = len(confirmed)
        cache.crop(rollback_to)
        self.assertEqual(cache.cached_length, rollback_to)
        self.assertTrue(all(position < rollback_to for position in cache.positions))
        continued = confirmed + [23]
        with torch.inference_mode():
            resumed_logits = cache._forward(continued)[0, -1]
            fresh = DraftCache(runtime.draft, 4, 1)
            fresh.prefill(confirmed)
            fresh_logits = fresh._forward(continued)[0, -1]
        torch.testing.assert_close(resumed_logits, fresh_logits, atol=1e-5, rtol=1e-5)

    def test_rebuild_preserves_old_state_and_restores_logical_positions(self):
        runtime = self.build()
        prefix = [1, 3, 5, 7, 9, 11, 13, 15]
        small = DraftCache(runtime.draft, 3, 1); small.prefill(prefix)
        old_positions = list(small.positions)
        large, rebuilt = switch_budget(small, prefix, 6)
        self.assertTrue(rebuilt)
        self.assertEqual(small.positions, old_positions)
        self.assertEqual(large.cached_length, len(prefix) - 1)
        self.assertEqual(large.positions, [0, 2, 3, 4, 5, 6])
        fresh = DraftCache(runtime.draft, 6, 1)
        fresh.prefill(prefix)
        torch.testing.assert_close(large._forward(prefix), fresh._forward(prefix))
        same, rebuilt = switch_budget(large, prefix + [17], 2)
        self.assertIs(same, large); self.assertFalse(rebuilt)
        self.assertEqual(len(same.positions), 2)

    def test_chunked_rebuild_matches_full_rebuild_kv_and_next_logits(self):
        prefix = [1, 3, 5, 7, 9, 11, 13, 15]
        for backend in ("eager", "sdpa"):
            with self.subTest(backend=backend):
                runtime = self.build(backend)
                old = DraftCache(runtime.draft, 3, 1)
                old.prefill(prefix)
                full, _ = switch_budget(old, prefix, 6)
                chunked, rebuilt = switch_budget(old, prefix, 6, rebuild_chunk_tokens=3)
                self.assertTrue(rebuilt)
                self.assertEqual(chunked.positions, full.positions)
                self.assertEqual(chunked.cached_length, len(prefix) - 1)
                for name in ("key_cache", "value_cache"):
                    torch.testing.assert_close(getattr(chunked.cache, name), getattr(full.cache, name),
                                               atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(chunked._forward(prefix), full._forward(prefix), atol=1e-5, rtol=1e-5)

    def test_compressed_decode_and_forced_budget_changes_match_target(self):
        runtime = self.build("sdpa")
        ids = [1, 5, 5, 7, 9, 11, 13, 15, 17]
        inputs = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}
        config = SimpleNamespace(max_new_tokens=15, num_assistant_tokens=4)
        expected = generate_ordinary(runtime, inputs, config)
        class ForcedPolicy(Policy):
            def decide(self, state):
                return (3 if state["round_index"] % 2 == 0 else 6), 4, "test forced switching"
        for policy, chunk_tokens in ((Policy("fixed", 3, 4, [3, 6], [4]), None),
                                     (ForcedPolicy("joint", 3, 4, [3, 6], [4]), None),
                                     (ForcedPolicy("joint", 3, 4, [3, 6], [4]), 3)):
            result = run(runtime, inputs, config, policy, sinks=1, rebuild_chunk_tokens=chunk_tokens)
            self.assertEqual(result.token_ids, expected)
            self.assertTrue(all(r["retained_positions"] <= r["applied_B"] for r in result.rounds))
        self.assertTrue(any((r.get("rebuild_prefill_chunks") or 0) > 1 for r in result.rounds))

    def test_real_tensors_continue_after_injected_rebuild_oom(self):
        runtime = self.build("sdpa")
        ids = [1, 5, 5, 7, 9, 11, 13, 15, 17]
        inputs = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}
        config = SimpleNamespace(max_new_tokens=10, num_assistant_tokens=2)
        expected = generate_ordinary(runtime, inputs, config)
        policy = Policy("joint", 3, 2, [3, 6], [2])
        policy.decide = lambda state: (6, 2, "forced expansion")
        real_prefill = DraftCache.prefill
        injected = False

        def fail_once_after_allocation(cache, prefix, *, chunk_tokens=None):
            nonlocal injected
            real_prefill(cache, prefix, chunk_tokens=chunk_tokens)
            if cache.budget == 6 and not injected:
                injected = True
                raise torch.OutOfMemoryError("injected after replacement allocated real tensors")

        with patch.object(DraftCache, "prefill", fail_once_after_allocation):
            result = run(runtime, inputs, config, policy, sinks=1)
        self.assertTrue(injected)
        self.assertFalse(result.rounds[0]["switch_success"])
        self.assertEqual(result.rounds[0]["applied_B"], 3)
        self.assertTrue(any(r["rebuilt"] and r["applied_B"] == 6 for r in result.rounds[1:]))
        self.assertEqual(result.token_ids, expected)


if __name__ == "__main__":
    unittest.main()
