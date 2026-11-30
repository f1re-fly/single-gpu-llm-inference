"""Real small Qwen tensor tests, CPU capable, no weight downloads."""

import unittest
from types import SimpleNamespace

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

    def test_rebuild_preserves_old_state_and_restores_logical_positions(self):
        runtime = self.build()
        prefix = [1, 3, 5, 7, 9, 11, 13, 15]
        small = DraftCache(runtime.draft, 3, 1); small.prefill(prefix)
        old_positions = list(small.positions)
        large, rebuilt = switch_budget(small, prefix, 6)
        self.assertTrue(rebuilt)
        self.assertEqual(small.positions, old_positions)
        self.assertEqual(large.cached_length, len(prefix) - 1)
        self.assertEqual(len(large.positions), 6)
        same, rebuilt = switch_budget(large, prefix, 2)
        self.assertIs(same, large); self.assertFalse(rebuilt)
        self.assertEqual(len(same.positions), 2)

    def test_compressed_decode_and_forced_budget_changes_match_target(self):
        runtime = self.build("sdpa")
        ids = [1, 5, 5, 7, 9, 11, 13, 15, 17]
        inputs = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}
        config = SimpleNamespace(max_new_tokens=15, num_assistant_tokens=4)
        expected = generate_ordinary(runtime, inputs, config)
        class ForcedPolicy(Policy):
            def decide(self, state):
                return (3 if state["round_index"] % 2 == 0 else 6), 4, "test forced switching"
        for policy in (Policy("fixed", 3, 4, [3, 6], [4]), ForcedPolicy("joint", 3, 4, [3, 6], [4])):
            result = run(runtime, inputs, config, policy, sinks=1)
            self.assertEqual(result.token_ids, expected)
            self.assertTrue(all(r["retained_positions"] <= r["applied_B"] for r in result.rounds))
        self.assertTrue(any(r["rebuilt"] for r in result.rounds))


if __name__ == "__main__":
    unittest.main()
