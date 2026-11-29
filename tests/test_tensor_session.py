"""Tiny random Qwen tests: no downloads; skipped without torch/transformers."""

import unittest
from types import SimpleNamespace

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    HAS_MODELS = True
except ImportError:
    HAS_MODELS = False

from engine.full_cache_session import generate_manual
from engine.generation import generate_ordinary


@unittest.skipUnless(HAS_MODELS, "Requires torch and transformers; run in cloud environment")
class TensorSessionTests(unittest.TestCase):
    def build(self, same_draft=False):
        torch.manual_seed(17)
        model_config = Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=256, use_sliding_window=False,
            sliding_window=None, bos_token_id=1, eos_token_id=31, pad_token_id=0,
            attention_dropout=0.0,
        )
        model_config._attn_implementation = "eager"
        target = Qwen2ForCausalLM(model_config).eval()
        draft = target if same_draft else Qwen2ForCausalLM(model_config).eval()
        target.generation_config.repetition_penalty = 1.1
        draft.generation_config.repetition_penalty = 1.1
        runtime = SimpleNamespace(target=target, draft=draft,
                                  tokenizer=SimpleNamespace(pad_token_id=0))
        inputs = {"input_ids": torch.tensor([[1, 5, 5, 7]]),
                  "attention_mask": torch.ones((1, 4), dtype=torch.long)}
        config = SimpleNamespace(max_new_tokens=13, num_assistant_tokens=4)
        return runtime, inputs, config

    def test_real_cache_with_different_models_and_penalty(self):
        runtime, inputs, config = self.build()
        expected = generate_ordinary(runtime, inputs, config)
        for k in (1, 4, 8):
            with self.subTest(k=k):
                result = generate_manual(runtime, inputs, config, k=k)
                self.assertEqual(result.token_ids, expected)

    def test_real_cache_all_acceptance(self):
        runtime, inputs, config = self.build(same_draft=True)
        expected = generate_ordinary(runtime, inputs, config)
        result = generate_manual(runtime, inputs, config, k=4)
        self.assertEqual(result.token_ids, expected)
        self.assertTrue(all(r["accepted_tokens"] == r["candidate_tokens"] for r in result.rounds))


if __name__ == "__main__":
    unittest.main()
