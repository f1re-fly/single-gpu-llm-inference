import unittest
from optimizer.query_history import HistorySelector, retained_indices
from optimizer.cache import keep_indices


class QueryHistoryTests(unittest.TestCase):
    def test_relevant_history_survives_a_rolling_window(self):
        ids = [0]*96
        ids[6:10] = [81,82,83,84]
        chosen = HistorySelector((81,82),block=4).plan(ids,24,2)
        self.assertEqual(chosen,frozenset(range(6,10)))
        positions = list(range(len(ids)))
        for end in range(96,110):
            idx = retained_indices(positions,24,2,chosen)
            kept = [positions[i] for i in idx]
            self.assertEqual(len(kept),24)
            self.assertEqual(kept,sorted(set(kept)))
            self.assertTrue({0,1,*chosen}.issubset(kept))
            self.assertEqual(kept[-1],end-1)
            positions = kept+[end]

    def test_uniform_matches_quota_without_preferring_the_query(self):
        ids=list(range(256))
        lexical=HistorySelector((4,5,6),block=4).plan(ids,32,4)
        uniform=HistorySelector((4,5,6),mode="uniform",block=4).plan(ids,32,4)
        self.assertEqual(len(lexical),len(uniform))
        self.assertNotEqual(lexical,uniform)

    def test_no_signal_or_short_prompt_keeps_original_policy(self):
        selector=HistorySelector((1000,),block=4)
        self.assertFalse(selector.plan(list(range(100)),32,4))
        self.assertFalse(selector.plan(list(range(20)),32,4))
        self.assertEqual(retained_indices(list(range(100)),32,4,set()),
                         keep_indices(list(range(100)),32,4))

    def test_real_qwen_outputs_and_kv_bound(self):
        try:
            import torch
            from transformers import Qwen2Config,Qwen2ForCausalLM
        except ImportError:
            self.skipTest("Requires the cloud torch/transformers environment")
        from types import SimpleNamespace
        from engine.generation import generate_ordinary
        from optimizer.generation import run
        from optimizer.policy import Policy
        torch.manual_seed(109)
        cfg=Qwen2Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                        num_attention_heads=2,num_key_value_heads=1,use_sliding_window=False,
                        sliding_window=None,bos_token_id=1,eos_token_id=None,pad_token_id=0)
        cfg._attn_implementation="sdpa"
        rt=SimpleNamespace(target=Qwen2ForCausalLM(cfg).eval(),draft=Qwen2ForCausalLM(cfg).eval(),
                           tokenizer=SimpleNamespace(pad_token_id=0),device="cpu")
        ids=[1,2,45,46]+[5,7,8,9]*20
        inputs={"input_ids":torch.tensor([ids]),"attention_mask":torch.ones((1,len(ids)),dtype=torch.long)}
        config=SimpleNamespace(max_new_tokens=12,num_assistant_tokens=2)
        reference=generate_ordinary(rt,inputs,config)
        for mode in ("uniform","query"):
            selector=HistorySelector((45,46),mode=mode,block=4)
            result=run(rt,inputs,config,Policy("fixed",24,2,[24],[2]),selector=selector,sinks=2)
            self.assertEqual(result.token_ids,reference)
            self.assertTrue(all(r["planned_history_positions"] and r["retained_positions"]<=24 for r in result.rounds))
