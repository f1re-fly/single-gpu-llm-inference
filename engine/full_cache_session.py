"""Transformers 4.51 full-cache adapter for the explicit greedy loop.

Correctness-first prototype: Python prefix checks, per-position score processing,
and CPU token transfers are not suitable for claiming optimized throughput.
"""

import math


def greedy_options(model):
    config = model.generation_config
    # Sampling controls are deliberately overridden just like the baseline.
    # Reject generation constraints not implemented by the raw forward loop.
    unsupported = {
        "num_beams": 1, "num_beam_groups": 1, "num_return_sequences": 1,
        "min_length": 0, "min_new_tokens": None, "no_repeat_ngram_size": 0,
        "encoder_repetition_penalty": 1.0, "diversity_penalty": 0.0,
        "bad_words_ids": None, "force_words_ids": None, "constraints": None,
        "forced_bos_token_id": None, "forced_eos_token_id": None,
        "suppress_tokens": None, "begin_suppress_tokens": None,
        "sequence_bias": None, "exponential_decay_length_penalty": None,
        "guidance_scale": None, "watermarking_config": None,
        "token_healing": False, "stop_strings": None, "max_time": None,
    }
    for name, default in unsupported.items():
        if getattr(config, name, default) != default:
            raise ValueError(f"Unsupported generation setting {name}; do not silently change semantics")
    penalty = float(config.repetition_penalty)
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("Invalid repetition penalty")
    eos = config.eos_token_id
    return penalty, ([] if eos is None else [eos] if isinstance(eos, int) else list(eos))


class FullCacheSession:
    def __init__(self, model, *, repetition_penalty=None):
        from transformers import DynamicCache

        self.model = model
        self.device = next(model.parameters()).device
        configured, _ = greedy_options(model)
        self.penalty = configured if repetition_penalty is None else repetition_penalty
        self.cache = DynamicCache()
        self.processed_ids = []

    @property
    def cached_length(self):
        return self.cache.get_seq_length()

    def crop(self, length):
        if not 0 <= length <= self.cached_length:
            raise ValueError("Invalid cache rollback length")
        self.cache.crop(length)
        self.processed_ids = self.processed_ids[:length]

    def verify(self, prefix, candidates):
        import torch

        sequence = list(prefix) + list(candidates)
        cached = self.cached_length
        if cached != len(self.processed_ids) or sequence[:cached] != self.processed_ids:
            raise RuntimeError("Cache does not match the confirmed prefix")
        if cached >= len(prefix):
            raise RuntimeError("The final prefix token must be pending for verification")
        pending = torch.tensor([sequence[cached:]], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            output = self.model(input_ids=pending, past_key_values=self.cache,
                                use_cache=True, return_dict=True,
                                logits_to_keep=len(candidates) + 1)
            self.cache = output.past_key_values
            self.processed_ids = sequence
            # The final prompt position predicts candidate 0; the final candidate
            # position predicts the bonus token. Process each hypothetical prefix.
            scores = output.logits[0, -(len(candidates) + 1):, :].float()
            predictions = []
            for index, logits in enumerate(scores):
                if self.penalty != 1.0:
                    seen = torch.tensor(sequence[:len(prefix) + index],
                                        dtype=torch.long, device=self.device).unique()
                    values = logits.index_select(0, seen)
                    values = torch.where(values < 0, values * self.penalty, values / self.penalty)
                    logits = logits.clone()
                    logits.scatter_(0, seen, values)
                predictions.append(int(logits.argmax().item()))
        return predictions

    def predict(self, prefix):
        return self.verify(prefix, [])[0]


def generate_manual(runtime, inputs, config, *, k=None):
    from engine.speculation import run_speculative

    ids = inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("Only batch size 1 is supported")
    mask = inputs.get("attention_mask")
    if mask is not None and (mask.shape != ids.shape or not bool(mask.eq(1).all().item())):
        raise ValueError("Padded inputs are not supported by this prototype")
    _, eos = greedy_options(runtime.target)
    return run_speculative(
        ids[0].tolist(), FullCacheSession(runtime.target), FullCacheSession(runtime.draft),
        max_new_tokens=config.max_new_tokens,
        k=config.num_assistant_tokens if k is None else k, eos_ids=eos,
    )
