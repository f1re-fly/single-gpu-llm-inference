"""Qwen2, Transformers 4.51.3: sparse draft KV with original RoPE positions."""

from engine.full_cache_session import greedy_options


def keep_indices(positions, budget, sinks=4):
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise ValueError("B must be positive or None")
    if type(sinks) is not int or sinks < 0:
        raise ValueError("sinks must be nonnegative")
    if budget is None or len(positions) <= budget:
        return list(range(len(positions)))
    first = min(sinks, budget)
    recent = budget - first
    return list(range(first)) + (list(range(len(positions) - recent, len(positions))) if recent else [])


class DraftCache:
    def __init__(self, model, budget=None, sinks=4, *, selector=None):
        from transformers import DynamicCache
        if budget is not None and (type(budget) is not int or budget <= 0):
            raise ValueError("Invalid cache budget")
        if getattr(model.config, "model_type", None) != "qwen2":
            raise ValueError("This adapter is validated only for Qwen2 architecture")
        self.model = model
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.penalty, _ = greedy_options(model)
        self.cache = DynamicCache()
        self.processed_ids = []
        self.positions = []
        self.budget, self.sinks = budget, sinks
        self.selector = selector
        self.anchors = frozenset()

    @property
    def cached_length(self):
        # Logical progress, NEVER the number of retained KV positions.
        return len(self.processed_ids)

    def _select(self, indices):
        import torch
        if indices == list(range(len(self.positions))):
            return
        index = torch.tensor(indices, dtype=torch.long, device=self.device)
        # Allocate first, then replace: an allocation failure leaves old cache intact.
        keys = [x.index_select(-2, index) for x in self.cache.key_cache]
        values = [x.index_select(-2, index) for x in self.cache.value_cache]
        positions = [self.positions[i] for i in indices]
        self.cache.key_cache, self.cache.value_cache = keys, values
        self.positions = positions
        self.cache._seen_tokens = len(positions)

    def crop(self, logical_length):
        if not 0 <= logical_length <= self.cached_length:
            raise ValueError("Invalid logical rollback")
        self._select([i for i, p in enumerate(self.positions) if p < logical_length])
        self.processed_ids = self.processed_ids[:logical_length]

    def prune(self):
        if self.anchors and self.budget is not None and len(self.positions) > self.budget:
            from optimizer.query_history import retained_indices
            self._select(retained_indices(self.positions, self.budget, self.sinks, self.anchors))
        else:
            self._select(keep_indices(self.positions, self.budget, self.sinks))

    def stats(self):
        tensors = self.cache.key_cache + self.cache.value_cache
        return {**({"planned_history_positions": len(self.anchors)} if self.selector else {}),
                "retained_positions": len(self.positions),
                "processed_tokens": self.cached_length,
                "draft_kv_bytes": sum(t.numel() * t.element_size() for t in tensors)}

    def _forward(self, sequence, logits_to_keep=1):
        import torch
        start = self.cached_length
        if sequence[:start] != self.processed_ids or len(sequence) <= start:
            raise ValueError("Prefix changed without rollback, or no pending token")
        ids = torch.tensor([sequence[start:]], dtype=torch.long, device=self.device)
        query_positions = torch.arange(start, len(sequence), device=self.device)
        kwargs = {}
        sparse = self.positions != list(range(start))
        # Qwen's default mask uses physical length; sparse multi-token updates
        # therefore need an explicit mask indexed by original logical positions.
        if sparse:
            keys = torch.tensor(self.positions + list(range(start, len(sequence))), device=self.device)
            blocked = keys.unsqueeze(0) > query_positions.unsqueeze(1)
            mask = torch.zeros(blocked.shape, dtype=self.dtype, device=self.device)
            mask.masked_fill_(blocked, torch.finfo(self.dtype).min)
            kwargs["attention_mask"] = mask[None, None, :, :]
        with torch.inference_mode():
            result = self.model(
                input_ids=ids, past_key_values=self.cache, use_cache=True,
                position_ids=query_positions[None, :], cache_position=query_positions,
                logits_to_keep=logits_to_keep, return_dict=True, **kwargs,
            )
        self.cache = result.past_key_values
        self.positions.extend(range(start, len(sequence)))
        self.processed_ids = list(sequence)
        return result.logits

    def prefill(self, confirmed, *, chunk_tokens=None):
        if chunk_tokens is not None and (type(chunk_tokens) is not int or chunk_tokens <= 0):
            raise ValueError("Prefill chunk size must be a positive integer")
        # Leave the last confirmed token pending, as required by predict().
        prefix = list(confirmed[:-1])
        if self.selector is not None:
            self.anchors = self.selector.plan(prefix, self.budget, self.sinks)
        if prefix:
            if chunk_tokens is not None:
                # Keep all causal history available until the last chunk is processed.
                for end in range(self.cached_length + chunk_tokens, len(prefix), chunk_tokens):
                    self._forward(prefix[:end])
            self._forward(prefix)
        self.prune()

    def predict(self, prefix):
        import torch
        with torch.inference_mode():
            logits = self._forward(prefix)[0, -1].float()
            if self.penalty != 1.0:
                seen = torch.tensor(prefix, dtype=torch.long, device=self.device).unique()
                values = logits.index_select(0, seen)
                values = torch.where(values < 0, values * self.penalty, values / self.penalty)
                logits.scatter_(0, seen, values)
            return int(logits.argmax().item())


def budget_switch_action(old, new, retained, processed):
    if old == new:
        return "none"
    if new is not None and (old is None or new < old):
        return "prune" if retained > new else "resize_only"
    return "resize_only" if retained == processed else "rebuild"


def switch_budget(session, confirmed, budget, *, rebuild_chunk_tokens=None):
    """Change the budget at a confirmed boundary, replacing the cache only when needed."""
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise ValueError("Invalid cache budget")
    if budget == session.budget:
        return session, False
    if session.selector is not None:
        raise ValueError("Query-history comparison uses a fixed B; start a fresh request to change it")
    processed = session.cached_length
    if processed >= len(confirmed) or session.processed_ids != confirmed[:processed]:
        raise ValueError("Cache switch requires a confirmed prefix and a pending token")
    action = budget_switch_action(session.budget, budget, len(session.positions), processed)
    if action == "resize_only":
        session.budget = budget
        return session, False
    if action == "prune":
        old_budget = session.budget
        try:
            session.budget = budget
            session.prune()
        except Exception:
            session.budget = old_budget
            raise
        return session, False
    replacement = DraftCache(session.model, budget, session.sinks)
    replacement.prefill(confirmed, chunk_tokens=rebuild_chunk_tokens)
    prefix = confirmed[:-1]
    positions = keep_indices(range(len(prefix)), budget, session.sinks)
    if replacement.processed_ids != prefix or replacement.positions != positions:
        raise RuntimeError("Rebuilt cache does not match the confirmed prefix and budget")
    return replacement, True
