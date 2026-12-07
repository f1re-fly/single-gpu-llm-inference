"""Integrated engine: target stays full; only draft history is compressed."""

import time

from engine.full_cache_session import FullCacheSession, greedy_options
from engine.speculation import DecodeResult, select_commit
from optimizer.cache import DraftCache, budget_switch_action, switch_budget


def synchronize(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def measure_budget_switch(session, confirmed, budget, device, *, measure_memory=False,
                          rebuild_chunk_tokens=None):
    import torch
    action = budget_switch_action(session.budget, budget, len(session.positions), session.cached_length)
    cuda = torch.cuda if measure_memory and str(device).startswith("cuda") else None
    synchronize(device)
    memory = {}
    if cuda is not None:
        memory["pre_switch_peak_allocated_bytes"] = cuda.max_memory_allocated(device)
        before = cuda.memory_allocated(device)
        cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    success, rebuilt = True, False
    try:
        session, rebuilt = switch_budget(session, confirmed, budget, rebuild_chunk_tokens=rebuild_chunk_tokens)
    except torch.OutOfMemoryError:
        success = False
    synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if cuda is not None:
        peak = cuda.max_memory_allocated(device)
        memory.update(switch_before_allocated_bytes=before, switch_peak_allocated_bytes=peak,
                      switch_extra_allocated_bytes=peak - before)
    chunks = None
    if rebuilt:
        prefix_length = len(confirmed) - 1
        chunk_size = rebuild_chunk_tokens or prefix_length
        chunks = (prefix_length + chunk_size - 1) // chunk_size
    return session, {"switch_action": action, "switch_ms": elapsed_ms,
                     "switch_success": success, "rebuilt": rebuilt,
                     "rebuild_prefill_chunks": chunks, **memory}


def run(runtime, inputs, config, policy, *, profile=False, sinks=4, selector=None,
        measure_switch_memory=False, rebuild_chunk_tokens=None):
    import torch
    ids = inputs["input_ids"]
    mask = inputs.get("attention_mask")
    if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0
            or (mask is not None and (mask.shape != ids.shape or not bool(mask.eq(1).all())))):
        raise ValueError("Only unpadded single requests supported")
    if type(config.max_new_tokens) is not int or config.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    confirmed = inputs["input_ids"][0].tolist()
    initial = len(confirmed)
    target = FullCacheSession(runtime.target)
    draft = DraftCache(runtime.draft, policy.initial_B, sinks, selector=selector)
    _, eos = greedy_options(runtime.target)
    eos = set(eos)
    # Full prompt prefill followed by pruning: initial peak is NOT reduced.
    draft.prefill(confirmed)
    k = policy.initial_k
    rounds = []
    while len(confirmed) - initial < config.max_new_tokens:
        if profile:
            synchronize(runtime.device)
        started = time.perf_counter()
        state = {"B": draft.budget, "k": k, "round_index": len(rounds),
                 "context_tokens": len(confirmed),
                 "draft_retained_positions": len(draft.positions),
                 "draft_processed_positions": draft.cached_length,
                 "remaining": config.max_new_tokens - (len(confirmed) - initial)}
        B, k, reason = policy.decide(state)
        if type(k) is not int or k <= 0:
            raise ValueError("Policy k must be a positive integer")
        controlled = time.perf_counter()
        switch = {"switch_action": "none", "switch_ms": 0.0, "switch_success": True, "rebuilt": False}
        if B != draft.budget:
            draft, switch = measure_budget_switch(
                draft, confirmed, B, runtime.device, measure_memory=measure_switch_memory,
                rebuild_chunk_tokens=rebuild_chunk_tokens)
            if switch["switch_success"]:
                policy.switched(len(rounds))
            else:
                reason += "; switch OOM: retained valid old state"
        candidates = []
        for _ in range(min(k, state["remaining"])):
            token = draft.predict(confirmed + candidates)
            candidates.append(token)
            if token in eos:
                break
        predictions = target.verify(confirmed, candidates)
        committed = select_commit(candidates, predictions, state["remaining"], eos)
        confirmed.extend(committed.tokens)
        keep = len(confirmed) - 1
        target.crop(min(keep, target.cached_length))
        draft.crop(min(keep, draft.cached_length))
        draft.prune()
        if profile:
            synchronize(runtime.device)
        rounds.append({
            "round_index": len(rounds), "context_tokens": state["context_tokens"],
            "requested_B": B, "applied_B": draft.budget, "k": k,
            "candidate_tokens": len(candidates), "accepted_tokens": committed.accepted,
            "emitted_tokens": len(committed.tokens), "emitted_token_ids": committed.tokens,
            "candidate_token_ids": candidates,
            "target_cache_tokens": target.cached_length,
            "control_ms": (controlled - started) * 1000,
            "decision_reason": reason,
            "round_ms": (time.perf_counter() - started) * 1000 if profile else None,
            **switch,
            **draft.stats(),
        })
        if committed.eos:
            return DecodeResult(confirmed[initial:], rounds, "eos")
    return DecodeResult(confirmed[initial:], rounds, "length")
