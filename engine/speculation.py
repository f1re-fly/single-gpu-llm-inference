"""Batch-one greedy speculative loop with explicit cache rollback.

Sessions implement predict(prefix), verify(prefix, candidates), crop(length),
and cached_length. Cache length counts processed tokens, not confirmed text.
"""

from dataclasses import dataclass


@dataclass
class Commit:
    tokens: list[int]
    accepted: int
    eos: bool


@dataclass
class DecodeResult:
    token_ids: list[int]
    rounds: list[dict]
    stop_reason: str


def select_commit(candidates, predictions, remaining, eos_ids):
    if remaining <= 0 or len(predictions) != len(candidates) + 1:
        raise ValueError("Invalid remaining budget or verification alignment")
    tokens = []
    accepted = 0
    for candidate, predicted in zip(candidates, predictions):
        tokens.append(predicted)
        if candidate == predicted:
            accepted += 1
        if predicted in eos_ids:
            return Commit(tokens, accepted, True)
        if candidate != predicted or len(tokens) == remaining:
            return Commit(tokens, accepted, False)
    if len(tokens) < remaining:
        tokens.append(predictions[-1])
    return Commit(tokens, accepted, bool(tokens and tokens[-1] in eos_ids))


def run_speculative(prompt_ids, target, draft, *, max_new_tokens, k, eos_ids):
    if not prompt_ids or type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("Nonempty prompt and positive max_new_tokens required")
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    if target.cached_length or draft.cached_length:
        raise ValueError("Each request must start with fresh sessions")
    confirmed = list(prompt_ids)
    initial_length = len(confirmed)
    rounds = []
    eos_ids = set(eos_ids)
    while len(confirmed) - initial_length < max_new_tokens:
        remaining = max_new_tokens - (len(confirmed) - initial_length)
        before = len(confirmed)
        candidates = []
        for _ in range(min(k, remaining)):
            token = draft.predict(confirmed + candidates)
            candidates.append(token)
            if token in eos_ids:
                break
        predictions = target.verify(confirmed, candidates)
        commit = select_commit(candidates, predictions, remaining, eos_ids)
        confirmed.extend(commit.tokens)
        # The last emitted token need not have KV yet. Remove rejected tokens;
        # a session processes all missing confirmed tokens on its next call.
        keep = len(confirmed) - 1
        target.crop(min(keep, target.cached_length))
        draft.crop(min(keep, draft.cached_length))
        rounds.append({
            "round_index": len(rounds), "context_tokens": before,
            "requested_B": None, "applied_B": None, "k": k,
            "candidate_tokens": len(candidates), "accepted_tokens": commit.accepted,
            "emitted_tokens": len(commit.tokens), "candidate_token_ids": candidates,
            "emitted_token_ids": commit.tokens,
            "target_cache_tokens": target.cached_length,
            "draft_cache_tokens": draft.cached_length,
        })
        if commit.eos:
            return DecodeResult(confirmed[initial_length:], rounds, "eos")
    return DecodeResult(confirmed[initial_length:], rounds, "length")
