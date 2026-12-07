"""Causal round-cost predictor for adaptive speculative decoding (member 4).

Contract with the rest of the system (docs/interfaces.md section 3):

* ``predict(state, candidates)`` returns one :class:`Estimate` per candidate
  ``(B, k)``. The joint controller (member 5) ranks them; this module never
  decides.
* Only information available *before* a round executes is used.
  ``state["remaining"]`` is the user configured output budget minus generated
  tokens, never the true remaining output length.
* ``round_ms`` covers drafting, verification and routine cache maintenance.
  Switching and control overhead are reported separately, otherwise the one
  round that happened to switch makes a configuration look permanently slow.
* An unmeasured configuration is never treated as free: ``feasible`` is False
  and the numeric fields are None.
* Fitted on development data only. :func:`split_requests` keeps a request's
  rounds entirely inside one side of the split, so neighbouring rounds cannot
  leak between fit and holdout.

This module is a drop-in superset of ``optimizer.policy.CostTable``: it keeps
``estimate()``, ``switch_cost()``, ``to_dict()`` and ``fit()`` signatures, so
``Policy`` can be handed a ``CostPredictor`` without changes.
"""

from __future__ import annotations

import hashlib
import math
import statistics
from dataclasses import dataclass

from optimizer.policy import bucket

# Fallback levels, ordered from most to least direct evidence.
LEVEL_EXACT = "exact"
LEVEL_NEAREST_BUCKET = "nearest-bucket"
LEVEL_RATE_ONLY = "rate-only-missing-emitted-count"
LEVEL_UNMEASURED = "unmeasured-config"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive(value):
    return _finite(value) and value > 0


def _nonnegative(value):
    return _finite(value) and value >= 0


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def clean_decode_ms(round_record):
    """Round wall time with switch and control overhead removed.

    The engine's ``round_ms`` starts before the policy decision and therefore
    includes the optional budget switch and the control time. A configuration
    that switches once must not be modelled as permanently slow, so both parts
    are subtracted when they were measured. Missing parts stay as they are
    instead of being invented as zero.
    """
    total = round_record.get("round_ms")
    if not _finite(total):
        return None
    decode = total
    for part in (round_record.get("switch_ms"), round_record.get("control_ms")):
        if _nonnegative(part):
            decode -= part
    return max(0.0, decode)


def emitted_ceiling(k, remaining):
    """Largest number of tokens one round can legitimately commit.

    Mirrors :func:`engine.speculation.select_commit`: at most ``min(k, remaining)``
    candidates are drafted and at most one correction token is appended, all
    bounded by the remaining output budget.
    """
    if remaining is None:
        return None
    if not _finite(remaining) or remaining <= 0:
        return 0
    return min(int(remaining), min(int(k), int(remaining)) + 1)


@dataclass(frozen=True, slots=True)
class Estimate:
    """Predicted cost of one ``(B, k)`` round at a decision point."""

    B: int | None
    k: int | None
    feasible: bool
    round_ms: float | None
    expected_emitted_tokens: float | None
    switch_ms: float | None
    reason: str
    fallback: str = LEVEL_UNMEASURED
    samples: int = 0
    unit_ms: float | None = None
    """Cost per emitted token; the quantity a controller should rank on.

    Stored rather than derived from ``round_ms``: a legacy table that only kept
    ``ms_per_token`` still knows the unit rate even though it cannot reconstruct
    a full round cost.
    """

    @property
    def total_ms(self):
        """Round plus switch cost, or None when either part is unknown."""
        if self.round_ms is None:
            return None
        if self.switch_ms is None:
            return None
        return self.round_ms + self.switch_ms


class CostPredictor:
    """Measured lookup table with an explicit fallback ladder."""

    def __init__(self, rows=(), switches=(), metadata=None):
        self.rows = [dict(row) for row in rows]
        self.switches = [dict(s) for s in switches]
        self.metadata = dict(metadata or {})
        # Indexed once at construction: a linear scan per candidate showed up as
        # measurable predictor overhead in scripts/validate_predictor.py. The
        # dicts are copied above, so callers must not mutate the table in place.
        self._rows_by_config = {}
        for row in self.rows:
            self._rows_by_config.setdefault((row.get("B"), row.get("k")), []).append(row)
        self._switches_by_pair = {}
        for row in self.switches:
            self._switches_by_pair.setdefault((row.get("old_B"), row.get("new_B")), []).append(row)

    # -- fitting ---------------------------------------------------------

    @classmethod
    def fit(cls, measurements, switches=(), metadata=None):
        """Aggregate development-set rounds into ``(B, k, bucket)`` rows.

        The first round of a request is excluded: it carries the target prefill,
        which is a per-request cost and not a steady-state decode cost.
        """
        groups = {}
        for record in measurements:
            if record.get("split") != "dev":
                raise ValueError("Predictor fitting accepts development data only")
            for round_record in record.get("rounds") or ():
                if round_record.get("round_index") == 0:
                    continue
                decode = clean_decode_ms(round_record)
                emitted = round_record.get("emitted_tokens")
                if decode is None or not _positive(emitted):
                    # Profiling off, or a round that emitted nothing: unusable as
                    # a cost sample. Skipped, not imputed.
                    continue
                key = (round_record.get("applied_B"), round_record.get("k"),
                       bucket(round_record.get("context_tokens") or 0))
                group = groups.setdefault(key, {"ms": 0.0, "emitted": 0.0, "rounds": 0})
                group["ms"] += decode
                group["emitted"] += emitted
                group["rounds"] += 1
        rows = [
            {
                "B": B,
                "k": k,
                "bucket": context_bucket,
                "ms_per_token": group["ms"] / group["emitted"],
                "round_ms": group["ms"] / group["rounds"],
                "emitted_tokens": group["emitted"] / group["rounds"],
                "samples": group["rounds"],
            }
            for (B, k, context_bucket), group in groups.items()
        ]
        rows.sort(key=lambda row: (str(row["B"]), str(row["k"]), row["bucket"]))
        clean_switches = [
            dict(s) for s in switches
            if _nonnegative(s.get("switch_ms")) and s.get("old_B") is not None
        ]
        return cls(rows, clean_switches, metadata)

    @classmethod
    def from_dict(cls, payload):
        return cls(payload.get("rows", ()), payload.get("switches", ()), payload.get("metadata"))

    def to_dict(self):
        return {"rows": self.rows, "switches": self.switches, "metadata": self.metadata}

    # -- lookup ----------------------------------------------------------

    def _config_rows(self, budget, k):
        return self._rows_by_config.get((budget, k), [])

    @staticmethod
    def _nearest_bucket(rows, context_bucket):
        """Exact bucket when measured, otherwise the closest bucket available."""
        exact = [row for row in rows if row.get("bucket") == context_bucket]
        if exact:
            return exact, LEVEL_EXACT, 0
        distance = min(abs(int(row.get("bucket", 0)) - context_bucket) for row in rows)
        near = [row for row in rows if abs(int(row.get("bucket", 0)) - context_bucket) == distance]
        return near, LEVEL_NEAREST_BUCKET, distance

    @staticmethod
    def _aggregate(rows):
        # One-row groups dominate after bucketing; skipping two median() sorts is
        # most of the predictor's measured runtime.
        if len(rows) == 1:
            row = rows[0]
            rate = row.get("ms_per_token") if _positive(row.get("ms_per_token")) else None
            emitted = (row.get("emitted_tokens")
                       if _positive(row.get("emitted_tokens")) else None)
            return rate, emitted, int(row.get("samples") or 1)
        rate = _median([row.get("ms_per_token") for row in rows if _positive(row.get("ms_per_token"))])
        emitted = _median([row.get("emitted_tokens") for row in rows if _positive(row.get("emitted_tokens"))])
        samples = sum(int(row.get("samples") or 1) for row in rows)
        return rate, emitted, samples

    def rate(self, context, budget, k):
        """Emitted-token rate in ms, or None when the configuration is unmeasured."""
        rows = self._config_rows(budget, k)
        if not rows:
            return None
        chosen, _, _ = self._nearest_bucket(rows, bucket(context))
        return self._aggregate(chosen)[0]

    # Legacy CostTable name used by Policy.decide.
    def estimate(self, context, budget, k):
        return self.rate(context, budget, k)

    def switch_cost(self, context, old, new, *, action=None):
        """Measured switch cost from ``old`` to ``new``, or None when unknown.

        ``action`` mirrors the rebuild executor's shrink/expand classification.
        Rows without an ``action`` field stay compatible with any request.
        """
        if old == new:
            return 0.0
        context_bucket = bucket(context)
        candidates = [
            row for row in self._switches_by_pair.get((old, new), ())
            if (action is None or row.get("action", action) == action)
            and _nonnegative(row.get("switch_ms"))
        ]
        if not candidates:
            return None
        chosen, _, _ = self._nearest_bucket(candidates, context_bucket)
        if len(chosen) == 1:
            cost = chosen[0].get("switch_ms")
            return cost if _nonnegative(cost) else None
        cost = _median([row["switch_ms"] for row in chosen])
        return cost if _nonnegative(cost) else None

    # -- decision-time prediction ---------------------------------------

    def estimate_candidate(self, state, budget, k):
        """One :class:`Estimate` for candidate ``(budget, k)``."""
        context = state.get("context_tokens") or 0
        context_bucket = bucket(context)
        remaining = state.get("remaining")
        current_budget = state.get("B")
        switch_ms = self.switch_cost(context, current_budget, budget,
                                    action=state.get("switch_action"))
        if budget == current_budget:
            switch_note = "no switch"
        elif switch_ms is None:
            switch_note = "switch cost unmeasured; do not assume free"
        else:
            switch_note = f"switch {switch_ms:.1f} ms"

        rows = self._config_rows(budget, k)
        if not rows:
            return Estimate(
                B=budget, k=k, feasible=False, round_ms=None,
                expected_emitted_tokens=None, switch_ms=switch_ms,
                reason=f"B={budget} k={k} never measured at any context length; "
                       f"unknown configurations are not assumed cheap ({switch_note})",
                fallback=LEVEL_UNMEASURED,
            )

        chosen, level, distance = self._nearest_bucket(rows, context_bucket)
        rate, emitted, samples = self._aggregate(chosen)
        if rate is None:
            return Estimate(
                B=budget, k=k, feasible=False, round_ms=None,
                expected_emitted_tokens=emitted, switch_ms=switch_ms,
                reason=f"measured rows for B={budget} k={k} carry no usable rate "
                       f"({switch_note})",
                fallback=LEVEL_UNMEASURED, samples=samples,
            )

        if emitted is None:
            # A legacy calibration file only stored ms_per_token. The round cost
            # cannot be reconstructed without the emitted count, so report the
            # unit rate alone rather than inventing a round length.
            return Estimate(
                B=budget, k=k, feasible=True, round_ms=None,
                expected_emitted_tokens=None, switch_ms=switch_ms,
                reason=f"unit rate {rate:.3f} ms/token available but emitted count "
                       f"missing; round cost unknown ({switch_note})",
                fallback=LEVEL_RATE_ONLY, samples=samples, unit_ms=rate,
            )

        predicted_emitted = emitted
        ceiling = emitted_ceiling(k, remaining)
        clamp_note = ""
        if ceiling is not None:
            clipped = min(predicted_emitted, max(ceiling, 0))
            if clipped != predicted_emitted:
                clamp_note = (f"; expected output clamped from {predicted_emitted:.2f} "
                              f"to {clipped:.2f} by remaining budget/k")
                predicted_emitted = clipped
        if not _positive(predicted_emitted):
            return Estimate(
                B=budget, k=k, feasible=False, round_ms=None,
                expected_emitted_tokens=predicted_emitted, switch_ms=switch_ms,
                reason=f"remaining budget leaves no room for a round of k={k} "
                       f"({switch_note})",
                fallback=LEVEL_UNMEASURED, samples=samples,
            )

        round_ms = rate * predicted_emitted
        note = ""
        if level == LEVEL_NEAREST_BUCKET:
            note = f"; context bucket {context_bucket} unmeasured, used bucket distance {distance}"
        return Estimate(
            B=budget, k=k, feasible=True, round_ms=round_ms,
            expected_emitted_tokens=predicted_emitted, switch_ms=switch_ms,
            reason=(f"{round_ms:.1f} ms for {predicted_emitted:.2f} emitted tokens "
                    f"at {rate:.3f} ms/token from {samples} measured round(s)"
                    f"{note}{clamp_note} ({switch_note})"),
            fallback=level, samples=samples, unit_ms=rate,
        )

    def predict(self, state, candidates):
        """One :class:`Estimate` per candidate ``(B, k)`` pair."""
        estimates = []
        for candidate in candidates:
            budget, k = _as_pair(candidate)
            estimates.append(self.estimate_candidate(state, budget, k))
        return estimates

    def rank(self, state, candidates):
        """Feasible candidates ordered by predicted cost per emitted token.

        Infeasible candidates are kept at the end so the caller can report them
        instead of silently dropping the ones the table could not score.
        """
        estimates = self.predict(state, candidates)
        scored = [e for e in estimates if e.unit_ms is not None]
        unscored = [e for e in estimates if e.unit_ms is None]
        scored.sort(key=lambda e: e.unit_ms)
        return scored + unscored


def _as_pair(candidate):
    if isinstance(candidate, dict):
        return candidate.get("B"), candidate.get("k")
    budget, k = candidate
    return budget, k


# -- request level split ---------------------------------------------------


def request_ids(records):
    """Distinct request identifiers in a stable order."""
    return sorted({record.get("id") for record in records if record.get("id") is not None})


def split_requests(records, holdout=0.34, seed=0):
    """Split records by request so neighbouring rounds never straddle the split.

    Assignment is a hash of ``seed`` and the request id, so the same inputs
    always produce the same split without relying on input order. Both sides are
    kept non-empty whenever at least two requests exist, and the split is
    returned as ``(fit_records, holdout_records)``.
    """
    if not 0 < holdout < 1:
        raise ValueError("holdout fraction must be between 0 and 1")
    ids = request_ids(records)
    if not ids:
        raise ValueError("no request ids to split")

    def rank(request_id):
        digest = hashlib.blake2b(f"{seed}:{request_id}".encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") / float(1 << 64)

    ordered = sorted(ids, key=lambda request_id: (rank(request_id), request_id))
    count = min(len(ordered) - 1, max(1, round(len(ordered) * holdout))) if len(ordered) > 1 else 0
    holdout_ids = set(ordered[:count])
    # Return the records ordered by request id so the split does not depend on
    # the order the caller happened to load the logs in.
    fit = sorted((r for r in records if r.get("id") not in holdout_ids), key=lambda r: str(r.get("id")))
    held = sorted((r for r in records if r.get("id") in holdout_ids), key=lambda r: str(r.get("id")))
    if not fit or not held:
        raise ValueError("split produced an empty side; needs at least two requests")
    return fit, held


def assert_disjoint(fit_records, holdout_records):
    """Guard against a fit/holdout split that shares a request."""
    shared = set(request_ids(fit_records)) & set(request_ids(holdout_records))
    if shared:
        raise ValueError(f"requests leak across the split: {sorted(shared)}")
    return True
