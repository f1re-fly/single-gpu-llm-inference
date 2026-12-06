"""Causal, measured lookup predictor and cost-aware two-timescale controller."""

import math
import statistics

from optimizer.cache import budget_switch_action


def bucket(length):
    return max(1, int(length)).bit_length() - 1


class CostTable:
    def __init__(self, rows=(), switches=(), metadata=None):
        self.rows, self.switches = list(rows), list(switches)
        self.metadata = metadata or {}

    def estimate(self, context, budget, k):
        choices = [r for r in self.rows if r["B"] == budget and r["k"] == k]
        if not choices:
            return None
        nearest = min(abs(r["bucket"] - bucket(context)) for r in choices)
        rows = [r for r in choices if abs(r["bucket"] - bucket(context)) == nearest]
        cost = statistics.median(r["ms_per_token"] for r in rows)
        return cost if math.isfinite(cost) and cost > 0 else None

    def switch_cost(self, context, old, new, *, action=None):
        if old == new:
            return 0.0
        candidates = [r for r in self.switches if r["old_B"] == old and r["new_B"] == new
                      and (action is None or r.get("action", action) == action)]
        if not candidates:
            return None  # No free, unmeasured expansion assumption.
        nearest = min(abs(bucket(context) - r["bucket"]) for r in candidates)
        cost = statistics.median(r["switch_ms"] for r in candidates
                                 if abs(bucket(context) - r["bucket"]) == nearest)
        return cost if math.isfinite(cost) and cost >= 0 else None

    def to_dict(self):
        return {"rows": self.rows, "switches": self.switches, "metadata": self.metadata}

    @classmethod
    def fit(cls, measurements, switches, metadata):
        groups = {}
        for record in measurements:
            if record["split"] != "dev":
                raise ValueError("Predictor fitting accepts development data only")
            for r in record["rounds"]:
                if r["round_index"] == 0:
                    continue  # Target prefill is not a steady-state decode cost.
                key = (r["applied_B"], r["k"], bucket(r["context_tokens"]))
                groups.setdefault(key, [0.0, 0])
                groups[key][0] += r["round_ms"]
                groups[key][1] += r["emitted_tokens"]
        rows = [{"B": B, "k": k, "bucket": b, "ms_per_token": ms / count}
                for (B, k, b), (ms, count) in groups.items() if count]
        return cls(rows, switches, metadata)


class Policy:
    def __init__(self, mode, initial_B, initial_k, budgets, ks, table=None,
                 hold_rounds=8, min_gain=0.05, horizon=32):
        if mode not in {"fixed", "dynamic_k", "dynamic_b", "joint", "ignore_switch_cost"}:
            raise ValueError("Unknown policy")
        if (type(hold_rounds) is not int or hold_rounds < 0
                or type(horizon) is not int or horizon <= 0
                or not math.isfinite(min_gain) or not 0 <= min_gain < 1):
            raise ValueError("Invalid controller hold, horizon or gain")
        self.mode, self.initial_B, self.initial_k = mode, initial_B, initial_k
        self.budgets, self.ks, self.table = budgets, ks, table or CostTable()
        self.hold_rounds, self.min_gain, self.horizon = hold_rounds, min_gain, horizon
        self.last_switch = 0

    def decide(self, state):
        B, k = state["B"], state["k"]
        if self.mode == "fixed":
            return B, k, "fixed"
        options_B = [B] if self.mode == "dynamic_k" else self.budgets
        options_k = [k] if self.mode == "dynamic_b" else self.ks
        horizon = min(self.horizon, state["remaining"])
        current = self.table.estimate(state["context_tokens"], B, k)
        if current is None:
            return B, k, "missing current estimate; keep configuration"
        best, choice = current * horizon, (B, k)
        for next_B in options_B:
            if next_B != B and state["round_index"] - self.last_switch < self.hold_rounds:
                continue
            action = None
            if "draft_retained_positions" in state and "draft_processed_positions" in state:
                action = budget_switch_action(B, next_B, state["draft_retained_positions"],
                                              state["draft_processed_positions"])
            switch = self.table.switch_cost(state["context_tokens"], B, next_B, action=action)
            if switch is None and self.mode != "ignore_switch_cost":
                continue
            for next_k in options_k:
                rate = self.table.estimate(state["context_tokens"], next_B, next_k)
                if rate is None:
                    continue
                cost = rate * horizon + (0 if self.mode == "ignore_switch_cost" else switch)
                if cost < best:
                    best, choice = cost, (next_B, next_k)
        if best >= current * horizon * (1 - self.min_gain):
            choice = (B, k)
        return *choice, "measured cost estimate" if choice != (B, k) else "keep; insufficient benefit"

    def switched(self, round_index):
        self.last_switch = round_index
