"""Request-local, fixed-budget historical blocks for the draft KV cache."""
from collections import Counter
from dataclasses import dataclass
from math import log


def features(tokens):
    # Token pairs help distinguish identifiers sharing individual digits/words.
    return set(tokens) | set(zip(tokens, tokens[1:]))


@dataclass(frozen=True)
class HistorySelector:
    query_ids: tuple
    mode: str = "query"
    block: int = 32

    def __post_init__(self):
        if self.mode not in {"query", "uniform"} or self.block < 1:
            raise ValueError("Invalid historical block selection settings")

    def plan(self, prefix, budget, sinks):
        if budget is None or len(prefix) <= budget:
            return frozenset()
        # Up to one quarter of the non-sink budget goes to older context.
        quota = max(0, budget - sinks) // (4 * self.block)
        if not quota:
            return frozenset()
        recent = budget - sinks - quota * self.block
        starts = list(range(sinks, len(prefix) - recent - self.block + 1, self.block))
        if not starts:
            return frozenset()
        n = len(starts)
        count = min(quota, n)
        query = features(self.query_ids)
        hits = [features(prefix[i:i+self.block]) & query for i in starts]
        frequency = Counter(f for hit in hits for f in hit)
        weights = {f: log((n+1)/(df+1)) * (2 if isinstance(f, tuple) else 1)
                   for f, df in frequency.items()}
        # Stable summation order and explicit recent-first tie breaking.
        scores = [sum(sorted(weights[f] for f in hit)) for hit in hits]
        ranking = sorted(range(n), key=lambda i: (scores[i], starts[i]), reverse=True)
        chosen = [starts[i] for i in ranking[:count] if scores[i] > 0]
        if self.mode == "uniform" and chosen:
            # Control matches both scoring work and realized historical quota.
            count = len(chosen)
            chosen = [starts[(2*i+1)*n // (2*count)] for i in range(count)]
        return frozenset(p for start in chosen for p in range(start, start+self.block))


def retained_indices(positions, budget, sinks, anchors):
    """Keep original ordering, sink, selected history, then the newest positions."""
    if len(positions) <= budget:
        return list(range(len(positions)))
    protected = {i for i,p in enumerate(positions) if i < sinks or p in anchors}
    if len(protected) > budget:
        raise ValueError("Historical positions exceed this session's fixed budget")
    needed = budget - len(protected)
    for i in range(len(positions)-1, -1, -1):
        if not needed:
            break
        if i not in protected:
            protected.add(i)
            needed -= 1
    return sorted(protected)
