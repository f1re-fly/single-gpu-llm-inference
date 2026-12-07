"""Generate clearly-labelled SYNTHETIC calibration logs for the member 4 pipeline.

The repository does not ship GPU measurement logs (``results/`` is git ignored),
so this script produces round-level records in exactly the shape the real
calibration writes. It exists to prove the fitting, splitting, validating and
reporting path runs end to end before real data arrives.

Nothing produced here is a measurement. Every record carries ``synthetic: true``
and the validation report repeats that in its ``data_source`` and ``caveat``
fields. Do not quote any error number from this data as an experimental result.

The synthetic world is deliberately *not* trivial: bigger draft caches improve
draft accuracy but cost more maintenance time, and longer drafts emit more tokens
per round while accepting less often per candidate. The predictor therefore has a
real trade-off to rank, instead of a single configuration dominating everywhere.

    python -m scripts.make_mock_calibration --output artifacts/mock --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

BUDGETS = (128, 512)
KS = (2, 4)
MAX_NEW_TOKENS = 64

# Request shapes: (request id, input tokens). Two input lengths per bucket make
# the nearest-bucket fallback exercised as well as exact matches.
REQUESTS = (
    ("dev-syn-01", 286),
    ("dev-syn-02", 341),
    ("dev-syn-03", 402),
    ("dev-syn-04", 688),
    ("dev-syn-05", 742),
    ("dev-syn-06", 905),
    ("dev-syn-07", 1310),
    ("dev-syn-08", 1544),
)


def accept_probability(budget, candidate_index, context):
    """Later candidates in a draft are less likely to survive verification."""
    cache_factor = 0.93 if budget == 128 else 1.0
    context_decay = max(0.55, 1 - context / 20000)
    probability = 0.62 * cache_factor * (0.95 ** candidate_index) * context_decay
    return min(0.97, max(0.03, probability))


def round_cost(budget, candidates, context, rng):
    """Synthetic stage breakdown; only their sum is used as ``round_ms``."""
    draft_ms = 0.35 + 0.55 * candidates
    verify_ms = 1.2 + 0.9 * candidates
    maintenance_ms = 0.25 + 0.0015 * budget + 0.0004 * context
    control_ms = 0.02
    total = draft_ms + verify_ms + maintenance_ms + control_ms
    return {
        "draft_ms": draft_ms,
        "verify_ms": verify_ms,
        "maintenance_ms": maintenance_ms,
        "control_ms": control_ms,
        "round_ms": total * rng.lognormvariate(0.0, 0.12),
    }


def simulate_run(request_id, input_tokens, budget, k, rng):
    """One fixed-B, fixed-k greedy request, recorded round by round."""
    confirmed = input_tokens
    generated = 0
    rounds = []
    while generated < MAX_NEW_TOKENS:
        remaining = MAX_NEW_TOKENS - generated
        candidates = min(k, remaining)
        accepted = 0
        for index in range(candidates):
            if rng.random() < accept_probability(budget, index, confirmed):
                accepted += 1
            else:
                break
        emitted = min(accepted + 1, remaining)
        cost = round_cost(budget, candidates, confirmed, rng)
        rounds.append({
            "round_index": len(rounds),
            "context_tokens": confirmed,
            "requested_B": budget,
            "applied_B": budget,
            "k": k,
            "candidate_tokens": candidates,
            "accepted_tokens": accepted,
            "emitted_tokens": emitted,
            "control_ms": cost["control_ms"],
            "switch_ms": 0.0,
            "switch_success": True,
            "rebuilt": False,
            "decision_reason": "fixed synthetic configuration",
            "round_ms": cost["round_ms"],
            "draft_ms": cost["draft_ms"],
            "verify_ms": cost["verify_ms"],
            "maintenance_ms": cost["maintenance_ms"],
            "retained_positions": budget,
            "processed_tokens": confirmed,
            "draft_kv_bytes": budget * 2 * 2 * 24 * 2,  # 24 layers, fp16 k+v
        })
        confirmed += emitted
        generated += emitted
    return {
        "id": request_id,
        "split": "dev",
        "synthetic": True,
        "task": "synthetic-diagnostic",
        "method": "fixed",
        "B": budget,
        "k": k,
        "input_tokens": input_tokens,
        "repeat": 0,
        "phase": "calibration",
        "profiled": True,
        "correct": True,
        "seconds": sum(round["round_ms"] for round in rounds) / 1000,
        "output_tokens": generated,
        "fingerprint": "synthetic",
        "rounds": rounds,
    }


def switch_trial(request_id, context, old, new, rng):
    """Expansion recomputes history; shrinking only crops."""
    action = "expand" if new > old else "shrink"
    if action == "expand":
        # Re-prefill into the new budget from confirmed text.
        switch_ms = (0.55 + 0.0019 * context + 0.0012 * new) * rng.lognormvariate(0.0, 0.10)
    else:
        switch_ms = (0.12 + 0.0004 * old) * rng.lognormvariate(0.0, 0.10)
    return {
        "id": request_id,
        "old_B": old,
        "new_B": new,
        "action": action,
        "context_tokens": context,
        "switch_ms": switch_ms,
        "synthetic": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = random.Random(args.seed)

    root = Path(args.output)
    records_dir = root / "records" / "calibration"
    records_dir.mkdir(parents=True, exist_ok=True)

    for existing in records_dir.glob("*.json"):
        existing.unlink()

    written = 0
    for request_id, input_tokens in REQUESTS:
        for budget in BUDGETS:
            for k in KS:
                record = simulate_run(request_id, input_tokens, budget, k, rng)
                path = records_dir / f"{request_id}-B{budget}-k{k}.json"
                path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                written += 1

    trials = [
        switch_trial(request_id, input_tokens + MAX_NEW_TOKENS // 2, old, new, rng)
        for request_id, input_tokens in REQUESTS
        for old in BUDGETS
        for new in BUDGETS
        if old != new
    ]
    (root / "switch_trials.json").write_text(
        json.dumps(trials, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = f"""# 合成数据（非实测）

本目录由 `python -m scripts.make_mock_calibration --output {args.output} --seed {args.seed}` 生成。

- 用途：在没有 GPU 实测评测日志时，验证成员 4 预测器的拟合、按请求划分、误差与排序评估流程能否跑通。
- 性质：**全部为合成数据**，每条记录带 `"synthetic": true`。任何由此得到的误差、排序一致性或加速数字都不能作为实验结果引用。
- 内容：{len(REQUESTS)} 个请求 × {len(BUDGETS)} 个 B × {len(KS)} 个 k = {written} 份逐轮记录；另有 {len(trials)} 条切换耗时试验。

真实数据请用 `results/<run>/records/calibration/`（需向组长索取，`results/` 不入库）替换 `--records`。
"""
    (root / "README.md").write_text(readme, encoding="utf-8")

    print(f"wrote {written} synthetic records to {records_dir}")
    print(f"wrote {len(trials)} synthetic switch trials to {root / 'switch_trials.json'}")
    print("REMINDER: synthetic data validates the pipeline only, never quote its numbers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
