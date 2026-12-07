"""Offline validation of the member 4 cost predictor.

Fits the predictor on one set of requests and scores it on a disjoint set, so the
numbers describe held-out error instead of the fit residual.

    python -m scripts.validate_predictor --records results/final/records/calibration --output results/predictor
    python -m scripts.validate_predictor --records artifacts/mock/records/calibration \
        --switches artifacts/mock/switch_trials.json --output artifacts/mock/predictor

Scored quantities:

* absolute error of ``round_ms`` and ``expected_emitted_tokens`` per round;
* candidate *ranking* agreement, because the controller only ever compares
  candidates, plus the regret of the predicted winner against the measured best;
* the predictor's own runtime, so its overhead can be compared with the round it
  is trying to optimise;
* the samples where the predicted winner was not the measured winner.

Data drawn from a synthetic generator is reported as ``synthetic`` and its error
numbers are a pipeline check, not an experimental result.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from optimizer.policy import bucket
from optimizer.predictor import (
    CostPredictor,
    assert_disjoint,
    clean_decode_ms,
    split_requests,
)

SYNTHETIC_WARNING = (
    "Synthetic logs: these numbers validate the pipeline only. "
    "They are not a measurement of the real model and must not be quoted as one."
)


# -- loading ---------------------------------------------------------------


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_records(directory):
    """Read per-run record files from a calibration records directory."""
    records, skipped = [], []
    for path in sorted(Path(directory).glob("*.json")):
        payload = read_json(path)
        if isinstance(payload, dict) and "rounds" in payload and "id" in payload:
            records.append(payload)
        else:
            skipped.append(path.name)
    if not records:
        raise SystemExit(f"No usable records with 'rounds' found in {directory}")
    return records, skipped


def data_source(records):
    if any(record.get("synthetic") for record in records):
        return "synthetic"
    return "measured"


# -- scoring helpers -------------------------------------------------------


def mape(pairs):
    """Mean absolute percentage error over (actual, predicted) pairs."""
    usable = [(a, p) for a, p in pairs if a and a > 0]
    if not usable:
        return None
    return statistics.fmean(abs(p - a) / a for a, p in usable) * 100


def mae(pairs):
    if not pairs:
        return None
    return statistics.fmean(abs(p - a) for a, p in pairs)


def spearman(order_a, order_b):
    """Rank correlation of two orderings; 1.0 means identical ordering."""
    if len(order_a) != len(order_b) or len(order_a) < 2 or set(order_a) != set(order_b):
        return None
    rank_a = {value: position for position, value in enumerate(order_a)}
    rank_b = {value: position for position, value in enumerate(order_b)}
    n = len(order_a)
    squared = sum((rank_a[value] - rank_b[value]) ** 2 for value in order_a)
    return 1 - (6 * squared) / (n * (n * n - 1))


def group_holdout_rounds(records):
    """Holdout rounds grouped by (request, context bucket) and (B, k)."""
    groups = defaultdict(lambda: defaultdict(list))
    for record in records:
        for round_record in record.get("rounds") or ():
            if round_record.get("round_index") == 0:
                continue
            decode = clean_decode_ms(round_record)
            emitted = round_record.get("emitted_tokens")
            if decode is None or not emitted or emitted <= 0:
                continue
            key = (record.get("id"), bucket(round_record.get("context_tokens") or 0))
            config = (round_record.get("applied_B"), round_record.get("k"))
            groups[key][config].append(
                {"decode_ms": decode, "emitted": emitted,
                 "context": round_record.get("context_tokens") or 0}
            )
    return groups


# -- the three scores ------------------------------------------------------


def round_error(predictor, records, remaining):
    """Per-round absolute error of round duration and emitted token count."""
    round_pairs, emitted_pairs, coverage, total = [], [], 0, 0
    for record in records:
        for round_record in record.get("rounds") or ():
            if round_record.get("round_index") == 0:
                continue
            decode = clean_decode_ms(round_record)
            emitted = round_record.get("emitted_tokens")
            if decode is None or not emitted or emitted <= 0:
                continue
            total += 1
            state = {
                "context_tokens": round_record.get("context_tokens") or 0,
                "B": round_record.get("applied_B"),
                "k": round_record.get("k"),
                "remaining": remaining,
                "round_index": round_record.get("round_index"),
            }
            estimate = predictor.estimate_candidate(
                state, round_record.get("applied_B"), round_record.get("k"))
            if not estimate.feasible or estimate.round_ms is None:
                continue
            coverage += 1
            round_pairs.append((decode, estimate.round_ms))
            if estimate.expected_emitted_tokens is not None:
                emitted_pairs.append((emitted, estimate.expected_emitted_tokens))
    return {
        "rounds_scored": total,
        "rounds_covered": coverage,
        "coverage_pct": round(coverage / total * 100, 1) if total else None,
        "round_mae_ms": mae(round_pairs),
        "round_mape_pct": mape(round_pairs),
        "emitted_mae": mae(emitted_pairs),
        "emitted_mape_pct": mape(emitted_pairs),
    }


def ranking(predictor, groups, remaining, wrong_choices):
    """Does the predictor order candidates the way the measurements do?"""
    top1_hits, regrets, correlations, scored_groups = 0, [], [], 0
    for (request_id, context_bucket), configs in sorted(groups.items()):
        if len(configs) < 2:
            continue
        actual = {}
        contexts = []
        for config, samples in configs.items():
            decode = sum(sample["decode_ms"] for sample in samples)
            emitted = sum(sample["emitted"] for sample in samples)
            if emitted > 0:
                actual[config] = decode / emitted
            contexts.extend(sample["context"] for sample in samples)
        if len(actual) < 2:
            continue
        context = int(statistics.median(contexts))
        predicted = {}
        for config, _ in actual.items():
            # Compare decode rates only: set B to the candidate so no switch cost
            # is folded into a pure per-token comparison.
            estimate = predictor.estimate_candidate(
                {"context_tokens": context, "B": config[0], "k": config[1],
                 "remaining": remaining, "round_index": 1},
                config[0], config[1])
            if estimate.unit_ms is not None:
                predicted[config] = estimate.unit_ms
        if len(predicted) < 2:
            continue
        scored_groups += 1
        predicted_order = sorted(predicted, key=lambda c: predicted[c])
        actual_order = sorted(actual, key=lambda c: actual[c])
        oracle = actual[actual_order[0]]
        best_predicted = predicted_order[0]
        if best_predicted == actual_order[0]:
            top1_hits += 1
        regrets.append(actual[best_predicted] / oracle if oracle > 0 else None)
        correlations.append(spearman(actual_order, predicted_order))
        if best_predicted != actual_order[0]:
            wrong_choices.append({
                "request": request_id,
                "context_bucket": context_bucket,
                "context": context,
                "predicted_choice": f"B={best_predicted[0]} k={best_predicted[1]}",
                "measured_best": f"B={actual_order[0][0]} k={actual_order[0][1]}",
                "predicted_rate_ms": round(predicted[best_predicted], 3),
                "measured_rate_of_choice_ms": round(actual[best_predicted], 3),
                "measured_best_rate_ms": round(oracle, 3),
                "regret": round(actual[best_predicted] / oracle, 4) if oracle else None,
                "measured_rates": {f"B={b} k={k}": round(rate, 3) for (b, k), rate in sorted(actual.items(), key=str)},
                "predicted_rates": {f"B={b} k={k}": round(rate, 3) for (b, k), rate in sorted(predicted.items(), key=str)},
            })
    clean_regrets = [r for r in regrets if r is not None]
    clean_correlations = [c for c in correlations if c is not None]
    return {
        "groups_scored": scored_groups,
        "top1_agreement_pct": round(top1_hits / scored_groups * 100, 1) if scored_groups else None,
        "mean_regret": round(statistics.fmean(clean_regrets), 4) if clean_regrets else None,
        "worst_regret": round(max(clean_regrets), 4) if clean_regrets else None,
        "mean_spearman": round(statistics.fmean(clean_correlations), 4) if clean_correlations else None,
    }


def switch_error(predictor, trials, fit_ids):
    """Holdout error of switch-cost prediction, if trials were supplied."""
    pairs, covered, total = [], 0, 0
    for trial in trials:
        if trial.get("id") in fit_ids:
            continue
        total += 1
        context = trial.get("context_tokens") or trial.get("context")
        actual = trial.get("switch_ms")
        if context is None or actual is None:
            continue
        predicted = predictor.switch_cost(context, trial.get("old_B"), trial.get("new_B"),
                                          action=trial.get("action"))
        if predicted is None:
            continue
        covered += 1
        pairs.append((actual, predicted))
    if not pairs:
        return {"trials_scored": total, "trials_covered": covered,
                "note": "no holdout switch trials could be scored"}
    return {
        "trials_scored": total,
        "trials_covered": covered,
        "switch_mae_ms": mae(pairs),
        "switch_mape_pct": mape(pairs),
    }


def overhead(predictor, records, candidates, repeats=400):
    """Runtime of the predictor relative to the round it tries to save."""
    states = [
        {
            "context_tokens": round_record.get("context_tokens") or 0,
            "B": round_record.get("applied_B"),
            "k": round_record.get("k"),
            "remaining": None,
            "round_index": round_record.get("round_index"),
        }
        for record in records
        for round_record in record.get("rounds") or ()
        if round_record.get("round_index") != 0
    ]
    if not states:
        return {"note": "no rounds to profile"}
    durations = []
    for _ in range(repeats):
        for state in states:
            started = time.perf_counter()
            predictor.predict(state, candidates)
            durations.append((time.perf_counter() - started) * 1e6)
    durations.sort()
    mean_us = statistics.fmean(durations)
    round_samples = [
        clean_decode_ms(round_record)
        for record in records
        for round_record in record.get("rounds") or ()
        if round_record.get("round_index") != 0
    ]
    round_samples = [value for value in round_samples if value]
    median_round = statistics.median(round_samples) if round_samples else None
    return {
        "calls": len(durations),
        "candidates_per_call": len(candidates),
        "mean_us": round(mean_us, 3),
        "p95_us": round(durations[int(len(durations) * 0.95) - 1], 3),
        "median_round_ms_reference": round(median_round, 3) if median_round else None,
        "overhead_pct_of_round": round(mean_us / 1000 / median_round * 100, 3)
        if median_round else None,
        "note": "mean_us and p95_us are real CPU measurements of this module. The "
                "percentage is relative to the round duration found in the supplied "
                "logs, so on synthetic data it checks the ratio only.",
    }


# -- entry point -----------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", required=True,
                        help="directory of calibration record JSON files")
    parser.add_argument("--switches", help="optional JSON list of raw switch trials")
    parser.add_argument("--output", required=True, help="directory for the report")
    parser.add_argument("--holdout", type=float, default=0.34,
                        help="fraction of requests held out (default 0.34)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--remaining", type=int, default=None,
                        help="output budget used when scoring; omit to score without clamping")
    parser.add_argument("--budgets", default="128,512")
    parser.add_argument("--ks", default="2,4")
    args = parser.parse_args(argv)

    records, skipped = load_records(args.records)
    extra = [record for record in records if record.get("split") != "dev"]
    if extra:
        print(f"warning: ignoring {len(extra)} record(s) not marked split=dev; "
              f"the predictor is fitted and scored on development data only")
        records = [record for record in records if record.get("split") == "dev"]

    fit_records, holdout_records = split_requests(records, args.holdout, args.seed)
    assert_disjoint(fit_records, holdout_records)

    switches = []
    if args.switches:
        payload = read_json(args.switches)
        switches = payload if isinstance(payload, list) else payload.get("switches", [])
    predictor = CostPredictor.fit(
        fit_records, switches,
        {"fit_split": "dev", "holdout_fraction": args.holdout, "seed": args.seed,
         "data_source": data_source(records)})

    candidates = [(int(b), int(k)) for b in args.budgets.split(",") for k in args.ks.split(",")]
    wrong_choices = []
    groups = group_holdout_rounds(holdout_records)

    report = {
        "data_source": data_source(records),
        "caveat": SYNTHETIC_WARNING if data_source(records) == "synthetic" else (
            "Measured development logs; holdout requests were never used for fitting."),
        "source_directory": str(Path(args.records)),
        "skipped_files": skipped,
        "split": {
            "holdout_fraction": args.holdout,
            "seed": args.seed,
            "fit_requests": sorted({r.get("id") for r in fit_records}),
            "holdout_requests": sorted({r.get("id") for r in holdout_records}),
            "fit_records": len(fit_records),
            "holdout_records": len(holdout_records),
        },
        "table": {
            "rows": len(predictor.rows),
            "switch_rows": len(predictor.switches),
            "configs": sorted({(r["B"], r["k"]) for r in predictor.rows}, key=str),
            "context_buckets": sorted({r["bucket"] for r in predictor.rows}),
        },
        "round_error": round_error(predictor, holdout_records, args.remaining),
        "ranking": ranking(predictor, groups, args.remaining, wrong_choices),
        "switch_error": switch_error(predictor, switches, {r.get("id") for r in fit_records})
        if switches else {"note": "no --switches file supplied"},
        "predictor_overhead": overhead(predictor, holdout_records, candidates),
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictor-validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "predictor-table.json").write_text(
        json.dumps(predictor.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    if wrong_choices:
        with (output / "predictor-wrong-choices.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "request", "context_bucket", "context", "predicted_choice", "measured_best",
                "predicted_rate_ms", "measured_rate_of_choice_ms", "measured_best_rate_ms", "regret"])
            writer.writeheader()
            for row in wrong_choices:
                writer.writerow({key: row[key] for key in writer.fieldnames})

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nwrote {output / 'predictor-validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
