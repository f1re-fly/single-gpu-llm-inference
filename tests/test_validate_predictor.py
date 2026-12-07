"""Tests for the member 4 validation script (scripts/validate_predictor.py).

These exercise the ranking and error metrics in memory so they cost no GPU and
no filesystem, which keeps them runnable on a machine without torch.
"""

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from optimizer.predictor import CostPredictor
from scripts.validate_predictor import (
    group_holdout_rounds,
    mae,
    mape,
    ranking,
    round_error,
    spearman,
)


def round_record(index, context, budget, k, decode_ms, emitted):
    """A round as the engine records it: round_ms includes control and switch."""
    return {"round_index": index, "context_tokens": context, "applied_B": budget,
            "k": k, "emitted_tokens": emitted, "round_ms": decode_ms,
            "switch_ms": 0.0, "control_ms": 0.0}


def record(request_id, rounds):
    return {"id": request_id, "split": "dev", "rounds": rounds}


def predictor(rows):
    return CostPredictor(rows)


class MetricTests(unittest.TestCase):
    def test_mae(self):
        self.assertAlmostEqual(mae([(10.0, 12.0), (20.0, 18.0)]), 2.0)
        self.assertIsNone(mae([]))

    def test_mape_skips_zero_actuals(self):
        self.assertAlmostEqual(mape([(10.0, 11.0), (0.0, 5.0)]), 10.0)

    def test_spearman_extremes(self):
        order = [(128, 2), (128, 4), (512, 2)]
        self.assertAlmostEqual(spearman(order, order), 1.0)
        self.assertAlmostEqual(spearman(order, list(reversed(order))), -1.0)

    def test_spearman_rejects_mismatched_inputs(self):
        self.assertIsNone(spearman([(1, 2)], [(1, 2), (3, 4)]))


class RoundErrorTests(unittest.TestCase):
    def test_coverage_and_error_are_reported_separately(self):
        rows = [{"B": 128, "k": 2, "bucket": 8, "ms_per_token": 10.0,
                 "round_ms": 20.0, "emitted_tokens": 2.0, "samples": 1}]
        records = [record("r1", [round_record(0, 300, 128, 2, 999.0, 1),
                                 round_record(1, 300, 128, 2, 22.0, 2),
                                 round_record(2, 300, 128, 8, 30.0, 2)])]
        result = round_error(predictor(rows), records, remaining=None)
        # The prefill round is excluded and the unmeasured k=8 is not scored.
        self.assertEqual(result["rounds_scored"], 2)
        self.assertEqual(result["rounds_covered"], 1)
        self.assertAlmostEqual(result["coverage_pct"], 50.0)
        self.assertAlmostEqual(result["round_mae_ms"], 2.0)


class RankingTests(unittest.TestCase):
    def rows(self):
        return [
            # Deliberately wrong about which configuration is cheaper.
            {"B": 128, "k": 2, "bucket": 8, "ms_per_token": 5.0,
             "round_ms": 10.0, "emitted_tokens": 2.0, "samples": 1},
            {"B": 512, "k": 2, "bucket": 8, "ms_per_token": 9.0,
             "round_ms": 18.0, "emitted_tokens": 2.0, "samples": 1},
        ]

    def records(self):
        return [record("r1", [
            round_record(1, 300, 128, 2, 20.0, 2),   # 10 ms/token
            round_record(1, 300, 512, 2, 12.0, 2),   # 6 ms/token is the real best
        ])]

    def test_wrong_choice_is_reported_with_regret(self):
        wrong = []
        result = ranking(predictor(self.rows()), group_holdout_rounds(self.records()),
                         remaining=None, wrong_choices=wrong)
        self.assertEqual(result["groups_scored"], 1)
        self.assertAlmostEqual(result["top1_agreement_pct"], 0.0)
        self.assertEqual(len(wrong), 1)
        self.assertEqual(wrong[0]["predicted_choice"], "B=128 k=2")
        self.assertEqual(wrong[0]["measured_best"], "B=512 k=2")
        # Picking the 10 ms/token config when 6 exists costs 1.667x.
        self.assertAlmostEqual(wrong[0]["regret"], 1.6667, places=3)
        self.assertAlmostEqual(result["mean_regret"], 1.6667, places=3)
        self.assertAlmostEqual(result["mean_spearman"], -1.0)

    def test_correct_choice_produces_no_warning(self):
        rows = [
            {"B": 128, "k": 2, "bucket": 8, "ms_per_token": 10.0,
             "round_ms": 20.0, "emitted_tokens": 2.0, "samples": 1},
            {"B": 512, "k": 2, "bucket": 8, "ms_per_token": 6.0,
             "round_ms": 12.0, "emitted_tokens": 2.0, "samples": 1},
        ]
        wrong = []
        result = ranking(predictor(rows), group_holdout_rounds(self.records()),
                         remaining=None, wrong_choices=wrong)
        self.assertEqual(wrong, [])
        self.assertAlmostEqual(result["top1_agreement_pct"], 100.0)
        self.assertAlmostEqual(result["mean_regret"], 1.0)

    def test_single_configuration_group_is_not_ranked(self):
        records = [record("r1", [round_record(1, 300, 128, 2, 20.0, 2)])]
        result = ranking(predictor(self.rows()), group_holdout_rounds(records),
                         remaining=None, wrong_choices=[])
        self.assertEqual(result["groups_scored"], 0)
        self.assertIsNone(result["top1_agreement_pct"])

    def test_unmeasured_configurations_are_skipped_not_guessed(self):
        records = [record("r1", [
            round_record(1, 300, 128, 2, 20.0, 2),
            round_record(1, 300, 512, 4, 12.0, 2),   # k=4 never measured
        ])]
        result = ranking(predictor(self.rows()), group_holdout_rounds(records),
                         remaining=None, wrong_choices=[])
        # Only one scorable configuration remains, so the group cannot be ranked.
        self.assertEqual(result["groups_scored"], 0)


if __name__ == "__main__":
    unittest.main()
