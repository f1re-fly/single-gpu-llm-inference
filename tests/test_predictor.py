"""Member 4 acceptance tests: causal cost predictor and request level split."""

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from optimizer.policy import CostTable, Policy, bucket
from optimizer.predictor import (
    LEVEL_EXACT,
    LEVEL_NEAREST_BUCKET,
    LEVEL_RATE_ONLY,
    LEVEL_UNMEASURED,
    CostPredictor,
    assert_disjoint,
    clean_decode_ms,
    emitted_ceiling,
    split_requests,
)


def make_round(index=1, context=300, B=128, k=2, emitted=2,
               round_ms=20.0, switch_ms=0.0, control_ms=0.0, **extra):
    record = {
        "round_index": index, "context_tokens": context, "applied_B": B, "k": k,
        "candidate_tokens": k, "accepted_tokens": max(k - 1, 0),
        "emitted_tokens": emitted, "round_ms": round_ms,
        "switch_ms": switch_ms, "control_ms": control_ms,
        "switch_success": True, "rebuilt": False, "decision_reason": "test",
    }
    record.update(extra)
    return record


def make_record(request_id, split="dev", rounds=(), **extra):
    record = {"id": request_id, "split": split, "rounds": list(rounds)}
    record.update(extra)
    return record


def state(context=300, B=128, k=2, remaining=64, **extra):
    payload = {"context_tokens": context, "B": B, "k": k,
               "round_index": 1, "remaining": remaining}
    payload.update(extra)
    return payload


class FittingTests(unittest.TestCase):
    def test_test_split_is_refused(self):
        with self.assertRaises(ValueError):
            CostPredictor.fit([make_record("a", "test", [make_round()])], [], {})

    def test_prefill_round_is_excluded(self):
        rounds = [make_round(0, round_ms=5000.0, emitted=1), make_round(1, round_ms=20.0, emitted=2)]
        predictor = CostPredictor.fit([make_record("a", "dev", rounds)], [], {})
        # A 5000 ms prefill must not contaminate the steady-state decode rate.
        self.assertAlmostEqual(predictor.estimate(300, 128, 2), 10.0)

    def test_switch_and_control_overhead_is_removed(self):
        rounds = [make_round(1, round_ms=20.0, switch_ms=5.0, control_ms=1.0, emitted=2)]
        predictor = CostPredictor.fit([make_record("a", "dev", rounds)], [], {})
        self.assertAlmostEqual(predictor.estimate(300, 128, 2), 7.0)
        estimate = predictor.estimate_candidate(state(), 128, 2)
        self.assertAlmostEqual(estimate.round_ms, 14.0)

    def test_unusable_rounds_are_skipped_not_imputed(self):
        rounds = [make_round(1, round_ms=None), make_round(2, emitted=0)]
        predictor = CostPredictor.fit([make_record("a", "dev", rounds)], [], {})
        self.assertEqual(predictor.rows, [])
        self.assertIsNone(predictor.estimate(300, 128, 2))

    def test_round_and_emitted_aggregates(self):
        rounds = [make_round(1, emitted=2, round_ms=20.0), make_round(2, emitted=4, round_ms=40.0)]
        predictor = CostPredictor.fit([make_record("a", "dev", rounds)], [], {})
        row = predictor.rows[0]
        self.assertEqual(row["samples"], 2)
        self.assertAlmostEqual(row["emitted_tokens"], 3.0)
        self.assertAlmostEqual(row["round_ms"], 30.0)
        self.assertAlmostEqual(row["ms_per_token"], 10.0)

    def test_fit_round_trips_through_legacy_class(self):
        rounds = [make_round(1, emitted=2, round_ms=20.0)]
        predictor = CostPredictor.fit([make_record("a", "dev", rounds)], [], {"fit_split": "dev"})
        payload = predictor.to_dict()
        self.assertEqual(set(payload), {"rows", "switches", "metadata"})
        # Both the old and the new class must be constructible from the file.
        self.assertAlmostEqual(CostTable(**payload).estimate(300, 128, 2), 10.0)
        self.assertAlmostEqual(CostPredictor(**payload).estimate(300, 128, 2), 10.0)


class EstimateTests(unittest.TestCase):
    def predictor(self):
        rounds = [make_round(1, context=300, B=128, k=2, emitted=2, round_ms=20.0),
                  make_round(1, context=300, B=128, k=4, emitted=3, round_ms=60.0),
                  make_round(1, context=300, B=512, k=2, emitted=2.5, round_ms=25.0)]
        switches = [{"old_B": 128, "new_B": 512, "bucket": bucket(300), "switch_ms": 40.0}]
        return CostPredictor.fit([make_record("a", "dev", rounds)], switches, {})

    def test_one_estimate_per_candidate(self):
        estimates = self.predictor().predict(state(), [(128, 2), (128, 4), (512, 2)])
        self.assertEqual([(e.B, e.k) for e in estimates], [(128, 2), (128, 4), (512, 2)])
        self.assertTrue(all(e.feasible for e in estimates))

    def test_round_cost_and_emitted_count(self):
        estimate = self.predictor().estimate_candidate(state(), 128, 2)
        self.assertEqual(estimate.fallback, LEVEL_EXACT)
        self.assertAlmostEqual(estimate.expected_emitted_tokens, 2.0)
        self.assertAlmostEqual(estimate.round_ms, 20.0)
        self.assertAlmostEqual(estimate.unit_ms, 10.0)
        self.assertAlmostEqual(estimate.switch_ms, 0.0)

    def test_unmeasured_configuration_is_not_assumed_cheap(self):
        estimate = self.predictor().estimate_candidate(state(), 128, 8)
        self.assertFalse(estimate.feasible)
        self.assertIsNone(estimate.round_ms)
        self.assertIsNone(estimate.expected_emitted_tokens)
        self.assertIsNone(estimate.unit_ms)
        self.assertEqual(estimate.fallback, LEVEL_UNMEASURED)
        self.assertIn("not assumed cheap", estimate.reason)

    def test_unmeasured_switch_cost_stays_unknown(self):
        estimate = self.predictor().estimate_candidate(state(), 512, 2)
        self.assertAlmostEqual(estimate.switch_ms, 40.0)
        # The reverse direction was never measured: never assume it is free.
        back = self.predictor().estimate_candidate(state(B=512), 128, 2)
        self.assertIsNone(back.switch_ms)
        self.assertIn("not assume free", back.reason)

    def test_same_budget_needs_no_switch(self):
        estimate = self.predictor().estimate_candidate(state(B=128), 128, 2)
        self.assertEqual(estimate.switch_ms, 0.0)

    def test_nearest_bucket_fallback_is_labelled(self):
        # Only bucket 8 (context 256-511) was measured; ask at context 1000 (bucket 9).
        estimate = self.predictor().estimate_candidate(state(context=1000), 128, 2)
        self.assertTrue(estimate.feasible)
        self.assertEqual(estimate.fallback, LEVEL_NEAREST_BUCKET)
        self.assertIn("bucket distance 1", estimate.reason)

    def test_expected_output_is_clamped_by_remaining_budget(self):
        tight = self.predictor().estimate_candidate(state(remaining=1, k=4), 128, 4)
        self.assertAlmostEqual(tight.expected_emitted_tokens, 1.0)
        self.assertIn("clamped", tight.reason)
        # Plenty of budget: the measured mean is kept.
        roomy = self.predictor().estimate_candidate(state(remaining=64, k=4), 128, 4)
        self.assertAlmostEqual(roomy.expected_emitted_tokens, 3.0)

    def test_missing_emitted_count_degrades_to_rate_only(self):
        legacy = CostPredictor([{"B": 128, "k": 2, "bucket": bucket(300), "ms_per_token": 9.0}], [], {})
        estimate = legacy.estimate_candidate(state(), 128, 2)
        self.assertTrue(estimate.feasible)
        self.assertEqual(estimate.fallback, LEVEL_RATE_ONLY)
        self.assertIsNone(estimate.round_ms)
        self.assertAlmostEqual(estimate.unit_ms, 9.0)

    def test_ranking_puts_feasible_cheapest_first(self):
        ranked = self.predictor().rank(state(), [(128, 2), (128, 4), (512, 2), (512, 4)])
        self.assertEqual([(e.B, e.k) for e in ranked[:3]], [(128, 2), (512, 2), (128, 4)])
        self.assertFalse(ranked[-1].feasible)
        self.assertEqual((ranked[-1].B, ranked[-1].k), (512, 4))

    def test_remaining_zero_makes_every_round_infeasible(self):
        estimate = self.predictor().estimate_candidate(state(remaining=0), 128, 2)
        self.assertFalse(estimate.feasible)


class SwitchCostTests(unittest.TestCase):
    def test_equal_budgets_are_free(self):
        self.assertEqual(CostPredictor().switch_cost(300, 128, 128), 0.0)

    def test_unmeasured_switch_is_none_not_zero(self):
        self.assertIsNone(CostPredictor().switch_cost(300, 128, 512))

    def test_action_filter_and_legacy_rows(self):
        switches = [{"old_B": 128, "new_B": 512, "bucket": bucket(300), "switch_ms": 10.0, "action": "shrink"},
                    {"old_B": 128, "new_B": 512, "bucket": bucket(300), "switch_ms": 90.0, "action": "expand"}]
        predictor = CostPredictor(switches=switches)
        self.assertEqual(predictor.switch_cost(300, 128, 512, action="shrink"), 10.0)
        self.assertEqual(predictor.switch_cost(300, 128, 512, action="expand"), 90.0)
        # No action requested: both rows are acceptable evidence.
        self.assertEqual(predictor.switch_cost(300, 128, 512), 50.0)
        # Rows without an action field stay usable for any request.
        legacy = CostPredictor(switches=[{"old_B": 128, "new_B": 512, "bucket": 8, "switch_ms": 7.0}])
        self.assertEqual(legacy.switch_cost(300, 128, 512, action="expand"), 7.0)


class CompatibilityTests(unittest.TestCase):
    def test_policy_can_use_the_predictor_directly(self):
        rounds = [make_round(1, context=300, B=128, k=2, emitted=2, round_ms=20.0),
                  make_round(1, context=300, B=128, k=4, emitted=3, round_ms=20.0)]
        predictor = CostPredictor.fit([make_record("a", "dev", rounds)], [], {})
        policy = Policy("dynamic_k", 128, 2, [128], [2, 4], predictor)
        chosen, k, reason = policy.decide(state())
        # Round costs are equal but k=4 emits more tokens, so its per-token rate
        # is lower and a rate-weighted controller should prefer it.
        self.assertEqual((chosen, k), (128, 4))
        self.assertIsInstance(reason, str)

    def test_predictor_without_data_keeps_configuration(self):
        policy = Policy("joint", 128, 2, [128, 512], [2], CostPredictor())
        self.assertEqual(policy.decide(state())[:2], (128, 2))


class CeilingTests(unittest.TestCase):
    def test_formula_matches_commit_rule(self):
        self.assertEqual(emitted_ceiling(4, 64), 5)
        self.assertEqual(emitted_ceiling(4, 3), 3)
        self.assertEqual(emitted_ceiling(2, 1), 1)
        self.assertEqual(emitted_ceiling(4, 0), 0)

    def test_clean_decode_ms_never_goes_negative(self):
        self.assertEqual(clean_decode_ms({"round_ms": 5.0, "switch_ms": 9.0, "control_ms": 0.0}), 0.0)
        self.assertIsNone(clean_decode_ms({"round_ms": None}))


class SplitTests(unittest.TestCase):
    def records(self, count=6):
        return [make_record(f"req-{index}", "dev", [make_round(1)]) for index in range(count)]

    def test_split_is_disjoint_and_both_sides_nonempty(self):
        records = self.records()
        fit, held = split_requests(records, holdout=0.34, seed=0)
        assert_disjoint(fit, held)
        self.assertTrue(fit)
        self.assertTrue(held)
        self.assertEqual(len(fit) + len(held), len(records))

    def test_split_is_deterministic_regardless_of_input_order(self):
        records = self.records()
        first = split_requests(records, seed=7)
        second = split_requests(list(reversed(records)), seed=7)
        self.assertEqual([r["id"] for r in first[0]], [r["id"] for r in second[0]])
        self.assertEqual([r["id"] for r in first[1]], [r["id"] for r in second[1]])

    def test_seed_changes_the_split(self):
        records = self.records(12)
        self.assertNotEqual([r["id"] for r in split_requests(records, seed=0)[1]],
                            [r["id"] for r in split_requests(records, seed=1)[1]])

    def test_disjoint_guard_catches_leaks(self):
        shared = make_record("req-0", "dev", [make_round(1)])
        with self.assertRaises(ValueError):
            assert_disjoint([shared], [shared])

    def test_single_request_cannot_be_split(self):
        with self.assertRaises(ValueError):
            split_requests(self.records(1))

    def test_rounds_of_one_request_never_straddle(self):
        records = [make_record("req-a", "dev", [make_round(1), make_round(2)]),
                   make_record("req-b", "dev", [make_round(1), make_round(2)]),
                   make_record("req-c", "dev", [make_round(1), make_round(2)])]
        fit, held = split_requests(records, holdout=0.5, seed=3)
        fit_ids = {r["id"] for r in fit}
        held_ids = {r["id"] for r in held}
        self.assertEqual(fit_ids & held_ids, set())
        self.assertEqual(fit_ids | held_ids, {"req-a", "req-b", "req-c"})


if __name__ == "__main__":
    unittest.main()
