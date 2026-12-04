import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from optimizer.cache import keep_indices
from optimizer.experiments import Experiment, digest, load_suite, save_json, read_json
from optimizer.policy import CostTable, Policy


class CacheIndexTests(unittest.TestCase):
    def test_sink_recent_disjoint_and_zero_recent(self):
        self.assertEqual(keep_indices(list(range(10)), 5, 2), [0, 1, 7, 8, 9])
        self.assertEqual(keep_indices(list(range(10)), 2, 4), [0, 1])
        self.assertEqual(keep_indices(list(range(3)), None), [0, 1, 2])
        self.assertEqual(keep_indices(list(range(10)), 3, 0), [7, 8, 9])

    def test_invalid_budget_is_rejected_even_for_empty_cache(self):
        for B in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                keep_indices([], B)


class PolicyTests(unittest.TestCase):
    def test_invalid_switch_measurements_cannot_trigger_expansion(self):
        state = {"B": 128, "k": 2, "remaining": 64, "context_tokens": 300, "round_index": 10}
        for cost in (-100, float("nan"), float("inf")):
            table = self.table(switch=cost)
            self.assertIsNone(table.switch_cost(300, 128, 512))
            policy = Policy("joint", 128, 2, [128, 512], [2], table)
            self.assertEqual(policy.decide(state)[:2], (128, 2))

    def test_invalid_controller_settings(self):
        for settings in ({"horizon": 0}, {"hold_rounds": -1}, {"min_gain": float("nan")}):
            with self.assertRaises(ValueError):
                Policy("joint", 128, 2, [128], [2], **settings)

    def table(self, switch=100):
        return CostTable([{"B": 128, "k": 2, "bucket": 8, "ms_per_token": 10},
                          {"B": 512, "k": 2, "bucket": 8, "ms_per_token": 5}],
                         [{"old_B": 128, "new_B": 512, "bucket": 8, "switch_ms": switch}])

    def test_cost_hold_and_ablation(self):
        state = {"B": 128, "k": 2, "remaining": 10, "context_tokens": 300, "round_index": 10}
        make = lambda mode: Policy(mode, 128, 2, [128, 512], [2], self.table())
        self.assertEqual(make("joint").decide(state)[:2], (128, 2))
        self.assertEqual(make("ignore_switch_cost").decide(state)[:2], (512, 2))
        state["remaining"] = 64
        self.assertEqual(make("joint").decide(state)[:2], (512, 2))
        state["round_index"] = 0
        self.assertEqual(make("joint").decide(state)[:2], (128, 2))

    def test_unknown_cost_cannot_trigger_expansion(self):
        table = self.table(); table.switches = []
        policy = Policy("joint", 128, 2, [128, 512], [2], table)
        state = {"B": 128, "k": 2, "remaining": 64, "context_tokens": 300, "round_index": 10}
        self.assertEqual(policy.decide(state)[:2], (128, 2))

    def test_dynamic_k_does_not_change_B(self):
        table = CostTable([{"B": 128, "k": 2, "bucket": 8, "ms_per_token": 10},
                           {"B": 128, "k": 4, "bucket": 8, "ms_per_token": 4},
                           {"B": 512, "k": 2, "bucket": 8, "ms_per_token": 1},
                           {"B": 512, "k": 4, "bucket": 8, "ms_per_token": 1}],
                          [{"old_B": 128, "new_B": 512, "bucket": 8, "switch_ms": 1}])
        policy = Policy("dynamic_k", 128, 2, [128, 512], [2, 4], table)
        state = {"B": 128, "k": 2, "remaining": 64, "context_tokens": 300, "round_index": 10}
        self.assertEqual(policy.decide(state)[:2], (128, 4))
        # k may change every round, including during the B hold interval.
        state["round_index"] = 0
        self.assertEqual(policy.decide(state)[:2], (128, 4))

    def test_dynamic_b_does_not_change_k_and_respects_hold(self):
        table = CostTable([{"B": 128, "k": 2, "bucket": 8, "ms_per_token": 10},
                           {"B": 128, "k": 4, "bucket": 8, "ms_per_token": 1},
                           {"B": 512, "k": 2, "bucket": 8, "ms_per_token": 5},
                           {"B": 512, "k": 4, "bucket": 8, "ms_per_token": 1}],
                          [{"old_B": 128, "new_B": 512, "bucket": 8, "switch_ms": 100}])
        policy = Policy("dynamic_b", 128, 2, [128, 512], [2, 4], table)
        state = {"B": 128, "k": 2, "remaining": 64, "context_tokens": 300, "round_index": 10}
        self.assertEqual(policy.decide(state)[:2], (512, 2))
        # Default hold_rounds=8 blocks a B change when last_switch is still 0.
        state["round_index"] = 0
        self.assertEqual(policy.decide(state)[:2], (128, 2))

    def test_test_split_never_fits_predictor(self):
        with self.assertRaises(ValueError):
            CostTable.fit([{"split": "test", "rounds": []}], [], {})

    def test_fit_excludes_prefill_and_weights_by_emitted_tokens(self):
        rounds = [{"round_index": i, "applied_B": 128, "k": 2, "context_tokens": 300,
                   "round_ms": ms, "emitted_tokens": n}
                  for i, ms, n in [(0, 10000, 1), (1, 20, 2), (2, 40, 4)]]
        table = CostTable.fit([{"split": "dev", "rounds": rounds}], [], {})
        self.assertEqual(table.estimate(300, 128, 2), 10)


class ExperimentTests(unittest.TestCase):
    def test_report_rejects_duplicate_and_invalid_measurements(self):
        from optimizer.report import summarize
        for problem in ("duplicate", "duration", "tokens"):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                save_json(root / "manifest.json", {"fingerprint": "f"})
                record = {"method": "ordinary", "id": "a", "repeat": 0,
                          "seconds": 1, "fingerprint": "f", "profiled": False,
                          "correct": True, "tokens": [1], "reference_tokens": [1], "output_tokens": 1}
                if problem == "duration":
                    record["seconds"] = 0
                if problem == "tokens":
                    record["reference_tokens"] = [2]
                save_json(root / "records/benchmark/a.json", record)
                if problem == "duplicate":
                    save_json(root / "records/benchmark/b.json", record)
                with self.assertRaises(ValueError):
                    summarize(root)

    def test_resume_does_not_hide_previous_correctness_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = object.__new__(Experiment)
            experiment.output = Path(directory)
            experiment.identity = "code-id"
            row = {"id": "sample"}
            key = digest(["sample", "fixed", 128, 2, 0, "benchmark"])[:24]
            save_json(Path(directory) / "records" / "benchmark" / f"{key}.json",
                      {"fingerprint": "code-id", "correct": False})
            with self.assertRaises(RuntimeError):
                experiment.measurement(row, "fixed", 128, 2, 0, "benchmark")

    def test_report_uses_paired_total_time_and_flags_incomplete_suite(self):
        from optimizer.report import summarize
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_json(root / "manifest.json", {"fingerprint": "f", "test_ids": ["a", "b"],
                      "suite": {"repeats": 1}, "gpu": "test fixture", "torch": "fixture",
                      "transformers": "fixture"})
            for method, durations in (("ordinary", [10, 20]), ("fixed", [5, 10]), ("joint", [2, 8])):
                for sample, seconds in zip(["a", "b"], durations):
                    save_json(root / "records" / "benchmark" / f"{method}-{sample}.json",
                              {"method": method, "id": sample, "repeat": 0, "seconds": seconds,
                               "fingerprint": "f", "profiled": False, "correct": True, "rounds": [],
                               "output_tokens": 10, "peak_allocated_bytes": 1024})
            with patch("builtins.print"):
                rows = summarize(root)
            joint = next(r for r in rows if r["method"] == "joint")
            self.assertEqual(joint["speedup_vs_ordinary"], 3)
            self.assertEqual(joint["speedup_vs_dev_best_fixed"], 1.5)
            self.assertFalse(read_json(root / "completion.json")["complete"])
            self.assertTrue((root / "report.html").exists())

    def test_default_suite_has_disjoint_splits(self):
        root = Path(__file__).resolve().parents[1]
        suite, config, rows = load_suite(root / "configs" / "project.json")
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({r["prompt"] for r in rows}), 12)
        self.assertEqual(config.max_new_tokens, suite["max_new_tokens"])

    def test_atomic_result_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "result.json"
            save_json(path, {"correct": False, "tokens": [1, 2]})
            self.assertFalse(read_json(path)["correct"])
            self.assertFalse(path.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
