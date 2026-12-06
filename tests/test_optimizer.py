import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from optimizer.cache import keep_indices
from optimizer.experiments import BENCHMARK_METHODS, Experiment, benchmark_plan, digest, load_suite, save_json, read_json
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

    def test_sink_counts_larger_than_position_list_and_budget_none(self):
        self.assertEqual(keep_indices([10, 20], 5, 4), [0, 1])
        self.assertEqual(keep_indices(list(range(8)), None, 3), list(range(8)))

    def test_invalid_sink_count_is_rejected(self):
        for sinks in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                keep_indices(list(range(8)), 4, sinks)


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
                      "transformers": "fixture", "data_note": "Retrieval & summary workload"})
            for method, durations in (("ordinary", [10, 20]), ("fixed", [5, 10]), ("joint", [2, 8])):
                for sample, seconds in zip(["a", "b"], durations):
                    event = {"candidate_tokens": 4, "accepted_tokens": 2, "draft_kv_bytes": 128,
                             "rebuilt": False, "switch_success": True, "switch_ms": 0, "control_ms": 0}
                    if method == "joint" and sample == "a":
                        event.update(rebuilt=True, switch_action="rebuild", switch_ms=4,
                                     switch_peak_allocated_bytes=2**30, switch_extra_allocated_bytes=2**25)
                    if method == "joint" and sample == "b":
                        event["switch_action"] = "resize_only"
                    save_json(root / "records" / "benchmark" / f"{method}-{sample}.json",
                              {"method": method, "id": sample, "repeat": 0, "seconds": seconds,
                               "fingerprint": "f", "profiled": False, "correct": True,
                               "rounds": [event], "output_tokens": 10, "peak_allocated_bytes": 2**30})
            with patch("builtins.print"):
                rows = summarize(root)
            joint = next(r for r in rows if r["method"] == "joint")
            self.assertEqual(joint["speedup_vs_ordinary"], 3)
            self.assertEqual(joint["speedup_vs_dev_best_fixed"], 1.5)
            self.assertEqual(joint["acceptance"], 0.5)
            self.assertEqual(joint["mean_draft_kv_bytes"], 128)
            self.assertEqual(joint["max_draft_kv_bytes"], 128)
            self.assertEqual(joint["max_switch_peak_GiB"], 1)
            self.assertEqual(joint["max_rebuild_extra_MiB"], 32)
            self.assertEqual(joint["budget_only_switches"], 1)
            self.assertIsNone(next(r["max_switch_peak_GiB"] for r in rows if r["method"] == "fixed"))
            self.assertFalse(read_json(root / "completion.json")["complete"])
            self.assertIn("Retrieval &amp; summary workload", (root / "report.html").read_text(encoding="utf-8"))

    def test_default_suite_has_disjoint_splits(self):
        root = Path(__file__).resolve().parents[1]
        suite, config, rows = load_suite(root / "configs" / "project.json")
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({r["prompt"] for r in rows}), 12)
        self.assertEqual(config.max_new_tokens, suite["max_new_tokens"])

    def test_benchmark_plan_matches_actual_queue(self):
        root = Path(__file__).resolve().parents[1]
        suite, config, rows = load_suite(root / "configs" / "project.json")
        plan = benchmark_plan(suite, config, rows)
        expected = [(job["id"], job["method"], job["repeat"]) for job in plan["jobs"]]
        self.assertEqual(len(set(expected)), plan["expected_benchmark_runs"])
        self.assertEqual(plan["expected_benchmark_runs"], 162)
        self.assertEqual({sample_id for sample_id, _, _ in expected}, set(plan["sample_ids"]["test"]))
        self.assertEqual(expected[0], (plan["sample_ids"]["test"][0], "ordinary", 0))
        self.assertEqual(expected[54], (plan["sample_ids"]["test"][0], "ordinary", 1))
        self.assertEqual(expected[55], (plan["sample_ids"]["test"][0], "ignore_switch_cost", 1))

        measured = []

        def capture(row, method, budget, k, repeat, phase):
            self.assertEqual(budget, None if method == "manual_full" else 128)
            self.assertEqual((k, phase), (2, "benchmark"))
            measured.append((row["id"], method, repeat))

        runner = SimpleNamespace(suite=suite, records=rows, table=object(), best=(128, 2), measurement=capture)
        Experiment.benchmark(runner)
        self.assertEqual(measured, expected)

    def test_public_workload_suites_share_disjoint_source_splits(self):
        root = Path(__file__).resolve().parents[1]
        fp16, target_fp32 = (load_suite(root / "configs" / name) for name in (
            "project_public.json", "project_public_target_fp32.json",
        ))
        suite, config, rows = fp16
        self.assertEqual((config.target_compute_dtype, target_fp32[1].target_compute_dtype), ("float16", "float32"))
        self.assertEqual(rows, target_fp32[2])
        self.assertEqual(len(rows), 24)
        plan = benchmark_plan(suite, config, rows)
        self.assertEqual(len(plan["sample_ids"]["dev"]), 12)
        self.assertEqual(plan["expected_benchmark_runs"], 324)

        sources = {"dev": set(), "test": set()}
        for row in rows:
            source = row["source"]
            sources[row["split"]].add((source["dataset"], source.get("article", source.get("task_id"))))
        self.assertTrue(sources["dev"].isdisjoint(sources["test"]))

    def test_serving_export_preserves_split_order_and_output_cap(self):
        root = Path(__file__).resolve().parents[1]
        suite = root / "configs" / "project_public.json"
        _, config, rows = load_suite(suite)
        command = [sys.executable, "-B", "-m", "scripts.export_serving_workload", "--suite", str(suite)]
        for split, flags in (("test", []), ("dev", ["--split", "dev"])):
            with self.subTest(split=split):
                result = subprocess.run([*command, *flags], cwd=root, capture_output=True, check=True)
                export = [json.loads(line) for line in result.stdout.splitlines()]
                expected = [row for row in rows if row["split"] == split]
                self.assertEqual([row["id"] for row in export], [row["id"] for row in expected])
                self.assertEqual([row["prompt"] for row in export], [row["prompt"] for row in expected])
                self.assertEqual({row["split"] for row in export}, {split})
                self.assertEqual({row["output_tokens"] for row in export}, {config.max_new_tokens})

    def test_atomic_result_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "result.json"
            save_json(path, {"correct": False, "tokens": [1, 2]})
            self.assertFalse(read_json(path)["correct"])
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_benchmark_status_keeps_missing_failed_and_conflicting_jobs_visible(self):
        from scripts.experiment_progress import benchmark_progress

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_json(root / "manifest.json", {"fingerprint": "run", "test_ids": ["sample"],
                      "suite": {"repeats": 1}})
            records = root / "records" / "benchmark"

            def save(name, method, correct=True, fingerprint="run", seconds=1):
                save_json(records / f"{name}.json", {"id": "sample", "method": method, "repeat": 0,
                          "fingerprint": fingerprint, "profiled": False, "correct": correct, "seconds": seconds})

            save("ordinary", "ordinary")
            save("fixed", "fixed", correct=False)
            save("joint-first", "joint")
            save("joint-second", "joint")
            save("mixed", "manual_full", fingerprint="another run")
            save("invalid-duration", "builtin_dynamic", seconds=0)
            (records / "broken.json").write_text("{", encoding="utf-8")
            before = {path: path.read_bytes() for path in root.rglob("*.json")}

            status = benchmark_progress(root)
            self.assertFalse(status["complete"])
            self.assertEqual((status["expected_runs"], status["passed_runs"]), (9, 1))
            self.assertEqual(len(status["pending"]), 6)
            self.assertEqual([job["method"] for job in status["failed"]], ["fixed"])
            self.assertEqual([job["method"] for job in status["conflicts"]], ["joint"])
            self.assertEqual([entry["file"] for entry in status["invalid_records"]],
                             ["broken.json", "invalid-duration.json", "mixed.json"])
            self.assertEqual({path: path.read_bytes() for path in root.rglob("*.json")}, before)

    def test_benchmark_status_checks_paired_ordinary_tokens(self):
        from scripts.experiment_progress import benchmark_progress

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_json(root / "manifest.json", {"fingerprint": "run", "test_ids": ["sample"],
                      "suite": {"repeats": 1}})
            records = root / "records" / "benchmark"
            for method in BENCHMARK_METHODS:
                tokens = [2] if method == "joint" else [1]
                save_json(records / f"{method}.json", {"id": "sample", "method": method, "repeat": 0,
                          "fingerprint": "run", "profiled": False, "correct": True, "seconds": 1,
                          "tokens": tokens, "reference_tokens": tokens, "output_tokens": 1})

            status = benchmark_progress(root)
            self.assertFalse(status["complete"])
            self.assertEqual(status["passed_runs"], len(BENCHMARK_METHODS) - 1)
            self.assertEqual([job["method"] for job in status["failed"]], ["joint"])

            joint = records / "joint.json"
            save_json(joint, {**read_json(joint), "tokens": [1], "reference_tokens": [1]})
            self.assertTrue(benchmark_progress(root)["complete"])


if __name__ == "__main__":
    unittest.main()
