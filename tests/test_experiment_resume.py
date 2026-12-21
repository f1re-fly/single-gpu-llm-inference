"""Exercise the real queue and checkpoint paths with no CUDA dependencies."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.dev import run_dev
from optimizer.experiments import Experiment, read_json, save_json
from scripts.dev_summary import dev_summary
from scripts.experiment_progress import benchmark_progress


class ResumeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        runner = self.runner = object.__new__(Experiment)
        runner.output = Path(directory.name)
        runner.identity = "test-code"
        runner.run_id = "test-run"
        runner.runtime = object()
        runner.config = SimpleNamespace(max_new_tokens=2)
        runner.records = [{"split": "dev", "id": "a", "prompt": "hello"},
                          {"split": "test", "id": "b", "prompt": "held out"}]
        runner.suite = {"ks": [2, 4], "warmups": 1, "repeats": 2}
        save_json(runner.output / "manifest.json", {
            "run_id": runner.run_id, "fingerprint": runner.identity, "commit": None,
            "suite": runner.suite, "dev_ids": ["a"], "test_ids": ["b"],
        })
        inputs = {"input_ids": SimpleNamespace(shape=(1, 3))}
        prepare = patch("optimizer.experiments.prepare_inputs", return_value=inputs)
        self.prepare = prepare.start()
        self.addCleanup(prepare.stop)
        self.result = {"tokens": [1, 2], "seconds": 0.5, "output_tokens": 2,
                       "peak_allocated_bytes": 100}
        runner.execute = Mock(return_value=self.result)

    def test_interrupt_then_retry_only_unfinished_jobs(self):
        runner = self.runner
        runner.execute.side_effect = [self.result] * 4 + [KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            run_dev(runner)
        before = dev_summary(runner.output)
        self.assertEqual(before["passed_runs"], 1)
        self.assertEqual(len(before["pending"]), 3)
        self.assertEqual(before["totals"], [])
        self.assertEqual(before["attempt_failures"][0]["error_type"], "KeyboardInterrupt")
        runner.execute.reset_mock(side_effect=True)
        run_dev(runner)
        run_dev(runner)
        self.assertEqual(runner.execute.call_count, 9)  # reference, warmup, timed
        self.assertEqual([c.args[3] for c in runner.execute.call_args_list[2::3]], [4, 4, 2])
        self.assertTrue(all(c.args[1] == "hello" for c in self.prepare.call_args_list))
        after = dev_summary(runner.output)
        self.assertTrue(after["complete"])
        self.assertEqual(after["passed_runs"], 4)
        self.assertEqual(after["attempt_failures"], before["attempt_failures"])
        self.assertEqual([r["tokens_per_second"] for r in after["totals"]], [4, 4])

    def test_failure_during_input_preparation_is_traceable(self):
        self.prepare.side_effect = RuntimeError("input failure")
        with self.assertRaisesRegex(RuntimeError, "input failure"):
            run_dev(self.runner)
        failure, = dev_summary(self.runner.output)["attempt_failures"]
        self.assertEqual((failure["id"], failure["k"], failure["repeat"]), ("a", 2, 0))

    def test_status_distinguishes_retries_from_foreign_records(self):
        runner = self.runner
        self.prepare.side_effect = RuntimeError("interrupted")
        with self.assertRaises(RuntimeError):
            runner.measurement(runner.records[1], "ordinary", 128, 2, 0, "benchmark")
        self.prepare.side_effect = None
        runner.measurement(runner.records[1], "ordinary", 128, 2, 0, "benchmark")
        progress = benchmark_progress(runner.output)
        self.assertEqual(len(progress["attempt_failures"]), 1)
        self.assertEqual(progress["passed_runs"], 1)
        path, = (runner.output / "records" / "benchmark").glob("*.json")
        save_json(path, dict(read_json(path), run_id="foreign"))
        progress = benchmark_progress(runner.output)
        self.assertEqual(progress["passed_runs"], 0)
        self.assertEqual(len(progress["invalid_records"]), 1)

    def test_duplicate_and_wrong_run_are_rejected(self):
        runner = self.runner
        run_dev(runner)
        directory = runner.output / "records" / "dev_full"
        record = read_json(next(directory.glob("*.json")))
        save_json(directory / "copy.json", record)
        with self.assertRaises(ValueError):
            dev_summary(runner.output)
        runner.run_id = "other"
        with self.assertRaisesRegex(ValueError, "job mismatch"):
            run_dev(runner)

    def test_wrong_tokens_remain_failed_on_resume(self):
        runner = self.runner
        runner.execute.side_effect = [self.result, self.result, dict(self.result, tokens=[1, 3])]
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                run_dev(runner)
        self.assertEqual(runner.execute.call_count, 3)
        summary = dev_summary(runner.output)
        self.assertEqual(summary["failed"], [("a", 2, 0)])
        self.assertFalse(summary["complete"])

    @patch("optimizer.generation.synchronize")
    @patch("optimizer.cache.DraftCache")
    @patch("optimizer.cache.switch_budget")
    def test_switch_retry_preserves_completed_repeats(self, switch, cache, sync):
        runner = self.runner
        runner.runtime = SimpleNamespace(draft=object(), device="cuda:0")
        runner.suite["sinks"] = 4
        switch.side_effect = [(object(), {}), RuntimeError("OOM"), (object(), {})]
        args = (runner.records[0], [1, 2], 128, 512)
        first = runner._switch_sample(*args, 0)
        with self.assertRaisesRegex(RuntimeError, "OOM"):
            runner._switch_sample(*args, 1)
        self.assertEqual(first, runner._switch_sample(*args, 0))
        runner._switch_sample(*args, 1)
        self.assertEqual(switch.call_count, 3)
        self.assertEqual(cache.call_count, 3)
        self.assertEqual(sync.call_count, 5)
        failure, = dev_summary(runner.output)["attempt_failures"]
        self.assertEqual((failure["phase"], failure["repeat"]), ("switch", 1))
