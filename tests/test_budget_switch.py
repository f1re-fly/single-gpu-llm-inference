import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from optimizer.cache import DraftCache, switch_budget
from optimizer.experiments import Experiment, read_json
from optimizer.generation import measure_budget_switch, run
from optimizer.policy import CostTable, Policy


class FakeOutOfMemoryError(RuntimeError):
    pass


def session(budget, processed, positions):
    return SimpleNamespace(budget=budget, processed_ids=processed, positions=positions,
                           cached_length=len(processed), selector=None, model=object(), sinks=1)


class BudgetSwitchTests(unittest.TestCase):
    def test_chunked_rebuild_keeps_history_until_one_final_prune(self):
        confirmed = [1, 2, 3, 4, 5, 6, 7]
        old = session(2, confirmed[:-1], [0, 5])
        replacement = object.__new__(DraftCache)
        replacement.budget, replacement.selector, replacement.processed_ids = 4, None, []
        replacement._forward = Mock(side_effect=lambda prefix: setattr(replacement, "processed_ids", prefix))
        replacement.prune = Mock(side_effect=lambda: setattr(replacement, "positions", [0, 3, 4, 5]))
        events = Mock(forward=replacement._forward, prune=replacement.prune)
        torch = SimpleNamespace(OutOfMemoryError=FakeOutOfMemoryError)
        with patch.dict(sys.modules, {"torch": torch}), patch("optimizer.cache.DraftCache", return_value=replacement):
            active, stats = measure_budget_switch(old, confirmed, 4, "cpu", rebuild_chunk_tokens=4)
        self.assertIs(active, replacement)
        self.assertEqual(events.mock_calls, [call.forward([1, 2, 3, 4]), call.forward([1, 2, 3, 4, 5, 6]),
                                              call.prune()])
        self.assertEqual(stats["rebuild_prefill_chunks"], 2)
        self.assertEqual(old.positions, [0, 5])

    def test_oom_in_second_prefill_chunk_keeps_old_cache(self):
        confirmed = [1, 2, 3, 4, 5, 6, 7]
        old = session(2, confirmed[:-1], [0, 5])
        replacement = object.__new__(DraftCache)
        replacement.selector, replacement.processed_ids = None, []
        replacement._forward = Mock(side_effect=[None, FakeOutOfMemoryError("injected in second chunk")])
        replacement.prune = Mock()
        torch = SimpleNamespace(OutOfMemoryError=FakeOutOfMemoryError)
        with patch.dict(sys.modules, {"torch": torch}), patch("optimizer.cache.DraftCache", return_value=replacement):
            active, stats = measure_budget_switch(old, confirmed, 4, "cpu", rebuild_chunk_tokens=4)
        self.assertIs(active, old)
        self.assertEqual((old.budget, old.positions), (2, [0, 5]))
        self.assertFalse(stats["switch_success"])
        self.assertIsNone(stats["rebuild_prefill_chunks"])
        self.assertEqual(replacement._forward.call_count, 2)
        replacement.prune.assert_not_called()

    def test_expansion_reuses_complete_history_without_allocating(self):
        old = session(3, [1, 2, 3], [0, 1, 2])
        positions = old.positions
        with patch("optimizer.cache.DraftCache") as factory:
            active, rebuilt = switch_budget(old, [1, 2, 3, 4], 8)
        factory.assert_not_called()
        self.assertIs(active, old)
        self.assertIs(active.positions, positions)
        self.assertEqual(active.budget, 8)
        self.assertFalse(rebuilt)

    def test_rebuild_rejects_invalid_replacement_and_keeps_old_cache(self):
        old = session(2, [1, 2, 3, 4], [0, 3])
        bad = session(4, [1, 2, 3, 4], [0, 2, 3])
        bad.prefill = Mock()
        with patch("optimizer.cache.DraftCache", return_value=bad):
            with self.assertRaisesRegex(RuntimeError, "Rebuilt cache"):
                switch_budget(old, [1, 2, 3, 4, 5], 4)
        self.assertEqual((old.budget, old.positions), (2, [0, 3]))

    def test_oom_keeps_old_cache_and_records_attempt_peak(self):
        old = session(2, [1, 2, 3, 4], [0, 3])
        replacement = Mock()
        replacement.prefill.side_effect = FakeOutOfMemoryError("injected during prefill")
        cuda = Mock()
        cuda.max_memory_allocated.side_effect = [240, 220]
        cuda.memory_allocated.return_value = 180
        torch = SimpleNamespace(cuda=cuda, OutOfMemoryError=FakeOutOfMemoryError)
        with patch.dict(sys.modules, {"torch": torch}), patch("optimizer.cache.DraftCache", return_value=replacement):
            active, stats = measure_budget_switch(old, [1, 2, 3, 4, 5], 4, "cuda:0", measure_memory=True)
        self.assertIs(active, old)
        self.assertEqual((old.budget, old.positions), (2, [0, 3]))
        self.assertEqual(stats["switch_action"], "rebuild")
        self.assertFalse(stats["switch_success"])
        self.assertFalse(stats["rebuilt"])
        self.assertEqual(stats["pre_switch_peak_allocated_bytes"], 240)
        self.assertEqual(stats["switch_peak_allocated_bytes"], 220)
        self.assertEqual(stats["switch_extra_allocated_bytes"], 40)
        cuda.reset_peak_memory_stats.assert_called_once_with("cuda:0")

    def test_decoding_continues_with_old_budget_after_oom(self):
        draft = session(2, [1, 2, 3], [0, 2])
        draft.prefill = Mock()
        draft.crop = Mock()
        draft.prune = Mock()
        draft.predict = Mock(return_value=5)
        draft.stats = Mock(return_value={})
        replacement = Mock()
        replacement.prefill.side_effect = FakeOutOfMemoryError("injected during prefill")
        target = Mock(cached_length=3)
        target.verify.return_value = [6, 7]
        ids = Mock(ndim=2, shape=(1, 4))
        ids.__getitem__ = Mock(return_value=Mock(tolist=Mock(return_value=[1, 2, 3, 4])))
        runtime = SimpleNamespace(target=object(), draft=object(), device="cpu")
        config = SimpleNamespace(max_new_tokens=2)
        policy = Mock(initial_B=2, initial_k=1)
        policy.decide.side_effect = [(4, 1, "expand"), (2, 1, "keep")]
        with (
            patch.dict(sys.modules, {"torch": SimpleNamespace(OutOfMemoryError=FakeOutOfMemoryError)}),
            patch("optimizer.generation.DraftCache", return_value=draft),
            patch("optimizer.cache.DraftCache", return_value=replacement),
            patch("optimizer.generation.FullCacheSession", return_value=target),
            patch("optimizer.generation.greedy_options", return_value=(1.0, ())),
        ):
            result = run(runtime, {"input_ids": ids}, config, policy)
        self.assertEqual(result.token_ids, [6, 6])
        self.assertEqual([r["applied_B"] for r in result.rounds], [2, 2])
        self.assertFalse(result.rounds[0]["switch_success"])
        draft.predict.assert_called_with([1, 2, 3, 4, 6])
        policy.switched.assert_not_called()

    def test_controller_uses_the_right_switch_cost_for_retained_history(self):
        rates = [{"B": B, "k": 2, "bucket": 8, "ms_per_token": t} for B, t in [(128, 10), (512, 5)]]
        switches = [{"old_B": 128, "new_B": 512, "bucket": 8, "action": action, "switch_ms": t}
                    for action, t in [("resize_only", 1), ("rebuild", 100)]]
        policy = Policy("joint", 128, 2, [128, 512], [2], CostTable(rates, switches))
        state = {"B": 128, "k": 2, "remaining": 10, "context_tokens": 300, "round_index": 10,
                 "draft_retained_positions": 128, "draft_processed_positions": 299}
        self.assertEqual(policy.decide(state)[:2], (128, 2))
        self.assertEqual(policy.decide({**state, "draft_processed_positions": 128})[:2], (512, 2))

    def test_request_peak_includes_the_period_before_the_last_switch(self):
        experiment = object.__new__(Experiment)
        experiment.config = type("TestConfig", (), {})()
        experiment.suite = {"budgets": [2, 4], "ks": [1], "hold_rounds": 8, "min_gain": 0.05,
                            "horizon": 32, "sinks": 1}
        experiment.runtime = SimpleNamespace(device="cuda:0")
        experiment.table = None
        rounds = [{"pre_switch_peak_allocated_bytes": 420}, {"pre_switch_peak_allocated_bytes": 370}]
        result = SimpleNamespace(token_ids=[6], rounds=rounds)
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 300
        with (
            patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}),
            patch("optimizer.experiments.dataclasses.replace", return_value=experiment.config),
            patch("optimizer.generation.run", return_value=result) as generate,
        ):
            record = experiment.execute({}, "fixed", 2, 1)
        self.assertTrue(generate.call_args.kwargs["measure_switch_memory"])
        self.assertEqual(record["peak_allocated_bytes"], 420)

    def test_focused_check_requires_real_rebuild_and_writes_raw_trials(self):
        trials = [{"id": sample, "input_tokens": length, "switch_action": action,
                   "switch_success": True, "switch_peak_allocated_bytes": 180}
                  for sample, length, action in (("short", 8, "resize_only"), ("very long", 40, "prune"),
                                                 ("very long", 40, "rebuild"))]
        with tempfile.TemporaryDirectory() as directory:
            experiment = object.__new__(Experiment)
            experiment.output = Path(directory)
            experiment.records = [{"id": key, "split": "dev", "prompt": key} for key in ("short", "very long")]
            experiment.suite = {"budgets": [2, 4], "ks": [1]}
            experiment.profile_budget_switches = Mock(return_value=([], trials))
            experiment.check_rebuild_recovery = Mock(return_value={
                "injected_oom": True, "recovered": True, "correct": True,
            })
            for rebuilt in (False, True):
                experiment.measurement = Mock(side_effect=[
                    {"id": "short", "rounds": [{"rebuilt": False, "switch_success": True}]},
                    {"id": "very long", "rounds": [{"rebuilt": rebuilt, "switch_success": True}]},
                ])
                if rebuilt:
                    experiment.rebuild_check()
                else:
                    with self.assertRaisesRegex(RuntimeError, "did not pass"):
                        experiment.rebuild_check()
                evidence = read_json(experiment.output / "rebuild_validation.json")
                self.assertEqual(evidence["complete"], rebuilt)
                self.assertEqual(evidence["switch_trials"], trials)

    def test_calibration_keeps_failed_trials_out_of_cost_estimates(self):
        experiment = object.__new__(Experiment)
        experiment.records = [{"id": "dev", "split": "dev", "prompt": "long"},
                              {"id": "test", "split": "test", "prompt": "held out"}]
        experiment.suite = {"budgets": [2, 4], "repeats": 2, "sinks": 1}
        experiment.runtime = SimpleNamespace(draft=object(), device="cpu")
        inputs = {"input_ids": [Mock(tolist=Mock(return_value=[1, 2, 3, 4, 5, 6]))]}
        rebuild = {"switch_action": "rebuild", "switch_success": True, "switch_ms": 15}
        prune = {"switch_action": "prune", "switch_success": True, "switch_ms": 2}
        with (
            patch("optimizer.experiments.prepare_inputs", return_value=inputs) as prepare,
            patch("optimizer.cache.DraftCache", side_effect=lambda model, budget, sinks: Mock(budget=budget)),
            patch("optimizer.generation.measure_budget_switch", side_effect=[
                (Mock(budget=4), rebuild), (Mock(budget=2), {**rebuild, "switch_success": False}),
                (Mock(budget=2), prune), (Mock(budget=2), prune),
            ]),
        ):
            costs, trials = experiment.profile_budget_switches()
        prepare.assert_called_once_with(experiment.runtime, "long")
        self.assertEqual(len(trials), 4)
        self.assertFalse(trials[1]["switch_success"])
        self.assertEqual(trials[1]["applied_B"], 2)
        self.assertEqual(costs, [{"old_B": 4, "new_B": 2, "bucket": 2, "action": "prune", "switch_ms": 2}])

    def test_focused_recovery_injects_once_and_compares_continued_output(self):
        experiment = object.__new__(Experiment)
        experiment.runtime = object()
        experiment.suite = {"budgets": [2, 4], "ks": [1]}
        old, replacement = Mock(budget=2), Mock(budget=4)

        def execute(inputs, method, *args):
            if method == "ordinary":
                return {"tokens": [5, 6]}
            DraftCache.prefill(old, [1, 2, 3])
            with self.assertRaises(FakeOutOfMemoryError):
                DraftCache.prefill(replacement, [1, 2, 3])
            DraftCache.prefill(replacement, [1, 2, 3, 5])
            return {"tokens": [5, 6], "rounds": [
                {"switch_success": False, "switch_action": "rebuild", "applied_B": 2, "rebuilt": False},
                {"switch_success": True, "switch_action": "rebuild", "applied_B": 4, "rebuilt": True},
            ]}

        experiment.execute = execute
        with (
            patch.dict(sys.modules, {"torch": SimpleNamespace(OutOfMemoryError=FakeOutOfMemoryError)}),
            patch("optimizer.experiments.prepare_inputs", return_value={}),
            patch.object(DraftCache, "prefill") as prefill,
        ):
            result = experiment.check_rebuild_recovery({"id": "long", "prompt": "long input"})
        self.assertEqual(prefill.call_count, 3)
        self.assertTrue(result["injected_oom"] and result["recovered"] and result["correct"])
        self.assertIsNone(result["first_difference"])
