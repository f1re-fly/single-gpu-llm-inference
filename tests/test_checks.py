import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from engine.comparison import compare_record, first_difference, index_reference
from engine.config import load_config
from scripts.check_generation import main


class ComparisonTests(unittest.TestCase):
    def test_difference_and_prefix_lengths(self):
        self.assertIsNone(first_difference([1, 2], [1, 2]))
        self.assertEqual(first_difference([1, 2], [1, 3]), 1)
        self.assertEqual(first_difference([1, 2], [1]), 1)
        self.assertEqual(first_difference([], [1]), 0)

    def test_shared_drift_fails_reference_even_when_paths_agree(self):
        old = {"input_token_ids": [1], "ordinary_token_ids": [2], "assisted_token_ids": [2]}
        new = {"input_token_ids": [1], "ordinary_token_ids": [3], "assisted_token_ids": [3]}
        self.assertTrue(compare_record(new)["passed"])
        self.assertFalse(compare_record(new, old)["passed"])

    def test_input_drift_fails(self):
        old = {"input_token_ids": [1], "ordinary_token_ids": [2], "assisted_token_ids": [2]}
        new = dict(old, input_token_ids=[9])
        self.assertFalse(compare_record(new, old)["passed"])

    def test_reference_missing_sample_is_rejected(self):
        with self.assertRaises(ValueError):
            index_reference([], ["missing"])


class ConfigTests(unittest.TestCase):
    def test_project_config_preserves_prompts(self):
        root = Path(__file__).resolve().parents[1]
        config, prompts = load_config(root / "configs/baseline.json")
        self.assertEqual(config.num_assistant_tokens, 4)
        self.assertEqual(len(prompts), 3)

    def test_invalid_budget_rejected(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "configs/baseline.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for invalid in (0, -1, True, 1.5):
                data["num_assistant_tokens"] = invalid
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_config(path)


class RunnerTests(unittest.TestCase):
    def test_runner_saves_complete_report_and_failure_exit(self):
        root = Path(__file__).resolve().parents[1]
        fake_torch = SimpleNamespace(
            __version__="test", version=SimpleNamespace(cuda="test"),
            cuda=SimpleNamespace(get_device_name=lambda _: "test GPU"),
        )
        runtime = SimpleNamespace(target=SimpleNamespace(
            generation_config=SimpleNamespace(to_dict=lambda: {})
        ))
        with tempfile.TemporaryDirectory() as directory:
            for assisted_ids, expected_code in (([22], 0), ([23], 1)):
                with self.subTest(assisted_ids=assisted_ids):
                    output = Path(directory) / "result.json"
                    with patch.dict("sys.modules", {
                        "torch": fake_torch,
                        "transformers": SimpleNamespace(__version__="test"),
                    }), patch("scripts.check_generation.load_runtime", return_value=runtime), \
                            patch("scripts.check_generation.prepare_inputs", return_value={
                                "input_token_ids": [11],
                                "input_ids": [SimpleNamespace(tolist=lambda: [11])],
                            }), patch("scripts.check_generation.generate_ordinary", return_value=[22]), \
                            patch("scripts.check_generation.generate_assisted", return_value=assisted_ids):
                        code = main(["--config", str(root / "configs/baseline.json"),
                                     "--output", str(output)])
                    report = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual(code, expected_code)
                    self.assertEqual(report["status"], "passed" if code == 0 else "failed")
                    self.assertEqual(len(report["records"]), 3)

    def test_runner_rejects_overwriting_reference_before_loading(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.json"
            path.write_text("[]", encoding="utf-8")
            with patch("scripts.check_generation.load_runtime") as loader:
                with self.assertRaises(SystemExit) as raised:
                    main(["--config", str(root / "configs/baseline.json"),
                          "--reference", str(path), "--output", str(path)])
                self.assertEqual(raised.exception.code, 2)
                loader.assert_not_called()
            self.assertEqual(path.read_text(encoding="utf-8"), "[]")


if __name__ == "__main__":
    unittest.main()
