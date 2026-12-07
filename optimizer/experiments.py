"""Reproducible experiment runner. CPU imports do not require model packages."""

import dataclasses
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

from engine.config import load_config
from engine.comparison import first_difference
from engine.generation import generate, prepare_inputs
from optimizer.policy import CostTable, Policy, bucket


BENCHMARK_METHODS = (
    "ordinary", "builtin_fixed", "builtin_dynamic", "manual_full", "fixed",
    "dynamic_k", "dynamic_b", "joint", "ignore_switch_cost",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_suite(path):
    path = Path(path).resolve()
    suite = read_json(path)
    for key in ("max_new_tokens", "repeats", "warmups", "horizon", "hold_rounds"):
        if type(suite[key]) is not int or suite[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("budgets", "ks"):
        if not suite[key] or len(set(suite[key])) != len(suite[key]):
            raise ValueError(f"{key} must be nonempty and unique")
        if any(type(n) is not int or n <= 0 for n in suite[key]):
            raise ValueError(f"{key} must contain positive integers")
    if (not 0 <= suite["min_gain"] < 1 or type(suite["sinks"]) is not int
            or not 0 <= suite["sinks"] <= min(suite["budgets"])):
        raise ValueError("Invalid controller margin or sink count")
    if "data_note" in suite and (not isinstance(suite["data_note"], str) or not suite["data_note"].strip()):
        raise ValueError("data_note must be a nonempty string")
    chunk_tokens = suite.get("rebuild_chunk_tokens")
    if chunk_tokens is not None and (type(chunk_tokens) is not int or chunk_tokens <= 0):
        raise ValueError("rebuild_chunk_tokens must be a positive integer")
    config, _ = load_config(path.parent / suite["inference_config"])
    config = dataclasses.replace(config, max_new_tokens=suite["max_new_tokens"])
    data_path = path.parent / suite["dataset"]
    records = [json.loads(line) for line in data_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids, prompts, splits = set(), set(), set()
    for row in records:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids:
            raise ValueError("Dataset IDs must be unique nonempty strings")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or prompt in prompts:
            raise ValueError("Duplicate or empty prompt across dataset splits")
        if row.get("split") not in {"dev", "test"}:
            raise ValueError("Dataset split must be dev or test")
        ids.add(row["id"]); prompts.add(prompt); splits.add(row["split"])
    if splits != {"dev", "test"}:
        raise ValueError("Both development and held-out test data are required")
    return suite, config, records


def benchmark_jobs(test_ids, repeats):
    for repeat in range(repeats):
        # Rotate and reverse order to reduce systematic thermal/order bias.
        offset = repeat % len(BENCHMARK_METHODS)
        order = BENCHMARK_METHODS[offset:] + BENCHMARK_METHODS[:offset]
        if repeat % 2:
            order = order[::-1]
        for sample_id in test_ids:
            for method in order:
                yield sample_id, method, repeat


def benchmark_plan(suite, config, records):
    sample_ids = {"dev": [], "test": []}
    for row in records:
        sample_ids[row["split"]].append(row["id"])
    jobs = [
        {"id": sample_id, "method": method, "repeat": repeat}
        for sample_id, method, repeat in benchmark_jobs(sample_ids["test"], suite["repeats"])
    ]
    return {
        "dataset": suite["dataset"],
        "data_note": suite.get("data_note"),
        "target_compute_dtype": config.target_compute_dtype,
        "draft_compute_dtype": config.dtype,
        "max_new_tokens": config.max_new_tokens,
        "budgets": suite["budgets"],
        "ks": suite["ks"],
        "rebuild_chunk_tokens": suite.get("rebuild_chunk_tokens"),
        "sample_ids": sample_ids,
        "methods": BENCHMARK_METHODS,
        "repeats": suite["repeats"],
        "expected_benchmark_runs": len(jobs),
        "jobs": jobs,
    }


def fingerprint(suite, config, records, root):
    sources = {}
    for directory in ("engine", "optimizer"):
        for path in sorted((root / directory).glob("*.py")):
            sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    sources["run_project.py"] = hashlib.sha256((root / "run_project.py").read_bytes()).hexdigest()
    return digest({"suite": suite, "config": dataclasses.asdict(config), "data": records, "sources": sources})


class Experiment:
    def __init__(self, suite, config, records, root, output):
        import torch
        import transformers
        from engine.loading import configure_numerics, load_runtime
        if transformers.__version__ != "4.51.3":
            raise RuntimeError("Sparse cache adapter requires the pinned transformers==4.51.3")
        configure_numerics(config)
        self.suite, self.config, self.records = suite, config, records
        self.output = Path(output)
        self.identity = fingerprint(suite, config, records, root)
        model_files = {}
        for name, folder in (("target", config.target_model), ("draft", config.draft_model)):
            model_files[name] = {}
            for filename in ("config.json", "generation_config.json", "tokenizer_config.json"):
                model_files[name][filename] = hashlib.sha256((Path(folder) / filename).read_bytes()).hexdigest()
        self.metadata = {"fingerprint": self.identity, "torch": torch.__version__,
                         "transformers": transformers.__version__, "python": platform.python_version(),
                         "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                         "config": dataclasses.asdict(config), "suite": suite,
                         "precision": {"target_compute_dtype": config.target_compute_dtype,
                                       "draft_compute_dtype": config.dtype,
                                       "weight_loading_dtype": config.dtype,
                                       "target_weights_promoted_from_fp16": config.target_compute_dtype == "float32",
                                       "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                                       "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                                       "float32_matmul_precision": torch.get_float32_matmul_precision()},
                         "test_ids": [r["id"] for r in records if r["split"] == "test"],
                         "model_configuration_hashes": model_files,
                         "memory_protocol": "Both models resident; allocated peaks for full generation and individual budget switches",
                         "timing_protocol": "Synchronized generation wall time, includes prefill and control, excludes loading/tokenization",
                         "data_note": suite.get("data_note", "数据集路径记录在本次运行清单的套件配置中。")}
        manifest = self.output / "manifest.json"
        if manifest.exists() and read_json(manifest) != self.metadata:
            raise ValueError("Existing output belongs to different code/config/data/environment. Use a new --output.")
        save_json(manifest, self.metadata)
        self.runtime = load_runtime(config)
        self.table = None
        self.best = None

    def execute(self, inputs, method, B=None, k=4, profile=False):
        import torch
        from optimizer.generation import run, synchronize
        config = dataclasses.replace(self.config, num_assistant_tokens=k)
        synchronize(self.runtime.device)
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        started = time.perf_counter()
        rounds = []
        if method in {"ordinary", "builtin_fixed"}:
            tokens = generate(self.runtime, inputs, config, assisted=method != "ordinary")
        elif method == "builtin_dynamic":
            draft_config = self.runtime.draft.generation_config
            draft_config.num_assistant_tokens = k
            draft_config.num_assistant_tokens_schedule = "constant"
            draft_config.assistant_confidence_threshold = 0.4
            with torch.inference_mode():
                output = self.runtime.target.generate(
                    **inputs, assistant_model=self.runtime.draft, max_new_tokens=config.max_new_tokens,
                    do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
                    pad_token_id=self.runtime.tokenizer.pad_token_id)
            tokens = output[0, inputs["input_ids"].shape[1]:].tolist()
            del output
        else:
            policy = Policy("fixed" if method in {"fixed", "manual_full", "switch_check"} else method, B, k,
                            self.suite["budgets"], self.suite["ks"], self.table,
                            self.suite["hold_rounds"], self.suite["min_gain"], self.suite["horizon"])
            if method == "switch_check":
                budgets = sorted(self.suite["budgets"])
                start_index = budgets.index(B)
                policy.decide = lambda state: (
                    budgets[(start_index + state["round_index"] + 1) % len(budgets)],
                    k, "forced switch for correctness validation")
            result = run(self.runtime, inputs, config, policy, profile=profile, sinks=self.suite["sinks"],
                         measure_switch_memory=True, rebuild_chunk_tokens=self.suite.get("rebuild_chunk_tokens"))
            tokens, rounds = result.token_ids, result.rounds
        synchronize(self.runtime.device)
        elapsed = time.perf_counter() - started
        # A switch resets CUDA's peak counter. Recover the peaks from all preceding windows.
        peak = max(torch.cuda.max_memory_allocated(),
                   max((r.get("pre_switch_peak_allocated_bytes", 0) for r in rounds), default=0))
        return {"tokens": tokens, "rounds": rounds, "seconds": elapsed,
                "output_tokens": len(tokens), "tokens_per_second": len(tokens) / elapsed,
                "peak_allocated_bytes": peak, "resident_bytes": before,
                "method": method, "B": B, "k": k, "profiled": profile}

    def measurement(self, row, method, B, k, repeat, phase, profile=False):
        key = digest([row["id"], method, B, k, repeat, phase])[:24]
        path = self.output / "records" / phase / f"{key}.json"
        if path.exists():
            record = read_json(path)
            if record["fingerprint"] != self.identity:
                raise ValueError("Record fingerprint mismatch")
            if not record["correct"]:
                raise RuntimeError(f"Previous correctness failure: {path}. Fix the cause and use a new output directory.")
            return record
        inputs = prepare_inputs(self.runtime, row["prompt"])
        reference = self.execute(inputs, "ordinary")["tokens"]
        for _ in range(self.suite["warmups"]):
            self.execute(inputs, method, B, k)
        print(f"[{phase}] {row['id']} {method} B={B} k={k} repeat={repeat}", flush=True)
        result = self.execute(inputs, method, B, k, profile)
        record = {**result, "id": row["id"], "split": row["split"], "task": row.get("task", "unknown"),
                  "input_tokens": inputs["input_ids"].shape[1], "repeat": repeat,
                  "phase": phase, "fingerprint": self.identity,
                  "correct": result["tokens"] == reference, "reference_tokens": reference,
                  "first_difference": first_difference(reference, result["tokens"])}
        save_json(path, record)
        if not record["correct"]:
            raise RuntimeError(f"Token mismatch saved at {path}; do not report this run as an acceleration")
        return record

    def smoke(self):
        dev = [r for r in self.records if r["split"] == "dev"]
        selected = [min(dev, key=lambda r: len(r["prompt"])), max(dev, key=lambda r: len(r["prompt"]))]
        for row in selected:
            for B in (None, *self.suite["budgets"]):
                for k in self.suite["ks"]:
                    self.measurement(row, "fixed", B, k, 0, "smoke")
            self.measurement(row, "switch_check", self.suite["budgets"][0],
                             max(self.suite["ks"]), 0, "smoke")

    def calibrate(self):
        dev = [r for r in self.records if r["split"] == "dev"]
        measurements, timings = [], {}
        for row in dev:
            for B in self.suite["budgets"]:
                for k in self.suite["ks"]:
                    diagnostic = self.measurement(row, "fixed", B, k, 0, "calibration", profile=True)
                    measurements.append(diagnostic)
                    # Do not select the winning fixed setup using profiling overhead.
                    for repeat in range(self.suite["repeats"]):
                        result = self.measurement(row, "fixed", B, k, repeat, "selection")
                        timings.setdefault((B, k), []).append(result["seconds"])
        switches, trials = self.profile_budget_switches()
        self.table = CostTable.fit(measurements, switches, {"fingerprint": self.identity, "fit_split": "dev"})
        self.best = min(timings, key=lambda pair: sum(timings[pair]))
        save_json(self.output / "calibration.json",
                  {"table": self.table.to_dict(), "best_fixed": self.best, "switch_trials": trials})

    def profile_budget_switches(self):
        from optimizer.cache import DraftCache
        from optimizer.generation import measure_budget_switch
        switches, trials = [], []
        chunk_tokens = self.suite.get("rebuild_chunk_tokens")
        for row in (r for r in self.records if r["split"] == "dev"):
            inputs = prepare_inputs(self.runtime, row["prompt"])
            confirmed = inputs["input_ids"][0].tolist()
            for old in self.suite["budgets"]:
                for new in self.suite["budgets"]:
                    if old == new:
                        continue
                    samples = []
                    for repeat in range(self.suite["repeats"]):
                        session = DraftCache(self.runtime.draft, old, self.suite["sinks"])
                        session.prefill(confirmed)
                        replacement, stats = measure_budget_switch(
                            session, confirmed, new, self.runtime.device, measure_memory=True,
                            rebuild_chunk_tokens=chunk_tokens)
                        trials.append({"id": row["id"], "input_tokens": len(confirmed), "repeat": repeat,
                                       "old_B": old, "new_B": new, "applied_B": replacement.budget, **stats})
                        if stats["switch_success"]:
                            samples.append(stats)
                        del replacement, session
                    if len(samples) == self.suite["repeats"]:
                        switches.append({"old_B": old, "new_B": new, "bucket": bucket(len(confirmed)),
                                         "action": samples[0]["switch_action"],
                                         "switch_ms": statistics.median(s["switch_ms"] for s in samples)})
        return switches, trials

    def check_rebuild_recovery(self, row):
        import torch
        from unittest.mock import patch
        from optimizer.cache import DraftCache

        inputs = prepare_inputs(self.runtime, row["prompt"])
        initial_B, k = min(self.suite["budgets"]), max(self.suite["ks"])
        reference = self.execute(inputs, "ordinary")["tokens"]
        prefill = DraftCache.prefill
        injected = False

        def fail_once_after_prefill(cache, confirmed, *, chunk_tokens=None):
            nonlocal injected
            prefill(cache, confirmed, chunk_tokens=chunk_tokens)
            if cache.budget > initial_B and not injected:
                injected = True
                raise torch.OutOfMemoryError("Injected after allocation for rebuild validation")

        with patch.object(DraftCache, "prefill", fail_once_after_prefill):
            result = self.execute(inputs, "switch_check", initial_B, k)
        failed = [i for i, r in enumerate(result["rounds"]) if not r["switch_success"]]
        recovered = False
        if len(failed) == 1:
            round_index = failed[0]
            event = result["rounds"][round_index]
            recovered = (event["switch_action"] == "rebuild" and event["applied_B"] == initial_B
                         and not event["rebuilt"] and round_index + 1 < len(result["rounds"]))
        return {"id": row["id"], "injected_oom": injected, "recovered": recovered, **result,
                "correct": result["tokens"] == reference, "reference_tokens": reference,
                "first_difference": first_difference(reference, result["tokens"])}

    def rebuild_check(self):
        if len(self.suite["budgets"]) < 2:
            raise ValueError("Cache rebuild validation requires at least two budgets")
        _, trials = self.profile_budget_switches()
        evidence = self.output / "rebuild_validation.json"
        report = {"rebuild_chunk_tokens": self.suite.get("rebuild_chunk_tokens"), "switch_trials": trials}
        save_json(evidence, {**report, "complete": False})
        dev = [r for r in self.records if r["split"] == "dev"]
        input_lengths = {r["id"]: r["input_tokens"] for r in trials}
        shortest = min(dev, key=lambda r: input_lengths[r["id"]])
        longest = max(dev, key=lambda r: input_lengths[r["id"]])
        checks = [self.measurement(row, "switch_check", min(self.suite["budgets"]),
                                   max(self.suite["ks"]), 0, "rebuild_check")
                  for row in {r["id"]: r for r in (shortest, longest)}.values()]
        recovery = self.check_rebuild_recovery(longest)
        validated_rebuild = any(r["rebuilt"] for record in checks for r in record["rounds"])
        actions = {s["switch_action"] for s in trials if s["switch_success"]}
        complete = (len(checks) == 2 and validated_rebuild and {"resize_only", "prune", "rebuild"} <= actions
                    and all(s["switch_success"] and "switch_peak_allocated_bytes" in s for s in trials)
                    and all(r["switch_success"] for record in checks for r in record["rounds"])
                    and recovery["injected_oom"] and recovery["recovered"] and recovery["correct"])
        save_json(evidence, {**report, "complete": complete,
                             "successful_actions": sorted(actions), "validated_rebuild": validated_rebuild,
                             "correct_input_ids": [record["id"] for record in checks], "recovery": recovery})
        if not complete:
            raise RuntimeError(f"Cache rebuild validation did not pass all checks: {evidence}")

    def load_calibration(self):
        data = read_json(self.output / "calibration.json")
        table = data["table"]
        if table["metadata"]["fingerprint"] != self.identity:
            raise ValueError("Calibration fingerprint mismatch")
        self.table = CostTable(**table)
        self.best = tuple(data["best_fixed"])

    def benchmark(self):
        if self.table is None:
            self.load_calibration()
        B, k = self.best
        test_rows = {row["id"]: row for row in self.records if row["split"] == "test"}
        for sample_id, method, repeat in benchmark_jobs(test_rows, self.suite["repeats"]):
            self.measurement(test_rows[sample_id], method, None if method == "manual_full" else B,
                             k, repeat, "benchmark")
