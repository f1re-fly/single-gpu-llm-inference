"""Read benchmark progress without loading models or changing results."""

from pathlib import Path

from optimizer.experiments import benchmark_jobs, read_json
from optimizer.report import paired_tokens_match, validate_benchmark_record


def benchmark_progress(output):
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    expected = list(benchmark_jobs(manifest["test_ids"], manifest["suite"]["repeats"]))
    expected_keys = set(expected)
    recorded = {}
    invalid = []
    for path in sorted((output / "records" / "benchmark").glob("*.json")):
        try:
            record = read_json(path)
            key = record["id"], record["method"], record["repeat"]
            if record["fingerprint"] != manifest["fingerprint"]:
                raise ValueError("record fingerprint differs from manifest")
            if record.get("run_id") != manifest.get("run_id"):
                raise ValueError("record run ID differs from manifest")
            if record["profiled"] is not False or record.get("phase", "benchmark") != "benchmark":
                raise ValueError("not a timed benchmark record")
            if type(record["repeat"]) is not int or key not in expected_keys:
                raise ValueError("sample, method, or repeat is outside the benchmark plan")
            if type(record["correct"]) is not bool:
                raise ValueError("correct must be a boolean")
            validate_benchmark_record(record)
        except (KeyError, OSError, TypeError, ValueError) as error:
            invalid.append({"file": path.name, "reason": str(error)})
        else:
            output_check = {field: record[field] for field in ("correct", "tokens") if field in record}
            recorded.setdefault(key, []).append((path.name, output_check))

    passed = 0
    pending = []
    failed = []
    conflicts = []
    for sample_id, method, repeat in expected:
        job = {"id": sample_id, "method": method, "repeat": repeat}
        matches = recorded.get((sample_id, method, repeat), [])
        if not matches:
            pending.append(job)
        elif len(matches) > 1:
            conflicts.append({**job, "files": [name for name, _ in matches]})
        else:
            filename, result = matches[0]
            ordinary = recorded.get((sample_id, "ordinary", repeat), [])
            if not result["correct"]:
                failed.append({**job, "file": filename, "reason": "incorrect output"})
            elif len(ordinary) == 1 and not paired_tokens_match(result, ordinary[0][1]):
                failed.append({**job, "file": filename, "reason": "output tokens differ from ordinary"})
            else:
                passed += 1

    return {
        "fingerprint": manifest["fingerprint"],
        "run_id": manifest.get("run_id"),
        "attempt_failures": [read_json(path) for path in sorted((output / "failures").glob("*.json"))],
        "complete": passed == len(expected) and not invalid,
        "expected_runs": len(expected),
        "passed_runs": passed,
        "pending": pending,
        "failed": failed,
        "conflicts": conflicts,
        "invalid_records": invalid,
    }
