"""Read benchmark progress without loading models or changing results."""

from pathlib import Path

from optimizer.experiments import benchmark_jobs, read_json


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
            if record["profiled"] is not False or record.get("phase", "benchmark") != "benchmark":
                raise ValueError("not a timed benchmark record")
            if type(record["repeat"]) is not int or key not in expected_keys:
                raise ValueError("sample, method, or repeat is outside the benchmark plan")
            if type(record["correct"]) is not bool:
                raise ValueError("correct must be a boolean")
        except (KeyError, OSError, TypeError, ValueError) as error:
            invalid.append({"file": path.name, "reason": str(error)})
        else:
            recorded.setdefault(key, []).append((path.name, record["correct"]))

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
        elif matches[0][1]:
            passed += 1
        else:
            failed.append({**job, "file": matches[0][0]})

    return {
        "fingerprint": manifest["fingerprint"],
        "complete": passed == len(expected) and not invalid,
        "expected_runs": len(expected),
        "passed_runs": passed,
        "pending": pending,
        "failed": failed,
        "conflicts": conflicts,
        "invalid_records": invalid,
    }
