"""Recompute the full-cache development comparison without model dependencies."""

import argparse
import json
from itertools import product
from pathlib import Path

from optimizer.experiments import read_json
from optimizer.report import validate_benchmark_record


def dev_summary(output):
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    suite = manifest["suite"]
    expected = set(product(manifest["dev_ids"], suite["ks"], range(suite["repeats"])))
    seen, failed, references = set(), [], {}
    groups = {k: [] for k in suite["ks"]}
    for path in sorted((output / "records" / "dev_full").glob("*.json")):
        record = read_json(path)
        key = record["id"], record["k"], record["repeat"]
        if (key not in expected or key in seen or record["phase"] != "dev_full"
                or record["split"] != "dev" or record["method"] != "manual_full"
                or record["B"] is not None or record["profiled"] is not False
                or record["run_id"] != manifest["run_id"]
                or record["fingerprint"] != manifest["fingerprint"]):
            raise ValueError(f"Duplicate or incompatible dev record: {path}")
        validate_benchmark_record(record)
        seen.add(key)
        reference = references.setdefault(record["id"], record["reference_tokens"])
        if record["correct"] is not True or record["tokens"] != reference:
            failed.append(key)
        else:
            groups[record["k"]].append(record)

    complete = seen == expected and not failed
    totals = []
    if complete:
        for k, rows in groups.items():
            seconds = sum(row["seconds"] for row in rows)
            tokens = sum(row["output_tokens"] for row in rows)
            totals.append({"k": k, "runs": len(rows), "tokens": tokens,
                           "generation_ms": seconds * 1000, "tokens_per_second": tokens / seconds,
                           "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows)})
    return {"run_id": manifest["run_id"], "commit": manifest["commit"],
            "expected_runs": len(expected), "passed_runs": len(seen) - len(failed),
            "complete": complete, "pending": sorted(expected - seen), "failed": failed,
            "attempt_failures": [read_json(p) for p in sorted((output / "failures").glob("*.json"))],
            "totals": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    result = dev_summary(parser.parse_args().output)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["complete"] else 1)
