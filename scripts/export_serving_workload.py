"""Export one experiment split as local JSONL for serving benchmarks."""

import argparse
import json

from optimizer.experiments import load_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="configs/project_public.json")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    _, config, records = load_suite(args.suite)
    for row in records:
        if row["split"] == args.split:
            print(json.dumps({"id": row["id"], "split": row["split"], "task": row.get("task", "unknown"),
                              "prompt": row["prompt"], "output_tokens": config.max_new_tokens}))


if __name__ == "__main__":
    main()
