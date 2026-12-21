"""Run the full-cache k comparison on development inputs only."""

import argparse
import dataclasses
from pathlib import Path
from uuid import uuid4

from optimizer.experiments import Experiment, load_suite


def run_dev(experiment):
    dev = [row for row in experiment.records if row["split"] == "dev"]
    ks = experiment.suite["ks"]
    for repeat in range(experiment.suite["repeats"]):
        for index, row in enumerate(dev):
            for k in (ks if (index + repeat) % 2 == 0 else reversed(ks)):
                experiment.measurement(row, "manual_full", None, k, repeat, "dev_full")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="configs/project.json")
    parser.add_argument("--models", type=Path, help="Local parent of target/ and draft/")
    parser.add_argument("--output", type=Path, default=Path("results/dev"))
    parser.add_argument("--resume", help="Existing run ID")
    args = parser.parse_args()
    suite, config, records = load_suite(args.suite)
    if args.models:
        config = dataclasses.replace(config, target_model=str(args.models.resolve() / "target"),
                                     draft_model=str(args.models.resolve() / "draft"))
    run_id = args.resume or uuid4().hex
    if not run_id.isalnum():
        parser.error("Invalid run ID")
    output = args.output / run_id
    if args.resume and not (output / "manifest.json").is_file():
        parser.error("Missing run manifest")
    print("Run directory:", output, flush=True)
    run_dev(Experiment(suite, config, records, Path(__file__).resolve().parents[1], output, run_id=run_id))


if __name__ == "__main__":
    main()
