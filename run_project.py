"""One entry point for smoke, calibration, benchmark, and reporting."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "smoke", "calibrate", "benchmark", "report"], default="all")
    parser.add_argument("--suite", default="configs/project.json")
    parser.add_argument("--output", default="results/final")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if Path.cwd().resolve() != root:
        parser.error("Run from the project root directory")
    from optimizer.experiments import Experiment, load_suite
    from optimizer.report import summarize
    if args.mode == "report":
        summarize(args.output)
        return 0
    if args.mode in {"all", "smoke"}:
        check = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
        if check.returncode:
            return check.returncode
    suite, config, records = load_suite(args.suite)
    experiment = Experiment(suite, config, records, root, args.output)
    if args.mode in {"all", "smoke"}:
        experiment.smoke()
    if args.mode in {"all", "calibrate"}:
        experiment.calibrate()
    if args.mode in {"all", "benchmark"}:
        experiment.benchmark()
        summarize(args.output)
    print("Completed. Raw results and reports:", args.output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
