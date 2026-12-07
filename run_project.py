"""One entry point for planning, smoke, calibration, benchmark, and reporting."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",
                        choices=["plan", "status", "all", "smoke", "rebuild", "calibrate", "benchmark", "report"],
                        default="all")
    parser.add_argument("--suite", default="configs/project.json")
    parser.add_argument("--output", default="results/final")
    parser.add_argument("--rebuild-chunk-tokens", type=int,
                        help="maximum prefill tokens per forward when rebuilding a draft cache")
    args = parser.parse_args()
    if args.rebuild_chunk_tokens is not None:
        if args.rebuild_chunk_tokens <= 0:
            parser.error("--rebuild-chunk-tokens must be positive")
        if args.mode in {"status", "report"}:
            parser.error("--rebuild-chunk-tokens requires a mode that loads the suite")
    root = Path(__file__).resolve().parent
    if Path.cwd().resolve() != root:
        parser.error("Run from the project root directory")
    from optimizer.experiments import Experiment, benchmark_plan, load_suite
    from optimizer.report import summarize
    if args.mode == "status":
        from scripts.experiment_progress import benchmark_progress
        print(json.dumps(benchmark_progress(args.output), indent=2))
        return 0
    if args.mode == "report":
        summarize(args.output)
        return 0
    if args.mode in {"all", "smoke"}:
        check = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
        if check.returncode:
            return check.returncode
    suite, config, records = load_suite(args.suite)
    if args.rebuild_chunk_tokens is not None:
        suite["rebuild_chunk_tokens"] = args.rebuild_chunk_tokens
    if args.mode == "plan":
        print(json.dumps(benchmark_plan(suite, config, records), indent=2))
        return 0
    experiment = Experiment(suite, config, records, root, args.output)
    if args.mode in {"all", "smoke"}:
        experiment.smoke()
    if args.mode == "rebuild":
        experiment.rebuild_check()
    if args.mode in {"all", "calibrate"}:
        experiment.calibrate()
    if args.mode in {"all", "benchmark"}:
        experiment.benchmark()
        summarize(args.output)
    print("Completed. Raw results and reports:", args.output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
