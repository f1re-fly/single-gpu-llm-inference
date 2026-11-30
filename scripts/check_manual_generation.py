"""Cloud check: python -m scripts.check_manual_generation --k 1 4."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from engine.comparison import first_difference
from engine.config import load_config
from engine.full_cache_session import generate_manual
from engine.generation import generate_assisted, generate_ordinary, prepare_inputs
from engine.loading import load_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description="对照普通、内置投机和自定义逐轮引擎")
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--output", default="results/manual_generation.json")
    args = parser.parse_args(argv)
    if any(k <= 0 for k in args.k):
        parser.error("k 必须为正整数")
    config, prompts = load_config(args.config)
    output = Path(args.output)
    protected = [Path(args.config).resolve(),
                 (Path(args.config).resolve().parent / config.prompts_file).resolve()]
    if output.resolve() in protected:
        parser.error("输出不能覆盖配置或输入")
    runtime = load_runtime(config)
    import torch
    import transformers

    report = {"status": "running", "config": asdict(config), "k_values": args.k,
              "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                              "gpu": torch.cuda.get_device_name(0)},
              "target_generation_config": runtime.target.generation_config.to_dict(),
              "records": []}
    output.parent.mkdir(exist_ok=True, parents=True)

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    try:
        for sample, prompt in enumerate(prompts, 1):
            inputs = prepare_inputs(runtime, prompt)
            baseline = generate_ordinary(runtime, inputs, config)
            for k in args.k:
                print(f"样例 {sample}/{len(prompts)}，k={k}……", flush=True)
                assisted = generate_assisted(runtime, inputs, replace(config, num_assistant_tokens=k))
                manual = generate_manual(runtime, inputs, config, k=k)
                differences = {"ordinary_vs_builtin": first_difference(baseline, assisted),
                               "ordinary_vs_manual": first_difference(baseline, manual.token_ids)}
                passed = all(value is None for value in differences.values())
                report["records"].append({
                    "sample_id": sample, "prompt": prompt, "k": k,
                    "input_token_ids": inputs["input_ids"][0].tolist(),
                    "ordinary_token_ids": baseline, "builtin_token_ids": assisted,
                    "manual_token_ids": manual.token_ids, "passed": passed,
                    "first_differences": differences, "stop_reason": manual.stop_reason,
                    "rounds": manual.rounds,
                })
                save()
                print("检查通过：", passed, "首个差异：", differences,
                      "自定义轮数：", len(manual.rounds), flush=True)
    except Exception as error:
        report["status"] = "error"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise
    passed = sum(record["passed"] for record in report["records"])
    report["status"] = "passed" if passed == len(report["records"]) else "failed"
    save()
    print(f"通过配置样例数：{passed}/{len(report['records'])}；结果：{output}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
