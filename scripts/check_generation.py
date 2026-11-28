"""Run from repository root: python -m scripts.check_generation --help."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from engine.comparison import compare_record, index_reference
from engine.config import load_config
from engine.generation import generate_assisted, generate_ordinary, prepare_inputs
from engine.loading import load_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description="普通解码与完整缓存投机解码检查")
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--output", default="results/check_generation.json")
    parser.add_argument("--reference", help="可选：重构前 speculative_smoke.json 的路径")
    args = parser.parse_args(argv)
    output = Path(args.output)
    protected = [Path(args.config).resolve()]
    if args.reference:
        protected.append(Path(args.reference).resolve())
    config, prompts = load_config(args.config)
    protected.append((Path(args.config).resolve().parent / config.prompts_file).resolve())
    if output.resolve() in protected:
        parser.error("输出路径不能覆盖配置、输入或参照结果")
    reference = None
    if args.reference:
        reference = index_reference(json.loads(
            Path(args.reference).read_text(encoding="utf-8-sig")
        ), prompts)

    runtime = load_runtime(config)
    import torch
    import transformers

    report = {
        "config": asdict(config),
        "reference": args.reference,
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
        "target_generation_config": runtime.target.generation_config.to_dict(),
        "records": [],
        "status": "running",
    }
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    for index, prompt in enumerate(prompts, 1):
        print(f"检查样例 {index}/{len(prompts)}……", flush=True)
        inputs = prepare_inputs(runtime, prompt)
        record = {"prompt": prompt, "input_token_ids": inputs["input_ids"][0].tolist(),
                  "ordinary_token_ids": generate_ordinary(runtime, inputs, config),
                  "assisted_token_ids": generate_assisted(runtime, inputs, config)}
        record.update(compare_record(record, reference[prompt] if reference else None))
        report["records"].append(record)
        save()
        print("检查通过：", record["passed"], "差异位置：", record["first_differences"])
    passed = sum(record["passed"] for record in report["records"])
    report["status"] = "passed" if passed == len(prompts) else "failed"
    save()
    print(f"通过样例数：{passed}/{len(prompts)}；结果：{output}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
