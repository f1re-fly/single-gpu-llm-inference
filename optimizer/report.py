"""Dependency-free report; only complete, correct, paired measurements qualify."""

import csv
import html
import json
import math
import statistics
from pathlib import Path

from optimizer.experiments import BENCHMARK_METHODS, read_json, save_json


def validate_benchmark_record(record):
    if not math.isfinite(record["seconds"]) or record["seconds"] <= 0:
        raise ValueError("Benchmark duration must be finite and positive")
    if "tokens" in record and (record["output_tokens"] != len(record["tokens"])
            or (record["correct"] and record["tokens"] != record["reference_tokens"])):
        raise ValueError("Benchmark token counts or correctness flag are inconsistent")


def paired_tokens_match(record, reference):
    return "tokens" not in record or record["tokens"] == reference.get("tokens")


def summarize(output):
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    records = [read_json(p) for p in sorted((output / "records" / "benchmark").glob("*.json"))]
    if not records:
        raise ValueError("No benchmark results found")
    if any(r["fingerprint"] != manifest["fingerprint"] or r["profiled"] for r in records):
        raise ValueError("Mixed or profiled benchmark results")
    groups = {}
    seen = set()
    for record in records:
        key = (record["method"], record["id"], record["repeat"])
        if key in seen:
            raise ValueError("Duplicate benchmark method/sample/repeat")
        seen.add(key)
        validate_benchmark_record(record)
        groups.setdefault(record["method"], []).append(record)
    baseline = {(r["id"], r["repeat"]): r for r in groups.get("ordinary", [])}
    fixed = {(r["id"], r["repeat"]): r for r in groups.get("fixed", [])}
    expected = {(sample, repeat) for sample in manifest["test_ids"]
                for repeat in range(manifest["suite"]["repeats"])}
    required_methods = set(BENCHMARK_METHODS)
    complete = set(groups) == required_methods and all(
        len(values) == len(expected) and {(r["id"], r["repeat"]) for r in values} == expected
        and all(r["correct"] for r in values) for values in groups.values())
    complete = complete and all(
        paired_tokens_match(r, baseline.get((r["id"], r["repeat"]), {}))
        for r in records)
    rows = []
    for method, values in sorted(groups.items()):
        valid = [r for r in values if r["correct"] and (r["id"], r["repeat"]) in baseline
                 and baseline[(r["id"], r["repeat"])]["correct"]
                 and paired_tokens_match(r, baseline[(r["id"], r["repeat"])])]
        seconds = sum(r["seconds"] for r in valid)
        base_seconds = sum(baseline[(r["id"], r["repeat"])]["seconds"] for r in valid)
        round_rows = [v for r in values for v in r["rounds"]]
        proposed = sum(r["candidate_tokens"] for r in round_rows)
        fixed_pairs = [r for r in valid if (r["id"], r["repeat"]) in fixed
                       and fixed[(r["id"], r["repeat"])]["correct"]
                       and paired_tokens_match(r, fixed[(r["id"], r["repeat"])])]
        fixed_seconds = sum(r["seconds"] for r in fixed_pairs)
        switch_peaks = [r["switch_peak_allocated_bytes"] for r in round_rows if "switch_peak_allocated_bytes" in r]
        rebuild_extras = [r["switch_extra_allocated_bytes"] for r in round_rows
                          if r["rebuilt"] and "switch_extra_allocated_bytes" in r]
        rows.append({"method": method, "runs": len(values), "correct_runs": sum(r["correct"] for r in values),
                     "paired_runs": len(valid), "speedup_vs_ordinary": base_seconds / seconds if seconds else None,
                     "speedup_vs_dev_best_fixed": sum(fixed[(r["id"], r["repeat"])]["seconds"] for r in fixed_pairs) / fixed_seconds if fixed_seconds else None,
                     "tokens_per_second": sum(r["output_tokens"] for r in valid) / seconds if seconds else None,
                     "mean_seconds": statistics.mean(r["seconds"] for r in values),
                     "max_peak_GiB": max(r["peak_allocated_bytes"] for r in values) / 2**30,
                     "max_switch_peak_GiB": max(switch_peaks) / 2**30 if switch_peaks else None,
                     "max_rebuild_extra_MiB": max(rebuild_extras) / 2**20 if rebuild_extras else None,
                     "acceptance": sum(r["accepted_tokens"] for r in round_rows) / proposed if proposed else None,
                     "mean_draft_kv_bytes": (statistics.mean(r["draft_kv_bytes"] for r in round_rows)
                                              if round_rows and all("draft_kv_bytes" in r for r in round_rows) else None),
                     "max_draft_kv_bytes": (max(r["draft_kv_bytes"] for r in round_rows)
                                            if round_rows and all("draft_kv_bytes" in r for r in round_rows) else None),
                     "rebuilds": sum(r["rebuilt"] for r in round_rows),
                     "budget_only_switches": sum(r.get("switch_action") == "resize_only" and r["switch_success"]
                                                 for r in round_rows),
                     "switch_failures": sum(not r["switch_success"] for r in round_rows),
                     "switch_ms": sum(r["switch_ms"] for r in round_rows),
                     "control_ms": sum(r["control_ms"] for r in round_rows)})
    save_json(output / "summary.json", rows)
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    per_prompt = []
    for method, values in sorted(groups.items()):
        for sample in sorted({r["id"] for r in values}):
            chosen = [r for r in values if r["id"] == sample]
            times = [r["seconds"] for r in chosen]
            per_prompt.append({"method": method, "id": sample, "runs": len(times),
                               "mean_seconds": statistics.mean(times),
                               "stdev_seconds": statistics.stdev(times) if len(times) > 1 else 0,
                               "correct": all(r["correct"] for r in chosen)})
    save_json(output / "per_prompt.json", per_prompt)
    save_json(output / "completion.json", {"complete": complete, "expected_runs_per_method": len(expected),
                                          "expected_methods": sorted(required_methods)})
    headers = list(rows[0])
    precision = manifest.get("precision", {})
    precision_label = (f"目标模型 {precision.get('target_compute_dtype', manifest['config']['dtype'])}；"
                       f"草稿模型 {precision.get('draft_compute_dtype', manifest['config']['dtype'])}") if 'config' in manifest else "未记录精度"
    data_note = manifest.get("data_note", "数据集路径记录在本次运行清单的套件配置中。")
    cells = lambda row: "".join(f"<td>{html.escape(format(row[h], '.3f') if isinstance(row[h], float) else str(row[h]))}</td>" for h in headers)
    body = "".join(f"<tr>{cells(row)}</tr>" for row in rows)
    document = f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>单卡推理实验结果</title>
<style>body{{font:16px system-ui;margin:32px;color:#172033}}table{{border-collapse:collapse;font-size:14px}}td,th{{border:1px solid #ccd5df;padding:10px}}th{{background:#eef3f8}}p{{max-width:1000px;line-height:1.6}}.scroll{{overflow:auto}}</style>
<h1>单卡推理实验结果</h1><p><strong>状态：{'全部实验完成且输出一致' if complete else '未完成或存在失败：不能作为最终结论'}</strong></p><p>加速比 = 相同输入与重复编号下对照方法总耗时 / 当前方法总耗时；大于 1 才表示加速。仅纳入 token 完全一致的配对结果。固定参数对照仅根据 dev 选择。</p>
<p><strong>计算精度：{html.escape(precision_label)}</strong>。加速比仅适用于此精度组合；目标 FP32 结果不能解释为 FP16 部署加速。FP32 目标权重由已加载的 FP16 权重转换，未恢复原检查点的额外精度。</p>
<p>计时包括预填充、草稿生成、目标校验、控制和重建，不包括模型加载与分词。所有方法均同时驻留两个模型，因此这里的普通解码显存不能代表仅加载目标模型的最低显存。草稿缓存压缩不降低目标缓存，完整预填充和重建也可能增加峰值。</p>
<p>报告同时记录整段生成峰值、切换期间峰值，以及成功重建时相对切换前的最大显存增量。三者均按 CUDA 已分配显存统计。预算只改上限时计为 budget_only_switches。</p>
<p>{html.escape(data_note)} 逐输入重复波动见 per_prompt.json。本报告测量单请求生成耗时和显存。</p>
<div class="scroll"><table><tr>{''.join('<th>'+h+'</th>' for h in headers)}</tr>{body}</table></div>
<p>GPU：{html.escape(manifest['gpu'])}；PyTorch：{html.escape(manifest['torch'])}；Transformers：{html.escape(manifest['transformers'])}</p>
<p>原始记录保存在 records/benchmark，每轮包含缓存预算、接受数量、切换成本和决策原因。若 joint 没有切换，应如实报告策略保持原配置。</p></html>'''
    (output / "report.html").write_text(document, encoding="utf-8")
    print(f"Report: {output / 'report.html'}", flush=True)
    return rows
