"""Paired evaluation of draft cache content selection on new synthetic inputs."""
import csv
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import random
import time
from zipfile import ZipFile, ZIP_DEFLATED

from engine.config import load_config
from engine.generation import generate_ordinary, prepare_inputs
from engine.loading import load_runtime
from optimizer.experiments import read_json, save_json, digest
from optimizer.generation import run, synchronize
from optimizer.policy import Policy
from optimizer.query_history import HistorySelector


METHODS = ("ordinary", "full", "recent", "uniform", "query")
B, K, SINKS, REPEATS = 1536, 1, 4, 3
OUT = Path("results/query_cache_v2")


def cases():
    # Synthetic, unseen records. Vary placement so early-history retention is
    # never rewarded by construction on every long case. All methods see the
    # identical question inside the prompt; only its text guides selection.
    result = []
    families = [("检索", "冷链报警"), ("检索", "风机故障"), ("摘要", "支付延迟"),
                ("摘要", "光纤中断"), ("代码", "库存冻结"), ("代码", "构建失败")]
    for i, (task, topic) in enumerate(families):
        for j, (length, placement) in enumerate((("short", .5), ("long", .12), ("long", .5), ("long", .88))):
            rng = random.Random(3921 + 371*i + j)
            count = 10 if length == "short" else 112
            pivot = int(count * placement)
            tag = f"ZX-{rng.randint(1000, 9999)}"
            lines = []
            for index in range(count):
                match = pivot <= index < pivot+3
                code = tag if match else f"KR-{10000+index}"
                subject = topic if match else rng.choice(("例行巡检","等待交接","常规通知","日常盘点"))
                lines.append(f"事件 {index+1} | {code} | {subject} | 分组 {rng.choice('ABCD')} | "
                             f"耗时 {rng.randint(5,95)} 分钟 | 状态 {rng.choice(('完成','待处理','重开'))}")
            action = {"检索":"列出对应的事件编号和耗时，用原文的字段核对。",
                      "摘要":"用三点总结这些事件的状态和耗时，给出记录依据。",
                      "代码":"写一个 Python 函数筛选对应记录并按分组加总耗时，再说明字段解析。"}[task]
            question = f"针对 {tag} 的{topic}记录，{action}"
            prompt = "请阅读下面的事件记录。\n" + "\n".join(lines) + "\n问题：" + question
            result.append(dict(id=f"case-{i}-{j}", family=i, task=task, length=length,
                               placement=placement, question=question, prompt=prompt))
    return result


def execute(runtime, inputs, config, method, question):
    import torch
    synchronize(runtime.device)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rounds = []
    if method == "ordinary":
        tokens = generate_ordinary(runtime, inputs, config)
    else:
        budget = None if method == "full" else B
        selector = None
        if method in ("query", "uniform"):
            ids = runtime.tokenizer(question, add_special_tokens=False)["input_ids"]
            selector = HistorySelector(tuple(ids), mode=method)
        policy = Policy("fixed", budget, K, [B], [K])
        result = run(runtime, inputs, config, policy, selector=selector, sinks=SINKS)
        rounds, tokens = result.rounds, result.token_ids
    synchronize(runtime.device)
    elapsed = time.perf_counter() - start
    return dict(tokens=tokens, rounds=rounds, seconds=elapsed,
                peak_bytes=torch.cuda.max_memory_allocated())


def summarize(records):
    rows = []
    for length in ("short", "long", "all"):
        subset = [r for r in records if length == "all" or r["length"] == length]
        expected = {(r["id"], rep) for r in cases() if length == "all" or r["length"] == length
                    for rep in range(REPEATS)}
        methods = {m: [r for r in subset if r["method"] == m] for m in METHODS}
        def complete(rows):
            return (len(rows) == len(expected) and {(r["id"],r["repeat"]) for r in rows} == expected
                    and all(r["correct"] for r in rows))
        for m, trials in methods.items():
            seconds = sum(r["seconds"] for r in trials)
            rounds = [v for r in trials for v in r["rounds"]]
            proposed = sum(v["candidate_tokens"] for v in rounds)
            item = dict(length=length, method=m, exact=sum(r["correct"] for r in trials),
                        expected=len(expected), mean_seconds=seconds / len(trials),
                        average_rounds=len(rounds)/len(trials) if rounds else None,
                        acceptance=sum(v["accepted_tokens"] for v in rounds)/proposed if proposed else None,
                        max_draft_KV_MiB=max((v["draft_kv_bytes"]/2**20 for v in rounds),default=None),
                        peak_GiB=max(r["peak_bytes"] for r in trials)/2**30)
            for base in ("ordinary","recent","uniform"):
                pair_ok = complete(trials) and complete(methods[base])
                item["speedup_vs_"+base] = sum(r["seconds"] for r in methods[base])/seconds if pair_ok else None
            rows.append(item)
    return rows


def main():
    import fcntl
    import torch
    import transformers
    import unittest
    if transformers.__version__ != "4.51.3":
        raise RuntimeError("Requires the project's pinned transformers 4.51.3")
    checks = unittest.defaultTestLoader.discover("tests", pattern="test_query_history.py")
    checked = unittest.TextTestRunner(verbosity=1).run(checks)
    if checked.testsRun != 4 or checked.skipped or not checked.wasSuccessful():
        raise RuntimeError("Cache selection preflight did not pass all four checks")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        suite = cases()
        config_path = Path("configs/target_fp32.json")
        config, _ = load_config(config_path)
        config = replace(config, max_new_tokens=64, num_assistant_tokens=K)
        if config.target_compute_dtype != "float32" or config.dtype != "float16":
            raise ValueError("Expected validated FP32 target / FP16 draft")
        sources = [Path(__file__), config_path, *Path("optimizer").glob("*.py"), *Path("engine").glob("*.py")]
        signature = digest([suite, {str(p.name)+str(p.parent.name):sha256(p.read_bytes()).hexdigest() for p in sources},
                            torch.__version__, transformers.__version__, torch.cuda.get_device_name(0)])
        manifest = OUT/"manifest.json"
        if manifest.exists() and read_json(manifest)["signature"] != signature:
            raise ValueError("Existing v2 results have a different fingerprint. Archive them before a new run.")
        save_json(manifest, dict(signature=signature, B=B, k=K, sinks=SINKS, repeats=REPEATS,
                                 target=config.target_model, draft=config.draft_model, gpu=torch.cuda.get_device_name(0),
                                 precision="target FP32 promoted from FP16; draft FP16", workload=suite))
        runtime = load_runtime(config)
        records = []
        for case in suite:
            inputs = prepare_inputs(runtime, case["prompt"])
            n = inputs["input_ids"].shape[1]
            if (case["length"] == "long" and n <= B) or (case["length"] == "short" and n+64 >= B):
                raise ValueError(f"Unexpected length stratum: {n}")
            refpath = OUT/"references"/(case["id"]+".json")
            if not refpath.exists():
                save_json(refpath,generate_ordinary(runtime,inputs,config))
            reference = read_json(refpath)
            order = list(METHODS)
            random.Random(case["id"]).shuffle(order)
            warmed = set()
            for rep in range(REPEATS):
                offset = (2*rep) % len(order)
                for method in order[offset:] + order[:offset]:
                    path = OUT/"records"/f"{case['id']}-{method}-{rep}.json"
                    if path.exists():
                        r = read_json(path)
                        if r["signature"] != signature:
                            raise ValueError("Record fingerprint mismatch")
                    else:
                        if method not in warmed:
                            execute(runtime,inputs,config,method,case["question"])
                            warmed.add(method)
                        r = execute(runtime,inputs,config,method,case["question"])
                        r.update({key:case[key] for key in ("id","family","length","task","placement")})
                        r.update(method=method, repeat=rep, input_tokens=n, signature=signature,
                                 correct=(reference == r["tokens"]))
                        save_json(path,r)
                        print(case["id"],method,rep,"exact",r["correct"],flush=True)
                    records.append(r)
        rows = summarize(records)
        save_json(OUT/"summary.json",rows)
        with (OUT/"summary.csv").open("w",encoding="utf-8-sig",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        archive=OUT.parent/"query_cache_v2_results.zip"
        temporary=archive.with_suffix(".tmp")
        with ZipFile(temporary,"w",ZIP_DEFLATED) as handle:
            for p in sorted(OUT.rglob("*")):
                if p.suffix in {".csv",".json"}:
                    handle.write(p,p.relative_to(OUT))
        temporary.replace(archive)
        print("CACHE V2 COMPLETE",sum(r["correct"] for r in records),"/",len(records),archive,flush=True)


if __name__ == "__main__":
    main()
