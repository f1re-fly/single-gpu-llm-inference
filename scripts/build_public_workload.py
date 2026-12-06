"""Build the curated evaluation prompts from pinned SQuAD and HumanEval files."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


SQUAD_SOURCES = {
    "dev": ("train", "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"),
    "test": ("dev", "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"),
}
HUMAN_EVAL_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"

# Name, source article, paragraph range [start, stop), question ID, input band.
SQUAD_CASES = {
    "dev": (
        ("solar-energy", "Solar_energy", 0, 1, "56ce9034aab44d1400b88890", "short"),
        ("symbiosis", "Symbiosis", 2, 3, "56ddda2d66d3e219004dad2b", "short"),
        ("architecture", "Architecture", 0, 7, "56de29c64396321400ee2617", "long"),
        ("web-archive", "Wayback_Machine", 0, 7, "56ddb46c9a695914005b958f", "long"),
        ("genome", "Genome", 0, 1, None, "short"),
        ("lighting", "Lighting", 6, 7, None, "short"),
        ("new-york", "New_York_City", 2, 7, None, "long"),
        ("bell", "Alexander_Graham_Bell", 7, 10, None, "long"),
    ),
    "test": (
        ("complexity", "Computational_complexity_theory", 8, 9, "56e19724cd28a01900c679f6", "short"),
        ("california-qa", "Southern_California", 3, 4, "5705e4fe75f01819005e7704", "short"),
        ("steam-engine", "Steam_engine", 5, 9, "57113c6da58dae1900cd6d32", "long"),
        ("packet-switching", "Packet_switching", 0, 5, "5725d34089a1e219009abf50", "long"),
        ("normans", "Normans", 13, 14, None, "short"),
        ("california-summary", "Southern_California", 1, 2, None, "short"),
        ("amazon", "Amazon_rainforest", 2, 6, None, "long"),
        ("geology", "Geology", 3, 8, None, "long"),
    ),
}
HUMAN_EVAL_CASES = {
    "dev": ((14, "short"), (45, "short"), (32, "medium"), (109, "medium")),
    "test": ((27, "short"), (55, "short"), (68, "medium"), (127, "medium")),
}


def read_source(path, checksum):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return data


def squad_prompts(source_dir, split):
    source_split, checksum = SQUAD_SOURCES[split]
    source = json.loads(read_source(source_dir / f"{source_split}-v2.0.json", checksum))
    articles = {article["title"]: article["paragraphs"] for article in source["data"]}
    for name, title, start, stop, question_id, input_band in SQUAD_CASES[split]:
        paragraphs = articles[title][start:stop]
        passage = "\n\n".join(paragraph["context"].strip() for paragraph in paragraphs)
        provenance = {"dataset": "SQuAD 2.0", "split": source_split, "article": title,
                      "paragraph_indices": list(range(start, stop))}
        if question_id is None:
            task = "summary"
            prompt = ("Summarize the passage in three concise bullet points using only information from the passage."
                      f"\n\n{passage}")
        else:
            task = "retrieval"
            question = next(q["question"].strip() for paragraph in paragraphs for q in paragraph["qas"]
                            if q["id"] == question_id and not q["is_impossible"])
            prompt = ("Answer the question in one sentence using only the passage."
                      f"\n\nPassage:\n{passage}\n\nQuestion: {question}")
            provenance["question_id"] = question_id
        yield {"id": f"public-{split}-{name}", "split": split, "task": task,
               "input_band": input_band, "prompt": prompt, "source": provenance}


def build_workload(source_dir):
    raw_code = read_source(source_dir / "HumanEval.jsonl.gz", HUMAN_EVAL_SHA256)
    code = {item["task_id"]: item["prompt"] for item in map(json.loads, gzip.decompress(raw_code).splitlines())}
    rows = []
    for split in ("dev", "test"):
        rows.extend(squad_prompts(source_dir, split))
        for number, input_band in HUMAN_EVAL_CASES[split]:
            task_id = f"HumanEval/{number}"
            rows.append({"id": f"public-{split}-humaneval-{number}", "split": split, "task": "code",
                         "input_band": input_band,
                         "prompt": "Complete the Python function. Return only code.\n\n" + code[task_id].rstrip(),
                         "source": {"dataset": "HumanEval", "task_id": task_id}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="Directory with the three pinned source files")
    parser.add_argument("--output", type=Path, default=Path("data/public_workload.jsonl"))
    args = parser.parse_args()
    rows = build_workload(args.sources)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8", newline="\n")
    print(f"Wrote {len(rows)} prompts to {args.output}")


if __name__ == "__main__":
    main()
