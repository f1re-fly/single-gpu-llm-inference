"""Deterministic synthetic diagnostic inputs, with distinct dev/test content."""

import json
from pathlib import Path


def records():
    rows = []
    for split, offset in (("dev", 100), ("test", 700)):
        for length, count in (("short", 6), ("long", 96)):
            facts = "\n".join(f"记录 {i}: 仓库编号 {offset+i}，库存 {i*3+11} 件。" for i in range(count))
            rows.append({"id": f"{split}-retrieve-{length}", "split": split, "task": "retrieval",
                         "prompt": f"阅读记录，回答最后一个仓库的编号和库存，并解释你依据的记录。\n{facts}"})
            text = "\n".join(f"第 {i+1} 天，团队检查了 {offset+i} 号设备，记录温度并清理过滤器。" for i in range(count))
            rows.append({"id": f"{split}-summary-{length}", "split": split, "task": "summary",
                         "prompt": f"将以下工作记录概括为三点，保留设备编号范围，不要编造记录外的信息。\n{text}"})
            code = "\n".join(f"    ({offset+i}, {i % 7})," for i in range(count))
            rows.append({"id": f"{split}-code-{length}", "split": split, "task": "code",
                         "prompt": f"下面是 Python 数据。请编写函数，按第二个元素分组，返回每组第一个元素的总和。解释复杂度。\nrows = [\n{code}\n]"})
    return rows


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "project_prompts.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in records()) + "\n", encoding="utf-8")
    print(path)
