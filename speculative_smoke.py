import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path("/root/bayes-tmp/models")
TARGET = ROOT / "Qwen2.5-1.5B-Instruct"
DRAFT = ROOT / "Qwen2.5-0.5B-Instruct"

def load_model(path):
    return AutoModelForCausalLM.from_pretrained(
        str(path),
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="sdpa",
    ).eval()

tokenizer = AutoTokenizer.from_pretrained(
    str(TARGET), local_files_only=True
)

print("加载目标模型……", flush=True)
target = load_model(TARGET)
print("加载草稿模型……", flush=True)
draft = load_model(DRAFT)

draft.generation_config.num_assistant_tokens = 4
draft.generation_config.num_assistant_tokens_schedule = "constant"
draft.generation_config.assistant_confidence_threshold = 0.0

print("目标模型设备：", next(target.parameters()).device)
print("草稿模型设备：", next(draft.parameters()).device)
print("模型加载后已分配显存：",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GiB")

prompts = [
    "请用三句话解释什么是大语言模型推理。",
    "计算 17 加 25，并简短说明计算过程。",
    "用 Python 编写一个函数，返回列表中所有偶数。",
]
records = []

for index, prompt in enumerate(prompts, 1):
    print(f"\n检查样例 {index}/{len(prompts)}……", flush=True)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        text, return_tensors="pt", add_special_tokens=False
    ).to("cuda:0")
    input_len = inputs["input_ids"].shape[1]

    settings = dict(
        max_new_tokens=128,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
    )

    with torch.inference_mode():
        ordinary = target.generate(**inputs, **settings)
        assisted = target.generate(
            **inputs, **settings, assistant_model=draft
        )

    ordinary_ids = ordinary[0, input_len:].tolist()
    assisted_ids = assisted[0, input_len:].tolist()
    equal = ordinary_ids == assisted_ids

    first_diff = next(
        (i for i, (a, b) in enumerate(zip(ordinary_ids, assisted_ids))
         if a != b),
        None,
    )
    if first_diff is None and len(ordinary_ids) != len(assisted_ids):
        first_diff = min(len(ordinary_ids), len(assisted_ids))

    print("普通 / 投机输出长度：", len(ordinary_ids), len(assisted_ids))
    print("token 完全一致：", equal)
    if not equal:
        print("首个差异位置（从 0 开始）：", first_diff)

    records.append({
        "prompt": prompt,
        "input_token_ids": inputs["input_ids"][0].tolist(),
        "ordinary_token_ids": ordinary_ids,
        "assisted_token_ids": assisted_ids,
        "equal": equal,
        "first_difference": first_diff,
    })

Path("results").mkdir(exist_ok=True)
Path("results/speculative_smoke.json").write_text(
    json.dumps(records, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print("\n通过样例数：", sum(r["equal"] for r in records), "/", len(records))
print("结果已保存到 results/speculative_smoke.json")
