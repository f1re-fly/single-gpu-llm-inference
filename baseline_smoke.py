import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/root/bayes-tmp/models/Qwen2.5-1.5B-Instruct"

print("正在加载分词器……", flush=True)
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)

print("正在加载模型到 GPU……", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map={"": "cuda:0"},
    local_files_only=True,
    use_safetensors=True,
)
model.eval()

prompt = "请用三句话解释什么是大语言模型推理。"
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False,
).to("cuda:0")

print("正在生成……", flush=True)
with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
    )

input_ids = inputs["input_ids"][0].tolist()
output_ids = outputs[0, len(input_ids):].tolist()
answer = tokenizer.decode(output_ids, skip_special_tokens=True)

print("\n模型回答：")
print(answer)
print("\n生成 token 数：", len(output_ids))
print("模型设备：", next(model.parameters()).device)
print("模型精度：", next(model.parameters()).dtype)

Path("results").mkdir(exist_ok=True)
result = {
    "model_path": MODEL_PATH,
    "prompt": prompt,
    "input_token_ids": input_ids,
    "output_token_ids": output_ids,
    "answer": answer,
    "max_new_tokens": 128,
    "do_sample": False,
}
Path("results/baseline_smoke.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print("结果已保存到 results/baseline_smoke.json")
