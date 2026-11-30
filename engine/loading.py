"""Load both models on one GPU. Imports are deferred for CPU-only tooling."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Runtime:
    tokenizer: Any
    target: Any
    draft: Any
    device: str


def configure_numerics(config):
    """Match the precision diagnostic: promote loaded FP16 target weights only."""
    import torch
    if config.target_compute_dtype == "float32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")


def load_runtime(config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable: run this entry point in the cloud environment")
    configure_numerics(config)
    for path in (config.target_model, config.draft_model):
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Local model directory missing: {path}")
    tokenizer = AutoTokenizer.from_pretrained(config.target_model, local_files_only=True)
    draft_tokenizer = AutoTokenizer.from_pretrained(config.draft_model, local_files_only=True)
    if (tokenizer.get_vocab() != draft_tokenizer.get_vocab()
            or tokenizer.all_special_tokens != draft_tokenizer.all_special_tokens
            or tokenizer.all_special_ids != draft_tokenizer.all_special_ids):
        raise ValueError("Target and draft tokenizers are incompatible")

    def load(path):
        print(f"加载模型：{path}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, device_map={"": config.device},
            local_files_only=True, use_safetensors=True,
            attn_implementation=config.attention_backend,
        ).eval()
        if getattr(model.config, "use_sliding_window", False):
            raise ValueError("This full-cache baseline requires sliding window disabled")
        return model

    target = load(config.target_model)
    draft = load(config.draft_model)
    if config.target_compute_dtype == "float32":
        target.float()
    expected = torch.float32 if config.target_compute_dtype == "float32" else torch.float16
    if any(p.dtype != expected for p in target.parameters()):
        raise RuntimeError("Target parameter precision does not match the configuration")
    if any(p.dtype != torch.float16 for p in draft.parameters()):
        raise RuntimeError("Draft parameter precision does not match the configuration")
    print("目标模型设备：", next(target.parameters()).device)
    print("草稿模型设备：", next(draft.parameters()).device)
    print("目标 / 草稿模型精度：", next(target.parameters()).dtype, next(draft.parameters()).dtype)
    return Runtime(tokenizer, target, draft, config.device)
