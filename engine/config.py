"""Configuration and inputs; usable without installing GPU dependencies."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class InferenceConfig:
    target_model: str
    draft_model: str
    dtype: str
    attention_backend: str
    device: str
    max_new_tokens: int
    num_assistant_tokens: int
    prompts_file: str


def load_config(path):
    path = Path(path).resolve()
    config = InferenceConfig(**json.loads(path.read_text(encoding="utf-8-sig")))
    for name in ("target_model", "draft_model", "prompts_file"):
        value = getattr(config, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty path")
    for name in ("max_new_tokens", "num_assistant_tokens"):
        value = getattr(config, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if config.dtype != "float16":
        raise ValueError("This baseline currently supports float16 only")
    if config.attention_backend != "sdpa":
        raise ValueError("Use sdpa to preserve the verified baseline")
    if config.device != "cuda:0":
        raise ValueError("This baseline uses one visible GPU: cuda:0")
    prompts_path = Path(config.prompts_file)
    if not prompts_path.is_absolute():
        prompts_path = path.parent / prompts_path
    prompts = json.loads(prompts_path.read_text(encoding="utf-8-sig"))
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Prompts must be a nonempty list")
    if any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("Each prompt must be a nonempty string")
    if len(set(prompts)) != len(prompts):
        raise ValueError("Duplicate prompts are not allowed in this smoke check")
    return config, prompts
