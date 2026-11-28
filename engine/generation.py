"""Ordinary and built-in assisted generation; no custom cache optimization yet."""


def prepare_inputs(runtime, prompt):
    text = runtime.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    return runtime.tokenizer(
        text, return_tensors="pt", add_special_tokens=False,
    ).to(runtime.device)


def generate(runtime, inputs, config, *, assisted=False):
    import torch

    options = dict(
        max_new_tokens=config.max_new_tokens, do_sample=False,
        temperature=None, top_p=None, top_k=None, use_cache=True,
        pad_token_id=runtime.tokenizer.pad_token_id,
    )
    if assisted:
        # Reset per request so a prior call cannot change the intended policy.
        runtime.draft.generation_config.num_assistant_tokens = config.num_assistant_tokens
        runtime.draft.generation_config.num_assistant_tokens_schedule = "constant"
        runtime.draft.generation_config.assistant_confidence_threshold = 0.0
        options["assistant_model"] = runtime.draft
    with torch.inference_mode():
        outputs = runtime.target.generate(**inputs, **options)
    return outputs[0, inputs["input_ids"].shape[1]:].tolist()


def generate_ordinary(runtime, inputs, config):
    return generate(runtime, inputs, config)


def generate_assisted(runtime, inputs, config):
    return generate(runtime, inputs, config, assisted=True)
