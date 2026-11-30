"""Token-level comparison shared by local tests and the cloud runner."""


def first_difference(expected, actual):
    for index, (left, right) in enumerate(zip(expected, actual)):
        if left != right:
            return index
    if len(expected) != len(actual):
        return min(len(expected), len(actual))
    return None


def index_reference(records, prompts):
    if not isinstance(records, list):
        raise ValueError("Reference must be the old speculative_smoke.json list")
    reference = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
            raise ValueError("Invalid reference record")
        prompt = record["prompt"]
        if prompt in reference:
            raise ValueError("Duplicate prompt in reference")
        for key in ("input_token_ids", "ordinary_token_ids", "assisted_token_ids"):
            ids = record.get(key)
            if not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError(f"Invalid reference field: {key}")
        reference[prompt] = record
    if set(reference) != set(prompts):
        raise ValueError("Reference and configured prompts must match exactly")
    return reference


def compare_record(record, reference=None):
    checks = {
        "ordinary_vs_assisted": first_difference(
            record["ordinary_token_ids"], record["assisted_token_ids"]
        )
    }
    if reference is not None:
        for key in ("input_token_ids", "ordinary_token_ids", "assisted_token_ids"):
            checks[f"reference_{key}"] = first_difference(reference[key], record[key])
    return {"passed": all(value is None for value in checks.values()),
            "first_differences": checks}
