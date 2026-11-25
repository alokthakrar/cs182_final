"""Shared pieces: the target MLP, patch parsing and checking, and scoring.

The MLP, weight format and patch rules match the Task 1 pilot (pilot.py), so a
patch scored here gets the same counts as `pilot.py replay`.
"""

import json
import math
import re

import torch
from torch import nn


FLOAT32_MAX = torch.finfo(torch.float32).max


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def new_model(architecture):
    inputs, hidden, outputs = architecture
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


def serialize_weights(model):
    return {
        "W1": [[round(v, 5) for v in row] for row in model[0].weight.detach().tolist()],
        "b1": [round(v, 5) for v in model[0].bias.detach().tolist()],
        "W2": [round(v, 5) for v in model[-1].weight[0].detach().tolist()],
        "b2": round(model[-1].bias[0].item(), 5),
    }


@torch.no_grad()
def model_from_weights(weights):
    hidden, inputs = len(weights["W1"]), len(weights["W1"][0])
    model = new_model((inputs, hidden, 1))
    model[0].weight.copy_(torch.tensor(weights["W1"]))
    model[0].bias.copy_(torch.tensor(weights["b1"]))
    model[-1].weight[0].copy_(torch.tensor(weights["W2"]))
    model[-1].bias[0] = weights["b2"]
    return model


@torch.no_grad()
def predict(model, x):
    return (model(x).flatten() >= 0).int()


def parse_response(text):
    """Return the last JSON object in `text` that has an "edits" key.

    Only the text after the last </think> counts, so JSON drafted while
    reasoning is never scored. A <think> with no </think> means the model ran
    out of tokens mid-reasoning. Raises ValueError when no answer is found.
    """
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        raise ValueError("unfinished <think> block")
    decoder = json.JSONDecoder()
    found = None
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "edits" in value:
            found = value
    if found is None:
        raise ValueError("no JSON object with an 'edits' key")
    return found


@torch.no_grad()
def apply_patch(model, patch, max_edits):
    """Apply scalar replacements in place, with the pilot's validation rules."""
    entries = patch.get("edits")
    if not isinstance(entries, list) or len(entries) > max_edits:
        raise ValueError(f"edits must be a list of at most {max_edits} entries")
    tensors = {
        "W1": model[0].weight, "b1": model[0].bias,
        "W2": model[-1].weight[0], "b2": model[-1].bias[0],
    }
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("param") not in tensors:
            raise ValueError(f"invalid edit: {entry!r}")
        param, index, value = entry["param"], entry.get("index"), entry.get("value")
        if not isinstance(index, list):
            raise ValueError(f"invalid index: {entry!r}")
        index = tuple(index)
        tensor = tensors[param]
        if (
            (param, index) in seen
            or len(index) != tensor.ndim
            or any(type(i) is not int or i < 0 or i >= n for i, n in zip(index, tensor.shape))
            or type(value) not in (float, int)
            or not math.isfinite(value)
            or abs(value) > FLOAT32_MAX
        ):
            raise ValueError(f"invalid edit: {entry!r}")
        tensor[index] = value
        seen.add((param, index))


def patch_to_response(patch, rationale):
    return json.dumps({"edits": patch["edits"], "rationale": rationale}, separators=(",", ":"))


def score_case(case, response_text):
    """Score one editor response on one case.

    Recovery is over held-out inputs the altered model gets wrong (against the
    case's target labels); preservation is over those it already gets right.
    An unparseable or invalid patch counts as no change, and the reason is kept.
    """
    x = torch.tensor(case["eval"]["x"], dtype=torch.float32)
    y = torch.tensor(case["eval"]["y"])
    altered = model_from_weights(case["altered_weights"])
    altered_right = predict(altered, x) == y
    edited = model_from_weights(case["altered_weights"])
    status = "valid"
    try:
        apply_patch(edited, parse_response(response_text), case["max_edits"])
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        status = f"invalid: {error}"
        edited = altered
    right = predict(edited, x) == y
    to_fix, to_keep = ~altered_right, altered_right
    changed = sum(
        int((a != b).sum()) for a, b in zip(edited.parameters(), altered.parameters(), strict=True)
    )
    result = {
        "status": status,
        "recovered": int(right[to_fix].sum()),
        "to_recover": int(to_fix.sum()),
        "preserved": int(right[to_keep].sum()),
        "to_preserve": int(to_keep.sum()),
        "test_correct": int(right.sum()),
        "test_total": len(y),
        "weights_changed": changed,
    }
    result["exact_repair"] = result["test_correct"] == result["test_total"]
    return result
