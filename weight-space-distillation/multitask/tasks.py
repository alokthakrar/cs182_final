"""Shared pieces for the multi-task repair cases: rules, pools, models, patches.

A task is one Boolean rule at one input size (6 to 12 bits). The hidden width
shrinks as the input grows so every classifier has about 1,345 parameters, the
size of the original 12-96-1 network.
"""
import itertools
import json
import math
import random

import torch
from torch import nn

CLEAN_ARGS = dict(steps=700, lr=0.02, weight_decay=0.01)
REPAIR_ARGS = dict(steps=20, lr=0.02, weight_decay=0.01)
TARGET_PARAMS = 1345
MAX_EDITS = 6
POOL_SEED = 12862026
SIZES = tuple(range(6, 13))
# Shares of the 2^n inputs. The clean classifier is fit on every input, so these
# pools only separate what the fault selector, the editor and the scorer see.
POOL_SHARES = (("calibration", 0.25), ("support", 0.125), ("qualification", 0.25), ("test", 0.375))

INSTRUCTIONS = (
    "Repair this altered binary classifier using only the supplied checkpoint and five labeled "
    "examples. Architecture h=ReLU(W1 x+b1), logit=W2·h+b2, predicts 1 iff logit>=0. You may "
    "compute forward activations, logits and candidate edits using these tensors and examples only. "
    "Do not use gradients. Do not read other cases, clean checkpoints, external data or labels. "
    'Return only JSON {"edits":[{"param":"W2","index":[0],"value":0.5}],"rationale":"brief"} with at '
    "most six finite scalar replacements, zero-based indices, unique coordinates. W1 indices "
    "[row,col], W2 and b1 [row], b2 []. An empty list is allowed. Aim to recover mistakes while "
    "preserving correct predictions."
)


def _split(x):
    """First n//2 bits and the rest."""
    a = x.shape[1] // 2
    return x[:, :a], x[:, a:]


def _pair(x):
    """Two equal-length groups of n//2 bits. An odd last bit is ignored."""
    a = x.shape[1] // 2
    return x[:, :a], x[:, a:2 * a]


def _half_up(k):
    return math.ceil(k / 2)


def xor_thresholds(x):
    a, b = _split(x)
    return (a.sum(1) >= _half_up(a.shape[1])) != (b.sum(1) >= _half_up(b.shape[1]))


def majority(x):
    return x.sum(1) >= _half_up(x.shape[1])


def parity3(x):
    return x[:, :3].sum(1) % 2 == 1


def count_band(x):
    ones, mid = x.sum(1), x.shape[1] // 2
    return (ones == mid) | (ones == mid + 1)


def mux(x):
    address = (2 * x[:, 0] + x[:, 1]).long()
    return x[:, 2:6].gather(1, address[:, None])[:, 0] == 1


def compare(x):
    a, b = _pair(x)
    place = 2.0 ** torch.arange(a.shape[1] - 1, -1, -1)
    return (a * place).sum(1) > (b * place).sum(1)


def dnf(x):
    return ((x[:, 0] * x[:, 1]) + (x[:, 2] * x[:, 3]) + (x[:, 4] * x[:, 5])) >= 1


def cnf(x):
    return ((x[:, 0] + x[:, 1]) >= 1) & ((x[:, 2] + x[:, 3]) >= 1) & ((x[:, 4] + x[:, 5]) >= 1)


def halves_differ(x):
    a, b = _pair(x)
    return (a != b).sum(1) >= _half_up(a.shape[1])


def weighted_threshold(x):
    weight = torch.tensor([float(i % 3 + 1) for i in range(x.shape[1])])
    return 2 * (x * weight).sum(1) >= weight.sum()


RULES = {
    "xor_thresholds": (xor_thresholds, "exactly one half of the bits has at least half of its bits set"),
    "majority": (majority, "at least half of all bits are set"),
    "parity3": (parity3, "an odd number of the first three bits are set"),
    "count_band": (count_band, "the number of set bits is n//2 or n//2+1"),
    "mux": (mux, "bits 0-1 address one of bits 2-5, and that bit is set"),
    "compare": (compare, "the first n//2 bits, read as a binary number, exceed the next n//2 bits"),
    "dnf": (dnf, "(x0 and x1) or (x2 and x3) or (x4 and x5)"),
    "cnf": (cnf, "(x0 or x1) and (x2 or x3) and (x4 or x5)"),
    "halves_differ": (halves_differ, "the first and next n//2 bits differ in at least half their positions"),
    "weighted_threshold": (weighted_threshold, "bits weighted 1,2,3,1,2,3,... reach half the total weight"),
}


def hidden_size(n):
    return round((TARGET_PARAMS - 1) / (n + 2))


def inputs(n):
    return torch.tensor(list(itertools.product((0.0, 1.0), repeat=n)))


def labels(rule, x):
    return RULES[rule][0](x).bool()


def pools(n):
    ids = list(range(2 ** n))
    random.Random(POOL_SEED + n).shuffle(ids)
    out, start = {}, 0
    for name, share in POOL_SHARES:
        size = round(share * len(ids))
        out[name] = ids[start:start + size]
        start += size
    return out


def new_model(n, hidden):
    return nn.Sequential(nn.Linear(n, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def fit(model, x, y, steps, lr, weight_decay):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        optimizer.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y.float()).backward()
        optimizer.step()


def serialize_weights(model):
    return {
        "W1": [[round(v, 5) for v in row] for row in model[0].weight.detach().tolist()],
        "b1": [round(v, 5) for v in model[0].bias.detach().tolist()],
        "W2": [round(v, 5) for v in model[-1].weight[0].detach().tolist()],
        "b2": round(model[-1].bias[0].item(), 5),
    }


@torch.no_grad()
def model_from_weights(weights):
    model = new_model(len(weights["W1"][0]), len(weights["W1"]))
    model[0].weight.copy_(torch.tensor(weights["W1"]))
    model[0].bias.copy_(torch.tensor(weights["b1"]))
    model[-1].weight[0].copy_(torch.tensor(weights["W2"]))
    model[-1].bias[0] = weights["b2"]
    return model


@torch.no_grad()
def correct(model, x, y):
    return (model(x).flatten() >= 0) == y


def parse_response(raw):
    """Return the patch in a response: a dict, or text ending in a JSON object with "edits"."""
    if isinstance(raw, dict):
        if "edits" in raw:
            return raw
        raw = next((raw[k] for k in ("response", "completion", "text") if isinstance(raw.get(k), str)), None)
    if not isinstance(raw, str):
        raise ValueError("No patch found")
    raw = raw.rsplit("</think>", 1)[-1]
    decoder = json.JSONDecoder()
    found = None
    for start in (i for i, ch in enumerate(raw) if ch == "{"):
        try:
            obj, _ = decoder.raw_decode(raw[start:])
        except ValueError:
            continue
        if isinstance(obj, dict) and "edits" in obj:
            found = obj
    if found is None:
        raise ValueError("No JSON object with an edits key")
    return found


def apply_patch(weights, patch):
    """Return a patched copy of `weights`. Raises ValueError on any rule break."""
    edits = patch.get("edits") if isinstance(patch, dict) else None
    if not isinstance(edits, list) or len(edits) > MAX_EDITS:
        raise ValueError(f"edits must be a list of at most {MAX_EDITS}")
    hidden, n = len(weights["W1"]), len(weights["W1"][0])
    shape = {"W1": (hidden, n), "b1": (hidden,), "W2": (hidden,), "b2": ()}
    out = json.loads(json.dumps(weights))
    seen = set()
    for edit in edits:
        if not isinstance(edit, dict) or edit.get("param") not in shape:
            raise ValueError("Each edit needs a param of W1, b1, W2 or b2")
        param, index, value = edit["param"], edit.get("index"), edit.get("value")
        if (not isinstance(index, list) or len(index) != len(shape[param])
                or any(type(i) is not int or not 0 <= i < size for i, size in zip(index, shape[param]))):
            raise ValueError(f"Bad index {index} for {param}")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Edit values must be finite numbers")
        if (param, *index) in seen:
            raise ValueError("Duplicate coordinate")
        seen.add((param, *index))
        if param == "b2":
            out["b2"] = float(value)
        elif param == "W1":
            out["W1"][index[0]][index[1]] = float(value)
        else:
            out[param][index[0]] = float(value)
    return out
