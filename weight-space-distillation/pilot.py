"""Generate and replay a single blind weight-space repair pilot on CPU."""

import argparse
import copy
import csv
import itertools
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
FEATURES = [f"x{i}" for i in range(12)]
ARCHITECTURE = (12, 96, 1)
TRAIN_SEED = 182
SPLIT_SEED = 18220261120
TARGET_FAULT_RATE = 0.20
MAX_SCALAR_EDITS = 6
CLEAN_ARGS = {"steps": 700, "lr": 0.02, "weight_decay": 0.01}
REPAIR_ARGS = {"steps": 20, "lr": 0.02, "weight_decay": 0.01}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def new_model():
    inputs, hidden, outputs = ARCHITECTURE
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


def fit(model, x, y, steps, lr, weight_decay):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(x).flatten()
        nn.functional.binary_cross_entropy_with_logits(logits, y).backward()
        optimizer.step()
    return time.perf_counter() - start


def logits(model, x):
    with torch.no_grad():
        return model(x).flatten()


def save_dataset():
    order = list(range(4096))
    random.Random(SPLIT_SEED).shuffle(order)
    splits = {}
    for name, indices in (
        ("train", order[:2048]),
        ("calibration", order[2048:2560]),
        ("repair_pool", order[2560:3072]),
        ("test", order[3072:]),
    ):
        splits.update({i: name for i in indices})

    with (RUN / "dataset.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "split", *FEATURES, "label"))
        for i, bits in enumerate(itertools.product((0, 1), repeat=12)):
            label = int((sum(bits[:6]) >= 3) != (sum(bits[6:]) >= 3))
            writer.writerow((i, splits[i], *bits, label))


def load_dataset():
    with (RUN / "dataset.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["id"]) for row in rows] != list(range(4096)):
        raise ValueError("Dataset IDs must be unique, complete, and ordered.")
    x = torch.tensor([[int(row[f]) for f in FEATURES] for row in rows], dtype=torch.float32)
    y = torch.tensor([int(row["label"]) for row in rows], dtype=torch.float32)
    splits = {
        name: torch.tensor([i for i, row in enumerate(rows) if row["split"] == name])
        for name in ("train", "calibration", "repair_pool", "test")
    }
    return x, y, splits


def serialize_weights(model):
    w1 = model[0].weight.detach().tolist()
    b1 = model[0].bias.detach().tolist()
    w2 = model[-1].weight[0].detach().tolist()
    b2 = model[-1].bias[0].item()
    return {
        "W1": [[round(v, 5) for v in row] for row in w1],
        "b1": [round(v, 5) for v in b1],
        "W2": [round(v, 5) for v in w2],
        "b2": round(b2, 5),
    }


@torch.no_grad()
def model_from_weights(weights):
    model = new_model()
    model[0].weight.copy_(torch.tensor(weights["W1"]))
    model[0].bias.copy_(torch.tensor(weights["b1"]))
    model[-1].weight[0].copy_(torch.tensor(weights["W2"]))
    model[-1].bias[0] = weights["b2"]
    return model


@torch.no_grad()
def choose_swap(clean, x, y):
    clean_outputs = logits(clean, x)
    clean_correct = (clean_outputs >= 0) == y.bool()
    activities = clean[1](clean[0](x))
    outgoing = clean[-1].weight[0]
    candidates = []
    for i, j in itertools.combinations(range(len(outgoing)), 2):
        delta = (outgoing[j] - outgoing[i]) * (activities[:, i] - activities[:, j])
        flipped = (clean_outputs + delta >= 0) != y.bool()
        fault_rate = (flipped[clean_correct]).float().mean().item()
        candidates.append((abs(fault_rate - TARGET_FAULT_RATE), i, j))
    _, i, j = min(candidates)
    return i, j


def select_examples(pool, clean_correct, altered_correct, y):
    order = pool.tolist()
    random.Random(SPLIT_SEED + 1).shuffle(order)
    damaged = [i for i in order if clean_correct[i] and not altered_correct[i]]
    preserved = [i for i in order if clean_correct[i] and altered_correct[i]]
    if len(damaged) < 3 or len(preserved) < 2:
        raise ValueError("Need at least three damaged and two preserved repair examples.")
    examples = damaged[:3] + preserved[:2]
    if len({y[i].item() for i in examples}) == 1:
        for pool_candidates, position in ((preserved, 4), (damaged, 2)):
            alternate = next((i for i in pool_candidates if y[i] != y[examples[0]]), None)
            if alternate is not None:
                examples[position] = alternate
                break
    random.Random(SPLIT_SEED + 2).shuffle(examples)
    return examples


def make_prompt(weights, x, y, examples):
    return (
        "You are the frozen LLM editor in a blind experiment on a freshly trained "
        "Boolean classifier. The supplied checkpoint has been altered. Use only the "
        "architecture, numeric weights, and five labeled examples in this file. "
        "You may reason about forward calculations internally. Propose a single "
        "patch that recovers correct predictions and preserves behavior elsewhere. "
        "The evaluator will apply your patch once with no feedback or retry.\n\n"
        "Architecture: h = ReLU(W1 x + b1), logit = dot(W2, h) + b2, "
        "class = 1 iff logit >= 0. Inputs are binary. W1 has one row per hidden unit. "
        "Each scalar edit is a replacement, with zero-based indices. For W1 use "
        "[row,column], for b1 and W2 use [index], and for the scalar b2 use []. "
        f"Propose at most {MAX_SCALAR_EDITS} scalar replacements. An empty list is allowed. "
        "Return one JSON object with keys edits and rationale, for example "
        '{"edits":[{"param":"W2","index":[0],"value":0.5}],"rationale":"brief explanation"}. '
        "Your final response should contain only the JSON object.\n\n"
        + json.dumps(
            {
                "checkpoint": weights,
                "labeled_examples": [
                    {"x": x[i].int().tolist(), "y": int(y[i])} for i in examples
                ],
            },
            separators=(",", ":"),
        )
        + "\n"
    )


def prepare():
    RUN.mkdir(exist_ok=True)
    torch.manual_seed(TRAIN_SEED)
    save_dataset()
    x, y, splits = load_dataset()
    train, calibration = splits["train"], splits["calibration"]
    model = new_model()
    seconds = fit(model, x[train], y[train], **CLEAN_ARGS)
    clean_weights = serialize_weights(model)
    clean = model_from_weights(clean_weights)
    clean_correct = (logits(clean, x) >= 0) == y.bool()
    if float(clean_correct[calibration].float().mean()) < 0.98:
        raise ValueError("Clean calibration accuracy below the prespecified 98% threshold.")

    i, j = choose_swap(clean, x[calibration], y[calibration])
    altered_weights = copy.deepcopy(clean_weights)
    altered_weights["W2"][i], altered_weights["W2"][j] = (
        altered_weights["W2"][j], altered_weights["W2"][i]
    )
    altered = model_from_weights(altered_weights)
    altered_correct = (logits(altered, x) >= 0) == y.bool()
    examples = select_examples(splits["repair_pool"], clean_correct, altered_correct, y)
    write_json(RUN / "clean_weights.json", clean_weights)
    write_json(RUN / "altered_weights.json", altered_weights)
    (RUN / "editor_prompt.txt").write_text(
        make_prompt(altered_weights, x, y, examples), encoding="utf-8"
    )
    write_json(
        RUN / "setup.json",
        {
            "architecture": ARCHITECTURE,
            "parameter_count": sum(p.numel() for p in clean.parameters()),
            "torch_seed": TRAIN_SEED,
            "split_seed": SPLIT_SEED,
            "split_sizes": {name: len(indices) for name, indices in splits.items()},
            "support_ids_in_prompt_order": examples,
            "max_editor_scalar_replacements": MAX_SCALAR_EDITS,
            "fault": {
                "type": "swap_two_output_weights",
                "indices": [i, j],
                "target_damage_fraction_on_calibration": TARGET_FAULT_RATE,
                "clean_correct_calibration": int(clean_correct[calibration].sum()),
                "new_calibration_errors": int(
                    (clean_correct[calibration] & ~altered_correct[calibration]).sum()
                ),
            },
            "clean_training": CLEAN_ARGS,
            "adamw_repair": REPAIR_ARGS,
            "clean_training_seconds": round(seconds, 4),
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "os": platform.system(),
                "architecture": platform.machine(),
                "device": "CPU",
                "torch_threads": torch.get_num_threads(),
            },
        },
    )
    print("Prepared the checkpoint and blinded editor prompt.")


@torch.no_grad()
def apply_patch(model, patch):
    entries = patch["edits"]
    if not isinstance(entries, list) or len(entries) > MAX_SCALAR_EDITS:
        raise ValueError("Invalid scalar edit count.")
    tensors = {
        "W1": model[0].weight, "b1": model[0].bias,
        "W2": model[-1].weight[0], "b2": model[-1].bias[0],
    }
    seen = set()
    for entry in entries:
        param, index, value = entry["param"], tuple(entry["index"]), entry["value"]
        tensor = tensors[param]
        key = (param, index)
        if (
            key in seen
            or len(index) != tensor.ndim
            or any(type(i) is not int or i < 0 or i >= size for i, size in zip(index, tensor.shape))
            or type(value) not in (float, int)
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid scalar replacement: {entry!r}")
        tensor[index] = value
        if not bool(torch.isfinite(tensor[index])):
            raise ValueError("Scalar edit is outside float32 range.")
        seen.add(key)


def score(model, altered, x, y, support, subsets, correct=None):
    if correct is None:
        correct = (logits(model, x) >= 0) == y.bool()
    result = {
        name: {"correct": int(correct[indices].sum()), "total": len(indices)}
        for name, indices in subsets.items()
    }
    result["repair_examples"] = {"correct": int(correct[support].sum()), "total": len(support)}
    result["changed_parameters"] = sum(
        int((after != before).sum())
        for after, before in zip(model.parameters(), altered.parameters(), strict=True)
    )
    return result


def replay(write_report):
    start = time.perf_counter()
    setup = read_json(RUN / "setup.json")
    x, y, splits = load_dataset()
    clean = model_from_weights(read_json(RUN / "clean_weights.json"))
    altered = model_from_weights(read_json(RUN / "altered_weights.json"))
    test = splits["test"]
    support = setup["support_ids_in_prompt_order"]
    clean_correct = (logits(clean, x) >= 0) == y.bool()
    altered_correct = (logits(altered, x) >= 0) == y.bool()
    subsets = {
        "recovery": test[clean_correct[test] & ~altered_correct[test]],
        "preservation": test[clean_correct[test] & altered_correct[test]],
        "all_test": test,
    }

    adamw = copy.deepcopy(altered)
    adam_seconds = fit(adamw, x[support], y[support], **setup["adamw_repair"])
    edited = copy.deepcopy(altered)
    edit_status = "valid"
    try:
        apply_patch(edited, read_json(RUN / "editor_patch.json"))
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        edit_status = f"invalid patch: {error}"

    models = {
        "altered_no_change": score(altered, altered, x, y, support, subsets, altered_correct),
        "adamw": score(adamw, altered, x, y, support, subsets),
        "clean_reference": score(clean, altered, x, y, support, subsets, clean_correct),
    }
    if edit_status == "valid":
        models["one_shot_editor"] = score(edited, altered, x, y, support, subsets)
    results = {
        "clean_model_test_errors": int((~clean_correct[test]).sum()),
        "editor_status": edit_status,
        "adamw_training_seconds": round(adam_seconds, 4),
        "replay_seconds": round(time.perf_counter() - start, 4),
        "results": models,
    }
    if write_report:
        write_json(RUN / "results.json", results)
        scoring_models = {"clean": clean, "altered": altered, "adamw": adamw}
        if edit_status == "valid":
            scoring_models["one_shot_editor"] = edited
        test_predictions = {
            name: (logits(model, x[test]) >= 0).int().tolist()
            for name, model in scoring_models.items()
        }
        with (RUN / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "label", *scoring_models))
            for i, index in enumerate(test.tolist()):
                writer.writerow(
                    (index, int(y[index]), *(values[i] for values in test_predictions.values()))
                )
    if (RUN / "results.json").exists() and not write_report:
        reference = read_json(RUN / "results.json")
        if results["results"] != reference["results"] or edit_status != reference["editor_status"]:
            raise ValueError("Replay differed from the archived results.")
        print("Replay matches the archived counts and patch status.", file=sys.stderr)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("prepare", help="Regenerate the dataset, train, and prepare the prompt.")
    score_parser = subcommands.add_parser("replay", help="Score the saved editor patch and AdamW.")
    score_parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "prepare":
        prepare()
    else:
        replay(args.write_results)
