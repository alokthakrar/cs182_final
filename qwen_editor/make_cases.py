"""Make stand-in repair cases until Alok's shared case generator lands.

Each case is one clean 12-96-1 MLP from the Task 1 pilot task with one planted
fault of at most two scalars (an output-weight swap, two flipped or zeroed
output weights, a shifted hidden bias, or two flipped first-layer weights in one unit), a pilot-style editor prompt with five labeled
examples, held-out test inputs, and the oracle patch that undoes the fault.
Training and held-out cases come from different network seeds, so held-out
cases are unseen networks. --heldout-fault keeps one fault type out of training.

    python qwen_editor/make_cases.py --out cases --train-nets 40 --heldout-nets 10
"""

import argparse
import copy
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import model_from_weights, new_model, predict, serialize_weights, write_jsonl  # noqa: E402

SPLIT_SEED = 18220261120
CLEAN_ARGS = {"steps": 700, "lr": 0.02, "weight_decay": 0.01}
FAULT_TYPES = ("swap_w2", "flip_w2_pair", "zero_w2_pair", "shift_b1", "flip_w1_pair")
NUMBER_WORDS = dict(enumerate("zero one two three four five six seven eight nine ten".split()))


def dataset():
    bits = torch.tensor(list(itertools.product((0, 1), repeat=12)), dtype=torch.float32)
    y = ((bits[:, :6].sum(1) >= 3) != (bits[:, 6:].sum(1) >= 3)).int()
    order = list(range(4096))
    random.Random(SPLIT_SEED).shuffle(order)
    splits = {
        "train": order[:2048], "calibration": order[2048:2560],
        "repair_pool": order[2560:3072], "test": order[3072:],
    }
    return bits, y, {k: torch.tensor(v) for k, v in splits.items()}


def train_clean(seed, hidden, x, y):
    torch.manual_seed(seed)
    model = new_model((12, hidden, 1))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CLEAN_ARGS["lr"], weight_decay=CLEAN_ARGS["weight_decay"]
    )
    for _ in range(CLEAN_ARGS["steps"]):
        optimizer.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y.float()).backward()
        optimizer.step()
    return serialize_weights(model)


@torch.no_grad()
def fault_candidates(weights, kind, x, y):
    """Return (damage, changes) for every fault of one kind, scored on x.

    damage is the share of inputs the clean model gets right that the fault
    breaks; changes is a list of (param, index, new value). Faults change at
    most two scalars, so the oracle patch fits the edit limit.
    """
    model = model_from_weights(weights)
    pre = model[0](x)
    act = torch.relu(pre)
    w1, w2 = model[0].weight, model[-1].weight[0]
    base = model(x).flatten()
    right = (base >= 0).int() == y
    n = len(w2)

    if kind in ("swap_w2", "flip_w2_pair", "zero_w2_pair"):
        i, j = torch.combinations(torch.arange(n), 2).T
        if kind == "swap_w2":
            delta = (w2[j] - w2[i]) * (act[:, i] - act[:, j])
            new_i, new_j = w2[j], w2[i]
        else:
            factor = -1.0 if kind == "flip_w2_pair" else 0.0
            delta = (factor - 1) * (w2[i] * act[:, i] + w2[j] * act[:, j])
            new_i, new_j = w2[i] * factor, w2[j] * factor
        changes = [
            [("W2", [a], round(float(va), 5)), ("W2", [b], round(float(vb), 5))]
            for a, b, va, vb in zip(i.tolist(), j.tolist(), new_i, new_j)
        ]
    elif kind == "shift_b1":
        shifts = torch.tensor([-4.0, -2.0, 2.0, 4.0])
        unit = torch.arange(n).repeat_interleave(len(shifts))
        shift = shifts.repeat(n)
        delta = w2[unit] * (torch.relu(pre[:, unit] + shift) - act[:, unit])
        changes = [[("b1", [u], round(weights["b1"][u] + float(d), 5))] for u, d in zip(unit.tolist(), shift)]
    elif kind == "flip_w1_pair":
        a, b = torch.combinations(torch.arange(w1.shape[1]), 2).T
        unit = torch.arange(n).repeat_interleave(len(a))
        a, b = a.repeat(n), b.repeat(n)
        new_pre = pre[:, unit] - 2 * w1[unit, a] * x[:, a] - 2 * w1[unit, b] * x[:, b]
        delta = w2[unit] * (torch.relu(new_pre) - act[:, unit])
        changes = [
            [("W1", [u, c], round(-weights["W1"][u][c], 5)), ("W1", [u, d], round(-weights["W1"][u][d], 5))]
            for u, c, d in zip(unit.tolist(), a.tolist(), b.tolist())
        ]
    else:
        raise ValueError(kind)
    broken = (((base[:, None] + delta) >= 0).int() != y[:, None]) & right[:, None]
    damage = (broken.float().sum(0) / right.sum()).tolist()
    return list(zip(damage, changes))


def apply_changes(weights, changes):
    altered = copy.deepcopy(weights)
    for param, index, value in changes:
        if len(index) == 1:
            altered[param][index[0]] = value
        else:
            altered[param][index[0]][index[1]] = value
    return altered


def oracle_patch(clean, changes):
    edits = []
    for param, index, _ in changes:
        value = clean[param][index[0]] if len(index) == 1 else clean[param][index[0]][index[1]]
        edits.append({"param": param, "index": index, "value": value})
    return {"edits": edits}


def select_examples(pool, clean_right, altered_right, y, k, rng):
    order = pool.tolist()
    rng.shuffle(order)
    damaged = [i for i in order if clean_right[i] and not altered_right[i]]
    kept = [i for i in order if clean_right[i] and altered_right[i]]
    n_damaged = max(1, round(0.6 * k))
    if len(damaged) < n_damaged or len(kept) < k - n_damaged:
        return None
    examples = damaged[:n_damaged] + kept[: k - n_damaged]
    if k > 1 and len({int(y[i]) for i in examples}) == 1:
        for candidates, position in ((kept, k - 1), (damaged, n_damaged - 1)):
            other = next((i for i in candidates if y[i] != y[examples[0]] and i not in examples), None)
            if other is not None:
                examples[position] = other
                break
    rng.shuffle(examples)
    return examples


def make_prompt(weights, x, y, examples, max_edits):
    # Same wording as the pilot's editor prompt, so the pilot case can be rebuilt.
    count = NUMBER_WORDS.get(len(examples), str(len(examples)))
    return (
        "You are the frozen LLM editor in a blind experiment on a freshly trained "
        "Boolean classifier. The supplied checkpoint has been altered. Use only the "
        f"architecture, numeric weights, and {count} labeled examples in this file. "
        "You may reason about forward calculations internally. Propose a single "
        "patch that recovers correct predictions and preserves behavior elsewhere. "
        "The evaluator will apply your patch once with no feedback or retry.\n\n"
        "Architecture: h = ReLU(W1 x + b1), logit = dot(W2, h) + b2, "
        "class = 1 iff logit >= 0. Inputs are binary. W1 has one row per hidden unit. "
        "Each scalar edit is a replacement, with zero-based indices. For W1 use "
        "[row,column], for b1 and W2 use [index], and for the scalar b2 use []. "
        f"Propose at most {max_edits} scalar replacements. An empty list is allowed. "
        "Return one JSON object with keys edits and rationale, for example "
        '{"edits":[{"param":"W2","index":[0],"value":0.5}],"rationale":"brief explanation"}. '
        "Your final response should contain only the JSON object.\n\n"
        + json.dumps(
            {
                "checkpoint": weights,
                "labeled_examples": [{"x": x[i].int().tolist(), "y": int(y[i])} for i in examples],
            },
            separators=(",", ":"),
        )
        + "\n"
    )


def make_split(name, seeds, args, x, y, splits, fault_types):
    rng = random.Random(f"{args.seed}-{name}")
    cases = []
    cal, test = splits["calibration"], splits["test"]
    for seed in seeds:
        clean = train_clean(seed, args.hidden, x[splits["train"]], y[splits["train"]])
        clean_model = model_from_weights(clean)
        clean_right = predict(clean_model, x) == y
        if clean_right[cal].float().mean() < 0.98:
            print(f"skip net {seed}: calibration accuracy below 98%", file=sys.stderr)
            continue
        for kind in fault_types:
            in_band = [
                (d, c) for d, c in fault_candidates(clean, kind, x[cal], y[cal])
                if args.min_damage <= d <= args.max_damage
            ]
            used = set()
            for _ in range(args.faults_per_type):
                target = rng.uniform(args.min_damage, args.max_damage)
                ranked = sorted((abs(d - target), d, c) for d, c in in_band if tuple(map(str, c)) not in used)
                if not ranked:
                    continue
                _, cal_damage, changes = ranked[0]
                used.add(tuple(map(str, changes)))
                altered = apply_changes(clean, changes)
                altered_right = predict(model_from_weights(altered), x) == y
                examples = select_examples(
                    splits["repair_pool"], clean_right, altered_right, y, args.examples, rng
                )
                if examples is None:
                    continue
                cases.append({
                    "case_id": f"{name}-net{seed}-{kind}-{len(used)}",
                    "split": name,
                    "family": "xor_thresholds_12",
                    "network_seed": seed,
                    "architecture": [12, args.hidden, 1],
                    "fault": {
                        "type": kind,
                        "changes": [list(c) for c in changes],
                        "calibration_damage": round(cal_damage, 4),
                    },
                    "max_edits": args.max_edits,
                    "support_ids": examples,
                    "prompt": make_prompt(altered, x, y, examples, args.max_edits),
                    "altered_weights": altered,
                    "clean_weights": clean,
                    "oracle_patch": oracle_patch(clean, changes),
                    "eval": {"ids": test.tolist(), "x": x[test].int().tolist(), "y": y[test].tolist()},
                })
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("cases"))
    parser.add_argument("--train-nets", type=int, default=40)
    parser.add_argument("--heldout-nets", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--faults-per-type", type=int, default=2)
    parser.add_argument("--fault-types", nargs="+", default=list(FAULT_TYPES), choices=FAULT_TYPES)
    parser.add_argument("--heldout-fault", choices=FAULT_TYPES, help="fault type kept out of training")
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--max-edits", type=int, default=6)
    parser.add_argument("--min-damage", type=float, default=0.03)
    parser.add_argument("--max-damage", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=0, help="seed for fault and example sampling")
    args = parser.parse_args()
    torch.set_num_threads(1)

    start = time.perf_counter()
    x, y, splits = dataset()
    train_seeds = range(args.first_seed, args.first_seed + args.train_nets)
    heldout_seeds = range(args.first_seed + args.train_nets, args.first_seed + args.train_nets + args.heldout_nets)
    train_types = [t for t in args.fault_types if t != args.heldout_fault]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, seeds, types in (("train", train_seeds, train_types), ("heldout", heldout_seeds, args.fault_types)):
        cases = make_split(name, seeds, args, x, y, splits, types)
        write_jsonl(args.out / f"{name}.jsonl", cases)
        counts = {t: sum(c["fault"]["type"] == t for c in cases) for t in types}
        print(f"{name}: {len(cases)} cases {counts} -> {args.out / f'{name}.jsonl'}")
    print(f"done in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
