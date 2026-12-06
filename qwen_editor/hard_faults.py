"""Harder repair cases on the same clean networks as weight-space-distillation/multitask.

The original faults (a big Gaussian kick, zeroed units, swapped output weights) can be
fixed by a one-line outlier rule. These families keep every weight in its normal range,
so the fault cannot be spotted by size alone, and each one can still be undone exactly:

  sign_w2   flip the sign of one output weight
  sign_w1   flip the sign of one first-layer weight
  swap_w1   swap two input weights of one hidden unit (a crossed wire)
  dense     Gaussian noise on every weight: the control, which no 6-weight patch can undo

Faults are chosen as in multitask/generate.py: the candidate whose damage on the
calibration pool is closest to 20% (within 5% to 40%) that also breaks at least one
qualification and one test input. When no single change qualifies, as in generate.py,
the fault widens to groups of the single changes that move the logit most, up to six
edited weights. Networks keep their train/val/test split.

    python qwen_editor/hard_faults.py --out weight-space-distillation/multitask_hard
"""
import argparse
import copy
import hashlib
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent.parent / "weight-space-distillation" / "multitask"
sys.path.insert(0, str(SRC))
import tasks  # noqa: E402
from generate import TARGET_DAMAGE, choose_support  # noqa: E402

FAMILIES = ("sign_w2", "sign_w1", "swap_w1", "dense")


def write(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n")


def singles(family, w):
    """Every single change of one family. An edit is (param, index, new value)."""
    W1, W2 = w["W1"], w["W2"]
    hidden, n = W1.shape
    if family == "sign_w2":
        return [[("W2", (i,), -W2[i].item())] for i in range(hidden) if W2[i] != 0]
    if family == "sign_w1":
        return [[("W1", (i, j), -W1[i, j].item())] for i in range(hidden) for j in range(n) if W1[i, j] != 0]
    if family == "swap_w1":
        return [[("W1", (i, a), W1[i, b].item()), ("W1", (i, b), W1[i, a].item())]
                for i in range(hidden) for a, b in itertools.combinations(range(n), 2) if W1[i, a] != W1[i, b]]
    raise ValueError(family)


def dense(w, rng):
    for scale in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6):
        sets = []
        for _ in range(16):
            sets.append([(p, idx, (w[p][idx] + scale * rng.gauss(0, 1) * w[p].std()).item())
                         for p in ("W1", "b1", "W2") for idx in itertools.product(*map(range, w[p].shape))]
                        + [("b2", (), w["b2"].item() + scale * rng.gauss(0, 1) * w["W2"].std().item())])
        yield sets


def widen(single_sets, shift, top=12):
    """Groups of 2 up to 6 edited weights drawn from the single changes that move the logit most."""
    best = shift.argsort(descending=True)[:top].tolist()
    per = len(single_sets[0])
    for k in range(2, tasks.MAX_EDITS // per + 1):
        combos = []
        for group in itertools.combinations(best, k):
            edits = [e for g in group for e in single_sets[g]]
            coords = [(p, i) for p, i, _ in edits]
            if len(set(coords)) == len(coords) and len(edits) <= tasks.MAX_EDITS:
                combos.append(edits)
        yield combos


def as_tensors(weights):
    return {"W1": torch.tensor(weights["W1"]), "b1": torch.tensor(weights["b1"]),
            "W2": torch.tensor(weights["W2"]), "b2": torch.tensor(float(weights["b2"]))}


def apply(weights, edits):
    out = copy.deepcopy(weights)
    for param, idx, value in edits:
        v = round(float(value), 5)
        if param == "W1":
            out["W1"][idx[0]][idx[1]] = v
        elif param == "b2":
            out["b2"] = v
        else:
            out[param][idx[0]] = v
    return out


@torch.no_grad()
def damage_rates(w, edit_sets, x_cal, y_cal, right_cal):
    """Calibration damage of every candidate, and its mean absolute logit change, in one batched pass."""
    rates, shifts = [], []
    base = (torch.relu(x_cal @ w["W1"].T + w["b1"]) @ w["W2"] + w["b2"])
    for start in range(0, len(edit_sets), 512):
        chunk = edit_sets[start:start + 512]
        W1 = w["W1"].expand(len(chunk), *w["W1"].shape).clone()
        b1 = w["b1"].expand(len(chunk), *w["b1"].shape).clone()
        W2 = w["W2"].expand(len(chunk), *w["W2"].shape).clone()
        b2 = w["b2"].expand(len(chunk)).clone()
        for k, edits in enumerate(chunk):
            for param, idx, value in edits:
                if param == "W1":
                    W1[k, idx[0], idx[1]] = value
                elif param == "b1":
                    b1[k, idx[0]] = value
                elif param == "W2":
                    W2[k, idx[0]] = value
                else:
                    b2[k] = value
        h = torch.relu(torch.einsum("bhn,cn->bch", W1, x_cal) + b1[:, None, :])
        logits = torch.einsum("bch,bh->bc", h, W2) + b2[:, None]
        broken = ((logits >= 0) != y_cal[None]) & right_cal[None]
        rates.append(broken.sum(1).float() / right_cal.sum())
        shifts.append((logits - base[None]).abs().mean(1))
    return torch.cat(rates), torch.cat(shifts)


def plant(clean, x, y, pool, family, rng, min_damage, max_damage):
    w = as_tensors(clean)
    right = tasks.correct(tasks.model_from_weights(clean), x, y)
    cal = torch.tensor(pool["calibration"])

    def try_sets(edit_sets):
        rate, shift = damage_rates(w, edit_sets, x[cal], y[cal], right[cal])
        allowed = ((rate >= min_damage) & (rate <= max_damage)).nonzero().flatten()
        ranked = allowed[(rate[allowed] - TARGET_DAMAGE).abs().argsort(stable=True)]
        for c in ranked[:50].tolist():
            edits = edit_sets[c]
            altered = apply(clean, edits)
            damaged = right & ~tasks.correct(tasks.model_from_weights(altered), x, y)
            if not all(damaged[pool[name]].any() for name in ("qualification", "test")):
                continue
            support = choose_support(pool["support"], right, damaged, y, rng)
            if support is not None:
                return (altered, edits, support, float(rate[c])), shift
        return None, shift

    if family == "dense":
        for edit_sets in dense(w, rng):
            found, _ = try_sets(edit_sets)
            if found:
                return found
        return None
    single_sets = singles(family, w)
    found, shift = try_sets(single_sets)
    if found:
        return found
    for combos in widen(single_sets, shift):
        if combos:
            found, _ = try_sets(combos)
            if found:
                return found
    return None


def oracle_patch(clean, edits):
    """The patch that writes back the clean value of every changed weight, if it fits in six edits."""
    if len(edits) > tasks.MAX_EDITS:
        return None
    out = []
    for param, idx, _ in edits:
        value = clean[param][idx[0]][idx[1]] if param == "W1" else (clean["b2"] if param == "b2" else clean[param][idx[0]])
        out.append({"param": param, "index": list(idx), "value": value})
    return {"edits": out, "rationale": "Restore the original values of the altered weights."}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    parser.add_argument("--min-damage", type=float, default=0.05)
    parser.add_argument("--max-damage", type=float, default=0.40)
    parser.add_argument("--limit-networks", type=int, help="only the first N networks, for a quick look")
    args = parser.parse_args()
    torch.set_num_threads(4)

    manifest = json.loads((SRC / "private" / "manifest.json").read_text())
    networks = {}
    for rec in manifest:
        key = (rec["rule"], rec["n"], rec["seed"])
        networks.setdefault(key, rec)
    keys = sorted(networks)[: args.limit_networks]
    (args.out / "prompts").mkdir(parents=True, exist_ok=True)
    (args.out / "private").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], defaultdict(int)
    cache = {}
    for key in keys:
        rec = networks[key]
        clean = json.loads((SRC / "private" / f"{rec['id']}.json").read_text())["clean_weights"]
        rule, n, seed = key
        if (rule, n) not in cache:
            x = tasks.inputs(n)
            cache[(rule, n)] = (x, tasks.labels(rule, x), tasks.pools(n))
        x, y, pool = cache[(rule, n)]
        for family in args.families:
            case = hashlib.sha256(f"hard1/{rule}/{n}/{seed}/{family}".encode()).hexdigest()[:12]
            rng = random.Random(case)
            planted = plant(clean, x, y, pool, family, rng, args.min_damage, args.max_damage)
            if planted is None:
                skipped[family] += 1
                continue
            altered, edits, support, damage = planted
            row = dict(id=case, split=rec["split"], rule=rule, n=n, hidden=rec["hidden"], seed=seed,
                       fault=family, heldout_rule=rec["heldout_rule"])
            write(args.out / "private" / f"{case}.json", dict(
                **row, clean_weights=clean, support_ids=support, calibration_damage=round(damage, 4),
                fault_edits=[{"param": p, "index": list(i), "value": round(float(v), 5)} for p, i, v in edits],
                indices=[list(i) for _, i, _ in edits], oracle_patch=oracle_patch(clean, edits)))
            write(args.out / "prompts" / f"{case}.json", dict(
                instructions=tasks.INSTRUCTIONS, checkpoint=altered,
                labeled_examples=[dict(x=x[j].int().tolist(), y=int(y[j])) for j in support]))
            rows.append(row)
        print(f"{rule} n={n} seed={seed}: {len(rows)} cases so far", flush=True)
    write(args.out / "private" / "manifest.json", rows)
    counts = defaultdict(int)
    for r in rows:
        counts[(r["fault"], r["split"])] += 1
    print(f"{len(rows)} cases from {len(keys)} networks; skipped {dict(skipped)}")
    for family in args.families:
        print(f"  {family:<8} " + " ".join(f"{s}={counts[(family, s)]}" for s in ("train", "val", "test")))


if __name__ == "__main__":
    main()
