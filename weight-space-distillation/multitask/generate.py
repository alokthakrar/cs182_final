"""Create blind repair cases across many Boolean tasks and input sizes.

Each task is one rule at one input size. For every task this trains several
clean classifiers (one per seed) and plants one gaussian, one blackout and one
swap fault on the output weights of each, as in ../generate.py.

Splits: every case of a rule in --heldout-rules goes to test. For the other
rules the last seed of each task is test, the one before is val, the rest train.

    python multitask/generate.py --seeds-per-task 5
"""
import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks  # noqa: E402

FAULTS = ("gaussian", "blackout", "swap")
TARGET_DAMAGE = 0.20


def write(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n")


def choose_support(pool, clean_right, damaged, y, rng):
    """Up to three damaged examples, the rest preserved, both labels if possible."""
    order = pool[:]
    rng.shuffle(order)
    broken = [i for i in order if damaged[i]]
    kept = [i for i in order if clean_right[i] and not damaged[i]]
    chosen = broken[:3]
    fill = kept[:5 - len(chosen)]
    if not chosen or len(chosen) + len(fill) < 5:
        return None
    if len({bool(y[i]) for i in chosen + fill}) == 1:
        other = next((i for i in kept if y[i] != y[chosen[0]]), None)
        if other is not None:
            fill[-1] = other
    examples = chosen + fill
    rng.shuffle(examples)
    return examples


@torch.no_grad()
def plant(clean, x, y, pool, fault, rng, min_damage, max_damage):
    """Pick the fault of one kind whose calibration damage is closest to the target.

    Returns (altered weights, indices, support ids, calibration damage) or None.
    A candidate is used only if it breaks at least one support, qualification
    and test input, so every case has something to show and something to score.
    """
    model = tasks.model_from_weights(clean)
    right = tasks.correct(model, x, y)
    cal = torch.tensor(pool["calibration"])
    act = torch.relu(model[0](x[cal]))
    z = model(x[cal]).flatten()
    w = model[-1].weight[0].clone()
    for idx, vals in stages(fault, w, act, rng):
        logits = z[:, None] + (act[:, idx] * (vals - w[idx])[None]).sum(-1)
        broken = ((logits >= 0) != y[cal, None]) & right[cal, None]
        rate = broken.sum(0) / right[cal].sum()
        allowed = ((rate >= min_damage) & (rate <= max_damage)).nonzero().flatten()
        ranked = allowed[(rate[allowed] - TARGET_DAMAGE).abs().argsort(stable=True)]
        for c in ranked[:50].tolist():
            altered = copy.deepcopy(clean)
            for i, v in zip(idx[c].tolist(), vals[c].tolist()):
                altered["W2"][i] = round(v, 5)
            damaged = right & ~tasks.correct(tasks.model_from_weights(altered), x, y)
            if not all(damaged[pool[name]].any() for name in ("qualification", "test")):
                continue
            support = choose_support(pool["support"], right, damaged, y, rng)
            if support is not None:
                return altered, idx[c].tolist(), support, float(rate[c])
    return None


def stages(fault, w, act, rng):
    """Yield (indices, new values) candidate sets, narrowest fault first.

    Wide networks on easy rules shrug off a single zeroed or swapped output
    weight, so blackout widens to two then three units and swap to two disjoint
    pairs. A wider stage is tried only when the narrower one has no usable
    fault. The widest fault changes four scalars, inside the six-edit limit.
    """
    hidden = len(w)
    if fault == "gaussian":
        idx = torch.arange(hidden).repeat_interleave(16)[:, None]
        noise = torch.tensor([rng.gauss(0, 8.0) for _ in range(len(idx))])
        yield idx, (w[idx[:, 0]] + noise)[:, None]
    elif fault == "blackout":
        impact = (act * w).abs().mean(0)
        for width, top in ((1, hidden), (2, 32), (3, 16)):
            units = impact.argsort(descending=True)[:top].sort().values
            idx = torch.combinations(units, width)
            yield idx, torch.zeros(idx.shape)
    else:
        pairs = torch.combinations(torch.arange(hidden), 2)
        swapped = w[pairs.flip(1)]
        yield pairs, swapped
        shift = (act[:, pairs] * (swapped - w[pairs])[None]).sum(-1).abs().mean(0)
        two = torch.combinations(shift.argsort(descending=True)[:48], 2)
        a, b = pairs[two[:, 0]], pairs[two[:, 1]]
        disjoint = (a[:, :, None] != b[:, None, :]).all(-1).all(-1)
        yield torch.cat([a, b], 1)[disjoint], torch.cat([swapped[two[:, 0]], swapped[two[:, 1]]], 1)[disjoint]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(tasks.SIZES), choices=tasks.SIZES)
    parser.add_argument("--rules", nargs="+", default=list(tasks.RULES), choices=list(tasks.RULES))
    parser.add_argument("--heldout-rules", nargs="*", default=["compare", "cnf"], choices=list(tasks.RULES))
    parser.add_argument("--seeds-per-task", type=int, default=5)
    parser.add_argument("--extra-train-seeds", type=int, default=0,
                        help="add this many more train seeds per task, keeping every existing case as it is")
    parser.add_argument("--first-seed", type=int, default=810000)
    parser.add_argument("--min-damage", type=float, default=0.05)
    parser.add_argument("--max-damage", type=float, default=0.40)
    parser.add_argument("--min-clean-accuracy", type=float, default=0.98)
    args = parser.parse_args()
    if args.seeds_per_task < 3:
        parser.error("need at least three seeds per task for train, val and test")

    public, private = args.out / "prompts", args.out / "private"
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    manifest, skipped_nets, skipped_faults = [], [], []
    seed_range = range(args.seeds_per_task)
    if args.extra_train_seeds:
        # Only new seeds are built. Existing files and split labels are left alone.
        manifest = json.loads((private / "manifest.json").read_text())
        last = max(r["seed"] % 100 for r in manifest)
        seed_range = range(max(last + 1, args.seeds_per_task), max(last + 1, args.seeds_per_task) + args.extra_train_seeds)
        if seed_range[-1] > 99:
            parser.error("at most 100 seeds per task")
    write(private / "pools.json", {str(n): tasks.pools(n) for n in args.sizes})
    for rule in args.rules:
        for n in args.sizes:
            x = tasks.inputs(n)
            y = tasks.labels(rule, x)
            pool, hidden = tasks.pools(n), tasks.hidden_size(n)
            # Seeds are fixed by the task's place in the full registry, so adding
            # sizes or rules later never changes an existing case.
            task_index = list(tasks.RULES).index(rule) * len(tasks.SIZES) + tasks.SIZES.index(n)
            for k in seed_range:
                seed = args.first_seed + 100 * task_index + k
                if args.extra_train_seeds:
                    if rule in args.heldout_rules:
                        break
                    split = "train"
                elif rule in args.heldout_rules or k == args.seeds_per_task - 1:
                    split = "test"
                else:
                    split = "val" if k == args.seeds_per_task - 2 else "train"
                torch.manual_seed(seed)
                rng = random.Random(seed)
                model = tasks.new_model(n, hidden)
                tasks.fit(model, x, y, **tasks.CLEAN_ARGS)
                clean = tasks.serialize_weights(model)
                accuracy = tasks.correct(tasks.model_from_weights(clean), x, y).float().mean().item()
                if accuracy < args.min_clean_accuracy:
                    skipped_nets.append((rule, n, seed, round(accuracy, 4)))
                    continue
                for fault in FAULTS:
                    planted = plant(clean, x, y, pool, fault, rng, args.min_damage, args.max_damage)
                    if planted is None:
                        skipped_faults.append((rule, n, seed, fault))
                        continue
                    altered, indices, support, damage = planted
                    case = hashlib.sha256(f"mt1/{rule}/{n}/{seed}/{fault}".encode()).hexdigest()[:12]
                    row = dict(id=case, split=split, rule=rule, n=n, hidden=hidden, seed=seed, fault=fault,
                               heldout_rule=rule in args.heldout_rules)
                    write(private / f"{case}.json", dict(
                        **row, clean_weights=clean, clean_accuracy=round(accuracy, 5), support_ids=support,
                        indices=indices, calibration_damage=round(damage, 4)))
                    write(public / f"{case}.json", dict(
                        instructions=tasks.INSTRUCTIONS, checkpoint=altered,
                        labeled_examples=[dict(x=x[j].int().tolist(), y=int(y[j])) for j in support]))
                    manifest.append(row)
            print(f"{rule} n={n} hidden={hidden} positives={y.float().mean():.2f} cases so far {len(manifest)}",
                  flush=True)
    write(private / "manifest.json", manifest)
    counts = {s: sum(r["split"] == s for r in manifest) for s in ("train", "val", "test")}
    print(f"{len(manifest)} cases {counts} in {time.perf_counter() - start:.0f} s")
    print(f"skipped {len(skipped_nets)} networks below {args.min_clean_accuracy:.0%} clean accuracy: {skipped_nets}")
    by_fault = {f: sum(s[3] == f for s in skipped_faults) for f in FAULTS}
    print(f"skipped {len(skipped_faults)} faults with no candidate in the damage band: {by_fault}")


if __name__ == "__main__":
    main()
