"""Stronger 6-weight AdamW baselines on the multi-task repair cases.

baselines.py limits AdamW to six changed weights by optimising every weight and then undoing
all but the six largest changes. Its best setting sits at the corner of its grid (learning
rate 0.1, 200 steps), so that baseline is not shown to be at its best. This script widens the
grid, also tries no weight decay, and adds three ways to keep the six-weight limit during
optimisation instead of after it:

  posthoc   the baselines.py method on the wider grid
  iht       after every step, undo all but the six largest changes so far (iterative hard thresholding)
  refit     posthoc, then keep optimising only those six weights for the same number of steps
  gradsel   optimise only the six weights with the largest loss gradient at the start

Every variant sees the case's five labeled examples and nothing else. Settings are chosen on
the validation cases by pooled accuracy and run once on the test cases.

    python qwen_editor/sparse_adamw.py sweep --out runs_review/sparse/sweep.json
    python qwen_editor/sparse_adamw.py test --sweep runs_review/sparse/sweep.json --out runs_review/sparse/test.jsonl
    python qwen_editor/sparse_adamw.py report --scores runs_review/sparse/test.jsonl
"""
import argparse
import copy
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as B  # noqa: E402

LRS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
STEPS = (5, 10, 20, 50, 100, 200, 500, 1000)
WEIGHT_DECAYS = (B.WEIGHT_DECAY, 0.0)
VARIANTS = ("posthoc", "iht", "refit", "gradsel")
K = B.MAX_EDITS


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


@torch.no_grad()
def assign(model, vec):
    start = 0
    for p in model.parameters():
        p.copy_(vec[start:start + p.numel()].view_as(p))
        start += p.numel()


def keep_top(vec, base, k):
    """`vec` with every change from `base` undone except the k largest in magnitude."""
    delta = vec - base
    if int((delta != 0).sum()) <= k:
        return vec
    out = base.clone()
    idx = delta.abs().topk(k).indices
    out[idx] = vec[idx]
    return out


def keep_mask(vec, base, mask):
    out = base.clone()
    out[mask] = vec[mask]
    return out


def step(model, opt, case):
    opt.zero_grad()
    nn.functional.binary_cross_entropy_with_logits(model(case["ex_x"]).flatten(), case["ex_y"].float()).backward()
    opt.step()


def refit(case, model, base, lr, weight_decay, steps):
    """Keep optimising only the weights `model` has already changed."""
    model = copy.deepcopy(model)
    mask = flat(model) != base
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        step(model, opt, case)
        assign(model, keep_mask(flat(model), base, mask))
    return model


def run(case, lr, weight_decay, steps_to_keep, variants=VARIANTS):
    """{variant: {step: model}} for one case, learning rate and weight decay."""
    base = flat(case["altered"])
    out = {v: {} for v in variants}
    last = max(steps_to_keep)

    if "posthoc" in variants or "refit" in variants:
        model = copy.deepcopy(case["altered"])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for s in range(1, last + 1):
            step(model, opt, case)
            if s in steps_to_keep:
                snap = copy.deepcopy(model)
                assign(snap, keep_top(flat(snap), base, K))
                if "posthoc" in variants:
                    out["posthoc"][s] = snap
                if "refit" in variants:
                    out["refit"][s] = refit(case, snap, base, lr, weight_decay, s)

    if "iht" in variants:
        model = copy.deepcopy(case["altered"])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for s in range(1, last + 1):
            step(model, opt, case)
            assign(model, keep_top(flat(model), base, K))
            if s in steps_to_keep:
                out["iht"][s] = copy.deepcopy(model)

    if "gradsel" in variants:
        model = copy.deepcopy(case["altered"])
        nn.functional.binary_cross_entropy_with_logits(model(case["ex_x"]).flatten(), case["ex_y"].float()).backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        mask = torch.zeros_like(base, dtype=torch.bool)
        mask[grad.abs().topk(K).indices] = True
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for s in range(1, last + 1):
            step(model, opt, case)
            assign(model, keep_mask(flat(model), base, mask))
            if s in steps_to_keep:
                out["gradsel"][s] = copy.deepcopy(model)
    return out


def sweep_case(rec):
    torch.set_num_threads(1)
    case = B.load_case(rec)
    cells = {}
    for lr in LRS:
        for wd in WEIGHT_DECAYS:
            for variant, by_step in run(case, lr, wd, set(STEPS)).items():
                for s, model in by_step.items():
                    cells[f"{variant}|{lr}|{wd}|{s}"] = B.score(case, model)
    return rec["id"], cells


def test_case(job):
    rec, chosen = job
    torch.set_num_threads(1)
    case = B.load_case(rec)
    row = {k: rec[k] for k in ("id", "split", "rule", "n", "seed", "fault", "heldout_rule")}
    row["models"] = {"no_edit": B.score(case, case["altered"])}
    for variant, cfg in chosen.items():
        model = run(case, cfg["lr"], cfg["weight_decay"], {cfg["step"]}, (variant,))[variant][cfg["step"]]
        row["models"][f"sparse-{variant}"] = B.score(case, model)
    return row


def report(args):
    """Pooled test accuracy with cluster-bootstrap intervals, as in review_stats.py (original faults only)."""
    results = Path(__file__).resolve().parent / "results"

    def load(path):
        rows = (json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
        return {r["id"]: r for r in rows if r["split"] == "test"}

    sparse = load(args.scores)
    baselines = load(results / "review-2026-12-05" / "baselines-test.jsonl")
    qwen = results / "multitask-2026-11-24" / "scores"
    greedy, best4 = load(qwen / "sft-sonnet-test.jsonl"), load(qwen / "sft-sonnet-bo4-test.jsonl")
    methods = [("No edit", sparse, "no_edit"),
               ("AdamW, tuned, every weight", baselines, "adamw-full"),
               ("6 weights: baselines.py (old grid)", baselines, "adamw-full-top6")]
    methods += [(f"6 weights: {v}", sparse, f"sparse-{v}") for v in VARIANTS]
    methods += [("Search: reset or swap", baselines, "search"),
                ("Qwen, SFT on Sonnet patches", greedy, "sft-sonnet"),
                ("Qwen, SFT, best of 4", best4, "sft-sonnet-bo4")]
    ids = sorted(sparse)
    for label, rows, _ in methods:
        if set(rows) != set(ids):
            raise SystemExit(f"{label}: not the same test cases as {args.scores}")
    fields = [(m, f) for m in ("recovery", "preservation", "accuracy") for f in ("correct", "total")]
    counts = np.array([[[rows[i]["models"][key]["test"][m][f] for m, f in fields] for _, rows, key in methods]
                       for i in ids], dtype=float)
    changed = np.array([[rows[i]["models"][key]["changed_parameters"] for _, rows, key in methods] for i in ids])

    def pooled(c):
        sums = c.sum(0)
        return sums[:, [0, 2, 4]] / sums[:, [1, 3, 5]]

    networks = sorted({(sparse[i]["rule"], sparse[i]["n"], sparse[i]["seed"]) for i in ids})
    index = {net: k for k, net in enumerate(networks)}
    cluster = np.array([index[(sparse[i]["rule"], sparse[i]["n"], sparse[i]["seed"])] for i in ids])
    members = [np.flatnonzero(cluster == k) for k in range(len(networks))]
    rng = np.random.default_rng(args.seed)
    draws = np.array([pooled(counts[np.concatenate([members[k] for k in rng.integers(0, len(networks), len(networks))])])
                      for _ in range(args.draws)])
    point = pooled(counts)
    ref = len(methods) - 1   # Qwen, best of 4
    print(f"{len(ids)} test cases on {len(networks)} networks; 95% intervals from {args.draws:,} cluster-bootstrap draws\n")
    print(f"{'method':<36} {'changed':>7} {'recovered':>9} {'preserved':>9}  accuracy [95% interval]   "
          "Qwen best of 4 minus method")
    for j, (label, _, _) in enumerate(methods):
        lo, hi = np.percentile(draws[:, j, 2], [2.5, 97.5])
        line = (f"{label:<36} {changed[:, j].max():>7d} {100 * point[j, 0]:8.1f}% {100 * point[j, 1]:8.1f}%  "
                f"{100 * point[j, 2]:5.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
        if j != ref:
            dlo, dhi = np.percentile(draws[:, ref, 2] - draws[:, j, 2], [2.5, 97.5])
            line += f"        {100 * (point[ref, 2] - point[j, 2]):+5.1f} [{100 * dlo:+.1f}, {100 * dhi:+.1f}]"
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="grid on the validation cases")
    s.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("test", help="the chosen settings on the test cases")
    t.add_argument("--sweep", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    for p in (s, t):
        p.add_argument("--root", type=Path, default=B.ROOT, help="case folder with prompts/ and private/")
        p.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("report", help="test accuracy with intervals, next to the stored baselines and Qwen")
    r.add_argument("--scores", type=Path, required=True, help="the file written by test")
    r.add_argument("--draws", type=int, default=10000)
    r.add_argument("--seed", type=int, default=182)
    args = parser.parse_args()
    if args.cmd == "report":
        report(args)
        return
    manifest = [dict(r, _root=str(args.root)) for r in B.read(args.root / "private" / "manifest.json")]

    if args.cmd == "sweep":
        recs = [r for r in manifest if r["split"] == "val"]
        with Pool(args.workers) as pool:
            per_case = dict(pool.imap_unordered(sweep_case, recs, chunksize=1))
        grid = {}
        for variant in VARIANTS:
            for lr in LRS:
                for wd in WEIGHT_DECAYS:
                    for st in STEPS:
                        results = [per_case[r["id"]][f"{variant}|{lr}|{wd}|{st}"] for r in recs]
                        grid[f"{variant}|{lr}|{wd}|{st}"] = {
                            "variant": variant, "lr": lr, "weight_decay": wd, "step": st,
                            "val_accuracy": B.pooled_accuracy(results),
                            "max_changed": max(r["changed_parameters"] for r in results)}
        chosen = {v: max((g for g in grid.values() if g["variant"] == v), key=lambda g: g["val_accuracy"])
                  for v in VARIANTS}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"cases": len(recs), "lrs": LRS, "steps": STEPS, "weight_decays": WEIGHT_DECAYS,
                                        "chosen": chosen, "grid": grid}, indent=1))
        print(f"{len(recs)} validation cases")
        for v, g in chosen.items():
            edge = [name for name, value, axis in (("learning rate", g["lr"], LRS), ("steps", g["step"], STEPS))
                    if value in (axis[0], axis[-1])]
            print(f"  {v:<8} lr={g['lr']:<6} wd={g['weight_decay']:<5} steps={g['step']:<5} "
                  f"val acc={100 * g['val_accuracy']:.1f}%  most weights changed={g['max_changed']}"
                  + (f"  (at the edge of the grid in {' and '.join(edge)})" if edge else ""))
        return

    chosen = B.read(args.sweep)["chosen"]
    recs = [r for r in manifest if r["split"] == "test"]
    with Pool(args.workers) as pool:
        rows = pool.map(test_case, [(r, chosen) for r in recs], chunksize=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} test cases -> {args.out}")
    for name in ["no_edit"] + [f"sparse-{v}" for v in chosen]:
        results = [r["models"][name] for r in rows]
        print(f"  {name:<16} test acc={100 * B.pooled_accuracy(results):.1f}%  "
              f"most weights changed={max(r['changed_parameters'] for r in results)}")


if __name__ == "__main__":
    main()
