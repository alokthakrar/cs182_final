"""Non-LLM baselines on the multi-task repair cases, scored the way multitask/score.py scores editors.

AdamW variants (settings chosen on the validation cases, never on test):
  full        AdamW on every weight, a fixed number of steps
  last        AdamW on the output layer only (W2 and b2)
  full-top6   full, then every change except the 6 largest is undone (a 6-weight patch)
  last-top6   last, then the same projection
  *-fit       the same optimizer, stopped at the first step where all five examples are right

Heuristic editors (they see only what the editor's prompt shows):
  outlier        reset the output weight farthest from the median (robust z-score) to the median
  search         try every single output weight reset to the median and every swap of two output
                 weights; keep the edit that classifies the most of the five examples correctly,
                 preferring fewer changed weights and then the smallest change; no edit is a candidate
  greedy-union   add one typed edit at a time (output weight reset, negation or swap; first-layer
                 negation or within-unit swap), whichever most improves fit to the five examples,
                 up to six edited weights
  greedy-family  the same, told the fault family and limited to its edit type
  oracle         the patch that writes back the clean values, when the case stores one

--root points at another case folder, such as multitask_hard from hard_faults.py.

    python qwen_editor/baselines.py sweep --out runs_review/adamw_sweep.json
    python qwen_editor/baselines.py test --sweep runs_review/adamw_sweep.json --out runs_review/baselines
"""
import argparse
import copy
import itertools
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent / "weight-space-distillation" / "multitask"
sys.path.insert(0, str(ROOT))
import tasks  # noqa: E402

LRS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
STEPS = (1, 2, 5, 10, 20, 50, 100, 200)
WEIGHT_DECAY = 0.01
MAX_EDITS = 6
_CACHE = {}


def read(path):
    return json.loads(Path(path).read_text())


def load_case(rec):
    """Everything needed to score one case; the editor-visible parts come from the prompt."""
    key = (rec["rule"], rec["n"])
    if key not in _CACHE:
        x = tasks.inputs(rec["n"])
        _CACHE[key] = (x, tasks.labels(rec["rule"], x), tasks.pools(rec["n"]))
    x, y, pool = _CACHE[key]
    root = Path(rec.get("_root", ROOT))
    prompt = read(root / "prompts" / f"{rec['id']}.json")
    private = read(root / "private" / f"{rec['id']}.json")
    support = private["support_ids"]
    ex_x = torch.tensor([e["x"] for e in prompt["labeled_examples"]], dtype=torch.float32)
    ex_y = torch.tensor([bool(e["y"]) for e in prompt["labeled_examples"]])
    assert torch.equal(ex_x, x[support]) and torch.equal(ex_y, y[support]), rec["id"]
    k = rec.get("_k")
    if rec.get("_support") == "random":
        # k examples drawn uniformly from the support pool, whether or not the fault broke them.
        # The prompt's five were picked to include up to three broken inputs, which a user who
        # does not already know where the model fails could not do.
        ids = random_support(pool["support"], rec["id"], rec.get("_support_seed", 0), 5 if k is None else k)
        ex_x, ex_y = x[ids], y[ids]
    elif k is not None:
        keep = k_subset(support, tasks.correct(tasks.model_from_weights(prompt["checkpoint"]), x, y), k)
        ex_x, ex_y = ex_x[keep], ex_y[keep]
    clean = tasks.model_from_weights(private["clean_weights"])
    altered = tasks.model_from_weights(prompt["checkpoint"])
    return {"rec": rec, "x": x, "y": y, "pool": pool, "ex_x": ex_x, "ex_y": ex_y,
            "weights": prompt["checkpoint"], "altered": altered, "clean": clean, "private": private,
            "cc": tasks.correct(clean, x, y), "ac": tasks.correct(altered, x, y)}


def k_subset(support, altered_right, k):
    """Positions of the first k support examples, starting with the first broken one."""
    order = list(range(len(support)))
    broken = [i for i in order if not altered_right[support[i]]]
    if broken and k > 0:
        order.remove(broken[0])
        order.insert(0, broken[0])
    return order[:k]


def random_support(pool, case_id, seed, k):
    """k distinct inputs from the support pool (all of it when the pool is smaller), fixed by case and seed."""
    order = list(pool)
    random.Random(f"{case_id}/{seed}").shuffle(order)
    return order[:k]


def score(case, model):
    """Same counts as multitask/score.py: recovery, preservation and accuracy per pool."""
    x, y, pool, cc, ac = case["x"], case["y"], case["pool"], case["cc"], case["ac"]
    mc = tasks.correct(model, x, y)
    out = {}
    for name in ("qualification", "test"):
        ids = torch.tensor(pool[name])
        subsets = {"recovery": ids[cc[ids] & ~ac[ids]], "preservation": ids[cc[ids] & ac[ids]], "accuracy": ids}
        out[name] = {k: {"correct": int(mc[ix].sum()), "total": len(ix)} for k, ix in subsets.items()}
    out["support_correct"] = int(tasks.correct(model, case["ex_x"], case["ex_y"]).sum()) if len(case["ex_y"]) else 0
    out["changed_parameters"] = sum(int((a != b).sum()) for a, b in zip(model.parameters(), case["altered"].parameters()))
    flat = lambda m: torch.cat([p.detach().flatten() for p in m.parameters()])  # noqa: E731
    clean, altered, edited = flat(case["clean"]), flat(case["altered"]), flat(model)
    out["dist_ratio"] = float((edited - clean).norm() / (altered - clean).norm())
    out["exact_repair"] = bool((edited - clean).abs().max() < 1e-4)
    return out


def qualified(result):
    r, p = result["qualification"]["recovery"], result["qualification"]["preservation"]
    return bool(r["total"] and p["total"] and 2 * r["correct"] >= r["total"] and 100 * p["correct"] >= 95 * p["total"])


def project_top(model, base, k):
    """Undo every change from `base` except the k largest in magnitude."""
    model = copy.deepcopy(model)
    deltas = torch.cat([(p - q).detach().flatten() for p, q in zip(model.parameters(), base.parameters())])
    if (deltas != 0).sum() <= k:
        return model
    keep = torch.zeros_like(deltas, dtype=torch.bool)
    keep[deltas.abs().topk(k).indices] = True
    start = 0
    with torch.no_grad():
        for p, q in zip(model.parameters(), base.parameters()):
            n = p.numel()
            mask = keep[start:start + n].view_as(p)
            p.copy_(torch.where(mask, p, q))
            start += n
    return model


def adamw_runs(case, lr, layer, steps_to_keep, max_steps):
    """Yield (step, model) at the requested step counts, plus the first step that fits all examples."""
    model = copy.deepcopy(case["altered"])
    if len(case["ex_y"]) == 0:
        for step in sorted(steps_to_keep):
            yield step, copy.deepcopy(model)
        yield "fit", copy.deepcopy(model)
        return
    params = list(model.parameters()) if layer == "full" else list(model[-1].parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
    fit_step = None
    if int(tasks.correct(model, case["ex_x"], case["ex_y"]).sum()) == len(case["ex_y"]):
        fit_step = 0
        yield "fit", copy.deepcopy(model)
    for step in range(1, max_steps + 1):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(model(case["ex_x"]).flatten(), case["ex_y"].float()).backward()
        opt.step()
        if step in steps_to_keep:
            yield step, copy.deepcopy(model)
        if fit_step is None and int(tasks.correct(model, case["ex_x"], case["ex_y"]).sum()) == len(case["ex_y"]):
            fit_step = step
            yield "fit", copy.deepcopy(model)
    if fit_step is None:
        yield "fit", copy.deepcopy(model)


def adamw_variants(case, lr, steps_to_keep, max_steps):
    """{variant name: {step or 'fit': score}} for one case and one learning rate."""
    out = {}
    for layer in ("full", "last"):
        for step, model in adamw_runs(case, lr, layer, steps_to_keep, max_steps):
            out.setdefault(layer, {})[step] = score(case, model)
            out.setdefault(f"{layer}-top{MAX_EDITS}", {})[step] = score(case, project_top(model, case["altered"], MAX_EDITS))
    return out


def sweep_case(rec):
    torch.set_num_threads(1)
    case = load_case(rec)
    return rec["id"], {lr: adamw_variants(case, lr, set(STEPS), max(STEPS)) for lr in LRS}


def outlier_patch(weights):
    w2 = np.array(weights["W2"])
    med = np.median(w2)
    mad = np.median(np.abs(w2 - med)) * 1.4826 or 1e-12
    i = int(np.argmax(np.abs(w2 - med) / mad))
    return {"edits": [{"param": "W2", "index": [i], "value": round(float(med), 5)}],
            "rationale": "Reset the output weight farthest from the median to the median."}


def search_patch(weights, ex_x, ex_y):
    """Best single reset-to-median or swap of output weights by fit to the five examples."""
    w1, b1 = np.array(weights["W1"]), np.array(weights["b1"])
    w2, b2 = np.array(weights["W2"]), float(weights["b2"])
    h = np.maximum(ex_x.numpy() @ w1.T + b1, 0)          # (5, hidden)
    logit = h @ w2 + b2
    y = ex_y.numpy()
    med = float(np.median(w2))
    candidates = [((), 0, 0.0, logit)]
    for i in range(len(w2)):
        d = med - w2[i]
        if d != 0:
            candidates.append(((("W2", i, med),), 1, abs(d), logit + h[:, i] * d))
    for i, j in itertools.combinations(range(len(w2)), 2):
        d = w2[j] - w2[i]
        if d != 0:
            candidates.append(((("W2", i, w2[j]), ("W2", j, w2[i])), 2, 2 * abs(d), logit + (h[:, i] - h[:, j]) * d))
    best = max(candidates, key=lambda c: (int(((c[3] >= 0) == y).sum()), -c[1], -c[2]))
    return {"edits": [{"param": p, "index": [i], "value": round(float(v), 5)} for p, i, v in best[0]],
            "rationale": "Search over resets and swaps of output weights, scored on the five examples."}


def pooled_accuracy(results):
    c = sum(r["test"]["accuracy"]["correct"] for r in results)
    t = sum(r["test"]["accuracy"]["total"] for r in results)
    return c / t


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="AdamW grid on the validation cases")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--root", type=Path, default=ROOT, help="case folder with prompts/ and private/")
    s.add_argument("--k", type=int, help="use only k of the five examples (the first broken one first)")
    s.add_argument("--workers", type=int, default=8)
    t = sub.add_parser("test", help="chosen AdamW settings and heuristics on the test cases")
    t.add_argument("--sweep", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--split", default="test")
    t.add_argument("--root", type=Path, default=ROOT, help="case folder with prompts/ and private/")
    t.add_argument("--k", type=int, help="use only k of the five examples (the first broken one first)")
    t.add_argument("--workers", type=int, default=8)
    for p in (s, t):
        p.add_argument("--support", choices=("prompt", "random"), default="prompt",
                       help="prompt: the case's own examples; random: k inputs drawn uniformly from the support pool")
        p.add_argument("--support-seed", type=int, default=0, help="seed for --support random")
    args = parser.parse_args()
    manifest = [dict(r, _root=str(args.root), _k=args.k, _support=args.support, _support_seed=args.support_seed)
                for r in read(args.root / "private" / "manifest.json")]

    if args.cmd == "sweep":
        recs = [r for r in manifest if r["split"] == "val"]
        with Pool(args.workers) as pool:
            per_case = dict(pool.map(sweep_case, recs))
        grid = {}
        for variant in ("full", "last", f"full-top{MAX_EDITS}", f"last-top{MAX_EDITS}"):
            for lr in LRS:
                for step in list(STEPS) + ["fit"]:
                    results = [per_case[r["id"]][lr][variant][step] for r in recs]
                    grid[f"{variant}|{lr}|{step}"] = {
                        "variant": variant, "lr": lr, "step": step, "val_accuracy": pooled_accuracy(results),
                        "val_mean_case_accuracy": float(np.mean([
                            r["test"]["accuracy"]["correct"] / r["test"]["accuracy"]["total"] for r in results]))}
        chosen = {}
        for variant in ("full", "last", f"full-top{MAX_EDITS}", f"last-top{MAX_EDITS}"):
            for mode in ("steps", "fit"):
                cells = [g for g in grid.values() if g["variant"] == variant and (g["step"] == "fit") == (mode == "fit")]
                best = max(cells, key=lambda g: g["val_accuracy"])
                chosen[variant if mode == "steps" else f"{variant}-fit"] = best
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"cases": len(recs), "chosen": chosen, "grid": grid}, indent=1))
        print(f"{len(recs)} validation cases")
        for name, g in chosen.items():
            print(f"  {name:<14} lr={g['lr']:<7} steps={g['step']!s:<4} val acc={100 * g['val_accuracy']:.1f}%")
        return

    sweep = read(args.sweep)
    chosen = {}
    for name, g in sweep["chosen"].items():
        variant = name[:-4] if name.endswith("-fit") else name
        chosen[name] = {"variant": variant, "lr": g["lr"], "step": g["step"]}
    recs = [r for r in manifest if r["split"] == args.split]
    rows, all_patches = [], {}
    with Pool(args.workers) as pool:
        results = pool.map(test_case_chosen, [(rec, chosen) for rec in recs])
    for row, patches in results:
        rows.append(row)
        all_patches[row["id"]] = patches
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for name in ("outlier", "search", "greedy-union", "greedy-family"):
        folder = args.out / f"{name}-{args.split}"
        folder.mkdir(exist_ok=True)
        for case, patches in all_patches.items():
            (folder / f"{case}.json").write_text(json.dumps(patches[name]))
    print(f"{len(rows)} {args.split} cases -> {args.out}")


EDIT_TYPES = ("w2_reset", "w2_negate", "w2_swap", "w1_negate", "w1_swap")
FAMILY_TYPES = {"sign_w2": ("w2_negate",), "sign_w1": ("w1_negate",), "swap_w1": ("w1_swap",),
                "gaussian": ("w2_reset",), "blackout": ("w2_reset",), "swap": ("w2_swap",), "dense": EDIT_TYPES}


def _candidates(W1, b1, W2, b2, X, types, used):
    """(edits, logit change on the examples, size of the weight change) for every allowed typed edit."""
    pre = X @ W1.T + b1
    H = np.maximum(pre, 0)
    med = float(np.median(W2))
    hidden, n = W1.shape
    out = []
    if "w2_reset" in types:
        for i in range(hidden):
            if ("W2", i) not in used and W2[i] != med:
                out.append(([("W2", (i,), med)], H[:, i] * (med - W2[i]), abs(med - W2[i])))
    if "w2_negate" in types:
        for i in range(hidden):
            if ("W2", i) not in used and W2[i] != 0:
                out.append(([("W2", (i,), -W2[i])], H[:, i] * (-2 * W2[i]), 2 * abs(W2[i])))
    if "w2_swap" in types:
        for i, j in itertools.combinations(range(hidden), 2):
            if ("W2", i) not in used and ("W2", j) not in used and W2[i] != W2[j]:
                d = W2[j] - W2[i]
                out.append(([("W2", (i,), W2[j]), ("W2", (j,), W2[i])], (H[:, i] - H[:, j]) * d, 2 * abs(d)))
    if "w1_negate" in types:
        for i in range(hidden):
            for j in range(n):
                if ("W1", (i, j)) not in used and W1[i, j] != 0:
                    new = np.maximum(pre[:, i] - 2 * W1[i, j] * X[:, j], 0)
                    out.append(([("W1", (i, j), -W1[i, j])], W2[i] * (new - H[:, i]), 2 * abs(W1[i, j])))
    if "w1_swap" in types:
        for i in range(hidden):
            for a, b in itertools.combinations(range(n), 2):
                if ("W1", (i, a)) not in used and ("W1", (i, b)) not in used and W1[i, a] != W1[i, b]:
                    d = W1[i, b] - W1[i, a]
                    new = np.maximum(pre[:, i] + d * X[:, a] - d * X[:, b], 0)
                    out.append(([("W1", (i, a), W1[i, b]), ("W1", (i, b), W1[i, a])], W2[i] * (new - H[:, i]), 2 * abs(d)))
    return out


def greedy_patch(weights, ex_x, ex_y, types):
    """Add the typed edit that most improves fit to the five examples, up to six edited weights.

    Fit is (examples correct, then the summed shortfall of wrong examples' margins); ties go to
    the smallest weight change. It stops when all five are right or nothing improves.
    """
    W1, b1 = np.array(weights["W1"], dtype=float), np.array(weights["b1"], dtype=float)
    W2, b2 = np.array(weights["W2"], dtype=float), float(weights["b2"])
    X, y = ex_x.numpy().astype(float), ex_y.numpy()
    sign = np.where(y, 1.0, -1.0)
    edits, used = [], set()

    def fit(logit):
        m = sign * logit
        return int((m >= 0).sum()), float(np.minimum(m, 0).sum())

    logit = np.maximum(X @ W1.T + b1, 0) @ W2 + b2
    while True:
        current = fit(logit)
        if current[0] == len(y):
            break
        room = MAX_EDITS - len(edits)
        best = None
        for cand, delta, size in _candidates(W1, b1, W2, b2, X, types, used):
            if len(cand) > room:
                continue
            key = (*fit(logit + delta), -size)
            if best is None or key > best[0]:
                best = (key, cand)
        if best is None or best[0][:2] <= current:
            break
        for param, idx, value in best[1]:
            if param == "W1":
                W1[idx] = value
            else:
                W2[idx[0]] = value
            used.add((param, idx if param == "W1" else idx[0]))
            edits.append({"param": param, "index": list(idx), "value": round(float(value), 5)})
        logit = np.maximum(X @ W1.T + b1, 0) @ W2 + b2
    return {"edits": edits, "rationale": "Greedy search over typed edits, scored on the five examples."}


def test_case_chosen(args):
    rec, chosen = args
    torch.set_num_threads(1)
    case = load_case(rec)
    models = {"no_edit": score(case, case["altered"])}
    adamw = copy.deepcopy(case["altered"])
    if len(case["ex_y"]):
        tasks.fit(adamw, case["ex_x"], case["ex_y"], **tasks.REPAIR_ARGS)
    models["adamw"] = score(case, adamw)
    for name, cfg in chosen.items():
        steps = set() if cfg["step"] == "fit" else {int(cfg["step"])}
        runs = adamw_variants(case, cfg["lr"], steps, max(STEPS))
        key = "fit" if cfg["step"] == "fit" else int(cfg["step"])
        models[f"adamw-{name}"] = runs[cfg["variant"]][key]
    patches = {"outlier": outlier_patch(case["weights"]),
               "search": search_patch(case["weights"], case["ex_x"], case["ex_y"]),
               "greedy-union": greedy_patch(case["weights"], case["ex_x"], case["ex_y"], EDIT_TYPES),
               "greedy-family": greedy_patch(case["weights"], case["ex_x"], case["ex_y"], FAMILY_TYPES[rec["fault"]])}
    if case["private"].get("oracle_patch"):
        patches["oracle"] = case["private"]["oracle_patch"]
    for name, patch in patches.items():
        models[name] = score(case, tasks.model_from_weights(tasks.apply_patch(case["weights"], patch)))
    row = {k: rec[k] for k in ("id", "split", "rule", "n", "seed", "fault", "heldout_rule")}
    row["models"] = models
    row["qualified"] = {name: qualified(m) for name, m in models.items()}
    return row, patches


if __name__ == "__main__":
    main()
