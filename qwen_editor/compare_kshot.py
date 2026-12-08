"""Compare editors and baselines on the k-example test prompts (k = 0 and k = 5).

Reads the per-case baseline scores from baselines.py (one folder per case set and k) and the
editor scores from score_kshot.py, keeps the test cases every method answered, and writes a
table per k with pooled accuracy by fault family, exact repairs, and 95% cluster-bootstrap
intervals (networks resampled with all their fault cases).

    python qwen_editor/compare_kshot.py --editors base=runs_hard/scored/base.jsonl sft=runs_hard/scored/sft.jsonl \
        --out qwen_editor/results/hard-2026-12-06
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = ("gaussian", "blackout", "swap")
HARD = ("sign_w2", "sign_w1", "swap_w1")
FAMILIES = OLD + HARD + ("dense",)
BASELINES = [("no edit", "no_edit"), ("AdamW, pilot settings", "adamw"), ("AdamW, tuned", "adamw-full"),
             ("AdamW, tuned, 6 weights", "adamw-full-top6"), ("Outlier reset", "outlier"),
             ("Search: reset or swap", "search"), ("Greedy search, all edit types", "greedy-union"),
             ("Greedy search, told the fault type", "greedy-family"), ("Oracle patch", "oracle")]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def counts(result):
    t = result["test"]
    return [t[m][f] for m in ("recovery", "preservation", "accuracy") for f in ("correct", "total")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, default=Path("runs_hard/data/index.jsonl"))
    parser.add_argument("--baselines", type=Path, default=Path("runs_review/k"))
    parser.add_argument("--editors", nargs="+", required=True, help="label=scores.jsonl from score_kshot.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = [r for r in read_jsonl(args.index) if r["split"] == "test"]
    editors = []
    for spec in args.editors:
        label, path = spec.split("=", 1)
        editors.append((label, {r["id"]: r for r in read_jsonl(path)}))
    lines, summary = [], {}
    for k in sorted({r["k"] for r in index}):
        rows = [r for r in index if r["k"] == k]
        base = {}
        for root in ("multitask", "multitask_hard"):
            for r in read_jsonl(args.baselines / f"{root}-k{k}" / "scores.jsonl"):
                base[(root, r["id"])] = r
        methods = []
        for label, key in BASELINES:
            methods.append((label, lambda r, key=key: base[(r["root"], r["case"])]["models"].get(key)
                            or (base[(r["root"], r["case"])]["models"]["no_edit"] if key == "oracle" and r["fault"] == "dense" else None)))
        for label, scored in editors:
            name = scored[next(iter(scored))]["models"].keys() - {"no_edit"}
            name = next(iter(name))
            methods.append((label, lambda r, scored=scored, name=name: scored[r["id"]]["models"][name] if r["id"] in scored else None))
        # oracle rows for the old cases are 100% by construction
        table = np.zeros((len(rows), len(methods), 6))
        exact = np.zeros((len(rows), len(methods)), dtype=bool)
        have = np.ones((len(rows), len(methods)), dtype=bool)
        for i, r in enumerate(rows):
            for j, (label, get) in enumerate(methods):
                res = get(r)
                if res is None and label == "Oracle patch" and r["root"] == "multitask":
                    res = base[(r["root"], r["case"])]["models"]["no_edit"]
                    c = counts(res)
                    table[i, j] = [c[1], c[1], c[3], c[3], c[5], c[5]]
                    exact[i, j] = True
                    continue
                if res is None:
                    have[i, j] = False
                    continue
                table[i, j] = counts(res)
                exact[i, j] = res.get("exact_repair", False)
        used = have.any(0)  # a method with no rows at this k (such as best-of-N at k = 0) is left out
        methods = [m for m, u in zip(methods, used) if u]
        table, exact, have = table[:, used], exact[:, used], have[:, used]
        keep = have.all(1)
        rows, table, exact = [r for r, k_ in zip(rows, keep) if k_], table[keep], exact[keep]
        nets = sorted({(r["rule"], r["n"], r["seed"]) for r in rows})
        cluster = np.array([nets.index((r["rule"], r["n"], r["seed"])) for r in rows])
        sparse = np.array([r["fault"] != "dense" for r in rows])

        def pooled(mask, j, m=4):
            sub = table[mask, j]
            return sub[:, m].sum() / sub[:, m + 1].sum()

        rng = np.random.default_rng(182)
        members = [np.flatnonzero(cluster == c) for c in range(len(nets))]
        boot = np.zeros((args.draws, len(methods)))
        for d in range(args.draws):
            idx = np.concatenate([members[c] for c in rng.integers(0, len(nets), len(nets))])
            sub = table[idx][sparse[idx]]
            boot[d] = sub[:, :, 4].sum(0) / sub[:, :, 5].sum(0)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        summary[k] = {}
        lines += [f"## k = {k} labeled examples ({len(rows)} test cases on {len(nets)} networks; sparse faults = all but dense)", "",
                  "| Method | Sparse faults [95% CI] | " + " | ".join(FAMILIES) + " | Exact repairs |",
                  "| --- | ---: | " + " | ".join("---:" for _ in FAMILIES) + " | ---: |"]
        for j, (label, _) in enumerate(methods):
            fam = [100 * pooled(np.array([r["fault"] == f for r in rows]), j)
                   if any(r["fault"] == f for r in rows) and not (label == "Oracle patch" and f == "dense") else float("nan")
                   for f in FAMILIES]
            acc = 100 * pooled(sparse, j)
            summary[k][label] = {"sparse": acc, "lo": 100 * lo[j], "hi": 100 * hi[j],
                                 "families": dict(zip(FAMILIES, fam)), "exact": int(exact[sparse, j].sum()),
                                 "recovery": 100 * pooled(sparse, j, 0), "preservation": 100 * pooled(sparse, j, 2)}
            lines.append(f"| {label} | {acc:.1f} [{100 * lo[j]:.1f}, {100 * hi[j]:.1f}] | "
                         + " | ".join(f"{v:.1f}" for v in fam) + f" | {int(exact[sparse, j].sum())} / {int(sparse.sum())} |")
        lines.append("")
    (args.out / "kshot_table.md").write_text("\n".join(lines) + "\n")
    (args.out / "kshot_summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
