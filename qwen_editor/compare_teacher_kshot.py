"""Compare the Sonnet teacher with the stored baselines and Qwen on the k-example test prompts.

The teacher's scores come from score_kshot.py. Everything else is read from the per-case
scores stored in results/hard-2026-12-06/scores. A case counts for a given k when the teacher
was given it: the sparse-fault cases of every case folder that has at least one teacher patch
at that k. A case the teacher was given but did not answer counts as no edit. Intervals are
the cluster bootstrap used elsewhere (networks resampled with all their fault cases).

    python qwen_editor/compare_teacher_kshot.py --teacher 5=runs_hard/scored/teacher-k5.jsonl \
        0=runs_hard/scored/teacher-k0.jsonl

--sparse adds the 6-weight AdamW variants of sparse_adamw.py to the k = 5 table, one test file
per case folder. --reference picks the method the paired column compares against.
"""
import argparse
import json
from pathlib import Path

import numpy as np

STORED = Path(__file__).resolve().parent / "results" / "hard-2026-12-06" / "scores"
BASELINE_FILES = {"multitask": "baselines-old-faults-k0-5.jsonl", "multitask_hard": "baselines-hard-faults-k0-5.jsonl"}
BASELINE_KS = (0, 1, 2, 3, 5)   # the stored baseline files hold one block of test cases per k, in this order
FAMILIES = ("gaussian", "blackout", "swap", "sign_w2", "sign_w1", "swap_w1")
BASELINES = [("No edit", "no_edit"), ("AdamW, tuned", "adamw-full"), ("AdamW, tuned, 6 weights (old method)", "adamw-full-top6"),
             ("Outlier reset", "outlier"), ("Search: reset or swap", "search"),
             ("Greedy search, told the fault type", "greedy-family")]
QWEN = [("Qwen before training", "base.jsonl", "base"), ("Qwen after SFT", "sft.jsonl", "sft"),
        ("Qwen after SFT, best of 8", "sft-bo8.jsonl", "sft-bo8")]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def stored_baselines(k):
    out = {}
    for root, name in BASELINE_FILES.items():
        rows = read_jsonl(STORED / name)
        size = len(rows) // len(BASELINE_KS)
        blocks = [rows[i * size:(i + 1) * size] for i in range(len(BASELINE_KS))]
        if len(rows) % len(BASELINE_KS) or any([r["id"] for r in b] != [r["id"] for r in blocks[0]] for b in blocks):
            raise SystemExit(f"{name} is not one block of the same cases per k")
        for r in blocks[BASELINE_KS.index(k)]:
            out[(root, r["id"])] = r["models"]
    return out


def counts(result):
    t = result["test"]
    return [t[m][f] for m in ("recovery", "preservation", "accuracy") for f in ("correct", "total")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", nargs="+", required=True, help="k=scores.jsonl from score_kshot.py --name teacher")
    parser.add_argument("--sparse", nargs="*", default=[], help="k = 5 only: folder=test.jsonl from sparse_adamw.py")
    parser.add_argument("--reference", default="Sonnet teacher", help="method for the paired column")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=182)
    args = parser.parse_args()
    for spec in args.teacher:
        k, path = spec.split("=", 1)
        k = int(k)
        teacher = [r for r in read_jsonl(path) if r["k"] == k and r["split"] == "test" and r["fault"] in FAMILIES]
        given = {r["root"] for r in teacher if r["status"] != "missing"}
        rows = sorted((r for r in teacher if r["root"] in given), key=lambda r: r["id"])
        base = stored_baselines(k)
        methods = [(label, [base[(r["root"], r["case"])][key] for r in rows]) for label, key in BASELINES]
        for label, name, key in QWEN:
            scored = {r["id"]: r["models"][key] for r in read_jsonl(STORED / name) if r["k"] == k}
            if scored:
                methods.append((label, [scored[r["id"]] for r in rows]))
        if k == 5 and args.sparse:
            sparse = {}
            for item in args.sparse:
                root, sparse_path = item.split("=", 1)
                for r in read_jsonl(sparse_path):
                    sparse[(root, r["id"])] = r["models"]
            for variant, label in (("posthoc", "wider grid"), ("refit", "refit"), ("iht", "kept during optimisation"),
                                   ("gradsel", "gradient-selected")):
                methods.append((f"AdamW, 6 weights, {label}",
                                [sparse[(r["root"], r["case"])][f"sparse-{variant}"] for r in rows]))
        methods.append(("Sonnet teacher", [r["models"]["teacher"] for r in rows]))
        table = np.array([[counts(res[i]) for _, res in methods] for i in range(len(rows))], dtype=float)
        exact = np.array([[bool(res[i].get("exact_repair")) for _, res in methods] for i in range(len(rows))])

        networks = sorted({(r["rule"], r["n"], r["seed"]) for r in rows})
        index = {net: j for j, net in enumerate(networks)}
        cluster = np.array([index[(r["rule"], r["n"], r["seed"])] for r in rows])
        members = [np.flatnonzero(cluster == c) for c in range(len(networks))]
        rng = np.random.default_rng(args.seed)
        boot = np.zeros((args.draws, len(methods)))
        for d in range(args.draws):
            sub = table[np.concatenate([members[c] for c in rng.integers(0, len(networks), len(networks))])]
            boot[d] = sub[:, :, 4].sum(0) / sub[:, :, 5].sum(0)
        point = table[:, :, 4].sum(0) / table[:, :, 5].sum(0)
        case_acc = table[:, :, 4] / table[:, :, 5]
        last = [label for label, _ in methods].index(args.reference)
        families = [f for f in FAMILIES if any(r["fault"] == f for r in rows)]

        unanswered = sum(r["status"] == "missing" for r in rows)
        invalid = sum(r["status"].startswith("invalid") for r in rows)
        empty = sum(r.get("edits") == 0 for r in rows)
        print(f"## k = {k} labeled examples: {len(rows)} sparse-fault test cases on {len(networks)} networks "
              f"({', '.join(sorted(given))})")
        print(f"Teacher: {len(rows) - unanswered - invalid - empty} patches with edits, {empty} with no edits, "
              f"{unanswered} unanswered, {invalid} invalid. The last three kinds leave the network as it was.\n")
        print("| Method | Accuracy [95% interval] | " + " | ".join(families)
              + " | Recovered | Preserved | Exact repairs | " + args.reference
              + " minus method | Cases better / worse |")
        print("| --- | ---: | " + " | ".join("---:" for _ in families) + " | ---: | ---: | ---: | ---: | ---: |")
        for j, (label, _) in enumerate(methods):
            lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
            fam = []
            for f in families:
                mask = np.array([r["fault"] == f for r in rows])
                fam.append(f"{100 * table[mask, j, 4].sum() / table[mask, j, 5].sum():.1f}")
            sums = table[:, j].sum(0)
            line = (f"| {label} | {100 * point[j]:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] | " + " | ".join(fam)
                    + f" | {100 * sums[0] / sums[1]:.1f}% | {100 * sums[2] / sums[3]:.1f}% | {int(exact[:, j].sum())} |")
            if j != last:
                dlo, dhi = np.percentile(boot[:, last] - boot[:, j], [2.5, 97.5])
                line += (f" {100 * (point[last] - point[j]):+.1f} [{100 * dlo:+.1f}, {100 * dhi:+.1f}] | "
                         f"{int((case_acc[:, last] > case_acc[:, j]).sum())} / {int((case_acc[:, last] < case_acc[:, j]).sum())} |")
            else:
                line += " | |"
            print(line)
        print()


if __name__ == "__main__":
    main()
