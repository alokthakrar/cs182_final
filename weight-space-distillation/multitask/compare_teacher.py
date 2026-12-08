"""Compare the Sonnet teacher with the baselines and Qwen on the 253 held-out test cases.

Reads the teacher's scores from outputs/scores.jsonl and the other methods' per-case
scores from qwen_editor/results/. Intervals use the same cluster bootstrap as
qwen_editor/review_stats.py: the 126 test networks are resampled with replacement and
all fault cases of a network stay together.

    python multitask/compare_teacher.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "qwen_editor" / "results"
BASELINES = RESULTS / "review-2026-12-05" / "baselines-test.jsonl"
QWEN = RESULTS / "multitask-2026-11-24" / "scores"
TEACHER = HERE / "outputs" / "scores.jsonl"

# (label, file, model key) in table order; the teacher is last
METHODS = [
    ("No edit", TEACHER, "no_edit"),
    ("AdamW, tuned", BASELINES, "adamw-full"),
    ("AdamW, tuned, 6 weights", BASELINES, "adamw-full-top6"),
    ("Outlier reset", BASELINES, "outlier"),
    ("Search: reset or swap", BASELINES, "search"),
    ("Qwen before training", QWEN / "base-test.jsonl", "base"),
    ("Qwen, SFT on Sonnet patches", QWEN / "sft-sonnet-test.jsonl", "sft-sonnet"),
    ("Qwen, SFT, best of 4", QWEN / "sft-sonnet-bo4-test.jsonl", "sft-sonnet-bo4"),
    ("Sonnet teacher", TEACHER, "teacher"),
]
METRICS = ("recovery", "preservation", "accuracy")


def read_test(path):
    rows = (json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
    return {r["id"]: r for r in rows if r["split"] == "test"}


def pooled(counts):
    """Pooled recovery, preservation and accuracy per method, from (cases, methods, 6) counts."""
    sums = counts.sum(0)
    return sums[:, [0, 2, 4]] / sums[:, [1, 3, 5]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=182)
    args = parser.parse_args()

    files = {path: read_test(path) for path in {m[1] for m in METHODS}}
    meta = files[TEACHER]
    ids = sorted(meta)
    for label, path, key in METHODS:
        if set(files[path]) != set(ids):
            raise SystemExit(f"{label}: {path} does not cover the same test cases")
        if any(key not in files[path][i]["models"] for i in ids):
            raise SystemExit(f"{label}: some test cases have no '{key}' score in {path}")
    counts = np.array([[[files[path][i]["models"][key]["test"][m][f] for m in METRICS for f in ("correct", "total")]
                        for _, path, key in METHODS] for i in ids], dtype=float)

    networks = sorted({(meta[i]["rule"], meta[i]["n"], meta[i]["seed"]) for i in ids})
    index = {net: k for k, net in enumerate(networks)}
    cluster = np.array([index[(meta[i]["rule"], meta[i]["n"], meta[i]["seed"])] for i in ids])
    members = [np.flatnonzero(cluster == k) for k in range(len(networks))]
    rng = np.random.default_rng(args.seed)
    draws = np.array([
        pooled(counts[np.concatenate([members[k] for k in rng.integers(0, len(networks), len(networks))])])
        for _ in range(args.draws)
    ])   # (draws, methods, 3)

    point = pooled(counts)
    teacher = len(METHODS) - 1
    case_acc = counts[:, :, 4] / counts[:, :, 5]
    print(f"{len(ids)} test cases on {len(networks)} networks; 95% intervals from {args.draws:,} cluster-bootstrap draws\n")
    print(f"{'method':<28} {'recovered':>9} {'preserved':>9}  accuracy [95% interval]   teacher minus method [95% interval]"
          "   cases better/worse")
    for j, (label, _, _) in enumerate(METHODS):
        lo, hi = np.percentile(draws[:, j, 2], [2.5, 97.5])
        line = (f"{label:<28} {100 * point[j, 0]:8.1f}% {100 * point[j, 1]:8.1f}%  "
                f"{100 * point[j, 2]:5.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
        if j != teacher:
            diff = draws[:, teacher, 2] - draws[:, j, 2]
            dlo, dhi = np.percentile(diff, [2.5, 97.5])
            better, worse = (case_acc[:, teacher] > case_acc[:, j]).sum(), (case_acc[:, teacher] < case_acc[:, j]).sum()
            line += (f"        {100 * (point[teacher, 2] - point[j, 2]):+5.1f} [{100 * dlo:+.1f}, {100 * dhi:+.1f}]"
                     f"            {better} / {worse}")
        print(line)

    groups = [(fault, lambda r, fault=fault: r["fault"] == fault) for fault in ("gaussian", "blackout", "swap")]
    groups += [("unseen rules", lambda r: r["heldout_rule"]), ("seen rules", lambda r: not r["heldout_rule"])]
    print(f"\n{'accuracy by group':<16} cases  " + "  ".join(f"{label[:14]:>14}" for label, _, _ in METHODS))
    for name, keep in groups:
        mask = np.array([keep(meta[i]) for i in ids])
        sums = counts[mask].sum(0)
        print(f"{name:<16} {mask.sum():5d}  " + "  ".join(f"{100 * s[4] / s[5]:13.1f}%" for s in sums))


if __name__ == "__main__":
    main()
