"""Accuracy against the number of labeled examples, for every method, by fault group.

Panels: the original output-weight faults (gaussian, blackout, swap), the hard sparse
faults (sign flips and crossed wires), and the dense-noise control. Baselines come from
baselines.py runs at k = 0, 1, 2, 3, 5; Qwen editors (k = 0 and 5 only) from score_kshot.py.

    python qwen_editor/plot_regimes.py --editors "Qwen, SFT=runs_hard/scored/sft.jsonl" --out results_dir
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUPS = {"Original faults (output weights)": ("gaussian", "blackout", "swap"),
          "Hard sparse faults (sign flips, crossed wires)": ("sign_w2", "sign_w1", "swap_w1"),
          "Dense noise (control)": ("dense",)}
LINES = [("AdamW, tuned", "adamw-full", "#ff7f0e", "-"), ("AdamW, tuned, 6 weights", "adamw-full-top6", "#ff7f0e", ":"),
         ("Outlier reset (no examples used)", "outlier", "#7f7f7f", "--"),
         ("Search: reset or swap", "search", "#2ca02c", "-"),
         ("Greedy search, told the fault type", "greedy-family", "#2ca02c", ":")]
KS = (0, 1, 2, 3, 5)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pooled(rows, key, faults):
    rows = [r for r in rows if r["fault"] in faults and key in r["models"]]
    c = sum(r["models"][key]["test"]["accuracy"]["correct"] for r in rows)
    t = sum(r["models"][key]["test"]["accuracy"]["total"] for r in rows)
    return 100 * c / t if t else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baselines", type=Path, default=Path("runs_review/k"))
    parser.add_argument("--editors", nargs="*", default=[], help="label=scores.jsonl from score_kshot.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {k: read_jsonl(args.baselines / f"multitask-k{k}" / "scores.jsonl")
            + read_jsonl(args.baselines / f"multitask_hard-k{k}" / "scores.jsonl") for k in KS}
    editors = []
    markers = ["s", "D", "^", "v"]
    for i, spec in enumerate(args.editors):
        label, path = spec.split("=", 1)
        scored = read_jsonl(path)
        name = next(iter(scored[0]["models"].keys() - {"no_edit"}))
        editors.append((label, scored, name, markers[i % len(markers)]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, (title, faults) in zip(axes, GROUPS.items()):
        ax.plot(KS, [pooled(rows[k], "no_edit", faults) for k in KS], color="black", lw=1, ls="-.", label="No edit")
        for label, key, color, style in LINES:
            ax.plot(KS, [pooled(rows[k], key, faults) for k in KS], color=color, ls=style, marker="o", ms=3, label=label)
        for label, scored, name, marker in editors:
            pts = [(k, pooled([r for r in scored if r["k"] == k], name, faults)) for k in (0, 5)]
            pts = [(k, v) for k, v in pts if v is not None]
            ax.plot([k for k, _ in pts], [v for _, v in pts], color="#1f77b4", marker=marker, ls="none", ms=7, label=label)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Labeled examples given to the method (k)")
        ax.set_xticks(KS)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy, pooled over cases (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"accuracy_vs_examples.{ext}", dpi=200)
    print("wrote", args.out / "accuracy_vs_examples.png")


if __name__ == "__main__":
    main()
