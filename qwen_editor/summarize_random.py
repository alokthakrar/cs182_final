"""Summarise the baselines when their labeled examples are drawn at random.

The prompt's five examples are not a random sample: the generator picks up to three inputs the
fault broke, and the k-example baselines show a broken one first. `baselines.py --support random`
draws k examples uniformly from the support pool instead. This script reads those runs and sets
them next to the stored runs that use the prompt's examples.

Make the runs first (original faults; about 25 minutes on a laptop CPU):

    for k in 1 2 3 5 10 20; do
      python qwen_editor/baselines.py sweep --k $k --support random --out runs_review/random/old-k$k-sweep.json
      for seed in 0 1 2; do
        python qwen_editor/baselines.py test --k $k --support random --support-seed $seed \
          --sweep runs_review/random/old-k$k-sweep.json --out runs_review/random/old-k$k-s$seed
      done
    done

    python qwen_editor/summarize_random.py --runs runs_review/random --out qwen_editor/results/random-examples-2026-12-07
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines as B  # noqa: E402

STORED = HERE / "results" / "hard-2026-12-06" / "scores" / "baselines-old-faults-k0-5.jsonl"
STORED_KS = (0, 1, 2, 3, 5)
METHODS = [("No edit", "no_edit"), ("AdamW, tuned", "adamw-full"), ("AdamW, tuned, 6 weights (old method)", "adamw-full-top6"),
           ("Search: reset or swap", "search"), ("Greedy search, told the fault type", "greedy-family"),
           ("Outlier reset (uses no examples)", "outlier")]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pooled(rows, key):
    return 100 * B.pooled_accuracy([r["models"][key] for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--name", default="old", help="prefix of the run folders")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    stored = read_jsonl(STORED)
    size = len(stored) // len(STORED_KS)
    chosen = {k: stored[i * size:(i + 1) * size] for i, k in enumerate(STORED_KS)}
    summary = {"cases": size, "seeds": args.seeds, "random": {}, "prompt_examples": {}, "examples": {}, "adamw_setting": {}}
    for k in args.ks:
        runs = [read_jsonl(args.runs / f"{args.name}-k{k}-s{s}" / "scores.jsonl") for s in args.seeds]
        summary["random"][k] = {key: [pooled(rows, key) for rows in runs] for _, key in METHODS}
        if k in chosen:
            summary["prompt_examples"][k] = {key: pooled(chosen[k], key) for _, key in METHODS}
        drawn, broken, any_broken = [], [], []
        for rows in runs:
            for r in rows:
                n = min(k, len(B.tasks.pools(r["n"])["support"]))   # small pools hold fewer than k inputs
                drawn.append(n)
                broken.append(n - r["models"]["no_edit"]["support_correct"])
                any_broken.append(broken[-1] > 0)
        summary["examples"][k] = {"mean_drawn": float(np.mean(drawn)), "mean_broken": float(np.mean(broken)),
                                  "share_with_a_broken_example": float(np.mean(any_broken))}
        setting = json.loads((args.runs / f"{args.name}-k{k}-sweep.json").read_text())["chosen"]["full"]
        summary["adamw_setting"][k] = {"lr": setting["lr"], "steps": setting["step"],
                                       "val_accuracy": 100 * setting["val_accuracy"]}

    lines = [f"Pooled test accuracy on {size} test cases. Random: mean of {len(args.seeds)} seeds (lowest to highest). "
             "Prompt: the stored run on the prompt's examples, a broken one first.", "",
             "| Method | " + " | ".join(f"{k} random" + (f" / {k} prompt" if k in chosen else "") for k in args.ks) + " |",
             "| --- | " + " | ".join("---:" for _ in args.ks) + " |"]
    for label, key in METHODS:
        cells = []
        for k in args.ks:
            values = summary["random"][k][key]
            cell = f"{np.mean(values):.1f} ({min(values):.1f} to {max(values):.1f})"
            if k in chosen:
                cell += f" / {summary['prompt_examples'][k][key]:.1f}"
            cells.append(cell)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "| Random examples asked for | Drawn on average | Broken inputs among them | Cases with at least one broken input "
              "| AdamW setting chosen on validation |", "| ---: | ---: | ---: | ---: | --- |"]
    for k in args.ks:
        e, a = summary["examples"][k], summary["adamw_setting"][k]
        lines.append(f"| {k} | {e['mean_drawn']:.1f} | {e['mean_broken']:.2f} | {100 * e['share_with_a_broken_example']:.1f}% "
                     f"| learning rate {a['lr']}, {a['steps']} steps |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.out / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
