"""Rebuild the count table and descriptive figure from frozen case scores."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
METHODS = {"teacher": "Astra teacher", "adamw": "AdamW", "no_edit": "No edit"}
METRICS = ("recovery", "preservation", "accuracy")


def read_records(relative):
    return [json.loads(line) for line in (ROOT / relative).read_text().splitlines()]


def summarize(records, track, group):
    for model in METHODS:
        row = {"track": track, "group": group, "method": model, "cases": len(records),
               "seeds": len({r["seed"] for r in records})}
        for metric in METRICS:
            for field in ("correct", "total"):
                row[f"{metric}_{field}"] = sum(r["models"][model]["test"][metric][field] for r in records)
        yield row


def main():
    held = [r for r in read_records("outputs/scores.jsonl") if r["split"] == "test"]
    early = read_records("exploratory/outputs/scores.jsonl")
    assert len(held) == 9 and len(early) == 3
    rows = list(summarize(held, "main", "pooled"))
    for group in ("gaussian", "blackout", "swap"):
        rows.extend(summarize([r for r in held if r["fault"] == group], "main", group))
    rows.extend(summarize(early, "exploratory", "early_checkpoint"))
    with (OUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.2), sharex=True)
    palette = {"teacher": "#087D77", "adamw": "#A64C22", "no_edit": "#637383"}
    for col, (group, title) in enumerate([("pooled", "Injected faults · 9 cases"),
                                          ("early_checkpoint", "Early checkpoints · 3 cases")]):
        results = [r for r in rows if r["group"] == group]
        for index, metric in enumerate(METRICS[:2]):
            ax = axes[index, col]
            for y, r in enumerate(results):
                value = 100*r[f"{metric}_correct"]/r[f"{metric}_total"]
                ax.barh(y, value, color=palette[r["method"]], height=.52)
                ax.text(value+1.5, y, f"{value:.1f}%", va="center", fontsize=9)
            ax.set_yticks(range(3), [METHODS[r["method"]] for r in results])
            ax.set_ylim(2.6, -.6)
            ax.set_xlim(0, 119)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.18)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
            ax.set_title(metric.title()+f"  (n = {results[0][metric+'_total']:,})", fontsize=10, loc="left")
            if index==0:
                ax.text(0, 1.27, title, transform=ax.transAxes, weight="bold", fontsize=13)
            else:
                ax.set_xlabel("Correct case–input pairs (%)", fontsize=9)
    fig.subplots_adjust(left=.14, right=.99, top=.84, bottom=.11, wspace=.37, hspace=.48)
    fig.savefig(OUT / "repair_results.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
