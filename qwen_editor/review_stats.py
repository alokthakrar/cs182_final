"""Error bars, per-case averages and loss curves for the multi-task results.

Confidence intervals come from a cluster bootstrap: networks (rule, input size, seed) are
resampled with replacement, with all of a network's fault cases kept together, because the
faults planted in one network are not independent. Pooled rates sum counts over cases, as in
the paper; per-case accuracy averages each case's accuracy, so a 6-bit case with 24 test
inputs counts as much as a 12-bit case with 1,536.

    python qwen_editor/review_stats.py --out qwen_editor/results/review-2026-12-05
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SCORES = HERE / "results" / "multitask-2026-11-24" / "scores"
TRAINING = HERE / "results" / "multitask-2026-11-24" / "training"

# (label, file, model key) in table order
METHODS = [
    ("No edit", SCORES / "oracle-adamw-noedit-all-splits.jsonl", "no_edit"),
    ("AdamW, pilot settings", SCORES / "oracle-adamw-noedit-all-splits.jsonl", "adamw"),
    ("AdamW, tuned, all weights", "BASELINES", "adamw-full"),
    ("AdamW, tuned, output layer", "BASELINES", "adamw-last"),
    ("AdamW, tuned, 6 weights", "BASELINES", "adamw-full-top6"),
    ("Heuristic: reset outlier", "BASELINES", "outlier"),
    ("Search: reset or swap", "BASELINES", "search"),
    ("Qwen3.5-4B, before training", SCORES / "base-test.jsonl", "base"),
    ("Qwen, SFT on Sonnet patches", SCORES / "sft-sonnet-test.jsonl", "sft-sonnet"),
    ("Qwen, SFT, best of 4", SCORES / "sft-sonnet-bo4-test.jsonl", "sft-sonnet-bo4"),
    ("Qwen, SFT on oracle patches", SCORES / "sft-oracle-test.jsonl", "sft-oracle"),
    ("Oracle patch", SCORES / "oracle-adamw-noedit-all-splits.jsonl", "oracle"),
]
PAIRS = [
    ("Qwen, SFT on Sonnet patches", "Qwen3.5-4B, before training"),
    ("Qwen, SFT, best of 4", "Qwen, SFT on Sonnet patches"),
    ("Qwen, SFT on oracle patches", "Qwen, SFT on Sonnet patches"),
    ("AdamW, tuned, all weights", "Qwen, SFT, best of 4"),
    ("AdamW, tuned, 6 weights", "Qwen, SFT, best of 4"),
    ("Heuristic: reset outlier", "Qwen, SFT, best of 4"),
    ("Search: reset or swap", "Qwen, SFT, best of 4"),
]
METRICS = ("recovery", "preservation", "accuracy")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load(baselines):
    cache, meta, counts = {}, None, []
    for label, path, key in METHODS:
        path = Path(baselines) if path == "BASELINES" else path
        if path not in cache:
            cache[path] = {r["id"]: r for r in read_jsonl(path) if r["split"] == "test"}
        rows = cache[path]
        if meta is None:
            meta = sorted(rows.values(), key=lambda r: r["id"])
        assert set(rows) == {r["id"] for r in meta}, label
        counts.append([[rows[r["id"]]["models"][key]["test"][m][f] for m in METRICS for f in ("correct", "total")]
                       for r in meta])
    return meta, np.array(counts, dtype=float).transpose(1, 0, 2)   # (cases, methods, 6)


def cluster_index(meta):
    nets = sorted({(r["rule"], r["n"], r["seed"]) for r in meta})
    lookup = {net: i for i, net in enumerate(nets)}
    return np.array([lookup[(r["rule"], r["n"], r["seed"])] for r in meta]), len(nets)


def stats(c):
    """Pooled rates and per-case mean accuracy for a (..., cases, methods, 6) array of counts."""
    sums = c.sum(axis=-3)
    pooled = {m: sums[..., 2 * i] / sums[..., 2 * i + 1] for i, m in enumerate(METRICS)}
    acc = c[..., 4] / c[..., 5]
    pooled["case_accuracy"] = acc.mean(axis=-2)
    return pooled


def bootstrap(counts, clusters, n_clusters, draws, seed):
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(clusters == k) for k in range(n_clusters)]
    out = {k: [] for k in (*METRICS, "case_accuracy")}
    for _ in range(draws):
        pick = rng.integers(0, n_clusters, n_clusters)
        idx = np.concatenate([members[k] for k in pick])
        s = stats(counts[idx])
        for k in out:
            out[k].append(s[k])
    return {k: np.array(v) for k, v in out.items()}   # (draws, methods)


def loss_curves(out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for name, label, color in (("sft-sonnet", "Sonnet patches (347)", "#1f77b4"),
                               ("sft-oracle", "Oracle patches (373)", "#d62728")):
        hist = json.loads((TRAINING / f"{name}-run.json").read_text())["log_history"]
        rows = [h for h in hist if "loss" in h]
        step = np.array([h["step"] for h in rows])
        epoch = np.array([h["epoch"] for h in rows])
        for ax, key in zip(axes, ("loss", "mean_token_accuracy")):
            y = np.array([h[key] for h in rows])
            ax.plot(epoch, y, color=color, alpha=0.25, lw=1)
            k = 5
            smooth = np.convolve(y, np.ones(k) / k, mode="valid")
            ax.plot(epoch[k - 1:], smooth, color=color, lw=1.8, label=label)
        print(f"{name}: {len(rows)} logged steps, loss {rows[0]['loss']:.3f} -> {rows[-1]['loss']:.3f}, "
              f"token accuracy {rows[0]['mean_token_accuracy']:.3f} -> {rows[-1]['mean_token_accuracy']:.3f}, "
              f"last step {step[-1]}")
    axes[0].set_ylabel("Training loss (cross-entropy, answer tokens)")
    axes[1].set_ylabel("Token accuracy on answer tokens")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.suptitle("LoRA SFT of Qwen3.5-4B: training curves (5-step moving average)", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"loss_curves.{ext}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baselines", type=Path, default=HERE / "results" / "review-2026-12-05" / "baselines-test.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=182)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    meta, counts = load(args.baselines)
    clusters, n_clusters = cluster_index(meta)
    point = stats(counts)
    boot = bootstrap(counts, clusters, n_clusters, args.draws, args.seed)
    labels = [m[0] for m in METHODS]

    def ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5], axis=0)
        return lo, hi

    table = []
    for j, label in enumerate(labels):
        entry = {"method": label}
        for k in (*METRICS, "case_accuracy"):
            lo, hi = ci(boot[k][:, j])
            entry[k] = {"value": float(point[k][j]), "lo": float(lo), "hi": float(hi)}
        table.append(entry)

    diffs = []
    for a, b in PAIRS:
        ia, ib = labels.index(a), labels.index(b)
        entry = {"a": a, "b": b}
        for k in ("accuracy", "case_accuracy"):
            d = boot[k][:, ia] - boot[k][:, ib]
            lo, hi = np.percentile(d, [2.5, 97.5])
            entry[k] = {"value": float(point[k][ia] - point[k][ib]), "lo": float(lo), "hi": float(hi)}
        acc = counts[:, :, 4] / counts[:, :, 5]
        entry["cases_better"] = int((acc[:, ia] > acc[:, ib]).sum())
        entry["cases_worse"] = int((acc[:, ia] < acc[:, ib]).sum())
        diffs.append(entry)

    by_n = {}
    for n in sorted({r["n"] for r in meta}):
        idx = np.array([r["n"] == n for r in meta])
        s = stats(counts[idx])
        by_n[n] = {"cases": int(idx.sum()), "test_inputs_per_case": int(counts[idx][0, 0, 5]),
                   "pooled_accuracy": {lab: float(s["accuracy"][j]) for j, lab in enumerate(labels)},
                   "case_accuracy": {lab: float(s["case_accuracy"][j]) for j, lab in enumerate(labels)}}

    result = {"cases": len(meta), "networks": n_clusters, "draws": args.draws, "methods": table,
              "differences": diffs, "by_input_size": by_n}
    (args.out / "bootstrap.json").write_text(json.dumps(result, indent=1))

    def fmt(e):
        return f"{100 * e['value']:.1f} [{100 * e['lo']:.1f}, {100 * e['hi']:.1f}]"
    lines = [f"Test set: {len(meta)} cases on {n_clusters} networks. 95% intervals from {args.draws:,} cluster-bootstrap draws.",
             "", "| Method | Recovery | Preservation | Accuracy (pooled) | Accuracy (per-case mean) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {e['method']} | {fmt(e['recovery'])} | {fmt(e['preservation'])} | {fmt(e['accuracy'])} | {fmt(e['case_accuracy'])} |"
              for e in table]
    lines += ["", "| Comparison | Pooled accuracy difference | Per-case mean difference | Cases better / worse |",
              "| --- | ---: | ---: | ---: |"]
    lines += [f"| {d['a']} minus {d['b']} | {fmt(d['accuracy'])} | {fmt(d['case_accuracy'])} | {d['cases_better']} / {d['cases_worse']} |"
              for d in diffs]
    show = ["No edit", "AdamW, tuned, all weights", "Search: reset or swap", "Qwen3.5-4B, before training",
            "Qwen, SFT on Sonnet patches", "Qwen, SFT, best of 4"]
    lines += ["", "Per-case mean accuracy by input size:", "",
              "| Bits | Cases | Test inputs per case | " + " | ".join(show) + " |",
              "| --- | ---: | ---: | " + " | ".join("---:" for _ in show) + " |"]
    for n, v in by_n.items():
        lines.append(f"| {n} | {v['cases']} | {v['test_inputs_per_case']} | "
                     + " | ".join(f"{100 * v['case_accuracy'][s]:.1f}" for s in show) + " |")
    (args.out / "bootstrap.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # accuracy with intervals
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    order = list(range(len(labels)))[::-1]
    for y, j in enumerate(order):
        e = table[j]["accuracy"]
        color = "#1f77b4" if labels[j].startswith("Qwen") else ("#7f7f7f" if labels[j] in ("No edit", "Oracle patch") else "#ff7f0e")
        ax.errorbar(100 * e["value"], y, xerr=[[100 * (e["value"] - e["lo"])], [100 * (e["hi"] - e["value"])]],
                    fmt="o", color=color, capsize=3)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([labels[j] for j in order], fontsize=8)
    ax.set_xlabel("Test accuracy, pooled over cases (%)")
    ax.axvline(100 * point["accuracy"][0], color="#7f7f7f", ls=":", lw=1)
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("253 held-out cases; bars are 95% cluster-bootstrap intervals", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"accuracy_ci.{ext}", dpi=200)
    plt.close(fig)

    loss_curves(args.out)


if __name__ == "__main__":
    main()
