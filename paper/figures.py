"""Build every figure of the paper from the archived scores. CPU only; nothing is retrained or rescored.

    python paper/figures.py                     # all figures
    python paper/figures.py --only fig-forest   # one figure

Each figure is written to paper/figs/<name>.pdf with a 200-dpi PNG preview, and the plotted numbers
go to paper/figdata/<name>.csv. A figure is drawn at its printed size (the NeurIPS text block is
5.5 in wide), so the paper can include it at its natural size and nothing is rescaled.

Intervals are 95% cluster-bootstrap intervals from review_stats.bootstrap: the 126 held-out test
networks are resampled with replacement and all fault cases of a network stay together (10,000
draws, seed 0). For a subset of the cases (one fault type, one input size) every draw still
resamples all 126 networks and the statistic uses the subset's cases in the draw.

The run ends with a table of the values the paper quotes against the values computed here, and the
page size of every PDF.
"""
import argparse
import copy
import csv
import functools
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
QWEN_EDITOR = REPO / "qwen_editor"
sys.path[:0] = [str(QWEN_EDITOR), str(REPO / "weight-space-distillation" / "multitask")]
import compare_kshot as CK  # noqa: E402
import compare_teacher as CT  # noqa: E402
import plot_regimes as PR  # noqa: E402
import review_stats as RS  # noqa: E402

RESULTS = QWEN_EDITOR / "results"
REVIEW = RESULTS / "review-2026-12-05"
HARD = RESULTS / "hard-2026-12-06"
DISTILL_TRAINING = RESULTS / "multitask-2026-11-24" / "training"
FIGS = REPO / "paper" / "figs"
DATA = REPO / "paper" / "figdata"
DRAWS, SEED = 10_000, 0
PILOT_LR = 0.02   # the pilot's AdamW learning rate (pilot.py and tasks.REPAIR_ARGS), 20 steps

# Printed size of each figure in inches.
SIZES = {"fig-pilot": (5.5, 1.9), "fig-recpres": (5.5, 2.1), "fig-forest": (5.5, 2.6), "fig-examples": (5.5, 2.2),
         "fig-cause": (5.5, 1.9), "fig-sweep": (5.5, 2.2), "fig-bits": (4.0, 2.4), "loss-distill": (5.5, 1.8),
         "loss-hard": (5.5, 1.8)}


# ---------------------------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------------------------

OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
             "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}


def mix(color, other, amount):
    """`color` moved the given fraction of the way to `other`."""
    return to_hex((1 - amount) * np.array(to_rgb(color)) + amount * np.array(to_rgb(other)))


ADAMW, SEARCH, QWEN, TEACHER = (OKABE_ITO[c] for c in ("vermillion", "blue", "green", "purple"))
QWEN_LIGHT, QWEN_DARK = mix(QWEN, "white", 0.62), mix(QWEN, "black", 0.5)
GRAY = "#777777"

# One entry per method, used by every figure. One hue per family; within a family the line style,
# the shade and the marker tell the methods apart, so the figures also read in grayscale.
METHOD_STYLE = {
    "No edit": dict(color="black", ls="-.", marker="x", ms=4.5),
    "AdamW, pilot setting": dict(color=mix(ADAMW, "white", 0.55), mec=mix(ADAMW, "white", 0.2), ls="-", marker="v"),
    "AdamW, tuned": dict(color=ADAMW, ls="-", marker="o"),
    "AdamW, tuned, output layer": dict(color=ADAMW, ls="--", marker="h"),
    "AdamW, tuned, 6 weights": dict(color=ADAMW, ls=":", marker="^"),
    "Outlier reset": dict(color=GRAY, ls="--", marker="P"),
    "Search: reset or swap": dict(color=SEARCH, ls="-", marker="D", ms=3.8),
    "Greedy search, any edit type": dict(color=SEARCH, ls="--", marker="<"),
    "Greedy search, told fault family": dict(color=SEARCH, ls=":", marker=">"),
    "Qwen, before training": dict(color=QWEN_LIGHT, mec=QWEN, ls="-", marker="d", ms=5),
    "Qwen, SFT": dict(color=QWEN, ls="-", marker="s", ms=4),
    "Qwen, SFT, best of 4": dict(color=QWEN_DARK, ls="-", marker="p", ms=5),
    "Qwen, SFT, best of 8": dict(color=QWEN_DARK, ls="-", marker="p", ms=5),
    "Qwen, SFT on oracle patches": dict(color=QWEN, mfc="white", ls="--", marker="X", ms=5, hatch="//////"),
    "Sonnet teacher (tools)": dict(color=TEACHER, ls="-", marker="*", ms=7),
    "Oracle patch": dict(color="black", mfc="none", ls="-", marker="o", ms=5),
    "Editor": dict(color=OKABE_ITO["sky"], mec=mix(OKABE_ITO["sky"], "black", 0.35), ls="-", marker="o", ms=5),
}

# Score-file key of each method. The original study's "Qwen, SFT" was trained on Sonnet patches; the
# extended study's was trained on oracle patches with zero or five examples (key "sft").
PAPER_NAME = {"no_edit": "No edit", "adamw": "AdamW, pilot setting", "adamw-full": "AdamW, tuned",
              "adamw-last": "AdamW, tuned, output layer", "adamw-full-top6": "AdamW, tuned, 6 weights",
              "outlier": "Outlier reset", "search": "Search: reset or swap",
              "greedy-union": "Greedy search, any edit type", "greedy-family": "Greedy search, told fault family",
              "base": "Qwen, before training", "sft-sonnet": "Qwen, SFT", "sft-sonnet-bo4": "Qwen, SFT, best of 4",
              "sft-oracle": "Qwen, SFT on oracle patches", "teacher": "Sonnet teacher (tools)", "oracle": "Oracle patch",
              "sft": "Qwen, SFT", "sft-bo8": "Qwen, SFT, best of 8"}


def use_style():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    serif = [f for f in ("Times New Roman", "TeX Gyre Termes", "STIXGeneral") if f in installed]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": serif + ["DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.titlesize": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "grid.color": "black",
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.titlepad": 4, "axes.labelpad": 2, "lines.linewidth": 1.1, "hatch.linewidth": 0.5,
        "legend.frameon": False, "legend.handlelength": 2.4, "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.4, "legend.labelspacing": 0.25, "legend.borderpad": 0.1,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03, "savefig.dpi": 200,
    })
    return serif[0] if serif else "DejaVu Serif"


def marker(name, **over):
    """Keyword arguments that draw a method as a marker with no line."""
    s = METHOD_STYLE[name]
    kw = dict(color=s["color"], marker=s["marker"], ls="none", ms=s.get("ms", 4.5), mfc=s.get("mfc", s["color"]),
              mec=s.get("mec", s["color"]), mew=0.8)
    kw.update(over)
    return kw


def line(name, **over):
    """Keyword arguments that draw a method as a line with small markers."""
    return marker(name, ls=METHOD_STYLE[name]["ls"], ms=0.62 * METHOD_STYLE[name].get("ms", 4.5), mew=0.6, **over)


def bar(name):
    """Keyword arguments that draw a method as a bar."""
    s = METHOD_STYLE[name]
    if "hatch" in s:
        return dict(facecolor="white", edgecolor=s["color"], hatch=s["hatch"], linewidth=0.6)
    return dict(facecolor=s["color"], edgecolor=s.get("mec", s["color"]), linewidth=0.6)


def bars(ax, name, x, value, low, high, **kw):
    """Vertical bars with interval whiskers. The whiskers are drawn apart from the bars so the bar's hatch colour does not leak into them."""
    ax.bar(x, value, **bar(name), **kw)
    ax.errorbar(x, value, yerr=[np.maximum(0, value - low), np.maximum(0, high - value)], ls="none", color="black",
                elinewidth=0.7, capsize=1.5, capthick=0.7)


def points(ax, name, x, y, xint=None, yint=None, **over):
    """Markers with interval whiskers. xint and yint are (low, high)."""
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    err = {}
    for key, centre, interval in (("xerr", x, xint), ("yerr", y, yint)):
        if interval is not None:
            low, high = (np.atleast_1d(v).astype(float) for v in interval)
            err[key] = [np.maximum(0, centre - low), np.maximum(0, high - centre)]
    look = marker(name, **over)
    return ax.errorbar(x, y, **err, **look, ecolor=look["mec"], elinewidth=0.8, capsize=1.5, capthick=0.8, zorder=3)


def new_figure(name):
    FIGS.mkdir(parents=True, exist_ok=True)
    return plt.figure(figsize=SIZES[name])


def save(fig, name):
    """Write the PDF at exactly the figure's size (no tight cropping) and a PNG preview."""
    fig.savefig(FIGS / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGS / f"{name}.png", dpi=200)
    plt.close(fig)


def write_csv(name, rows):
    """rows: (method, group, value, ci_low, ci_high, n_cases); None leaves a cell empty."""
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / f"{name}.csv").open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(("method", "group", "value", "ci_low", "ci_high", "n_cases"))
        for row in rows:
            out.writerow(["" if v is None else (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for v in row])


CHECKS = []   # (figure, quantity, value as the paper quotes it, value computed here)


def expect(figure, quantity, quoted, computed):
    CHECKS.append((figure, quantity, str(quoted), float(computed)))


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

def intervals(meta, counts, groups=None, per_case=False):
    """Value and 95% interval of every column of counts (cases, columns, 6), for each group of cases.

    groups maps a name to a boolean mask over the cases. Returns {group: {metric: (3, columns)
    array of value, low and high, in percent}} for recovery, preservation and accuracy. With
    per_case, accuracy is the mean of the cases' accuracies and not the pooled rate.
    """
    clusters, n_clusters = RS.cluster_index(meta)
    if n_clusters != 126:
        raise SystemExit(f"expected 126 test networks, found {n_clusters}")
    groups = groups or {"all": np.ones(len(meta), dtype=bool)}
    if per_case:   # one unit per case, so that the pooled rate of these units is the per-case mean
        units = np.zeros_like(counts)
        units[..., 4], units[..., 5] = counts[..., 4] / counts[..., 5], 1.0
        counts = units
    # A case outside a group adds nothing to that group's sums.
    stacked = np.concatenate([counts * mask[:, None, None] for mask in groups.values()], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        value = RS.stats(stacked)
        draws = RS.bootstrap(stacked, clusters, n_clusters, DRAWS, SEED)
    width, out = counts.shape[1], {}
    for g, name in enumerate(groups):
        cols = slice(g * width, (g + 1) * width)
        out[name] = {m: 100 * np.vstack([value[m][cols], np.nanpercentile(draws[m][:, cols], [2.5, 97.5], axis=0)])
                     for m in (("accuracy",) if per_case else RS.METRICS)}
    return out


@functools.lru_cache(maxsize=None)
def original():
    """The 253 original test cases: metadata, counts (cases, methods, 6), paper names and weights changed per case."""
    methods = list(RS.METHODS) + [("Sonnet teacher", CT.TEACHER, "teacher")]
    saved, RS.METHODS = RS.METHODS, methods   # review_stats.load reads its module-level list
    try:
        meta, counts = RS.load(REVIEW / "baselines-test.jsonl")
    finally:
        RS.METHODS = saved
    names = [PAPER_NAME[key] for _, _, key in methods]
    files, changed = {}, {}
    for name, (_, path, key) in zip(names, methods):
        path = REVIEW / "baselines-test.jsonl" if path == "BASELINES" else path
        if path not in files:
            files[path] = {r["id"]: r for r in RS.read_jsonl(path) if r["split"] == "test"}
        changed[name] = np.array([files[path][m["id"]]["models"][key]["changed_parameters"] for m in meta])
    return meta, counts, names, changed


FAULTS = (("gaussian", "Gaussian"), ("blackout", "Blackout"), ("swap", "Swap"))


@functools.lru_cache(maxsize=None)
def original_intervals():
    meta, counts, _, _ = original()
    groups = {"all": np.ones(len(meta), dtype=bool)}
    groups.update({fault: np.array([m["fault"] == fault for m in meta]) for fault, _ in FAULTS})
    return intervals(meta, counts, groups), {name: int(mask.sum()) for name, mask in groups.items()}


EXTENDED_BASELINES = ("no_edit", "adamw-full", "adamw-full-top6", "outlier", "search", "greedy-union", "greedy-family")
EXTENDED_EDITORS = (("base", 0), ("base", 5), ("sft", 0), ("sft", 5), ("sft-bo8", 5))


@functools.lru_cache(maxsize=None)
def extended():
    """The extended study: 541 sparse-fault and 115 dense test cases with k = 0, 1, 2, 3 or 5 labeled examples.

    The two archived baseline files hold one block of the same test cases per k. Their order is
    checked three ways before anything is plotted: every block lists the same cases, the most
    examples any method gets right in a block equals that block's k, and the k = 0 and k = 5
    blocks reproduce kshot_summary.json.
    """
    per_k = {k: [] for k in PR.KS}
    for root, name in (("multitask", "baselines-old-faults-k0-5.jsonl"), ("multitask_hard", "baselines-hard-faults-k0-5.jsonl")):
        rows = PR.read_jsonl(HARD / "scores" / name)
        size, rest = divmod(len(rows), len(PR.KS))
        if rest:
            raise SystemExit(f"{name}: {len(rows)} rows is not {len(PR.KS)} equal blocks")
        for i, k in enumerate(PR.KS):
            block = rows[i * size:(i + 1) * size]
            if [r["id"] for r in block] != [r["id"] for r in rows[:size]]:
                raise SystemExit(f"{name}: block {i} does not list the same cases as block 0")
            most = max(m["support_correct"] for r in block for m in r["models"].values())
            if most != k:
                raise SystemExit(f"{name}: block {i} should be k = {k}, but a method gets {most} examples right")
            per_k[k] += [dict(r, root=root) for r in block]
    summary = json.loads((HARD / "kshot_summary.json").read_text())
    sparse_faults = CK.OLD + CK.HARD
    for k in (0, 5):
        for label, key in CK.BASELINES:
            if key != "oracle" and abs(PR.pooled(per_k[k], key, sparse_faults) - summary[str(k)][label]["sparse"]) > 1e-9:
                raise SystemExit(f"k = {k}, {label}: the block does not reproduce kshot_summary.json")

    editors = {}
    for key in ("base", "sft", "sft-bo8"):
        for r in PR.read_jsonl(HARD / "scores" / f"{key}.jsonl"):
            editors[(key, r["k"], r["root"], r["case"])] = r["models"][key]
    columns = [(key, k) for key in EXTENDED_BASELINES for k in PR.KS] + list(EXTENDED_EDITORS)
    meta = per_k[0]
    by_case = {k: {(r["root"], r["id"]): r["models"] for r in per_k[k]} for k in PR.KS}
    results = [[by_case[k][(m["root"], m["id"])][key] if key in EXTENDED_BASELINES else editors[(key, k, m["root"], m["id"])]
                for key, k in columns] for m in meta]
    counts = np.array([[CK.counts(res) for res in row] for row in results], dtype=float)
    exact = np.array([[bool(res.get("exact_repair")) for res in row] for row in results])
    fault = np.array([m["fault"] for m in meta])
    groups = {"original": np.isin(fault, PR.GROUPS["Original faults (output weights)"]),
              "in-range": np.isin(fault, PR.GROUPS["Hard sparse faults (sign flips, crossed wires)"]),
              "dense": np.isin(fault, PR.GROUPS["Dense noise (control)"])}
    groups["sparse"] = ~groups["dense"]
    return {"meta": meta, "per_k": per_k, "columns": {c: j for j, c in enumerate(columns)}, "counts": counts,
            "exact": exact, "groups": groups}


@functools.lru_cache(maxsize=None)
def extended_intervals():
    ext = extended()
    return intervals(ext["meta"], ext["counts"], ext["groups"])


def ema(values, decay=0.9):
    out, state = np.empty(len(values)), values[0]
    for i, v in enumerate(values):
        state = v if i == 0 else decay * state + (1 - decay) * v
        out[i] = state
    return out


def training_log(path):
    run = json.loads(Path(path).read_text())
    train = [h for h in run["log_history"] if "loss" in h]
    val = [h for h in run["log_history"] if "eval_loss" in h]
    return run, np.array([h["step"] for h in train]), np.array([h["loss"] for h in train]), val


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

def fig_pilot():
    """The pilot case: the swapped output weights, and how far the editor and AdamW move each parameter."""
    import torch
    script = REPO / "pilot" / "pilot.py"
    replay = json.loads(subprocess.run([sys.executable, str(script), "replay"], capture_output=True, text=True,
                                       check=True).stdout)["results"]
    spec = importlib.util.spec_from_file_location("pilot_replay", script)
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    torch.set_num_threads(1)   # as pilot.py does

    # The same steps as pilot.replay, keeping the four networks it scores.
    setup = P.read_json(P.RUN / "setup.json")
    x, y, splits = P.load_dataset()
    clean = P.model_from_weights(P.read_json(P.RUN / "clean_weights.json"))
    broken = P.model_from_weights(P.read_json(P.RUN / "altered_weights.json"))
    support, test = setup["support_ids_in_prompt_order"], splits["test"]
    adamw = copy.deepcopy(broken)
    P.fit(adamw, x[support], y[support], **setup["adamw_repair"])
    editor = copy.deepcopy(broken)
    P.apply_patch(editor, P.read_json(P.RUN / "editor_patch.json"))
    clean_right = (P.logits(clean, x) >= 0) == y.bool()
    broken_right = (P.logits(broken, x) >= 0) == y.bool()
    subsets = {"recovery": test[clean_right[test] & ~broken_right[test]],
               "preservation": test[clean_right[test] & broken_right[test]], "all_test": test}
    scores = {"one_shot_editor": P.score(editor, broken, x, y, support, subsets),
              "adamw": P.score(adamw, broken, x, y, support, subsets)}
    for key, score in scores.items():
        if score != replay[key]:
            raise SystemExit(f"pilot: the rebuilt {key} network does not score like `pilot.py replay`")

    labels = {}
    for key, name, quoted in (("one_shot_editor", "Editor", (2, 199, 199, 0)), ("adamw", "AdamW", (1345, 101, 199, 77))):
        s = replay[key]
        got = (s["changed_parameters"], s["recovery"]["correct"], s["recovery"]["total"],
               s["preservation"]["total"] - s["preservation"]["correct"])
        for what, q, g in zip(("weights changed", "inputs fixed", "inputs broken by the fault", "inputs it breaks"), quoted, got):
            expect("fig-pilot", f"{name}: {what}", q, g)
        labels[key] = f"{name}: {got[0]:,} weights changed, fixes {got[1]}/{got[2]}, breaks {got[3]}"

    def flat(model):
        return torch.cat([p.detach().flatten() for p in model.parameters()]).numpy()

    w_clean, w_broken = clean[-1].weight[0].detach().numpy(), broken[-1].weight[0].detach().numpy()
    i, j = setup["fault"]["indices"]
    if not (w_broken[i] == w_clean[j] and w_broken[j] == w_clean[i]):
        raise SystemExit("pilot: the two highlighted weights are not each other's clean values")
    delta = {key: np.sort(np.abs(flat(model) - flat(broken)))[::-1] for key, model in (("adamw", adamw), ("one_shot_editor", editor))}
    moved = delta["one_shot_editor"][delta["one_shot_editor"] > 0]

    fig = new_figure("fig-pilot")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.25, 1]})
    units = np.arange(len(w_broken))
    swapped = np.isin(units, (i, j))
    highlight = METHOD_STYLE["Editor"]
    left.vlines(units[~swapped], 0, w_broken[~swapped], color="0.55", lw=0.6)
    left.vlines(units[swapped], 0, w_broken[swapped], color=highlight["mec"], lw=1.4)
    left.plot(units[~swapped], w_broken[~swapped], "o", color="0.3", ms=2.2)
    left.plot(units[swapped], w_broken[swapped], "o", color=highlight["color"], mec=highlight["mec"], mew=0.8, ms=5, zorder=4)
    left.plot(units, w_clean, "o", mfc="none", mec="black", mew=0.5, ms=4.2, zorder=3)
    left.axhline(0, color="black", lw=0.5)
    low, high = min(w_broken.min(), w_clean.min()), max(w_broken.max(), w_clean.max())
    top = high + 0.42 * (high - low)
    left.set_ylim(low - 0.06 * (high - low), top)
    left.text((i + j) / 2, top, f"$W_2[{i}]$ and $W_2[{j}]$ each hold\nthe other's value", ha="center", va="top")
    for unit, start in ((i, (i + j) / 2 - 15), (j, (i + j) / 2 + 15)):
        left.annotate("", xy=(unit, w_broken[unit]), xytext=(start, top - 0.24 * (high - low)),
                      arrowprops=dict(arrowstyle="->", color=highlight["mec"], lw=0.8, shrinkA=0, shrinkB=4))
    left.set_xlim(-2, len(units) + 1)
    left.set_xlabel("Hidden unit (index)")
    left.set_ylabel("Output weight $W_2$ (value)")
    left.set_title("(a) Output weights of the broken network")

    ranks = np.arange(1, len(delta["adamw"]) + 1)
    right.loglog(ranks, delta["adamw"], color=METHOD_STYLE["AdamW, pilot setting"]["color"], lw=1.6)
    right.plot(np.arange(1, len(moved) + 1), moved, **marker("Editor"), zorder=4)
    right.set_xlim(0.8, 1.25 * len(ranks))
    right.set_xlabel(r"Parameter rank by $|\Delta\theta|$ (1 = largest)")
    right.set_ylabel(r"Absolute change $|\Delta\theta|$")
    right.set_title("(b) Size of every parameter change")

    handles = [Line2D([], [], marker="o", ls="none", color="0.3", ms=2.8), Line2D([], [], marker="o", ls="none", mfc="none", mec="black", mew=0.5, ms=4.2),
               Line2D([], [], **marker("Editor")), Line2D([], [], color=METHOD_STYLE["AdamW, pilot setting"]["color"], lw=1.6)]
    fig.legend(handles, ["Broken network", "Clean network", labels["one_shot_editor"], labels["adamw"]],
               loc="outside lower center", ncols=2)
    save(fig, "fig-pilot")
    write_csv("fig-pilot",
              [("Broken network", f"W2[{u}]", float(w_broken[u]), None, None, 1) for u in units]
              + [("Clean network", f"W2[{u}]", float(w_clean[u]), None, None, 1) for u in units]
              + [("AdamW, pilot setting", f"|change|, rank {r}", float(d), None, None, 1) for r, d in zip(ranks, delta["adamw"])]
              + [("Editor", f"|change|, rank {r + 1}", float(d), None, None, 1) for r, d in enumerate(moved)])


def fig_recpres():
    """Recovery against preservation on the 253 original test cases, and recovery by fault type."""
    meta, counts, names, _ = original()
    iv, sizes = original_intervals()
    col = {name: j for j, name in enumerate(names)}
    shown = ["No edit", "AdamW, pilot setting", "AdamW, tuned", "Qwen, before training", "Qwen, SFT", "Qwen, SFT, best of 4",
             "Qwen, SFT on oracle patches", "Sonnet teacher (tools)", "Oracle patch"]
    qwen = shown[3:7]

    fig = new_figure("fig-recpres")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.22, 1])
    inner = outer[0].subgridspec(1, 2, width_ratios=[1, 5.2], wspace=0.05)
    stub = fig.add_subplot(inner[0])
    main = fig.add_subplot(inner[1], sharey=stub)
    by_fault = fig.add_subplot(outer[1])

    # (a) The x axis is broken so that the pilot AdamW setting (preservation near 73%) stays in view.
    rec_total, pres_total = counts[:, 0, 1].sum(), counts[:, 0, 3].sum()
    expect("fig-recpres", "broken test inputs (recovery weight)", 20178, rec_total)
    expect("fig-recpres", "unbroken test inputs (preservation weight)", 111342, pres_total)
    stub.set_xlim(69.4, 76.2)
    main.set_xlim(95.55, 100.35)
    stub.set_ylim(-7, 107)
    pres = np.array(main.get_xlim())
    slope = -pres_total / rec_total
    for accuracy in (85, 90, 95):
        main.plot(pres, (accuracy * (rec_total + pres_total) - pres_total * pres) / rec_total, color="0.45", ls="--", lw=0.6, zorder=1)
        x0 = 95.68
        main.text(x0, (accuracy * (rec_total + pres_total) - pres_total * x0) / rec_total + 1.5,
                  f"{accuracy}% accuracy" if accuracy == 95 else f"{accuracy}%", color="0.3", fontsize=7, ha="left", va="bottom",
                  rotation=np.degrees(np.arctan(slope)), rotation_mode="anchor", transform_rotates_text=True)
    rows = []
    for name in shown:
        rec, prs = iv["all"]["recovery"][:, col[name]], iv["all"]["preservation"][:, col[name]]
        for ax in (stub, main):
            points(ax, name, prs[0], rec[0], xint=prs[1:], yint=rec[1:])
        rows += [(name, "recovery", rec[0], rec[1], rec[2], sizes["all"]), (name, "preservation", prs[0], prs[1], prs[2], sizes["all"])]
    for name, metric, quoted in (("AdamW, tuned", "recovery", 78.2), ("AdamW, tuned", "preservation", 97.9),
                                 ("Sonnet teacher (tools)", "recovery", 95.2), ("Sonnet teacher (tools)", "preservation", 98.9),
                                 ("AdamW, pilot setting", "preservation", 72.8)):
        expect("fig-recpres", f"{name}: {metric}", quoted, iv["all"][metric][0, col[name]])
    main.spines["left"].set_visible(False)
    main.tick_params(left=False, labelleft=False)
    stub.set_xticks([70, 75])
    main.set_xticks([96, 97, 98, 99, 100])
    stub.set_yticks([0, 25, 50, 75, 100])
    slash = dict(marker=[(-1, -2), (1, 2)], ms=5, ls="none", color="black", mec="black", mew=0.6, clip_on=False)
    stub.plot([1], [0], transform=stub.transAxes, **slash)
    main.plot([0], [0], transform=main.transAxes, **slash)
    stub.set_ylabel("Recovery (%)")
    main.set_xlabel("Preservation (%)")
    main.set_title("(a) Recovery against preservation")

    # (b) Recovery of the four Qwen editors by fault type.
    width = 0.2
    for m, name in enumerate(qwen):
        value, low, high = (np.array([iv[fault]["recovery"][s, col[name]] for fault, _ in FAULTS]) for s in range(3))
        x = np.arange(len(FAULTS)) + (m - 1.5) * width
        bars(by_fault, name, x, value, low, high, width=width * 0.92)
        for xi, v, h in zip(x, value, high):
            by_fault.text(xi, h + 2, f"{v:.1f}", ha="center", va="bottom", rotation=90, fontsize=7)
        rows += [(name, f"recovery, {label} faults", v, lo, hi, sizes[fault]) for (fault, label), v, lo, hi in zip(FAULTS, value, low, high)]
    quoted = {"Qwen, before training": ("20", "11", "20"), "Qwen, SFT": ("41", "26", "20"),
              "Qwen, SFT, best of 4": ("61", "58", "32"), "Qwen, SFT on oracle patches": (None, "17.5", "33")}
    for name, values in quoted.items():
        for (fault, label), q in zip(FAULTS, values):
            if q is not None:
                expect("fig-recpres", f"{name}: recovery, {label} faults", q, iv[fault]["recovery"][0, col[name]])
    for (fault, label), q in zip(FAULTS, (126, 32, 95)):
        expect("fig-recpres", f"{label} test cases", q, sizes[fault])
    by_fault.set_xticks(np.arange(len(FAULTS)), [f"{label}\n(n = {sizes[fault]})" for fault, label in FAULTS])
    by_fault.set_ylim(0, 100)
    by_fault.set_yticks([0, 25, 50, 75, 100])
    by_fault.grid(axis="x", visible=False)
    by_fault.set_ylabel("Recovery (%)")
    by_fault.set_title("(b) Recovery by fault type")

    handles = [(Patch(**bar(name)), Line2D([], [], **marker(name))) if name in qwen else Line2D([], [], **marker(name)) for name in shown]
    fig.legend(handles, shown, loc="outside lower center", ncols=3, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)})
    save(fig, "fig-recpres")
    write_csv("fig-recpres", rows)


FOREST_ROWS = (("No edit",),
               ("AdamW, pilot setting", "AdamW, tuned", "AdamW, tuned, output layer", "AdamW, tuned, 6 weights"),
               ("Outlier reset", "Search: reset or swap"),
               ("Qwen, before training", "Qwen, SFT", "Qwen, SFT, best of 4", "Qwen, SFT on oracle patches"),
               ("Sonnet teacher (tools)",))


def fig_forest():
    """Pooled test accuracy with intervals on the 253 original test cases, and how many weights each method changes."""
    meta, counts, names, changed = original()
    iv, sizes = original_intervals()
    col = {name: j for j, name in enumerate(names)}
    order = [name for group in FOREST_ROWS for name in group]
    quoted = (84.7, 75.8, 94.9, 94.6, 88.4, 95.3, 98.0, 86.5, 89.0, 92.2, 87.5, 98.4)

    fig = new_figure("fig-forest")
    ax = fig.subplots()
    ys = np.arange(len(order))
    rows = []
    for y, name, q in zip(ys, order, quoted):
        acc = iv["all"]["accuracy"][:, col[name]]
        points(ax, name, acc[0], y, xint=acc[1:])
        expect("fig-forest", f"{name}: accuracy", q, acc[0])
        rows.append((name, "pooled test accuracy (%)", acc[0], acc[1], acc[2], sizes["all"]))
        rows.append((name, "median weights changed per case", float(np.median(changed[name])), None, None, sizes["all"]))
    ax.axvline(iv["all"]["accuracy"][0, col["No edit"]], color="black", ls="--", lw=0.7, zorder=1)
    edge = 0
    for group in FOREST_ROWS[:-1]:
        edge += len(group)
        ax.axhline(edge - 0.5, color="0.5", lw=0.5)
    ax.set_yticks(ys, order)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(72, 100.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Test accuracy, pooled (%)")
    count = ax.twinx()
    count.set_ylim(ax.get_ylim())
    count.set_yticks(ys, [f"{np.median(changed[name]):,.0f}" for name in order])
    count.tick_params(axis="y", length=0)
    count.grid(False)
    count.set_ylabel("Weights changed per case (median count)", rotation=270, va="bottom")
    save(fig, "fig-forest")
    write_csv("fig-forest", rows)


def fig_examples():
    """Accuracy against the number of labeled examples, by fault group, in the extended study."""
    ext, iv = extended(), extended_intervals()
    col, per_k = ext["columns"], ext["per_k"]
    key_of = {PAPER_NAME[key]: key for key in EXTENDED_BASELINES}
    banded = ("AdamW, tuned", "Search: reset or swap")
    plain = ("AdamW, tuned, 6 weights", "Greedy search, any edit type", "Greedy search, told fault family", "Outlier reset", "No edit")
    editors = (("Qwen, before training", "base", {0: -0.16, 5: -0.22}), ("Qwen, SFT", "sft", {0: 0.16, 5: 0.0}),
               ("Qwen, SFT, best of 8", "sft-bo8", {5: 0.22}))
    panels = (("original", "(a) Original output faults", PR.GROUPS["Original faults (output weights)"]),
              ("in-range", "(b) In-range faults\n(sign flips, crossed wires)", PR.GROUPS["Hard sparse faults (sign flips, crossed wires)"]),
              ("dense", "(c) Dense noise on every\nweight (control)", PR.GROUPS["Dense noise (control)"]))

    fig = new_figure("fig-examples")
    axes = fig.subplots(1, 3, sharey=True)
    x = np.arange(len(PR.KS))
    rows = []
    for ax, (group, title, faults) in zip(axes, panels):
        n = int(ext["groups"][group].sum())
        for name in plain + banded:
            acc = np.array([iv[group]["accuracy"][:, col[(key_of[name], k)]] for k in PR.KS])   # (k, 3)
            for k, a in zip(PR.KS, acc):   # the same number plot_regimes.py draws
                if abs(a[0] - PR.pooled(per_k[k], key_of[name], faults)) > 1e-9:
                    raise SystemExit(f"{group}, {name}, k = {k}: differs from plot_regimes.pooled")
                rows.append((name, f"{group} faults, k = {k}", a[0], a[1], a[2], n))
            if name in banded:
                ax.fill_between(x, acc[:, 1], acc[:, 2], color=METHOD_STYLE[name]["color"], alpha=0.18, lw=0, zorder=1)
            ax.plot(x, acc[:, 0], **line(name), zorder=2.5 if name in banded else 2)
        for name, key, offsets in editors:
            for k, offset in offsets.items():
                acc = iv[group]["accuracy"][:, col[(key, k)]]
                points(ax, name, PR.KS.index(k) + offset, acc[0], yint=acc[1:])
                rows.append((name, f"{group} faults, k = {k}", acc[0], acc[1], acc[2], n))
        ax.set_xticks(x, [str(k) for k in PR.KS])
        ax.set_xlim(-0.45, len(PR.KS) - 0.55)
        ax.set_title(title)
        ax.set_xlabel("Labeled examples $k$ (count)")
    axes[0].set_ylabel("Test accuracy, pooled (%)")
    axes[0].set_ylim(83.2, 100.4)
    axes[0].set_yticks([84, 88, 92, 96, 100])

    for group, quoted in (("sparse", (("AdamW, tuned", "adamw-full", 95.4), ("Search: reset or swap", "search", 97.5),
                                      ("Greedy search, told fault family", "greedy-family", 97.9), ("Qwen, SFT, best of 8", "sft-bo8", 94.9))),
                          ("dense", (("AdamW, tuned", "adamw-full", 98.9), ("Greedy search, any edit type", "greedy-union", 94.5),
                                     ("Search: reset or swap", "search", 92.9), ("Qwen, SFT, best of 8", "sft-bo8", 90.7),
                                     ("Qwen, before training", "base", 89.2), ("AdamW, tuned, 6 weights", "adamw-full-top6", 88.5),
                                     ("No edit", "no_edit", 87.3), ("Qwen, SFT", "sft", 86.7), ("Outlier reset", "outlier", 85.2)))):
        for name, key, q in quoted:
            acc = iv[group]["accuracy"][:, col[(key, 5)]]
            expect("fig-examples", f"{name}: {group} faults, k = 5", q, acc[0])
            if group == "sparse":
                rows.append((name, "sparse faults, k = 5", acc[0], acc[1], acc[2], int(ext["groups"]["sparse"].sum())))
    expect("fig-examples", "sparse-fault test cases", 541, ext["groups"]["sparse"].sum())
    expect("fig-examples", "dense test cases", 115, ext["groups"]["dense"].sum())

    order = ["No edit", "Outlier reset", "AdamW, tuned", "AdamW, tuned, 6 weights", "Search: reset or swap",
             "Greedy search, any edit type", "Greedy search, told fault family", "Qwen, before training", "Qwen, SFT",
             "Qwen, SFT, best of 8"]
    handles = [Line2D([], [], **(marker(name) if name.startswith("Qwen") else line(name))) for name in order]
    fig.legend(handles, order, loc="outside lower center", ncols=3)
    save(fig, "fig-examples")
    write_csv("fig-examples", rows)


CAUSES = (("Exact repair", dict(facecolor="#1c1c1c", edgecolor="#1c1c1c")),
          ("All test predictions right, different weights", dict(facecolor="#d6e8f4", edgecolor="#3b6e8f", hatch="////")),
          ("Better than no edit", dict(facecolor="#a9a9a9", edgecolor="#5a5a5a", hatch="\\\\\\")),
          ("No better than no edit", dict(facecolor="#f4f4f4", edgecolor="#8a8a8a")))


def fig_cause():
    """What each method's edit amounts to on the 541 sparse-fault cases with five examples."""
    ext = extended()
    col, sparse = ext["columns"], ext["groups"]["sparse"]
    methods = (("AdamW, tuned", "adamw-full", 0), ("AdamW, tuned, 6 weights", "adamw-full-top6", 0), ("Outlier reset", "outlier", 0),
               ("Search: reset or swap", "search", 4), ("Greedy search, any edit type", "greedy-union", 14),
               ("Greedy search, told fault family", "greedy-family", 79), ("Qwen, SFT", "sft", 19), ("Qwen, SFT, best of 8", "sft-bo8", 38))
    untouched = ext["counts"][sparse, col[("no_edit", 5)], 4]
    n = int(sparse.sum())

    fig = new_figure("fig-cause")
    ax = fig.subplots()
    rows = []
    for y, (name, key, quoted) in enumerate(methods):
        right, total = ext["counts"][sparse, col[(key, 5)], 4], ext["counts"][sparse, col[(key, 5)], 5]
        exact = ext["exact"][sparse, col[(key, 5)]]
        all_right = ~exact & (right == total)
        better = ~exact & ~all_right & (right > untouched)
        cases = [int(exact.sum()), int(all_right.sum()), int(better.sum())]
        cases.append(n - sum(cases))   # each case falls in the first category that applies
        expect("fig-cause", f"{name}: exact repairs", quoted, cases[0])
        start = 0.0
        for (label, look), c in zip(CAUSES, cases):
            ax.barh(y, 100 * c / n, left=start, height=0.72, linewidth=0.5, **look)
            start += 100 * c / n
            rows.append((name, label, 100 * c / n, None, None, c))
        ax.text(100 * cases[0] / n + 0.8, y, f"{cases[0]}", ha="left", va="center", fontsize=7,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.set_yticks(np.arange(len(methods)), [m[0] for m in methods])
    ax.set_ylim(len(methods) - 0.45, -0.55)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Share of the {n} sparse-fault test cases (%); the number is the count of exact repairs")
    fig.legend([Patch(linewidth=0.5, **look) for _, look in CAUSES], [label for label, _ in CAUSES],
               loc="outside lower center", ncols=2)
    save(fig, "fig-cause")
    write_csv("fig-cause", rows)


def fig_sweep():
    """The AdamW grid on the 120 validation cases: every weight, and the 6-weight variant."""
    sweep = json.loads((REVIEW / "adamw-sweep-val.json").read_text())
    cell = {(g["variant"], g["lr"], g["step"]): 100 * g["val_accuracy"] for g in sweep["grid"].values()}
    lrs = sorted({lr for _, lr, _ in cell})
    steps = sorted({s for _, _, s in cell if s != "fit"}) + ["fit"]
    panels = (("(a) All weights", "full"), ("(b) 6 weights", "full-top6"))
    grids = {variant: np.array([[cell[(variant, lr, s)] for s in steps] for lr in lrs]) for _, variant in panels}
    low, high = min(g.min() for g in grids.values()), max(g.max() for g in grids.values())
    expect("fig-sweep", "chosen learning rate, all weights", "0.001", sweep["chosen"]["full"]["lr"])
    expect("fig-sweep", "chosen steps, all weights", 50, sweep["chosen"]["full"]["step"])

    def lr_label(lr):
        mantissa, exponent = f"{lr:.0e}".split("e")
        return rf"${mantissa}\times10^{{{int(exponent)}}}$" if mantissa != "1" else rf"$10^{{{int(exponent)}}}$"

    fig = new_figure("fig-sweep")
    axes = fig.subplots(1, 2, sharey=True)
    cmap = plt.get_cmap("cividis")
    rows = []
    for ax, (title, variant) in zip(axes, panels):
        image = ax.imshow(grids[variant], cmap=cmap, vmin=low, vmax=high, aspect="auto")
        for r, lr in enumerate(lrs):
            for c, s in enumerate(steps):
                value = grids[variant][r, c]
                ax.text(c, r, f"{value:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if (value - low) / (high - low) < 0.55 else "black")
                rows.append((PAPER_NAME["adamw-full" if variant == "full" else "adamw-full-top6"],
                             f"learning rate {lr:g}, steps {s}", value, None, None, sweep["cases"]))
        best = sweep["chosen"][variant]
        ax.add_patch(Rectangle((steps.index(best["step"]) - 0.5, lrs.index(best["lr"]) - 0.5), 1, 1, fill=False,
                               edgecolor="black", linewidth=1.6, zorder=4))
        ax.add_patch(Rectangle((steps.index(best["step"]) - 0.5, lrs.index(best["lr"]) - 0.5), 1, 1, fill=False,
                               edgecolor="white", linewidth=0.6, zorder=5))
        ax.set_xticks(np.arange(len(steps)), [str(s) for s in steps])
        ax.set_yticks(np.arange(len(lrs)), [lr_label(lr) for lr in lrs])
        ax.grid(False)
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(title)
    axes[0].set_ylabel("Learning rate")
    # The pilot's learning rate, 0.02, sits between the 0.01 and 0.03 rows (placed on a log scale).
    pilot = PILOT_LR
    below = max(lr for lr in lrs if lr < pilot)
    row = lrs.index(below) + (np.log10(pilot) - np.log10(below)) / (np.log10(lrs[lrs.index(below) + 1]) - np.log10(below))
    axes[0].annotate(f"pilot:\n{pilot:g}", xy=(len(steps) - 0.5, row), xytext=(len(steps) + 0.45, row), ha="left", va="center",
                     fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8, shrinkA=1, shrinkB=0), annotation_clip=False)
    fig.colorbar(image, ax=axes, label="Validation accuracy (%)", pad=0.02, fraction=0.05, aspect=18)
    fig.supxlabel("AdamW steps (count); \u201cfit\u201d stops at the first step where all five examples are right", fontsize=8)
    save(fig, "fig-sweep")
    write_csv("fig-sweep", rows)



def fig_bits():
    """Per-case accuracy against the number of input bits on the 253 original test cases."""
    meta, counts, names, _ = original()
    col = {name: j for j, name in enumerate(names)}
    shown = ["Search: reset or swap", "Outlier reset", "AdamW, tuned", "Qwen, SFT", "Qwen, SFT, best of 4"]
    archived_label = {"Search: reset or swap": "Search: reset or swap", "Outlier reset": "Heuristic: reset outlier",
                      "AdamW, tuned": "AdamW, tuned, all weights", "Qwen, SFT": "Qwen, SFT on Sonnet patches",
                      "Qwen, SFT, best of 4": "Qwen, SFT, best of 4"}
    bits = sorted({m["n"] for m in meta})
    groups = {n: np.array([m["n"] == n for m in meta]) for n in bits}
    iv = intervals(meta, counts[:, [col[name] for name in shown]], groups, per_case=True)
    archived = json.loads((REVIEW / "bootstrap.json").read_text())["by_input_size"]

    fig = new_figure("fig-bits")
    ax = fig.subplots()
    rows = []
    for m, name in enumerate(shown):
        acc = np.array([iv[n]["accuracy"][:, m] for n in bits])   # (bits, 3)
        for n, a in zip(bits, acc):
            if abs(a[0] - 100 * archived[str(n)]["case_accuracy"][archived_label[name]]) > 1e-9:
                raise SystemExit(f"{name}, {n} bits: differs from the archived bootstrap.json")
            rows.append((name, f"{n} input bits", a[0], a[1], a[2], int(groups[n].sum())))
        x = np.array(bits) + (m - (len(shown) - 1) / 2) * 0.13
        points(ax, name, x, acc[:, 0], yint=(acc[:, 1], acc[:, 2]), ls=METHOD_STYLE[name]["ls"], lw=0.8)
    ax.set_xticks(bits, [f"{n}\n({int(groups[n].sum())})" for n in bits])
    ax.set_xlim(bits[0] - 0.5, bits[-1] + 0.5)
    ax.set_xlabel("Input bits $n$ (number of test cases in parentheses)")
    ax.set_ylabel("Per-case test accuracy (%)")
    fig.legend([Line2D([], [], **marker(name, ls=METHOD_STYLE[name]["ls"], lw=0.8)) for name in shown], shown,
               loc="outside lower center", ncols=2)
    save(fig, "fig-bits")
    write_csv("fig-bits", rows)


def loss_distill():
    """Training loss of the two distillation runs of the original study."""
    runs = (("sft-sonnet", "Qwen, SFT", "{} Sonnet-patch pairs"), ("sft-oracle", "Qwen, SFT on oracle patches", "{} pairs"))
    fig = new_figure("loss-distill")
    ax = fig.subplots()
    handles, labels, rows = [], [], []
    for file, name, targets in runs:
        run, step, loss, val = training_log(DISTILL_TRAINING / f"{file}-run.json")
        if val:
            raise SystemExit(f"{file}: this run has a validation loss after all; draw it")
        look = dict(color=METHOD_STYLE[name]["color"], ls=METHOD_STYLE[name]["ls"])
        ax.plot(step, loss, color=mix(look["color"], "white", 0.65), lw=0.7, zorder=2)
        ax.plot(step, ema(loss), lw=1.4, zorder=3, **look)
        handles.append(Line2D([], [], lw=1.4, **look))
        labels.append(f"{name} ({targets.format(run['pairs'])})")
        rows += [(name, f"training loss, step {s}", float(v), None, None, run["pairs"]) for s, v in zip(step, loss)]
        rows += [(name, f"training loss, EMA 0.9, step {s}", float(v), None, None, run["pairs"]) for s, v in zip(step, ema(loss))]
    ax.text(0.99, 0.97, "Pale: loss at each step. Dark: exponential moving average (0.9).\nNo validation loss was logged for these two runs.",
            transform=ax.transAxes, ha="right", va="top")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Optimizer step (count)")
    ax.set_ylabel("Training loss (nats per token)")
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    save(fig, "loss-distill")
    write_csv("loss-distill", rows)


def loss_hard():
    """Training and validation loss of the extended study's run."""
    run, step, loss, val = training_log(HARD / "training" / "sft-k05-run.json")
    val_step, val_loss = np.array([h["step"] for h in val]), np.array([h["eval_loss"] for h in val])
    expect("loss-hard", "validation loss at step 50", "0.434", val_loss[list(val_step).index(50)])
    expect("loss-hard", "validation loss at step 371", "0.339", val_loss[list(val_step).index(371)])
    colour = METHOD_STYLE["Qwen, SFT"]["color"]

    fig = new_figure("loss-hard")
    ax = fig.subplots()
    ax.plot(step, loss, color=mix(colour, "white", 0.65), lw=0.7, zorder=2)
    train, = ax.plot(step, ema(loss), color=colour, lw=1.4, zorder=3)
    held_out, = ax.plot(val_step, val_loss, color="black", ls="--", marker="o", ms=3.5, lw=1.0, zorder=4)
    ax.text(0.99, 0.97, "Pale: training loss at each step.\nGreen: its exponential moving average (0.9).", transform=ax.transAxes,
            ha="right", va="top")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Optimizer step (count)")
    ax.set_ylabel("Loss (nats per token)")
    fig.legend([train, held_out], [f"Qwen, SFT: training loss ({run['pairs']:,} prompts)", "Validation loss (120 held-out prompts)"],
               loc="outside lower center", ncols=2)
    save(fig, "loss-hard")
    write_csv("loss-hard",
              [("Qwen, SFT", f"training loss, step {s}", float(v), None, None, run["pairs"]) for s, v in zip(step, loss)]
              + [("Qwen, SFT", f"training loss, EMA 0.9, step {s}", float(v), None, None, run["pairs"]) for s, v in zip(step, ema(loss))]
              + [("Qwen, SFT", f"validation loss, step {s}", float(v), None, None, 120) for s, v in zip(val_step, val_loss)])


FIGURES = {"fig-pilot": fig_pilot, "fig-recpres": fig_recpres, "fig-forest": fig_forest, "fig-examples": fig_examples,
           "fig-cause": fig_cause, "fig-sweep": fig_sweep, "fig-bits": fig_bits, "loss-distill": loss_distill,
           "loss-hard": loss_hard}


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------

def page_size(path):
    """Page size in inches, read from the PDF's MediaBox."""
    box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", path.read_bytes())
    return float(box.group(1)) / 72, float(box.group(2)) / 72


def report(built):
    """Print quoted against computed values and the page sizes. Returns False if anything is off."""
    fine = True
    print(f"\n{'figure':<13} {'quantity':<58} {'quoted':>8} {'computed':>10}  status")
    for figure, quantity, quoted, computed in CHECKS:
        decimals = len(quoted.split(".")[1]) if "." in quoted else 0
        gap = abs(computed - float(quoted))
        tolerance = 0.1 if decimals <= 1 else 0.5 * 10 ** -decimals   # 0.1 point for percentages; exact for finer values
        if gap <= tolerance + 1e-9:
            status = "ok"
        elif round(computed, decimals) == float(quoted):
            status = f"ok only when rounded to {'a whole number' if decimals == 0 else f'{decimals} decimals'}"
        else:
            status, fine = f"DIFFERS by {computed - float(quoted):+.2f}", False
        shown = f"{computed:.0f}" if float(computed).is_integer() and decimals == 0 else f"{computed:.{max(decimals, 1) + 1}f}"
        print(f"{figure:<13} {quantity:<58} {quoted:>8} {shown:>10}  {status}")
    print(f"\n{'file':<32} {'page size (in)':>16} {'requested':>12}")
    for name in built:
        width, height = page_size(FIGS / f"{name}.pdf")
        match = abs(width - SIZES[name][0]) < 0.005 and abs(height - SIZES[name][1]) < 0.005
        fine &= match
        print(f"{'paper/figs/' + name + '.pdf':<32} {width:>8.2f} x {height:<5.2f} {SIZES[name][0]:>7.2f} x {SIZES[name][1]:<5.2f}"
              + ("" if match else "  SIZE DIFFERS"))
    return fine


def main():
    global DRAWS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=list(FIGURES), help="build one figure")
    parser.add_argument("--draws", type=int, default=DRAWS, help="bootstrap draws; lower it only to try a layout quickly")
    args = parser.parse_args()
    DRAWS = args.draws
    font = use_style()
    built = [args.only] if args.only else list(FIGURES)
    for name in built:
        FIGURES[name]()
        print(f"built {name}", flush=True)
    fine = report(built)
    print(f"\nFont: {font}. Intervals: {DRAWS:,} cluster-bootstrap draws, seed {SEED}.")
    if not fine:
        raise SystemExit("Some values or page sizes differ from what was asked for; see the tables above.")


if __name__ == "__main__":
    main()
