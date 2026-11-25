"""Score repairs on the multi-task cases and package verified teacher pairs.

--responses is a folder of <id>.json files (a patch object, or raw model text
ending in one), or the word "oracle" for the patch that undoes the planted fault.

    python multitask/score.py --responses multitask/responses
    python multitask/score.py --responses oracle --out multitask/outputs-oracle
    python multitask/score.py --editor student --split test --responses runs/tuned-test --out scored/tuned-test

Training files written to the output folder:

- train.jsonl: repairs with at least 50% recovery and 95% preservation on the
  qualification pool, the same thresholds as ../score.py.
- train_exact.jsonl: the subset that fixes every damaged input and keeps every
  correct one on both the qualification and test pools.
- train_hybrid.jsonl: the exact repairs for gaussian and blackout faults, plus
  the oracle patch for every swap fault.
"""
import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks  # noqa: E402

ORACLE_RATIONALE = "Restore the original values of the altered output weights."


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read(path):
    return json.loads(path.read_text())


def evaluate(root, records, responses, editor, baseline):
    outputs = {name: [] for name in ("scores", "train", "train_exact", "train_hybrid", "val_inputs", "test_inputs")}
    cache = {}
    for rec in records:
        case, split = rec["id"], rec["split"]
        private = read(root / "private" / f"{case}.json")
        prompt_text = (root / "prompts" / f"{case}.json").read_text()
        altered_weights = json.loads(prompt_text)["checkpoint"]
        messages = [{"role": "user", "content": prompt_text}]
        key = (rec["rule"], rec["n"])
        if key not in cache:
            x = tasks.inputs(rec["n"])
            cache[key] = (x, tasks.labels(rec["rule"], x), tasks.pools(rec["n"]))
        x, y, pool = cache[key]
        support = private["support_ids"]
        clean = tasks.model_from_weights(private["clean_weights"])
        altered = tasks.model_from_weights(altered_weights)
        cc, ac = tasks.correct(clean, x, y), tasks.correct(altered, x, y)

        def score(model):
            mc = tasks.correct(model, x, y)
            result = {}
            for name in ("qualification", "test"):
                ids = torch.tensor(pool[name])
                subsets = {"recovery": ids[cc[ids] & ~ac[ids]], "preservation": ids[cc[ids] & ac[ids]],
                           "accuracy": ids}
                result[name] = {k: {"correct": int(mc[ix].sum()), "total": len(ix)} for k, ix in subsets.items()}
            result["support_correct"] = int(mc[support].sum())
            result["changed_parameters"] = sum(
                int((a != b).sum()) for a, b in zip(model.parameters(), altered.parameters()))
            return result

        row = {**rec, "qualified": False, "status": "missing", "models": {"no_edit": score(altered)}}
        if baseline:
            adamw = copy.deepcopy(altered)
            tasks.fit(adamw, x[support], y[support], **tasks.REPAIR_ARGS)
            row["models"]["adamw"] = score(adamw)
        if split in ("val", "test"):
            outputs[split + "_inputs"].append({"id": case, "messages": messages})

        oracle = {"edits": [{"param": "W2", "index": [i], "value": private["clean_weights"]["W2"][i]}
                            for i in private["indices"]], "rationale": ORACLE_RATIONALE}
        raw = None
        if responses == "oracle":
            raw = oracle
        elif (Path(responses) / f"{case}.json").exists():
            text = (Path(responses) / f"{case}.json").read_text()
            try:
                raw = json.loads(text)
            except ValueError:
                raw = text
        if raw is not None:
            try:
                patch = tasks.parse_response(raw)
                model = tasks.model_from_weights(tasks.apply_patch(altered_weights, patch))
                if not torch.isfinite(model(x)).all():
                    raise ValueError("Nonfinite model logits")
            except (ValueError, KeyError, TypeError) as error:
                row.update(status="invalid", error=str(error))
                row["models"][editor] = row["models"]["no_edit"]
            else:
                row["status"] = "valid"
                row["models"][editor] = score(model)
                q = row["models"][editor]["qualification"]
                r, p = q["recovery"], q["preservation"]
                row["qualified"] = bool(r["total"] and p["total"] and 2 * r["correct"] >= r["total"]
                                        and 100 * p["correct"] >= 95 * p["total"])
                if split == "train" and row["qualified"]:
                    answer = {"edits": [{k: e[k] for k in ("param", "index", "value")} for e in patch["edits"]]}
                    if isinstance(patch.get("rationale"), str):
                        answer["rationale"] = patch["rationale"]
                    pair = {"id": case, "messages": messages + [{"role": "assistant", "content": compact(answer)}]}
                    outputs["train"].append(pair)
                    counts = [row["models"][editor][name][k] for name in ("qualification", "test")
                              for k in ("recovery", "preservation")]
                    if all(c["correct"] == c["total"] for c in counts):
                        outputs["train_exact"].append(pair)
                        if rec["fault"] != "swap":
                            outputs["train_hybrid"].append(pair)
        if split == "train" and rec["fault"] == "swap":
            outputs["train_hybrid"].append(
                {"id": case, "messages": messages + [{"role": "assistant", "content": compact(oracle)}]})
        outputs["scores"].append(row)
    return outputs


def summarize(rows, editor, group):
    """Pooled test-pool counts per group, for cases the editor answered."""
    table = defaultdict(lambda: defaultdict(int))
    for row in rows:
        t = table[str(group(row))]
        t["cases"] += 1
        t["answered"] += row["status"] != "missing"
        t["valid"] += row["status"] == "valid"
        t["qualified"] += row["qualified"]
        if row["status"] == "missing":
            continue
        for method in (editor, "adamw", "no_edit"):
            if method in row["models"]:
                for metric in ("recovery", "preservation", "accuracy"):
                    counts = row["models"][method]["test"][metric]
                    t[f"{method}/{metric}/c"] += counts["correct"]
                    t[f"{method}/{metric}/t"] += counts["total"]
    return table


def print_summary(table, editor, title):
    def pct(t, method, metric):
        total = t[f"{method}/{metric}/t"]
        return f"{100 * t[f'{method}/{metric}/c'] / total:5.1f}%" if total else "    --"
    print(f"\n{title:<20} cases answ valid qual | {editor} rec  pres   acc | adamw acc | no-edit acc")
    for name in sorted(table, key=lambda k: (len(k), k)):
        t = table[name]
        print(f"{name:<20} {t['cases']:5d} {t['answered']:4d} {t['valid']:5d} {t['qualified']:4d} | "
              f"{pct(t, editor, 'recovery')} {pct(t, editor, 'preservation')} {pct(t, editor, 'accuracy')} | "
              f"{pct(t, 'adamw', 'accuracy'):>9} | {pct(t, 'no_edit', 'accuracy'):>11}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--responses", default=str(root / "responses"), help='folder of <id>.json, or "oracle"')
    parser.add_argument("--editor", default="teacher", help="name for this set of responses")
    parser.add_argument("--split", choices=["train", "val", "test"])
    parser.add_argument("--out", type=Path, help="default: <root>/outputs")
    parser.add_argument("--no-adamw", action="store_true", help="skip the AdamW baseline")
    args = parser.parse_args()
    torch.set_num_threads(1)
    records = read(args.root / "private/manifest.json")
    if args.split:
        records = [r for r in records if r["split"] == args.split]
    outputs = evaluate(args.root, records, args.responses, args.editor, not args.no_adamw)
    out = args.out or args.root / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        (out / f"{name}.jsonl").write_text("".join(compact(row) + "\n" for row in rows))
    scores = outputs["scores"]
    print(compact({name: len(rows) for name, rows in outputs.items()}), "->", out)
    print("Rates are pooled over the test pool of answered cases.")
    for title, group in (("split", lambda r: r["split"]), ("fault", lambda r: r["fault"]),
                         ("inputs", lambda r: r["n"]), ("rule", lambda r: r["rule"])):
        print_summary(summarize(scores, args.editor, group), args.editor, title)


if __name__ == "__main__":
    main()
