"""One table comparing editors on the multi-task cases, from multitask/score.py outputs.

    python qwen_editor/compare_multitask.py --scored runs_mt/scored/base-test runs_mt/scored/sft-sonnet-test \
        --responses runs_mt/base-test runs_mt/sft-sonnet-test

Rows are pooled over each case's test pool. "Seen rules" and "held-out rules" split
the test cases by whether their rule appears in training (compare and cnf do not).
"Hits fault" counts valid patches that edit at least one planted fault coordinate.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "weight-space-distillation" / "multitask"
sys.path.insert(0, str(ROOT))
import tasks  # noqa: E402

EXAMPLE_EDIT = {"param": "W2", "index": [0], "value": 0.5}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pooled(rows, method, metric):
    c = sum(r["models"][method]["test"][metric]["correct"] for r in rows)
    t = sum(r["models"][method]["test"][metric]["total"] for r in rows)
    return c, t


def pct(ct):
    c, t = ct
    return f"{100 * c / t:5.1f}%" if t else "   --"


def patch_stats(rows, responses):
    hits = copies = edits = 0
    for row in rows:
        if row["status"] != "valid":
            continue
        patch = tasks.parse_response((Path(responses) / f"{row['id']}.json").read_text())
        private = json.loads((ROOT / "private" / f"{row['id']}.json").read_text())
        faulty = {("W2", i) for i in private["indices"]}
        touched = {(e["param"], *e["index"]) for e in patch["edits"]}
        hits += bool(touched & faulty)
        copies += any({k: e.get(k) for k in EXAMPLE_EDIT} == EXAMPLE_EDIT for e in patch["edits"])
        edits += len(patch["edits"])
    return hits, copies, edits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scored", nargs="+", required=True, help="multitask/score.py --out folders")
    parser.add_argument("--responses", nargs="*", default=[], help="matching response folders for patch stats, - to skip one")
    parser.add_argument("--json", type=Path, help="also write the numbers here")
    args = parser.parse_args()

    groups = {
        "all": lambda r: True,
        "seen rules": lambda r: not r["heldout_rule"],
        "held-out rules": lambda r: r["heldout_rule"],
        "gaussian": lambda r: r["fault"] == "gaussian",
        "swap": lambda r: r["fault"] == "swap",
        "blackout": lambda r: r["fault"] == "blackout",
    }
    table = []
    first = None
    for k, folder in enumerate(args.scored):
        rows = [r for r in read_jsonl(Path(folder) / "scores.jsonl") if r["split"] == "test"]
        editor = next(m for m in rows[0]["models"] if m not in ("no_edit", "adamw"))
        methods = ([("no edit", "no_edit"), ("AdamW", "adamw")] if first is None else []) + [(editor, editor)]
        first = first or rows
        stats = patch_stats(rows, args.responses[k]) if k < len(args.responses) and args.responses[k] != "-" else None
        for label, method in methods:
            if method not in rows[0]["models"]:
                continue
            entry = {"method": label, "cases": len(rows)}
            if method == editor:
                entry["valid"] = sum(r["status"] == "valid" for r in rows)
                entry["qualified"] = sum(r["qualified"] for r in rows)
                if stats:
                    entry["hits_fault"], entry["copies_example"], entry["edits"] = stats
            for name, keep in groups.items():
                sub = [r for r in rows if keep(r)]
                entry[name] = {m: pooled(sub, method, m) for m in ("recovery", "preservation", "accuracy")}
                entry[name]["cases"] = len(sub)
            table.append(entry)

    print(f"{'method':<16} {'valid':>7} {'qual':>5} {'hits':>5} {'copy':>5} | "
          f"{'rec':>6} {'pres':>6} {'acc':>6} | {'seen acc':>8} {'held acc':>8} | "
          f"{'gauss':>6} {'swap':>6} {'black':>6}")
    for e in table:
        v = f"{e['valid']}/{e['cases']}" if "valid" in e else "--"
        q = str(e.get("qualified", "--"))
        h = str(e.get("hits_fault", "--"))
        c = str(e.get("copies_example", "--"))
        a = e["all"]
        print(f"{e['method']:<16} {v:>7} {q:>5} {h:>5} {c:>5} | {pct(a['recovery'])} {pct(a['preservation'])} "
              f"{pct(a['accuracy'])} | {pct(e['seen rules']['accuracy']):>8} {pct(e['held-out rules']['accuracy']):>8} | "
              f"{pct(e['gaussian']['accuracy'])} {pct(e['swap']['accuracy'])} {pct(e['blackout']['accuracy'])}")
    if args.json:
        args.json.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
