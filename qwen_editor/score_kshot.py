"""Score editor responses on the k-example prompts from build_kshot.py.

Each response file is <case>-k<k>.json (raw model text or a patch). Scoring uses the same
counts as multitask/score.py, plus exact repair and distance to the clean weights; an
invalid patch counts as no edit.

    python qwen_editor/score_kshot.py --index runs_hard/data/index.jsonl --responses runs_hard/base-test \
        --name base --out runs_hard/scored/base.jsonl
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines as B  # noqa: E402

tasks = B.tasks
ROOTS = {"multitask": B.ROOT, "multitask_hard": HERE.parent / "weight-space-distillation" / "multitask_hard"}


def score_row(job):
    row, responses, name = job
    import torch
    torch.set_num_threads(1)
    rec = {"id": row["case"], "rule": row["rule"], "n": row["n"], "_root": str(ROOTS[row["root"]]), "_k": row["k"]}
    case = B.load_case(rec)
    out = {k: row[k] for k in ("id", "case", "root", "k", "split", "fault", "heldout_rule", "rule", "n", "seed")}
    out["models"] = {"no_edit": B.score(case, case["altered"])}
    path = Path(responses) / f"{row['id']}.json"
    if not path.exists():
        out["status"] = "missing"
        out["models"][name] = out["models"]["no_edit"]
        return out
    text = path.read_text()
    try:
        raw = json.loads(text)
    except ValueError:
        raw = text
    try:
        patch = tasks.parse_response(raw)
        model = tasks.model_from_weights(tasks.apply_patch(case["weights"], patch))
        if not torch.isfinite(model(case["x"])).all():
            raise ValueError("nonfinite logits")
        out["status"] = "valid"
        out["edits"] = len(patch["edits"])
        out["models"][name] = B.score(case, model)
    except (ValueError, KeyError, TypeError) as error:
        out["status"] = f"invalid: {error}"
        out["models"][name] = out["models"]["no_edit"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--k", type=int, help="only score prompts with this many examples")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.index.read_text().splitlines()]
    rows = [r for r in rows if r["split"] == args.split and (args.k is None or r["k"] == args.k)]
    with Pool(args.workers) as pool:
        scored = pool.map(score_row, [(r, str(args.responses), args.name) for r in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in scored))
    valid = sum(r["status"] == "valid" for r in scored)
    missing = sum(r["status"] == "missing" for r in scored)
    print(f"{len(scored)} rows, {valid} valid, {missing} missing -> {args.out}")


if __name__ == "__main__":
    main()
