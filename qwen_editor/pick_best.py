"""Best-of-N: keep the sampled patch that fits the prompt's five labeled examples best.

Uses only what the editor is shown: the altered checkpoint and the five labeled
examples in the prompt. Ties go to fewer edits, then to the earlier sample.
Writes one <case_id>.json per case for multitask/score.py.

    python qwen_editor/pick_best.py --inputs runs_mt/oracle/test_inputs.jsonl \
        --samples runs_mt/sft-sonnet-bo8-test.*.jsonl --out runs_mt/sft-sonnet-bo8-test
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent / "weight-space-distillation" / "multitask"
sys.path.insert(0, str(ROOT))
import tasks  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def examples(prompt):
    rows = prompt["labeled_examples"]
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    y = torch.tensor([bool(r["y"]) for r in rows])
    return x, y


def fit(weights, patch, x, y):
    """Number of the five examples the patched model gets right, or None if the patch is invalid."""
    try:
        model = tasks.model_from_weights(tasks.apply_patch(weights, patch))
        with torch.no_grad():
            logits = model(x).squeeze(-1)
        if not torch.isfinite(logits).all():
            return None
        return int(((logits >= 0) == y).sum())
    except (ValueError, KeyError, TypeError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", required=True, help="val or test input rows from multitask/score.py")
    parser.add_argument("--samples", nargs="+", required=True, help="generate.py JSONL files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, help="only use samples 0..FIRST-1")
    args = parser.parse_args()

    prompts = {row["id"]: json.loads(row["messages"][0]["content"]) for row in read_jsonl(args.inputs)}
    attempts = defaultdict(list)
    for path in args.samples:
        for row in read_jsonl(path):
            if args.first is None or row["sample"] < args.first:
                attempts[row["case_id"]].append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    chosen_fit = defaultdict(int)
    for case, rows in attempts.items():
        prompt = prompts[case]
        x, y = examples(prompt)
        best = None
        for row in sorted(rows, key=lambda r: r["sample"]):
            try:
                patch = tasks.parse_response(row["response"])
            except ValueError:
                continue
            score = fit(prompt["checkpoint"], patch, x, y)
            if score is None:
                continue
            key = (score, -len(patch["edits"]))
            if best is None or key > best[0]:
                best = (key, row)
        row = best[1] if best else sorted(rows, key=lambda r: r["sample"])[0]
        chosen_fit[best[0][0] if best else "none"] += 1
        (args.out / f"{case}.json").write_text(row["response"], encoding="utf-8")
    print(f"{len(attempts)} cases; examples fit by the chosen patch: {dict(sorted(chosen_fit.items(), key=str))}")


if __name__ == "__main__":
    main()
