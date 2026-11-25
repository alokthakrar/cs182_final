"""Score blind repairs. Run python score.py [--limit N] after case generation."""
import argparse
import copy
import itertools
import json
from pathlib import Path

import torch
import pilot


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read(path):
    return json.loads(path.read_text())


def write_lines(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(compact(row) + "\n" for row in rows))
    tmp.replace(path)


def evaluate(root, records, pools, responses, editor):
    x = torch.tensor(list(itertools.product((0, 1), repeat=12)), dtype=torch.float32)
    y = ((x[:, :6].sum(1) >= 3) ^ (x[:, 6:].sum(1) >= 3)).float()
    ids = list(itertools.chain.from_iterable(pools.values()))
    if len(ids) != len(set(ids)) or any(i < 0 or i >= len(y) for i in ids):
        raise ValueError("Data pools overlap or contain an invalid input ID")
    outputs = {name: [] for name in ("scores", "train", "val_inputs", "test_inputs")}
    for rec in records:
        case = rec["id"]
        split = rec["split"]
        private = read(root / "private" / f"{case}.json")
        prompt_text = (root / "prompts" / f"{case}.json").read_text()
        prompt = json.loads(prompt_text)
        messages = [{"role": "user", "content": prompt_text}]
        support = private["support_ids"]
        if not set(support) <= set(pools["support"]) or len(support) != 5:
            raise ValueError(f"Invalid support for {case}")
        clean = pilot.model_from_weights(private["clean_weights"])
        altered = pilot.model_from_weights(prompt["checkpoint"])
        correct = lambda model: (pilot.logits(model, x) >= 0) == y.bool()
        cc, ac = correct(clean), correct(altered)
        row = {**rec, "qualified": False, "models": {}}
        def score(model):
            mc = correct(model)
            result = {}
            for pool in ("qualification", "test"):
                indices = torch.tensor(pools[pool])
                subsets = {"recovery": indices[cc[indices] & ~ac[indices]],
                           "preservation": indices[cc[indices] & ac[indices]], "accuracy": indices}
                result[pool] = {key: {"correct": int(mc[ix].sum()), "total": len(ix)}
                                for key, ix in subsets.items()}
            result["support_correct"] = int(mc[support].sum())
            result["changed_parameters"] = sum(int((a != b).sum()) for a, b in zip(model.parameters(), altered.parameters()))
            return result
        baseline = copy.deepcopy(altered)
        pilot.fit(baseline, x[support], y[support], **pilot.REPAIR_ARGS)
        row["models"].update(no_edit=score(altered), adamw=score(baseline), clean=score(clean))
        if split in ("val", "test"):
            outputs[split + "_inputs"].append({"id": case, "messages": messages})
        path = responses / f"{case}.json"
        row["status"] = "missing"
        if path.exists():
            try:
                patch = read(path)
                model = copy.deepcopy(altered)
                pilot.apply_patch(model, patch)
                token = {"edits": [{k: edit[k] for k in ("param","index","value")} for edit in patch["edits"]]}
                if isinstance(patch.get("rationale"), str):
                    token["rationale"] = patch["rationale"]
                if not torch.isfinite(pilot.logits(model, x)).all():
                    raise ValueError("Nonfinite model logits")
            except (ValueError, KeyError, TypeError, RuntimeError, OverflowError, IndexError) as error:
                row.update(status="invalid", error=str(error))
            else:
                row["status"] = "valid"
                row["models"][editor] = score(model)
                metrics = row["models"][editor]["qualification"]
                r, p = metrics["recovery"], metrics["preservation"]
                row["qualified"] = bool(r["total"] and p["total"] and
                                        2*r["correct"] >= r["total"] and
                                        100*p["correct"] >= 95*p["total"])
                if editor == "teacher" and split == "train" and row["qualified"]:
                    outputs["train"].append({"messages": messages + [{"role": "assistant", "content": compact(token)}]})
        if row["status"] == "invalid":
            row["models"][editor] = row["models"]["no_edit"]
        outputs["scores"].append(row)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--limit", type=int, help="Score first N manifest records")
    parser.add_argument("--out", type=Path, help="Default outputs/ or outputs-limit-N/")
    parser.add_argument("--responses", type=Path, help="Directory of raw <id>.json responses")
    parser.add_argument("--editor", choices=["teacher", "student"], default="teacher")
    parser.add_argument("--split", choices=["train", "val", "test"])
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    records = read(args.root / "private/manifest.json")
    for a,b in itertools.combinations(("train","val","test"),2):
        if {r["seed"] for r in records if r["split"]==a} & {r["seed"] for r in records if r["split"]==b}:
            raise ValueError("Checkpoint seeds cross case splits")
    torch.set_num_threads(1)
    if args.split:
        records = [r for r in records if r["split"] == args.split]
    outputs = evaluate(args.root, records[:args.limit], read(args.root / "private/pools.json"),
                       args.responses or args.root / "responses", args.editor)
    out = args.out or args.root / ("outputs" if args.limit is None else f"outputs-limit-{args.limit}")
    if args.out is None and (args.editor != "teacher" or args.split):
        out = out.with_name(out.name + "-" + args.editor + ("-" + args.split if args.split else ""))
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in outputs.items():
        write_lines(out / f"{key}.jsonl", rows)
    print(compact({key:len(rows) for key, rows in outputs.items()}))


if __name__ == "__main__":
    main()
