"""Build editor prompts that show k labeled examples (k = 0 or 5 by default), with oracle targets.

Cases come from two folders on the same clean networks: the original multi-task cases
(gaussian, blackout and swap faults on output weights) and the hard cases from
hard_faults.py (sign flips and crossed wires, plus a dense-noise control). A k-example
prompt keeps the first k of the case's five examples, the first broken one first, and says
how many examples it gives. k = 5 reproduces the original prompt exactly.

Training targets are oracle patches: the clean values of the altered weights. Rows are
chat JSONL, the format train_sft.py and generate.py read; ids are <case>-k<k>.

    python qwen_editor/build_kshot.py --out runs_hard/data
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WSD = HERE.parent / "weight-space-distillation"
sys.path.insert(0, str(WSD / "multitask"))
sys.path.insert(0, str(HERE))
import tasks  # noqa: E402
from baselines import k_subset  # noqa: E402

ROOTS = {"multitask": WSD / "multitask", "multitask_hard": WSD / "multitask_hard"}
SPARSE = {"gaussian", "blackout", "swap", "sign_w2", "sign_w1", "swap_w1"}
WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def instructions(k):
    if k == 5:
        return tasks.INSTRUCTIONS
    if k == 0:
        return (tasks.INSTRUCTIONS
                .replace("using only the supplied checkpoint and five labeled examples",
                         "using only the supplied checkpoint; no labeled examples are given")
                .replace("using these tensors and examples only", "using these tensors only"))
    noun = "example" if k == 1 else "examples"
    return tasks.INSTRUCTIONS.replace("five labeled examples", f"{WORDS[k]} labeled {noun}")


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def oracle(root_name, private):
    if root_name == "multitask_hard":
        patch = private.get("oracle_patch")
        return {"edits": patch["edits"]} if patch else None
    return {"edits": [{"param": "W2", "index": [i], "value": private["clean_weights"]["W2"][i]}
                      for i in private["indices"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ks", type=int, nargs="+", default=[0, 5])
    parser.add_argument("--val-per-k", type=int, default=60, help="validation rows per k for the eval loss")
    parser.add_argument("--seed", type=int, default=182)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    files = {name: [] for name in ("train", "val", "test")}
    index = []
    cache = {}
    for root_name, root in ROOTS.items():
        for rec in json.loads((root / "private" / "manifest.json").read_text()):
            private = json.loads((root / "private" / f"{rec['id']}.json").read_text())
            prompt = json.loads((root / "prompts" / f"{rec['id']}.json").read_text())
            target = oracle(root_name, private)
            if rec["split"] in ("train", "val") and (rec["fault"] not in SPARSE or target is None):
                continue
            key = (rec["rule"], rec["n"])
            if key not in cache:
                x = tasks.inputs(rec["n"])
                cache[key] = (x, tasks.labels(rec["rule"], x))
            x, y = cache[key]
            right = tasks.correct(tasks.model_from_weights(prompt["checkpoint"]), x, y)
            for k in args.ks:
                keep = list(range(5)) if k == 5 else k_subset(private["support_ids"], right, k)
                # same serialization as multitask/generate.py, so k = 5 is the original prompt byte for byte
                content = json.dumps({"instructions": instructions(k), "checkpoint": prompt["checkpoint"],
                                      "labeled_examples": [prompt["labeled_examples"][i] for i in keep]},
                                     separators=(",", ":")) + "\n"
                if k == 5:
                    assert content == (root / "prompts" / f"{rec['id']}.json").read_text(), rec["id"]
                row_id = f"{rec['id']}-k{k}"
                messages = [{"role": "user", "content": content}]
                if rec["split"] != "test" and target is not None:
                    messages.append({"role": "assistant", "content": compact(target)})
                files[rec["split"]].append({"id": row_id, "messages": messages})
                index.append({"id": row_id, "case": rec["id"], "root": root_name, "k": k, "split": rec["split"],
                              "fault": rec["fault"], "heldout_rule": rec["heldout_rule"], "rule": rec["rule"],
                              "n": rec["n"], "seed": rec["seed"], "has_oracle": target is not None})
    rng.shuffle(files["train"])
    val = []
    for k in args.ks:
        rows = [r for r in files["val"] if r["id"].endswith(f"-k{k}")]
        rng.shuffle(rows)
        val += rows[: args.val_per_k]
    (args.out / "train.jsonl").write_text("".join(compact(r) + "\n" for r in files["train"]))
    (args.out / "val_loss.jsonl").write_text("".join(compact(r) + "\n" for r in val))
    (args.out / "test_inputs.jsonl").write_text("".join(compact(r) + "\n" for r in files["test"]))
    (args.out / "index.jsonl").write_text("".join(compact(r) + "\n" for r in index))
    counts = {}
    for r in index:
        counts.setdefault((r["split"], r["k"]), 0)
        counts[(r["split"], r["k"])] += 1
    print({f"{s}/k{k}": c for (s, k), c in sorted(counts.items())})
    print(f"train rows {len(files['train'])}, val-loss rows {len(val)}, test rows {len(files['test'])}")


if __name__ == "__main__":
    main()
