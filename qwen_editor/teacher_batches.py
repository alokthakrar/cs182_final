"""Hand k-example test prompts from build_kshot.py to teacher workers, and collect their patches.

make writes one folder per worker with prompts/<id>.json (the id is <case>-k<k>) and an empty
responses/. No worker gets two faults of the same network, because comparing two altered copies
of one checkpoint would reveal both faults. collect copies the patches into one folder that
score_kshot.py reads.

    python qwen_editor/teacher_batches.py make --data runs_hard/data --k 0 --root multitask_hard \
        --faults sign_w2 sign_w1 swap_w1 --out /tmp/teach-k0
    python qwen_editor/teacher_batches.py collect --out /tmp/teach-k0 --to runs_hard/teacher-k0
"""
import argparse
import json
import math
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as B  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def make(args):
    index = [r for r in read_jsonl(args.data / "index.jsonl")
             if r["split"] == args.split and r["k"] == args.k and r["root"] == args.root
             and (not args.faults or r["fault"] in args.faults)]
    prompts = {r["id"]: r["messages"][0]["content"] for r in read_jsonl(args.data / f"{args.split}_inputs.jsonl")}
    networks = defaultdict(list)
    for row in index:
        networks[(row["rule"], row["n"], row["seed"])].append(row["id"])
    widest = max(len(ids) for ids in networks.values())
    workers = args.workers or max(widest, math.ceil(len(index) / args.per_worker) + 1)
    if workers < widest:
        raise SystemExit(f"need at least {widest} workers to keep one network's faults apart")
    order = sorted(networks)
    random.Random(args.seed).shuffle(order)
    batches = [[] for _ in range(workers)]
    for k, net in enumerate(order):
        slots = [w for w in range(workers) if len(batches[w]) < args.per_worker]
        slots = slots[k % len(slots):] + slots[:k % len(slots)] if slots else []
        for case, worker in zip(networks[net], slots):
            batches[worker].append(case)
    for worker, cases in enumerate(batches):
        folder = args.out / f"worker_{worker:02d}"
        (folder / "prompts").mkdir(parents=True, exist_ok=True)
        (folder / "responses").mkdir(exist_ok=True)
        for case in cases:
            (folder / "prompts" / f"{case}.json").write_text(prompts[case])
    left = len(index) - sum(len(b) for b in batches)
    print(f"{len(index)} prompts with k={args.k} in {workers} worker folders under {args.out}; {left} not assigned")


def collect(args):
    args.to.mkdir(parents=True, exist_ok=True)
    copied = bad = 0
    for path in sorted(args.out.glob("worker_*/responses/*.json")):
        try:
            B.tasks.parse_response(json.loads(path.read_text()))
        except ValueError:
            bad += 1
            print(f"not a patch, left behind: {path}")
            continue
        shutil.copy(path, args.to / path.name)
        copied += 1
    print(f"copied {copied} responses to {args.to}, {bad} unreadable")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["make", "collect"])
    parser.add_argument("--out", type=Path, required=True, help="folder for the worker folders")
    parser.add_argument("--data", type=Path, help="make: the build_kshot.py output folder")
    parser.add_argument("--k", type=int, default=5, help="make: number of labeled examples in the prompts")
    parser.add_argument("--root", default="multitask_hard", choices=["multitask", "multitask_hard"])
    parser.add_argument("--faults", nargs="*", help="make: only these fault families")
    parser.add_argument("--split", default="test")
    parser.add_argument("--workers", type=int, help="make: default is enough for --per-worker cases each")
    parser.add_argument("--per-worker", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--to", type=Path, help="collect: folder for the patches")
    args = parser.parse_args()
    make(args) if args.mode == "make" else collect(args)


if __name__ == "__main__":
    main()
