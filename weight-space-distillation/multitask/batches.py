"""Hand unanswered cases to teacher workers, and collect what they return.

Each worker gets a folder holding only its own prompts. A worker never gets two
faults of the same network, because comparing two altered copies of one
checkpoint would reveal both faults.

    python multitask/batches.py make --split train --workers 6 --per-worker 20 --out /tmp/teach
    python multitask/batches.py collect --out /tmp/teach
"""
import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks  # noqa: E402


def make(args):
    if args.workers < 3:
        raise SystemExit("need at least three workers to keep one network's three faults apart")
    manifest = json.loads((args.root / "private/manifest.json").read_text())
    done = {p.stem for p in (args.root / "responses").glob("*.json")}
    networks = defaultdict(list)
    for row in manifest:
        if row["split"] == args.split and row["id"] not in done:
            networks[(row["rule"], row["n"], row["seed"])].append(row["id"])
    order = sorted(networks)
    random.Random(args.seed).shuffle(order)
    batches = [[] for _ in range(args.workers)]
    for k, net in enumerate(order):
        slots = [w for w in range(args.workers) if len(batches[w]) < args.per_worker]
        slots = slots[k % len(slots):] + slots[:k % len(slots)] if slots else []
        for case, worker in zip(networks[net], slots):
            batches[worker].append(case)
    for worker, cases in enumerate(batches):
        folder = args.out / f"worker_{worker:02d}"
        (folder / "prompts").mkdir(parents=True, exist_ok=True)
        (folder / "responses").mkdir(exist_ok=True)
        for case in cases:
            shutil.copy(args.root / "prompts" / f"{case}.json", folder / "prompts" / f"{case}.json")
        print(f"{folder}: {len(cases)} cases")
    left = sum(len(v) for v in networks.values()) - sum(len(b) for b in batches)
    print(f"{left} unanswered {args.split} cases not assigned")


def collect(args):
    (args.root / "responses").mkdir(exist_ok=True)
    copied = bad = 0
    for path in sorted(args.out.glob("worker_*/responses/*.json")):
        try:
            tasks.parse_response(json.loads(path.read_text()))
        except ValueError:
            bad += 1
            print(f"not a patch, left behind: {path}")
            continue
        shutil.copy(path, args.root / "responses" / path.name)
        copied += 1
    print(f"copied {copied} responses to {args.root / 'responses'}, {bad} unreadable")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["make", "collect"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, required=True, help="folder for the worker folders")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--per-worker", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    make(args) if args.mode == "make" else collect(args)


if __name__ == "__main__":
    main()
