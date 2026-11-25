# Multi-task repair cases

The original experiment uses one Boolean rule on a 12-96-1 network. This folder generates the same kind of repair case across 10 rules and input sizes from 6 to 12 bits, 70 tasks in all. Prompts and patches use the same format as the parent folder.

Run every command from `weight-space-distillation/`, with Python 3.11 or 3.12 and torch installed.

## Make the cases

```sh
python multitask/generate.py --seeds-per-task 5
```

This takes about 6 minutes on a laptop CPU and writes 746 cases: 373 train, 120 val and 253 test. Prompts go to `multitask/prompts/`, and clean weights and fault locations to `multitask/private/`.

- **Size.** The hidden width shrinks as the input grows (168 units at 6 bits, 96 at 12), so every network has 1,340 to 1,345 parameters and every prompt is about 12 KB.
- **Rules.** `tasks.py` lists the 10 rules. `xor_thresholds` at 12 bits is the original task.
- **Clean networks.** Each is fit on all 2^n inputs with the original 700-step settings. All 350 reached 98% accuracy.
- **Pools.** The inputs are split 25% fault calibration, 12.5% support (the five examples come from here), 25% qualification and 37.5% test. At 6 bits that is only 16, 8, 16 and 24 inputs, so single small cases are noisy.
- **Faults.** Gaussian, blackout and swap on the output weights, chosen for calibration damage closest to 20% and inside 5% to 40%. A usable fault must also break at least one support, qualification and test input.
- **Wider faults.** These networks are redundant, and one zeroed or swapped weight often breaks nothing. Blackout therefore widens to two then three units, and swap to two disjoint pairs, when the narrower fault has no usable candidate. Even so, 239 of 350 blackouts and 65 of 350 swaps were dropped. The set is 350 gaussian, 285 swap and 111 blackout.
- **Splits.** Every case of the rules `compare` and `cnf` is test, so those rules are never seen in training. For the other rules, each task's last seed is test, the one before is val, and the first three are train.

## Collect teacher patches

```sh
python multitask/batches.py make --split train --workers 6 --per-worker 20 --out /tmp/teach
```

Each worker folder holds only that worker's prompts and an empty `responses/`. No worker gets two faults of the same network, because comparing them would reveal both. Give each folder to one teacher agent, then:

```sh
python multitask/batches.py collect --out /tmp/teach
python multitask/score.py
```

`score.py` verifies each patch against the private data and writes `multitask/outputs/train.jsonl` with the pairs that qualify (at least 50% recovery and 95% preservation on the qualification pool), plus `val_inputs.jsonl` and `test_inputs.jsonl`. `make` skips cases that already have a response, so it can be rerun for the next batch.

Blindness is by instruction only: the teachers run on the same machine as `private/`.

## Free labels

The patch that undoes the planted fault needs no teacher:

```sh
python multitask/score.py --responses oracle --editor oracle --out multitask/outputs-oracle
```

This gives 373 training pairs and is the cheap way to find how many pairs the student needs before paying for teacher calls.

## Score a student

```sh
python multitask/score.py --editor student --split test --responses runs/tuned-test --out scored/tuned-test
```

A response file can be a patch object or raw model text that ends with one. `../student/student.py` checks for a 96 by 12 first layer and will reject these prompts until that check is relaxed.
