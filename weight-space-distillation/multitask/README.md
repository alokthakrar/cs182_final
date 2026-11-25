# Multi-task repair cases

The original experiment uses one Boolean rule on a 12-96-1 network. This folder generates the same kind of repair case across 10 rules and input sizes from 6 to 12 bits, 70 tasks in all. Prompts and patches use the same format as the parent folder.

## Status on 2026-11-24

No student has been trained on this data yet. What exists:

- **Cases.** 1,109 repair cases: 736 train, 120 val and 253 test. The rules `compare` and `cnf` appear only in test.
- **Teacher patches.** Claude Sonnet subagents, with numerical tools, patched 730 of the 736 training cases over three runs. They left 6 unanswered because no edit they trusted fit the five examples.
- **Scores.** Every patch is verified against the private answers. `outputs/scores.jsonl` has one row per case.

Teacher results on the 730 patched training cases:

| Fault | Cases | Qualified | Exact repair | Edited the altered weights |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 336 | 331 | 304 | 336 |
| Blackout | 118 | 106 | 76 | 73 |
| Swap | 276 | 243 | 137 | 14 |
| All | 730 | 680 | 517 | 423 |

"Qualified" means at least 50% recovery and 95% preservation on the qualification pool. "Exact repair" means every damaged input fixed and every correct input kept on both the qualification and test pools. On the test pool the teacher reached 98.9% accuracy, against 84.2% unedited and 72.1% for AdamW on the five examples. Three of the 730 patches left a network worse than not editing it.

### What to train on

| File in `outputs/` | Demos | Contents |
| --- | ---: | --- |
| `train_hybrid.jsonl` | 661 | Exact teacher repairs for gaussian and blackout faults (380), plus the oracle patch for every swap in the train split (281). Recommended. |
| `train_exact.jsonl` | 517 | Teacher patches that are exact repairs |
| `train.jsonl` | 680 | Teacher patches that qualify |
| oracle (see "Free labels") | 736 | The patch that undoes each planted fault, with a fixed one-line rationale |

Each row is `{"id", "messages"}` with one user turn (the prompt) and one assistant turn (`{"edits", "rationale"}`). `val_inputs.jsonl` (120) and `test_inputs.jsonl` (253) hold prompts only.

Three things to know about the teacher patches:

- **Swaps are mostly compensated, not undone.** The teacher found the swapped weights in 14 of 276 cases. Otherwise it found a different edit that restores most behaviour, and its rationale describes that edit. This is why the hybrid set uses the oracle patch for swaps.
- **Some patches edit a bias or first-layer weight.** 58 of 730 do, though every planted fault is in the output weights. 45 of those qualify and 15 are exact.
- **Some rationales are templated.** In the first two runs, three of the 19 workers (60 cases) wrote near-identical sentences with only the numbers changed. The third run's briefing asked workers not to, and none of its 19 workers did.

### Before a training run

- `../student/student.py` checks for a 96 by 12 first layer and rejects these prompts.
- `../../qwen_editor/train_sft.py` expects rows of `case_id`, `prompt` and `response`, so these files need converting.
- The prompt is still a flat list of weights, and the target puts the edits before the rationale. A layout with one row per hidden unit, and the rationale first, would likely suit a small student better. Patches refer to parameter and index, so prompts can be re-rendered without new teacher calls.

Run every command from `weight-space-distillation/`, with Python 3.11 or 3.12 and torch installed.

## Make the cases

```sh
python multitask/generate.py --seeds-per-task 5
```

This takes about 6 minutes on a laptop CPU and writes 746 cases: 373 train, 120 val and 253 test. Prompts go to `multitask/prompts/`, and clean weights and fault locations to `multitask/private/`.

To add training cases later without changing any existing case or split:

```sh
python multitask/generate.py --extra-train-seeds 3
```

This adds three more training seeds per task. It was run once, which took the train split from 373 to 736 cases.

- **Size.** The hidden width shrinks as the input grows (168 units at 6 bits, 96 at 12), so every network has 1,340 to 1,345 parameters and every prompt is about 12 KB.
- **Rules.** `tasks.py` lists the 10 rules. `xor_thresholds` at 12 bits is the original task.
- **Clean networks.** Each is fit on all 2^n inputs with the original 700-step settings. All 518 reached 98% accuracy.
- **Pools.** The inputs are split 25% fault calibration, 12.5% support (the five examples come from here), 25% qualification and 37.5% test. At 6 bits that is only 16, 8, 16 and 24 inputs, so single small cases are noisy.
- **Faults.** Gaussian, blackout and swap on the output weights, chosen for calibration damage closest to 20% and inside 5% to 40%. A usable fault must also break at least one support, qualification and test input.
- **Wider faults.** These networks are redundant, and one zeroed or swapped weight often breaks nothing. Blackout therefore widens to two then three units, and swap to two disjoint pairs, when the narrower fault has no usable candidate. Even so, 239 of 350 blackouts and 65 of 350 swaps were dropped in the first run. That run's set is 350 gaussian, 285 swap and 111 blackout.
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

`score.py` verifies each patch against the private data and writes the three training files described under "What to train on", plus `val_inputs.jsonl` and `test_inputs.jsonl`. `make` skips cases that already have a response, so it can be rerun for the next batch.

Each teacher run here gave a worker about 20 cases, a 12-minute limit and a 25-tool-call limit. Every worker finished inside both, in 2 to 9 minutes, at roughly 5,000 tokens per qualified pair.

Blindness is by instruction only: the teachers run on the same machine as `private/`.

## Free labels

The patch that undoes the planted fault needs no teacher:

```sh
python multitask/score.py --responses oracle --editor oracle --out multitask/outputs-oracle
```

This gives 736 training pairs in `outputs-oracle/train.jsonl` and is the cheap way to find how many pairs the student needs before paying for teacher calls.

## Score a student

```sh
python multitask/score.py --editor student --split test --responses runs/tuned-test --out scored/tuned-test
```

A response file can be a patch object or raw model text that ends with one. `../student/student.py` checks for a 96 by 12 first layer and will reject these prompts until that check is relaxed.
