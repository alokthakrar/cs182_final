# Multi-task repair cases

The original experiment uses one Boolean rule on a 12-96-1 network. This folder generates the same kind of repair case across 10 rules and input sizes from 6 to 12 bits, 70 tasks in all. Prompts and patches use the same format as the parent folder.

## Status on 2026-12-06

Qwen3.5-4B has been fine-tuned on these teacher patches and scored on the 253 test cases. Fine-tuning helps, but tuned AdamW and two simple rules beat the distilled editor on this benchmark:

| Method on the 253 test cases | Test accuracy |
| --- | ---: |
| No edit | 84.7% |
| Qwen3.5-4B before training | 86.5% |
| Qwen after SFT on 347 Sonnet patches | 89.0% |
| Same, best of 4 samples by fit to the five examples | 92.2% |
| AdamW on the five examples, tuned on the validation cases | 94.9% |
| Reset the output weight farthest from the median (uses no examples) | 95.3% |
| Search over single resets and swaps, scored on the five examples | 98.0% |
| Sonnet teacher with numerical tools | 98.4% |

The teacher row is from this folder (see "Teacher on the held-out test cases"). The other results and their write-ups are in `../../qwen_editor/results/`:

- `multitask-2026-11-24/`: the first Qwen runs on these cases.
- `review-2026-12-05/`: tuned AdamW, the two rules, and 95% intervals for every row above except the teacher's.
- `hard-2026-12-06/`: harder faults (sign flips, crossed wires), with zero or five examples.

`../../qwen_editor/STATUS.md` has the project status and open items.

What this folder holds:

- **Cases.** 1,109 repair cases: 736 train, 120 val and 253 test. The rules `compare` and `cnf` appear only in test.
- **Teacher patches.** Claude Sonnet subagents, with numerical tools, patched 730 of the 736 training cases over three runs. They left 6 unanswered because no edit they trusted fit the five examples. A fourth run patched all 253 test cases, to measure the teacher on held-out networks. Those patches are for scoring only: `score.py` writes training pairs from the train split alone.
- **Scores.** Every patch is verified against the private answers. `outputs/scores.jsonl` has one row per case.

Teacher results on the 730 patched training cases:

| Fault | Cases | Qualified | Exact repair | Edited the altered weights |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 336 | 331 | 304 | 336 |
| Blackout | 118 | 106 | 76 | 73 |
| Swap | 276 | 243 | 137 | 14 |
| All | 730 | 680 | 517 | 423 |

"Qualified" means at least 50% recovery and 95% preservation on the qualification pool. "Exact repair" means every damaged input fixed and every correct input kept on both the qualification and test pools. On the test pool of these training cases the teacher reached 98.9% accuracy, against 84.2% unedited and 72.1% for AdamW at the pilot's settings (learning rate 0.02, 20 steps). Those settings are too aggressive: tuned AdamW reaches 94.9% on the test cases. Three of the 730 patches left a network worse than not editing it.

### Teacher on the held-out test cases

On 2026-12-06 thirteen Sonnet workers patched the 253 test cases, with the same briefing and limits as the third training run. All 253 were answered, and 232 qualify.

| Method on the 253 test cases | Recovered | Preserved | Test accuracy [95% interval] | Teacher minus method |
| --- | ---: | ---: | ---: | ---: |
| Sonnet teacher | 95.2% | 98.9% | 98.4 [97.7, 99.0] | |
| Search: reset or swap | 90.1% | 99.4% | 98.0 [97.4, 98.6] | +0.4 [−0.2, +0.9] |
| Outlier reset | 74.4% | 99.1% | 95.3 [94.1, 96.5] | +3.0 [+1.9, +4.2] |
| AdamW, tuned | 78.2% | 97.9% | 94.9 [93.9, 95.8] | +3.5 [+2.8, +4.2] |
| Qwen, SFT, best of 4 | 51.1% | 99.6% | 92.2 [91.0, 93.4] | +6.2 [+4.9, +7.5] |
| Qwen, SFT on Sonnet patches | 32.0% | 99.3% | 89.0 [88.0, 90.1] | +9.4 [+8.1, +10.6] |

- **Teacher and search are level.** The 0.4-point difference is inside its interval. The teacher is clearly ahead of the outlier rule and tuned AdamW.
- **Teacher–student gap.** The student trained on this teacher's patches is 9.4 points behind it with greedy decoding, and 6.2 points behind with best of 4.
- **Unseen rules.** The teacher scores 98.0% on the 128 cases from `compare` and `cnf`, and 98.7% on the other 125.
- **By fault.** 99.1% on gaussian, 99.0% on blackout and 97.2% on swap. Search scores 99.8%, 96.8% and 96.7%.
- **It never restores the original values.** It edited exactly the altered weights in 156 of 253 cases, but always with an estimated value. Three patches left a network worse than not editing it.
- **Cost.** About 1.3M tokens for the run, roughly 5,000 per case, and 2.5 to 6 minutes per worker of about 20 cases. Search takes 15 ms per case.
- **What the teacher is.** Each worker writes and runs its own numerical code, so this row measures an agent that builds a search, not a model that reads weights. The workers were told to stay in their own folder; the private answers were on the same machine.

To reproduce the table from the stored scores:

```sh
python multitask/compare_teacher.py
```

The intervals use the same cluster bootstrap as `../../qwen_editor/review_stats.py`, and the script reproduces that folder's intervals for the other rows.

### What to train on

| File in `outputs/` | Demos | Contents |
| --- | ---: | --- |
| `train_hybrid.jsonl` | 661 | Exact teacher repairs for gaussian and blackout faults (380), plus the oracle patch for every swap in the train split (281) |
| `train_exact.jsonl` | 517 | Teacher patches that are exact repairs |
| `train.jsonl` | 680 | Teacher patches that qualify |
| oracle (see "Free labels") | 736 | The patch that undoes each planted fault, with a fixed one-line rationale |

Each row is `{"id", "messages"}` with one user turn (the prompt) and one assistant turn (`{"edits", "rationale"}`). `val_inputs.jsonl` (120) and `test_inputs.jsonl` (253) hold prompts only.

Only two of these have been trained on, and at an earlier size. The Qwen runs in `multitask-2026-11-24/` used `train.jsonl` when it held 347 pairs, from the first two teacher runs, and 373 oracle pairs. The two students were not clearly different: SFT on oracle patches scored 1.5 points below SFT on Sonnet patches, with a 95% interval of 3.0 below to level. No run has used the 680-pair `train.jsonl`, `train_exact.jsonl` or `train_hybrid.jsonl`.

Three things to know about the teacher patches:

- **Swaps are mostly compensated, not undone.** The teacher found the swapped weights in 14 of 276 cases. Otherwise it found a different edit that restores most behaviour, and its rationale describes that edit. This is why the hybrid set uses the oracle patch for swaps.
- **Some patches edit a bias or first-layer weight.** 58 of 730 do, though every planted fault is in the output weights. 45 of those qualify and 15 are exact.
- **Some rationales are templated.** In the first two runs, three of the 19 workers (60 cases) wrote near-identical sentences with only the numbers changed. The third run's briefing asked workers not to, and none of its 19 workers did.

### Training on these files

- `../../qwen_editor/train_sft.py` reads these rows as they are. The steps are under "Multi-task cases" in `../../qwen_editor/README.md`.
- `../student/student.py` checks for a 96 by 12 first layer and rejects these prompts.
- The prompt is a flat list of weights, and the target puts the edits before the rationale. A layout with one row per hidden unit, and the rationale first, has not been tried. Patches refer to parameter and index, so prompts can be re-rendered without new teacher calls.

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
