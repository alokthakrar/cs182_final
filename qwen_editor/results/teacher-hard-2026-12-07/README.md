# Sonnet teacher on the harder faults, with five and with zero examples (2026-12-07)

The teacher that produced the training patches is a Claude Sonnet agent that writes and runs its own numerical code. This folder measures it on the harder faults of `hard-2026-12-06` (sign flips and crossed wires), to find the ceiling for an editor distilled from it.

**Bottom line.** With five examples the teacher is level with the simple search. With no examples it barely improves on leaving the network alone, and it is below the one-line outlier rule.

## Five examples: 541 sparse-fault test cases

These are the 253 original-fault test cases (patched in `weight-space-distillation/multitask`) and the 288 harder-fault test cases patched here.

| Method | Accuracy [95% interval] | Exact repairs | Teacher minus method |
| --- | ---: | ---: | ---: |
| No edit | 87.4 [86.6, 88.1] | 0 | +10.1 [+9.3, +10.9] |
| Qwen after SFT | 90.2 [88.8, 91.5] | 19 | +7.3 [+5.9, +8.7] |
| Outlier reset | 94.0 [92.8, 95.2] | 0 | +3.5 [+2.2, +4.8] |
| Qwen after SFT, best of 8 | 94.9 [93.8, 95.8] | 38 | +2.7 [+1.8, +3.6] |
| AdamW, tuned | 95.4 [94.4, 96.3] | 0 | +2.2 [+1.5, +2.9] |
| Search: reset or swap | 97.5 [96.8, 98.1] | 4 | +0.0 [−0.5, +0.5] |
| Sonnet teacher | 97.5 [97.0, 98.1] | 15 | |
| Greedy search, told the fault type | 97.9 [97.5, 98.3] | 79 | −0.4 [−0.9, +0.2] |

Accuracy by fault family:

| Method | gaussian | blackout | swap | sign_w2 | sign_w1 | swap_w1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sonnet teacher | 99.1 | 99.0 | 97.2 | 98.5 | 95.4 | 96.0 |
| Search: reset or swap | 99.8 | 96.8 | 96.7 | 96.4 | 98.1 | 96.4 |
| Greedy search, told the fault type | 99.8 | 96.9 | 95.9 | 98.8 | 98.1 | 96.5 |
| AdamW, tuned | 93.0 | 97.6 | 95.5 | 96.2 | 96.4 | 94.2 |
| Qwen after SFT, best of 8 | 97.9 | 95.2 | 92.9 | 94.9 | 94.3 | 93.3 |

- **The teacher and the search are level.** The difference is 0.0 points, with an interval of half a point either way.
- **The teacher is ahead of tuned AdamW and of the trained Qwen editor,** by 2.2 and 2.7 points.
- **It is weakest on first-layer sign flips** (95.4%, against 98.1% for both searches) and strongest on output-weight faults.
- **Coverage.** It answered 535 of the 541 cases. The 6 it left unanswered count as no edit. On the 288 harder-fault cases alone it scores 96.8%, against 90.0% unedited.

## Zero examples: 288 harder-fault test cases

The prompt holds only the weights. The teacher was not told what kind of alteration to expect.

| Method | Accuracy [95% interval] | sign_w2 | sign_w1 | swap_w1 | Recovered | Preserved | Teacher minus method |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No edit | 90.0 [89.1, 90.8] | 88.7 | 89.5 | 93.5 | 0.0% | 100.0% | +1.2 [+0.5, +2.0] |
| Qwen before training | 90.5 [89.5, 91.3] | 89.6 | 89.9 | 93.4 | 6.7% | 99.8% | +0.7 [−0.0, +1.5] |
| Sonnet teacher | 91.2 [90.1, 92.3] | 90.3 | 91.0 | 93.5 | 15.7% | 99.6% | |
| Qwen after SFT | 91.4 [89.9, 92.8] | 91.5 | 90.9 | 92.1 | 35.8% | 97.5% | −0.2 [−1.4, +1.1] |
| Outlier reset | 92.8 [91.4, 94.2] | 91.2 | 93.6 | 94.5 | 45.1% | 98.1% | −1.6 [−3.2, −0.2] |

AdamW and both searches cannot act without examples, so they score the same as no edit.

- **The teacher mostly declined to edit.** Of 288 cases it edited 93, returned an empty patch for 174, and left 21 unanswered. Workers reported that they could not tell an altered weight from the network's normal structure.
- **When it did edit, it was usually right.** Of the 93 edited cases, 54 improved, 21 got worse and 18 were unchanged. On those cases accuracy rose from 90.7% to 94.7%.
- **It is level with the trained Qwen editor and below the outlier rule.** The outlier rule edits every case and recovers three times as many broken predictions, at a small cost in preservation.
- **No method gets far.** The best zero-example result on these faults is 92.8%, from 90.0% unedited. Reading the weights alone does not locate a sign flip or a crossed wire reliably, for the teacher, the student or the rule.

This matters for the report's open question. The zero-example setting was the one place a weight-reading editor might have had an opening, because gradient descent and search cannot act there. A tool-using teacher does not find that opening on these faults, so a student distilled from it will not either.

## Method

- **Workers.** 16 Sonnet workers per condition, about 18 cases each, with a 12-minute and 25-tool-call limit. No worker saw two faults of the same network.
- **Briefing.** The five-example briefing is the one used for the original faults. The zero-example briefing drops the examples and says an empty patch is allowed when nothing justifies a change.
- **Budget use.** One five-example worker ran out of time with 5 cases unanswered. One zero-example worker stopped after 5 of 18 cases.
- **Cost.** About 1.5M tokens for the five-example run and 1.9M for the zero-example run.
- **Blindness.** By instruction only. The private answers were on the same machine.
- **Same cases as the stored results.** The harder-fault cases were rebuilt with `hard_faults.py`. All 403 test cases have the same ids and the same unedited accuracy as the stored baseline scores.
- **Intervals.** The cluster bootstrap used in `review-2026-12-05`, with 10,000 draws. `compare_teacher_kshot.py` reproduces the stored numbers for every other row.

## Not run

- **Zero examples on the original faults.** So there is no 541-case zero-example number for the teacher.
- **The dense-noise control.**

## Files

- `responses-k5/` and `responses-k0/`: the teacher's patches for the harder faults, named `<case>-k<k>.json`. The original-fault patches are in `weight-space-distillation/multitask/responses/`.
- `scores/teacher-k5.jsonl` and `scores/teacher-k0.jsonl`: per-case scores from `score_kshot.py`.
- `tables.md`: the full tables as printed, with recovery, preservation and paired case counts.

## Reproduce

The tables come from the stored scores:

```bash
python qwen_editor/compare_teacher_kshot.py --teacher 5=qwen_editor/results/teacher-hard-2026-12-07/scores/teacher-k5.jsonl 0=qwen_editor/results/teacher-hard-2026-12-07/scores/teacher-k0.jsonl
```

To rescore the patches, build the cases and prompts first:

```bash
python qwen_editor/hard_faults.py --out weight-space-distillation/multitask_hard
```

```bash
python qwen_editor/build_kshot.py --out runs_hard/data
```

Then put the patches in one folder per k and run `score_kshot.py --name teacher` on each. For k = 5, also copy each original-fault patch from `multitask/responses/<case>.json` to `<case>-k5.json`.

`teacher_batches.py` makes the worker folders for a new teacher run and collects the patches.
