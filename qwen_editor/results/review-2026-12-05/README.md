# Reviewer follow-ups on the multi-task results (2026-12-05)

These runs use no GPU. They answer four review points about the distillation experiment (Section 4.3 of the report): error bars, loss curves, an untuned AdamW baseline, and whether the task is too easy. All numbers are on the same 253 held-out test cases.

## Main finding

Simple baselines beat the distilled Qwen editor on this benchmark.

| Method | Weights changed | Test accuracy, pooled [95% interval] |
| --- | ---: | ---: |
| No edit | 0 | 84.7 [83.7, 85.5] |
| AdamW, the paper's settings (learning rate 0.02, 20 steps) | all | 75.8 [73.8, 77.7] |
| AdamW, tuned on the validation cases (0.001, 50 steps) | all | 94.9 [93.9, 95.8] |
| AdamW, tuned, output layer only | up to 169 | 94.6 [93.4, 95.7] |
| AdamW, tuned, then all but the 6 largest changes undone | 6 | 88.4 [87.2, 89.7] |
| Heuristic: reset the output weight farthest from the median | 1 | 95.3 [94.1, 96.5] |
| Search: best single reset or swap by fit to the five examples | 1 or 2 | 98.0 [97.4, 98.6] |
| Qwen3.5-4B before training | up to 6 | 86.5 [85.1, 87.8] |
| Qwen, SFT on Sonnet patches | 1 to 3 | 89.0 [88.0, 90.1] |
| Qwen, SFT, best of 4 | 1 to 3 | 92.2 [91.0, 93.4] |
| Qwen, SFT on oracle patches | 1 to 3 | 87.5 [86.0, 89.1] |

What this means for the report:

- The paper's AdamW result came from a learning rate that is too high. Settings between 0.001 and 0.003, run for 10 to 100 steps, all reach 93% to 95% on the validation cases (`adamw-sweep-val.json`). Tuned AdamW beats the best Qwen editor by 2.7 points [1.1, 4.3].
- When the edit size is held to 6 weights, the editor wins: best of 4 beats 6-weight AdamW by 3.7 points [1.9, 5.6].
- The task is too easy for an editor that can read the weights. Gaussian faults add noise with standard deviation 8 to one output weight, so that weight stands out. The outlier heuristic finds it in all 126 Gaussian test cases without using the five examples. The student has learned a weaker version of this rule.
- The SFT gains are real but small: +2.5 points [1.0, 4.1] over the base model, and +3.2 [2.2, 4.3] more from best of 4. SFT on oracle patches is not clearly different from SFT on Sonnet patches (−1.5 [−3.0, 0.0]).

## Files

- `bootstrap.md` and `bootstrap.json`: every method with recovery, preservation, pooled accuracy and per-case mean accuracy, each with a 95% interval; paired differences; and per-case accuracy by input size.
- `accuracy_ci.pdf` / `.png`: accuracy with intervals for every method.
- `loss_curves.pdf` / `.png`: training loss and token accuracy for both SFT runs. The oracle run's loss is lower partly because its rationale is one fixed sentence, so the two curves are not directly comparable. No validation loss was logged, since the validation cases have no teacher patches; it needs a GPU rerun with `--eval-data`.
- `baselines-test.jsonl`: per-case scores for every AdamW variant and both heuristics, in the same format as `multitask/score.py`.
- `adamw-sweep-val.json`: the full AdamW grid on the 120 validation cases and the setting chosen for each variant.
- `heuristic-patches-test.jsonl`: the patch each heuristic wrote for each test case.

## Method notes

- **Intervals:** a cluster bootstrap with 10,000 draws. The 126 test networks are resampled with replacement, and all fault cases of a network stay together. The faults planted in one network are not independent.
- **AdamW sweep:**
  - Learning rates: 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2 and 1e-1.
  - Steps: 1, 2, 5, 10, 20, 50, 100 and 200, plus "stop at the first step where all five examples are right".
  - Weight decay: 0.01.
  - The setting with the best pooled accuracy on the validation cases was used on test. Test labels were not used to choose.
  - The 6-weight variants run AdamW, then undo every change except the 6 largest in absolute size.
- **Heuristics:**
  - Both use only what the editor's prompt shows: the altered weights and the five labeled examples.
  - The search tries every reset of one output weight to the median and every swap of two output weights, plus no edit.
  - It keeps the candidate that classifies the most examples correctly. Ties go to fewer changed weights, then to the smallest change.
  - Both heuristics assume the fault is in the output weights. The student learned that too, from its training data.
- **By input size:** the student does worse on 9- to 12-bit networks (about 89% per case after SFT) than on 6- to 8-bit ones (about 94%). The other methods stay roughly level.

## Reproduce

```bash
python qwen_editor/baselines.py sweep --out runs_review/adamw_sweep.json
```

```bash
python qwen_editor/baselines.py test --sweep runs_review/adamw_sweep.json --out runs_review/baselines
```

```bash
python qwen_editor/review_stats.py --out qwen_editor/results/review-2026-12-05
```

The first two commands take about 20 seconds on a laptop. `review_stats.py` reads the Qwen scores from `../multitask-2026-11-24/scores/` and the baseline scores from this folder.
