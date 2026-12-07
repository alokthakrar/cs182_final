# AdamW limited to six weights, tuned properly (2026-12-06, harder faults added 2026-12-07)

**Bottom line.** Gradient descent limited to six changed weights reaches 97.9% on the 253 test cases. That is level with the reset-or-swap search and 5.8 points above the best Qwen editor. The 88.4% reported earlier for "AdamW, tuned, 6 weights" came from how the six-weight limit was applied, not from the limit itself.

This removes the one comparison the trained editor was winning. The earlier result was that the editor beats gradient descent when the edit size is matched.

The same holds with the harder faults included. On all 541 sparse-fault test cases the six-weight method scores 97.6%, level with both searches and the Sonnet teacher, and 2.7 points above Qwen best of 8.

## Why rerun it

`baselines.py` limits AdamW to six weights by optimising every weight and then undoing all but the six largest changes. Two things made that baseline weak:

- **Its best setting was at the corner of the grid** (learning rate 0.1, 200 steps), so it was never shown to be at its best.
- **The six kept weights were tuned jointly with 1,339 others.** Undoing the others leaves the six at values that no longer fit.

`sparse_adamw.py` widens the grid and adds three ways to keep the limit during optimisation.

| Variant | What it does |
| --- | --- |
| `posthoc` | The `baselines.py` method on the wider grid |
| `iht` | After every step, undo all but the six largest changes so far |
| `refit` | `posthoc`, then keep optimising only those six weights for the same number of steps |
| `gradsel` | Optimise only the six weights with the largest loss gradient at the start |

Every variant sees the case's five labeled examples and the altered weights, and nothing else.

## Results on the 253 test cases

| Method | Weights changed | Recovered | Preserved | Test accuracy [95% interval] | Qwen best of 4 minus method |
| --- | ---: | ---: | ---: | ---: | ---: |
| No edit | 0 | 0.0% | 100.0% | 84.7 [83.7, 85.5] | +7.5 [+5.9, +9.2] |
| AdamW, tuned, every weight | all | 78.2% | 97.9% | 94.9 [93.9, 95.8] | −2.7 [−4.3, −1.1] |
| 6 weights, `baselines.py` (old grid) | 6 | 32.5% | 98.6% | 88.4 [87.2, 89.7] | +3.7 [+1.9, +5.6] |
| 6 weights, `posthoc` | 6 | 60.0% | 97.5% | 91.8 [90.3, 93.1] | +0.4 [−1.4, +2.2] |
| 6 weights, `refit` | 6 | 86.1% | 95.7% | 94.2 [92.3, 95.7] | −2.1 [−4.1, +0.3] |
| 6 weights, `iht` | 6 | 82.3% | 98.5% | 96.0 [94.9, 97.0] | −3.8 [−5.6, −2.0] |
| 6 weights, `gradsel` | 6 | 92.1% | 99.0% | **97.9** [97.0, 98.6] | −5.8 [−7.2, −4.2] |
| Search: reset or swap | 1 to 2 | 90.1% | 99.4% | 98.0 [97.4, 98.6] | −5.8 [−7.2, −4.5] |
| Qwen, SFT on Sonnet patches | 1 to 3 | 32.0% | 99.3% | 89.0 [88.0, 90.1] | +3.2 [+2.2, +4.3] |
| Qwen, SFT, best of 4 | 1 to 3 | 51.1% | 99.6% | 92.2 [91.0, 93.4] | |

`gradsel` had the best validation accuracy of the four (98.2%), so it is the variant to quote. Its paired differences on the test cases:

| `gradsel` minus | Difference [95% interval] | Cases better / worse |
| --- | ---: | ---: |
| Search: reset or swap | −0.1 [−0.6, +0.4] | 62 / 75 |
| Sonnet teacher | −0.4 [−1.0, +0.1] | 36 / 85 |
| AdamW, tuned, every weight | +3.0 [+2.5, +3.6] | 161 / 24 |
| Qwen, SFT, best of 4 | +5.8 [+4.2, +7.2] | 141 / 34 |
| 6 weights, `baselines.py` (old grid) | +9.5 [+8.4, +10.5] | 228 / 12 |

What this means for the report:

- **The matched-edit-size claim no longer holds.** With six weights, gradient descent beats the editor by 5.8 points, and even the wider-grid `posthoc` variant is level with it.
- **Six weights beat every weight.** `gradsel` is 3.0 points above AdamW on all 1,345 weights. On these sparse faults the limit helps gradient descent.
- **It holds on unseen rules.** `gradsel` scores 98.0% on the 128 cases from the two held-out rules and 97.8% on the rest.
- **By fault.** 98.8% on gaussian, 99.1% on blackout and 96.4% on swap.
- **It never restores the original weights.** None of the four variants repairs a case exactly (0 of 253 each).

## All 541 sparse faults, and the dense control

The same four variants were tuned and run on the harder faults of `hard-2026-12-06` (sign flips and crossed wires). The table pools the 253 original-fault and 288 harder-fault test cases, each with the setting chosen on its own validation cases. `table-541.md` has every row and column.

| Method, five examples, 541 test cases | Accuracy [95% interval] | Exact repairs | `gradsel` minus method |
| --- | ---: | ---: | ---: |
| AdamW, tuned, 6 weights (old method) | 89.8 [88.9, 90.7] | 0 | +7.8 [+7.1, +8.5] |
| Qwen after SFT | 90.2 [88.8, 91.5] | 19 | +7.4 [+6.2, +8.6] |
| 6 weights, `posthoc` | 92.6 [91.5, 93.5] | 0 | +5.0 [+4.3, +5.8] |
| 6 weights, `refit` | 92.8 [91.3, 94.0] | 0 | +4.8 [+3.8, +5.9] |
| Qwen after SFT, best of 8 | 94.9 [93.8, 95.8] | 38 | +2.7 [+2.0, +3.6] |
| AdamW, tuned, every weight | 95.4 [94.4, 96.3] | 0 | +2.2 [+1.8, +2.7] |
| 6 weights, `iht` | 96.5 [95.5, 97.4] | 0 | +1.1 [+0.6, +1.6] |
| Search: reset or swap | 97.5 [96.8, 98.1] | 4 | +0.1 [−0.3, +0.5] |
| Sonnet teacher | 97.5 [97.0, 98.1] | 15 | +0.1 [−0.4, +0.6] |
| 6 weights, `gradsel` | **97.6** [96.8, 98.3] | 0 | |
| Greedy search, told the fault type | 97.9 [97.5, 98.3] | 79 | −0.3 [−0.9, +0.3] |

- **Four methods are level at the top.** `gradsel`, the two searches and the teacher are within half a point of each other, and no paired interval excludes zero.
- **By fault family, `gradsel` scores** 98.8% on gaussian, 99.1% on blackout, 96.4% on swap, 97.6% on output sign flips, 98.0% on first-layer sign flips and 95.5% on crossed wires.
- **One setting works for both fault sets.** The setting chosen on the original faults (learning rate 0.03, 100 steps) scores 97.7% on the harder faults' validation cases, against 97.9% for the best setting there (0.003, 500 steps).
- **The dense control.** On the 115 dense-noise test cases, `gradsel` scores 98.1% while changing six weights, against 87.3% unedited. The stored result for AdamW on every weight is 98.9%. Six weights cannot undo noise on 1,345, so this is compensation, but it means the dense control no longer separates sparse methods from dense ones on accuracy.

## Chosen settings

Each variant's setting is the one with the best pooled accuracy on the 120 validation cases. Test labels were not used.

| Variant | Learning rate | Weight decay | Steps | Validation accuracy | Position in the grid |
| --- | ---: | ---: | ---: | ---: | --- |
| `posthoc` | 0.3 | 0.01 | 200 | 90.8% | inside |
| `refit` | 0.1 | 0.01 | 500 | 90.8% | inside |
| `iht` | 0.01 | 0.01 | 1,000 | 95.2% | most steps tried |
| `gradsel` | 0.03 | 0.01 | 100 | 98.2% | inside |

- **Grid:** learning rates 0.001, 0.003, 0.01, 0.03, 0.1, 0.3 and 1.0; 5, 10, 20, 50, 100, 200, 500 and 1,000 steps; weight decay 0.01 and 0.
- **`gradsel` is on a plateau.** At learning rate 0.03 it scores 98.2% on validation at 100, 200 and 500 steps, with or without weight decay.
- **`iht` may have more to give.** Its best setting uses the most steps tried.
- **Weight decay matters only for the truncating variants.** Without it, `posthoc` and `refit` fall to about 85% on validation. For `gradsel` and `iht` it makes no difference. We have not checked why.
- **Check on the code.** `posthoc` at the old corner (0.1, 0.01, 200 steps) scores 87.5% on validation, the same as `baselines.py`.

## Limits

- **The settings table above is for the original faults.** `sweep-val-hard.json` has the grid for the harder faults, where `gradsel` chose learning rate 0.003 for 500 steps and `iht` again chose the most steps tried.
- **The prompt's five examples.** Up to three of the five are inputs the fault broke. No variant has been run on randomly drawn examples.
- **One run per setting.** AdamW is deterministic here, so there is no seed to vary, but the variant was picked from four on the validation cases.

## Files

- `sweep-val.json`: every grid cell's validation accuracy and the chosen settings.
- `scores-test.jsonl`: per-case scores for the four variants, in the format of `multitask/score.py`.
- `report.txt`: the original-fault table as printed by the script.
- `sweep-val-hard.json` and `scores-test-hard.jsonl`: the same for the harder faults (403 test cases, including the dense control).
- `table-541.md`: every method on the 541 sparse-fault test cases, with `gradsel` as the paired reference.

## Reproduce

About 15 minutes on a laptop CPU.

```bash
python qwen_editor/sparse_adamw.py sweep --out runs_review/sparse/sweep.json
```

```bash
python qwen_editor/sparse_adamw.py test --sweep runs_review/sparse/sweep.json --out runs_review/sparse/test.jsonl
```

```bash
python qwen_editor/sparse_adamw.py report --scores runs_review/sparse/test.jsonl
```

For the harder faults, build the cases with `hard_faults.py`, then run `sweep` and `test` with `--root weight-space-distillation/multitask_hard`. The 541-case table comes from:

```bash
python qwen_editor/compare_teacher_kshot.py --teacher 5=qwen_editor/results/teacher-hard-2026-12-07/scores/teacher-k5.jsonl --sparse multitask=qwen_editor/results/sparse-adamw-2026-12-06/scores-test.jsonl multitask_hard=qwen_editor/results/sparse-adamw-2026-12-06/scores-test-hard.jsonl --reference "AdamW, 6 weights, gradient-selected"
```
