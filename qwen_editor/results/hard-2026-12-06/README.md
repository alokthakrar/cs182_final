# When is a trained weight editor worth it? (2026-12-06)

We trained Qwen3.5-4B to repair faults from the weights alone (zero labeled examples) or from five examples. We compared it with tuned AdamW and with simple search, on harder faults that do not stand out by size.

**Bottom line.** On this testbed, a trained LLM editor is not worth it.

- **With five examples,** it ties tuned AdamW and loses to a 15 ms search.
- **With no examples,** it learns something, but a one-line rule does better.
- **Exact repairs.** Its one distinctive property is that it sometimes restores the exact original weights, which AdamW never does. Simple search does this more often.

## Setup

- **Networks:** the same 518 networks and train/val/test splits as `weight-space-distillation/multitask` (10 Boolean rules, 6 to 12 input bits).
- **Faults:** the original output-weight faults (Gaussian, blackout, swap), plus three new ones from `hard_faults.py`. In the new ones every weight stays in range:
  - `sign_w2`: flipped output weights
  - `sign_w1`: flipped first-layer weights
  - `swap_w1`: crossed input wires.

  A `dense` noise-on-every-weight control is included. All are chosen for about 20% damage, as before.
- **Prompts:** the same editor prompt, showing either 0 or 5 labeled examples. The 5-example prompts are byte-identical to the originals.
- **Training:**
  - Data: 2,964 prompts, made from 1,482 training cases, each shown with 0 and with 5 examples.
  - Targets: oracle patches, the clean values of the altered weights.
  - Model: LoRA rank 16, one pass (371 steps), learning rate 1e-4.
  - Hardware and time: 72 minutes on one H200.
- **Test set:** 541 sparse-fault cases, plus 115 dense, on 126 held-out networks. Two of the rules never appear in training.
- **Baselines:**
  - AdamW, with learning rate and steps chosen on the validation cases, separately for each number of examples
  - AdamW limited to 6 changed weights
  - the outlier rule
  - search over single resets and swaps, scored on the examples
  - greedy search over typed edits, either across all edit types or told the fault type.
- **Intervals:** 95% cluster bootstrap over networks.

## Results on sparse faults (541 test cases)

| Method | 0 examples | 5 examples | Exact repairs (0 / 5 examples) |
| --- | ---: | ---: | ---: |
| No edit | 87.4 [86.6, 88.1] | 87.4 | 0 / 0 |
| AdamW, tuned | cannot act | 95.4 [94.3, 96.3] | 0 / 0 |
| AdamW, tuned, 6 weights | cannot act | 89.8 [88.9, 90.7] | 0 / 0 |
| Outlier reset (one line, uses no examples) | **94.0** [92.8, 95.2] | 94.0 | 0 / 0 |
| Search: reset or swap | cannot act | 97.5 [96.8, 98.1] | 0 / 4 |
| Greedy search, told the fault type | cannot act | **97.9** [97.5, 98.3] | 0 / 79 |
| Qwen before training | 87.9 [87.0, 88.8] | 88.4 [86.9, 89.7] | 0 / 0 |
| Qwen after SFT | 89.9 [88.5, 91.4] | 90.2 [88.8, 91.5] | 19 / 19 |
| Qwen after SFT, best of 8 by fit to the examples | n/a | 94.9 [93.8, 95.8] | n/a / 38 |

On dense noise, tuned AdamW reaches 98.9%. Sparse editors stay at or below 94.5%, and the trained Qwen gets 86.7% to 90.7%.

Paired differences (pooled accuracy, 95% interval, cases better / worse):

| Comparison | Difference | Cases |
| --- | ---: | ---: |
| 0 examples: SFT minus no edit | +2.5 [+1.5, +3.7] | 300 / 144 |
| 0 examples: SFT minus base Qwen | +2.0 [+0.9, +3.2] | 286 / 163 |
| 0 examples: SFT minus outlier rule | −4.1 [−5.5, −2.6] | 136 / 270 |
| 5 examples: best of 8 minus SFT greedy | +4.7 [+3.6, +5.7] | 273 / 90 |
| 5 examples: best of 8 minus tuned AdamW | −0.5 [−1.5, +0.4] | 219 / 224 |
| 5 examples: best of 8 minus 6-weight AdamW | +5.0 [+4.3, +5.8] | 378 / 103 |
| 5 examples: best of 8 minus search | −2.6 [−3.7, −1.8] | 136 / 224 |

![Accuracy against number of examples](accuracy_vs_examples.png)

## Answers to the four questions

1. **Final accuracy.**
   - With labeled examples, the editor does not beat tuned AdamW (a tie) and loses to search.
   - It does beat AdamW when the edit size is matched (6 weights), as in the earlier results.
   - With no examples, training helps (+2.5 over no edit), but the outlier rule is still 4 points better.
   - The editor does worst on Gaussian faults (86.3% at 0 examples, against 99.8% for the outlier rule). Training on oracle targets asks it to guess original values it cannot know.
2. **Speed.**
   - Tuned AdamW: 3.5 ms per case on one CPU core.
   - Search: 15 ms.
   - Greedy search: 3 to 40 ms.
   - Qwen: about 0.4 to 1.5 s per case on an H200, plus 72 minutes of training. Best of 8 adds 0.3 s per case, batched.

   The editor is 100 to 1,000 times slower and needs a GPU.
3. **Difficulty of tuning.**
   - AdamW needs its learning rate set, but the good region is broad: learning rates from 0.001 to 0.003, run for 10 to 100 steps, give 93% to 95%.
   - The same setting (0.001, 50 steps) is chosen on the old and the new faults. The pilot's 0.02 was simply too high.
   - The editor needs a supply of verified repairs, a GPU training run, and a serving stack.
4. **Solutions gradient descent does not reach.**
   - AdamW never restores the original weights (0 of 541). It fixes predictions by nudging many weights, without moving toward the clean network.
   - The trained editor restores the exact original network in 19 cases with no examples, and in 38 with best of 8.
   - Greedy search told the fault type does it in 79.
   - So the editor does find a different, exact kind of solution, but search finds it more often and much more cheaply.

**Where an editor could still be worth it (untested here):**
- networks too large for exhaustive search, where a learned proposal step would help
- faults whose fix needs more than one-edit-at-a-time search
- settings without gradients or examples.

A natural design is to have the model propose candidate edits and let search check them, as best of 8 already does.

## Training curves

![Training and validation loss](loss_curves.png)

Training loss fell from 0.77 to 0.23. Validation loss on 120 held-out prompts (60 with 0 examples, 60 with 5) fell steadily, from 0.434 at step 50 to 0.339 at step 371, with no sign of overfitting in one pass.

## Files

- `kshot_table.md` and `kshot_summary.json`: every method by fault family, at 0 and 5 examples.
- `scores/`: per-case scores for base Qwen, the SFT model and best of 8, plus every baseline at 0, 1, 2, 3 and 5 examples.
- `training/`: the trainer's log history and the LoRA config. The adapter (144 MB) is too large for GitHub. It is `qwen3.5-4b-lora-sft-k0-k5-hard-2026-12-05.zip` in the [LoRA weights folder on Google Drive](https://drive.google.com/drive/folders/1vuWZI08hn50pLaJYfocwPtsclIAy7ReC?usp=sharing).
- `accuracy_vs_examples.*` and `loss_curves.*`: the figures above.

## Reproduce

Build the cases and prompts (CPU, about 7 minutes):

```bash
python qwen_editor/hard_faults.py --out weight-space-distillation/multitask_hard
```

```bash
python qwen_editor/build_kshot.py --out runs_hard/data
```

Baselines at k examples (CPU, about a minute each; repeat for both case folders and for k = 0, 1, 2, 3 and 5):

```bash
python qwen_editor/baselines.py sweep --root weight-space-distillation/multitask_hard --k 0 --out runs_review/k/multitask_hard-k0-sweep.json
```

```bash
python qwen_editor/baselines.py test --root weight-space-distillation/multitask_hard --k 0 --sweep runs_review/k/multitask_hard-k0-sweep.json --out runs_review/k/multitask_hard-k0
```

Train, then generate in vLLM (GPU, about 90 minutes in all). See `runs_hard/after_train.sh` for the exact merge and generation commands.

```bash
python qwen_editor/train_sft.py --data runs_hard/data/train.jsonl --eval-data runs_hard/data/val_loss.jsonl --eval-steps 50 --epochs 1 --out runs_hard/sft-k05
```

Then score and compare with `score_kshot.py`, `pick_best.py`, `compare_kshot.py` and `plot_regimes.py`.
