# Qwen editor: status and plan (updated Dec 5, 11 PM PT)

Vikram's thread of the project: what is done, what comes next, and what anyone else can pick up. The rest of the plan is narrowed to SFT of a weight-space editor, after the peer reviews.

## The short version

1. **The old AdamW baseline was unfair, and tuned AdamW wins.** The pilot's learning rate (0.02) was too high. Tuned on the validation cases, AdamW reaches 94.9% on the 253 test cases, above our best Qwen editor (92.2%).
2. **The task is too easy.** One line, "reset the output weight farthest from the median", gets 95.3% without looking at any examples. Search over single resets and swaps, scored on the five examples, gets 98.0%.
3. **The editor wins only when edit size is matched.** Limited to 6 changed weights, AdamW gets 88.4%, below the editor (92.2%).
4. **Gradient descent needs very little data.** With **one** labeled example, tuned AdamW already reaches about 94% to 96%. The one place a weight-reading editor has a clear opening is **zero examples**, where gradient descent cannot act at all.
5. **The harder-fault experiment is done, and the answer is mostly no.** We trained Qwen with zero or five examples on faults that do not stand out by size (sign flips, crossed wires).
   - With five examples, best of 8 ties tuned AdamW (94.9% vs 95.4%) and loses to a 15 ms search (97.5%).
   - With zero examples, training helps (+2.5 over no edit), but the one-line outlier rule is 4 points better (94.0% vs 89.9%).
   - The editor's distinctive property is exact repair. It restores the original weights in 19 to 38 of 541 cases, which AdamW never does, but search does this more often. Full write-up: `qwen_editor/results/hard-2026-12-06/README.md`.

## Done

### Reviewer follow-ups (branch `review-fixes`, pushed)

Folder: `qwen_editor/results/review-2026-12-05/` (README inside).

| Method on the 253 test cases | Weights changed | Test accuracy [95% interval] |
| --- | ---: | ---: |
| No edit | 0 | 84.7 [83.7, 85.5] |
| AdamW, pilot settings | all | 75.8 [73.8, 77.7] |
| AdamW, tuned on validation (lr 0.001, 50 steps) | all | 94.9 [93.9, 95.8] |
| AdamW, tuned, 6 weights | 6 | 88.4 [87.2, 89.7] |
| Outlier reset (uses no examples) | 1 | 95.3 [94.1, 96.5] |
| Search: best reset or swap by fit to the examples | 1 to 2 | 98.0 [97.4, 98.6] |
| Qwen3.5-4B before training | up to 6 | 86.5 [85.1, 87.8] |
| Qwen before training, best of 4 | up to 6 | 87.3 |
| Qwen after SFT on Sonnet patches | 1 to 3 | 89.0 [88.0, 90.1] |
| Qwen after SFT, best of 4 | 1 to 3 | 92.2 [91.0, 93.4] |
| Qwen after SFT on oracle patches | 1 to 3 | 87.5 [86.0, 89.1] |

- **Intervals:** a cluster bootstrap that resamples the 126 test networks.
- **Loss curves:** both SFT runs are in `loss_curves.png`.
- **Best of 4 needs the fine-tuning (Reviewer 4's check):** it adds 0.8 points to base Qwen but 3.2 points to the SFT model.
- **AdamW's good settings are a broad plateau:** learning rates from 0.001 to 0.003, run for 10 to 100 steps, all give 93% to 95%.

### Harder faults and the number of examples

- **New fault families:** `qwen_editor/hard_faults.py` plants four kinds of fault on the same 518 clean networks, with the same splits. Every weight stays in its normal range, so nothing stands out by size:
  - `sign_w2`: flip the sign of output weights
  - `sign_w1`: flip the sign of first-layer weights
  - `swap_w1`: swap two input weights of one hidden unit (a crossed wire)
  - `dense`: noise on every weight, as a control.

  That gives 1,660 cases (403 test). The generated folder is gitignored; to rebuild it in about 6 minutes, run `python qwen_editor/hard_faults.py --out weight-space-distillation/multitask_hard`.
- **Baselines at 0, 1, 2, 3 and 5 examples:** every non-LLM baseline was rerun on old and new faults. AdamW is retuned on validation cases at each number of examples. Two greedy searches were added (over all edit types, or told the fault type). So were two new measures: exact repair, and distance to the clean weights.
- **Figure:** `qwen_editor/results/hard-2026-12-06/accuracy_vs_examples.png` shows accuracy against number of examples, one panel per fault group.

Results on sparse faults (old and new, 541 test cases):

| Method | 0 examples | 5 examples | Exact repairs (5 examples) |
| --- | ---: | ---: | ---: |
| No edit | 87.4 | 87.4 | 0 |
| AdamW, tuned | 87.4 (cannot act) | 95.4 [94.3, 96.3] | 0 |
| AdamW, tuned, 6 weights | 87.4 | 89.8 | 0 |
| Outlier reset | 94.0 | 94.0 | 0 |
| Search: reset or swap | 87.4 | 97.5 | 4 |
| Greedy search, told the fault type | 87.4 | 97.9 | 79 |
| Qwen3.5-4B before training | 87.9 | 88.4 | 0 |

- **Dense noise:** tuned AdamW wins clearly (98.9%) and sparse edits cannot compete (at most 94.5%). That's the expected control.
- **Speed per case:**
  - Tuned AdamW: 3.5 ms on one CPU core.
  - Search: 15 ms.
  - Greedy search: 3 to 40 ms.
  - Qwen: about 0.4 to 1.5 s on an H200 GPU, plus about 75 minutes of training.
- **Solutions gradient descent does not reach:** AdamW never restores the original weights. It fixes the predictions by moving many weights a little, without getting closer to the clean network. Searches over the right edit type restore the exact original weights in up to 79 of 541 cases.

## Harder-fault experiment (done; RunPod pod terminated, about $8 of GPU)

- **Training:** Qwen3.5-4B with LoRA on 2,964 prompts. That's 1,482 training cases with old and new sparse faults, each shown with 0 and with 5 examples, with oracle patches as targets. One pass took 72 minutes on an H200.
- **Loss:** validation loss fell steadily, from 0.434 to 0.339, with no overfitting. The curves are in `loss_curves.png`.
- **Results on 541 sparse-fault test cases (126 held-out networks):**

| Method | 0 examples | 5 examples |
| --- | ---: | ---: |
| No edit | 87.4 | 87.4 |
| AdamW, tuned | cannot act | 95.4 [94.3, 96.3] |
| AdamW, tuned, 6 weights | cannot act | 89.8 |
| Outlier reset (one line) | 94.0 | 94.0 |
| Search: reset or swap | cannot act | 97.5 |
| Greedy search, told the fault type | cannot act | 97.9 |
| Qwen before training | 87.9 | 88.4 |
| Qwen after SFT | 89.9 [88.5, 91.4] | 90.2 |
| Qwen after SFT, best of 8 | n/a | 94.9 [93.8, 95.8] |

- **Dense noise:** AdamW wins clearly (98.9%).
- **Speed:** AdamW takes 3.5 ms per case on a CPU. Qwen takes 0.4 to 1.5 s per case on a GPU, plus training.
- **Tuning:** AdamW's good settings are broad, and the same setting (0.001, 50 steps) works on both fault sets.
- **Summary:** In this testbed, the LLM editor is dominated by search, and at best tied with tuned gradient descent. It wins only against gradient descent limited to the same number of changed weights.

## Next (Vikram)

1. **Write the regime map into the report as the core result.** It covers accuracy, speed, tuning effort and exact repair, with the two figures (`accuracy_vs_examples.png` and `loss_curves.png`).
2. **Decide whether to push one more idea.** The candidate: the model proposes candidate edits and search verifies them, which best of 8 already is in a small way. It needs no new GPU work unless we choose it.

## Open items anyone can pick up

These don't depend on the GPU run.

- **Title and framing (decide as a team).** With tuned AdamW ahead, "Editing Instead of Optimizing" overclaims. Possible framing: *"When is a learned weight editor worth it? Distilled editors versus tuned gradient descent and search."* The honest headline is a negative result with a clear map. Tuned gradient descent and simple search win when labeled examples exist, and a one-line rule wins when none do. The trained editor wins only against gradient descent limited to the same number of changed weights, and it sometimes recovers the exact original network.
- **Report fixes from the reviews (Alok?):**
  - a worked example early in Section 3 (one rule, one network, one fault, the five examples, how recovery and preservation are computed)
  - move Figure 1 earlier
  - put the exact prompt and fault construction in the appendix
  - remove the "in progress" notes
  - restore the real repo link
  - put the shared-machine caveat in the abstract
  - cut Tracr, RaspBugs, looped transformers, PPO, CMA-ES and Muon from the plan.
- **Motivation (Reviewer 3).** Sign flips match a real fault model: bit flips in stored weights, from hardware faults or Rowhammer-style attacks. Repairing those without labeled data is a concrete use case. Someone could add 2 or 3 citations.
- **Teacher on held-out cases (Jefferson?).** The teacher has never been run on held-out cases, so the teacher–student gap has no held-out number. If there's budget, run the Sonnet teacher on the 253 test cases, or on a subset. Optionally also on the new sign-flip cases.
- **Related work (Ronak?).** Reviewers say about one page is enough. A short paragraph on bit-flip fault tolerance and on few-shot fine-tuning baselines would help.

## Where things are

| What | Where |
| --- | --- |
| Reviewer follow-up results | branch `review-fixes`, `qwen_editor/results/review-2026-12-05/` |
| New scripts (harder faults, k-example prompts, vLLM, merging) | branch `review-fixes` (local commits, push pending) |
| Harder-fault results and figures | `qwen_editor/results/hard-2026-12-06/` (README inside) |
| Earlier Qwen results and adapters | `qwen_editor/results/multitask-2026-11-24/`; all three adapters are in the [LoRA weights folder on Google Drive](https://drive.google.com/drive/folders/1vuWZI08hn50pLaJYfocwPtsclIAy7ReC?usp=sharing) |
| Report draft | the team Google Doc and the PDF (V1) |
