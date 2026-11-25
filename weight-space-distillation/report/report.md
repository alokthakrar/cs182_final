# Five-example weight repair on held-out checkpoints

Across three held-out seeds, the numerically assisted Astra teacher recovered all 954 predictions damaged by injected faults and retained 5,949 of 5,958 previously correct predictions. All nine new mistakes followed output-weight swaps. On three exploratory early checkpoints, the teacher recovered 255 predictions but lost 400 previously correct predictions, a net loss of 145 against leaving the checkpoints unchanged. The evidence for this editing procedure is strongest for sparse, injected output faults.

| Held-out fault (3 cases each) | Damaged predictions recovered by teacher | Correct predictions preserved by teacher | Teacher accuracy | AdamW accuracy | No-edit accuracy |
|---|---:|---:|---:|---:|---:|
| Gaussian perturbation | 446/446 | 1,858/1,858 | 2,304/2,304 | 1,523/2,304 | 1,858/2,304 |
| Blackout | 33/33 | 2,271/2,271 | 2,304/2,304 | 1,432/2,304 | 2,271/2,304 |
| Swap | 475/475 | 1,820/1,829 | 2,295/2,304 | 1,896/2,304 | 1,829/2,304 |
| **Injected faults pooled** | **954/954** | **5,949/5,958** | **6,903/6,912 (99.87%)** | **4,851/6,912 (70.18%)** | **5,958/6,912 (86.20%)** |
| Early checkpoints (exploratory) | 255/422 | 1,482/1,882 | 1,737/2,304 (75.39%) | 1,232/2,304 (53.47%) | 1,882/2,304 (81.68%) |

![Recovery and preservation for the teacher, AdamW, and no edit on injected faults and early checkpoints](repair_results.png)

**Figure 1.** Each denominator counts case–input pairs. Recovery measures agreement with labels on inputs correct under the clean reference and wrong under the starting checkpoint. Preservation measures agreement on inputs both models initially classified correctly. Overall accuracy uses all 768 test inputs per case. Pooled rates divide summed numerators by summed denominators.

## Methods

We trained 12–96–1 ReLU classifiers for 700 steps to predict whether exactly one six-bit half of a binary input has at least three active bits. Each of 11 checkpoint seeds produced three altered checkpoints. We assigned six seeds to training, two to validation and three to final testing. Each fault zeroed one output weight, swapped two output weights, or added Gaussian noise to one output weight. For the Gaussian fault, we drew 16 candidate perturbations per weight with standard deviation 8 and selected the candidate closest to 20% damage among initially correct calibration predictions. We used the same calibration target for blackouts and swaps. The blackouts induced much weaker damage, yielding just 33 recovery opportunities on held-out seeds. The exploratory cases used three additional seeds and early snapshots selected for calibration error closest to 20%, with the 700-step snapshot as reference.

Each teacher worker received the altered weights and five labeled examples, drawn from a separate support pool. The sampler requested three damaged and two preserved examples and filled any shortfall in damaged examples with preserved ones. Workers could compute forward passes and evaluate candidate edits, then submit up to six scalar replacements without evaluator feedback. The paired AdamW baseline updated the target network on the same five examples for 20 steps at learning rate 0.02 and weight decay 0.01. Each case had separate pools for checkpoint training, calibration, support, qualification and final testing.

## Distillation and interpretation

All 18 training-case teacher patches met the prespecified thresholds of at least 50% recovery and 95% preservation on 512 qualification inputs. Their structured edits form the Qwen supervision set. All six validation and nine held-out injected-fault cases also passed qualification. None of the three early checkpoints passed. Full student results are pending. The reported performance belongs to the teacher.

The comparison uses a numerically assisted Astra team whose workers varied their candidate-search procedures and a single untuned AdamW setting. Their compute and parameter-update budgets differ. The main test uses three independent checkpoint seeds on one Boolean task, with three faults per seed and the same 768 inputs per case. These counts describe this experiment. Treating every repeated case–input pair as an independent observation would overstate precision.

## Planned comparison of repair instructions

The completed runs supplied five labeled examples and a generic repair instruction. A paired follow-up will give the editor the same damaged checkpoint with five examples alone, a fault description alone, or both. The description will name the fault type while withholding its location and original weight values. We will hold the editor, numerical tools, edit budget and scoring inputs fixed and compare recovery and preservation case by case.
