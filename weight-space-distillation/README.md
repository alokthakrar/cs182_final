# Weight-space repair and teacher–student distillation

Can a language model repair a small classifier from its weights and five labeled examples, and can Qwen learn that skill from verified Astra repairs? The teacher experiment is complete. The pretrained Qwen before-and-after comparison is pending.

We generated 33 injected-fault cases on 11 independently trained classifiers, with separate checkpoint seeds for 18 training, six validation and nine test cases. Each checkpoint received one Gaussian perturbation, one blackout and one swap. Three additional early checkpoints tested whether the same procedure can improve a partially trained classifier.

| Held-out accuracy | Unedited | Astra with numerical tools | AdamW |
| --- | ---: | ---: | ---: |
| Injected faults, 9 cases | 86.20% | 99.87% | 70.18% |
| Early checkpoints, 3 cases | 81.68% | 75.39% | 53.47% |

On injected faults, Astra recovered all 954 damaged predictions and introduced nine errors. On early checkpoints it repaired 255 predictions and lost 400 previously correct ones. Counts refer to case–input pairs. The main test spans three held-out checkpoint seeds on one Boolean task, and the methods used different edit and compute budgets.

## Where to start

| Goal | What to open or run |
| --- | --- |
| Write the report | Read the [methods and results](report/report.md). The [figure](report/repair_results.png) and [exact counts](report/summary.csv) are ready to use. |
| Run the student comparison | Follow the [Qwen LoRA instructions](student/README.md). Train on the 18 verified pairs in `outputs/train.jsonl`, select settings on `outputs/val_inputs.jsonl`, then run both base and tuned Qwen on `outputs/test_inputs.jsonl`. |
| Reproduce the teacher comparison | Follow the replay commands below. The scoring code rebuilds the metrics for Astra, AdamW and the unedited checkpoints. |

Run all commands from the `weight-space-distillation/` directory. For blind student evaluation, the model receives only the messages in the designated JSONL files. The `private/` directory and archived teacher responses are evaluator references.

## Replay the experiment

The recorded builds used Python 3.12.4 and torch 2.8.0 on CPU. Run from this directory in a fresh environment.

```sh
python -m pip install -r requirements.txt
python score.py
python score.py --root exploratory
python report/plot.py
```

For a fresh build, run `python generate.py` and `python exploratory/generate_early.py` in a working copy before the two scoring commands. Generation uses fixed seeds and writes the case prompts and private data. Scoring applies the recorded edits and retrains AdamW on each case's five examples. Report figures and counts are under report/.

## Teacher protocol

Three GPT-6.2 Astra workers each received 11 opaque main case IDs and one additional early checkpoint. Each received at most one fault per network seed. Workers were instructed to read only their assigned public inputs, solve each case independently, and return at most six scalar replacements. They used numerical tools to compute forward passes and judge candidate repairs using the supplied weights and five labels. They reviewed their own candidates before the evaluator saw their patches. Blindness was enforced by instructions on a shared machine. Different workers wrote different numerical procedures. Worker assignments are in allocation.json, final responses in responses/, and the workers' numerical scripts in teacher_methods/. The scripts are archival and can refer to original temporary paths. The score replay consumes the frozen JSON responses directly.

The extra early checkpoints were edited after the main patches were frozen. Their workers had no access to evaluator feedback. All three use new seeds. Early stopping operationalizes the partially trained model suggestion. Pool selection, optimization steps, full checkpoints and post-edit test counts are in exploratory/.

## What the student receives

The generator assigns disjoint network seeds to train, validation, and test. Every assigned fault for a given network stays in the same split. The 4,096 possible 12-bit inputs are separately partitioned within a task into 2,048 for fitting the target classifier, 512 for fault selection, 256 for sampling support examples, 512 for qualifying demonstrations, and 768 for final scoring. Some blackout cases have fewer than three damaged inputs available in the support pool. The remaining visible slots are filled with preserved examples.

A training demonstration qualifies with at least 50% recovery and at least 95% preservation on its 512 qualification inputs. The JSONL includes exact prompt text and the verified edits plus the teacher's brief rationale. Student inputs exclude clean checkpoints, hidden fault indices, scoring inputs and teacher solutions for evaluation cases. The student runner uses ordinary model generation; teacher edits had access to numerical tools. This difference matters when interpreting a future teacher–student gap.

## Score returned Qwen predictions

Run once per prediction directory, replacing the paths as appropriate. Use the same settings for base and tuned students. Each directory must contain one raw completion per assigned opaque ID. Inspect the valid, invalid and missing counts. An invalid completion leaves the target unchanged. A missing completion means that the corresponding evaluation is incomplete.

```sh
python score.py --editor student --split val --responses runs/base-val --out scored/base-val
python score.py --editor student --split val --responses runs/tuned-val --out scored/tuned-val
python score.py --editor student --split test --responses runs/base-test --out scored/base-test
python score.py --editor student --split test --responses runs/tuned-test --out scored/tuned-test
```

The student script passed a training, merge, reload and inference smoke test on a small random Qwen2 fixture. The primary student comparison is the same pretrained checkpoint before and after training, with identical held-out inputs and decoding settings.
