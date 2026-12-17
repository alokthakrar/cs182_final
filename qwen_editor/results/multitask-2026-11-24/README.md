# Qwen3.5-4B editor on the multi-task repair cases (2026-11-24)

Base Qwen3.5-4B against the same model fine-tuned with LoRA on verified teacher patches. The test set is the 253 cases of `weight-space-distillation/multitask` (128 of them from the held-out rules `compare` and `cnf`). The write-up is Section 5 of the team doc.

| Method | Valid patches | Recovered | Preserved | Test accuracy | Accuracy, unseen rules |
| --- | ---: | ---: | ---: | ---: | ---: |
| No edit | – | 0% | 100% | 84.7% | 84.9% |
| AdamW, 20 steps on the five examples | – | 92.5% | 72.8% | 75.8% | 79.2% |
| Qwen3.5-4B before training | 167 | 18.9% | 98.8% | 86.5% | 86.7% |
| After SFT on 347 Sonnet patches | 249 | 32.0% | 99.3% | 89.0% | 89.5% |
| Same, best of 4 samples by fit to the five examples | 253 | 51.1% | 99.6% | 92.2% | 93.0% |
| After SFT on 373 oracle patches | 246 | 34.8% | 97.1% | 87.5% | 88.7% |
| Oracle patch | 253 | 100% | 100% | 100% | 100% |

Rates pool each case's test inputs. `compare.txt` adds the split by fault type, and `compare.json` has the counts.

## Files

- `scores/`: `multitask/score.py` output for each method, one row per case. `oracle-adamw-noedit-all-splits.jsonl` covers all 746 cases.
- `generations/`: raw model output from `qwen_editor/generate.py`, with token counts and seconds.
  - `sft-sonnet-sampled-test.jsonl` holds the samples at temperature 0.8. 27 cases have 8 samples from a first run that ran out of GPU memory; selection used samples 0 to 3 for every case.
  - `sft-sonnet-bo4-chosen-test.jsonl` is the patch `pick_best.py` kept for each case.
- `training/`: the LoRA config and the trainer's log history for both runs. The adapters themselves (144 MB each) are too large for GitHub. They are `qwen3.5-4b-lora-sft-sonnet-2026-11-24.zip` and `qwen3.5-4b-lora-sft-oracle-2026-11-24.zip` in the [LoRA weights folder on Google Drive](https://drive.google.com/drive/folders/1vuWZI08hn50pLaJYfocwPtsclIAy7ReC?usp=sharing).

## Settings

- LoRA rank 16, alpha 32, dropout 0.05, all linear layers. 3 epochs, learning rate 1e-4, batch 1 with 8 accumulation steps, cosine schedule, loss on the answer only, thinking off.
- Generation: greedy unless sampled, at most 512 new tokens, thinking off.
- One H100 80GB on RunPod. Training took 33 min (Sonnet pairs) and 45 min (oracle pairs), partly shared with generation. Greedy generation takes 5 to 8 s per case when run alone.

## Reproduce

Follow "Multi-task cases" in `qwen_editor/README.md`. Then:

```bash
python qwen_editor/compare_multitask.py --scored runs_mt/oracle runs_mt/scored/base-test runs_mt/scored/sft-sonnet-test runs_mt/scored/sft-sonnet-bo4-test runs_mt/scored/sft-oracle-test --responses - runs_mt/base-test runs_mt/sft-sonnet-test runs_mt/sft-sonnet-bo4-test runs_mt/sft-oracle-test
```
