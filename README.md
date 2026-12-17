# CS182 final project: learned weight-space editors vs. gradient descent

We study whether a language model can repair neural network weights from limited information and whether a smaller model can learn from verified repairs.

| Folder | What it holds |
| --- | --- |
| `pilot/` | The Task 1 pilot exactly as archived. `python pilot/pilot.py replay` reproduces its counts. |
| `qwen_editor/` | Qwen LoRA SFT on verified patches, and the base vs. fine-tuned comparison. See `qwen_editor/README.md`. |
| `tests/` | Tests for `qwen_editor/`, checked against the pilot's archived files |
| [weight-space-distillation/](weight-space-distillation/README.md) | Verified Astra demonstrations, held-out results, and reproduction commands. See the [report and figure](weight-space-distillation/report/report.md) and the [student guide for the chat-format data](weight-space-distillation/student/README.md). |

The original Qwen3.5 harness in [qwen_editor/](qwen_editor/README.md) uses its own JSONL format and dependencies. Run the weight-space experiment in a separate environment using its guide.

## LoRA weights

The trained LoRA adapters for `Qwen/Qwen3.5-4B` are too large for GitHub. Download them from Google Drive:

**[LoRA weights (Google Drive)](https://drive.google.com/drive/folders/1vuWZI08hn50pLaJYfocwPtsclIAy7ReC?usp=sharing)**

| Archive | Trained on | Results |
| --- | --- | --- |
| `qwen3.5-4b-lora-sft-sonnet-2026-11-24.zip` | 347 verified Claude Sonnet repair patches | [multitask-2026-11-24](qwen_editor/results/multitask-2026-11-24/README.md) |
| `qwen3.5-4b-lora-sft-oracle-2026-11-24.zip` | 373 oracle patches (the exact undo of each fault) on the same cases | [multitask-2026-11-24](qwen_editor/results/multitask-2026-11-24/README.md) |
| `qwen3.5-4b-lora-sft-k0-k5-hard-2026-12-05.zip` | Oracle patches for 1,482 cases, including the harder faults, each shown with zero or five labeled examples | [hard-2026-12-06](qwen_editor/results/hard-2026-12-06/README.md) |

Each archive is about 118 MB and holds one adapter with its config, tokenizer files and training log. The folder's `README.txt` shows how to load an adapter, and `SHA256SUMS.txt` lets you check a download.

To generate with an adapter, unzip it and pass the folder to `generate.py`. This runs one of the 2026-11-24 adapters on the 253 test prompts:

```bash
python qwen_editor/generate.py --model Qwen/Qwen3.5-4B --adapter path/to/unzipped/adapter --cases weight-space-distillation/multitask/outputs/test_inputs.jsonl --out runs_mt/sft-test.jsonl
```

The harder-fault adapter takes the prompts that `qwen_editor/build_kshot.py` writes. Its results README lists the commands.

For vLLM, merge the adapter into the base model first with `qwen_editor/merge_adapter.py`. vLLM does not recognize these adapters' weight names and silently runs the base model if it is given one directly.

## Set up

Use Python 3.12:

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

## Test

The fast tests take about 20 seconds:

```bash
.venv/bin/python -m pytest
```

The slow tests train and generate with a tiny random Qwen3.5 and take a few minutes on a CPU:

```bash
.venv/bin/python -m pytest -m slow
```

The real-model checks load a real Qwen3.5 checkpoint. `QWEN_MODEL` picks which one, and the default is `Qwen/Qwen3.5-0.8B`:

```bash
QWEN_MODEL=Qwen/Qwen3.5-4B .venv/bin/python -m pytest -m real_model -s
```
