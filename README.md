# CS182 final project: learned weight-space editors vs. gradient descent

| Folder | What it holds |
| --- | --- |
| `pilot/` | The Task 1 pilot exactly as archived. `python pilot/pilot.py replay` reproduces its counts. |
| `qwen_editor/` | Qwen LoRA SFT on verified patches, and the base vs. fine-tuned comparison. See `qwen_editor/README.md`. |
| `tests/` | Tests for `qwen_editor/`, checked against the pilot's archived files |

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
