# CS C182 | Weight-space repair pilot

Start with [PROPOSAL.md](PROPOSAL.md) for the meeting write-up. This package contains a Python CPU replay and every input used to score the recorded editor response.

## Reproduce the scores

From this folder, use Python 3.12 and PyTorch 2.8.0:

```sh
python -m pip install -r requirements.txt
python pilot.py replay
```

With PyTorch 2.8.0 already installed, run the second command directly. The replay loads the stored checkpoint, retrains the AdamW baseline on the five repair examples, applies the archived editor patch, and checks the result counts against the recorded results. It uses the saved editor response and runs locally. The verified environment was Python 3.12.4 and PyTorch 2.8.0 on an arm64 macOS CPU, with one PyTorch thread. The JSON checkpoints are plain numeric weights rounded to five decimals and used by both methods.

| Method | Previously damaged recovered | Previously correct preserved | All held-out correct | Scalars changed |
| --- | ---: | ---: | ---: | ---: |
| Altered checkpoint | 0/199 | 825/825 | 825/1,024 | 0 |
| AdamW, 20 updates | 101/199 | 748/825 | 849/1,024 | 1,345 |
| One-shot LLM patch | 199/199 | 825/825 | 1,024/1,024 | 2 |
| Clean reference | 199/199 | 825/825 | 1,024/1,024 | 2 |

The editor and AdamW each got the five repair examples right. The editor exchanged zero-based output weights `W2[5]` and `W2[59]`, exactly restoring the clean checkpoint. The fault was selected on the calibration split from all possible output-weight swaps by closeness to a 20% damage rate. The selected swap caused 97 calibration errors out of 512. The five repair examples comprised three damaged and two preserved examples, shuffled before being presented. The clean classifier was correct on all 1,024 final test inputs.

The recorded operation times were **0.304 s** for clean training, **0.035 s** for AdamW repair, **66.9 s** from just before editor dispatch to when the controller archived the response, and **0.569 s** for replay including AdamW. CPU measurements exclude Python and PyTorch imports. The editor duration includes agent orchestration and the prompt-file read. The editor was configured explicitly as `gpt-6.2-sol` with `medium` reasoning effort. Token usage was unavailable in the recorded run. This pilot holds the five labeled examples fixed. A one-shot editor call and 20 AdamW updates have different compute and edit budgets.

## Files

| File | Contents |
| --- | --- |
| `pilot.py`, `requirements.txt` | Data generation, clean training, patch validation, scoring, and pinned PyTorch dependency |
| `run/dataset.csv`, `run/setup.json` | All 4,096 input vectors and labels, splits, ordered repair-example IDs, seeds, fault, and training settings |
| `run/clean_weights.json`, `run/altered_weights.json` | Clean and altered checkpoints, with arrays named as in the editor prompt |
| `run/agent_task.txt`, `run/editor_prompt.txt` | Exact task dispatch and full editor prompt, including the architecture, altered weights, and five examples |
| `run/agent_response.txt`, `run/editor_patch.json`, `run/editor_run.json` | Raw editor response, extracted edits, model and reasoning configuration, timestamps, and transcript hashes |
| `run/results.json`, `run/predictions.csv` | Aggregate scores and per-input predictions on the 1,024 final test inputs |

## Regenerate or extend the run

In a separate copy of the folder, run `python pilot.py prepare` to regenerate the data and train the clean checkpoint. For a fresh editor attempt, give a new empty-context agent an isolated copy of `run/editor_prompt.txt` with the instructions in `run/agent_task.txt`. Update the file path in those instructions to the isolated copy. The task allowed that file read and instructed the agent to take no additional tool actions. The original agent and evaluator shared a host, and the blind protocol relied on separate inputs and instructions. Save the resulting response and extracted scalar edits, then run `python pilot.py replay --write-results` to archive the new score. Keep the archived run as a comparison point.
