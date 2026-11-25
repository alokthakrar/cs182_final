# Qwen editor: SFT on verified patches, base vs. fine-tuned

This folder trains a Qwen editor with LoRA on verified prompt–patch pairs, then compares base and fine-tuned Qwen on the same held-out cases. Run every command from the repo root.

Status on 2026-11-24:

- The full pipeline has run end to end on a Mac CPU with a tiny random Qwen3.5.
- On real Qwen3.5-0.8B, the weights load, LoRA reaches both attention types and gets gradients, and base generation returns a valid patch. Training a real model has not run yet, and nothing has run on a GPU.
- `score.py` reproduces the pilot's archived counts: 199 of 199 recovered, 825 of 825 preserved, 2 weights changed.
- The cases come from the stand-in generator `make_cases.py`. Swap them for Alok's shared cases when those land.

## Files

| File | What it does |
| --- | --- |
| `core.py` | Target MLP, patch parsing, the pilot's patch rules, and scoring |
| `make_cases.py` | Stand-in repair cases with oracle patches (the patch that undoes the planted fault) |
| `score.py` | Scores responses, compares methods in one table, and writes verified pairs for SFT |
| `train_sft.py` | LoRA SFT, with loss on the response tokens only |
| `generate.py` | Runs base Qwen, or Qwen plus an adapter, on cases and logs tokens and seconds |

## Formats

**Cases** (JSONL, one case per line). `score.py` needs these fields:

- `case_id`
- `prompt`: the exact editor prompt
- `altered_weights`: `W1`, `b1`, `W2` and `b2`, in the pilot format
- `max_edits`
- `eval.x` and `eval.y`: held-out inputs with their target labels
- `fault.type`: used to break results down by fault type

`oracle_patch` is optional. Recovery is measured on held-out inputs the altered model gets wrong, and preservation on the inputs it already gets right.

**Responses** (JSONL, one attempt per line): `{"case_id": ..., "response": "<raw model output>"}`. The optional fields `sample`, `completion_tokens` and `seconds` are reported when present. The response can include reasoning, but it must end with one JSON object that has an `edits` key, as in the pilot.

**SFT pairs** (JSONL, written by `score.py --write-sft`): `{"case_id", "prompt", "response", "source"}`.

Jefferson: if Astra's outputs come as responses files over the shared case files, `score.py` verifies them and builds the SFT pairs. You don't need to filter them first.

## Run it

1. Make the cases. This step uses stand-in cases for now:

   ```bash
   python qwen_editor/make_cases.py --out cases --train-nets 40 --heldout-nets 10 --heldout-fault shift_b1
   ```

   This gives 307 training cases and 100 held-out cases in about 30 s. The held-out cases come from 10 networks not seen in training. `shift_b1` faults appear only in the held-out set.

2. Verify the teacher's patches and keep only full repairs:

   ```bash
   python qwen_editor/score.py --cases cases/train.jsonl --responses runs/astra_train.jsonl --write-sft sft/astra_verified.jsonl
   ```

   Until Astra's outputs arrive, `--responses oracle --write-sft sft/oracle_train.jsonl` writes oracle pairs instead.

3. Train:

   ```bash
   python qwen_editor/train_sft.py --model Qwen/Qwen3.5-4B --data sft/astra_verified.jsonl --out runs/sft-astra
   ```

4. Generate on the held-out cases with base and with fine-tuned Qwen:

   ```bash
   python qwen_editor/generate.py --model Qwen/Qwen3.5-4B --cases cases/heldout.jsonl --out runs/base.jsonl
   ```

   ```bash
   python qwen_editor/generate.py --model Qwen/Qwen3.5-4B --adapter runs/sft-astra --cases cases/heldout.jsonl --out runs/sft.jsonl
   ```

5. Compare base Qwen, fine-tuned Qwen and Astra in one table:

   ```bash
   python qwen_editor/score.py --cases cases/heldout.jsonl --responses none oracle runs/base.jsonl runs/sft.jsonl runs/astra_heldout.jsonl --by-fault
   ```

## Notes

- **Prompt length.** Qwen splits every digit into its own token, so the 1,345-weight pilot network makes a prompt of about 11,000 tokens. A response is about 60 to 110 tokens. A network with 5,000 weights would need about 40,000 tokens.
- **Thinking mode.** Training always renders prompts with thinking off. Astra's patches have no reasoning traces, and in thinking mode Qwen3.5's chat template renders a prompt differently on its own than with an answer after it. Training would then put loss on a stray `</think>`. `generate.py` defaults to thinking off too. For a separate base-Qwen row with thinking on, run `generate.py --thinking --max-new-tokens 16384`.
- **GPU setup.** Qwen3.5 mixes linear-attention and full-attention layers. Without the `flash-linear-attention` and `causal-conv1d` packages, transformers falls back to slow reference code. On the GPU, install them after `requirements.txt`.
- **Stand-in faults.** A single changed weight rarely hurts these networks. Flipping or zeroing one output weight usually breaks less than 2% of inputs, and flipping one first-layer weight never broke 3% on the networks checked. So every stand-in fault changes two weights, except the bias shift, which changes one by 2 to 4. Damage is 3% to 30% of calibration inputs.
- **Base models copy the prompt's example patch.** On one held-out case, base Qwen3.5-0.8B with thinking off answered `W2[0] = 0.5`, the example edit in the prompt's format instruction. Count how often each base row returns that exact patch before reading its scores.

## On a GPU (RunPod)

These steps have not been run on a GPU yet.

1. From the repo root, set up as in the top-level README, then add the fast kernels for Qwen3.5's linear-attention layers:

   ```bash
   .venv/bin/pip install flash-linear-attention causal-conv1d
   ```

2. Run the tests, including the real-model checks on the 4B model:

   ```bash
   QWEN_MODEL=Qwen/Qwen3.5-4B .venv/bin/python -m pytest -m "not slow" -s
   ```

3. Before Astra's data arrives, get the base row and an oracle-SFT run on the stand-in cases. Follow steps 1 to 5 under "Run it", with `sft/oracle_train.jsonl` as the training data.

## Multi-task cases (Alok's `weight-space-distillation/multitask/`)

First run on 2026-11-24, on one H100 (results are in the team doc, Section 5). From the repo root:

1. Write the val and test input rows and the oracle pairs (CPU, a few seconds):

   ```bash
   cd weight-space-distillation && python multitask/score.py --responses oracle --editor oracle --out ../runs_mt/oracle && cd ..
   ```

2. On the GPU, run `qwen_editor/pod_multitask.sh`: `setup`, then `base`, `train weight-space-distillation/multitask/outputs/train.jsonl sft-sonnet`, `tuned sft-sonnet`, and `score <name> test`.
3. Best of N: `generate.py --samples 4 --temperature 0.8`, then `pick_best.py`, which keeps the sample that fits the prompt's five examples best, using nothing the editor isn't shown.
4. One table: `python qwen_editor/compare_multitask.py --scored runs_mt/oracle runs_mt/scored/base-test ... --responses - runs_mt/base-test ...`

Pod setup that worked (RunPod PyTorch image, torch 2.8, Triton 3.4, Python 3.12 with PEP 668):

- Use a venv with `--system-site-packages` so the image's torch is kept.
- `flash-linear-attention` 0.6.0 needs a newer Triton and fails to import; 0.4.2 imports but gives the wrong recurrent-state shape in generation. 0.5.2 works.
- On H100, fla refuses the backward pass with Triton 3.4 (wrong gradients, fla issue 640). `pip install tilelang` gives it another backend, and training then runs.
- Three generation processes plus training need about 70 GB; best-of-8 next to training ran out of memory.
