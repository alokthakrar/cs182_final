# Qwen LoRA training and evaluation

The experiment contains 18 verified teacher training pairs, six blind validation prompts and nine blind test prompts. The splits use different clean checkpoint seeds. Each prompt has all 1,345 altered weights and five labeled examples. The teacher targets include the verified edits and their brief rationale, matching the prompt. Only the edits affect scoring.

From the weight-space-distillation directory, use Python 3.11 or 3.12 in a fresh environment. Set `QWEN_MODEL` to the path of the Qwen/Qwen2.5-0.5B-Instruct Hugging Face snapshot and record its commit. CUDA is selected automatically when available. CPU is supported.

```sh
python -m pip install -r student/requirements.txt
python student/student.py infer outputs/val_inputs.jsonl runs/base-val --model "$QWEN_MODEL"
python student/student.py train outputs/train.jsonl runs/tuned --model "$QWEN_MODEL"
python student/student.py infer outputs/val_inputs.jsonl runs/tuned-val --model runs/tuned
```

Return the two validation prediction directories to Jefferson for private scoring. Use validation to choose settings. Once settings are frozen, run both models on the nine test prompts.

```sh
python student/student.py infer outputs/test_inputs.jsonl runs/base-test --model "$QWEN_MODEL"
python student/student.py infer outputs/test_inputs.jsonl runs/tuned-test --model runs/tuned
```

Return both test prediction directories to Jefferson. Each contains one raw completion per case, named `<id>.json`. Preserve malformed and empty completions in the submission. Jefferson can compare validity, recovery and preservation by case with the same private evaluator for both models.

The trainer freezes all pretrained parameters and adds a rank-eight LoRA update (alpha 16, no dropout) to the last transformer block’s MLP output projection. Two trainable FP32 linear layers produce the low-rank update. The up projection starts at zero. The trainer merges the update into the saved model for standard inference. Defaults use two epochs, AdamW at 0.00003, batch size one and seed 182. Cross-entropy covers teacher edits and the end-of-turn token. Inference uses greedy decoding with a 256-token output budget.

The 33 prompt files are at most 12,444 UTF-8 bytes before chat formatting. Even one token per byte plus framing and the output budget fits Qwen’s 32,768-token window. The script checks the weight shapes and actual templated token count against the loaded model context, with truncation disabled.

The pretrained checkpoint was unavailable locally and the download host could not be resolved. No before/after pretrained Qwen score was measured.

A pipeline smoke test ran one LoRA training step on one verified pair, merged and reloaded the update, and generated a blind completion using a tiny randomly initialized Qwen2 architecture and a fixture tokenizer. This test checks software execution only.
