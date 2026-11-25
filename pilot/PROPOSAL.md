# Blind weight-space repair from five labeled examples

## Research question

How much behavior can a frozen language-model editor recover from five labeled examples, and how much already-correct behavior does it preserve compared with AdamW?

## Initial experiment

Train a 12 → 96 → 1 ReLU classifier (1,345 parameters) from scratch on a synthetic Boolean task. Each input consists of two six-bit groups. A group is active if at least three of its bits are 1, and the label is 1 if exactly one group is active. Enumerate all 4,096 inputs and split them into train (2,048), calibration (512), repair pool (512), and final test (1,024). Train on the first split, then use the calibration split to select an output-weight swap that creates errors on roughly 20% of previously correct predictions. Give both methods the same altered checkpoint and five labeled inputs drawn from the repair pool.

For the one-shot editor, provide the architecture and numeric checkpoint and request one patch of at most six scalar replacements. The evaluator keeps the clean checkpoint, fault details, and test labels separate. Run AdamW for 20 full-batch updates on the same five examples. Score recovery on test inputs that were correct before the fault and wrong afterward, and preservation on test inputs that remain correct after the fault. Record overall accuracy, parameters changed, and timing as well.

## Pilot result

The clean classifier scored 1,024/1,024. The swap broke 199 test predictions. A frozen GPT‑6.2 Sol agent configured at medium reasoning effort proposed two scalar replacements that exactly reversed the swap. It recovered all 199 damaged predictions and preserved all 825 correct predictions. AdamW recovered 101/199 and preserved 748/825. Both fit all five supplied examples. This is one checkpoint and one planted fault with unmatched compute budgets. The archived prompt, response, patch, and evaluation files reproduce the scores.

## How this connects to the project

Task 1 establishes the generator, scoring protocol, and frozen-editor baseline. Task 2 can reuse the same protocol across new checkpoints and fault types to compare a trained editor against its own frozen baseline. Task 3 can compare recovery and preservation at matched data access and measured compute budgets, with a simple search baseline for known fault families. WSP-Gym already establishes planted-fault repair as a benchmark. A useful follow-up is the matched few-example comparison and a separate condition where the desired rule changes on a healthy checkpoint.

[WSP-Gym](https://github.com/emeraldant/WSP-Gym)
