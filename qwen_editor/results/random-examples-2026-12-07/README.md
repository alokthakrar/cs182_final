# Baselines when the labeled examples are drawn at random (2026-12-07)

**Bottom line.** The example-based baselines depend on being shown inputs the fault broke. With five random examples, tuned AdamW (91.2%) and the search (92.2%) fall below the outlier rule, which uses no examples (95.3%). They need about twenty random examples to match what they do with the prompt's five.

## Why this was run

The five examples in every prompt are not a random sample.

- **The generator picks them.** It takes up to three inputs the fault broke and fills the rest with inputs it did not break.
- **The k-example baselines show a broken input first.** So "one example" always means one known-broken input.
- **Broken inputs are rare.** A fault breaks about 15% of inputs, so a random example usually shows nothing wrong.

A user who does not already know where the model fails could not pick examples this way. `baselines.py --support random` draws the examples uniformly from the same support pool instead. AdamW is retuned on the validation cases at each number of examples, as before.

## Results on the 253 original-fault test cases

| Method | 1 example | 2 | 3 | 5 | 10 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AdamW, tuned, random examples | 86.8 | 88.3 | 89.6 | 91.2 | 93.6 | 94.8 |
| AdamW, tuned, the prompt's examples | 94.0 | 93.5 | 93.9 | 94.9 | | |
| Search, random examples | 86.8 | 88.5 | 89.7 | 92.2 | 95.3 | 97.3 |
| Search, the prompt's examples | 94.7 | 95.8 | 97.0 | 98.0 | | |
| Outlier reset (uses no examples) | 95.3 | 95.3 | 95.3 | 95.3 | 95.3 | 95.3 |
| No edit | 84.7 | 84.7 | 84.7 | 84.7 | 84.7 | 84.7 |

Random-example numbers are the mean of three draws. The three draws agree to within about a point; `tables.md` has the ranges and the other methods.

| Random examples asked for | Broken inputs among them, on average | Cases with at least one broken input |
| ---: | ---: | ---: |
| 1 | 0.16 | 16.5% |
| 2 | 0.34 | 31.2% |
| 3 | 0.50 | 41.9% |
| 5 | 0.85 | 59.6% |
| 10 | 1.67 | 81.6% |
| 20 | 2.97 | 94.5% |

- **"One example is enough" holds only for a broken one.** With one random example AdamW scores 86.8%, against 94.0% when the example is a known-broken input.
- **Five prompt examples are worth about twenty random ones.** Twenty random examples contain 2.97 broken inputs on average, about the three the prompt shows, and at twenty both methods are back near their prompt-example scores (94.8% against 94.9%, and 97.3% against 98.0%).
- **Below about ten random examples, the outlier rule is the best method here.** The search draws level at ten and passes it at twenty. AdamW does not pass it at twenty.
- **The old 6-weight AdamW does not improve with more random examples** (86% to 89% throughout). `sparse-adamw-2026-12-06` replaces that method.

## What this changes in the report

- The claim that gradient descent needs very little data should say what kind of data: a few inputs the fault is known to break.
- The comparison "five examples" favours every example-based method by the same selection, the trained editor and the teacher included. Their prompts use the same five.
- With a few randomly drawn examples, a method that reads the weights (here the outlier rule) is ahead on these faults.

## Limits

- **Original faults only.** These are the gaussian, blackout and swap faults, where the outlier rule is strong. On the harder faults it reaches only 92.8% with no examples, so the picture there may differ. That run has not been done.
- **No editor was run on random examples.** Neither the trained Qwen editor nor the Sonnet teacher has been given randomly drawn examples.
- **The gradient-selected 6-weight AdamW was not run on random examples** either.
- **Small networks have small pools.** At 6 and 7 input bits the support pool holds 8 and 16 inputs, so "20 examples" is 18.4 on average.

## Files

- `tables.md`: every method at every number of examples, with the range over the three draws, and the AdamW setting chosen at each.
- `summary.json`: the same numbers per draw.

The per-case scores are about 10 MB and are not stored. The docstring of `qwen_editor/summarize_random.py` has the commands that rebuild them, in about 25 minutes on a laptop CPU.
