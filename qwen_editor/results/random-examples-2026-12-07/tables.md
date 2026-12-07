Pooled test accuracy on 253 test cases. Random: mean of 3 seeds (lowest to highest). Prompt: the stored run on the prompt's examples, a broken one first.

| Method | 1 random / 1 prompt | 2 random / 2 prompt | 3 random / 3 prompt | 5 random / 5 prompt | 10 random | 20 random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No edit | 84.7 (84.7 to 84.7) / 84.7 | 84.7 (84.7 to 84.7) / 84.7 | 84.7 (84.7 to 84.7) / 84.7 | 84.7 (84.7 to 84.7) / 84.7 | 84.7 (84.7 to 84.7) | 84.7 (84.7 to 84.7) |
| AdamW, tuned | 86.8 (86.2 to 87.4) / 94.0 | 88.3 (87.3 to 89.4) / 93.5 | 89.6 (89.2 to 90.0) / 93.9 | 91.2 (90.9 to 91.4) / 94.9 | 93.6 (93.0 to 94.0) | 94.8 (94.6 to 95.0) |
| AdamW, tuned, 6 weights (old method) | 87.9 (87.8 to 88.1) / 93.7 | 86.7 (86.0 to 87.5) / 91.4 | 88.7 (88.6 to 88.8) / 90.8 | 88.8 (88.2 to 89.3) / 88.4 | 86.3 (85.9 to 86.6) | 86.4 (86.2 to 86.7) |
| Search: reset or swap | 86.8 (86.1 to 87.2) / 94.7 | 88.5 (87.4 to 89.4) / 95.8 | 89.7 (89.2 to 90.0) / 97.0 | 92.2 (91.8 to 92.8) / 98.0 | 95.3 (94.4 to 95.8) | 97.3 (97.2 to 97.5) |
| Greedy search, told the fault type | 86.7 (85.9 to 87.3) / 94.7 | 88.4 (87.2 to 89.1) / 95.6 | 89.5 (88.9 to 89.7) / 96.7 | 91.9 (91.5 to 92.6) / 97.7 | 94.9 (94.1 to 95.3) | 97.0 (96.7 to 97.1) |
| Outlier reset (uses no examples) | 95.3 (95.3 to 95.3) / 95.3 | 95.3 (95.3 to 95.3) / 95.3 | 95.3 (95.3 to 95.3) / 95.3 | 95.3 (95.3 to 95.3) / 95.3 | 95.3 (95.3 to 95.3) | 95.3 (95.3 to 95.3) |

| Random examples asked for | Drawn on average | Broken inputs among them | Cases with at least one broken input | AdamW setting chosen on validation |
| ---: | ---: | ---: | ---: | --- |
| 1 | 1.0 | 0.16 | 16.5% | learning rate 0.003, 10 steps |
| 2 | 2.0 | 0.34 | 31.2% | learning rate 0.003, 10 steps |
| 3 | 3.0 | 0.50 | 41.9% | learning rate 0.003, 20 steps |
| 5 | 5.0 | 0.85 | 59.6% | learning rate 0.01, 5 steps |
| 10 | 9.8 | 1.67 | 81.6% | learning rate 0.003, 20 steps |
| 20 | 18.4 | 2.97 | 94.5% | learning rate 0.003, 20 steps |
