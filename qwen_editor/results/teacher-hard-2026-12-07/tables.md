## k = 5 labeled examples: 541 sparse-fault test cases on 126 networks (multitask, multitask_hard)
Teacher: 535 patches with edits, 0 with no edits, 6 unanswered, 0 invalid. The last three kinds leave the network as it was.

| Method | Accuracy [95% interval] | gaussian | blackout | swap | sign_w2 | sign_w1 | swap_w1 | Recovered | Preserved | Exact repairs | Teacher minus method | Cases better / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No edit | 87.4 [86.6, 88.1] | 79.9 | 90.3 | 86.9 | 88.7 | 89.5 | 93.5 | 0.0% | 100.0% | 0 | +10.1 [+9.3, +10.9] | 494 / 30 |
| AdamW, tuned | 95.4 [94.4, 96.3] | 93.0 | 97.6 | 95.5 | 96.2 | 96.4 | 94.2 | 78.5% | 97.8% | 0 | +2.2 [+1.5, +2.9] | 288 / 110 |
| AdamW, tuned, 6 weights (old method) | 89.8 [88.9, 90.7] | 86.5 | 89.8 | 89.9 | 89.8 | 91.1 | 93.8 | 24.1% | 99.3% | 0 | +7.7 [+6.9, +8.5] | 459 / 50 |
| Outlier reset | 94.0 [92.8, 95.2] | 99.8 | 90.6 | 92.8 | 91.2 | 93.6 | 94.5 | 62.5% | 98.6% | 0 | +3.5 [+2.2, +4.8] | 269 / 82 |
| Search: reset or swap | 97.5 [96.8, 98.1] | 99.8 | 96.8 | 96.7 | 96.4 | 98.1 | 96.4 | 85.4% | 99.3% | 4 | +0.0 [-0.5, +0.5] | 176 / 121 |
| Greedy search, told the fault type | 97.9 [97.5, 98.3] | 99.8 | 96.9 | 95.9 | 98.8 | 98.1 | 96.5 | 85.8% | 99.7% | 79 | -0.4 [-0.9, +0.2] | 186 / 128 |
| Qwen before training | 88.4 [86.9, 89.7] | 82.8 | 91.5 | 87.8 | 90.5 | 89.6 | 91.7 | 16.2% | 98.9% | 0 | +9.1 [+7.9, +10.5] | 448 / 46 |
| Qwen after SFT | 90.2 [88.8, 91.5] | 86.8 | 89.4 | 90.0 | 91.5 | 91.8 | 92.0 | 41.0% | 97.3% | 19 | +7.3 [+5.9, +8.7] | 350 / 67 |
| Qwen after SFT, best of 8 | 94.9 [93.8, 95.8] | 97.9 | 95.2 | 92.9 | 94.9 | 94.3 | 93.3 | 73.8% | 97.9% | 38 | +2.7 [+1.8, +3.6] | 232 / 96 |
| Sonnet teacher | 97.5 [97.0, 98.1] | 99.1 | 99.0 | 97.2 | 98.5 | 95.4 | 96.0 | 92.0% | 98.3% | 15 | | |

## k = 0 labeled examples: 288 sparse-fault test cases on 126 networks (multitask_hard)
Teacher: 93 patches with edits, 174 with no edits, 21 unanswered, 0 invalid. The last three kinds leave the network as it was.

| Method | Accuracy [95% interval] | sign_w2 | sign_w1 | swap_w1 | Recovered | Preserved | Exact repairs | Teacher minus method | Cases better / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No edit | 90.0 [89.1, 90.8] | 88.7 | 89.5 | 93.5 | 0.0% | 100.0% | 0 | +1.2 [+0.5, +2.0] | 54 / 21 |
| AdamW, tuned | 90.0 [89.1, 90.8] | 88.7 | 89.5 | 93.5 | 0.0% | 100.0% | 0 | +1.2 [+0.5, +2.0] | 54 / 21 |
| AdamW, tuned, 6 weights (old method) | 90.0 [89.1, 90.8] | 88.7 | 89.5 | 93.5 | 0.0% | 100.0% | 0 | +1.2 [+0.5, +2.0] | 54 / 21 |
| Outlier reset | 92.8 [91.4, 94.2] | 91.2 | 93.6 | 94.5 | 45.1% | 98.1% | 0 | -1.6 [-3.2, -0.2] | 82 / 127 |
| Search: reset or swap | 90.0 [89.1, 90.8] | 88.7 | 89.5 | 93.5 | 0.0% | 100.0% | 0 | +1.2 [+0.5, +2.0] | 54 / 21 |
| Greedy search, told the fault type | 90.0 [89.1, 90.8] | 88.7 | 89.5 | 93.5 | 0.0% | 100.0% | 0 | +1.2 [+0.5, +2.0] | 54 / 21 |
| Qwen before training | 90.5 [89.5, 91.3] | 89.6 | 89.9 | 93.4 | 6.7% | 99.8% | 0 | +0.7 [-0.0, +1.5] | 70 / 62 |
| Qwen after SFT | 91.4 [89.9, 92.8] | 91.5 | 90.9 | 92.1 | 35.8% | 97.5% | 18 | -0.2 [-1.4, +1.1] | 103 / 114 |
| Sonnet teacher | 91.2 [90.1, 92.3] | 90.3 | 91.0 | 93.5 | 15.7% | 99.6% | 1 | | |

