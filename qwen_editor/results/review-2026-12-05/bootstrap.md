Test set: 253 cases on 126 networks. 95% intervals from 10,000 cluster-bootstrap draws.

| Method | Recovery | Preservation | Accuracy (pooled) | Accuracy (per-case mean) |
| --- | ---: | ---: | ---: | ---: |
| No edit | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 84.7 [83.7, 85.5] | 84.4 [83.5, 85.3] |
| AdamW, pilot settings | 92.5 [90.4, 94.5] | 72.8 [70.2, 75.3] | 75.8 [73.8, 77.7] | 76.1 [74.7, 77.5] |
| AdamW, tuned, all weights | 78.2 [74.7, 81.8] | 97.9 [97.1, 98.5] | 94.9 [93.9, 95.8] | 95.2 [94.4, 95.8] |
| AdamW, tuned, output layer | 80.8 [77.1, 84.8] | 97.0 [96.1, 97.9] | 94.6 [93.4, 95.7] | 95.2 [94.4, 95.9] |
| AdamW, tuned, 6 weights | 32.5 [27.2, 38.4] | 98.6 [98.0, 99.1] | 88.4 [87.2, 89.7] | 88.8 [87.8, 89.8] |
| Heuristic: reset outlier | 74.4 [67.8, 80.9] | 99.1 [98.5, 99.6] | 95.3 [94.1, 96.5] | 96.1 [95.3, 96.9] |
| Search: reset or swap | 90.1 [86.8, 92.9] | 99.4 [98.9, 99.8] | 98.0 [97.4, 98.6] | 98.2 [97.7, 98.6] |
| Qwen3.5-4B, before training | 18.9 [11.9, 26.1] | 98.8 [97.2, 99.6] | 86.5 [85.1, 87.8] | 86.8 [85.7, 87.8] |
| Qwen, SFT on Sonnet patches | 32.0 [24.9, 39.3] | 99.3 [99.0, 99.6] | 89.0 [88.0, 90.1] | 90.6 [89.6, 91.6] |
| Qwen, SFT, best of 4 | 51.1 [42.3, 60.0] | 99.6 [99.4, 99.8] | 92.2 [91.0, 93.4] | 93.1 [92.2, 94.1] |
| Qwen, SFT on oracle patches | 34.8 [26.8, 43.9] | 97.1 [96.2, 97.9] | 87.5 [86.0, 89.1] | 90.0 [88.7, 91.3] |
| Oracle patch | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |

| Comparison | Pooled accuracy difference | Per-case mean difference | Cases better / worse |
| --- | ---: | ---: | ---: |
| Qwen, SFT on Sonnet patches minus Qwen3.5-4B, before training | 2.5 [1.0, 4.1] | 3.8 [2.6, 5.0] | 120 / 67 |
| Qwen, SFT, best of 4 minus Qwen, SFT on Sonnet patches | 3.2 [2.2, 4.3] | 2.5 [1.8, 3.3] | 96 / 32 |
| Qwen, SFT on oracle patches minus Qwen, SFT on Sonnet patches | -1.5 [-3.0, 0.0] | -0.5 [-1.5, 0.4] | 71 / 86 |
| AdamW, tuned, all weights minus Qwen, SFT, best of 4 | 2.7 [1.1, 4.3] | 2.0 [1.0, 3.1] | 123 / 102 |
| AdamW, tuned, 6 weights minus Qwen, SFT, best of 4 | -3.7 [-5.6, -1.9] | -4.3 [-5.6, -3.1] | 80 / 155 |
| Heuristic: reset outlier minus Qwen, SFT, best of 4 | 3.1 [1.7, 4.6] | 3.0 [1.9, 4.1] | 97 / 55 |
| Search: reset or swap minus Qwen, SFT, best of 4 | 5.8 [4.5, 7.2] | 5.1 [4.0, 6.1] | 130 / 32 |

Per-case mean accuracy by input size:

| Bits | Cases | Test inputs per case | No edit | AdamW, tuned, all weights | Search: reset or swap | Qwen3.5-4B, before training | Qwen, SFT on Sonnet patches | Qwen, SFT, best of 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 24 | 24 | 83.0 | 95.0 | 97.4 | 87.2 | 93.9 | 95.0 |
| 7 | 28 | 48 | 83.9 | 95.3 | 98.7 | 87.9 | 94.1 | 94.9 |
| 8 | 32 | 96 | 83.5 | 96.1 | 98.2 | 87.1 | 93.7 | 95.1 |
| 9 | 37 | 192 | 84.6 | 95.9 | 98.8 | 85.7 | 89.6 | 93.0 |
| 10 | 41 | 384 | 85.2 | 94.5 | 98.2 | 86.9 | 88.7 | 92.0 |
| 11 | 47 | 768 | 85.9 | 94.8 | 98.1 | 87.2 | 88.8 | 91.7 |
| 12 | 44 | 1536 | 84.0 | 94.8 | 97.8 | 86.1 | 88.7 | 92.2 |
