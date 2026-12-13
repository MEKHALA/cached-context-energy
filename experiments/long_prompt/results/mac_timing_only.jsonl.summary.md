# Long-prompt results: `results/mac_timing_only.jsonl`

## 1. Fresh prompts by length (medians)

| target | n | prompt tok | TTFT s | k tok/s | prefill J | J per 1k prompt tok | active J per 1k | decode J per out tok |
|---|---|---|---|---|---|---|---|---|
| 1,024 | 2 | 1,068 | 0.577 | 1.9 | - | - | - | - |
| 4,096 | 2 | 4,142 | 1.519 | 2.7 | - | - | - | - |
| 8,192 | 2 | 8,240 | 3.312 | 2.5 | - | - | - | - |
| 16,384 | 2 | 16,428 | 8.537 | 1.9 | - | - | - | - |

## 2. Agent turns: prefill, cached vs cache-busted (medians)

Ratio is cached / busted prefill energy (or TTFT when no energy was measured).

| turn | prompt tok | server cached tok | TTFT cached | TTFT busted | prefill J cached | prefill J busted | ratio |
|---|---|---|---|---|---|---|---|
| 0 | 3,122 | 2 | 1.249 | 1.311 | - | - | 0.953 |
| 1 | 4,288 | 3,122 | 0.557 | 1.565 | - | - | 0.356 |
| 2 | 5,456 | 4,288 | 0.589 | 2.000 | - | - | 0.294 |
| 3 | 6,624 | 5,456 | 0.630 | 2.531 | - | - | 0.249 |
| 4 | 7,790 | 6,624 | 0.684 | 3.065 | - | - | 0.223 |
| 5 | 8,956 | 7,791 | 0.729 | 3.683 | - | - | 0.198 |
| 6 | 10,128 | 8,958 | 0.780 | 4.321 | - | - | 0.181 |
| 7 | 11,292 | 10,126 | 0.839 | 5.305 | - | - | 0.158 |
| 8 | 12,460 | 11,292 | 0.878 | 5.907 | - | - | 0.149 |
| 9 | 13,628 | 12,460 | 0.966 | 6.853 | - | - | 0.141 |
| 10 | 14,795 | 13,627 | 0.970 | 7.938 | - | - | 0.122 |
| 11 | 15,960 | 14,794 | 1.010 | 8.938 | - | - | 0.113 |

## 3. Whole agent session (medians over repeats)

| condition | sessions | prompt tok (sum over calls) | time s | prefill J | decode J | total J | J per output tok |
|---|---|---|---|---|---|---|---|
| cached | 2 | 114,500 | 24.0 | - | - | - | - |
| bust | 2 | 114,498 | 68.4 | - | - | - | - |

_No energy measured (--power none): timing only._
