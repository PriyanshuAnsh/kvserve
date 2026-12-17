| engine | rate (req/s) | output tok/s | p99 TTFT (s) | p50 TPOT (ms) | p99 latency (s) | peak running seqs |
|---|---|---|---|---|---|---|
| continuous | 8 | 728 | 0.08 | 35 | 13.0 | 50 |
| continuous | 16 | 1122 | 0.18 | 41 | 14.3 | 98 |
| continuous | 32 | 1319 | 3.44 | 46 | 15.5 | 99 |
| continuous | all at once | 1414 | 10.09 | 46 | 19.3 | 98 |
| vllm | 8 | 908 | 0.03 | 3 | 1.0 | 8 |
| vllm | 16 | 1782 | 0.04 | 3 | 1.0 | 13 |
| vllm | 32 | 3403 | 0.04 | 3 | 1.2 | 24 |
| vllm | all at once | 9924 | 1.88 | 6 | 2.7 | 92 |
