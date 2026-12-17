| engine | rate (req/s) | output tok/s | p99 TTFT (s) | p50 TPOT (ms) | p99 latency (s) | peak running seqs |
|---|---|---|---|---|---|---|
| continuous | 2 | 206 | 0.08 | 29 | 11.3 | 13 |
| continuous | 4 | 361 | 0.08 | 31 | 11.6 | 23 |
| continuous | 8 | 554 | 0.09 | 36 | 12.9 | 38 |
| continuous | 16 | 731 | 0.73 | 41 | 13.5 | 64 |
| continuous | all at once | 849 | 6.10 | 41 | 16.2 | 64 |
| static | 2 | 186 | 11.58 | 30 | 18.6 | 21 |
| static | 4 | 214 | 30.12 | 31 | 35.4 | 21 |
| static | 8 | 215 | 44.67 | 31 | 49.9 | 21 |
| static | 16 | 228 | 45.56 | 31 | 52.8 | 21 |
| static | all at once | 234 | 50.45 | 31 | 58.8 | 21 |
| vllm | 2 | 218 | 0.05 | 2 | 0.9 | 4 |
| vllm | 4 | 435 | 0.04 | 2 | 0.9 | 6 |
| vllm | 8 | 863 | 0.05 | 3 | 1.0 | 9 |
| vllm | 16 | 1686 | 0.05 | 3 | 1.1 | 11 |
| vllm | all at once | 6516 | 1.18 | 7 | 2.1 | 64 |
