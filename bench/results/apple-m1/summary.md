| engine | rate (req/s) | output tok/s | p99 TTFT (s) | p50 TPOT (ms) | p99 latency (s) | peak running seqs |
|---|---|---|---|---|---|---|
| continuous | 0.5 | 58 | 0.50 | 35 | 13.0 | 7 |
| continuous | 1 | 106 | 0.53 | 49 | 17.7 | 14 |
| continuous | 2 | 165 | 0.57 | 72 | 23.8 | 28 |
| continuous | all at once | 190 | 9.35 | 180 | 38.9 | 64 |
| static | 0.5 | 53 | 14.40 | 44 | 26.5 | 11 |
| static | 1 | 80 | 23.86 | 57 | 33.3 | 21 |
| static | 2 | 92 | 39.69 | 63 | 50.7 | 21 |
| static | all at once | 98 | 54.22 | 66 | 76.4 | 21 |
| naive | 0.5 | 35 | 85.54 | 26 | 87.4 | 1 |
| naive | 1 | 37 | 138.42 | 26 | 140.2 | 1 |
| naive | 2 | 33 | 190.58 | 27 | 192.6 | 1 |
| naive | all at once | 33 | 220.11 | 28 | 223.1 | 1 |
