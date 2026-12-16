Environment: torch 2.1.0, numpy 1.26.0, CPU threads 12, GPU NVIDIA GeForce RTX 3060

## A. Same answers

| inputs | cases | identical (same lines, same order) | median lines | max lines |
|---|---|---|---|---|
| recorded games, limit 10 | 221 | 100.0% | 4 | 1297 |
| random 6-domino hands, limit 10 | 50 | 100.0% | 1 | 6 |
| random 6-domino hands, limit 12 | 50 | 100.0% | 1 | 8 |
| random 10-domino hands, limit 10 | 50 | 100.0% | 6 | 56 |
| random 10-domino hands, limit 12 | 50 | 100.0% | 8 | 47 |
| random 14-domino hands, limit 10 | 50 | 100.0% | 96 | 846 |
| random 14-domino hands, limit 12 | 50 | 100.0% | 128 | 814 |

## B. Time per call (CPU)

| inputs | numpy (old) | pure Python (new) | speed-up |
|---|---|---|---|
| recorded games, limit 10 | 1.45 ms | 70.0 us | 20.8x |
| random 6-domino hands, limit 10 | 75.8 us | 7.7 us | 9.8x |
| random 6-domino hands, limit 12 | 85.4 us | 7.1 us | 12.0x |
| random 10-domino hands, limit 10 | 508.7 us | 24.2 us | 21.0x |
| random 10-domino hands, limit 12 | 602.0 us | 27.7 us | 21.7x |
| random 14-domino hands, limit 10 | 8.33 ms | 386.7 us | 21.5x |
| random 14-domino hands, limit 12 | 12.25 ms | 518.7 us | 23.6x |

