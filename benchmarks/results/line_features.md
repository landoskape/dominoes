Environment: torch 2.1.0, numpy 1.26.0, CPU threads 12, GPU NVIDIA GeForce RTX 3060

1126 cases; lines per case: median 4, max 1366

## A. Same answers

Vectorised (package) vs. loops (reference), per hand domino:

| feature | meaning | max abs diff | relative to largest value |
|---|---|---|---|
| 0 | pips shed in line | 2.3e-13 | 2.3e-15 |
| 1 | pips left after line | 2.8e-14 | 1.5e-16 |
| 2 | expected pips left out | 6.8e-14 | 3.8e-15 |
| 3 | own discounted value | 6.8e-14 | 3.4e-15 |
| 4 | dominoes in line | 2.8e-14 | 2.8e-15 |
| 5 | dominoes left over | 8.9e-15 | 6.8e-16 |

For the record, the old feature 2 (version 1) on these cases: 13.7% of entries were off its exact value by more than 1e-6, by up to 29.9 pips.

## B. Time per call (CPU, numpy)

| lines per case | cases | loops (old) | vectorised (new) | speed-up |
|---|---|---|---|---|
| all | 1126 | 1.34 ms | 125.0 us | 10.7x |
| 1 | 390 | 28.3 us | 64.3 us | 0.4x |
| 2-10 | 335 | 132.1 us | 73.4 us | 1.8x |
| 11-100 | 267 | 1.20 ms | 119.7 us | 10.0x |
| >100 | 134 | 8.42 ms | 417.7 us | 20.2x |

## C. GPU

One elementwise op on a 10 x 12 GPU tensor (with sync): 13.3 us. The whole vectorised numpy call on CPU: 105.0 us. The vectorised version is about 25 array operations on arrays of roughly lines x hand, so a torch-on-GPU port would cost about as much as the numpy version in launch overhead alone. Keep this on the CPU.

