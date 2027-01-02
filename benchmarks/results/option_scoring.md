Environment: torch 2.1.0, numpy 1.26.0, CPU threads 12, GPU NVIDIA GeForce RTX 3060

221 decisions from 20 hands; legal plays per decision: mean 3.2, max 10

## A. Same answers

Reference: the old code on CPU. 'Same choice' is the share of decisions where argmin picks the same play.

| agent | device | method | max abs diff in value | same choice |
|---|---|---|---|---|
| lineValueAgent | cpu | old: serial + loop features | 0.00e+00 | 100.0% |
| lineValueAgent | cpu | batched + loop features | 6.91e-06 | 100.0% |
| lineValueAgent | cpu | new: batched + vectorised features | 6.91e-06 | 100.0% |
| lineValueAgent | cuda | old: serial + loop features | 4.65e-06 | 100.0% |
| lineValueAgent | cuda | batched + loop features | 4.65e-06 | 100.0% |
| lineValueAgent | cuda | new: batched + vectorised features | 4.65e-06 | 100.0% |
| basicValueAgent | cpu | old: serial | 0.00e+00 | 100.0% |
| basicValueAgent | cpu | new: batched | 7.63e-06 | 100.0% |
| basicValueAgent | cuda | old: serial | 7.63e-06 | 100.0% |
| basicValueAgent | cuda | new: batched | 9.54e-06 | 100.0% |

## B. Time to score every option, per decision

| agent | device | method | time per decision | speed-up vs old on CPU |
|---|---|---|---|---|
| lineValueAgent | cpu | old: serial + loop features | 3.47 ms | 1.0x |
| lineValueAgent | cpu | batched + loop features | 2.62 ms | 1.3x |
| lineValueAgent | cpu | new: batched + vectorised features | 1.68 ms | 2.1x |
| lineValueAgent | cuda | old: serial + loop features | 4.23 ms | 0.8x |
| lineValueAgent | cuda | batched + loop features | 2.85 ms | 1.2x |
| lineValueAgent | cuda | new: batched + vectorised features | 1.72 ms | 2.0x |
| basicValueAgent | cpu | old: serial | 1.02 ms | 1.0x |
| basicValueAgent | cpu | new: batched | 596.9 us | 1.7x |
| basicValueAgent | cuda | old: serial | 1.23 ms | 0.8x |
| basicValueAgent | cuda | new: batched | 497.9 us | 2.0x |

## C. Network forward pass alone (lineValueAgent network)

Same random inputs on each device; time for the whole batch and per sample.

| batch | cpu batch | cpu per sample | cuda batch | cuda per sample | GPU speed-up | max |CPU-GPU| |
|---|---|---|---|---|---|---|
| 1 | 356.9 us | 356.9 us | 381.6 us | 381.6 us | 0.9x | 1.2e-06 |
| 4 | 757.9 us | 189.5 us | 375.0 us | 93.8 us | 2.0x | 3.8e-06 |
| 16 | 966.7 us | 60.4 us | 399.1 us | 24.9 us | 2.4x | 3.2e-06 |
| 64 | 1.72 ms | 26.9 us | 424.1 us | 6.6 us | 4.1x | 6.2e-06 |
| 256 | 4.23 ms | 16.5 us | 813.2 us | 3.2 us | 5.2x | 6.1e-06 |

