Environment: torch 2.16.0+cu132, numpy 2.5.5, CPU threads 12, GPU NVIDIA GeForce RTX 3060

## A. Same answers (lines of up to 12 dominoes)

| inputs | cases | same best line, forced doubles | same best line, every line |
|---|---|---|---|
| recorded games, double-9 | 223 | 100.0% | 100.0% |
| random 6-domino hands, double-9 | 20 | 100.0% | 100.0% |
| random 10-domino hands, double-9 | 20 | 100.0% | 100.0% |
| random 14-domino hands, double-9 | 20 | 100.0% | 100.0% |
| random 10-domino hands, double-12 | 20 | 100.0% | 100.0% |
| random 16-domino hands, double-12 | 20 | 100.0% | 100.0% |
| random 22-domino hands, double-12 | 20 | 100.0% | 100.0% |

## B. Time per call (CPU)

| inputs | list + score every line (old) | search, every line | search, forced doubles (new) | speed-up |
|---|---|---|---|---|
| recorded games, double-9 | 532.2 us | 21.0 us | 10.2 us | 52x |
| random 6-domino hands, double-9 | 32.5 us | 11.6 us | 9.4 us | 3x |
| random 10-domino hands, double-9 | 159.3 us | 12.0 us | 26.6 us | 6x |
| random 14-domino hands, double-9 | 2.64 ms | 42.3 us | 25.8 us | 102x |
| random 10-domino hands, double-12 | 50.8 us | 5.9 us | 9.0 us | 6x |
| random 16-domino hands, double-12 | 2.87 ms | 46.3 us | 23.0 us | 125x |
| random 22-domino hands, double-12 | 217.33 ms | 245.5 us | 115.7 us | 1879x |

