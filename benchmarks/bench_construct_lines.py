"""Benchmark 3: ``construct_lines`` with numpy at every step vs. plain Python lists.

``construct_lines`` enumerates every maximal line a hand can build onto an
open value. The earlier version (``reference.construct_lines_numpy``) called
``np.isin`` and ``np.where`` on the (small) hand at every node of the search;
the package version keeps a list of used flags and appends to one shared
sequence, backtracking as it goes.

Inputs: the hands the line value agent actually built lines for in recorded
games, plus random hands of 6, 10 and 14 dominoes (double-9 set) with random
open values, at the two line-length limits used by the agents (10 and 12).

Reports:

A. Same answers: identical sequences and directions, in the same order.
B. Time per call, by hand size and length limit.

There is no GPU comparison: this is a recursive search over Python lists with
no array maths to move to a GPU.

Run from the repo root: ``python benchmarks/bench_construct_lines.py``.
"""

import argparse

import numpy as np

from bench_common import collect_decisions, environment, fmt_time, print_table, time_it
from dominoes.lines import construct_lines
from dominoes.tiles import get_dominoes
from reference import construct_lines_numpy

HIGHEST = 9


def main(num_hands: int, num_random: int, repeats: int) -> None:
    print(f"Environment: {environment()}\n")
    dominoes = get_dominoes(HIGHEST)
    rng = np.random.default_rng(0)

    groups: dict[str, list[tuple]] = {}
    groups["recorded games, limit 10"] = [(d.hand, d.available, 10) for d in collect_decisions(num_hands=num_hands)]
    for size in (6, 10, 14):
        for limit in (10, 12):
            groups[f"random {size}-domino hands, limit {limit}"] = [
                (rng.choice(len(dominoes), size=size, replace=False), int(rng.integers(HIGHEST + 1)), limit) for _ in range(num_random)
            ]

    # ---- A. same answers
    print("## A. Same answers\n")
    rows = []
    for name, cases in groups.items():
        same = [construct_lines(dominoes, h, a, max_length=m) == construct_lines_numpy(dominoes, h, a, max_length=m) for h, a, m in cases]
        lines = [len(construct_lines(dominoes, h, a, max_length=m)[0]) for h, a, m in cases]
        rows.append([name, str(len(cases)), f"{np.mean(same):.1%}", f"{np.median(lines):.0f}", str(max(lines))])
    print_table(["inputs", "cases", "identical (same lines, same order)", "median lines", "max lines"], rows)

    # ---- B. timing
    print("## B. Time per call (CPU)\n")
    rows = []
    for name, cases in groups.items():
        t_old = time_it(lambda: [construct_lines_numpy(dominoes, h, a, max_length=m) for h, a, m in cases], repeats=repeats) / len(cases)
        t_new = time_it(lambda: [construct_lines(dominoes, h, a, max_length=m) for h, a, m in cases], repeats=repeats) / len(cases)
        rows.append([name, fmt_time(t_old), fmt_time(t_new), f"{t_old / t_new:.1f}x"])
    print_table(["inputs", "numpy (old)", "pure Python (new)", "speed-up"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, default=20, help="hands to play when collecting decisions")
    parser.add_argument("--random", type=int, default=50, help="random hands per size and limit")
    parser.add_argument("--repeats", type=int, default=3, help="timed repeats (median is reported)")
    args = parser.parse_args()
    main(args.hands, args.random, args.repeats)
