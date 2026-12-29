"""Benchmark 3: the best-line search vs. listing and scoring every line.

The best-line and persistent-line agents play the first domino of their best
line: the line onto their own open value with the highest score (discounted
pips shed minus discounted pips left in hand). ``dominoes.lines.best_line``
finds it with a numba branch-and-bound search that keeps only the best line so
far. Before, every line was listed with ``construct_lines`` and scored one at a
time in Python (``reference.best_line_listed``).

Inputs: the hands the persistent-line agent searched in recorded games, plus
random hands (double-9 and double-12 sets) with random open values.

Reports:

A. Same answers: the same best line (and score) as scoring every line, with
   doubles forced (the agents' default) and without.
B. Time per call, by hand size.

Run from the repo root: ``python benchmarks/bench_best_line.py``.
"""

import argparse

import numpy as np

from bench_common import collect_decisions, environment, fmt_time, print_table, time_it
from dominoes.agents import BestLineAgent
from dominoes.lines import best_line
from reference import best_line_listed

MAX_LENGTH = 12


def gather_groups(num_hands: int, num_random: int) -> dict[str, tuple[BestLineAgent, list[tuple]]]:
    """Named groups of (hand, open value) cases, each with an agent for its domino set."""
    rng = np.random.default_rng(0)
    groups = {}
    agent9 = BestLineAgent(4, 9)
    groups["recorded games, double-9"] = (agent9, [(d.hand, d.available) for d in collect_decisions(num_hands=num_hands)])
    for highest, sizes in ((9, (6, 10, 14)), (12, (10, 16, 22))):
        agent = agent9 if highest == 9 else BestLineAgent(4, highest)
        for size in sizes:
            cases = [(rng.choice(agent.num_dominoes, size=size, replace=False), int(rng.integers(highest + 1))) for _ in range(num_random)]
            groups[f"random {size}-domino hands, double-{highest}"] = (agent, cases)
    return groups


def main(num_hands: int, num_random: int, repeats: int) -> None:
    print(f"Environment: {environment()}\n")
    groups = gather_groups(num_hands, num_random)

    def search(agent, hand, available, force_doubles):
        return best_line(agent.dominoes, hand, available, agent.in_line_discount, agent.off_line_discount, MAX_LENGTH, force_doubles)

    # ---- A. same answers
    print(f"## A. Same answers (lines of up to {MAX_LENGTH} dominoes)\n")
    rows = []
    for name, (agent, cases) in groups.items():
        row = [name, str(len(cases))]
        for force_doubles in (True, False):
            same = []
            for hand, available in cases:
                line, score = search(agent, hand, available, force_doubles)
                expected_line, expected_score = best_line_listed(agent, hand, available, MAX_LENGTH, force_doubles)
                same.append(line == expected_line and (score is None or abs(score - expected_score) < 1e-9))
            row.append(f"{np.mean(same):.1%}")
        rows.append(row)
    print_table(["inputs", "cases", "same best line, forced doubles", "same best line, every line"], rows)

    # ---- B. timing
    print("## B. Time per call (CPU)\n")
    rows = []
    for name, (agent, cases) in groups.items():
        t_old = time_it(lambda: [best_line_listed(agent, h, a, MAX_LENGTH) for h, a in cases], repeats=repeats) / len(cases)
        t_all = time_it(lambda: [search(agent, h, a, False) for h, a in cases], repeats=repeats) / len(cases)
        t_new = time_it(lambda: [search(agent, h, a, True) for h, a in cases], repeats=repeats) / len(cases)
        rows.append([name, fmt_time(t_old), fmt_time(t_all), fmt_time(t_new), f"{t_old / t_new:.0f}x"])
    print_table(["inputs", "list + score every line (old)", "search, every line", "search, forced doubles (new)", "speed-up"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, default=20, help="hands to play when collecting decisions")
    parser.add_argument("--random", type=int, default=20, help="random hands per size")
    parser.add_argument("--repeats", type=int, default=3, help="timed repeats (median is reported)")
    args = parser.parse_args()
    main(args.hands, args.random, args.repeats)
