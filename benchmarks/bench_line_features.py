"""Benchmark 2: line features, numba kernel vs. listing the lines first.

The line value agent computes this (6, num_dominoes) array once for its current
state and once per legal play it simulates. ``dominoes.lines.line_features``
walks every line depth first in numba and summarises them as it goes (a
streaming softmax), without building the list of lines. Before, the lines were
built with ``construct_lines`` and summarised with numpy
(``reference.line_features_vectorised``), or earlier still with loops
(``reference.line_features_loop``). Inputs are the real (hand, open value)
pairs from recorded decisions, plus larger stress cases from full-size hands.

Reports:

A. Same answers: the kernel against the loop version over the same lines, with
   doubles forced (the package default) and without.
B. Time per call, by number of lines in the hand.

Run from the repo root: ``python benchmarks/bench_line_features.py``.
"""

import argparse

import numpy as np

from bench_common import collect_decisions, environment, fmt_time, line_agent, print_table, restore, time_it
from dominoes.lines import construct_lines, line_features
from reference import forced_double_lines, line_features_loop, line_features_vectorised

NAMES = ["pips shed in line", "pips left after line", "expected pips left out", "own discounted value", "dominoes in line", "dominoes left over"]


def gather_cases(agent, num_hands: int, num_stress: int, seed: int) -> list[tuple[np.ndarray, int]]:
    """(hand, open value) pairs: from recorded decisions and the plays simulated there, then random full-size hands."""
    cases = []
    for decision in collect_decisions(num_hands=num_hands, seed=seed):
        restore(agent, decision)
        cases.append((decision.hand, decision.available))
        for domino, location in zip(decision.dominoes, decision.locations):
            cases.append((decision.hand[decision.hand != domino], agent.line_start_after(int(domino), int(location))))
    rng = np.random.default_rng(seed)
    for _ in range(num_stress):
        cases.append((rng.choice(agent.num_dominoes, size=14, replace=False), int(rng.integers(agent.highest + 1))))
    return cases


def kernel(agent, hand, available, force_doubles=True):
    features = np.zeros((6, agent.num_dominoes))
    features[:, hand] = line_features(
        agent.dominoes, hand, available, agent.in_line_discount, agent.off_line_discount, agent.line_temperature, agent.max_line_length, force_doubles
    )
    return features


def main(num_hands: int, num_stress: int, repeats: int) -> None:
    print(f"Environment: {environment()}\n")
    agent = line_agent()
    cases = gather_cases(agent, num_hands, num_stress, seed=0)
    all_lines = [construct_lines(agent.dominoes, hand, available, max_length=agent.max_line_length)[0] for hand, available in cases]
    forced_lines = [forced_double_lines(agent.dominoes, hand, available, agent.max_line_length) for hand, available in cases]
    num_lines = np.array([len(lines) for lines in all_lines])
    num_forced = np.array([len(lines) for lines in forced_lines])
    print(f"{len(cases)} cases; lines per case: median {int(np.median(num_lines))}, max {num_lines.max()}")
    print(f"with doubles forced: median {int(np.median(num_forced))}, max {num_forced.max()}\n")

    # ---- A. same answers
    print("## A. Same answers\n")
    print("Numba kernel vs. loops (reference) over the same lines, per hand domino (max abs diff):\n")
    rows = []
    for force, lines_per_case in ((True, forced_lines), (False, all_lines)):
        old = [line_features_loop(agent, lines, hand)[:, hand] for lines, (hand, _) in zip(lines_per_case, cases)]
        new = [kernel(agent, hand, available, force)[:, hand] for hand, available in cases]
        rows.append(
            ["forced doubles" if force else "every line"]
            + [f"{max(float(np.max(np.abs(o[i] - n[i]), initial=0.0)) for o, n in zip(old, new)):.1e}" for i in range(6)]
        )
    print_table(["lines"] + NAMES, rows)

    # ---- B. timing
    print("## B. Time per call (CPU)\n")
    groups = [("all", 1, 10**9), ("1", 1, 1), ("2-10", 2, 10), ("11-100", 11, 100), (">100", 101, 10**9)]
    rows = []
    for label, low, high in groups:
        subset = [(c, lines) for c, lines, n in zip(cases, all_lines, num_lines) if low <= n <= high]
        if not subset:
            continue
        t_old = time_it(
            lambda: [
                line_features_vectorised(agent, construct_lines(agent.dominoes, h, a, max_length=agent.max_line_length)[0], h) for (h, a), _ in subset
            ],
            repeats=repeats,
        )
        t_all = time_it(lambda: [kernel(agent, h, a, False) for (h, a), _ in subset], repeats=repeats)
        t_new = time_it(lambda: [kernel(agent, h, a, True) for (h, a), _ in subset], repeats=repeats)
        n = len(subset)
        rows.append([label, str(n), fmt_time(t_old / n), fmt_time(t_all / n), fmt_time(t_new / n), f"{t_old / t_new:.1f}x"])
    print_table(["lines per case", "cases", "construct_lines + numpy (old)", "numba, every line", "numba, forced doubles (new)", "speed-up"], rows)
    print(
        "The agent also caches the features on (hand, open value) for the rest of the hand, which saves most calls in "
        "training (the plays it simulates often leave the same hand and open value).\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, default=20, help="hands to play when collecting decisions")
    parser.add_argument("--stress", type=int, default=200, help="extra cases from random 14-domino hands")
    parser.add_argument("--repeats", type=int, default=3, help="timed repeats (median is reported)")
    args = parser.parse_args()
    main(args.hands, args.stress, args.repeats)
