"""Benchmark 2: ``LineValueAgent.line_features``, vectorised vs. the earlier loop version.

The line value agent computes this (6, num_dominoes) array once for its current
state and once per legal play it simulates. Inputs here are the real
(lines, hand) pairs from recorded decisions, plus larger stress cases built
from full-size hands.

Reports:

A. Same answers: every feature against the loop version (``reference.line_features_loop``
   with the same, current feature 2), plus how unstable the old feature 2 was.
B. Time per call, overall and by number of lines.
C. GPU: per-operation overhead, to show whether a torch-on-GPU version could pay off.

Run from the repo root: ``python benchmarks/bench_line_features.py``.
"""

import argparse

import numpy as np
import torch

from bench_common import collect_decisions, environment, fmt_time, line_agent, print_table, restore, time_it
from dominoes.lines import construct_lines
from reference import line_features_loop

NAMES = ["pips shed in line", "pips left after line", "expected pips left out", "own discounted value", "dominoes in line", "dominoes left over"]


def gather_cases(agent, num_hands: int, num_stress: int, seed: int):
    """(lines, hand) pairs: from recorded decisions, then random full-size hands."""
    cases = []
    for decision in collect_decisions(num_hands=num_hands, seed=seed):
        restore(agent, decision)
        cases.append((decision.line_sequence, decision.hand))
        for domino, location in zip(decision.dominoes, decision.locations):
            new_hand = decision.hand[decision.hand != domino]
            cases.append((agent.lines_after(int(domino), int(location)), new_hand))
    rng = np.random.default_rng(seed)
    for _ in range(num_stress):
        hand = rng.choice(agent.num_dominoes, size=14, replace=False)
        lines, _ = construct_lines(agent.dominoes, hand, int(rng.integers(agent.highest + 1)), max_length=agent.max_line_length)
        cases.append((lines, hand))
    return cases


def main(num_hands: int, num_stress: int, repeats: int) -> None:
    print(f"Environment: {environment()}\n")
    agent = line_agent()
    cases = gather_cases(agent, num_hands, num_stress, seed=0)
    num_lines = np.array([len(lines) for lines, _ in cases])
    print(f"{len(cases)} cases; lines per case: median {int(np.median(num_lines))}, max {num_lines.max()}\n")

    # ---- A. same answers
    old = [line_features_loop(agent, lines, hand)[:, hand] for lines, hand in cases]
    new = [agent.line_features(lines, hand)[:, hand] for lines, hand in cases]
    print("## A. Same answers\n")
    print("Vectorised (package) vs. loops (reference), per hand domino:\n")
    rows = []
    for i, name in enumerate(NAMES):
        diff = max(float(np.max(np.abs(o[i] - n[i]), initial=0.0)) for o, n in zip(old, new))
        scale = max(float(np.max(np.abs(o[i]), initial=0.0)) for o in old)
        rows.append([str(i), name, f"{diff:.1e}", f"{diff / scale:.1e}"])
    print_table(["feature", "meaning", "max abs diff", "relative to largest value"], rows)

    # the old feature 2 was mathematically the domino's value (or 0 if in every line), but unstable
    errors = []
    for lines, hand in cases:
        old_f2 = line_features_loop(agent, lines, hand, old_feature_2=True)[2, hand]
        in_every_line = np.array([all(int(d) in line for line in lines) for d in hand], dtype=bool)
        exact = np.where(in_every_line, 0.0, agent.domino_value[hand])
        errors.append(np.abs(old_f2 - exact))
    errors = np.concatenate(errors)
    print(
        f"For the record, the old feature 2 (version 1) on these cases: {np.mean(errors > 1e-6):.1%} of entries were off "
        f"its exact value by more than 1e-6, by up to {errors.max():.1f} pips.\n"
    )

    # ---- B. timing
    print("## B. Time per call (CPU, numpy)\n")
    groups = [("all", 1, 10**9), ("1", 1, 1), ("2-10", 2, 10), ("11-100", 11, 100), (">100", 101, 10**9)]
    rows = []
    for label, low, high in groups:
        subset = [c for c, n in zip(cases, num_lines) if low <= n <= high]
        if not subset:
            continue
        t_old = time_it(lambda: [line_features_loop(agent, lines, hand) for lines, hand in subset], repeats=repeats) / len(subset)
        t_new = time_it(lambda: [agent.line_features(lines, hand) for lines, hand in subset], repeats=repeats) / len(subset)
        rows.append([label, str(len(subset)), fmt_time(t_old), fmt_time(t_new), f"{t_old / t_new:.1f}x"])
    print_table(["lines per case", "cases", "loops (old)", "vectorised (new)", "speed-up"], rows)

    # ---- C. GPU
    if torch.cuda.is_available():
        print("## C. GPU\n")
        small = torch.rand(10, 12, device="cuda")
        t_op = time_it(lambda: small * 2.0, device="cuda", repeats=200, warmup=10)
        t_cpu = time_it(lambda: agent.line_features(*cases[0]), repeats=200, warmup=10)
        print(
            f"One elementwise op on a 10 x 12 GPU tensor (with sync): {fmt_time(t_op)}. "
            f"The whole vectorised numpy call on CPU: {fmt_time(t_cpu)}. "
            "The vectorised version is about 25 array operations on arrays of roughly lines x hand, so a torch-on-GPU "
            "port would cost about as much as the numpy version in launch overhead alone. Keep this on the CPU.\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, default=20, help="hands to play when collecting decisions")
    parser.add_argument("--stress", type=int, default=200, help="extra cases from random 14-domino hands")
    parser.add_argument("--repeats", type=int, default=3, help="timed repeats (median is reported)")
    args = parser.parse_args()
    main(args.hands, args.stress, args.repeats)
