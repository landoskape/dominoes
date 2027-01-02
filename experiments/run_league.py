"""Estimate ELO ratings for groups of agents playing in a league.

Each config defines groups of identical agents (several copies each, so
agents also meet their own kind). After many random tables, each group's
rating is the average over its copies and over the last part of the run.

Configs (replacing the old *ELOs.py scripts):
    basic       hand-crafted agents (old basicAgentELOs)
    best_line   best-line and persistent-line agents at several max line lengths (old bestLineAgentELOs)
    line_value  a trained line-value agent against the hand-crafted agents (old lineValueELOs)
    value       every trained value agent in --weights against the hand-crafted agents (old valueAgentELOs / evaluateReplay)

Example::

    python experiments/run_league.py line_value --num-games 1000
"""

import argparse
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np

from dominoes import League, load_agent
from dominoes.agents import BestLineAgent, DominoAgent, DoubleAgent, GreedyAgent, PersistentLineAgent, StupidAgent

from experiments.common import (
    PLAY_DEVICE,
    FIGURES,
    RESULTS,
    ensure_dirs,
    final_estimate,
    latest_run,
    latest_run_for_table,
    value_agent_name,
    weights_path,
)

# (label, function that adds `num` copies to the league and returns their indices)
Group = tuple[str, Callable[[League, int], list[int]]]


def rule_group(label: str, cls, **attributes) -> Group:
    return label, lambda league, num: league.add_agent_type(cls, num, **attributes)


def trained_group(label: str, weights: str) -> Group:
    def add(league: League, num: int) -> list[int]:
        return [league.add_agent(load_agent(weights_path(weights), device=league.device, rng=league.rng)) for _ in range(num)]

    return label, add


def hand_crafted() -> list[Group]:
    return [
        rule_group("bestLineAgent", BestLineAgent, max_line_length=12),
        rule_group("persistentLineAgent", PersistentLineAgent, max_line_length=12),
        rule_group("doubleAgent", DoubleAgent),
        rule_group("greedyAgent", GreedyAgent),
        rule_group("dominoAgent", DominoAgent),
        rule_group("stupidAgent", StupidAgent),
    ]


def make_groups(args) -> list[Group]:
    if args.config == "basic":
        return hand_crafted()
    if args.config == "best_line":
        lengths = (6, 8, 10, 12)
        return [rule_group(f"bestLineAgent({n})", BestLineAgent, max_line_length=n) for n in lengths] + [
            rule_group(f"persistentLineAgent({n})", PersistentLineAgent, max_line_length=n) for n in lengths
        ]
    if args.config == "line_value":
        return [trained_group("lineValueAgent", args.weights[0])] + hand_crafted()
    if args.config == "value":
        return [trained_group(w.removeprefix("trainValueAgent_").removesuffix(".pt"), w) for w in args.weights] + hand_crafted()
    raise ValueError(f"unknown config {args.config!r}")


def plot(names, group_elo, estimate, path=None):
    """ELO over games (left) and final ELO per group, highest first (right); bar labels name the line colors."""
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = [colors[i % len(colors)] for i in range(len(names))]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
    for elo, color in zip(group_elo.T, colors):
        ax[0].plot(elo, linewidth=2, c=color)
    ax[0].set_xlabel("Number of games")
    ax[0].set_ylabel("Average ELO")
    ax[0].set_ylim(0, 2000)
    order = np.argsort(estimate)[::-1]
    ax[1].barh(range(len(names)), np.asarray(estimate)[order], color=[colors[i] for i in order])
    ax[1].set_yticks(range(len(names)), [names[i] for i in order], fontsize=9)
    ax[1].invert_yaxis()  # highest ELO at the top
    ax[1].set_xlabel("ELO")
    ax[1].set_xlim(0, 2000)
    if path is not None:
        fig.savefig(path)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", choices=["basic", "best_line", "line_value", "value"])
    parser.add_argument("--num-players", type=int, default=4)
    parser.add_argument("--highest", type=int, default=9, help="highest domino in the set")
    parser.add_argument("--num-games", type=int, default=4000)
    parser.add_argument("--rounds", type=int, default=None, help="hands per game (default: highest + 1)")
    parser.add_argument("--num-each", type=int, default=4, help="copies of each agent group in the league")
    parser.add_argument("--fraction-estimate", type=float, default=0.25, help="final fraction of games averaged for the ELO estimate")
    parser.add_argument(
        "--weights",
        nargs="+",
        default=None,
        help="trained agents (.pt names in experiments/savedNetworks, or paths) for the line_value / value configs "
        "(default: the latest run of lineValueAgent trained against doubleAgent for this --highest and --num-players; "
        "the value config adds the most recently saved attCnnLineValueAgent whose table sizes include --num-players)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=PLAY_DEVICE)
    parser.add_argument("--name", default=None, help="output file name (default: league_<config>)")
    parser.add_argument("--nosave", action="store_true")
    parser.add_argument("--noshow", action="store_true")
    args = parser.parse_args()
    if args.noshow:
        plt.switch_backend("Agg")  # no window: skip the interactive backend
    if args.weights is None and args.config == "line_value":
        args.weights = [latest_run(value_agent_name("lineValueAgent", args.highest, args.num_players, ["doubleAgent"]))]
    if args.weights is None and args.config == "value":
        args.weights = [
            latest_run(value_agent_name("lineValueAgent", args.highest, args.num_players, ["doubleAgent"])),
            latest_run_for_table("attCnnLineValueAgent", args.highest, args.num_players, ["doubleAgent"]),
        ]

    league = League(args.highest, args.num_players, device=args.device, rng=np.random.default_rng(args.seed))
    groups = make_groups(args)
    members = [add(league, args.num_each) for _, add in groups]
    names = [label for label, _ in groups]

    results = league.play_games(args.num_games, rounds=args.rounds)
    group_elo = np.stack([results.elo[:, idx].mean(axis=1) for idx in members], axis=1)
    estimate = final_estimate(group_elo, args.fraction_estimate)
    group_score = np.array([np.nanmean(results.score[:, idx]) for idx in members])
    group_wins = np.array([np.nanmean(results.hand_wins[:, idx]) for idx in members])
    for name, e, s, w in sorted(zip(names, estimate, group_score, group_wins), key=lambda x: -x[1]):
        print(f"{name:>40}: ELO {e:7.1f} | score/hand {s:5.2f} | hands won {w:5.1%}")

    name = args.name or f"league_{args.config}"
    path = None
    if not args.nosave:
        ensure_dirs()
        np.savez(RESULTS / name, names=names, elo=results.elo, group_elo=group_elo, estimate=estimate, score=group_score, hand_wins=group_wins)
        path = FIGURES / f"{name}.png"
    plot(names, group_elo, estimate, path)
    if not args.noshow:
        plt.show()


if __name__ == "__main__":
    main()
