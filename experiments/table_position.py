"""Does table position matter?

Seat one strong agent with three random agents (fixed seats) and measure the
random agents' average score per hand by how many seats after the strong
agent they sit. Repeated for a few different strong agents.

Example::

    python experiments/table_position.py --rounds 1000
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from dominoes import DominoGame, load_agent
from dominoes.agents import DominoAgent, DoubleAgent, PersistentLineAgent

from experiments.common import PLAY_DEVICE, FIGURES, ensure_dirs, latest_run, value_agent_name, weights_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-players", type=int, default=4)
    parser.add_argument("--highest", type=int, default=9)
    parser.add_argument("--rounds", type=int, default=1000, help="hands played per strong agent")
    parser.add_argument(
        "--weights",
        default=None,
        help="trained line-value agent to include (default: the latest run trained against doubleAgent for this --highest and --num-players)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=PLAY_DEVICE)
    parser.add_argument("--nosave", action="store_true")
    parser.add_argument("--noshow", action="store_true")
    args = parser.parse_args()
    if args.noshow:
        plt.switch_backend("Agg")  # no window: skip the interactive backend
    if args.weights is None:
        args.weights = latest_run(value_agent_name("lineValueAgent", args.highest, args.num_players, ["doubleAgent"]))

    rng = np.random.default_rng(args.seed)
    strong = [
        DoubleAgent(args.num_players, args.highest, device=args.device, rng=rng),
        PersistentLineAgent(args.num_players, args.highest, device=args.device, rng=rng),
        load_agent(weights_path(args.weights), device=args.device, rng=rng),
    ]
    strong[1].max_line_length = 12

    score_per_hand = np.zeros((len(strong), args.num_players - 1))
    for idx, agent in enumerate(strong):
        table = [agent] + [DominoAgent] * (args.num_players - 1)
        game = DominoGame(args.highest, table, shuffle_agents=False, device=args.device, rng=rng)
        game.play_game(rounds=args.rounds, progress=True)
        score_per_hand[idx] = game.total_score[1:] / args.rounds
        print(f"against {agent.name}: random agents' score/hand by seat after it: {np.round(score_per_hand[idx], 2)}")

    fig = plt.figure()
    for idx, color in zip(range(len(strong)), "krb"):
        plt.plot(
            range(1, args.num_players),
            score_per_hand[idx],
            color=color,
            marker=".",
            markersize=10,
            linewidth=2.5,
            label=f"Against {strong[idx].name}",
        )
    lo, hi = score_per_hand.min(), score_per_hand.max()
    plt.ylim(lo - (hi - lo), hi + 1)
    plt.xticks(range(1, args.num_players))
    plt.xlabel("Seats after the stronger agent")
    plt.ylabel("Average score per hand")
    plt.legend(fontsize=12, loc="lower left")
    if not args.nosave:
        ensure_dirs()
        fig.savefig(FIGURES / "tablePositionMatters.png")
    if not args.noshow:
        plt.show()


if __name__ == "__main__":
    main()
