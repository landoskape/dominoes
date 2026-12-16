"""Train a TD(lambda) value agent against a table of opponents.

Covers the old trainValueAgent, multiStageTraining and compareLambda scripts:

- one opponent:            ``--opponents doubleAgent``
- several training stages: ``--opponents dominoAgent persistentLineAgent`` (trains against each in turn)
- compare lambdas:         ``--lam 0.2 0.5 0.8`` (trains a fresh agent for each, then tests it with learning off)

The trained agent is saved to experiments/savedNetworks as a .pt file (load it
with ``dominoes.load_agent``); per-game scores go to experiments/savedResults.

Example::

    python experiments/train_value_agent.py --agent lineValueAgent --opponents doubleAgent --games 3000
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from dominoes import DominoGame
from dominoes.agents import AGENTS, ValueAgent

from common import DEFAULT_DEVICE, FIGURES, NETWORKS, RESULTS, ensure_dirs

VALUE_AGENTS = [name for name, cls in AGENTS.items() if issubclass(cls, ValueAgent) and cls is not ValueAgent]


def play(agent, opponent: str, args, games: int, rng, label: str) -> dict[str, np.ndarray]:
    """Play ``games`` games of ``agent`` (seat 0) against three copies of ``opponent``."""
    table = [agent] + [AGENTS[opponent]] * (args.num_players - 1)
    game = DominoGame(args.highest, table, shuffle_agents=not args.fixed_seats, device=args.device, rng=rng)
    scores = np.zeros((games, args.num_players))
    hand_wins = np.zeros((games, args.num_players))
    for g in range(games):
        game.play_game(rounds=args.rounds)
        scores[g] = game.total_score / len(game.score)
        hand_wins[g] = np.mean(game.score == 0, axis=0)
        if (g + 1) % max(1, games // 10) == 0:
            print(
                f"{label}: game {g + 1}/{games}, mean score/hand (agent | opponents): {scores[: g + 1, 0].mean():.2f} | {scores[: g + 1, 1:].mean():.2f}"
            )
    return dict(score=scores, hand_wins=hand_wins)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", choices=VALUE_AGENTS, default="lineValueAgent")
    parser.add_argument("--opponents", nargs="+", choices=list(AGENTS), default=["dominoAgent"], help="one opponent type per training stage")
    parser.add_argument("--games", type=int, default=3000, help="training games per stage")
    parser.add_argument("--test-games", type=int, default=0, help="games played with learning off after training")
    parser.add_argument("--lam", type=float, nargs="+", default=[None], help="lambda value(s); one agent is trained per value")
    parser.add_argument("--no-replay", action="store_true", help="turn off the replay buffer")
    parser.add_argument("--num-players", type=int, default=4)
    parser.add_argument("--highest", type=int, default=9)
    parser.add_argument("--rounds", type=int, default=None, help="hands per game (default: highest + 1)")
    parser.add_argument("--fixed-seats", action="store_true", help="don't shuffle seats each hand")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--name", default=None, help="output name (default built from the settings)")
    parser.add_argument("--nosave", action="store_true")
    parser.add_argument("--noshow", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    base_name = args.name or (
        f"trainValueAgent_{args.agent}_" + ("" if args.no_replay else "withReplay_") + "against_" + "_then_".join(args.opponents)
    )

    results = {}
    for lam in args.lam:
        agent = AGENTS[args.agent](args.num_players, args.highest, device=args.device, rng=rng)
        if lam is not None:
            agent.lam = lam
        agent.set_replay(not args.no_replay)
        name = base_name if lam is None or len(args.lam) == 1 else f"{base_name}_lam{lam}"

        for stage, opponent in enumerate(args.opponents):
            out = play(agent, opponent, args, args.games, rng, f"{name} vs {opponent}")
            results.update({f"{name}/stage{stage}_{k}": v for k, v in out.items()})
        if args.test_games:
            agent.set_learning(False)
            out = play(agent, args.opponents[-1], args, args.test_games, rng, f"{name} test")
            results.update({f"{name}/test_{k}": v for k, v in out.items()})

        if not args.nosave:
            ensure_dirs()
            description = f"{args.agent} (lambda={agent.lam}) trained against {' then '.join(args.opponents)}, {args.games} games per stage"
            print(f"saved {agent.save(NETWORKS / name, description=description)}")

    if not args.nosave:
        np.savez(RESULTS / base_name, **{k.replace("/", "__"): v for k, v in results.items()})

    # running average of the agent's score per hand vs its opponents', per training run
    fig, ax = plt.subplots(figsize=(8, 5))
    window = max(1, args.games // 50)
    kernel = np.ones(window) / window
    for key, score in results.items():
        if key.endswith("score"):
            ax.plot(np.convolve(score[:, 0] - score[:, 1:].mean(axis=1), kernel, mode="valid"), label=key.replace("_score", ""))
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Game")
    ax.set_ylabel("Agent score/hand minus opponents' (lower is better)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    if not args.nosave:
        fig.savefig(FIGURES / f"{base_name}.png")
    if not args.noshow:
        plt.show()


if __name__ == "__main__":
    main()
