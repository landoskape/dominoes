"""Train a TD(lambda) value agent against a table of opponents.

Covers the old trainValueAgent, multiStageTraining and compareLambda scripts:

- one opponent:            ``--opponents doubleAgent`` (the default)
- several training stages: ``--opponents dominoAgent persistentLineAgent`` (trains against each in turn)
- mixed opponents:         ``--opponents agentA+agentB+doubleAgent`` (each seat of each game draws one of them)
- compare lambdas:         ``--lam 0.2 0.5 0.8`` (trains a fresh agent for each, then tests it with learning off)

Opponents are agent types or saved agents (.pt names in
experiments/savedNetworks, or paths). Saved agents don't learn here, and need a
``--name`` for the run, since their own names are too long to build one from.

The trained agent is saved to experiments/savedNetworks as a .pt file (load it
with ``dominoes.load_agent``); its per-game scores and training settings go to
experiments/savedResults as an .npz file of the same name. The name is built
from the settings, including the domino set and player count (the network's
input size depends on both), plus a run number, so training with the same
settings again saves a new run instead of overwriting, e.g.
``trainValueAgent_lineValueAgent_d9_p4_lineAll_withReplay_against_doubleAgent_run1``.

An agent can train at a mix of table sizes and domino sets: ``--num-players 3 4 5
--highest 9 12`` draws both for each game at random, and the agent can then play
with up to that many players (8 for the attention agents) and any set up to the
largest. Scores are saved padded with NaN up to the largest table, with the table
size and set of each game in ``<stage>_num_players`` and ``<stage>_highest``.

``--max-line-length`` sets the longest line a line agent summarises (every
agent but ``basicValueAgent``). The default, no limit, visits every line of
the hand; give a number to cut lines short, as agents trained before this flag
did (10). The limit is part of the run name (``lineAll`` or ``line10``).

``--search-width`` makes the search through the lines of the hand a capped one,
which hands of more than about 20 dominoes need (see ``LineValueAgent``);
``--search-turns`` sets how far the search agents look ahead (default 14 turns).
When given, they are part of the run name.

``--start-from`` starts from a saved agent instead of a new one, e.g. an
``attTileValueAgent`` that already learned which dominoes will be left (see
pretrain_tiles.py). ``--rehearse`` keeps it practising that on recorded
positions while it learns to win, one small step per hand.

``--continue-run N`` loads run N of the agent these settings name and trains it
for ``--games`` more games against the last opponent, saving over run N and
appending to its scores. Every setting that shapes training (agent, opponents,
domino set, players, replay, lambda, rounds, seating, max line length) must
match the run's, or the script stops; only the number of games, test games, seed and device can
differ.

Examples::

    python experiments/train_value_agent.py --agent lineValueAgent --highest 12 --games 3000
    python experiments/train_value_agent.py --agent lineValueAgent --highest 12 --games 3000 --continue-run 1
    python experiments/train_value_agent.py --agent attSearchValueAgent --highest 9 12 --num-players 3 4 5 --search-width 100
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from dominoes import DominoGame, load_agent
from dominoes.agents import AGENTS, AttCnnLineValueAgent, AttSearchValueAgent, DominoAgent, LineValueAgent, ValueAgent

from experiments.common import PLAY_DEVICE, TRAIN_DEVICE, FIGURES, NETWORKS, RESULTS, ensure_dirs, next_run, run_name, value_agent_name, weights_path
from experiments.pretrain_tiles import Rehearsal

VALUE_AGENTS = [name for name, cls in AGENTS.items() if issubclass(cls, ValueAgent) and cls is not ValueAgent]


class Tables:
    """The tables an agent trains at: a game for every mix of table size, domino set and opponents.

    Games are reused, and share their opponents: a saved agent is loaded once
    for every seat it may have to fill.

    Parameters
    ----------
    agent : ValueAgent
        The agent being trained; it always has seat 0.
    opponents : str
        Who can fill the other seats, separated by ``+``: names of agent types or of saved agents.
    args : argparse.Namespace
        The script's settings.
    rng : numpy Generator
        Random source for the opponents and games.
    """

    def __init__(self, agent: ValueAgent, opponents: str, args: argparse.Namespace, rng: np.random.Generator):
        self.agent, self.opponents, self.args, self.rng = agent, opponents.split("+"), args, rng
        self.seated: dict[tuple, DominoAgent] = {}
        self.games: dict[tuple, DominoGame] = {}

    def opponent(self, name: str, copy: int, num_players: int, highest: int) -> DominoAgent:
        """The ``copy``-th agent called ``name``, for this table."""
        key = (name, copy, num_players, highest) if name in AGENTS else (name, copy)  # saved agents move between tables
        if key not in self.seated:
            if name in AGENTS:
                self.seated[key] = AGENTS[name](num_players, highest, device=self.args.device, rng=self.rng)
            else:
                self.seated[key] = load_agent(weights_path(name), device=PLAY_DEVICE, rng=self.rng)
        return self.seated[key]

    def game(self, num_players: int, highest: int) -> DominoGame:
        """A game at this table, with opponents drawn at random."""
        names = self.opponents * (num_players - 1)
        if len(self.opponents) > 1:
            names = sorted(self.rng.choice(self.opponents, size=num_players - 1).tolist())
        key = (num_players, highest, *names)
        if key not in self.games:
            others = [self.opponent(name, names[:i].count(name), num_players, highest) for i, name in enumerate(names)]
            self.games[key] = DominoGame(highest, [self.agent, *others], shuffle_agents=not self.args.fixed_seats, rng=self.rng)
        return self.games[key]


def play(agent, opponents: str, args, games: int, rng, label: str, rehearsal: Rehearsal | None = None) -> dict[str, np.ndarray]:
    """Play ``games`` games of ``agent`` (seat 0) against ``opponents`` (see :class:`Tables`).

    Each game's table size and domino set are drawn from ``args.num_players``
    and ``args.highest``. Scores and hand wins are padded with NaN past each
    game's table size. ``rehearsal`` takes one step per hand, after each game.
    """
    tables = Tables(agent, opponents, args, rng)
    width = max(args.num_players)
    scores = np.full((games, width), np.nan)
    hand_wins = np.full((games, width), np.nan)
    num_players, highest = (
        rng.choice(options, size=games) if len(options) > 1 else np.full(games, options[0]) for options in (args.num_players, args.highest)
    )
    progress = tqdm(zip(num_players.tolist(), highest.tolist()), desc=label, total=games)
    for g, (n, h) in enumerate(progress):
        game = tables.game(n, h)
        game.play_game(rounds=args.rounds)
        if rehearsal is not None:
            rehearsal.practise(len(game.score))
        scores[g, :n] = game.total_score / len(game.score)
        hand_wins[g, :n] = np.mean(game.score == 0, axis=0)
        progress.set_postfix(agent=f"{scores[: g + 1, 0].mean():.2f}", opponents=f"{np.nanmean(scores[: g + 1, 1:]):.2f}")
        game.hands.clear()  # nothing reads the records
    return dict(score=scores, hand_wins=hand_wins, num_players=num_players, highest=highest)


def training_settings(args, lam: float) -> dict:
    """The settings a continued run must share with the run it continues."""
    settings = dict(
        agent=args.agent,
        opponents=args.opponents,
        highest=args.highest[0] if len(args.highest) == 1 else args.highest,  # an int, as saved before mixed tables
        num_players=args.num_players[0] if len(args.num_players) == 1 else args.num_players,
        replay=not args.no_replay,
        lam=lam,
        rounds=args.rounds,
        fixed_seats=args.fixed_seats,
    )
    if args.start_from is not None:
        settings |= dict(start_from=args.start_from, rehearse=args.rehearse)
    return settings | search_settings(args)


def search_settings(args) -> dict[str, int]:
    """The search settings that were given, as arguments of :class:`LineValueAgent` or :class:`AttSearchValueAgent`."""
    return {key: value for key in ("search_turns", "search_width") if (value := getattr(args, key)) is not None}


def table_settings(args) -> dict[str, int]:
    """The largest table a new agent has to play at, where it's more than the one it's built for."""
    settings = {}
    if len(args.num_players) > 1 and not issubclass(AGENTS[args.agent], AttCnnLineValueAgent):  # those take up to 8 anyway
        settings["max_players"] = max(args.num_players)
    if len(args.highest) > 1:
        settings["max_highest"] = max(args.highest)
    return settings


def load_run(name: str, args, lam: float | None, rng: np.random.Generator) -> tuple[ValueAgent, dict[str, np.ndarray]]:
    """Load a saved run to keep training it, with its saved scores.

    Raises
    ------
    FileNotFoundError
        If the run's weights or results aren't saved.
    ValueError
        If the run was trained with different settings.
    """
    weights, results_path = NETWORKS / f"{name}.pt", RESULTS / f"{name}.npz"
    for path in (weights, results_path):
        if not path.exists():
            raise FileNotFoundError(f"can't continue {name}: {path} doesn't exist")
    agent = load_agent(weights, device=args.device, rng=rng, learning=True)
    if isinstance(agent, LineValueAgent) and agent.max_line_length != args.max_line_length:
        raise ValueError(
            f"can't continue {name} with a different --max-line-length (saved {agent.max_line_length}, requested {args.max_line_length})"
        )
    with np.load(results_path) as saved:
        results = {k: saved[k] for k in saved.files}
    saved_settings = json.loads(str(results.pop("settings")))
    settings = training_settings(args, agent.lam if lam is None else lam)
    if settings != saved_settings:
        diff = {k: (saved_settings.get(k), v) for k, v in settings.items() if saved_settings.get(k) != v}
        raise ValueError(f"can't continue {name} with different settings (saved, requested): {diff}")
    for key in [k for k in results if k.endswith("_num_players")]:  # runs from before mixed sets didn't save each game's
        results.setdefault(key.replace("_num_players", "_highest"), np.full(len(results[key]), args.highest[0]))
    return agent, results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", choices=VALUE_AGENTS, default="lineValueAgent")
    parser.add_argument(
        "--opponents", nargs="+", default=["doubleAgent"], help="per training stage, an agent type or saved agent, or several joined by +"
    )
    parser.add_argument("--games", type=int, default=3000, help="training games per stage")
    parser.add_argument("--test-games", type=int, default=0, help="games played with learning off after training")
    parser.add_argument("--lam", type=float, nargs="+", default=[None], help="lambda value(s); one agent is trained per value")
    parser.add_argument("--no-replay", action="store_true", help="turn off the replay buffer")
    parser.add_argument("--num-players", type=int, nargs="+", default=[4], help="table size(s); several draw one per game")
    parser.add_argument("--highest", type=int, nargs="+", default=[9], help="highest domino in the set; several draw one per game")
    parser.add_argument("--rounds", type=int, default=None, help="hands per game (default: highest + 1)")
    parser.add_argument("--max-line-length", type=int, default=None, help="longest line a line agent summarises (default: no limit)")
    parser.add_argument("--search-turns", type=int, default=None, help="turns a search agent looks ahead (default: 14)")
    parser.add_argument("--search-width", type=int, default=None, help="partial lines a line agent keeps per open value (default: visit every line)")
    parser.add_argument("--fixed-seats", action="store_true", help="don't shuffle seats each hand")
    parser.add_argument("--start-from", default=None, help="saved agent of the same type to start from (default: a new agent)")
    parser.add_argument("--rehearse", nargs="+", default=None, help="recorded positions an attTileValueAgent keeps predicting dominoes in")
    parser.add_argument("--continue-run", type=int, default=None, metavar="N", help="keep training run N of these settings")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=TRAIN_DEVICE)
    parser.add_argument("--name", default=None, help="output name, before the run number (default built from the settings)")
    parser.add_argument("--nosave", action="store_true")
    parser.add_argument("--noshow", action="store_true")
    args = parser.parse_args()
    if args.noshow:
        plt.switch_backend("Agg")  # no window: skip the interactive backend
    if args.continue_run is not None and len(args.lam) > 1:
        parser.error("--continue-run continues one run; give at most one --lam")
    args.num_players, args.highest = sorted(set(args.num_players)), sorted(set(args.highest))
    if args.name is None and any(name not in AGENTS for stage in args.opponents for name in stage.split("+")):
        parser.error("training against saved agents needs a --name")
    line_agent = issubclass(AGENTS[args.agent], LineValueAgent)
    if args.max_line_length is not None and not line_agent:
        parser.error(f"{args.agent} doesn't summarise lines; --max-line-length is for line agents")

    if search_settings(args) and (args.start_from is not None or not line_agent):
        parser.error("--search-turns and --search-width are for new line agents")
    if args.search_turns is not None and not issubclass(AGENTS[args.agent], AttSearchValueAgent):
        parser.error(f"{args.agent} doesn't look a number of turns ahead; --search-turns is for search agents")
    if args.rehearse is not None and args.agent != "attTileValueAgent":
        parser.error(f"{args.agent} doesn't predict dominoes; --rehearse is for attTileValueAgent")

    rng = np.random.default_rng(args.seed)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    base_name = args.name or value_agent_name(
        args.agent, args.highest, args.num_players, args.opponents, replay=not args.no_replay, max_line_length=args.max_line_length
    )
    if args.name is None:
        base_name += "".join(f"_{key.replace('_', '')}{value}" for key, value in search_settings(args).items())
    if args.start_from is not None and args.name is None:
        base_name += f"_from_{weights_path(args.start_from).stem}" + ("_rehearsed" if args.rehearse else "")

    histories = {}  # run name -> its per-game training scores, for the plot
    for lam in args.lam:
        base = base_name if lam is None or len(args.lam) == 1 else f"{base_name}_lam{lam}"

        if args.continue_run is not None:
            name = run_name(base, args.continue_run)
            agent, results = load_run(name, args, lam, rng)
            stages = [len(args.opponents) - 1]  # more games against the last opponent
        else:
            name = base
            if args.start_from is None:
                settings = table_settings(args) | search_settings(args)
                agent = AGENTS[args.agent](args.num_players[0], args.highest[0], device=args.device, rng=rng, **settings)
            else:
                agent = load_agent(weights_path(args.start_from), device=args.device, rng=rng, learning=True)
                if agent.name != args.agent or not all(agent.supports_table(n, h) for n in args.num_players for h in args.highest):
                    raise ValueError(f"{args.start_from} is not a {args.agent} that can play at all these tables")
            if lam is not None:
                agent.lam = lam
            if line_agent:
                agent.max_line_length = args.max_line_length
            results = {}
            stages = range(len(args.opponents))
        agent.set_replay(not args.no_replay)
        rehearsal = Rehearsal(agent, args.rehearse) if args.rehearse else None

        for stage in stages:
            opponent = args.opponents[stage]
            out = play(agent, opponent, args, args.games, rng, f"{name} vs {opponent}", rehearsal)
            for k, v in out.items():
                key = f"stage{stage}_{k}"
                results[key] = np.concatenate((results[key], v)) if key in results else v
        if args.test_games:
            agent.set_learning(False)
            out = play(agent, args.opponents[-1], args, args.test_games, rng, f"{name} test")
            results.update({f"test_{k}": v for k, v in out.items()})  # tests the current weights, so replaces any earlier test

        if not args.nosave:
            ensure_dirs()
            if args.continue_run is None:
                name = run_name(base, next_run(base))
            games = " then ".join(f"{opp} ({len(results[f'stage{i}_score'])} games)" for i, opp in enumerate(args.opponents))
            description = f"{args.agent} (lambda={agent.lam}) trained against {games}"
            print(f"saved {agent.save(NETWORKS / name, description=description)}")
            np.savez(RESULTS / name, settings=json.dumps(training_settings(args, agent.lam)), **results)
        histories[name] = np.concatenate([results[f"stage{i}_score"] for i in range(len(args.opponents))])

    if args.nosave and args.noshow:
        return  # the figure would be neither saved nor shown

    # running average of the agent's score per hand vs its opponents', per training run
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, score in histories.items():
        window = max(1, len(score) // 50)
        kernel = np.ones(window) / window
        ax.plot(np.convolve(score[:, 0] - np.nanmean(score[:, 1:], axis=1), kernel, mode="valid"), label=name)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Game")
    ax.set_ylabel("Agent score/hand minus opponents' (lower is better)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    if not args.nosave:
        fig.savefig(FIGURES / f"{next(iter(histories)) if len(histories) == 1 else base_name + '_lam_sweep'}.png")
    if not args.noshow:
        plt.show()


if __name__ == "__main__":
    main()
