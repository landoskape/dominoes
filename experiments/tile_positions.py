"""Record positions from real hands, labelled with which dominoes are left after 1, 2, ... turns.

These are the training data for :mod:`experiments.pretrain_tiles`. Hands are
played by a mix of agents (``--players``, drawn for every seat), and from each
hand a few random moments are kept, seen from a random seat. Every position is
labelled in two ways:

- ideal: which dominoes would be left after the best 0, 1, ... turns on the
  player's own line (from :func:`dominoes.lines.dominoes_left_by_turn`);
- real: during which of the player's coming turns each domino was actually
  played in that hand, by anyone.

Examples::

    python experiments/tile_positions.py quick --players doubleAgent greedyAgent bestLineAgent dominoAgent --hands 100000
    python experiments/tile_positions.py strong --players <saved agent>.pt doubleAgent --weights 3 1 --seen-by <saved agent>.pt --hands 60000
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from dominoes import DominoGame, load_agent
from dominoes.agents import AGENTS, AttTileValueAgent, DominoAgent
from dominoes.agents.networks import SEARCH_TURNS
from dominoes.game import HandRecord
from dominoes.lines import dominoes_left_by_turn
from dominoes.state import GameState

from experiments.common import ROOT, weights_path

POSITIONS = ROOT / "experiments" / "savedPositions"
NEVER = 255  # turn_played of a domino nobody played


def make_player(name: str, num_players: int, highest: int, rng: np.random.Generator) -> DominoAgent:
    """A new agent from its class name, or a saved one from its weights."""
    if name in AGENTS:
        return AGENTS[name](num_players, highest, device="cpu", rng=rng)
    return load_agent(weights_path(name), device="cpu", rng=rng)


def turn_played(record: HandRecord, start: int, seat: int, dominoes: np.ndarray) -> np.ndarray:
    """During which of ``seat``'s turns, counting from move ``start``, each domino was played.

    1 is the seat's next turn (or the one it's in the middle of). A domino
    someone else plays counts towards the seat's following turn. 0 means played
    before ``start`` and :data:`NEVER` not played in this hand.
    """
    played = np.full(len(dominoes), NEVER, dtype=np.uint8)
    played[np.all(dominoes == record.hand_number, axis=1)] = 0
    turn = 0
    for move, (player, domino, _) in enumerate(record.moves):
        if domino is not None:
            played[domino] = 0 if move < start else turn + 1
        if move >= start and player == seat and (domino is None or dominoes[domino][0] != dominoes[domino][1]):
            turn += 1
    return played


def positions_in_hand(record: HandRecord, moments: list[tuple[int, int]], encoder: AttTileValueAgent) -> list[dict[str, np.ndarray]]:
    """The labelled positions before each ``(move, seat)`` of ``moments`` (sorted by move)."""
    dominoes, num_players = encoder.dominoes, len(record.deal)
    starting_double = int(np.where(np.all(dominoes == record.hand_number, axis=1))[0][0])
    first_player = next(seat for seat, hand in enumerate(record.deal) if starting_double in hand)
    hands = [set(hand) - {starting_double} for hand in record.deal]
    state = GameState.start(record.hand_number, starting_double, [len(hand) for hand in hands], first_player)
    encoder.set_table(num_players, encoder.highest)

    positions = []
    for move, (player, domino, location) in enumerate(record.moves):
        for seat in [s for m, s in moments if m == move]:
            encoder.set_seat(seat)
            hand = np.array(sorted(hands[seat]), dtype=int)
            ego = encoder.egocentric
            players, _, global_state = encoder.state_array(
                hand,
                state.played,
                ego(state.available),
                state.dummy_available,
                ego(state.hand_size),
                ego(state.cant_play),
                ego(state.didnt_play),
                ego(state.turn_counter),
                state.dummy_playable,
            )
            pips, left = dominoes_left_by_turn(dominoes, hand, int(state.available[seat]), SEARCH_TURNS)
            ideal = np.zeros((SEARCH_TURNS + 1, len(dominoes)), dtype=np.uint8)
            ideal[:, hand] = np.round(255 * left)
            positions.append(
                dict(
                    players=players.astype(np.float16),
                    global_state=global_state.astype(np.float16),
                    num_players=np.uint8(num_players),
                    ideal=ideal,
                    ideal_pips=pips.astype(np.int16),
                    turn_played=turn_played(record, move, seat, dominoes),
                )
            )
        if domino is not None:
            hands[player].remove(domino)
        state = state.apply(domino, location, player, dominoes).state
    return positions


def collect(seed: int, hands: int, args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Play ``hands`` hands and return their labelled positions, stacked."""
    torch.set_num_threads(1)
    rng = np.random.default_rng([args.seed, seed])
    encoder = AttTileValueAgent(max(args.num_players), args.highest, max_players=max(args.num_players), device="cpu")
    chance = np.array(args.weights or [1] * len(args.players)) / sum(args.weights or [1] * len(args.players))
    pool: dict[tuple[str, int, int], DominoAgent] = {}  # (name, table size, seat) -> agent, reused between hands
    positions = []
    for _ in range(hands):
        size = int(rng.choice(args.num_players))
        names = [args.players[i] for i in rng.choice(len(args.players), size=size, p=chance)]
        seers = [seat for seat, name in enumerate(names) if args.seen_by is None or name in args.seen_by]
        if not seers:
            seers = [0]
            names[0] = args.seen_by[int(rng.integers(len(args.seen_by)))]
        table = []
        for seat, name in enumerate(names):
            if (name, size, seat) not in pool:
                pool[name, size, seat] = make_player(name, size, args.highest, rng)
            table.append(pool[name, size, seat])
        game = DominoGame(args.highest, table, shuffle_agents=False, rng=rng)
        game.hand_number = int(rng.integers(args.highest + 1))
        game.play_hand(int(rng.integers(size)))
        record = game.hands[0]
        choices = [(move, seat) for move in range(len(record.moves)) for seat in seers]
        keep = rng.choice(len(choices), size=min(args.per_hand, len(choices)), replace=False)
        positions += positions_in_hand(record, sorted(choices[i] for i in keep), encoder)
    return {key: np.stack([p[key] for p in positions]) for key in positions[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="output file name in experiments/savedPositions")
    parser.add_argument("--players", nargs="+", required=True, help="agent names or saved weights; every seat draws one")
    parser.add_argument("--weights", type=float, nargs="+", default=None, help="how often to draw each of --players (default: equally)")
    parser.add_argument("--seen-by", nargs="+", default=None, help="only keep positions seen by these --players (default: any)")
    parser.add_argument("--num-players", type=int, nargs="+", default=[3, 4, 5], help="table sizes, drawn for every hand")
    parser.add_argument("--highest", type=int, default=9)
    parser.add_argument("--hands", type=int, default=100000)
    parser.add_argument("--per-hand", type=int, default=10, help="positions kept from each hand")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    slices = 4 * args.workers
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(partial(collect, hands=-(-args.hands // slices), args=args), range(slices)))
    POSITIONS.mkdir(parents=True, exist_ok=True)
    path = POSITIONS / f"{args.name}.npz"
    np.savez(path, highest=args.highest, **{key: np.concatenate([part[key] for part in parts]) for key in parts[0]})
    print(f"saved {sum(len(part['num_players']) for part in parts)} positions to {path.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
