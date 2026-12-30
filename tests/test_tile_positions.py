"""Recorded positions are labelled with what really happened in the hand."""

import unittest

import numpy as np

import dominoes
from dominoes.agents import AttTileValueAgent, DoubleAgent, GreedyAgent
from dominoes.agents.networks import SEARCH_TURNS

from experiments.tile_positions import NEVER, positions_in_hand, turn_played


class TestTilePositions(unittest.TestCase):
    def hands(self):
        """One hand at each of several tables, with its agents."""
        for seed in range(6):
            game = dominoes.DominoGame(
                9, [DoubleAgent, GreedyAgent, GreedyAgent, DoubleAgent][: 3 + seed % 2], shuffle_agents=False, rng=np.random.default_rng(seed)
            )
            game.play_hand()
            yield game, game.hands[0]

    def test_turns_are_counted_from_the_seats_own_turns(self):
        for game, record in self.hands():
            values = game.dominoes
            for seat in range(game.num_players):
                for start in (0, len(record.moves) // 2):
                    # split the moves after start into the seat's turns; what the others play goes with its next turn
                    expected = np.full(len(values), NEVER)
                    turn, done = 1, {int(np.where((values == record.hand_number).all(axis=1))[0][0])} | {d for _, d, _ in record.moves[:start]}
                    expected[[d for d in done if d is not None]] = 0
                    for player, domino, _ in record.moves[start:]:
                        if domino is not None:
                            expected[domino] = turn
                        if player == seat and (domino is None or values[domino][0] != values[domino][1]):
                            turn += 1
                    np.testing.assert_array_equal(turn_played(record, start, seat, values), expected)

    def test_labels_agree_with_the_hand_and_its_score(self):
        encoder = AttTileValueAgent(4, 9, max_players=4)
        for game, record in self.hands():
            pips = game.dominoes.sum(axis=1)
            moments = [(move, seat) for move in (0, 5, 12) for seat in range(game.num_players)]
            for (_, seat), position in zip(moments, positions_in_hand(record, moments, encoder)):
                mine = position["global_state"][:55] > 0
                self.assertEqual(pips[mine & (position["turn_played"] == NEVER)].sum(), record.score[seat])
                np.testing.assert_array_equal(position["global_state"][55:110] > 0, position["turn_played"] == 0)
                self.assertEqual(position["ideal"].shape, (SEARCH_TURNS + 1, 55))
                self.assertFalse(position["ideal"][:, ~mine].any())
                np.testing.assert_allclose(position["ideal"] / 255 @ pips, position["ideal_pips"], atol=0.5)


if __name__ == "__main__":
    unittest.main()
