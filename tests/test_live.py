"""LiveHand: following a hand from outside reproduces DominoGame."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from dominoes import DominoGame, get_dominoes
from dominoes.agents import BasicValueAgent, DoubleAgent, GreedyAgent, PersistentLineAgent
from dominoes.live import DUMMY, IllegalMove, LiveHand, default_hand_sizes

HIGHEST = 9
DOMS = get_dominoes(HIGHEST)


def index_of(a, b):
    return int(np.flatnonzero((DOMS[:, 0] == min(a, b)) & (DOMS[:, 1] == max(a, b)))[0])


def value_agent() -> BasicValueAgent:
    """An untrained basic value agent with fixed weights (learning off)."""
    torch.manual_seed(0)
    agent = BasicValueAgent(4, HIGHEST)
    agent.set_learning(False)
    return agent


def play_recorded_hand(game: DominoGame, seed: int):
    """Play one hand with fixed seats; return the record and the final state."""
    game.rng = np.random.default_rng(seed)
    game.play_hand()
    return game.hands[-1], game.state


def follow(record, my_seat: int, agent, check_advice: bool) -> LiveHand:
    """Enter a recorded hand into a LiveHand seen from ``my_seat``."""
    first_player = next(seat for seat, deal in enumerate(record.deal) if index_of(record.hand_number, record.hand_number) in deal)
    live = LiveHand(
        HIGHEST,
        len(record.deal),
        my_seat,
        record.deal[my_seat],
        record.hand_number,
        first_player,
        [len(d) for d in record.deal],
        agent,
    )
    for player, domino, location in record.moves:
        assert live.current_player == player
        if domino is None:
            if check_advice and player == my_seat:
                assert live.advise() == []
            live.pass_turn()
            continue
        line = DUMMY if location == -1 else (player + location) % live.num_players
        if check_advice and player == my_seat:
            best = live.advise()[0]
            assert best.recommended and (best.domino, best.line) == (domino, line), (best, domino, line)
        live.play(domino, line)
    return live


class TestLiveHand(unittest.TestCase):
    def assert_same_state(self, a, b):
        for field in a.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)

    def test_follows_game_from_every_seat(self):
        agents = [GreedyAgent, DoubleAgent, GreedyAgent, DoubleAgent]
        game = DominoGame(HIGHEST, agents, shuffle_agents=False)
        for seed in range(5):
            record, final_state = play_recorded_hand(game, seed)
            for seat in range(4):
                live = follow(record, seat, agents[seat](4, HIGHEST), check_advice=True)
                self.assertTrue(live.over)
                self.assert_same_state(live.state, final_state)
                self.assertEqual(live.my_pips(), record.score[seat])

    def test_value_agent_advice_matches_its_play(self):
        game = DominoGame(HIGHEST, [value_agent(), DoubleAgent, DoubleAgent, DoubleAgent], shuffle_agents=False)
        for seed in range(3):
            record, _ = play_recorded_hand(game, seed)
            follow(record, 0, value_agent(), check_advice=True)

    def test_line_agents_give_legal_advice(self):
        # Line agents replan every turn here, so their advice needn't match the game's play exactly.
        game = DominoGame(HIGHEST, [PersistentLineAgent, DoubleAgent, DoubleAgent, DoubleAgent], shuffle_agents=False)
        record, _ = play_recorded_hand(game, 0)
        live = follow(record, 0, PersistentLineAgent(4, HIGHEST), check_advice=False)
        self.assertTrue(live.over)

    def test_undo_replays_to_the_same_state(self):
        game = DominoGame(HIGHEST, [GreedyAgent] * 4, shuffle_agents=False)
        record, _ = play_recorded_hand(game, 1)
        live = follow(record, 2, GreedyAgent(4, HIGHEST), check_advice=False)
        partial = follow(
            SimpleNamespace(deal=record.deal, hand_number=record.hand_number, moves=record.moves[:-3]), 2, GreedyAgent(4, HIGHEST), False
        )
        for _ in range(3):
            live.undo()
        self.assertFalse(live.over)
        self.assert_same_state(live.state, partial.state)
        np.testing.assert_array_equal(live.hand, partial.hand)
        self.assertEqual(live.line_tiles, partial.line_tiles)

    def test_round_trip(self):
        game = DominoGame(HIGHEST, [GreedyAgent] * 4, shuffle_agents=False)
        record, _ = play_recorded_hand(game, 2)
        live = follow(record, 1, GreedyAgent(4, HIGHEST), check_advice=False)
        again = LiveHand.from_dict(live.to_dict(), GreedyAgent(4, HIGHEST))
        self.assert_same_state(again.state, live.state)
        self.assertEqual(again.to_dict(), live.to_dict())


class TestLiveRules(unittest.TestCase):
    def setUp(self):
        # I'm seat 1 with a hand that includes 9|4 and 4|4; seat 0 holds 9|9 and plays first.
        self.mine = [index_of(9, 4), index_of(4, 4), index_of(0, 1)]
        self.live = LiveHand(HIGHEST, 4, 1, self.mine, 9, 0, default_hand_sizes(HIGHEST, 4), GreedyAgent(4, HIGHEST))

    def test_setup(self):
        self.assertEqual(self.live.current_player, 0)
        self.assertEqual(self.live.state.hand_size.tolist(), [13, 3, 14, 13])

    def test_rejects_impossible_plays(self):
        live = self.live
        with self.assertRaises(IllegalMove):
            live.play(index_of(9, 4), 0)  # in my hand
        with self.assertRaises(IllegalMove):
            live.play(index_of(9, 3), 1)  # my line isn't open to seat 0
        with self.assertRaises(IllegalMove):
            live.play(index_of(3, 5), 0)  # doesn't match the open 9
        with self.assertRaises(IllegalMove):
            live.play(index_of(9, 3), DUMMY)  # dummy closed
        live.play(index_of(9, 3), 0)
        with self.assertRaises(IllegalMove):
            live.pass_turn()  # I can play 9|4
        with self.assertRaises(IllegalMove):
            live.play(index_of(9, 3), 1)  # already played

    def test_double_keeps_the_turn_and_advice(self):
        live = self.live
        live.pass_turn()  # seat 0
        self.assertTrue(live.my_turn)
        options = live.advise()
        self.assertEqual({(o.domino, o.line) for o in options}, {(index_of(9, 4), 1), (index_of(9, 4), 0)})
        live.play(index_of(9, 4), 1)
        self.assertFalse(live.my_turn)
        for _ in range(3):
            live.pass_turn()  # seats 2, 3, 0
        live.play(index_of(4, 4), 1)
        self.assertTrue(live.my_turn)  # a double plays again
        self.assertEqual(live.line_tiles[1], [(9, 4), (4, 4)])

    def test_blocked_hand_ends(self):
        live = self.live
        while not live.over:
            if live.my_turn and live.legal_plays():
                live.play(*live.legal_plays()[0])
            else:
                live.pass_turn()
        self.assertEqual(live.end_reason, "blocked")


if __name__ == "__main__":
    unittest.main()
