"""Rules of the game, the league, and saving/loading agents."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import dominoes
from dominoes import DominoGame, GameState, League, get_dominoes, num_dominoes
from dominoes.agents import AGENTS, DominoAgent, DoubleAgent, GreedyAgent, LineValueAgentSmall, PersistentLineAgent

HIGHEST = 9
DOMS = get_dominoes(HIGHEST)


def index_of(a, b):
    return int(np.where((DOMS[:, 0] == min(a, b)) & (DOMS[:, 1] == max(a, b)))[0][0])


def fresh_state(num_players=4, first_player=0):
    return GameState.start(HIGHEST, index_of(9, 9), [13, 14, 14, 13], first_player)


class TestTiles(unittest.TestCase):
    def test_set(self):
        self.assertEqual(len(DOMS), 55)
        self.assertEqual(num_dominoes(HIGHEST), 55)
        self.assertEqual(DOMS[0].tolist(), [0, 0])
        self.assertEqual(DOMS[-1].tolist(), [9, 9])


class TestGameState(unittest.TestCase):
    def test_apply_does_not_change_original(self):
        state = fresh_state()
        before = state.copy()
        state.apply(index_of(9, 4), 0, 0, DOMS)
        for field in state.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(state, field), getattr(before, field), err_msg=field)

    def test_play_on_own_line(self):
        result = fresh_state().apply(index_of(9, 4), 0, 0, DOMS)
        self.assertEqual(result.state.available[0], 4)
        self.assertEqual(result.direction, 1)  # (4|9) reversed onto a 9
        self.assertTrue(result.next_player)
        self.assertEqual(result.state.hand_size[0], 12)

    def test_double_gives_another_turn(self):
        state = fresh_state()
        state.available[0] = 4
        result = state.apply(index_of(4, 4), 0, 0, DOMS)
        self.assertFalse(result.next_player)
        np.testing.assert_array_equal(result.state.turn_counter, state.turn_counter)

    def test_pass_puts_penny_up(self):
        result = fresh_state().apply(None, None, 2, DOMS)
        self.assertTrue(result.state.cant_play[2])
        self.assertTrue(result.state.didnt_play[2])
        self.assertTrue(result.next_player)

    def test_playing_own_line_takes_penny_down(self):
        state = fresh_state().apply(None, None, 0, DOMS).state
        state = state.apply(index_of(9, 4), 0, 0, DOMS).state
        self.assertFalse(state.cant_play[0])

    def test_dummy_opens_when_every_line_started(self):
        state = fresh_state()
        for player in range(4):
            self.assertFalse(state.dummy_playable)
            state = state.apply(index_of(9, player), 0, player, DOMS).state
        self.assertTrue(state.dummy_playable)


class TestPlayOptions(unittest.TestCase):
    def agent_with(self, hand, state, seat=0):
        agent = DominoAgent(4, HIGHEST)
        agent.set_seat(seat)
        agent.serve(hand)
        agent.game_state(state, current_player=seat)
        return agent

    def test_only_own_line_at_start(self):
        agent = self.agent_with([index_of(9, 1), index_of(2, 3)], fresh_state())
        locations, dominoes_ = agent.play_options()
        self.assertEqual(locations.tolist(), [0])
        self.assertEqual(dominoes_.tolist(), [index_of(9, 1)])

    def test_penny_up_opens_a_line_to_others(self):
        state = fresh_state().apply(None, None, 2, DOMS).state  # seat 2 passes
        agent = self.agent_with([index_of(9, 1)], state)
        self.assertEqual(agent.play_options()[0].tolist(), [0, 2])

    def test_dummy_line(self):
        state = fresh_state()
        state.line_started[:] = True
        state.dummy_playable = True
        agent = self.agent_with([index_of(9, 1)], state)
        self.assertEqual(agent.play_options()[0].tolist(), [0, -1])


class TestGame(unittest.TestCase):
    def test_hands_end_correctly(self):
        rng = np.random.default_rng(1)
        game = DominoGame(HIGHEST, [GreedyAgent, DoubleAgent, PersistentLineAgent, DominoAgent], rng=rng)
        for counter in range(10):
            game.play_hand(counter)
            record = game.hands[-1]
            someone_out = np.any(game.state.hand_size == 0)
            all_passed = all(m[1] is None for m in record.moves[-(game.num_players + 1) :])
            self.assertTrue(someone_out or all_passed, f"hand {counter} ended early")
            played = sum(len(s) for s in record.line_sequence) + len(record.dummy_sequence)
            self.assertEqual(played + 1 + game.state.hand_size.sum(), num_dominoes(HIGHEST))

    def test_hand_numbers_count_down(self):
        game = DominoGame(HIGHEST, [GreedyAgent] * 4, rng=np.random.default_rng(0))
        game.play_game(rounds=12)
        self.assertEqual([h.hand_number for h in game.hands], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 9, 8])
        self.assertEqual(game.score.shape, (12, 4))

    def test_rejects_mismatched_agent(self):
        with self.assertRaises(ValueError):
            DominoGame(HIGHEST, [GreedyAgent(4, 6), GreedyAgent, GreedyAgent, GreedyAgent])


class TestLeague(unittest.TestCase):
    def test_play_games(self):
        league = League(HIGHEST, 4, rng=np.random.default_rng(0))
        league.add_agent_type(PersistentLineAgent, 2, max_line_length=8)
        league.add_agent_type(DoubleAgent, 2)
        league.add_agent_type(DominoAgent, 2)
        self.assertEqual(league.agents[0].max_line_length, 8)
        results = league.play_games(5, rounds=2, progress=False)
        self.assertEqual(results.elo.shape, (5, 6))
        self.assertAlmostEqual(sum(league.elo), 6 * 1500, places=6)  # ratings are zero-sum
        self.assertEqual(np.isnan(results.score).sum(axis=1).tolist(), [2] * 5)

    def test_rejects_unknown_attribute(self):
        with self.assertRaises(AttributeError):
            League(HIGHEST, 4).add_agent_type(DoubleAgent, 1, max_line_length=8)


class TestValueAgents(unittest.TestCase):
    def test_learning_with_replay_and_save_load(self):
        torch.manual_seed(0)
        agent = LineValueAgentSmall(4, HIGHEST, rng=np.random.default_rng(0))
        agent.prob_save_for_replay = 0.5
        game = DominoGame(HIGHEST, [agent, DoubleAgent, GreedyAgent, PersistentLineAgent], rng=np.random.default_rng(0))
        before = [p.clone() for p in agent.network.parameters()]
        game.play_game(rounds=3)
        self.assertGreater(agent.replay_buffer[0].size(0), 0)
        self.assertTrue(all(torch.isfinite(p).all() for p in agent.network.parameters()))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, agent.network.parameters())))

        agent.max_line_length = 7
        with tempfile.TemporaryDirectory() as tmp:
            path = agent.save(Path(tmp) / "agent", description="test")
            loaded = dominoes.load_agent(path)
        self.assertIsInstance(loaded, LineValueAgentSmall)
        self.assertEqual(loaded.max_line_length, 7)
        self.assertFalse(loaded.learning)
        for a, b in zip(agent.network.state_dict().values(), loaded.network.state_dict().values()):
            torch.testing.assert_close(a, b)

    def test_registry_names_unique(self):
        self.assertEqual(len(AGENTS), 16)


if __name__ == "__main__":
    unittest.main()
