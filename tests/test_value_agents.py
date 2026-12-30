"""Value agents: line features, batched option scoring, and which saved agents load."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import dominoes
from dominoes.agents import (
    AttCnnLineValueAgent,
    AttGraphSearchValueAgent,
    AttGraphValueAgent,
    AttOpenHandsValueAgent,
    AttSearchValueAgent,
    AttTableGraphSearchValueAgent,
    AttTileValueAgent,
    BasicValueAgent,
    DoubleAgent,
    GreedyAgent,
    LineValueAgent,
    PersistentLineAgent,
)
from dominoes.agents.td import TDLambda
from dominoes.io import incompatibility
from dominoes.lines import construct_lines, line_features, pips_left_by_turn
from dominoes.state import GameState
from dominoes.tiles import get_dominoes, index_in_larger_set

from helpers import reference


def line_agent(seed: int = 0) -> LineValueAgent:
    torch.manual_seed(seed)
    agent = LineValueAgent(4, 9, rng=np.random.default_rng(seed))
    agent.set_learning(False)
    return agent


def kernel_features(agent, hand, available, force_doubles):
    features = np.zeros((6, agent.num_dominoes))
    features[:, hand] = line_features(
        agent.dominoes, hand, available, agent.in_line_discount, agent.off_line_discount, agent.line_temperature, agent.max_line_length, force_doubles
    )
    return features


class TestLineFeatures(unittest.TestCase):
    def cases(self, agent):
        """(hand, open value) from random hands of up to 15 dominoes."""
        rng = np.random.default_rng(1)
        for _ in range(80):
            hand = rng.choice(agent.num_dominoes, size=int(rng.integers(0, 16)), replace=False)
            yield hand, int(rng.integers(10))

    def test_matches_loop_version_over_every_line(self):
        agent = line_agent()
        for i, (hand, available) in enumerate(self.cases(agent)):
            with self.subTest(case=i):
                lines, _ = construct_lines(agent.dominoes, hand, available, max_length=agent.max_line_length)
                expected = reference.line_features_loop(agent, lines, hand)
                np.testing.assert_allclose(kernel_features(agent, hand, available, False), expected, rtol=1e-10, atol=1e-10)

    def test_forced_doubles_match_loop_version_over_forced_lines(self):
        agent = line_agent()
        for i, (hand, available) in enumerate(self.cases(agent)):
            with self.subTest(case=i):
                lines = reference.forced_double_lines(agent.dominoes, hand, available, agent.max_line_length)
                expected = reference.line_features_loop(agent, lines, hand)
                np.testing.assert_allclose(kernel_features(agent, hand, available, True), expected, rtol=1e-10, atol=1e-10)

    def test_feature_2_is_expected_pips_left_out(self):
        agent = line_agent()
        hand = np.array([0, 1, 2, 10, 54])
        features = agent.line_features(hand, 0)
        self.assertTrue(np.all(features[2, hand] >= 0))
        self.assertTrue(np.all(features[2, hand] <= agent.domino_value[hand]))
        # 54 (9|9) can't join a line that starts from 0, so its pips are always left out
        self.assertEqual(features[2, 54], agent.domino_value[54])
        np.testing.assert_array_equal(np.delete(features, hand, axis=1), 0)

    def test_no_length_limit(self):
        agent = line_agent()
        for i, (hand, available) in enumerate(self.cases(agent)):
            with self.subTest(case=i):
                unlimited = line_features(
                    agent.dominoes, hand, available, agent.in_line_discount, agent.off_line_discount, agent.line_temperature, None
                )
                whole_hand = line_features(
                    agent.dominoes, hand, available, agent.in_line_discount, agent.off_line_discount, agent.line_temperature, len(hand) + 1
                )
                np.testing.assert_array_equal(unlimited, whole_hand)

    def test_cached_per_hand(self):
        agent = line_agent()
        hand = np.array([0, 1, 2, 10, 54])
        first = agent.line_features(hand, 0)
        self.assertIs(agent.line_features(hand[::-1], 0), first)  # the order of the hand doesn't matter
        self.assertIsNot(agent.line_features(hand, 1), first)
        agent.serve(hand)
        agent.init_hand()
        self.assertEqual(len(agent._line_cache), 0)


class TestOptionScoring(unittest.TestCase):
    """Batched scoring gives the same values and choices as scoring one play at a time."""

    def check(self, agent):
        checked = 0
        select_play = agent.select_play

        def checking_select_play(engine=None):
            nonlocal checked
            locations, dominoes_ = agent.play_options()
            if len(locations) > 0:
                batched = agent.option_values(locations, dominoes_, engine)
                serial = reference.serial_option_values(agent, locations, dominoes_, engine)
                np.testing.assert_allclose(batched, serial, rtol=0, atol=1e-4)
                self.assertEqual(int(np.argmin(batched)), int(np.argmin(serial)))
                checked += 1
            return select_play(engine)

        agent.select_play = checking_select_play
        dominoes.DominoGame(9, [agent, PersistentLineAgent, DoubleAgent, GreedyAgent], rng=np.random.default_rng(3)).play_game(rounds=3)
        self.assertGreater(checked, 10)

    def test_line_value_agent(self):
        self.check(line_agent())

    def test_basic_value_agent(self):
        torch.manual_seed(0)
        agent = BasicValueAgent(4, 9, rng=np.random.default_rng(0))
        agent.set_learning(False)
        self.check(agent)


class TestSavedAgents(unittest.TestCase):
    def test_line_agent_round_trip(self):
        agent = line_agent()
        with tempfile.TemporaryDirectory() as tmp:
            loaded = dominoes.load_agent(agent.save(Path(tmp) / "line"))
        self.assertEqual(loaded.line_feature_version, LineValueAgent.line_feature_version)
        for a, b in zip(agent.network.parameters(), loaded.network.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_refuses_old_line_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = line_agent().save(Path(tmp) / "line")
            saved = torch.load(path, weights_only=False)
            del saved["parameters"]["line_feature_version"]  # as saved before Dec 2026
            torch.save(saved, path)
            self.assertIn("line feature version 1", incompatibility(saved))
            with self.assertRaisesRegex(ValueError, "retrain"):
                dominoes.load_agent(path)


class TestTDLambda(unittest.TestCase):
    """TDLambda gives the same weights as the plain loop over parameters it replaced."""

    def run_steps(self, device, ported: bool, num_steps: int = 12):
        agent = line_agent()
        agent.network.to(device)
        agent.device = device
        rng = np.random.default_rng(4)
        inputs = [agent.to_input((rng.random((6, agent.num_dominoes)), rng.random(agent.network.game_state_dim))) for _ in range(num_steps + 1)]
        lam, alpha = 0.5, 1e-3
        params = list(agent.network.parameters())
        if ported:
            td = TDLambda(agent.network, agent.network_call, 1)
            for x, y in zip(inputs[:-1], inputs[1:]):
                td.prestate(x, 1, lam)
                td.poststate(y, 1, alpha)
            td.prestate(inputs[-1], 1, lam)
            td.final(torch.tensor([3.0], device=device), 1, alpha)
        else:
            traces = [torch.zeros_like(p) for p in params]

            def prestate(x):
                agent.network.zero_grad()
                out = agent.network_call(x)
                out[0].backward()
                with torch.no_grad():
                    for t, p in zip(traces, params):
                        t.mul_(lam).add_(p.grad)
                return out.detach()

            def step(td):
                with torch.no_grad():
                    for t, p in zip(traces, params):
                        p.add_(alpha * td * t)

            for x, y in zip(inputs[:-1], inputs[1:]):
                out = prestate(x)
                with torch.no_grad():
                    step((agent.network_call(y) - out)[0])
            out = prestate(inputs[-1])
            step(3.0 - out[0])
        return torch.cat([p.detach().reshape(-1).cpu() for p in params])

    def check(self, device):
        start = self.run_steps(device, ported=False, num_steps=0)
        expected = self.run_steps(device, ported=False)
        got = self.run_steps(device, ported=True)
        self.assertGreater((expected - start).abs().max().item(), 1e-3)  # the weights did move
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-5)

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_graphs(self):
        self.check("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_graphs_see_weights_changed_in_place(self):
        agent = line_agent()
        agent.network.to("cuda")
        agent.device = "cuda"
        x = agent.to_input((np.ones((6, agent.num_dominoes)), np.ones(agent.network.game_state_dim)))
        td = TDLambda(agent.network, agent.network_call, 1)
        td.prestate(x, 1, 0.5)  # captures the graphs
        with torch.no_grad():
            for p in agent.network.parameters():
                p.mul_(0.5)
            expected = agent.network_call(x)
        torch.testing.assert_close(td.prestate(x, 1, 0.5), expected)


def att_agent(num_players: int = 4, seed: int = 0, cls: type[AttCnnLineValueAgent] = AttCnnLineValueAgent, **kwargs) -> AttCnnLineValueAgent:
    torch.manual_seed(seed)
    agent = cls(num_players, 9, rng=np.random.default_rng(seed), **kwargs)
    agent.set_learning(False)
    return agent


class TestAttCnnAgent(unittest.TestCase):
    """The attention + CNN agent plays, learns and loads at any table size up to max_players."""

    def inputs(self, agent):
        """Value input for the agent holding dominoes 0-4 at the start of a hand at its current table size."""
        state = GameState.start(9, 54, np.full(agent.num_players, 5), 0)
        agent.serve(np.arange(5))
        agent.init_hand()
        agent.game_state(state, current_player=0)
        return agent.current_input

    def test_shapes_at_every_table_size(self):
        for predict_score in (True, False):
            agent = att_agent(predict_score=predict_score, max_players=6)
            for n in range(2, 7):
                with self.subTest(predict_score=predict_score, players=n):
                    agent.set_table(n, 9)
                    parts = self.inputs(agent)
                    self.assertEqual(parts[1].shape[0], 6)
                    single = agent.network_call(parts)
                    batch = agent.network_call(tuple(p.unsqueeze(0).repeat(3, *[1] * p.dim()) for p in parts), with_batch=True)
                    self.assertEqual(tuple(single.shape), (1,) if predict_score else (5,))
                    self.assertEqual(tuple(batch.shape), (3, 1) if predict_score else (3, 5))
                    torch.testing.assert_close(batch[0], single)
                    self.assertTrue(torch.all(torch.isfinite(single)))
                    if not predict_score:
                        self.assertTrue(torch.all(single[n - 1 :] == 0))

    def test_padding_is_ignored(self):
        agent = att_agent(3)
        line, players, mask, global_state = self.inputs(agent)
        junk = players.clone()
        junk[3:] = torch.randn_like(junk[3:])
        with torch.no_grad():
            torch.testing.assert_close(agent.network((line, junk, mask, global_state)), agent.network((line, players, mask, global_state)))

    def test_opponent_pooling_is_symmetric(self):
        # swapping two opponents' tokens (relative-seat features included) only reorders the per-opponent outputs
        agent = att_agent(4, predict_score=False)
        line, players, mask, global_state = self.inputs(agent)
        swapped = players.clone()
        swapped[[1, 3]] = players[[3, 1]]
        with torch.no_grad():
            out = agent.network((line, players, mask, global_state))[:3]
            out_swapped = agent.network((line, swapped, mask, global_state))[:3]
        torch.testing.assert_close(out_swapped[[2, 1, 0]], out)

    def test_learns_across_table_sizes(self):
        for predict_score in (True, False):
            with self.subTest(predict_score=predict_score):
                agent = att_agent(3, predict_score=predict_score, max_players=5)
                agent.set_learning(True)
                agent.prob_save_for_replay = 0.5
                before = [p.detach().clone() for p in agent.network.parameters()]
                games = {n: dominoes.DominoGame(9, [agent] + [GreedyAgent] * (n - 1), rng=np.random.default_rng(n)) for n in (3, 4, 5)}
                for n in (3, 4, 5, 4, 3):  # games reused after the agent sat at other tables
                    games[n].play_game(rounds=2)
                    self.assertEqual(agent.num_players, n)
                self.assertGreater(agent.replay_buffer[0].size(0), 0)
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, agent.network.parameters())))
                self.assertTrue(all(torch.all(torch.isfinite(p)) for p in agent.network.parameters()))

    def test_batched_scoring_matches_serial(self):
        agent = att_agent(5)
        checked = 0
        select_play = agent.select_play

        def checking_select_play(engine=None):
            nonlocal checked
            locations, dominoes_ = agent.play_options()
            if len(locations) > 0:
                batched = agent.option_values(locations, dominoes_, engine)
                serial = reference.serial_option_values(agent, locations, dominoes_, engine)
                np.testing.assert_allclose(batched, serial, rtol=0, atol=1e-4)
                checked += 1
            return select_play(engine)

        agent.select_play = checking_select_play
        dominoes.DominoGame(9, [agent, PersistentLineAgent, DoubleAgent, GreedyAgent, GreedyAgent], rng=np.random.default_rng(3)).play_game(rounds=2)
        self.assertGreater(checked, 5)

    def test_round_trip(self):
        agent = att_agent(3, predict_score=False, max_players=6, d_model=32, n_heads=2, n_layers=1)
        with tempfile.TemporaryDirectory() as tmp:
            loaded = dominoes.load_agent(agent.save(Path(tmp) / "att"))
        self.assertEqual((loaded.max_players, loaded.d_model, loaded.n_heads, loaded.n_layers, loaded.output_dim), (6, 32, 2, 1, 5))
        for a, b in zip(agent.network.parameters(), loaded.network.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_table_limits(self):
        agent = att_agent(4, max_players=5)
        with self.assertRaises(ValueError):
            dominoes.DominoGame(9, [agent] + [GreedyAgent] * 5)
        with self.assertRaises(ValueError):
            AttCnnLineValueAgent(6, 9, max_players=5)
        # agents built for one table size still refuse others
        with self.assertRaises(ValueError):
            dominoes.DominoGame(9, [line_agent()] + [GreedyAgent] * 2)


class TestSeveralDominoSets(unittest.TestCase):
    """Agents built with max_highest (and max_players) move between domino sets and table sizes."""

    flat = (BasicValueAgent, LineValueAgent)
    classes = (*flat, AttCnnLineValueAgent, AttSearchValueAgent, AttOpenHandsValueAgent, AttTableGraphSearchValueAgent, AttTileValueAgent)

    def agent(self, cls, num_players=4, highest=9, **kwargs):
        torch.manual_seed(0)
        settings = dict(max_players=5, max_highest=12) | (dict(search_width=100) if issubclass(cls, LineValueAgent) else {}) | kwargs
        agent = cls(num_players, highest, rng=np.random.default_rng(0), **settings)
        agent.set_learning(False)
        return agent

    def inputs(self, agent, hand, played, lines, dummy):
        """Value input for a hand, given as pip pairs: ``lines`` has the open value of every seat's line."""
        index = {tuple(d): i for i, d in enumerate(agent.dominoes.tolist())}
        state = GameState.start(9, index[9, 9], np.full(agent.num_players, len(hand)), 0)
        state.played += [index[d] for d in played]
        state.available[:], state.dummy_available, state.dummy_playable = lines, dummy, True
        agent.serve(np.array([index[d] for d in hand]))
        agent.init_hand()
        agent.show_hands([agent.hand] * agent.num_players)
        agent.game_state(state, current_player=0)
        return agent.current_input

    def test_index_in_larger_set(self):
        for highest, larger in ((9, 12), (6, 9), (9, 9), (1, 15)):
            np.testing.assert_array_equal(get_dominoes(larger)[index_in_larger_set(highest, larger)], get_dominoes(highest))

    def test_smaller_set_is_a_larger_one_with_dominoes_played(self):
        """A double-nine position looks just like the double-twelve one where every higher domino has been played."""
        position = dict(hand=[(0, 3), (3, 7), (7, 7), (2, 9)], lines=[3, 9, 0, 5], dummy=8)
        played, higher = [(3, 9), (1, 9)], [(a, b) for a, b in get_dominoes(12).tolist() if b > 9]
        for cls in self.classes:
            with self.subTest(agent=cls.name):
                nine = self.inputs(self.agent(cls), played=played, **position)
                twelve = self.inputs(self.agent(cls, highest=12), played=played + higher, **position)
                for a, b in zip(nine, twelve):
                    self.assertEqual(a.shape, b.shape)
                    differ = (a != b).nonzero().tolist()
                    if cls in self.flat or a.shape == (5, a.shape[-1]):
                        # the attention agents' hand sizes are fractions of the current set
                        differ = [d for d in differ if cls in self.flat or d[-1] != 13]
                    elif a.dim() == 1 and len(a) > 100:
                        differ = [d for d in differ if d != [len(a) - 1]]  # and so are their unseen dominoes
                    self.assertEqual(differ, [])

    def test_learns_across_sets_and_table_sizes(self):
        for cls in self.classes:
            with self.subTest(agent=cls.name):
                agent = self.agent(cls, num_players=3)
                agent.set_learning(True)
                agent.prob_save_for_replay = 0.3
                before = {k: p.detach().clone() for k, p in agent.network.named_parameters()}
                games = {
                    (n, h): dominoes.DominoGame(h, [agent] + [GreedyAgent] * (n - 1), rng=np.random.default_rng(n))
                    for n, h in ((3, 9), (4, 12), (5, 9))
                }
                for table in ((3, 9), (4, 12), (5, 9), (3, 9)):  # a game reused after the agent sat at other tables
                    games[table].play_hand()
                    self.assertEqual((agent.num_players, agent.highest, agent.num_dominoes), (*table, len(get_dominoes(table[1]))))
                for k, p in agent.network.named_parameters():
                    self.assertTrue(torch.all(torch.isfinite(p)), k)
                    self.assertFalse(torch.equal(before[k], p), f"{k} never learned")

    def test_flat_agent_predicts_wins_at_smaller_tables(self):
        agent = self.agent(LineValueAgent, num_players=3, predict_score=False, output_dim=4)
        agent.set_learning(True)
        dominoes.DominoGame(9, [agent] + [GreedyAgent] * 2, rng=np.random.default_rng(0)).play_game(rounds=2)
        self.assertEqual(agent.active_outputs(), 2)
        with self.assertRaises(ValueError):
            self.agent(LineValueAgent, num_players=3, predict_score=False, output_dim=2)  # needs one per opponent at the largest table

    def test_limits_and_round_trip(self):
        for cls in self.classes:
            with self.subTest(agent=cls.name), tempfile.TemporaryDirectory() as tmp:
                agent = self.agent(cls, num_players=3)
                loaded = dominoes.load_agent(agent.save(Path(tmp) / "agent"))
                loaded.set_table(5, 12)
                self.assertEqual((loaded.max_players, loaded.max_highest), (5, 12))
                for a, b in zip(agent.network.parameters(), loaded.network.parameters()):
                    self.assertTrue(torch.equal(a, b))
                for table in ((6, 9), (3, 15)):
                    with self.assertRaises(ValueError):
                        loaded.set_table(*table)
        with self.assertRaises(ValueError):
            line_agent().set_table(4, 12)  # built for one table


class TestAttSearchAndGraphAgents(unittest.TestCase):
    """The versions of the AttCnn agent that read search numbers and/or a graph instead of the line features."""

    classes = (
        AttSearchValueAgent,
        AttOpenHandsValueAgent,
        AttGraphValueAgent,
        AttGraphSearchValueAgent,
        AttTableGraphSearchValueAgent,
        AttTileValueAgent,
    )
    sees_table = (AttTableGraphSearchValueAgent, AttTileValueAgent)

    def inputs(self, agent, dummy: int = 4, dummy_playable: bool = True, penny_up: bool = True):
        """Value input mid-hand: the agent's line is open on 3, and the dummy and one opponent's line may be open to it."""
        state = GameState.start(9, 54, np.full(agent.num_players, 5), 0)
        state.played += [30, 31]
        state.available[:3] = 3, 6, 7
        state.cant_play[1] = penny_up
        state.dummy_available, state.dummy_playable = dummy, dummy_playable
        agent.serve(np.array([3, 14, 22, 41, 47]))
        agent.init_hand()
        agent.show_hands([agent.hand, *np.arange(5, 45).reshape(8, 5)])
        agent.game_state(state, current_player=0)
        return agent.current_input

    def test_learns_at_every_table_size(self):
        for cls in self.classes:
            with self.subTest(agent=cls.name):
                agent = att_agent(3, cls=cls, max_players=5)
                agent.set_learning(True)
                agent.prob_save_for_replay = 0.5
                before = {k: p.detach().clone() for k, p in agent.network.named_parameters()}
                for n in (3, 4, 5):
                    dominoes.DominoGame(9, [agent] + [GreedyAgent] * (n - 1), rng=np.random.default_rng(n)).play_game(rounds=2)
                for k, p in agent.network.named_parameters():
                    self.assertTrue(torch.all(torch.isfinite(p)), k)
                    self.assertFalse(torch.equal(before[k], p), f"{k} never learned")

    def test_batched_scoring_matches_serial(self):
        for cls in self.classes:
            with self.subTest(agent=cls.name):
                agent = att_agent(4, cls=cls)
                state = GameState.start(9, 54, np.full(4, 5), 0)
                agent.serve(np.array([9, 18, 26, 45, 52]))
                agent.init_hand()
                agent.show_hands([agent.hand, *np.arange(15).reshape(3, 5)])
                agent.game_state(state, current_player=0)
                locations, options = agent.play_options()
                self.assertGreater(len(options), 1)

                def engine(domino, location):
                    return state.apply(domino, location, 0, agent.dominoes).state

                batched = agent.option_values(locations, options, engine)
                np.testing.assert_allclose(batched, reference.serial_option_values(agent, locations, options, engine), rtol=0, atol=1e-4)

    def test_padding_is_ignored(self):
        for cls in self.classes:
            with self.subTest(agent=cls.name), torch.no_grad():
                small, large = att_agent(3, cls=cls, max_players=3), att_agent(3, cls=cls, max_players=8)
                torch.testing.assert_close(small.network_call(self.inputs(small)), large.network_call(self.inputs(large)))

    def test_only_the_table_graphs_see_the_rest_of_the_table(self):
        for cls in [cls for cls in self.classes if cls.network_class.graph]:
            agent = att_agent(4, cls=cls)

            def read(**changes):
                *_, players, _, global_state = (part[None] for part in self.inputs(agent, **changes))
                with torch.no_grad():
                    return agent.network.domino_vectors(players, global_state, torch.zeros(1, 2 * agent.d_model))

            for change in (dict(dummy=5), dict(dummy_playable=False), dict(penny_up=False)):
                with self.subTest(agent=cls.name, change=change):
                    self.assertEqual(torch.equal(read(), read(**change)), cls not in self.sees_table)

    def test_open_hands_agent_sees_every_hand(self):
        """At every state of a real game, each player's token holds that player's search numbers and hand."""
        agent, checked = att_agent(4, cls=AttOpenHandsValueAgent), []
        agent.set_learning(True)  # agents that only play skip the states between their turns
        game = dominoes.DominoGame(9, [agent] + [GreedyAgent] * 3, rng=np.random.default_rng(0))
        plain = agent.process_game_state

        def process_game_state():
            plain()
            players = agent.current_input[1]
            for shift in range(4):
                player = game.agents[(agent.seat + shift) % 4]
                search = pips_left_by_turn(agent.dominoes, player.hand, int(agent.available[shift]), 14)
                np.testing.assert_allclose(players[shift, 21:36], search / 20, rtol=1e-6)
                self.assertEqual(torch.nonzero(players[shift, 36:])[:, 0].tolist(), sorted(player.hand))
                self.assertEqual(len(player.hand), agent.hand_size[shift])
            checked.append(1)

        agent.process_game_state = process_game_state
        game.play_game(rounds=3)
        self.assertGreater(len(checked), 100)

    def test_search_settings(self):
        """The search looks as far ahead as it's told to, and the settings are saved with the agent."""
        hand = np.random.default_rng(3).choice(91, 16, replace=False)
        short = AttSearchValueAgent(3, 12, rng=np.random.default_rng(0), search_width=100)
        long = AttSearchValueAgent(3, 12, rng=np.random.default_rng(0), search_turns=31, search_width=100)
        np.testing.assert_array_equal(short.search_numbers(hand, 3), long.search_numbers(hand, 3)[:15])
        np.testing.assert_array_equal(long.search_numbers(hand, 3), pips_left_by_turn(long.dominoes, hand, 3, 31))
        with tempfile.TemporaryDirectory() as tmp:
            loaded = dominoes.load_agent(long.save(Path(tmp) / "long"))
            self.assertEqual((loaded.search_turns, loaded.search_width), (31, 100))
            saved = torch.load(short.save(Path(tmp) / "short"), weights_only=False)
            del saved["parameters"]["search_turns"], saved["parameters"]["search_width"]  # as saved before the settings existed
            torch.save(saved, Path(tmp) / "old.pt")
            loaded = dominoes.load_agent(Path(tmp) / "old.pt")
            self.assertEqual((loaded.search_turns, loaded.search_width), (14, None))

    def test_dead_dominoes(self):
        """A domino is dead once no line is open on its values and nothing left to play could open one."""
        agent = att_agent(3, cls=AttTileValueAgent, max_players=3)
        ends = [tuple(d) for d in agent.dominoes.tolist()]

        def dead(open_values, to_play):
            players, global_state = torch.zeros(1, 3, 21), torch.zeros(1, 123)
            players[0, range(3), open_values] = 1
            global_state[0, 55:110] = torch.tensor([float(d not in to_play) for d in ends])
            global_state[0, 110 + open_values[0]] = 1
            live = agent.network.live_values(players, global_state)[1][0]
            return [d for d in to_play if live[d[0]] == 0 and live[d[1]] == 0]

        self.assertEqual(dead([1, 2, 2], [(1, 5), (3, 5), (4, 4), (6, 7), (7, 7)]), [(4, 4), (6, 7), (7, 7)])
        self.assertEqual(dead([1, 2, 2], [(1, 5), (3, 5), (3, 4), (4, 4), (4, 6), (6, 7), (7, 7)]), [])
        self.assertEqual(dead([9, 9, 9], [(0, 1), (8, 8)]), [(0, 1), (8, 8)])

    def test_round_trip(self):
        for cls in self.classes:
            with self.subTest(agent=cls.name), tempfile.TemporaryDirectory() as tmp:
                agent = att_agent(3, cls=cls, max_players=6)
                loaded = dominoes.load_agent(agent.save(Path(tmp) / "att"))
                self.assertIs(type(loaded), cls)
                with torch.no_grad():
                    torch.testing.assert_close(loaded.network_call(self.inputs(loaded)), agent.network_call(self.inputs(agent)), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_graphs_match_plain_steps(self):
        for cls in self.classes:
            with self.subTest(agent=cls.name):
                weights = []
                for use_graphs in (False, True):
                    agent = att_agent(4, cls=cls, device="cuda")
                    a, b = self.inputs(agent), self.inputs(agent, dummy=5)
                    agent.td.use_graphs = use_graphs
                    for _ in range(3):
                        agent.td.prestate(a, 1, 0.5)
                        agent.td.poststate(b, 1, 1e-3)
                    weights.append(torch.cat([p.detach().flatten() for p in agent.network.parameters()]))
                torch.testing.assert_close(*weights, rtol=0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
