"""The refactored package reproduces the recorded behaviour of the pre-refactor code."""

import unittest

import numpy as np
import torch

from dominoes import elo, get_dominoes
from dominoes.agents import PersistentLineAgent, DoubleAgent, GreedyAgent, BestLineAgent
from dominoes.lines import construct_lines, update_lines

from helpers import LEGACY_AGENTS, legacy, legacy_agent, replay_game


class TestLines(unittest.TestCase):
    def test_construct_and_update_lines(self):
        dominoes = get_dominoes(legacy()["highest"])
        for i, case in enumerate(legacy()["lines"]):
            with self.subTest(case=i):
                seqs, dirs = construct_lines(dominoes, case["hand"], case["available"], max_length=case["max_length"])
                self.assertEqual(seqs, case["sequences"])
                self.assertEqual(dirs, case["directions"])
                useqs, udirs = update_lines(seqs, dirs, case["update_play"], case["update_on_own"])
                self.assertEqual(useqs, case["updated_sequences"])
                self.assertEqual(udirs, case["updated_directions"])


class TestRuleGames(unittest.TestCase):
    """Deterministic rule agents make exactly the same moves on the same deals."""

    def test_games(self):
        for name, games in legacy()["rule_games"].items():
            for recorded in games:
                with self.subTest(config=name, seed=recorded["seed"]):
                    hands = replay_game([LEGACY_AGENTS[a] for a in recorded["agents"]], recorded)
                    self.assert_hands_match(hands, recorded)

    def assert_hands_match(self, hands, recorded):
        for counter, (new, old) in enumerate(zip(hands, recorded["hands"], strict=True)):
            self.assertEqual(new.hand_number, old["hand_number"], f"hand {counter}")
            self.assertEqual(new.moves, [tuple(m) for m in old["moves"]], f"hand {counter}")
        np.testing.assert_array_equal([h.score for h in hands], recorded["score"])


def basic_value_records(records: dict) -> dict:
    """Only the basic value agents: line value agents changed line feature 2 in Dec 2026, so they no longer match."""
    return {name: rec for name, rec in records.items() if "basicValueAgent" in name}


class TestValueAgents(unittest.TestCase):
    """Converted trained weights (basic value agents) give the same network outputs and the same games."""

    def test_network_outputs(self):
        for file_name, rec in basic_value_records(legacy()["value"]).items():
            with self.subTest(weights=file_name):
                agent = legacy_agent(file_name)
                for decision in rec["decisions"]:
                    for x, expected in zip(decision["option_inputs"], decision["option_outputs"]):
                        parts = tuple(x) if isinstance(x, list) else (x,)
                        with torch.no_grad():
                            torch.testing.assert_close(agent.network_call(parts), expected, rtol=0, atol=1e-6)

    def test_simulated_inputs(self):
        """Value inputs built for each candidate play match the recorded ones."""
        for file_name, rec in basic_value_records(legacy()["value"]).items():
            with self.subTest(weights=file_name):
                agent = legacy_agent(file_name)
                recorded_inputs = []
                original = agent.simulate

                def simulate(*args, **kwargs):
                    out = original(*args, **kwargs)
                    recorded_inputs.append(out)
                    return out

                agent.simulate = simulate
                replay_game([agent, PersistentLineAgent, DoubleAgent, GreedyAgent], rec["game"])
                expected = [x for d in rec["decisions"] for x in d["option_inputs"]]
                for new, old in zip(recorded_inputs, expected):
                    old = tuple(old) if isinstance(old, list) else (old,)
                    for a, b in zip(new, old, strict=True):
                        torch.testing.assert_close(torch.from_numpy(a), b, rtol=0, atol=1e-9)

    def test_games(self):
        for file_name, rec in basic_value_records(legacy()["value"]).items():
            with self.subTest(weights=file_name):
                agent = legacy_agent(file_name)
                hands = replay_game([agent, PersistentLineAgent, DoubleAgent, GreedyAgent], rec["game"])
                TestRuleGames.assert_hands_match(self, hands, rec["game"])


class TestLearning(unittest.TestCase):
    """TD(lambda) learning (without replay) updates the weights the same way."""

    def test_td_learning(self):
        for kind, rec in legacy()["learning"].items():
            if kind != "basic":
                continue  # line value agents changed line feature 2 in Dec 2026
            with self.subTest(agent=kind):
                agent = legacy_agent(rec["weights"], learning=True)
                agent.set_replay(False)
                self.assertEqual((agent.lam, agent.alpha), (rec["lam"], rec["alpha"]))
                hands = replay_game([agent, DoubleAgent, GreedyAgent, BestLineAgent], rec["game"])
                TestRuleGames.assert_hands_match(self, hands, rec["game"])

                state = agent.network.state_dict()
                for key, (total, norm) in rec["checksums"].items():
                    value = state[key.replace("ffLayer.", "ff_layer.")].double()
                    self.assertAlmostEqual(float(value.norm()), norm, delta=1e-6 * max(1.0, norm), msg=key)
                    self.assertAlmostEqual(float(value.sum()), total, delta=1e-5 * max(1.0, abs(total)), msg=key)
                with torch.no_grad():
                    for x, expected in zip(rec["probe_inputs"], rec["probe_outputs"]):
                        parts = tuple(x) if isinstance(x, list) else (x,)
                        torch.testing.assert_close(agent.network_call(parts), expected, rtol=0, atol=1e-5)


class TestElo(unittest.TestCase):
    def test_update_ratings(self):
        for i, case in enumerate(legacy()["elo"]):
            with self.subTest(case=i):
                new = elo.update_ratings(case["elo_before"], case["league_index"], case["scores"])
                np.testing.assert_allclose(new, case["elo_after"], rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
