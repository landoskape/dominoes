"""Value agents: line features, batched option scoring, and which saved agents load."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import dominoes
from dominoes.agents import BasicValueAgent, DoubleAgent, GreedyAgent, LineValueAgent, PersistentLineAgent
from dominoes.io import incompatibility
from dominoes.lines import construct_lines

from helpers import ROOT, converter, legacy

# the earlier loop / one-at-a-time implementations, kept for the benchmarks
_spec = importlib.util.spec_from_file_location("benchmark_reference", ROOT / "benchmarks" / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def line_agent(seed: int = 0) -> LineValueAgent:
    torch.manual_seed(seed)
    agent = LineValueAgent(4, 9, rng=np.random.default_rng(seed))
    agent.set_learning(False)
    return agent


class TestLineFeatures(unittest.TestCase):
    def cases(self, agent):
        """(lines, hand) from the recorded legacy line cases and from random full-size hands."""
        for case in legacy()["lines"]:
            yield case["sequences"], np.asarray(case["hand"], dtype=int)
        rng = np.random.default_rng(1)
        for _ in range(40):
            hand = rng.choice(agent.num_dominoes, size=int(rng.integers(0, 15)), replace=False)
            lines, _ = construct_lines(agent.dominoes, hand, int(rng.integers(10)), max_length=agent.max_line_length)
            yield lines, hand

    def test_matches_loop_version(self):
        agent = line_agent()
        for i, (lines, hand) in enumerate(self.cases(agent)):
            with self.subTest(case=i):
                np.testing.assert_allclose(agent.line_features(lines, hand), reference.line_features_loop(agent, lines, hand), rtol=1e-12, atol=1e-10)

    def test_feature_2_is_expected_pips_left_out(self):
        agent = line_agent()
        hand = np.array([0, 1, 2, 10, 54])
        lines, _ = construct_lines(agent.dominoes, hand, 0, max_length=agent.max_line_length)
        features = agent.line_features(lines, hand)
        self.assertTrue(np.all(features[2, hand] >= 0))
        self.assertTrue(np.all(features[2, hand] <= agent.domino_value[hand]))
        # 54 (9|9) can't join a line that starts from 0, so its pips are always left out
        self.assertEqual(features[2, 54], agent.domino_value[54])
        np.testing.assert_array_equal(np.delete(features, hand, axis=1), 0)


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
            saved = torch.load(path)
            del saved["parameters"]["line_feature_version"]  # as saved before Dec 2026
            torch.save(saved, path)
            self.assertIn("line feature version 1", incompatibility(saved))
            with self.assertRaisesRegex(ValueError, "retrain"):
                dominoes.load_agent(path)

    def test_converter_refuses_line_agents(self):
        with self.assertRaisesRegex(ValueError, "retraining"):
            converter.convert(Path("trainValueAgent_lineValueAgent_against_doubleAgent.npy"))


if __name__ == "__main__":
    unittest.main()
