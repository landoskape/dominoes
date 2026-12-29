"""Seating the opponents that a value agent trains against."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from dominoes.agents import AttSearchValueAgent, DoubleAgent

from experiments.train_value_agent import Tables, play


class TestTables(unittest.TestCase):
    def test_mixed_opponents(self):
        rng = np.random.default_rng(0)
        learner, saved = (AttSearchValueAgent(3, 9, rng=rng, max_highest=12, search_width=20) for _ in range(2))
        with tempfile.TemporaryDirectory() as tmp:
            path = str(saved.save(Path(tmp) / "round1"))
            args = Namespace(device="cpu", fixed_seats=False, num_players=[3, 4], highest=[9, 12], rounds=1)
            tables = Tables(learner, f"{path}+doubleAgent", args, rng)
            seen = set()
            for _ in range(30):
                for n, h in ((3, 9), (4, 12)):
                    game = tables.game(n, h)
                    self.assertEqual((game.num_players, game.highest), (n, h))
                    self.assertIs(game.get_agent(0), learner)
                    others = [game.get_agent(i) for i in range(1, n)]
                    self.assertEqual(len({id(agent) for agent in game.agents}), n)  # nobody sits in two seats
                    seen.add(tuple(type(agent) for agent in others))
                    self.assertFalse(any(agent.learning for agent in others if isinstance(agent, AttSearchValueAgent)))
            self.assertEqual(sum(all(t is DoubleAgent for t in types) for types in seen), 2)  # all doubleAgent, at either table
            self.assertEqual(len(seen), 3 + 4)  # every mix of the two at both tables
            self.assertEqual(sum(key[0] == path for key in tables.seated), 3)  # loaded once per seat, not once per table

            out = play(learner, f"{path}+doubleAgent", args, 4, rng, "test")
        self.assertEqual(out["score"].shape, (4, 4))
        np.testing.assert_array_equal(np.isfinite(out["score"]).sum(axis=1), out["num_players"])
        self.assertTrue(set(out["highest"]) <= {9, 12})


if __name__ == "__main__":
    unittest.main()
