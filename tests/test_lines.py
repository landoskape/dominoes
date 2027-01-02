"""The line searches agree with listing every line."""

import unittest

import numpy as np

from dominoes.agents import BestLineAgent
from dominoes.lines import best_line, capped_line_features, construct_lines, dominoes_left_by_turn, line_features, pips_left_by_turn
from dominoes.tiles import get_dominoes

from helpers import reference


class TestBestLine(unittest.TestCase):
    def cases(self, highest: int):
        """(hand, open value) from random hands of up to 14 dominoes."""
        rng = np.random.default_rng(highest)
        num_dominoes = (highest + 1) * (highest + 2) // 2
        for _ in range(80):
            hand = rng.choice(num_dominoes, size=int(rng.integers(0, 15)), replace=False)
            yield hand, int(rng.integers(highest + 1))

    def test_matches_scoring_every_line(self):
        for highest in (9, 12):
            agent = BestLineAgent(4, highest)
            for max_length in (6, 12, None):
                for force_doubles in (False, True):
                    for i, (hand, available) in enumerate(self.cases(highest)):
                        with self.subTest(highest=highest, max_length=max_length, force_doubles=force_doubles, case=i):
                            line, score = best_line(
                                agent.dominoes, hand, available, agent.in_line_discount, agent.off_line_discount, max_length, force_doubles
                            )
                            expected_line, expected_score = reference.best_line_listed(agent, hand, available, max_length, force_doubles)
                            self.assertEqual(line, expected_line)
                            if expected_score is not None:
                                self.assertAlmostEqual(score, expected_score, delta=1e-10)

    def test_agent_values_the_start_of_its_best_line(self):
        agent = BestLineAgent(4, 9)
        agent.hand = np.array([1, 11, 20, 54])  # 0|1, 1|2, 2|3, 9|9
        agent.available = np.array([0, 5, 5, 5])
        line, score = agent.best_line()
        self.assertEqual(line, [1, 11, 20])
        self.assertAlmostEqual(score, agent.line_value(line))


class TestCappedLineFeatures(unittest.TestCase):
    settings = (0.9, 0.7, 1.0)  # discounts in and off the line, temperature

    def test_matches_visiting_every_line(self):
        rng = np.random.default_rng(2)
        for highest in (9, 12):
            dominoes = get_dominoes(highest)
            for case in range(150):
                hand = rng.choice(len(dominoes), size=int(rng.integers(0, 19)), replace=False)
                available = int(rng.integers(highest + 1))
                with self.subTest(highest=highest, case=case):
                    every_line = line_features(dominoes, hand, available, *self.settings, None)
                    np.testing.assert_allclose(capped_line_features(dominoes, hand, available, *self.settings), every_line, rtol=1e-6, atol=1e-6)

    def test_close_when_lines_are_dropped(self):
        """The biggest hands at a double-twelve table: keeping 100 lines per value is nearly as good as keeping 1000."""
        rng = np.random.default_rng(3)
        dominoes = get_dominoes(12)
        cases = [(rng.choice(len(dominoes), size=30, replace=False), int(rng.integers(13))) for _ in range(20)]
        narrow, wide = (
            np.stack([capped_line_features(dominoes, hand, available, *self.settings, width) for hand, available in cases], axis=1)
            for width in (100, 1000)
        )
        for feature in range(6):
            with self.subTest(feature=feature):
                self.assertGreater(np.corrcoef(narrow[feature].ravel(), wide[feature].ravel())[0, 1], 0.99)


class TestPipsLeftByTurn(unittest.TestCase):
    def test_matches_listing_every_line(self):
        rng = np.random.default_rng(0)
        for highest in (9, 12):
            dominoes = get_dominoes(highest)
            pips, turn = dominoes.sum(axis=1), dominoes[:, 0] != dominoes[:, 1]
            for case in range(150):
                hand = rng.choice(len(dominoes), size=int(rng.integers(0, 13)), replace=False)
                available = int(rng.integers(highest + 1))
                shed = np.zeros(7, dtype=int)
                for line in construct_lines(dominoes, hand, available)[0]:
                    for end in range(len(line) + 1):
                        turns = turn[line[:end]].sum()
                        shed[turns:] = np.maximum(shed[turns:], pips[line[:end]].sum())
                with self.subTest(highest=highest, case=case):
                    np.testing.assert_array_equal(pips_left_by_turn(dominoes, hand, available, 6), pips[hand].sum() - shed)


class TestDominoesLeftByTurn(unittest.TestCase):
    def test_matches_listing_every_line(self):
        rng = np.random.default_rng(1)
        for highest in (9, 12):
            dominoes = get_dominoes(highest)
            pips, is_double = dominoes.sum(axis=1), dominoes[:, 0] == dominoes[:, 1]
            for case in range(150):
                hand = rng.choice(len(dominoes), size=int(rng.integers(1, 13)), replace=False)
                available = int(rng.integers(highest + 1))
                doubles = {int(dominoes[d, 0]): int(d) for d in hand if is_double[d]}
                sets = [set() for _ in range(7)]  # sets of dominoes that can be played in at most this many turns
                for line in [[], *construct_lines(dominoes, hand, available)[0]]:
                    value = available
                    for end in range(len(line) + 1):
                        if end > 0:
                            value = int(pips[line[end - 1]]) - value
                        if value in doubles and doubles[value] not in line[:end]:
                            if doubles[value] not in line[end : end + 1]:
                                break  # skips a free double (only ever as good for 0|0), which the search doesn't
                            continue
                        for turns in range(int(np.sum(~is_double[line[:end]])), 7):
                            sets[turns].add(frozenset(int(d) for d in line[:end]))
                left_pips, left = dominoes_left_by_turn(dominoes, hand, available, 6)
                for turns, options in enumerate(sets):
                    played = [sum(pips[list(s)]) if s else 0 for s in options]
                    best = [s for s, q in zip(options, played) if q == max(played)]
                    with self.subTest(highest=highest, case=case, turns=turns):
                        self.assertEqual(left_pips[turns], pips[hand].sum() - max(played))
                        np.testing.assert_allclose(left[turns], [np.mean([d not in s for s in best]) for d in hand])

    def test_matches_the_exact_search_for_bigger_hands(self):
        rng = np.random.default_rng(2)
        for highest, size in ((9, 18), (12, 20)):
            dominoes = get_dominoes(highest)
            for case in range(100):
                hand, available = rng.choice(len(dominoes), size=size, replace=False), int(rng.integers(highest + 1))
                with self.subTest(highest=highest, case=case):
                    np.testing.assert_array_equal(
                        dominoes_left_by_turn(dominoes, hand, available, 14)[0], pips_left_by_turn(dominoes, hand, available, 14)
                    )


if __name__ == "__main__":
    unittest.main()
