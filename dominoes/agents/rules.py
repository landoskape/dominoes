"""Hand-crafted rule-based agents."""

from typing import Any

import numpy as np
import numpy.typing as npt

from .. import lines
from .base import DominoAgent, GameEngine


class GreedyAgent(DominoAgent):
    """Plays the domino worth the most pips."""

    name = "greedyAgent"

    def option_value(self, locations, dominoes):
        return self.domino_value[dominoes]

    def make_choice(self, option_value):
        return int(np.argmax(option_value))


class StupidAgent(DominoAgent):
    """Plays the domino worth the fewest pips."""

    name = "stupidAgent"

    def option_value(self, locations, dominoes):
        return self.domino_value[dominoes]

    def make_choice(self, option_value):
        return int(np.argmin(option_value))


class DoubleAgent(DominoAgent):
    """Plays any double first (for the extra turn), otherwise the domino worth the most pips."""

    name = "doubleAgent"

    def option_value(self, locations, dominoes):
        value = self.domino_value[dominoes]
        value[self.is_double[dominoes]] = np.inf
        return value

    def make_choice(self, option_value):
        return int(np.argmax(option_value))


class BestLineAgent(DominoAgent):
    """Plays doubles first, then the start of the best line it can build on its own line.

    Every line it could build from its hand is scored as the discounted pips
    it would shed by playing the line, minus the discounted pips left over
    (see :meth:`line_value`). The first domino of the best line is valued at
    that line's score; other plays are valued at their pips. The best line is
    searched for afresh every turn (:func:`dominoes.lines.best_line`).

    Attributes
    ----------
    in_line_discount : float
        Discount per turn for pips shed along the line.
    off_line_discount : float
        Discount (per turn the line takes) on pips left in hand afterwards.
    max_line_length : int or None
        Longest line considered. None for no limit, which is exact but can be
        slow for big hands.
    """

    name = "bestLineAgent"

    def setup(self, **kwargs: Any) -> None:
        self.in_line_discount = 0.9
        self.off_line_discount = 0.7
        self.max_line_length: int | None = 12

    def special_parameters(self):
        return dict(
            in_line_discount=self.in_line_discount,
            off_line_discount=self.off_line_discount,
            max_line_length=self.max_line_length,
        )

    def option_value(self, locations, dominoes):
        value = self.domino_value[dominoes]
        value[self.is_double[dominoes]] = np.inf
        best_line, best_value = self.best_line()
        if best_line is not None:
            (idx,) = np.where((locations == 0) & (dominoes == best_line[0]))[0]
            value[idx] = best_value
        return value

    def make_choice(self, option_value):
        return int(np.argmax(option_value))

    def best_line(self) -> tuple[list[int] | None, float | None]:
        """The best line from the hand onto this agent's own line, and its value."""
        return lines.best_line(self.dominoes, self.hand, self.available[0], self.in_line_discount, self.off_line_discount, self.max_line_length)

    def line_value(self, line: list[int]) -> float:
        """Discounted pips shed by playing ``line``, minus discounted pips left in hand."""
        play_number = np.cumsum(~self.is_double[line]) - 1  # doubles don't use up a turn
        in_line = (self.in_line_discount**play_number) @ self.domino_value[line]
        off_discount = self.off_line_discount ** (play_number[-1] if len(line) > 0 else 1)
        leftover = list(set(self.hand.tolist()).difference(line))
        return in_line - off_discount * np.sum(self.domino_value[leftover])


class PersistentLineAgent(BestLineAgent):
    """Like :class:`BestLineAgent`, but commits to one best line until it is broken.

    It only searches for a new line at the start of a hand, when its line is
    played on, when it plays off its chosen line, or when the line runs out.
    """

    name = "persistentLineAgent"

    def setup(self, **kwargs: Any) -> None:
        super().setup(**kwargs)
        self.has_best_line = False
        self.chosen_line: list[int] | None = None

    def init_hand(self) -> None:
        self.has_best_line = False

    def line_played_on(self) -> None:
        self.has_best_line = False

    def select_play(self, engine: GameEngine | None = None):
        locations, dominoes = self.play_options()
        if len(locations) == 0:
            return None, None
        choice = self.make_choice(self.option_value(locations, dominoes))
        domino, location = int(dominoes[choice]), int(locations[choice])

        if location == 0:
            if self.chosen_line is not None and domino == self.chosen_line[0]:
                if len(self.chosen_line) > 1:
                    self.chosen_line = self.chosen_line[1:]
                else:
                    self._drop_line()
            else:
                self._drop_line()
        elif self.chosen_line is not None and domino in self.chosen_line:
            self._drop_line()
        return domino, location

    def _drop_line(self) -> None:
        self.has_best_line = False

    def option_value(self, locations, dominoes):
        value = self.domino_value[dominoes]
        value[self.is_double[dominoes]] = np.inf
        if self.has_best_line:
            best_value = self.line_value(self.chosen_line)
        else:
            self.chosen_line, best_value = self.best_line()
            self.has_best_line = self.chosen_line is not None
        if self.chosen_line is not None:
            (idx,) = np.where((locations == 0) & (dominoes == self.chosen_line[0]))[0]
            value[idx] = best_value
        return value
