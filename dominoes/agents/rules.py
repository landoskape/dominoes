"""Hand-crafted rule-based agents."""

from typing import Any

import numpy as np
import numpy.typing as npt

from ..lines import construct_lines, update_lines
from ..tiles import softmax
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
    that line's score; other plays are valued at their pips.

    Attributes
    ----------
    in_line_discount : float
        Discount per turn for pips shed along the line.
    off_line_discount : float
        Discount (per turn the line takes) on pips left in hand afterwards.
    line_temperature : float
        Softmax temperature over line values.
    max_line_length : int
        Longest line considered (line enumeration grows fast with hand size).
    """

    name = "bestLineAgent"

    def setup(self, **kwargs: Any) -> None:
        self.in_line_discount = 0.9
        self.off_line_discount = 0.7
        self.line_temperature = 1.0
        self.max_line_length = 12
        self.needs_line_update = True
        self.use_smart_update = True
        self.line_sequence: list[list[int]] = [[]]
        self.line_direction: list[list[int]] = [[]]

    def special_parameters(self):
        return dict(
            in_line_discount=self.in_line_discount,
            off_line_discount=self.off_line_discount,
            line_temperature=self.line_temperature,
            max_line_length=self.max_line_length,
        )

    def init_hand(self) -> None:
        self.needs_line_update = True

    def line_played_on(self) -> None:
        self.needs_line_update = True

    def select_play(self, engine: GameEngine | None = None):
        locations, dominoes = self.play_options()
        if len(locations) == 0:
            return None, None
        choice = self.make_choice(self.option_value(locations, dominoes))
        self.line_sequence, self.line_direction = update_lines(self.line_sequence, self.line_direction, int(dominoes[choice]), locations[choice] == 0)
        self.needs_line_update = not self.use_smart_update
        return int(dominoes[choice]), int(locations[choice])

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
        if self.needs_line_update:
            self.line_sequence, self.line_direction = construct_lines(self.dominoes, self.hand, self.available[0], max_length=self.max_line_length)
            self.needs_line_update = not self.use_smart_update
        if self.line_sequence == [[]]:
            return None, None
        values = np.array([self.line_value(line) for line in self.line_sequence])
        best = int(np.argmax(softmax(values / self.line_temperature)))
        return self.line_sequence[best], values[best]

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
        super().init_hand()
        self.has_best_line = False

    def line_played_on(self) -> None:
        super().line_played_on()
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
        self.needs_line_update = True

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
