"""The base dominoes agent: game-state bookkeeping and legal-move generation."""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from ..state import GameState
from ..tiles import get_dominoes, num_dominoes

# A function the game hands to an agent on its turn: given (domino, location)
# it returns the GameState that play would lead to, without changing the game.
GameEngine = Callable[[int | None, int | None], GameState]


class DominoAgent:
    """Base agent. Plays a random legal move.

    Subclasses change behaviour by overriding the hooks below. The game calls
    them in this order each hand: :meth:`serve`, :meth:`init_hand`, then each
    turn :meth:`game_state`, :meth:`estimate_prestate_value`, :meth:`play` (for
    the player whose turn it is), :meth:`line_played_on` (for the owner of a
    line that was played on) and :meth:`update_poststate_value`.

    All game-state arrays an agent holds are *egocentric*: index 0 is this
    agent, 1 is the next player, and so on. Play locations use the same
    convention, with -1 meaning the dummy line.

    Parameters
    ----------
    num_players : int
        Players at the table.
    highest : int
        Highest pip value in the set.
    device : str
        Torch device (used by learning agents).
    rng : numpy Generator, optional
        Random source for any random choices.
    """

    name = "dominoAgent"
    # whether the game shows this agent every player's hand (see show_hands): cheating, for experiments
    sees_all_hands = False

    def __init__(self, num_players: int, highest: int, device: str = "cpu", rng: np.random.Generator | None = None, **kwargs: Any):
        self.num_players = num_players
        self._use_dominoes(highest)
        self.device = device
        self.rng = rng if rng is not None else np.random.default_rng()

        self.hand = np.zeros(0, dtype=int)
        self.hand_values = np.zeros((0, 2), dtype=int)
        self.played: list[int] = []
        self.dummy_available = highest
        self.dummy_playable = False
        self._reset_table_state()

        self.setup(**kwargs)

    def _use_dominoes(self, highest: int) -> None:
        """Take the double-``highest`` set."""
        self.highest = highest
        self.dominoes = get_dominoes(highest)
        self.num_dominoes = num_dominoes(highest)
        self.domino_value = np.sum(self.dominoes, axis=1).astype(float)
        self.is_double = self.dominoes[:, 0] == self.dominoes[:, 1]

    def _reset_table_state(self) -> None:
        """Seat and per-player state arrays, sized for ``num_players``."""
        self.seat = 0
        self.ego_shift = np.arange(self.num_players)
        self.available = np.zeros(self.num_players, dtype=int)
        self.hand_size = np.zeros(self.num_players, dtype=int)
        self.cant_play = np.full(self.num_players, False)
        self.didnt_play = np.full(self.num_players, False)
        self.turn_counter = np.zeros(self.num_players, dtype=int)

    def setup(self, **kwargs: Any) -> None:
        """Subclass hook for extra initialisation (called at the end of ``__init__``)."""

    # ---------------------------------------------------------- parameters ---
    def parameters(self) -> dict[str, Any]:
        """Settings needed to rebuild this agent: game size plus :meth:`special_parameters`."""
        return dict(num_players=self.num_players, highest=self.highest, **self.special_parameters())

    def special_parameters(self) -> dict[str, Any]:
        """Subclass hook: agent-specific settings to save alongside its weights."""
        return {}

    # ------------------------------------------------------------- seating ---
    def supports_table(self, num_players: int, highest: int) -> bool:
        """Whether this agent can play at a table of ``num_players`` with this domino set."""
        return num_players == self.num_players and highest == self.highest

    def set_table(self, num_players: int, highest: int) -> None:
        """Move to a table of ``num_players`` with a double-``highest`` set (between hands); resets the seat to 0.

        Raises
        ------
        ValueError
            If the agent can't play at that table (see :meth:`supports_table`).
        """
        if (num_players, highest) == (self.num_players, self.highest):
            return
        if not self.supports_table(num_players, highest):
            raise ValueError(
                f"{self.name} was built for {self.num_players} players and double-{self.highest}, not {num_players} players and double-{highest}"
            )
        if highest != self.highest:
            self._use_dominoes(highest)
        self.num_players = num_players
        self._reset_table_state()

    def set_seat(self, seat: int) -> None:
        """Seat the agent; game-state arrays are rotated so this seat is index 0."""
        self.seat = seat
        self.ego_shift = np.mod(np.arange(self.num_players) + seat, self.num_players)

    def egocentric(self, values: npt.NDArray) -> npt.NDArray:
        """Rotate a per-seat array so index 0 is this agent."""
        return values[self.ego_shift]

    # ---------------------------------------------------------------- hand ---
    def serve(self, hand: npt.ArrayLike) -> None:
        """Receive the dominoes for a new hand (indices into ``self.dominoes``)."""
        self.hand = np.asarray(hand, dtype=int)
        self.hand_values = self.dominoes[self.hand]

    def hand_pips(self) -> int:
        """Pips left in hand: this agent's score if the hand ended now."""
        return int(np.sum(self.hand_values))

    def init_hand(self) -> None:
        """Subclass hook: called at the start of every hand, after :meth:`serve`."""

    def line_played_on(self) -> None:
        """Subclass hook: called when another player plays on this agent's line."""

    def show_hands(self, hands: list[npt.NDArray[np.int_]]) -> None:
        """Subclass hook: every player's current hand, in seat order. Called before each :meth:`game_state` if ``sees_all_hands``."""

    # ---------------------------------------------------------- game state ---
    def check_turn_update(self, current_player: int | None, post_state: bool = False) -> bool:
        """Whether to take in the game state now. By default only before this agent's own turn."""
        return current_player == self.seat and not post_state

    def game_state(self, state: GameState, current_player: int | None = None, post_state: bool = False) -> None:
        """Take in the public game state (if :meth:`check_turn_update` says to)."""
        if not self.check_turn_update(current_player, post_state=post_state):
            return
        self.played = state.played
        self.available = self.egocentric(state.available)
        self.hand_size = self.egocentric(state.hand_size)
        self.cant_play = self.egocentric(state.cant_play)
        self.didnt_play = self.egocentric(state.didnt_play)
        self.turn_counter = self.egocentric(state.turn_counter)
        self.dummy_available = state.dummy_available
        self.dummy_playable = state.dummy_playable
        self.process_game_state()

    def process_game_state(self) -> None:
        """Subclass hook: extra processing after taking in the game state."""

    def estimate_prestate_value(self, current_player: int | None = None) -> None:
        """Subclass hook for learning agents, before each turn."""

    def update_poststate_value(self, final_score: npt.NDArray | None = None, current_player: int | None = None) -> None:
        """Subclass hook for learning agents, after each turn and at the end of a hand."""

    # ---------------------------------------------------------------- play ---
    def play(self, engine: GameEngine | None = None) -> tuple[int | None, int | None]:
        """Choose a play, remove it from the hand, and return ``(domino, location)``.

        Returns ``(None, None)`` to pass when nothing can be played.
        """
        domino, location = self.select_play(engine)
        if domino is not None:
            if domino not in self.hand:
                raise RuntimeError(f"{self.name} chose domino {domino}, which is not in its hand")
            self.hand = self.hand[self.hand != domino]
            self.hand_values = self.dominoes[self.hand]
        return domino, location

    def select_play(self, engine: GameEngine | None = None) -> tuple[int | None, int | None]:
        """Pick one of the legal plays. Override this or the two hooks it uses."""
        locations, dominoes = self.play_options()
        if len(locations) == 0:
            return None, None
        choice = self.make_choice(self.option_value(locations, dominoes))
        return int(dominoes[choice]), int(locations[choice])

    def play_options(self) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]:
        """All legal plays as paired arrays ``(locations, dominoes)``.

        Lines are listed first, by seat then domino index, then the dummy line (-1).
        """
        line_options = np.full((self.num_players, self.num_dominoes), False)
        for idx, value in enumerate(self.available):
            if idx == 0 or self.cant_play[idx]:
                playable = np.where(np.any(self.hand_values == value, axis=1))[0]
                line_options[idx, self.hand[playable]] = True
        dummy_options = np.full(self.num_dominoes, False)
        if self.dummy_playable:
            playable = np.where(np.any(self.hand_values == self.dummy_available, axis=1))[0]
            dummy_options[self.hand[playable]] = True

        line_player, line_domino = np.where(line_options)
        dummy_domino = np.where(dummy_options)[0]
        locations = np.concatenate((line_player, np.full(len(dummy_domino), -1, dtype=int)))
        dominoes = np.concatenate((line_domino, dummy_domino))
        return locations, dominoes

    def option_value(self, locations: npt.NDArray[np.int_], dominoes: npt.NDArray[np.int_]) -> npt.NDArray:
        """Value of each legal play. The base agent values them all equally."""
        return np.ones(len(dominoes))

    def make_choice(self, option_value: npt.NDArray) -> int:
        """Index of the chosen play. The base agent samples in proportion to value."""
        option_value = np.asarray(option_value, dtype=float)
        return int(self.rng.choice(len(option_value), p=option_value / option_value.sum()))
