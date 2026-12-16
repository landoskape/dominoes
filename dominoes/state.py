"""The public state of a hand of dominoes and the rule for applying a play to it."""

from copy import copy
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .tiles import play_direction


@dataclass
class GameState:
    """Everything every player can see during a hand, in table (seat) order.

    Attributes
    ----------
    played : list of int
        Indices of every domino played so far, in order (the starting double first).
    available : (num_players,) int array
        Value open at the end of each player's line.
    hand_size : (num_players,) int array
        Number of dominoes left in each hand.
    cant_play : (num_players,) bool array
        Whether each player has a "penny up": their line is open to everyone.
    didnt_play : (num_players,) bool array
        Whether each player passed on their last turn.
    turn_counter : (num_players,) int array
        Turns until each player plays next (0 = playing now).
    line_started : (num_players,) bool array
        Whether anything has been played on each player's line.
    dummy_available : int
        Value open at the end of the dummy line.
    dummy_playable : bool
        Whether the dummy line is open (only once every line has been started).
    """

    played: list[int]
    available: npt.NDArray[np.int_]
    hand_size: npt.NDArray[np.int_]
    cant_play: npt.NDArray[np.bool_]
    didnt_play: npt.NDArray[np.bool_]
    turn_counter: npt.NDArray[np.int_]
    line_started: npt.NDArray[np.bool_]
    dummy_available: int
    dummy_playable: bool

    @classmethod
    def start(cls, hand_number: int, starting_double: int, hand_sizes: npt.ArrayLike, first_player: int) -> "GameState":
        """State at the start of a hand, after the starting double is placed.

        Parameters
        ----------
        hand_number : int
            Value of the starting double; every line and the dummy start open on it.
        starting_double : int
            Index of the starting double.
        hand_sizes : array of int
            Dominoes in each hand after the starting double is removed.
        first_player : int
            Seat of the player who held the starting double; they play first.
        """
        num_players = len(hand_sizes)
        return cls(
            played=[starting_double],
            available=np.full(num_players, hand_number, dtype=int),
            hand_size=np.array(hand_sizes, dtype=int),
            cant_play=np.full(num_players, False),
            didnt_play=np.full(num_players, False),
            turn_counter=np.mod(np.arange(num_players) - first_player, num_players).astype(int),
            line_started=np.full(num_players, False),
            dummy_available=int(hand_number),
            dummy_playable=False,
        )

    def copy(self) -> "GameState":
        """A copy whose lists and arrays can be changed without affecting this state."""
        return GameState(*(copy(getattr(self, f)) for f in self.__dataclass_fields__))

    def apply(self, domino: int | None, location: int | None, player: int, dominoes: npt.NDArray[np.int_]) -> "PlayResult":
        """Apply one play to a copy of this state.

        This is the game's simulator: the real game uses it to advance, and
        value agents use it to look one play ahead.

        Parameters
        ----------
        domino : int or None
            Index of the domino played, or ``None`` if the player passes.
        location : int or None
            Where it is played, relative to the player: ``0`` is their own line,
            ``k`` is the line ``k`` seats after them, ``-1`` is the dummy line.
        player : int
            Seat of the player making the play.
        dominoes : (num_dominoes, 2) int array
            The domino set.

        Returns
        -------
        PlayResult
            The new state and how the play was placed.
        """
        state = self.copy()
        num_players = len(state.available)
        if domino is None:
            state.cant_play[player] = True
            state.didnt_play[player] = True
            state.turn_counter = np.roll(state.turn_counter, 1)
            return PlayResult(state, direction=None, next_available=None, next_player=True)

        state.didnt_play[player] = False
        state.hand_size[player] -= 1
        state.played.append(domino)
        is_double = dominoes[domino][0] == dominoes[domino][1]
        if location == -1:
            direction, next_available = play_direction(state.dummy_available, dominoes[domino])
            state.dummy_available = next_available
        else:
            line = (player + location) % num_players
            direction, next_available = play_direction(state.available[line], dominoes[domino])
            if not is_double and line == player:
                state.cant_play[player] = False
            state.line_started[line] = True
            state.available[line] = next_available
        if not is_double:
            state.turn_counter = np.roll(state.turn_counter, 1)
        if not state.dummy_playable:
            state.dummy_playable = bool(np.all(state.line_started))
        return PlayResult(state, direction=direction, next_available=next_available, next_player=not is_double)


@dataclass
class PlayResult:
    """Outcome of :meth:`GameState.apply`.

    Attributes
    ----------
    state : GameState
        State after the play.
    direction : int or None
        Direction the domino was placed (``None`` for a pass).
    next_available : int or None
        Value open on that line afterwards (``None`` for a pass).
    next_player : bool
        Whether the turn passes to the next player (False after a double).
    """

    state: GameState
    direction: int | None
    next_available: int | None
    next_player: bool
