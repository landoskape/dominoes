"""Following a real hand of dominoes move by move and asking an agent for advice.

:class:`LiveHand` keeps the same :class:`~dominoes.state.GameState` that
:class:`~dominoes.game.DominoGame` would, but the plays come from outside (a
person entering what happened at the table) instead of from agents. One seat
is "mine": its hand is known, and an agent sitting in that seat ranks the legal
plays whenever it is my turn.

Lines are named by absolute seat here (``0..num_players-1``, or :data:`DUMMY`),
not relative to the player as in :meth:`GameState.apply`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .agents.base import DominoAgent
from .agents.rules import StupidAgent
from .agents.value import ValueAgent
from .lines import best_line
from .state import GameState
from .tiles import get_dominoes, hand_value, num_dominoes

DUMMY = -1
"""Line index of the dummy line."""


class IllegalMove(ValueError):
    """A play that the rules (or what is already known about the hand) rule out."""


@dataclass
class Move:
    """One turn.

    Attributes
    ----------
    player : int
        Seat of the player.
    domino : int or None
        Index of the domino played, ``None`` for a pass.
    line : int or None
        Seat whose line it went on, :data:`DUMMY`, or ``None`` for a pass.
    """

    player: int
    domino: int | None
    line: int | None


@dataclass
class Option:
    """One legal play for my seat, as valued by the agent.

    Attributes
    ----------
    domino : int
        Index of the domino.
    line : int
        Seat whose line it would go on, or :data:`DUMMY`.
    value : float
        The agent's value for the play (for value agents that predict score:
        predicted pips left in my hand at the end of the hand).
    recommended : bool
        Whether this is the play the agent would make.
    """

    domino: int
    line: int
    value: float
    recommended: bool


class LiveHand:
    """A hand being played at a real table, entered one move at a time.

    Parameters
    ----------
    highest : int
        Highest pip value in the set.
    num_players : int
        Players at the table, in seat order.
    my_seat : int
        The seat whose hand is known (and that the agent advises).
    my_hand : sequence of int
        Indices of the dominoes in my hand. The starting double may be
        included or left out; it is removed either way.
    start_value : int
        Value of the starting double.
    first_player : int
        Seat that holds the starting double (and plays first).
    hand_sizes : sequence of int
        Dominoes dealt to each seat, counting the starting double. The entry
        for my seat is ignored (my hand gives it).
    agent : DominoAgent
        Agent built for this table size and set; it is seated at ``my_seat``.
        Value agents should not be learning.
    """

    def __init__(
        self,
        highest: int,
        num_players: int,
        my_seat: int,
        my_hand: Sequence[int],
        start_value: int,
        first_player: int,
        hand_sizes: Sequence[int],
        agent: DominoAgent,
    ):
        self.highest = highest
        self.num_players = num_players
        self.my_seat = my_seat
        self.start_value = start_value
        self.first_player = first_player
        self.agent = agent
        self.dominoes = get_dominoes(highest)
        self.num_dominoes = num_dominoes(highest)
        self.starting_double = self.index_of(start_value, start_value)

        hand = [int(d) for d in my_hand]
        if len(set(hand)) != len(hand):
            raise ValueError("my hand lists a domino twice")
        if self.starting_double in hand and first_player != my_seat:
            raise ValueError(f"my hand holds the starting double {start_value}|{start_value}, so I play first")
        self.my_hand = [d for d in hand if d != self.starting_double]

        sizes = np.array(hand_sizes, dtype=int)
        if len(sizes) != num_players:
            raise ValueError(f"expected {num_players} hand sizes, got {len(sizes)}")
        sizes[first_player] -= 1
        self.hand_sizes = self._fitting_sizes(sizes, self.my_hand)
        if not agent.supports_table(num_players, highest):
            raise ValueError(
                f"{agent.name} was built for {agent.num_players} players and double-{agent.highest}, "
                f"not {num_players} players and double-{highest}"
            )
        agent.set_table(num_players, highest)

        self.moves: list[Move] = []
        self._reset()

    # ------------------------------------------------------------ helpers ---
    def _fitting_sizes(self, sizes: npt.NDArray[np.int_], my_hand: list[int]) -> npt.NDArray[np.int_]:
        """Hand sizes without the starting double, with my own taken from my hand. Raises if the set is too small for them."""
        sizes = sizes.copy()
        sizes[self.my_seat] = len(my_hand)
        if np.any(sizes < 0) or sizes.sum() + 1 > self.num_dominoes:
            raise ValueError(f"{sizes.sum() + 1} tiles were dealt, but a double-{self.highest} set has {self.num_dominoes}")
        return sizes

    def index_of(self, a: int, b: int) -> int:
        """Index of the domino ``a|b`` (in either order)."""
        return domino_index(self.highest, a, b)

    def pips(self, domino: int) -> tuple[int, int]:
        """The two halves of a domino."""
        return int(self.dominoes[domino, 0]), int(self.dominoes[domino, 1])

    @property
    def current_player(self) -> int:
        """Seat whose turn it is."""
        return int(np.flatnonzero(self.state.turn_counter == 0)[0])

    @property
    def my_turn(self) -> bool:
        """Whether it is my turn (and the hand is still going)."""
        return not self.over and self.current_player == self.my_seat

    def open_lines(self, player: int) -> list[tuple[int, int]]:
        """Lines ``player`` may play on now, as ``(line, open value)`` pairs."""
        lines = [(line, int(self.state.available[line])) for line in range(self.num_players) if line == player or self.state.cant_play[line]]
        if self.state.dummy_playable:
            lines.append((DUMMY, int(self.state.dummy_available)))
        return lines

    def unseen(self) -> list[int]:
        """Dominoes that are neither played nor in my hand: held by the other players."""
        known = set(self.state.played) | set(self.hand.tolist())
        return [d for d in range(self.num_dominoes) if d not in known]

    def legal_plays(self, player: int | None = None) -> list[tuple[int, int]]:
        """Possible ``(domino, line)`` plays for ``player`` (default: the current player).

        For my seat these are the legal plays from my hand; for anyone else,
        every unseen domino that fits a line open to them.
        """
        player = self.current_player if player is None else player
        candidates = self.hand.tolist() if player == self.my_seat else self.unseen()
        return [(d, line) for line, value in self.open_lines(player) for d in candidates if value in self.dominoes[d]]

    def ruled_out(self, player: int, domino: int) -> bool:
        """Whether ``player`` can't be holding ``domino``, because they passed when it would have fitted."""
        return not self.lacks[player].isdisjoint(self.pips(domino))

    # -------------------------------------------------------------- moves ---
    def check(self, domino: int | None, line: int | None) -> None:
        """Raise :class:`IllegalMove` unless the current player can make this play."""
        if self.over:
            raise IllegalMove("the hand is over")
        player = self.current_player
        if domino is None:
            if line is not None:
                raise IllegalMove("a pass doesn't go on a line")
            if player == self.my_seat and self.legal_plays():
                raise IllegalMove("I have a legal play, so I can't pass")
            return
        if not 0 <= domino < self.num_dominoes:
            raise IllegalMove(f"no domino {domino} in a double-{self.highest} set")
        name = "{1}|{0}".format(*self.pips(domino))  # higher end first
        if domino in self.state.played:
            raise IllegalMove(f"{name} has already been played")
        if player == self.my_seat and domino not in self.hand:
            raise IllegalMove(f"{name} is not in my hand")
        if player != self.my_seat and domino in self.hand:
            raise IllegalMove(f"{name} is in my hand")
        open_values = dict(self.open_lines(player))
        if line not in open_values:
            raise IllegalMove("the dummy line isn't open yet" if line == DUMMY else f"line {line} isn't open to seat {player}")
        if open_values[line] not in self.dominoes[domino]:
            raise IllegalMove(f"{name} doesn't match the open {open_values[line]}")

    def play(self, domino: int, line: int) -> None:
        """The current player plays ``domino`` on ``line`` (a seat, or :data:`DUMMY`)."""
        self.check(domino, line)
        self._apply(Move(self.current_player, int(domino), int(line)))

    def pass_turn(self) -> None:
        """The current player passes."""
        self.check(None, None)
        self._apply(Move(self.current_player, None, None))

    def undo(self) -> Move:
        """Take back the last move (the hand is replayed from the start without it)."""
        if not self.moves:
            raise IllegalMove("nothing to undo")
        *moves, last = self.moves
        self._replay(self.my_hand, self.hand_sizes, moves, check=False)
        return last

    def correct(self, my_hand: Sequence[int] | None = None, tiles_left: Sequence[int] | None = None) -> None:
        """Fix what was entered about the deal, keeping the moves made since.

        Parameters
        ----------
        my_hand : sequence of int, optional
            The dominoes I was dealt, counting the ones I've played since.
        tiles_left : sequence of int, optional
            Dominoes each seat holds now. The entry for my seat is ignored.

        Raises
        ------
        ValueError
            If the moves so far couldn't have happened with these hands. Nothing changes then.
        """
        dealt = self.my_hand if my_hand is None else [int(d) for d in my_hand if d != self.starting_double]
        sizes = self.hand_sizes if tiles_left is None else self.hand_sizes + np.asarray(tiles_left, dtype=int) - self.state.hand_size
        sizes = self._fitting_sizes(sizes, dealt)
        moves = self.moves
        before = self.my_hand, self.hand_sizes
        try:
            self._replay(dealt, sizes, moves, check=True)
        except ValueError:
            self._replay(*before, moves, check=False)
            raise

    def _replay(self, my_hand: list[int], hand_sizes: npt.NDArray[np.int_], moves: list[Move], check: bool) -> None:
        self.my_hand, self.hand_sizes, self.moves = my_hand, hand_sizes, []
        self._reset()
        for move in moves:
            if check and move.domino is not None:  # a pass stands even if the corrected hand could have played
                self.check(move.domino, move.line)
            self._apply(move)

    def _reset(self) -> None:
        self.state = GameState.start(self.start_value, self.starting_double, self.hand_sizes, self.first_player)
        self.hand = np.array(self.my_hand, dtype=int)
        self.line_tiles: list[list[tuple[int, int]]] = [[] for _ in range(self.num_players)]
        self.dummy_tiles: list[tuple[int, int]] = []
        self.lacks: list[set[int]] = [set() for _ in range(self.num_players)]  # values each seat has shown it doesn't hold
        self.pass_streak = 0
        self.over = False
        self.end_reason: str | None = None
        self._advice: list[Option] | None = None
        self.agent.set_seat(self.my_seat)
        self.agent.serve(self.hand)
        self.agent.init_hand()

    def _apply(self, move: Move) -> None:
        player, domino, line = move.player, move.domino, move.line
        if domino is None and player != self.my_seat:
            self.lacks[player].update(value for _, value in self.open_lines(player))
        location = None if line is None else (DUMMY if line == DUMMY else (line - player) % self.num_players)
        result = self.state.apply(domino, location, player, self.dominoes)
        self.state = result.state
        self.moves.append(move)
        self._advice = None

        if domino is not None:
            a, b = self.pips(domino)
            tile = (a, b) if result.direction == 0 else (b, a)  # the end that touches the line comes first
            (self.dummy_tiles if line == DUMMY else self.line_tiles[line]).append(tile)
        if player == self.my_seat and domino is not None:
            self.hand = self.hand[self.hand != domino]
            self.agent.serve(self.hand)
        # Line-building agents cache plans for their own line. Someone else
        # playing on it breaks them (as in DominoGame); so may my own play, if
        # it wasn't the one the agent chose, so the agent always replans.
        if domino is not None and (line == self.my_seat or player == self.my_seat):
            self.agent.line_played_on()

        if np.any(self.state.hand_size == 0):
            self.over = True
            self.end_reason = "out"
        self.pass_streak = self.pass_streak + 1 if np.all(self.state.didnt_play) else 0
        if self.pass_streak > self.num_players:
            self.over = True
            self.end_reason = "blocked"

    # ------------------------------------------------------------- advice ---
    def advise(self) -> list[Option]:
        """The agent's ranking of my legal plays, best first (empty unless it is my turn)."""
        if not self.my_turn:
            return []
        if self._advice is not None:
            return self._advice
        agent = self.agent
        agent.game_state(self.state, current_player=self.my_seat)
        locations, dominoes = agent.play_options()
        if len(locations) == 0:
            self._advice = []
            return self._advice
        if isinstance(agent, ValueAgent):
            state = self.state

            def engine(domino, location):
                return state.apply(domino, location, self.my_seat, self.dominoes).state

            values = agent.option_values(locations, dominoes, engine)
        else:
            values = np.asarray(agent.option_value(locations, dominoes), dtype=float)
        choice = agent.make_choice(values)
        order = np.argsort(values if lower_is_better(agent) else -values, kind="stable").tolist()
        order = [choice] + [i for i in order if i != choice]
        self._advice = [
            Option(
                domino=int(dominoes[i]),
                line=DUMMY if locations[i] == -1 else int((locations[i] + self.my_seat) % self.num_players),
                value=float(values[i]),
                recommended=bool(i == choice),
            )
            for i in order
        ]
        return self._advice

    def best_run(self, in_line_discount: float = 0.9, off_line_discount: float = 0.7, max_length: int = 16) -> list[tuple[int, int]]:
        """A strong run of my dominoes along my own line, each turned so that touching ends match.

        On my turn it assumes the recommended play, which is its first domino
        when that goes on my own line. The settings are those of
        :func:`dominoes.lines.best_line`; the agent may well play otherwise.
        """
        hand, open_value, run = self.hand.tolist(), int(self.state.available[self.my_seat]), []
        advice = self.advise()
        if advice:
            hand.remove(advice[0].domino)
            if advice[0].line == self.my_seat:
                run.append(advice[0].domino)
        after = sum(self.pips(run[0])) - open_value if run else open_value
        run += best_line(self.dominoes, hand, after, in_line_discount, off_line_discount, max_length)[0] or []
        laid = []
        for domino in run:
            open_end = sum(self.pips(domino)) - open_value
            laid.append((open_value, open_end))
            open_value = open_end
        return laid

    def my_pips(self) -> int:
        """Pips left in my hand."""
        return hand_value(self.dominoes, self.hand)

    # ------------------------------------------------------------- saving ---
    def to_dict(self) -> dict[str, Any]:
        """Setup and moves, as plain data (dominoes as pip pairs)."""
        return dict(
            highest=self.highest,
            num_players=self.num_players,
            my_seat=self.my_seat,
            my_hand=[self.pips(d) for d in self.my_hand],
            start_value=self.start_value,
            first_player=self.first_player,
            hand_sizes=[int(s) + (1 if seat == self.first_player else 0) for seat, s in enumerate(self.hand_sizes)],
            agent=self.agent.name,
            moves=[dict(player=m.player, domino=None if m.domino is None else self.pips(m.domino), line=m.line) for m in self.moves],
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], agent: DominoAgent) -> "LiveHand":
        """Rebuild a hand saved with :meth:`to_dict`, replaying its moves."""
        live = cls(
            data["highest"],
            data["num_players"],
            data["my_seat"],
            [domino_index(data["highest"], a, b) for a, b in data["my_hand"]],
            data["start_value"],
            data["first_player"],
            data["hand_sizes"],
            agent,
        )
        for move in data["moves"]:
            if move["domino"] is None:
                live.pass_turn()
            else:
                live.play(live.index_of(*move["domino"]), move["line"])
        return live


def domino_index(highest: int, a: int, b: int) -> int:
    """Index of the domino ``a|b`` (in either order) in a double-``highest`` set."""
    lo, hi = min(a, b), max(a, b)
    if not 0 <= lo <= hi <= highest:
        raise ValueError(f"{a}|{b} is not in a double-{highest} set")
    return lo * (highest + 1) - lo * (lo - 1) // 2 + (hi - lo)


def lower_is_better(agent: DominoAgent) -> bool:
    """Whether a lower option value means a better play for this agent."""
    if isinstance(agent, ValueAgent):
        return agent.predict_score
    return isinstance(agent, StupidAgent)


def default_hand_sizes(highest: int, num_players: int) -> list[int]:
    """Dominoes dealt per seat when the whole set is split evenly (extras to the first seats)."""
    each, extra = divmod(num_dominoes(highest), num_players)
    return [each + (1 if seat < extra else 0) for seat in range(num_players)]


__all__ = ["DUMMY", "IllegalMove", "LiveHand", "Move", "Option", "default_hand_sizes", "domino_index", "lower_is_better"]
