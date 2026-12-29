"""Running a game of dominoes between agents."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from tqdm import tqdm

from .agents.base import DominoAgent
from .state import GameState
from .tiles import get_dominoes, hand_value, num_dominoes


@dataclass
class HandRecord:
    """What happened in one hand.

    Attributes
    ----------
    hand_number : int
        Value of the starting double.
    seat_order : list of int
        ``seat_order[seat]`` is the original index of the agent in that seat.
    deal : list of list of int
        Dominoes dealt to each seat, before the starting double was removed.
    moves : list of (seat, domino, location)
        Every turn in order; ``domino`` and ``location`` are ``None`` for a pass.
    line_sequence, line_direction, line_player, line_play_number : list of list of int
        For each seat's line: the dominoes on it, their directions, who played
        them (seat) and on which play of the hand.
    dummy_sequence, dummy_direction, dummy_player, dummy_play_number : list of int
        The same for the dummy line.
    score : (num_players,) int array
        Pips left in each hand at the end, in original agent order.
    """

    hand_number: int
    seat_order: list[int]
    deal: list[list[int]]
    moves: list[tuple[int, int | None, int | None]] = field(default_factory=list)
    line_sequence: list[list[int]] = field(default_factory=list)
    line_direction: list[list[int]] = field(default_factory=list)
    line_player: list[list[int]] = field(default_factory=list)
    line_play_number: list[list[int]] = field(default_factory=list)
    dummy_sequence: list[int] = field(default_factory=list)
    dummy_direction: list[int] = field(default_factory=list)
    dummy_player: list[int] = field(default_factory=list)
    dummy_play_number: list[int] = field(default_factory=list)
    score: npt.NDArray[np.int_] | None = None


class DominoGame:
    """A table of agents playing hands of dominoes.

    Each hand starts with a double, highest first (``highest|highest``, then
    ``highest-1|highest-1``, ...). The player holding it places it and plays
    first. A player can play on their own line, on any line whose owner has a
    penny up, or on the dummy line once every line has started. Playing a
    double earns another turn. A hand ends when someone goes out or nobody can
    play; each player scores the pips left in their hand, and low score wins.

    Parameters
    ----------
    highest : int
        Highest pip value in the set.
    agents : sequence of DominoAgent instances or DominoAgent subclasses
        One per seat. Classes are instantiated for this game.
    shuffle_agents : bool
        Shuffle seats at the start of each hand. If False, seats are fixed and
        the number of dominoes dealt to each seat rotates instead.
    device : str
        Torch device handed to agents created here.
    rng : numpy Generator, optional
        Random source for deals and seating.
    """

    def __init__(
        self,
        highest: int,
        agents: Sequence[DominoAgent | type[DominoAgent]],
        shuffle_agents: bool = True,
        device: str = "cpu",
        rng: np.random.Generator | None = None,
    ):
        self.highest = highest
        self.num_players = len(agents)
        self.shuffle_agents = shuffle_agents
        self.rng = rng if rng is not None else np.random.default_rng()
        self.dominoes = get_dominoes(highest)
        self.num_dominoes = num_dominoes(highest)

        each, extra = divmod(self.num_dominoes, self.num_players)
        self.dominoes_per_seat = np.full(self.num_players, each, dtype=int)
        self.dominoes_per_seat[:extra] += 1

        self.agents: list[DominoAgent] = []
        for idx, agent in enumerate(agents):
            if isinstance(agent, type):
                agent = agent(self.num_players, highest, device=device, rng=self.rng)
            if not agent.supports_table(self.num_players, highest):
                raise ValueError(
                    f"agent {idx} ({agent.name}) was built for {agent.num_players} players and double-{agent.highest}, "
                    f"not {self.num_players} players and double-{highest}"
                )
            agent.set_table(self.num_players, highest)
            agent.set_seat(idx)
            self.agents.append(agent)
        self.seat_order = list(range(self.num_players))  # seat -> original agent index
        self.hand_number = highest
        self.hands: list[HandRecord] = []

    # ---------------------------------------------------------------- api ---
    def get_agent(self, index: int) -> DominoAgent:
        """The agent with this original index (its position in the ``agents`` argument)."""
        return self.agents[self.seat_order.index(index)]

    def play_game(self, rounds: int | None = None, progress: bool = False) -> npt.NDArray[np.int_]:
        """Play several hands.

        Parameters
        ----------
        rounds : int, optional
            Number of hands. Defaults to ``highest + 1`` (one per starting double).
        progress : bool
            Show a progress bar.

        Returns
        -------
        score : (rounds, num_players) int array
            Score of each hand, in original agent order. Also stored as
            ``self.score``, with totals in ``self.total_score`` and the
            winner's original index in ``self.winner``.
        """
        rounds = self.highest + 1 if rounds is None else rounds
        self.score = np.zeros((rounds, self.num_players), dtype=int)
        for idx in tqdm(range(rounds), disable=not progress):
            self.score[idx] = self.play_hand(idx)
        self.total_score = self.score.sum(axis=0)
        self.winner = int(np.argmin(self.total_score))
        return self.score

    def play_hand(self, hand_counter: int = 0, deal: Sequence[Sequence[int]] | None = None) -> npt.NDArray[np.int_]:
        """Play one hand.

        Parameters
        ----------
        hand_counter : int
            Which hand of the game this is; rotates deal sizes when seats are fixed.
        deal : list of list of int, optional
            Dominoes for each seat, to replay a known deal. Random if omitted.

        Returns
        -------
        score : (num_players,) int array
            Pips left in each hand, in original agent order.
        """
        if self.shuffle_agents:
            order = self.rng.permutation(self.num_players)
            self.agents = [self.agents[i] for i in order]
            self.seat_order = [self.seat_order[i] for i in order]
        for seat, agent in enumerate(self.agents):
            # an agent that plays at several tables may have sat at another one since the last hand
            agent.set_table(self.num_players, self.highest)
            agent.set_seat(seat)

        deal = self._deal(hand_counter) if deal is None else [np.asarray(d, dtype=int) for d in deal]
        record = HandRecord(
            hand_number=self.hand_number,
            seat_order=list(self.seat_order),
            deal=[d.tolist() for d in deal],
            line_sequence=[[] for _ in range(self.num_players)],
            line_direction=[[] for _ in range(self.num_players)],
            line_player=[[] for _ in range(self.num_players)],
            line_play_number=[[] for _ in range(self.num_players)],
        )
        self.hands.append(record)

        starting_double = int(np.where(np.all(self.dominoes == self.hand_number, axis=1))[0][0])
        first_player = next(seat for seat, d in enumerate(deal) if starting_double in d)
        deal[first_player] = deal[first_player][deal[first_player] != starting_double]
        for agent, hand in zip(self.agents, deal):
            agent.serve(hand)
        self.state = GameState.start(self.hand_number, starting_double, [len(d) for d in deal], first_player)
        self.next_player = first_player
        self.play_number = 0
        self.pass_streak = 0
        self.hand_active = True
        for agent in self.agents:
            agent.init_hand()

        while self.hand_active:
            self._do_turn(record)

        final_score = np.array([agent.hand_pips() for agent in self.agents])
        for agent in self.agents:
            agent.update_poststate_value(final_score=final_score, current_player=agent.seat)

        self.hand_number = (self.hand_number - 1) % (self.highest + 1)
        record.score = np.array([hand_value(self.dominoes, self.get_agent(idx).hand) for idx in range(self.num_players)], dtype=int)
        return record.score

    # ------------------------------------------------------------- turns ---
    def _deal(self, hand_counter: int) -> list[npt.NDArray[np.int_]]:
        # with fixed seats, rotate who gets the extra dominoes each hand
        sizes = np.roll(self.dominoes_per_seat, 0 if self.shuffle_agents else hand_counter)
        bounds = np.concatenate(([0], np.cumsum(sizes)))
        order = self.rng.permutation(self.num_dominoes)
        return [order[bounds[i] : bounds[i + 1]] for i in range(self.num_players)]

    def _present_state(self, current_player: int, post_state: bool) -> None:
        for agent in self.agents:
            if agent.sees_all_hands:
                agent.show_hands([player.hand for player in self.agents])
            agent.game_state(self.state, current_player=current_player, post_state=post_state)

    def _do_turn(self, record: HandRecord) -> None:
        player = self.next_player
        self._present_state(player, post_state=False)
        for agent in self.agents:
            agent.estimate_prestate_value(current_player=player)

        state = self.state

        def engine(domino, location):
            return state.apply(domino, location, player, self.dominoes).state

        domino, location = self.agents[player].play(engine)
        result = self.state.apply(domino, location, player, self.dominoes)
        self.state = result.state
        self._record(record, player, domino, location, result.direction)

        if result.next_player:
            self.next_player = (self.next_player + 1) % self.num_players
        self.play_number += 1
        if np.any(self.state.hand_size == 0):
            self.hand_active = False

        # tell the owner of a line someone else played on
        if location is not None and location != -1:
            line = (player + location) % self.num_players
            if line != player:
                self.agents[line].line_played_on()

        if self.hand_active:
            self._present_state(player, post_state=True)
            for agent in self.agents:
                agent.update_poststate_value(final_score=None, current_player=player)

    def _record(self, record: HandRecord, player: int, domino: int | None, location: int | None, direction: int | None) -> None:
        record.moves.append((player, domino, location))
        if domino is not None:
            if location == -1:
                record.dummy_sequence.append(domino)
                record.dummy_direction.append(direction)
                record.dummy_player.append(player)
                record.dummy_play_number.append(self.play_number)
            else:
                line = (player + location) % self.num_players
                record.line_sequence[line].append(domino)
                record.line_direction[line].append(direction)
                record.line_player[line].append(player)
                record.line_play_number[line].append(self.play_number)

        # the hand ends once everyone has passed for more than a full round
        if np.all(self.state.didnt_play):
            self.pass_streak += 1
        else:
            self.pass_streak = 0
        if self.pass_streak > self.num_players:
            self.hand_active = False
