"""TD(lambda) agents that learn a value function predicting their final hand score.

Each turn (anyone's turn), a value agent estimates the value of the current
state and adds the gradient to an eligibility trace. After the turn it
updates its weights by the temporal difference between its new and old
estimates; at the end of the hand, by the difference between the true final
score and its last estimate. To choose a play, it simulates each legal play
with the game engine and picks the one with the best predicted outcome.

Optionally, some states are kept in a replay buffer with their final score
and replayed (with decaying weight) at the start of later hands.

One agent can play at tables of different sizes and with different domino
sets. Its network then has inputs for the largest table and set
(``max_players`` and ``max_highest``): empty seats are zeros, and the dominoes a
smaller set lacks count as already played.
"""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..lines import capped_line_features, dominoes_left_by_turn, line_features, pips_left_by_turn
from ..state import GameState
from ..tiles import index_in_larger_set, num_dominoes
from .base import DominoAgent, GameEngine
from .td import TDLambda
from .networks import (
    SEARCH_TURNS,
    AttCnnNetwork,
    AttGraphNetwork,
    AttGraphSearchNetwork,
    AttOpenHandsNetwork,
    AttSearchNetwork,
    AttTableGraphSearchNetwork,
    AttTileNetwork,
    LineRepresentationNetwork,
    LineRepresentationNetworkSmall,
    ValueNetwork,
)

ValueInput = tuple[torch.Tensor, ...]
ValueArrays = tuple[npt.NDArray[np.float32], ...]


class ValueAgent(DominoAgent):
    """Shared TD(lambda) machinery. Use a subclass.

    Subclasses define :meth:`make_network` and :meth:`value_arrays`.

    Parameters
    ----------
    output_dim : int
        Network outputs. 1 predicts the agent's own final score.
    predict_score : bool
        If False, predict the probability of beating each opponent instead
        (needs one output per opponent at the largest table), and pick the play
        that maximises it.
    max_players : int or None
        Largest table the agent can sit at. None for only the size it's built for.
    max_highest : int or None
        Largest domino set the agent can play with. None for only the set it's built for.

    Attributes
    ----------
    lam : float
        Eligibility trace decay (lambda).
    alpha : float
        TD learning rate.
    learning : bool
        Whether to update weights during play.
    replay : bool
        Whether to use the replay buffer.
    """

    name = "valueAgent"
    # settings load_agent passes to the constructor (the network's shape depends on them)
    init_parameters: tuple[str, ...] = ("output_dim", "predict_score", "max_players", "max_highest")
    # most replayed states to push through the network at once: smaller needs less memory, for the same update
    replay_chunk = 2000

    def setup(
        self, output_dim: int = 1, predict_score: bool = True, max_players: int | None = None, max_highest: int | None = None, **kwargs: Any
    ) -> None:
        self.max_players, self.max_highest = max_players, max_highest
        if not self.supports_table(self.num_players, self.highest):
            raise ValueError(
                f"{self.name} with max_players={max_players} and max_highest={max_highest} can't play with {self.num_players} players and double-{self.highest}"
            )
        # the table the network has inputs for
        self.network_players = self.num_players if max_players is None else max_players
        self.network_highest = self.highest if max_highest is None else max_highest
        self.network_dominoes = num_dominoes(self.network_highest)
        self._place_dominoes()

        self.learning = True
        self.lam = 0.5
        self.alpha = 3e-5
        self.replay = True
        self.prob_save_for_replay = 0.1
        self.size_replay_buffer = 2000
        self.replay_alpha = 3 * self.alpha
        self.replay_lambda = 0.9  # replay weight decay per hand
        self.replay_repetitions = 1
        self.output_dim = output_dim
        self.predict_score = predict_score
        self.check_output_dim()

        self.network = self.make_network().to(self.device)
        self._td: TDLambda | None = None  # built on first use, on the network's device
        self.replay_buffer: list[torch.Tensor] | None = None  # one tensor per part of the value input
        self.replay_index: list[int] = []
        self.replay_target = torch.zeros((0, output_dim), device=self.device)
        self.replay_weight = torch.zeros((0, output_dim), device=self.device)
        self.loss = torch.nn.L1Loss(reduction="none")
        self.optimizer = torch.optim.SGD(self.network.parameters(), lr=self.replay_alpha)

    # ------------------------------------------------------ subclass hooks ---
    def make_network(self) -> torch.nn.Module:
        raise NotImplementedError

    def check_output_dim(self) -> None:
        """Raise if ``output_dim`` doesn't fit ``predict_score`` and the largest table."""
        if not self.predict_score and self.output_dim != self.network_players - 1:
            raise ValueError("predicting win probability needs one output per opponent at the largest table")

    def active_outputs(self) -> int:
        """How many of the network's outputs mean something at the current table (the rest are padding)."""
        return min(self.output_dim, self.num_players) if self.predict_score else self.num_players - 1

    def value_arrays(self, state_array: npt.NDArray[np.float32], hand: npt.NDArray[np.int_], line_start: int | None) -> ValueArrays:
        """Network input as a tuple of numpy arrays, from the flat game-state vector, hand and open value of the agent's line."""
        raise NotImplementedError

    def network_call(self, parts: ValueInput, with_batch: bool = False) -> torch.Tensor:
        """Run the network on a value input (see :meth:`to_input`)."""
        raise NotImplementedError

    def to_input(self, arrays: ValueArrays) -> ValueInput:
        """Move value arrays (one state, or a stacked batch) to the device as float tensors."""
        return tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device) for a in arrays)

    def special_parameters(self):
        return dict(
            lam=self.lam,
            alpha=self.alpha,
            output_dim=self.output_dim,
            predict_score=self.predict_score,
            max_players=self.max_players,
            max_highest=self.max_highest,
        )

    def set_learning(self, learning: bool) -> None:
        self.learning = learning

    def set_replay(self, replay: bool) -> None:
        self.replay = replay

    def check_turn_update(self, current_player, post_state=False):
        # learn from every state, on every player's turn; just playing only needs the ones before its own turns
        return self.learning or super().check_turn_update(current_player, post_state)

    # -------------------------------------------------------------- seating --
    def supports_table(self, num_players: int, highest: int) -> bool:
        players_fit = num_players == self.num_players if self.max_players is None else 2 <= num_players <= self.max_players
        dominoes_fit = highest == self.highest if self.max_highest is None else 1 <= highest <= self.max_highest
        return players_fit and dominoes_fit

    def set_table(self, num_players: int, highest: int) -> None:
        super().set_table(num_players, highest)
        self._place_dominoes()

    def _place_dominoes(self) -> None:
        """Work out where the current set's dominoes go in the network's inputs."""
        self.network_index = index_in_larger_set(self.highest, self.network_highest)
        self.not_in_set = np.ones(self.network_dominoes)  # 1 for the network's dominoes that this set lacks
        self.not_in_set[self.network_index] = 0

    # ------------------------------------------------- state representation --
    def one_hot_dominoes(self, dominoes: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """1 for each of these dominoes, in the order of the network's inputs."""
        binary = np.zeros(self.network_dominoes)
        binary[self.network_index[dominoes]] = 1
        return binary

    def state_array(
        self,
        hand: npt.ArrayLike,
        played: list[int],
        available: npt.NDArray,
        dummy_available: int,
        hand_size: npt.NDArray,
        cant_play: npt.NDArray,
        didnt_play: npt.NDArray,
        turn_counter: npt.NDArray,
        dummy_playable: bool,
    ) -> npt.NDArray[np.float32]:
        """Flat game-state vector (egocentric arrays in)."""
        P = self.num_players
        binary_line = np.zeros((self.network_players, self.network_highest + 1))
        binary_line[np.arange(P), available] = 1
        binary_dummy = np.zeros(self.network_highest + 1)
        binary_dummy[dummy_available] = 1
        per_player = np.zeros((4, self.network_players))
        per_player[:, :P] = hand_size, cant_play, didnt_play, turn_counter
        vector = np.concatenate(
            (
                self.one_hot_dominoes(hand),
                self.one_hot_dominoes(played) + self.not_in_set,
                binary_line.flatten(),
                binary_dummy,
                per_player.flatten(),
                [dummy_playable],
            )
        )
        return vector.astype(np.float32)

    def process_game_state(self) -> None:
        vector = self.state_array(
            self.hand,
            self.played,
            self.available,
            self.dummy_available,
            self.hand_size,
            self.cant_play,
            self.didnt_play,
            self.turn_counter,
            self.dummy_playable,
        )
        self.current_input = self.to_input(self.value_arrays(vector, self.hand, self.line_start()))

    def line_start(self) -> int | None:
        """Open value the agent's lines start from right now (None if the agent ignores lines)."""
        return None

    def simulate(self, state: GameState, hand: npt.NDArray[np.int_], line_start: int | None) -> ValueArrays:
        """Value arrays for a simulated future state (``state`` is in seat order)."""
        vector = self.state_array(
            hand,
            state.played,
            self.egocentric(state.available),
            state.dummy_available,
            self.egocentric(state.hand_size),
            self.egocentric(state.cant_play),
            self.egocentric(state.didnt_play),
            self.egocentric(state.turn_counter),
            state.dummy_playable,
        )
        return self.value_arrays(vector, hand, line_start)

    # ------------------------------------------------------------ learning ---
    @property
    def td(self) -> TDLambda:
        """Eligibility traces and TD(lambda) updates (CUDA graphs on a GPU); see :class:`~dominoes.agents.td.TDLambda`."""
        if self._td is None:
            self._td = TDLambda(self.network, self.network_call, self.output_dim)
        return self._td

    def init_hand(self) -> None:
        if self._td is not None:
            self._td.reset_traces()
        self.replay_update()

    def estimate_prestate_value(self, current_player=None) -> None:
        if not (self.check_turn_update(current_player) and self.learning):
            return
        self.prestate_output = self.td.prestate(self.current_input, self.active_outputs(), self.lam)
        self.add_to_replay()

    @torch.no_grad()
    def update_poststate_value(self, final_score=None, current_player=None) -> None:
        if not (self.check_turn_update(current_player, post_state=True) and self.learning):
            return
        if final_score is None:
            self.td.poststate(self.current_input, self.active_outputs(), self.alpha)
            return
        ego_score = self.egocentric(final_score)
        target = np.zeros(self.output_dim)  # padded past the active outputs
        if self.predict_score:
            target[: self.active_outputs()] = ego_score[: self.active_outputs()]
        else:
            target[: self.active_outputs()] = ego_score[0] < ego_score[1:]
        target = torch.tensor(target).float().to(self.device)
        self.td.final(target, self.active_outputs(), self.alpha)
        self.set_replay_target(target)

    # -------------------------------------------------------------- replay ---
    @torch.no_grad()
    def add_to_replay(self) -> None:
        """Keep the current state in the replay buffer, with probability ``prob_save_for_replay``."""
        if not self.replay or self.rng.random() > self.prob_save_for_replay:
            return
        parts = [p.clone().unsqueeze(0) for p in self.current_input]
        if self.replay_buffer is None:
            self.replay_buffer = [p[:0] for p in parts]
        if self.replay_buffer[0].size(0) < self.size_replay_buffer:
            self.replay_index.append(self.replay_buffer[0].size(0))
            self.replay_buffer = [torch.cat((buf, p), dim=0) for buf, p in zip(self.replay_buffer, parts)]
        else:
            idx = int(self.rng.integers(self.replay_buffer[0].size(0)))
            self.replay_index.append(idx)
            for buf, p in zip(self.replay_buffer, parts):
                buf[idx] = p[0]

    @torch.no_grad()
    def set_replay_target(self, target: torch.Tensor) -> None:
        """At the end of a hand, label the states saved during it with the final outcome."""
        if not self.replay or not self.replay_index:
            return
        missing = max(self.replay_index) + 1 - self.replay_target.size(0)
        if missing > 0:
            pad = torch.zeros((missing, self.output_dim), device=self.device)
            self.replay_target = torch.cat((self.replay_target, pad))
            self.replay_weight = torch.cat((self.replay_weight, pad.clone()))
        self.replay_target[self.replay_index] = target.clone()
        self.replay_weight[self.replay_index] = (torch.arange(self.output_dim, device=self.device) < self.active_outputs()).float()

    def replay_update(self) -> None:
        """One pass of supervised learning over the replay buffer (weighted L1 loss)."""
        if not (self.learning and self.replay and self.replay_buffer is not None):
            return
        self.replay_index = []
        for _ in range(self.replay_repetitions):
            self.optimizer.zero_grad()
            for chunk in torch.arange(self.replay_target.size(0), device=self.device).split(self.replay_chunk):
                output = self.network_call(tuple(part[chunk] for part in self.replay_buffer), with_batch=True)
                loss = (self.loss(output, self.replay_target[chunk]) * self.replay_weight[chunk]).sum() / self.replay_target.numel()
                loss.backward()
            self.optimizer.step()
        self.optimizer.zero_grad()
        self.replay_weight *= self.replay_lambda

    # ------------------------------------------------------------- playing ---
    def select_play(self, engine: GameEngine | None = None):
        locations, dominoes = self.play_options()
        if len(locations) == 0:
            return None, None
        choice = self.make_choice(self.option_values(locations, dominoes, engine))
        return int(dominoes[choice]), int(locations[choice])

    def option_values(self, locations: npt.NDArray[np.int_], dominoes: npt.NDArray[np.int_], engine: GameEngine) -> npt.NDArray[np.float64]:
        """Predicted outcome of each legal play, from simulating it.

        Every play's input is built in numpy, then they all go through the
        network in one batch (one device transfer, one forward pass).
        """
        inputs = []
        for domino, location in zip(dominoes, locations):
            domino, location = int(domino), int(location)
            new_hand = self.hand[self.hand != domino]
            inputs.append(self.simulate(engine(domino, location), new_hand, self.line_start_after(domino, location)))
        batch = self.to_input(tuple(np.stack(part) for part in zip(*inputs)))
        with torch.no_grad():
            output = self.network_call(batch, with_batch=True)
        return self.summarise_outputs(output).double().cpu().numpy()

    def line_start_after(self, domino: int, location: int) -> int | None:
        """Open value the agent's lines would start from after a candidate play (None if the agent ignores lines)."""
        return None

    def summarise_outputs(self, output: torch.Tensor) -> torch.Tensor:
        """One value per play from the batched network output ``(plays, output_dim)``."""
        return output[:, 0]

    def make_choice(self, option_value):
        return int(np.argmin(option_value) if self.predict_score else np.argmax(option_value))

    # ---------------------------------------------------------- save/load ----
    def save(self, path: str | Path, description: str = "") -> Path:
        """Save settings and weights to a ``.pt`` file; load with :func:`dominoes.io.load_agent`."""
        path = Path(path).with_suffix(".pt")
        torch.save(
            dict(agent=self.name, parameters=self.parameters(), state_dict=self.network.state_dict(), description=description),
            path,
        )
        return path


class BasicValueAgent(ValueAgent):
    """Value agent whose network sees only the flat game-state vector."""

    name = "basicValueAgent"

    def make_network(self):
        return ValueNetwork(self.network_players, self.network_dominoes, self.network_highest, self.output_dim)

    def value_arrays(self, state_array, hand, line_start):
        return (state_array,)

    def network_call(self, parts, with_batch=False):
        return self.network(parts[0], with_batch=with_batch)


class LineValueAgent(ValueAgent):
    """Value agent that also feeds the network a summary of the lines in its hand.

    For each domino in hand, six features are averaged over the lines it could
    be played in onto the agent's own line (weighted by a softmax over line
    values, as in :class:`~dominoes.agents.rules.BestLineAgent`): pips shed
    along the line, pips left afterwards, the domino's expected pips if it is
    left out of the line, its own discounted value, and the number of dominoes
    in and out of the line (see :func:`dominoes.lines.line_features`).
    These go to the network's convolutional branch.

    The features depend only on the hand and the open value of the agent's
    line, so they are cached on that pair for the rest of the hand.

    Parameters
    ----------
    search_width : int or None
        None to visit every line, which gets very slow with more than about 20
        dominoes in hand. A number for the capped search, which keeps that many
        partial lines per open value (see :func:`dominoes.lines.capped_line_features`).
    **kwargs
        As in :class:`ValueAgent`.

    Attributes
    ----------
    in_line_discount, off_line_discount, line_temperature
        As in :class:`~dominoes.agents.rules.BestLineAgent`.
    max_line_length : int or None
        Longest line summarised, or None for no limit. The capped search never limits it.
    """

    name = "lineValueAgent"
    init_parameters = ValueAgent.init_parameters + ("search_width",)
    network_class = LineRepresentationNetwork
    # Saved with the agent; agents saved with another version can't be loaded.
    # Version 2 (Dec 2026) made feature 2 the expected pips left out of the line,
    # value * (1 - in_prob) (version 1 divided by 1 - in_prob, which is
    # mathematically constant and numerically unstable). Version 3 (Dec 2026)
    # enumerates the lines afresh for every state, where version 2 trimmed the
    # lines of an earlier state (lines cut at max_line_length then stayed cut),
    # and forces doubles: a line reaching a value whose double is in hand plays it.
    line_feature_version = 3

    def setup(self, search_width: int | None = None, **kwargs: Any) -> None:
        super().setup(**kwargs)
        self.search_width = search_width
        self.in_line_discount = 0.9
        self.off_line_discount = 0.7
        self.line_temperature = 1.0
        self.max_line_length: int | None = 10
        self._line_cache: dict[tuple[bytes, int], npt.NDArray[np.float64]] = {}

    def make_network(self):
        return self.network_class(
            self.network_players, self.network_dominoes, self.network_highest, self.output_dim, predict_score=self.predict_score
        )

    def special_parameters(self):
        return dict(
            **super().special_parameters(),
            in_line_discount=self.in_line_discount,
            off_line_discount=self.off_line_discount,
            line_temperature=self.line_temperature,
            max_line_length=self.max_line_length,
            search_width=self.search_width,
            line_feature_version=self.line_feature_version,
        )

    def init_hand(self) -> None:
        super().init_hand()
        self._line_cache.clear()

    def line_start(self):
        return int(self.available[0])

    def line_start_after(self, domino, location):
        if location != 0:
            return int(self.available[0])
        first, second = self.dominoes[domino]
        return int(second if first == self.available[0] else first)

    def summarise_outputs(self, output):
        return output[:, : self.active_outputs()].mean(dim=1)

    def value_arrays(self, state_array, hand, line_start):
        return (self.line_features(hand, line_start).astype(np.float32), state_array)

    def network_call(self, parts, with_batch=False):
        return self.network(parts, with_batch=with_batch)

    def line_features(self, hand: npt.NDArray[np.int_], line_start: int) -> npt.NDArray[np.float64]:
        """The ``(6, network_dominoes)`` line-feature array (zero outside the hand); see :func:`dominoes.lines.line_features`."""
        hand = np.asarray(hand, dtype=int)
        key = (np.sort(hand).tobytes(), line_start)
        if key not in self._line_cache:
            settings = self.in_line_discount, self.off_line_discount, self.line_temperature
            features = np.zeros((6, self.network_dominoes))
            if self.search_width is None:
                features[:, self.network_index[hand]] = line_features(self.dominoes, hand, line_start, *settings, self.max_line_length)
            else:
                features[:, self.network_index[hand]] = capped_line_features(self.dominoes, hand, line_start, *settings, self.search_width)
            self._line_cache[key] = features
        return self._line_cache[key]


class LineValueAgentSmall(LineValueAgent):
    """:class:`LineValueAgent` with the small network."""

    name = "lineValueAgentSmall"
    network_class = LineRepresentationNetworkSmall


class AttCnnLineValueAgent(LineValueAgent):
    """:class:`LineValueAgent` whose network works at any table size (2 to ``max_players``).

    The per-player part of the state becomes one token per seat, read by a
    small transformer (see :class:`~dominoes.agents.networks.AttCnnNetwork`);
    the line features and the rest of the state are as in
    :class:`LineValueAgent`. The weights don't depend on the seat, so what the
    agent learns at one table size carries over to the others, where a
    :class:`LineValueAgent` with ``max_players`` has separate inputs for each seat.

    Player tokens are padded to ``max_players`` so every input has the same
    shape. When predicting win probability the network has ``max_players - 1``
    outputs, of which the first ``num_players - 1`` are used.

    Parameters
    ----------
    max_players : int
        Largest table the agent can sit at.
    d_model, n_heads, n_layers : int
        Size of the player transformer.
    output_dim : int, optional
        Implied by ``predict_score`` and ``max_players``; if given, it must match.
    predict_score : bool
        As in :class:`ValueAgent`.
    **kwargs
        As in :class:`LineValueAgent`.
    """

    name = "attCnnLineValueAgent"
    network_class = AttCnnNetwork
    init_parameters = LineValueAgent.init_parameters + ("d_model", "n_heads", "n_layers")

    def setup(
        self,
        max_players: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        output_dim: int | None = None,
        predict_score: bool = True,
        **kwargs: Any,
    ) -> None:
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        implied = 1 if predict_score else max_players - 1
        if output_dim is not None and output_dim != implied:
            raise ValueError(f"{self.name} has output_dim {implied} (predict_score={predict_score}, max_players={max_players}), not {output_dim}")
        super().setup(output_dim=implied, predict_score=predict_score, max_players=max_players, **kwargs)

    def make_network(self):
        return self.network_class(
            self.network_dominoes,
            self.network_highest,
            predict_score=self.predict_score,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
        )

    def special_parameters(self):
        return dict(**super().special_parameters(), d_model=self.d_model, n_heads=self.n_heads, n_layers=self.n_layers)

    def state_array(self, hand, played, available, dummy_available, hand_size, cant_play, didnt_play, turn_counter, dummy_playable):
        """``(players, player_mask, global_state)`` (egocentric arrays in); see :class:`AttCnnNetwork`."""
        P = self.num_players
        hand = np.asarray(hand, dtype=int)
        hand_values = self.dominoes[hand]
        seat = np.arange(P)

        line_value = np.zeros((P, self.network_highest + 1))
        line_value[seat, available] = 1
        matching = np.any(hand_values[None, :, :] == np.asarray(available)[:, None, None], axis=2).sum(axis=1)
        tokens = np.column_stack(
            (
                line_value,
                np.asarray(hand_size) * P / self.num_dominoes,
                cant_play,
                didnt_play,
                np.asarray(turn_counter) / P,
                seat == 0,
                seat == 1,
                seat == P - 1,
                np.sin(2 * np.pi * seat / P),
                np.cos(2 * np.pi * seat / P),
                (seat == 0) | np.asarray(cant_play, dtype=bool),
                matching / max(len(hand), 1),
            )
        )
        players = np.zeros((self.max_players, tokens.shape[1]))
        players[:P] = tokens
        player_mask = np.zeros(self.max_players)
        player_mask[:P] = 1

        binary_played = self.one_hot_dominoes(played) + self.not_in_set
        binary_dummy = np.zeros(self.network_highest + 1)
        binary_dummy[dummy_available] = 1
        unseen = (self.num_dominoes - len(played) - len(hand)) / self.num_dominoes
        global_state = np.concatenate((self.one_hot_dominoes(hand), binary_played, binary_dummy, [dummy_playable, 1 / P, unseen]))
        return players.astype(np.float32), player_mask.astype(np.float32), global_state.astype(np.float32)

    def value_arrays(self, state_array, hand, line_start):
        return (self.line_features(hand, line_start).astype(np.float32), *state_array)


class AttSearchValueAgent(AttCnnLineValueAgent):
    """:class:`AttCnnLineValueAgent` that reads the search numbers instead of the line features.

    The search numbers are the fewest pips it could have left after 0, 1, ...
    turns of playing on its own line (see :func:`dominoes.lines.pips_left_by_turn`).
    ``max_line_length`` and the discounts aren't used.

    Parameters
    ----------
    search_turns : int
        Turns to look ahead.
    search_width : int or None
        None for an exact search, which gets very slow with more than about 20
        dominoes in hand. A number for the capped search, which keeps that many
        partial lines per open value (see :func:`dominoes.lines.dominoes_left_by_turn`).
    **kwargs
        As in :class:`AttCnnLineValueAgent`.
    """

    name = "attSearchValueAgent"
    network_class = AttSearchNetwork
    init_parameters = AttCnnLineValueAgent.init_parameters + ("search_turns",)

    def setup(self, search_turns: int = SEARCH_TURNS, **kwargs: Any) -> None:
        self.search_turns = search_turns
        super().setup(**kwargs)

    def make_network(self):
        return self.network_class(
            self.network_dominoes,
            self.network_highest,
            search_turns=self.search_turns,
            predict_score=self.predict_score,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
        )

    def special_parameters(self):
        return dict(**super().special_parameters(), search_turns=self.search_turns)

    def value_arrays(self, state_array, hand, line_start):
        return (self.search_numbers(hand, line_start), *state_array)

    def search_numbers(self, hand: npt.NDArray[np.int_], line_start: int) -> npt.NDArray[np.float32]:
        """The ``(search_turns + 1,)`` search numbers, cached for the rest of the hand like the line features."""
        key = (np.sort(hand).tobytes(), line_start)
        if key not in self._line_cache:
            if self.search_width is None:
                pips = pips_left_by_turn(self.dominoes, hand, line_start, self.search_turns)
            else:
                pips, _ = dominoes_left_by_turn(self.dominoes, hand, line_start, self.search_turns, self.search_width)
            self._line_cache[key] = pips.astype(np.float32)
        return self._line_cache[key]


class AttOpenHandsValueAgent(AttSearchValueAgent):
    """:class:`AttSearchValueAgent` that cheats: it sees every player's hand.

    It's for measuring what knowing the other hands is worth. It gets the
    search numbers of every player, each on their own line, and the dominoes
    they hold (see :class:`~dominoes.agents.networks.AttOpenHandsNetwork`).
    """

    name = "attOpenHandsValueAgent"
    network_class = AttOpenHandsNetwork
    sees_all_hands = True

    def show_hands(self, hands):
        self.all_hands = [hands[seat] for seat in self.ego_shift]

    def state_array(self, hand, played, available, *args):
        players, player_mask, global_state = super().state_array(hand, played, available, *args)
        search = np.zeros((self.max_players, self.search_turns + 1), dtype=np.float32)
        held = np.zeros((self.max_players, self.network_dominoes), dtype=np.float32)
        for seat, dominoes in enumerate((hand, *self.all_hands[1:])):  # my own hand may be the one after a simulated play
            dominoes = np.asarray(dominoes, dtype=int)
            search[seat] = self.search_numbers(dominoes, int(available[seat])) / 20
            held[seat, self.network_index[dominoes]] = 1
        return np.concatenate((players, search, held), axis=1), player_mask, global_state


class AttGraphValueAgent(AttCnnLineValueAgent):
    """:class:`AttCnnLineValueAgent` that reads its hand with a graph network instead of the line features.

    The graph builds its inputs from the state every version gets, so there are no line inputs at all.
    """

    name = "attGraphValueAgent"
    network_class = AttGraphNetwork
    replay_chunk = 500

    def value_arrays(self, state_array, hand, line_start):
        return state_array


class AttGraphSearchValueAgent(AttSearchValueAgent):
    """:class:`AttSearchValueAgent` that also reads its hand with a graph network."""

    name = "attGraphSearchValueAgent"
    network_class = AttGraphSearchNetwork
    replay_chunk = 500


class AttTableGraphSearchValueAgent(AttSearchValueAgent):
    """:class:`AttGraphSearchValueAgent` whose graph also sees the dummy, penny-up lines, unseen dominoes and players."""

    name = "attTableGraphSearchValueAgent"
    network_class = AttTableGraphSearchNetwork
    replay_chunk = 500


class AttTileValueAgent(AttGraphValueAgent):
    """:class:`AttGraphValueAgent` whose graph sees the whole table and predicts which dominoes will be left, turn by turn.

    Like :class:`AttGraphValueAgent` it gets no line inputs. Its graph is meant to be
    trained on the dominoes before the agent learns to win (see experiments/pretrain_tiles.py).
    """

    name = "attTileValueAgent"
    network_class = AttTileNetwork
