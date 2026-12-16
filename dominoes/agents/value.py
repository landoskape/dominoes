"""TD(lambda) agents that learn a value function predicting their final hand score.

Each turn (anyone's turn), a value agent estimates the value of the current
state and adds the gradient to an eligibility trace. After the turn it
updates its weights by the temporal difference between its new and old
estimates; at the end of the hand, by the difference between the true final
score and its last estimate. To choose a play, it simulates each legal play
with the game engine and picks the one with the best predicted outcome.

Optionally, some states are kept in a replay buffer with their final score
and replayed (with decaying weight) at the start of later hands.
"""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..lines import construct_lines, update_lines
from ..state import GameState
from ..tiles import softmax
from .base import DominoAgent, GameEngine
from .networks import LineRepresentationNetwork, LineRepresentationNetworkSmall, ValueNetwork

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
        (needs ``output_dim == num_players - 1``), and pick the play that
        maximises it.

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

    def setup(self, output_dim: int = 1, predict_score: bool = True, **kwargs: Any) -> None:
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
        if not predict_score and output_dim != self.num_players - 1:
            raise ValueError("predicting win probability needs output_dim == num_players - 1")

        self.network = self.make_network().to(self.device)
        self.eligibility = [[torch.zeros_like(p) for p in self.network.parameters()] for _ in range(output_dim)]
        self.replay_buffer: list[torch.Tensor] | None = None  # one tensor per part of the value input
        self.replay_index: list[int] = []
        self.replay_target = torch.zeros((0, output_dim), device=self.device)
        self.replay_weight = torch.zeros((0, output_dim), device=self.device)
        self.loss = torch.nn.L1Loss(reduction="none")
        self.optimizer = torch.optim.SGD(self.network.parameters(), lr=self.replay_alpha)

    # ------------------------------------------------------ subclass hooks ---
    def make_network(self) -> torch.nn.Module:
        raise NotImplementedError

    def value_arrays(self, state_array: npt.NDArray[np.float32], hand: npt.NDArray[np.int_], line_sequence: list[list[int]] | None) -> ValueArrays:
        """Network input as a tuple of numpy arrays, from the flat game-state vector and hand."""
        raise NotImplementedError

    def network_call(self, parts: ValueInput, with_batch: bool = False) -> torch.Tensor:
        """Run the network on a value input (see :meth:`to_input`)."""
        raise NotImplementedError

    def to_input(self, arrays: ValueArrays) -> ValueInput:
        """Move value arrays (one state, or a stacked batch) to the device as float tensors."""
        return tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device) for a in arrays)

    def special_parameters(self):
        return dict(lam=self.lam, alpha=self.alpha, output_dim=self.output_dim, predict_score=self.predict_score)

    def set_learning(self, learning: bool) -> None:
        self.learning = learning

    def set_replay(self, replay: bool) -> None:
        self.replay = replay

    def check_turn_update(self, current_player, post_state=False):
        return True  # learn from every state, on every player's turn

    # ------------------------------------------------- state representation --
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
        binary_hand = np.zeros(self.num_dominoes)
        binary_hand[hand] = 1
        binary_played = np.zeros(self.num_dominoes)
        binary_played[played] = 1
        binary_line = np.zeros((self.num_players, self.highest + 1))
        binary_line[np.arange(self.num_players), available] = 1
        binary_dummy = np.zeros(self.highest + 1)
        binary_dummy[dummy_available] = 1
        vector = np.concatenate(
            (binary_hand, binary_played, binary_line.flatten(), binary_dummy, hand_size, cant_play, didnt_play, turn_counter, [dummy_playable])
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
        self.current_input = self.to_input(self.value_arrays(vector, self.hand, self.current_lines()))

    def current_lines(self) -> list[list[int]] | None:
        """Lines the value input should describe right now (None if the agent ignores lines)."""
        return None

    def simulate(self, state: GameState, hand: npt.NDArray[np.int_], line_sequence: list[list[int]] | None) -> ValueArrays:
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
        return self.value_arrays(vector, hand, line_sequence)

    # ------------------------------------------------------------ learning ---
    def init_hand(self) -> None:
        for traces in self.eligibility:
            for trace in traces:
                trace.zero_()
        self.replay_update()

    def estimate_prestate_value(self, current_player=None) -> None:
        if not (self.check_turn_update(current_player) and self.learning):
            return
        self.network.zero_grad()
        self.prestate_output = self.network_call(self.current_input)
        for traces, output in zip(self.eligibility, self.prestate_output):
            output.backward(retain_graph=True)
            for trace, prm in zip(traces, self.network.parameters()):
                trace *= self.lam
                trace += prm.grad
                prm.grad.zero_()
        self.add_to_replay()

    @torch.no_grad()
    def update_poststate_value(self, final_score=None, current_player=None) -> None:
        if not (self.check_turn_update(current_player, post_state=True) and self.learning):
            return
        if final_score is None:
            td_error = self.network_call(self.current_input) - self.prestate_output
        else:
            ego_score = self.egocentric(final_score)
            if self.predict_score:
                target = torch.tensor(ego_score[: self.output_dim]).float().to(self.device)
            else:
                target = torch.tensor(1.0 * (ego_score[0] < ego_score[1:])).float().to(self.device)
            td_error = target - self.prestate_output
            self.set_replay_target(target)
        for traces, td in zip(self.eligibility, td_error):
            for trace, prm in zip(traces, self.network.parameters()):
                prm += self.alpha * trace * td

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
        self.replay_weight[self.replay_index] = 1

    def replay_update(self) -> None:
        """One pass of supervised learning over the replay buffer (weighted L1 loss)."""
        if not (self.learning and self.replay and self.replay_buffer is not None):
            return
        self.replay_index = []
        for _ in range(self.replay_repetitions):
            self.optimizer.zero_grad()
            output = self.network_call(tuple(self.replay_buffer), with_batch=True)
            loss = (self.loss(output, self.replay_target) * self.replay_weight).mean()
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
        self.after_choice(int(dominoes[choice]), int(locations[choice]))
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
            inputs.append(self.simulate(engine(domino, location), new_hand, self.lines_after(domino, location)))
        batch = self.to_input(tuple(np.stack(part) for part in zip(*inputs)))
        with torch.no_grad():
            output = self.network_call(batch, with_batch=True)
        return self.summarise_outputs(output).double().cpu().numpy()

    def lines_after(self, domino: int, location: int) -> list[list[int]] | None:
        """The agent's lines after a candidate play (None if the agent ignores lines)."""
        return None

    def after_choice(self, domino: int, location: int) -> None:
        """Hook after a play is chosen."""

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
        return ValueNetwork(self.num_players, self.num_dominoes, self.highest, self.output_dim)

    def value_arrays(self, state_array, hand, line_sequence):
        return (state_array,)

    def network_call(self, parts, with_batch=False):
        return self.network(parts[0], with_batch=with_batch)


class LineValueAgent(ValueAgent):
    """Value agent that also feeds the network a summary of the lines in its hand.

    For each domino in hand, six features are averaged over the lines it could
    be played in (weighted by a softmax over line values, as in
    :class:`~dominoes.agents.rules.BestLineAgent`): pips shed along the line,
    pips left afterwards, the domino's expected pips if it is left out of the
    line, its own discounted value, and the number of dominoes in and out of
    the line.
    These go to the network's convolutional branch.

    Attributes
    ----------
    in_line_discount, off_line_discount, line_temperature, max_line_length
        As in :class:`~dominoes.agents.rules.BestLineAgent`.
    """

    name = "lineValueAgent"
    network_class = LineRepresentationNetwork
    # Saved with the agent. Version 2 (Dec 2026) made feature 2 the expected pips
    # left out of the line, value * (1 - in_prob). Version 1 divided by
    # 1 - in_prob, which is mathematically constant and numerically unstable;
    # agents saved with it can't be loaded.
    line_feature_version = 2

    def setup(self, **kwargs: Any) -> None:
        super().setup(**kwargs)
        self.in_line_discount = 0.9
        self.off_line_discount = 0.7
        self.line_temperature = 1.0
        self.max_line_length = 10
        self.needs_line_update = True
        self.use_smart_update = True
        self.line_sequence: list[list[int]] = [[]]
        self.line_direction: list[list[int]] = [[]]

    def make_network(self):
        return self.network_class(self.num_players, self.num_dominoes, self.highest, self.output_dim, predict_score=self.predict_score)

    def special_parameters(self):
        return dict(
            **super().special_parameters(),
            in_line_discount=self.in_line_discount,
            off_line_discount=self.off_line_discount,
            line_temperature=self.line_temperature,
            max_line_length=self.max_line_length,
            line_feature_version=self.line_feature_version,
        )

    def init_hand(self) -> None:
        super().init_hand()
        self.needs_line_update = True

    def line_played_on(self) -> None:
        self.needs_line_update = True

    def current_lines(self):
        if self.needs_line_update:
            self.line_sequence, self.line_direction = construct_lines(self.dominoes, self.hand, self.available[0], max_length=self.max_line_length)
        return self.line_sequence

    def lines_after(self, domino, location):
        return update_lines(self.line_sequence, self.line_direction, domino, location == 0)[0]

    def after_choice(self, domino, location):
        self.line_sequence, self.line_direction = update_lines(self.line_sequence, self.line_direction, domino, location == 0)
        self.needs_line_update = not self.use_smart_update

    def summarise_outputs(self, output):
        return output.mean(dim=1)

    def value_arrays(self, state_array, hand, line_sequence):
        return (self.line_features(line_sequence, hand).astype(np.float32), state_array)

    def network_call(self, parts, with_batch=False):
        return self.network(parts, with_batch=with_batch)

    def line_features(self, lines: list[list[int]], hand: npt.NDArray[np.int_]) -> npt.NDArray[np.float64]:
        """The ``(6, num_dominoes)`` line-feature array (zero outside the hand).

        Each line gets a probability (softmax of pips shed minus pips left over).
        For each domino in hand, with ``in_prob`` the total probability of the
        lines that contain it:

        0. pips shed along the line, averaged over the lines containing it
        1. pips left over after the line, averaged likewise
        2. its pips times ``1 - in_prob``: expected pips if it is left out
        3. its own discounted value, summed over lines (weighted by probability)
        4. dominoes in the line, averaged over the lines containing it
        5. dominoes left over, averaged likewise
        """
        hand = np.asarray(hand, dtype=int)
        num_lines, num_hand = len(lines), len(hand)
        lengths = np.array([len(line) for line in lines], dtype=int)
        max_len = max(int(lengths.max()), 1)

        # lines padded into a (num_lines, max_len) array; mask marks real entries
        padded = np.zeros((num_lines, max_len), dtype=int)
        mask = np.arange(max_len)[None, :] < lengths[:, None]
        if mask.any():
            padded[mask] = np.concatenate([np.asarray(line, dtype=int) for line in lines])

        # each domino's discount in its line: in_line_discount ** (non-doubles played before it)
        play_number = np.cumsum(~self.is_double[padded] & mask, axis=1) - 1
        discounts = np.where(mask, self.in_line_discount ** play_number.astype(float), 0.0)
        in_value = np.sum(discounts * np.where(mask, self.domino_value[padded], 0.0), axis=1)

        # membership[i, h]: hand[h] is in line i; own_discount[i, h]: its discount there
        position = np.full(self.num_dominoes, -1)
        position[hand] = np.arange(num_hand)
        row, col = np.nonzero(mask)
        keep = position[padded[row, col]] >= 0
        row, col = row[keep], col[keep]
        membership = np.zeros((num_lines, num_hand))
        own_discount = np.zeros((num_lines, num_hand))
        membership[row, position[padded[row, col]]] = 1.0
        own_discount[row, position[padded[row, col]]] = discounts[row, col]

        hand_value = self.domino_value[hand]
        last_play = np.where(lengths > 0, play_number[np.arange(num_lines), np.maximum(lengths - 1, 0)], 1)
        off_value = self.off_line_discount ** last_play.astype(float) * ((1 - membership) @ hand_value)
        in_count = lengths.astype(float)
        off_count = num_hand - in_count
        probability = softmax((in_value - off_value) / self.line_temperature)

        weight = probability[:, None] * membership  # (lines, hand)
        in_prob = weight.sum(axis=0)
        hand_features = np.zeros((6, num_hand))
        hand_features[0] = in_value @ weight
        hand_features[1] = off_value @ weight
        hand_features[2] = hand_value * np.clip(1 - in_prob, 0.0, 1.0)
        hand_features[3] = hand_value * (probability @ own_discount)
        hand_features[4] = in_count @ weight
        hand_features[5] = off_count @ weight
        seen = in_prob > 0
        hand_features[np.ix_([0, 1, 4, 5], np.nonzero(seen)[0])] /= in_prob[seen]

        features = np.zeros((6, self.num_dominoes))
        features[:, hand] = hand_features
        return features


class LineValueAgentSmall(LineValueAgent):
    """:class:`LineValueAgent` with the small network."""

    name = "lineValueAgentSmall"
    network_class = LineRepresentationNetworkSmall
