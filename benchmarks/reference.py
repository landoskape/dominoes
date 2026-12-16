"""The earlier implementations of the three hot paths, kept as references for the benchmarks.

``dominoes`` now has the fast versions. These are the versions they replaced
(December 2026), so the benchmarks can check that the answers agree and
compare the time.
"""

from contextlib import contextmanager

import numpy as np
import numpy.typing as npt
import torch

from dominoes.agents.value import LineValueAgent, ValueAgent
from dominoes.tiles import softmax

Lines = list[list[int]]


# ---------------------------------------------- 1. one forward pass per play ---
def serial_option_values(agent: ValueAgent, locations, dominoes, engine) -> npt.NDArray[np.float64]:
    """Score each legal play on its own: simulate, move to the device, forward pass, read back."""
    values = []
    for domino, location in zip(dominoes, locations):
        domino, location = int(domino), int(location)
        new_hand = agent.hand[agent.hand != domino]
        parts = agent.to_input(agent.simulate(engine(domino, location), new_hand, agent.lines_after(domino, location)))
        with torch.no_grad():
            output = agent.network_call(parts)
        values.append(float(output.mean()) if isinstance(agent, LineValueAgent) else float(output[0]))
    return np.array(values)


@contextmanager
def using_line_features(agent: LineValueAgent, line_features):
    """Temporarily make ``agent`` compute its line features with ``line_features(agent, lines, hand)``."""
    agent.line_features = lambda lines, hand: line_features(agent, lines, hand)
    try:
        yield agent
    finally:
        del agent.line_features


# --------------------------------------------------- 2. line features, loops ---
def line_features_loop(agent: LineValueAgent, lines: Lines, hand: npt.NDArray[np.int_], old_feature_2: bool = False) -> npt.NDArray[np.float64]:
    """The loop version of ``LineValueAgent.line_features``.

    With ``old_feature_2``, feature 2 is the version-1 formula,
    ``sum(value * p over lines without it) / (1 - in_prob)``, which is
    mathematically just the domino's value and numerically unstable. Otherwise
    it is the current ``value * (1 - in_prob)``.
    """
    num_lines = len(lines)
    in_value = np.zeros(num_lines)
    off_value = np.zeros(num_lines)
    in_count = np.zeros(num_lines)
    off_count = np.zeros(num_lines)
    discounts = []
    for i, line in enumerate(lines):
        play_number = np.cumsum(~agent.is_double[line], axis=0) - 1
        discounts.append(agent.in_line_discount**play_number)
        in_value[i] = discounts[i] @ agent.domino_value[line]
        off_discount = agent.off_line_discount ** (play_number[-1] if len(line) > 0 else 1)
        off_value[i] = off_discount * np.sum(agent.domino_value[list(set(hand.tolist()).difference(line))])
        in_count[i] = len(line)
        off_count[i] = len(hand) - len(line)
    probability = softmax((in_value - off_value) / agent.line_temperature)

    hand_features = np.zeros((6, len(hand)))
    for h, domino in enumerate(hand):
        in_prob = 0.0
        for i, line in enumerate(lines):
            p = probability[i]
            if domino in line:
                in_prob += p
                hand_features[0, h] += in_value[i] * p
                hand_features[1, h] += off_value[i] * p
                hand_features[4, h] += in_count[i] * p
                hand_features[5, h] += off_count[i] * p
                hand_features[3, h] += p * sum(agent.domino_value[d] * discounts[i][j] for j, d in enumerate(line) if d == domino)
            elif old_feature_2:
                hand_features[2, h] += agent.domino_value[domino] * p
        if in_prob > 0:
            hand_features[[0, 1, 4, 5], h] /= in_prob
        if old_feature_2:
            if in_prob < 1:
                hand_features[2, h] /= 1 - in_prob
        else:
            hand_features[2, h] = agent.domino_value[domino] * min(max(1 - in_prob, 0.0), 1.0)

    features = np.zeros((6, agent.num_dominoes))
    features[:, hand] = hand_features
    return features


# ------------------------------------------- 3. line building, numpy per node ---
def construct_lines_numpy(dominoes: npt.NDArray[np.int_], hand, available: int, max_length: int | None = None) -> tuple[Lines, Lines]:
    """The numpy version of ``dominoes.lines.construct_lines`` (``np.isin``/``np.where`` at every node)."""
    hand = np.asarray(hand, dtype=int)
    return _construct(dominoes, hand, dominoes[hand], int(available), [], [], max_length)


def _construct(dominoes, hand, hand_values, available, sequence, direction, max_length):
    if max_length is not None and len(sequence) == max_length:
        return [sequence], [direction]

    used = np.isin(hand, sequence)
    possible = np.where(np.any(hand_values == available, axis=1) & ~used)[0]
    if len(possible) == 0:
        return [sequence], [direction]

    sequences, directions = [], []
    for idx in possible:
        first, second = hand_values[idx]
        if first == available:
            s, d = _construct(dominoes, hand, hand_values, int(second), sequence + [int(hand[idx])], direction + [0], max_length)
            sequences.extend(s)
            directions.extend(d)
        if first != second and second == available:
            s, d = _construct(dominoes, hand, hand_values, int(first), sequence + [int(hand[idx])], direction + [1], max_length)
            sequences.extend(s)
            directions.extend(d)
    return sequences, directions
