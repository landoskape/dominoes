"""The earlier implementations of the hot paths, kept as references for the benchmarks.

``dominoes`` now has the fast versions. These are the versions they replaced
(December 2026: the loops, then the numpy version of the line features), so the
benchmarks can check that the answers agree and compare the time.
"""

from contextlib import contextmanager
from itertools import chain

import numpy as np
import numpy.typing as npt
import torch

from dominoes.agents.rules import BestLineAgent
from dominoes.agents.value import LineValueAgent, ValueAgent
from dominoes.lines import construct_lines
from dominoes.tiles import softmax

Lines = list[list[int]]


# ---------------------------------------------- 1. one forward pass per play ---
def serial_option_values(agent: ValueAgent, locations, dominoes, engine) -> npt.NDArray[np.float64]:
    """Score each legal play on its own: simulate, move to the device, forward pass, read back."""
    values = []
    for domino, location in zip(dominoes, locations):
        domino, location = int(domino), int(location)
        new_hand = agent.hand[agent.hand != domino]
        parts = agent.to_input(agent.simulate(engine(domino, location), new_hand, agent.line_start_after(domino, location)))
        with torch.no_grad():
            output = agent.network_call(parts)
        values.append(float(output.mean()) if isinstance(agent, LineValueAgent) else float(output[0]))
    return np.array(values)


@contextmanager
def using_line_features(agent: LineValueAgent, line_features):
    """Temporarily make ``agent`` compute its line features with ``line_features(agent, hand, line_start)``."""
    agent.line_features = lambda hand, line_start: line_features(agent, hand, line_start)
    try:
        yield agent
    finally:
        del agent.line_features


def forced_double_lines(dominoes: npt.NDArray[np.int_], hand, available: int, max_length: int) -> Lines:
    """Every maximal line, as ``construct_lines``, but a line reaching a value whose double is in hand plays it next.

    These are the lines ``dominoes.lines.line_features`` summarises (with ``force_doubles=True``).
    """
    hand = [int(h) for h in hand]
    lines, sequence = [], []

    def extend(open_value):
        if len(sequence) == max_length:
            lines.append(sequence.copy())
            return
        options = [h for h in hand if h not in sequence and open_value in dominoes[h]]
        doubles = [h for h in options if dominoes[h, 0] == dominoes[h, 1]]
        options = doubles or options
        for h in options:
            sequence.append(h)
            first, second = dominoes[h]
            extend(int(second if first == open_value else first))
            sequence.pop()
        if not options:
            lines.append(sequence.copy())

    extend(int(available))
    return lines


def line_features_enumerated(agent: LineValueAgent, hand: npt.NDArray[np.int_], line_start: int) -> npt.NDArray[np.float64]:
    """Line features by listing the lines in Python and summarising them with loops (what the numba kernel computes)."""
    return line_features_loop(agent, forced_double_lines(agent.dominoes, hand, line_start, agent.max_line_length), np.asarray(hand, dtype=int))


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


def line_features_vectorised(agent: LineValueAgent, lines: Lines, hand: npt.NDArray[np.int_]) -> npt.NDArray[np.float64]:
    """The numpy version of the line features (line feature version 2), from a list of lines built beforehand."""
    hand = np.asarray(hand, dtype=int)
    num_lines, num_hand = len(lines), len(hand)
    lengths = np.array([len(line) for line in lines], dtype=int)
    max_len = max(int(lengths.max()), 1)

    # lines padded into a (num_lines, max_len) array; mask marks real entries
    padded = np.zeros((num_lines, max_len), dtype=int)
    mask = np.arange(max_len)[None, :] < lengths[:, None]
    if mask.any():
        padded[mask] = np.fromiter(chain.from_iterable(lines), dtype=int, count=int(lengths.sum()))

    # each domino's discount in its line: in_line_discount ** (non-doubles played before it)
    play_number = np.cumsum(~agent.is_double[padded] & mask, axis=1) - 1
    discounts = np.where(mask, agent.in_line_discount ** play_number.astype(float), 0.0)
    in_value = np.sum(discounts * np.where(mask, agent.domino_value[padded], 0.0), axis=1)

    # membership[i, h]: hand[h] is in line i; own_discount[i, h]: its discount there
    position = np.full(agent.num_dominoes, -1)
    position[hand] = np.arange(num_hand)
    row, col = np.nonzero(mask)
    keep = position[padded[row, col]] >= 0
    row, col = row[keep], col[keep]
    membership = np.zeros((num_lines, num_hand))
    own_discount = np.zeros((num_lines, num_hand))
    membership[row, position[padded[row, col]]] = 1.0
    own_discount[row, position[padded[row, col]]] = discounts[row, col]

    hand_value = agent.domino_value[hand]
    last_play = np.where(lengths > 0, play_number[np.arange(num_lines), np.maximum(lengths - 1, 0)], 1)
    off_value = agent.off_line_discount ** last_play.astype(float) * ((1 - membership) @ hand_value)
    in_count = lengths.astype(float)
    off_count = num_hand - in_count
    probability = softmax((in_value - off_value) / agent.line_temperature)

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

    features = np.zeros((6, agent.num_dominoes))
    features[:, hand] = hand_features
    return features


# ------------------------------------------- 3. best line, scoring every line ---
def best_line_listed(
    agent: BestLineAgent, hand, available: int, max_length: int | None, force_doubles: bool = False
) -> tuple[list[int] | None, float | None]:
    """The first highest-scoring line, by listing every line and scoring each with ``agent.line_value``.

    This is what ``BestLineAgent.best_line`` did before ``dominoes.lines.best_line``
    (with ``force_doubles=False``, apart from reusing trimmed lines between turns).
    """
    agent.hand = np.asarray(hand, dtype=int)
    if force_doubles:
        lines = forced_double_lines(agent.dominoes, hand, available, max_length)
    else:
        lines, _ = construct_lines(agent.dominoes, hand, available, max_length=max_length)
    if lines == [[]]:
        return None, None
    scores = [agent.line_value(line) for line in lines]
    best = int(np.argmax(scores))
    return lines[best], float(scores[best])
