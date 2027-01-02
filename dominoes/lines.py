"""Enumerating, updating and summarising the lines a player could build from their hand.

A *line* is an ordered list of domino indices that can be played one after
another starting from an open value. Each line comes with a matching list of
directions (0 = forward, 1 = reversed), as in :func:`dominoes.tiles.play_direction`.

:func:`construct_lines` lists the lines themselves. The agents never list them:
:func:`best_line` finds the best one for the rule agents,
:func:`line_features` summarises them all for the line value agents, and
:func:`pips_left_by_turn` finds the best line for every number of turns, all
with a numba depth-first search that keeps no more than the line it is on.

The number of lines explodes in hands of more than about 20 dominoes.
:func:`capped_line_features` and :func:`dominoes_left_by_turn` answer the last
two questions for those, by keeping only the most promising partial lines.
"""

import numpy as np
import numpy.typing as npt
from numba import njit

Lines = list[list[int]]


def construct_lines(
    dominoes: npt.NDArray[np.int_],
    hand: npt.ArrayLike,
    available: int,
    max_length: int | None = None,
) -> tuple[Lines, Lines]:
    """Every maximal line that can be built from a hand onto an open value.

    Parameters
    ----------
    dominoes : (num_dominoes, 2) int array
        The domino set.
    hand : array of int
        Indices (into ``dominoes``) of the dominoes in the hand. The order of
        the hand sets the order lines are returned in.
    available : int
        The value open at the end of the line.
    max_length : int, optional
        Stop extending a line once it reaches this many dominoes. Without a
        limit, large hands can take a very long time.

    Returns
    -------
    sequences : list of list of int
        Each line, as domino indices. ``[[]]`` if nothing in the hand can be played.
    directions : list of list of int
        Direction of each domino in the matching line.
    """
    # Plain Python lists: the hand is ~10 dominoes, so numpy's per-call overhead
    # would dominate (this is ~20x faster than the numpy version it replaced).
    hand = [int(h) for h in hand]
    ends = [(int(dominoes[h, 0]), int(dominoes[h, 1])) for h in hand]
    used = [False] * len(hand)
    sequences: Lines = []
    directions: Lines = []
    sequence: list[int] = []
    direction: list[int] = []

    def extend(open_value: int) -> None:
        # depth-first search, sharing one sequence and backtracking
        if max_length is not None and len(sequence) == max_length:
            sequences.append(sequence.copy())
            directions.append(direction.copy())
            return
        extended = False
        for idx, (first, second) in enumerate(ends):
            if used[idx] or (first != open_value and second != open_value):
                continue
            extended = True
            used[idx] = True
            sequence.append(hand[idx])
            if first == open_value:
                direction.append(0)
                extend(second)
                direction.pop()
            if first != second and second == open_value:
                direction.append(1)
                extend(first)
                direction.pop()
            sequence.pop()
            used[idx] = False
        if not extended:
            sequences.append(sequence.copy())
            directions.append(direction.copy())

    extend(int(available))
    return sequences, directions


def line_features(
    dominoes: npt.NDArray[np.int_],
    hand: npt.ArrayLike,
    available: int,
    in_line_discount: float,
    off_line_discount: float,
    temperature: float,
    max_length: int | None,
    force_doubles: bool = True,
) -> npt.NDArray[np.float64]:
    """Summary of every maximal line from a hand onto an open value, per domino in hand.

    Each line is scored by its discounted pips shed minus its discounted pips
    left in hand, and gets a probability from a softmax over the scores. With
    ``in_prob`` the total probability of the lines that contain a domino, its
    six features are:

    0. pips shed along the line, averaged over the lines containing it
    1. pips left over after the line, averaged likewise
    2. its pips times ``1 - in_prob``: expected pips if it is left out
    3. its own discounted value, summed over lines (weighted by probability)
    4. dominoes in the line, averaged over the lines containing it
    5. dominoes left over, averaged likewise

    A domino's discount is ``in_line_discount ** (non-doubles played before it)``;
    pips left over are discounted by ``off_line_discount ** (non-doubles in the line - 1)``.
    The lines are enumerated depth first and summarised as they are found (a
    streaming softmax), so they are never stored.

    Parameters
    ----------
    dominoes : (num_dominoes, 2) int array
        The domino set.
    hand : array of int
        Indices (into ``dominoes``) of the dominoes in the hand.
    available : int
        The value open at the start of the lines.
    in_line_discount, off_line_discount : float
        Discounts per turn for pips shed and pips left in hand.
    temperature : float
        Softmax temperature over line scores.
    max_length : int or None
        Stop extending a line once it reaches this many dominoes. None for no
        limit: exact, but every line is visited, so big hands can be slow.
    force_doubles : bool
        If True, a line that reaches a value whose double is still in hand
        plays the double next. Lines that skip it, or play it on a later
        visit, shed less and are dropped (this is what keeps large hands cheap).

    Returns
    -------
    (6, len(hand)) float array
        The features of each domino in ``hand``, in the order of ``hand``.
    """
    hand = np.asarray(hand, dtype=np.int64)
    ends = np.ascontiguousarray(dominoes[hand], dtype=np.int64)
    double = ends[:, 0] == ends[:, 1]
    value = ends.sum(axis=1).astype(np.float64)
    max_length = len(hand) if max_length is None else int(max_length)
    return _line_features(
        ends, value, double, int(available), max_length, float(in_line_discount), float(off_line_discount), float(temperature), bool(force_doubles)
    )


@njit(cache=True)
def _line_features(ends, value, double, available, max_length, in_disc, off_disc, temperature, force_doubles):
    n = ends.shape[0]
    total_value = value.sum()
    double_at = np.full(ends.max() + 1 if n > 0 else 1, -1)  # hand index of each value's double
    for i in range(n):
        if double[i]:
            double_at[ends[i, 0]] = i

    # one entry per depth of the search
    used = np.zeros(n, dtype=np.bool_)
    seq = np.zeros(max_length + 1, dtype=np.int64)  # hand index played at each depth
    open_value = np.zeros(max_length + 1, dtype=np.int64)  # value open at each depth
    next_try = np.zeros(max_length + 1, dtype=np.int64)  # next hand index to try at each depth
    extended = np.zeros(max_length + 1, dtype=np.bool_)  # whether anything was played at each depth
    non_doubles = np.zeros(max_length + 1, dtype=np.int64)  # non-doubles in seq[:d]
    cum_in = np.zeros(max_length + 1)  # discounted pips of seq[:d]
    cum_value = np.zeros(max_length + 1)  # pips of seq[:d]
    own = np.zeros(max_length + 1)  # discount of seq[d]

    # streaming softmax: sums of exp(score - best) and of exp(score - best) * feature per domino
    best = -np.inf
    total_weight = 0.0
    acc = np.zeros((6, n))  # in value, off value, membership, own discount, in count, off count

    depth = 0
    open_value[0] = available
    while True:
        record = depth == max_length
        if not record:
            forced = -1
            if force_doubles and open_value[depth] < double_at.shape[0]:
                d = double_at[open_value[depth]]
                if d >= 0 and not used[d]:
                    forced = d
            found = -1
            for i in range(next_try[depth], n):
                if used[i] or (forced >= 0 and i != forced):
                    continue
                if ends[i, 0] == open_value[depth] or ends[i, 1] == open_value[depth]:
                    found = i
                    break
            if found >= 0:
                next_try[depth] = found + 1
                extended[depth] = True
                used[found] = True
                seq[depth] = found
                step = 0 if double[found] else 1
                own[depth] = in_disc ** (non_doubles[depth] + step - 1)
                cum_in[depth + 1] = cum_in[depth] + own[depth] * value[found]
                cum_value[depth + 1] = cum_value[depth] + value[found]
                non_doubles[depth + 1] = non_doubles[depth] + step
                open_value[depth + 1] = ends[found, 1] if ends[found, 0] == open_value[depth] else ends[found, 0]
                depth += 1
                next_try[depth] = 0
                extended[depth] = False
                continue
            record = not extended[depth]

        if record:
            length = depth
            in_value = cum_in[length]
            last_play = non_doubles[length] - 1 if length > 0 else 1
            off_value = off_disc**last_play * (total_value - cum_value[length])
            score = (in_value - off_value) / temperature
            if score > best:
                scale = np.exp(best - score) if best > -np.inf else 0.0
                total_weight *= scale
                acc *= scale
                best = score
            weight = np.exp(score - best)
            total_weight += weight
            for k in range(length):
                h = seq[k]
                acc[0, h] += weight * in_value
                acc[1, h] += weight * off_value
                acc[2, h] += weight
                acc[3, h] += weight * own[k]
                acc[4, h] += weight * length
                acc[5, h] += weight * (n - length)

        # back up one domino
        depth -= 1
        if depth < 0:
            break
        used[seq[depth]] = False

    out = np.zeros((6, n))
    for h in range(n):
        in_prob = acc[2, h] / total_weight
        out[2, h] = value[h] * min(max(1.0 - in_prob, 0.0), 1.0)
        out[3, h] = value[h] * acc[3, h] / total_weight
        if acc[2, h] > 0:
            out[0, h] = acc[0, h] / acc[2, h]
            out[1, h] = acc[1, h] / acc[2, h]
            out[4, h] = acc[4, h] / acc[2, h]
            out[5, h] = acc[5, h] / acc[2, h]
    return out


def capped_line_features(
    dominoes: npt.NDArray[np.int_],
    hand: npt.ArrayLike,
    available: int,
    in_line_discount: float,
    off_line_discount: float,
    temperature: float,
    width: int = 100,
) -> npt.NDArray[np.float64]:
    """:func:`line_features` (of any length, with forced doubles) by a capped search, for big hands.

    Partial lines grow one turn at a time. Those that have played the same
    dominoes and end in the same value can only go on in the same ways, so they
    are kept as one; for each value only the ``width`` most probable are kept.
    The result is exact as long as nothing has to be dropped, which with 100
    holds for almost every hand of up to 20 dominoes.

    Parameters
    ----------
    dominoes, hand, available, in_line_discount, off_line_discount, temperature
        As in :func:`line_features`. The hand can have up to 62 dominoes.
    width : int
        Partial lines kept per open value.

    Returns
    -------
    (6, len(hand)) float array
        As in :func:`line_features`.
    """
    ends = np.ascontiguousarray(dominoes[np.asarray(hand, dtype=np.int64)], dtype=np.int64).reshape(-1, 2)
    value = ends.sum(axis=1).astype(np.float64)
    return _capped_line_features(
        ends, value, int(available), int(dominoes.max()) + 1, int(width), float(in_line_discount), float(off_line_discount), float(temperature)
    )


@njit(cache=True)
def _capped_line_features(ends, value, available, num_values, width, in_disc, off_disc, temperature):
    n = ends.shape[0]
    double = ends[:, 0] == ends[:, 1]
    total_value = value.sum()
    double_at = np.full(num_values, -1)  # hand index of each value's double
    for i in range(n):
        if double[i]:
            double_at[ends[i, 0]] = i

    # The partial lines kept after the current turn (and, as new_*, after the next), by the value they end in.
    # Each stands for every order its dominoes can be played in, weighted by exp(discounted pips shed / temperature).
    shape = (num_values, width)
    mask, new_mask = np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.int64)  # which dominoes of the hand are in it, as a bit mask
    weight, new_weight = np.zeros(shape), np.zeros(shape)  # log of the summed weight
    in_value, new_in_value = np.zeros(shape), np.zeros(shape)  # discounted pips shed (weighted mean)
    pips, new_pips = np.zeros(shape), np.zeros(shape)  # pips shed
    length, new_length = np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.int64)
    own, new_own = np.zeros((num_values, width, n)), np.zeros((num_values, width, n))  # each domino's discount (weighted mean)
    kept, new_kept = np.zeros(num_values, dtype=np.int64), np.zeros(num_values, dtype=np.int64)
    worst = np.zeros(num_values, dtype=np.int64)  # the least likely of the new lines for each value, once there are width of them

    kept[available] = 1
    d = double_at[available]
    if d >= 0:  # doubles are free, so played as soon as they fit
        discount = in_disc**-1.0
        mask[available, 0] = 1 << d
        in_value[available, 0] = discount * value[d]
        weight[available, 0] = in_value[available, 0] / temperature
        pips[available, 0] = value[d]
        length[available, 0] = 1
        own[available, 0, d] = discount

    # finished lines go into the same streaming softmax as in _line_features
    best = -np.inf
    total_weight = 0.0
    acc = np.zeros((6, n))
    turn = 0
    while kept.sum() > 0:
        turn += 1
        discount = in_disc ** (turn - 1)
        off_discount = off_disc ** (turn - 2)  # of a line that stops before this turn
        new_kept[:] = 0
        for v in range(num_values):
            for j in range(kept[v]):
                extended = False
                for i in range(n):
                    if (mask[v, j] >> i) & 1 or double[i] or (ends[i, 0] != v and ends[i, 1] != v):
                        continue
                    extended = True
                    end = ends[i, 0] + ends[i, 1] - v
                    line = mask[v, j] | (1 << i)
                    added = value[i]
                    d = double_at[end]
                    if d >= 0 and not (line >> d) & 1:
                        line |= 1 << d
                        added += value[d]
                    else:
                        d = -1
                    w = weight[v, j] + discount * added / temperature
                    q = -1
                    for k in range(new_kept[end]):
                        if new_mask[end, k] == line:
                            q = k
                            break
                    if q >= 0:  # the same dominoes in another order: they go on in the same ways, so share a place
                        both = np.logaddexp(new_weight[end, q], w)
                        share = np.exp(w - both)
                        new_weight[end, q] = both
                        new_in_value[end, q] += share * (in_value[v, j] + discount * added - new_in_value[end, q])
                        for h in range(n):
                            o = own[v, j, h]
                            if h == i or h == d:
                                o = discount
                            new_own[end, q, h] += share * (o - new_own[end, q, h])
                        if q == worst[end]:
                            worst[end] = np.argmin(new_weight[end, : new_kept[end]])
                        continue
                    if new_kept[end] < width:
                        q = new_kept[end]
                        new_kept[end] += 1
                    elif w > new_weight[end, worst[end]]:
                        q = worst[end]
                    else:
                        continue
                    new_mask[end, q] = line
                    new_weight[end, q] = w
                    new_in_value[end, q] = in_value[v, j] + discount * added
                    new_pips[end, q] = pips[v, j] + added
                    new_length[end, q] = length[v, j] + (1 if d < 0 else 2)
                    for h in range(n):
                        new_own[end, q, h] = own[v, j, h]
                    new_own[end, q, i] = discount
                    if d >= 0:
                        new_own[end, q, d] = discount
                    if new_kept[end] == width:
                        worst[end] = np.argmin(new_weight[end, :width])
                if not extended:
                    size = length[v, j]
                    off_value = (off_discount if size > 0 else off_disc) * (total_value - pips[v, j])
                    score = weight[v, j] - off_value / temperature
                    if score > best:
                        scale = np.exp(best - score) if best > -np.inf else 0.0
                        total_weight *= scale
                        acc *= scale
                        best = score
                    w = np.exp(score - best)
                    total_weight += w
                    for h in range(n):
                        if (mask[v, j] >> h) & 1:
                            acc[0, h] += w * in_value[v, j]
                            acc[1, h] += w * off_value
                            acc[2, h] += w
                            acc[3, h] += w * own[v, j, h]
                            acc[4, h] += w * size
                            acc[5, h] += w * (n - size)
        mask, new_mask = new_mask, mask
        weight, new_weight = new_weight, weight
        in_value, new_in_value = new_in_value, in_value
        pips, new_pips = new_pips, pips
        length, new_length = new_length, length
        own, new_own = new_own, own
        kept, new_kept = new_kept, kept

    out = np.zeros((6, n))
    for h in range(n):
        in_prob = acc[2, h] / total_weight
        out[2, h] = value[h] * min(max(1.0 - in_prob, 0.0), 1.0)
        out[3, h] = value[h] * acc[3, h] / total_weight
        if acc[2, h] > 0:
            out[0, h] = acc[0, h] / acc[2, h]
            out[1, h] = acc[1, h] / acc[2, h]
            out[4, h] = acc[4, h] / acc[2, h]
            out[5, h] = acc[5, h] / acc[2, h]
    return out


def best_line(
    dominoes: npt.NDArray[np.int_],
    hand: npt.ArrayLike,
    available: int,
    in_line_discount: float,
    off_line_discount: float,
    max_length: int | None = None,
    force_doubles: bool = True,
) -> tuple[list[int] | None, float | None]:
    """The highest scoring maximal line from a hand onto an open value.

    A line scores its discounted pips shed minus its discounted pips left in
    hand, as in :func:`line_features`. The search is exact (branch and bound):
    it skips a branch only when no line through it can beat the best line so
    far. Ties go to the line :func:`construct_lines` would list first.

    Parameters
    ----------
    dominoes : (num_dominoes, 2) int array
        The domino set.
    hand : array of int
        Indices (into ``dominoes``) of the dominoes in the hand.
    available : int
        The value open at the start of the line.
    in_line_discount, off_line_discount : float
        Discounts per turn for pips shed and pips left in hand.
    max_length : int, optional
        Stop extending a line once it reaches this many dominoes.
    force_doubles : bool
        If True, a line that reaches a value whose double is still in hand
        plays the double next. Playing a double costs no turn, so a line that
        skips it never scores higher (it can only tie, for the 0|0 double, or
        differ when ``max_length`` cuts the line short).

    Returns
    -------
    line : list of int or None
        The best line, as domino indices. None if nothing in the hand can be played.
    score : float or None
        Its score.
    """
    hand = np.asarray(hand, dtype=np.int64)
    if len(hand) == 0:
        return None, None
    ends = np.ascontiguousarray(dominoes[hand], dtype=np.int64)
    double = ends[:, 0] == ends[:, 1]
    value = ends.sum(axis=1).astype(np.float64)
    max_length = len(hand) if max_length is None else min(int(max_length), len(hand))
    seq, length, score = _best_line(
        ends, value, double, int(available), max_length, float(in_line_discount), float(off_line_discount), bool(force_doubles)
    )
    if length == 0:
        return None, None
    return hand[seq[:length]].tolist(), float(score)


@njit(cache=True)
def _best_line(ends, value, double, available, max_length, in_disc, off_disc, force_doubles):
    # The same depth-first search as _line_features, but it keeps only the best
    # line so far and skips any domino whose bound can't beat it.
    n = ends.shape[0]
    total_value = value.sum()
    double_at = np.full(ends.max() + 1, -1)  # hand index of each value's double
    for i in range(n):
        if double[i]:
            double_at[ends[i, 0]] = i
    power = in_disc ** (np.arange(n + 2) - 1.0)  # power[k] = in_disc ** (k - 1)
    by_value = np.argsort(-value)  # for the bound: biggest pips first

    # one entry per depth of the search
    used = np.zeros(n, dtype=np.bool_)
    seq = np.zeros(max_length + 1, dtype=np.int64)  # hand index played at each depth
    open_value = np.zeros(max_length + 1, dtype=np.int64)  # value open at each depth
    next_try = np.zeros(max_length + 1, dtype=np.int64)  # next hand index to try at each depth
    extended = np.zeros(max_length + 1, dtype=np.bool_)  # whether anything could be played at each depth
    non_doubles = np.zeros(max_length + 1, dtype=np.int64)  # non-doubles in seq[:d]
    cum_in = np.zeros(max_length + 1)  # discounted pips of seq[:d]
    cum_value = np.zeros(max_length + 1)  # pips of seq[:d]

    best = -np.inf
    best_seq = np.zeros(max_length + 1, dtype=np.int64)
    best_length = 0

    depth = 0
    open_value[0] = available
    while True:
        record = depth == max_length
        if not record:
            forced = -1
            if force_doubles and open_value[depth] < double_at.shape[0]:
                d = double_at[open_value[depth]]
                if d >= 0 and not used[d]:
                    forced = d
            found = -1
            for i in range(next_try[depth], n):
                if used[i] or (forced >= 0 and i != forced):
                    continue
                if ends[i, 0] != open_value[depth] and ends[i, 1] != open_value[depth]:
                    continue
                extended[depth] = True  # seq[:depth] can go on, so it isn't a line itself
                step = 0 if double[i] else 1
                discounted = cum_in[depth] + power[non_doubles[depth] + step] * value[i]
                if best > -np.inf and discounted + _bound(by_value, value, used, i, non_doubles[depth] + step, max_length - depth - 1, power) <= best:
                    continue
                found = i
                break
            if found >= 0:
                next_try[depth] = found + 1
                used[found] = True
                seq[depth] = found
                step = 0 if double[found] else 1
                non_doubles[depth + 1] = non_doubles[depth] + step
                cum_in[depth + 1] = cum_in[depth] + power[non_doubles[depth + 1]] * value[found]
                cum_value[depth + 1] = cum_value[depth] + value[found]
                open_value[depth + 1] = ends[found, 1] if ends[found, 0] == open_value[depth] else ends[found, 0]
                depth += 1
                next_try[depth] = 0
                extended[depth] = False
                continue
            record = depth > 0 and not extended[depth]

        if record:
            score = cum_in[depth] - off_disc ** (non_doubles[depth] - 1) * (total_value - cum_value[depth])
            if score > best:
                best = score
                best_length = depth
                best_seq[:depth] = seq[:depth]

        # back up one domino
        depth -= 1
        if depth < 0:
            break
        used[seq[depth]] = False
    return best_seq, best_length, best


@njit(cache=True)
def _bound(by_value, value, used, skip, non_doubles, room, power):
    # Most discounted pips the rest of a line could add after hand[skip], which
    # brings the line to non_doubles non-doubles. Two doubles can't be played in
    # a row, so at least (j + 1) // 2 of the next j + 1 dominoes are non-doubles
    # and the j-th one (from 0) is discounted by at most
    # in_disc ** (non_doubles - 1 + (j + 1) // 2). Giving the biggest pips the
    # smallest discounts bounds the sum. Pips left in hand only lower the score,
    # so they're ignored.
    total = 0.0
    j = 0
    for k in by_value:
        if j >= room:
            break
        if used[k] or k == skip:
            continue
        total += power[non_doubles + (j + 1) // 2] * value[k]
        j += 1
    return total


def pips_left_by_turn(dominoes: npt.NDArray[np.int_], hand: npt.ArrayLike, available: int, max_turns: int) -> npt.NDArray[np.int64]:
    """Fewest pips a player could have left after 0, 1, ..., ``max_turns`` turns of playing on their own line.

    Each number of turns gets its own best line (exact search, no discounts).
    A double costs no turn, so it's played as soon as it fits.

    Parameters
    ----------
    dominoes : (num_dominoes, 2) int array
        The domino set.
    hand : array of int
        Indices (into ``dominoes``) of the dominoes in the hand.
    available : int
        The value open at the start of the line.
    max_turns : int
        Most turns (non-doubles) to look ahead.

    Returns
    -------
    (max_turns + 1,) int array
        Pips left in hand after at most that many turns.
    """
    ends = np.ascontiguousarray(dominoes[np.asarray(hand, dtype=np.int64)], dtype=np.int64)
    return _pips_left_by_turn(ends, int(available), int(max_turns))


@njit(cache=True)
def _pips_left_by_turn(ends, available, max_turns):
    n = ends.shape[0]
    double_at = np.full(ends.max() + 1 if n > 0 else 1, -1)  # hand index of each value's double
    for i in range(n):
        if ends[i, 0] == ends[i, 1]:
            double_at[ends[i, 0]] = i
    shed = np.zeros(max_turns + 1, dtype=np.int64)  # most pips played in at most k turns

    # one entry per depth of the search
    used = np.zeros(n, dtype=np.bool_)
    seq = np.zeros(n + 1, dtype=np.int64)  # hand index played at each depth
    open_value = np.zeros(n + 1, dtype=np.int64)  # value open at each depth
    next_try = np.zeros(n + 1, dtype=np.int64)  # next hand index to try at each depth
    turns = np.zeros(n + 1, dtype=np.int64)  # non-doubles in seq[:d]
    pips = np.zeros(n + 1, dtype=np.int64)  # pips of seq[:d]

    depth = 0
    open_value[0] = available
    while depth >= 0:
        value = open_value[depth]
        forced = double_at[value] if value < double_at.shape[0] else -1
        if forced >= 0 and used[forced]:
            forced = -1
        found = -1
        for i in range(next_try[depth], n):
            if used[i] or (forced >= 0 and i != forced) or (ends[i, 0] != value and ends[i, 1] != value):
                continue
            if ends[i, 0] != ends[i, 1] and turns[depth] == max_turns:
                continue
            found = i
            break
        if found < 0:  # back up one domino
            depth -= 1
            if depth >= 0:
                used[seq[depth]] = False
            continue
        next_try[depth] = found + 1
        used[found] = True
        seq[depth] = found
        turns[depth + 1] = turns[depth] + (ends[found, 0] != ends[found, 1])
        pips[depth + 1] = pips[depth] + ends[found, 0] + ends[found, 1]
        open_value[depth + 1] = ends[found, 0] + ends[found, 1] - value
        depth += 1
        next_try[depth] = 0
        for k in range(turns[depth], max_turns + 1):  # shed never decreases with k
            if shed[k] >= pips[depth]:
                break
            shed[k] = pips[depth]
    return ends.sum() - shed


def dominoes_left_by_turn(
    dominoes: npt.NDArray[np.int_], hand: npt.ArrayLike, available: int, max_turns: int, width: int = 100
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Which dominoes a player would have left after the best 0, 1, ..., ``max_turns`` turns on their own line.

    The same question as :func:`pips_left_by_turn`, answered domino by domino
    and with a capped search: after each turn it keeps only the ``width``
    partial lines with the most pips ending in each value. That stays fast for
    big hands, where the number of lines explodes, and has matched the exact
    search wherever that finishes.

    Parameters
    ----------
    dominoes, hand, available, max_turns
        As in :func:`pips_left_by_turn`. The hand can have up to 62 dominoes.
    width : int
        Partial lines kept per open value.

    Returns
    -------
    pips : (max_turns + 1,) int array
        Fewest pips left after at most that many turns.
    left : (max_turns + 1, num_in_hand) float array
        Whether each domino (in the order of ``hand``) is still in the hand
        then. When several sets of dominoes are equally good to play, the
        fraction of them that leave it.
    """
    ends = np.ascontiguousarray(dominoes[np.asarray(hand, dtype=np.int64)], dtype=np.int64).reshape(-1, 2)
    return _dominoes_left_by_turn(ends, int(available), int(max_turns), int(width), int(dominoes.max()) + 1)


@njit(cache=True)
def _dominoes_left_by_turn(ends, available, max_turns, width, num_values):
    n = ends.shape[0]
    size = ends[:, 0] + ends[:, 1]
    double_at = np.full(num_values, -1)  # hand index of each value's double
    for i in range(n):
        if ends[i, 0] == ends[i, 1]:
            double_at[ends[i, 0]] = i

    # the partial lines kept after the current turn, by the value they end in: most pips first, as bit masks over the hand
    mask = np.zeros((num_values, width), dtype=np.int64)
    pips = np.zeros((num_values, width), dtype=np.int64)
    kept = np.zeros(num_values, dtype=np.int64)
    kept[available] = 1
    if double_at[available] >= 0:
        mask[available, 0] = 1 << double_at[available]
        pips[available, 0] = 2 * available

    shed = np.zeros(max_turns + 1, dtype=np.int64)
    left = np.ones((max_turns + 1, n))
    best = -1  # most pips played so far, in how many ways, and how many of those play each domino
    ways = 0
    plays = np.zeros(n, dtype=np.int64)
    for turn in range(max_turns + 1):
        if turn > 0:
            new_mask = np.zeros((num_values, width), dtype=np.int64)
            new_pips = np.zeros((num_values, width), dtype=np.int64)
            new_kept = np.zeros(num_values, dtype=np.int64)
            for value in range(num_values):
                for j in range(kept[value]):
                    for i in range(n):
                        if (mask[value, j] >> i) & 1 or ends[i, 0] == ends[i, 1] or (ends[i, 0] != value and ends[i, 1] != value):
                            continue
                        end = size[i] - value
                        line = mask[value, j] | (1 << i)
                        total = pips[value, j] + size[i]
                        if double_at[end] >= 0 and not (line >> double_at[end]) & 1:  # doubles are free
                            line |= 1 << double_at[end]
                            total += 2 * end
                        if new_kept[end] == width and total <= new_pips[end, width - 1]:
                            continue
                        seen = False
                        for q in range(new_kept[end]):
                            if new_mask[end, q] == line:
                                seen = True
                                break
                        if seen:
                            continue
                        q = min(new_kept[end], width - 1)
                        while q > 0 and new_pips[end, q - 1] < total:
                            new_pips[end, q] = new_pips[end, q - 1]
                            new_mask[end, q] = new_mask[end, q - 1]
                            q -= 1
                        new_pips[end, q] = total
                        new_mask[end, q] = line
                        new_kept[end] = min(new_kept[end] + 1, width)
            mask, pips, kept = new_mask, new_pips, new_kept
        for value in range(num_values):
            for j in range(kept[value]):
                if pips[value, j] < best:
                    break
                if pips[value, j] > best:
                    best = pips[value, j]
                    ways = 0
                    plays[:] = 0
                ways += 1
                for i in range(n):
                    plays[i] += (mask[value, j] >> i) & 1
        shed[turn] = best
        for i in range(n):
            left[turn, i] = 1 - plays[i] / ways
    return size.sum() - shed, left
