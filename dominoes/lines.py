"""Enumerating and updating the lines a player could build from their hand.

A *line* is an ordered list of domino indices that can be played one after
another starting from an open value. Each line comes with a matching list of
directions (0 = forward, 1 = reversed), as in :func:`dominoes.tiles.play_direction`.
"""

import numpy as np
import numpy.typing as npt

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


def update_lines(sequences: Lines, directions: Lines, played: int | None, on_own: bool) -> tuple[Lines, Lines]:
    """Update a set of lines after a domino from the hand is played.

    Parameters
    ----------
    sequences, directions : list of list of int
        Lines from :func:`construct_lines` (or a previous update).
    played : int or None
        Index of the domino just played. ``None`` (no play) leaves the lines unchanged.
    on_own : bool
        True if the domino was played on the player's own line. Then only
        lines starting with it survive, minus their first domino. Otherwise
        every line containing it is cut just before it.

    Returns
    -------
    sequences, directions : list of list of int
        The still-valid lines, without duplicates or lines that are a prefix of
        a longer surviving line. ``[[]]`` if none are left.
    """
    if played is None or sequences == [[]]:
        return sequences, directions

    new_seq, new_dir, updated = [], [], []
    if on_own:
        for seq, dirs in zip(sequences, directions):
            if seq[0] == played:
                new_seq.append(seq[1:])
                new_dir.append(dirs[1:])
                updated.append(True)
    else:
        for seq, dirs in zip(sequences, directions):
            if played in seq:
                cut = seq.index(played)
                if cut > 0:
                    new_seq.append(seq[:cut])
                    new_dir.append(dirs[:cut])
                    updated.append(True)
            else:
                new_seq.append(seq)
                new_dir.append(dirs)
                updated.append(False)

    uq_seq, uq_dir, uq_updated = _unique(new_seq, new_dir, updated)
    if not uq_seq:
        return [[]], [[]]

    # drop updated lines that are a prefix of a longer line
    keep = []
    for seq, was_updated in zip(uq_seq, uq_updated):
        subsumed = was_updated and any(len(other) > len(seq) and seq == other[: len(seq)] for other in uq_seq)
        keep.append(not subsumed)
    return [s for s, k in zip(uq_seq, keep) if k], [d for d, k in zip(uq_dir, keep) if k]


def _unique(sequences, directions, updated):
    seen = set()
    out_seq, out_dir, out_upd = [], [], []
    for seq, dirs, upd in zip(sequences, directions, updated):
        key = tuple(seq)
        if key not in seen:
            seen.add(key)
            out_seq.append(seq)
            out_dir.append(dirs)
            out_upd.append(upd)
    return out_seq, out_dir, out_upd
