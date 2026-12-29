"""Basic facts about a set of dominoes: the tiles, their values and how they join."""

import itertools

import numpy as np
import numpy.typing as npt


def get_dominoes(highest: int) -> npt.NDArray[np.int_]:
    """List every domino in a double-``highest`` set.

    Parameters
    ----------
    highest : int
        Highest pip value in the set (9 for double-nine).

    Returns
    -------
    dominoes : (num_dominoes, 2) int array
        Each row is one domino. Rows are ordered as combinations with
        replacement of ``0..highest``, so ``(0,0), (0,1), ..., (highest, highest)``.
        A domino is referred to everywhere else by its row index in this array.
    """
    return np.array(list(itertools.combinations_with_replacement(range(highest + 1), 2)), dtype=int)


def num_dominoes(highest: int) -> int:
    """Number of dominoes in a double-``highest`` set.

    Parameters
    ----------
    highest : int
        Highest pip value in the set.

    Returns
    -------
    int
        ``(highest + 1) * (highest + 2) / 2``.
    """
    return (highest + 1) * (highest + 2) // 2


def index_in_larger_set(highest: int, larger: int) -> npt.NDArray[np.int_]:
    """Where each domino of a double-``highest`` set is listed in a double-``larger`` set.

    Parameters
    ----------
    highest, larger : int
        Highest pip value in each set, with ``highest <= larger``.

    Returns
    -------
    (num_dominoes,) int array
        Row in ``get_dominoes(larger)`` of every row of ``get_dominoes(highest)``.
    """
    first, second = get_dominoes(highest).T
    return first * (larger + 1) - first * (first - 1) // 2 + second - first


def hand_value(dominoes: npt.NDArray[np.int_], hand: npt.ArrayLike) -> int:
    """Total pips in a hand.

    Parameters
    ----------
    dominoes : (num_dominoes, 2) int array
        The domino set, from :func:`get_dominoes`.
    hand : array of int
        Indices of the dominoes in the hand.

    Returns
    -------
    int
        Sum of both halves of every domino in the hand.
    """
    return int(np.sum(dominoes[hand]))


def play_direction(available: int, domino: npt.NDArray[np.int_]) -> tuple[int, int]:
    """How a domino joins onto a line.

    Parameters
    ----------
    available : int
        The value open at the end of the line.
    domino : (2,) int array
        The two halves of the domino being played.

    Returns
    -------
    direction : int
        0 if the domino is played forward (its first half matches), 1 if reversed.
    next_available : int
        The value open at the end of the line after the play.

    Raises
    ------
    ValueError
        If neither half of the domino matches ``available``.
    """
    if available == domino[0]:
        return 0, int(domino[1])
    if available == domino[1]:
        return 1, int(domino[0])
    raise ValueError(f"domino {tuple(domino)} cannot be played on {available}")


def softmax(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Numerically stable softmax of a 1-D array.

    Parameters
    ----------
    values : array of float
        Input values.

    Returns
    -------
    array of float
        Probabilities summing to 1.
    """
    values = np.asarray(values)
    ev = np.exp(values - np.max(values))
    return ev / np.sum(ev)
