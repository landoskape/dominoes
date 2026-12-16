"""Multiplayer ELO ratings (see docs/multiplayerElo.md)."""

from collections.abc import Sequence


def expected(rating_a: float, rating_b: float) -> float:
    """Probability that a player rated ``rating_a`` beats one rated ``rating_b``."""
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def update(score: float, expected_score: float, k: float = 32) -> float:
    """Rating change for an actual ``score`` (1 win, 0 loss) against ``expected_score``."""
    return k * (score - expected_score)


def update_ratings(ratings: Sequence[float], players: Sequence[int], game_scores: Sequence[float], k: float = 32) -> list[float]:
    """New ratings after one game.

    Players are ranked by game score (lowest wins). Each adjacent pair in that
    ranking is treated as a head-to-head game the better-placed player won,
    and each player's rating moves by the sum of its pairwise updates.

    Parameters
    ----------
    ratings : sequence of float
        Current rating of every player in the league.
    players : sequence of int
        League indices of the players in this game.
    game_scores : sequence of float
        Each player's total score in the game (same order as ``players``).
    k : float
        ELO K-factor.

    Returns
    -------
    list of float
        Updated ratings for the whole league.
    """
    order = sorted(range(len(game_scores)), key=lambda i: game_scores[i])
    ranked = [players[i] for i in order]
    changes = [0.0] * len(ranked)
    for i in range(len(ranked) - 1):
        change = round(update(1, expected(ratings[ranked[i]], ratings[ranked[i + 1]]), k), 2)
        changes[i] += change
        changes[i + 1] -= change
    new = list(ratings)
    for player, change in zip(ranked, changes):
        new[player] += change
    return new
