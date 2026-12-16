"""A league of agents that play random tables against each other and earn ELO ratings."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from tqdm import tqdm

from . import elo
from .agents.base import DominoAgent
from .game import DominoGame


@dataclass
class LeagueResults:
    """Tracked outcomes of :meth:`League.play_games`.

    Attributes
    ----------
    elo : (num_games, num_agents) float array
        Every agent's rating after each game.
    score : (num_games, num_agents) float array
        Average score per hand in each game (NaN for agents who sat out).
    hand_wins : (num_games, num_agents) float array
        Fraction of hands won (went out with zero) in each game (NaN if sat out).
    """

    elo: npt.NDArray[np.float64]
    score: npt.NDArray[np.float64]
    hand_wins: npt.NDArray[np.float64]


class League:
    """A pool of agents with ELO ratings.

    Parameters
    ----------
    highest : int
        Highest pip value in the set.
    num_players : int
        Players per game (sampled from the league without replacement).
    shuffle_agents : bool
        Shuffle seats each hand.
    elo_k : float
        ELO K-factor.
    elo_base : float
        Starting rating.
    device : str
        Torch device for agents created by the league.
    rng : numpy Generator, optional
        Random source for table selection, games and agents created here.
    """

    def __init__(
        self,
        highest: int,
        num_players: int,
        shuffle_agents: bool = True,
        elo_k: float = 32,
        elo_base: float = 1500,
        device: str = "cpu",
        rng: np.random.Generator | None = None,
    ):
        self.highest = highest
        self.num_players = num_players
        self.shuffle_agents = shuffle_agents
        self.elo_k = elo_k
        self.elo_base = elo_base
        self.device = device
        self.rng = rng if rng is not None else np.random.default_rng()
        self.agents: list[DominoAgent] = []
        self.elo: list[float] = []

    @property
    def num_agents(self) -> int:
        return len(self.agents)

    def add_agent(self, agent: DominoAgent) -> int:
        """Add an agent instance; returns its league index."""
        if agent.num_players != self.num_players or agent.highest != self.highest:
            raise ValueError(
                f"{agent.name} was built for {agent.num_players} players and double-{agent.highest}, "
                f"but the league plays {self.num_players} players and double-{self.highest}"
            )
        self.agents.append(agent)
        self.elo.append(self.elo_base)
        return self.num_agents - 1

    def add_agents(self, agents: list[DominoAgent]) -> list[int]:
        """Add several agent instances; returns their league indices."""
        return [self.add_agent(agent) for agent in agents]

    def add_agent_type(self, agent_type: type[DominoAgent], num: int = 1, **attributes: Any) -> list[int]:
        """Create and add ``num`` agents of a class, setting any ``attributes`` on each.

        Example: ``league.add_agent_type(PersistentLineAgent, 4, max_line_length=12)``.
        """
        indices = []
        for _ in range(num):
            agent = agent_type(self.num_players, self.highest, device=self.device, rng=self.rng)
            for key, value in attributes.items():
                if not hasattr(agent, key):
                    raise AttributeError(f"{agent_type.__name__} has no attribute {key!r}")
                setattr(agent, key, value)
            indices.append(self.add_agent(agent))
        return indices

    def create_game(self) -> tuple[DominoGame, list[int]]:
        """A game between randomly chosen league agents, and their league indices."""
        if self.num_agents < self.num_players:
            raise ValueError(f"the league has {self.num_agents} agents but a game needs {self.num_players}")
        index = self.rng.choice(self.num_agents, size=self.num_players, replace=False).tolist()
        game = DominoGame(self.highest, [self.agents[i] for i in index], shuffle_agents=self.shuffle_agents, device=self.device, rng=self.rng)
        return game, index

    def update_elo(self, index: list[int], game_scores: npt.ArrayLike) -> None:
        """Update ratings from one game's total scores (in the order of ``index``)."""
        self.elo = elo.update_ratings(self.elo, index, list(game_scores), k=self.elo_k)

    def play_games(self, num_games: int, rounds: int | None = None, progress: bool = True) -> LeagueResults:
        """Play ``num_games`` random tables, updating ratings after each.

        Parameters
        ----------
        num_games : int
            Games to play.
        rounds : int, optional
            Hands per game (default ``highest + 1``).
        progress : bool
            Show a progress bar.

        Returns
        -------
        LeagueResults
        """
        rounds = self.highest + 1 if rounds is None else rounds
        tracked_elo = np.zeros((num_games, self.num_agents))
        score = np.full((num_games, self.num_agents), np.nan)
        hand_wins = np.full((num_games, self.num_agents), np.nan)
        for g in tqdm(range(num_games), disable=not progress):
            game, index = self.create_game()
            game.play_game(rounds=rounds)
            self.update_elo(index, game.total_score)
            tracked_elo[g] = self.elo
            score[g, index] = game.total_score / rounds
            hand_wins[g, index] = np.sum(game.score == 0, axis=0) / rounds
        return LeagueResults(elo=tracked_elo, score=score, hand_wins=hand_wins)
