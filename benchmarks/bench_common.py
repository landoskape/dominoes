"""Shared setup for the benchmarks: real decision points, timing, and device handling.

Decision points come from real games: a ``lineValueAgent`` (freshly
initialised with a fixed seed, since line agents need retraining with the
current line features) plays against rule agents, and each time it has a choice
to make we keep a snapshot (hand, seat, open value, legal plays and the engine that
simulates them). The benchmarks then replay exactly those choices with the old
and new code.
"""

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from dominoes import DominoGame
from dominoes.agents import BasicValueAgent, DoubleAgent, GreedyAgent, LineValueAgent, PersistentLineAgent
from dominoes.agents.base import GameEngine
from dominoes.agents.value import ValueAgent

HIGHEST = 9
NUM_PLAYERS = 4


@dataclass
class Decision:
    """A snapshot of the value agent at the moment it chose a play."""

    hand: npt.NDArray[np.int_]
    seat: int
    available: int
    locations: npt.NDArray[np.int_]
    dominoes: npt.NDArray[np.int_]
    engine: GameEngine


def devices() -> list[str]:
    """CPU, plus CUDA when it is available."""
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def line_agent(device: str = "cpu", seed: int = 0, rng: np.random.Generator | None = None) -> LineValueAgent:
    """A line value agent with weights initialised from ``seed`` (the same weights on every device), learning off."""
    return _seeded(LineValueAgent, device, seed, rng)


def basic_agent(device: str = "cpu", seed: int = 0) -> BasicValueAgent:
    """A basic value agent with weights initialised from ``seed``, learning off."""
    return _seeded(BasicValueAgent, device, seed, None)


def _seeded(agent_class: type[ValueAgent], device: str, seed: int, rng: np.random.Generator | None) -> ValueAgent:
    torch.manual_seed(seed)
    agent = agent_class(NUM_PLAYERS, HIGHEST, device="cpu", rng=rng)
    agent.network.to(device)
    agent.device = device
    agent.set_learning(False)
    return agent


def collect_decisions(num_hands: int = 20, seed: int = 0) -> list[Decision]:
    """Play ``num_hands`` hands and keep every decision the line value agent faced with at least one legal play."""
    rng = np.random.default_rng(seed)
    agent = line_agent(rng=rng)
    decisions: list[Decision] = []
    select_play = agent.select_play

    def recording_select_play(engine=None):
        locations, dominoes = agent.play_options()
        if len(locations) > 0:
            decisions.append(
                Decision(
                    hand=agent.hand.copy(),
                    seat=agent.seat,
                    available=int(agent.available[0]),
                    locations=locations,
                    dominoes=dominoes,
                    engine=engine,
                )
            )
        return select_play(engine)

    agent.select_play = recording_select_play
    agents = [agent, PersistentLineAgent, DoubleAgent, GreedyAgent]
    game = DominoGame(HIGHEST, agents, shuffle_agents=True, rng=rng)
    game.play_game(rounds=num_hands)
    return decisions


def restore(agent: ValueAgent, decision: Decision) -> None:
    """Put an agent back into the position it was in at ``decision``."""
    agent.set_seat(decision.seat)
    agent.hand = decision.hand
    agent.hand_values = agent.dominoes[decision.hand]
    agent.available = agent.available.copy()
    agent.available[0] = decision.available


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def time_it(fn: Callable[[], object], device: str = "cpu", repeats: int = 5, warmup: int = 1) -> float:
    """Median wall-clock seconds of ``fn()`` over ``repeats`` runs, after ``warmup`` untimed runs."""
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def fmt_time(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds * 1e6:.1f} us"


def print_table(header: list[str], rows: list[list[str]]) -> None:
    """Print a markdown table."""
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def environment() -> str:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return f"torch {torch.__version__}, numpy {np.__version__}, CPU threads {torch.get_num_threads()}, GPU {gpu}"
