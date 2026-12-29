"""Paths and small helpers shared by the experiment scripts."""

import re
from pathlib import Path

import numpy as np
import torch

from dominoes.agents import AGENTS, LineValueAgent

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = ROOT / "experiments" / "savedNetworks"  # trained agent weights (.pt)
RESULTS = ROOT / "experiments" / "savedResults"  # numerical results (.npz)
FIGURES = ROOT / "docs" / "media"  # figures used in the docs

# Training uses the GPU: the replay updates are large batches (GPU ~1.2-1.4x faster per hand).
# Playing uses the CPU: choosing a play is a batch of a few options, where the GPU's
# launch and transfer overhead makes it slower (~0.8x). See benchmarks/.
TRAIN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PLAY_DEVICE = "cpu"


def ensure_dirs() -> None:
    """Create the output folders if they don't exist."""
    for path in (NETWORKS, RESULTS, FIGURES):
        path.mkdir(parents=True, exist_ok=True)


def weights_path(name: str) -> Path:
    """Path of saved weights, from a bare file name or a full path."""
    path = Path(name)
    if not path.suffix:
        path = path.with_suffix(".pt")
    return path if path.is_absolute() or path.exists() else NETWORKS / path


def value_agent_name(
    agent: str,
    highest: int | list[int],
    num_players: int | list[int],
    opponents: list[str],
    replay: bool = True,
    max_line_length: int | None = None,
) -> str:
    """Default file name for a trained value agent, built from its training settings.

    Parameters
    ----------
    agent : str
        Agent type, e.g. ``"lineValueAgent"``.
    highest : int or list of int
        Highest domino in the set (the network's input size depends on it), or
        in every set trained with (e.g. ``d9-12``).
    num_players : int or list of int
        Players at the table (the network's input size depends on it), or every
        table size trained at (for agents that play at several, e.g. ``p3-4-5``).
    opponents : list of str
        Opponent label for each training stage, in order.
    replay : bool
        Whether the agent trained with its replay buffer.
    max_line_length : int or None
        Longest line a line agent summarises, None for no limit. Named as
        ``line<n>`` or ``lineAll`` for line agents; ignored for other agents.

    Returns
    -------
    str
        E.g. ``trainValueAgent_lineValueAgent_d9_p4_lineAll_withReplay_against_doubleAgent``.
        Saved files add a run number to this (see :func:`run_name`).
    """
    players, sets = ("-".join(str(n) for n in np.atleast_1d(values)) for values in (num_players, highest))
    lines = ""
    if issubclass(AGENTS[agent], LineValueAgent):
        lines = "lineAll_" if max_line_length is None else f"line{max_line_length}_"
    return f"trainValueAgent_{agent}_d{sets}_p{players}_{lines}" + ("withReplay_" if replay else "") + "against_" + "_then_".join(opponents)


def run_name(base: str, run: int) -> str:
    """Name of run ``run`` of the agent named ``base``, e.g. ``<base>_run2``."""
    return f"{base}_run{run}"


def existing_runs(base: str) -> list[int]:
    """Run numbers saved in experiments/savedNetworks for ``base``, in increasing order."""
    pattern = re.compile(re.escape(base) + r"_run(\d+)")
    return sorted(int(m.group(1)) for path in NETWORKS.glob(f"{base}_run*.pt") if (m := pattern.fullmatch(path.stem)))


def next_run(base: str) -> int:
    """The first unused run number for ``base`` (1 if there are none yet)."""
    runs = existing_runs(base)
    return runs[-1] + 1 if runs else 1


def latest_run(base: str) -> str:
    """Name of the highest-numbered saved run of ``base``.

    Raises
    ------
    FileNotFoundError
        If no run of ``base`` is saved.
    """
    runs = existing_runs(base)
    if not runs:
        raise FileNotFoundError(f"no saved runs of {base} in {NETWORKS}")
    return run_name(base, runs[-1])


def latest_run_for_table(
    agent: str, highest: int, num_players: int, opponents: list[str], replay: bool = True, max_line_length: int | None = None
) -> str:
    """Name of the most recently saved run of ``agent`` that trained at ``num_players``.

    Matches runs trained at any set of table sizes (e.g. ``p4`` or ``p3-4-5``)
    as long as it includes ``num_players``; other settings must match exactly.

    Raises
    ------
    FileNotFoundError
        If no matching run is saved.
    """
    before, after = value_agent_name(agent, highest, 0, opponents, replay, max_line_length).split("_p0_")
    pattern = re.compile(re.escape(before) + r"_p([\d-]+)_" + re.escape(after) + r"_run\d+")
    runs = [
        path
        for path in NETWORKS.glob(f"{before}_p*_{after}_run*.pt")
        if (m := pattern.fullmatch(path.stem)) and num_players in [int(n) for n in m.group(1).split("-")]
    ]
    if not runs:
        raise FileNotFoundError(f"no saved runs of {before}_p*_{after} that include {num_players} players in {NETWORKS}")
    return max(runs, key=lambda path: path.stat().st_mtime).stem


def final_estimate(tracked: np.ndarray, fraction: float) -> np.ndarray:
    """Average over the last ``fraction`` of rows (at least one)."""
    n = max(1, int(len(tracked) * fraction))
    return tracked[-n:].mean(axis=0)
