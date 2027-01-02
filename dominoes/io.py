"""Loading saved value agents."""

from pathlib import Path

import numpy as np
import torch

from .agents import AGENTS
from .agents.value import LineValueAgent, ValueAgent


def incompatibility(saved: dict) -> str | None:
    """Why a saved agent (as read by ``torch.load``) can't be loaded by this version, or None if it can."""
    cls = AGENTS[saved["agent"]]
    if issubclass(cls, LineValueAgent):
        version = saved["parameters"].get("line_feature_version", 1)
        if version != cls.line_feature_version:
            return (
                f"it was trained with line feature version {version}, but {cls.__name__} now computes version "
                f"{cls.line_feature_version} (see LineValueAgent.line_feature_version); retrain it"
            )
    return None


def load_agent(path: str | Path, device: str = "cpu", rng: np.random.Generator | None = None, learning: bool = False) -> ValueAgent:
    """Rebuild a value agent saved with :meth:`ValueAgent.save`.

    Parameters
    ----------
    path : str or Path
        The ``.pt`` file.
    device : str
        Torch device to load onto.
    rng : numpy Generator, optional
        Random source for the agent.
    learning : bool
        Whether the loaded agent keeps learning. Off by default, so evaluation
        doesn't change the weights.

    Returns
    -------
    ValueAgent
        The agent, with its saved settings and weights.

    Raises
    ------
    ValueError
        If the file was saved by a version whose agent inputs differ from this
        one (see :func:`incompatibility`).
    """
    saved = torch.load(path, map_location=device, weights_only=False)  # our own saves hold numpy values
    problem = incompatibility(saved)
    if problem is not None:
        raise ValueError(f"can't load {path}: {problem}")
    prms = dict(saved["parameters"])
    cls = AGENTS[saved["agent"]]
    num_players, highest = prms.pop("num_players"), prms.pop("highest")
    init = {key: prms.pop(key) for key in cls.init_parameters if key in prms}  # settings added since it was saved keep their defaults
    agent = cls(num_players, highest, device=device, rng=rng, **init)
    for key, value in prms.items():
        if not hasattr(agent, key):
            raise ValueError(f"{path} has unknown parameter {key!r} for {cls.__name__}")
        setattr(agent, key, value)
    agent.network.load_state_dict(saved["state_dict"])
    agent.set_learning(learning)
    return agent
