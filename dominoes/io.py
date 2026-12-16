"""Loading saved value agents."""

from pathlib import Path

import numpy as np
import torch

from .agents import AGENTS
from .agents.value import ValueAgent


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
    """
    saved = torch.load(path, map_location=device)
    prms = dict(saved["parameters"])
    cls = AGENTS[saved["agent"]]
    agent = cls(
        prms.pop("num_players"),
        prms.pop("highest"),
        device=device,
        rng=rng,
        output_dim=prms.pop("output_dim"),
        predict_score=prms.pop("predict_score"),
    )
    for key, value in prms.items():
        if not hasattr(agent, key):
            raise ValueError(f"{path} has unknown parameter {key!r} for {cls.__name__}")
        setattr(agent, key, value)
    agent.network.load_state_dict(saved["state_dict"])
    agent.set_learning(learning)
    return agent
