"""Paths and small helpers shared by the experiment scripts."""

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = ROOT / "experiments" / "savedNetworks"  # trained agent weights (.pt)
RESULTS = ROOT / "experiments" / "savedResults"  # numerical results (.npz)
FIGURES = ROOT / "docs" / "media"  # figures used in the docs

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


def final_estimate(tracked: np.ndarray, fraction: float) -> np.ndarray:
    """Average over the last ``fraction`` of rows (at least one)."""
    n = max(1, int(len(tracked) * fraction))
    return tracked[-n:].mean(axis=0)
