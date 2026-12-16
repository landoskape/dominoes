"""Convert value-agent weights saved by the pre-refactor code (.npy) to the new format (.pt).

The old ``saveAgentParameters`` wrote a pickled numpy array holding
``[agent_parameters, state_dict, description]``. This script reads those files
and writes ``.pt`` files that :func:`dominoes.load_agent` reads. Old files are
left untouched.

Only ``basicValueAgent`` weights can be converted. Line value agents now
compute a different line feature 2 (see ``LineValueAgent.line_feature_version``),
so their old weights don't fit and they need retraining.

Usage::

    python scripts/convert_legacy_weights.py experiments/savedNetworks/trainValueAgent_*.npy
"""

import argparse
from pathlib import Path

import numpy as np
import torch

# old camelCase parameter names -> new names; parameters not listed are dropped
PARAMETER_NAMES = {
    "numPlayers": "num_players",
    "highestDominoe": "highest",
    "lam": "lam",
    "alpha": "alpha",
    "inLineDiscount": "in_line_discount",
    "offLineDiscount": "off_line_discount",
    "lineTemperature": "line_temperature",
    "maxLineLength": "max_line_length",
}
DROPPED = {"dominoes", "numDominoes"}  # derived from the game size in the new code


def agent_name(path: Path) -> str:
    """Agent class name, from the legacy file name."""
    for name in ("lineValueAgentSmall", "lineValueAgent", "basicValueAgent"):
        if name in path.name:
            return name
    raise ValueError(f"can't tell which agent {path.name} is for; its name must contain the agent type")


def convert(path: Path, out: Path | None = None) -> Path:
    """Convert one legacy file and return the path written.

    Parameters
    ----------
    path : Path
        Legacy ``.npy`` file.
    out : Path, optional
        Output path. Defaults to ``path`` with a ``.pt`` suffix.

    Returns
    -------
    Path
        The ``.pt`` file written.
    """
    name = agent_name(path)
    if name != "basicValueAgent":
        raise ValueError(f"{path.name}: {name} weights can't be converted; line value agents changed their inputs and need retraining")
    legacy_prms, legacy_state, description = np.load(path, allow_pickle=True)
    unknown = set(legacy_prms) - set(PARAMETER_NAMES) - DROPPED
    if unknown:
        raise ValueError(f"{path.name} has parameters this converter doesn't know: {sorted(unknown)}")
    parameters = {PARAMETER_NAMES[k]: v for k, v in legacy_prms.items() if k in PARAMETER_NAMES}
    parameters["num_players"] = int(parameters["num_players"])
    parameters["highest"] = int(parameters["highest"])
    # weights saved before these options existed always predicted the agent's own score
    output_dim = next(v for k, v in legacy_state.items() if k.startswith("fc4.weight")).shape[0]
    parameters.update(output_dim=int(output_dim), predict_score=True)

    state_dict = {k.replace("ffLayer.", "ff_layer."): v.detach().cpu() for k, v in legacy_state.items()}
    out = path.with_suffix(".pt") if out is None else out
    torch.save(
        dict(agent=name, parameters=parameters, state_dict=state_dict, description=f"{description} (converted from {path.name})"),
        out,
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path, help="legacy .npy files")
    for f in parser.parse_args().files:
        print(f"{f} -> {convert(f)}")
