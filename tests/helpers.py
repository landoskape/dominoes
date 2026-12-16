"""Shared test helpers: the legacy fixtures and the saved weights."""

import importlib.util
import tempfile
import unittest
from functools import cache
from pathlib import Path

import torch

import dominoes
from dominoes.agents import AGENTS

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "legacy_reference.pt"
SAVED_NETWORKS = ROOT / "experiments" / "savedNetworks"

# legacy agent names -> new agent classes
LEGACY_AGENTS = {"default": AGENTS["dominoAgent"], **AGENTS}

_spec = importlib.util.spec_from_file_location("convert_legacy_weights", ROOT / "scripts" / "convert_legacy_weights.py")
converter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(converter)

_tmp = tempfile.TemporaryDirectory()


@cache
def legacy() -> dict:
    """The recorded behaviour of the pre-refactor code (see tests/legacy/make_fixtures.py)."""
    return torch.load(FIXTURES)


def legacy_agent(file_name: str, learning: bool = False):
    """Load trained legacy weights through the converter, or skip if they aren't on this machine.

    The trained weights are not in git (``*.npy`` is ignored), so these tests
    only run where ``experiments/savedNetworks`` holds them.
    """
    path = SAVED_NETWORKS / file_name
    if not path.exists():
        raise unittest.SkipTest(f"trained weights not found: {path}")
    out = Path(_tmp.name) / Path(file_name).with_suffix(".pt").name
    if not out.exists():
        converter.convert(path, out)
    return dominoes.load_agent(out, learning=learning)


def replay_game(agents, recorded: dict) -> list:
    """Replay recorded hands (fixed seats, recorded deals) and return the new HandRecords."""
    game = dominoes.DominoGame(legacy()["highest"], agents, shuffle_agents=False)
    for counter, hand in enumerate(recorded["hands"]):
        game.play_hand(counter, deal=hand["assignments"])
    return game.hands
