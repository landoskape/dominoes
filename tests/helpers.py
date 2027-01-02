"""Shared test helpers."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# the earlier loop / one-at-a-time implementations, kept for the benchmarks
reference = _load("benchmark_reference", ROOT / "benchmarks" / "reference.py")
