from .base import DominoAgent
from .rules import BestLineAgent, DoubleAgent, GreedyAgent, PersistentLineAgent, StupidAgent
from .value import (
    AttCnnLineValueAgent,
    AttGraphSearchValueAgent,
    AttGraphValueAgent,
    AttOpenHandsValueAgent,
    AttSearchValueAgent,
    AttTableGraphSearchValueAgent,
    AttTileValueAgent,
    BasicValueAgent,
    LineValueAgent,
    LineValueAgentSmall,
    ValueAgent,
)

AGENTS: dict[str, type[DominoAgent]] = {
    cls.name: cls
    for cls in (
        DominoAgent,
        GreedyAgent,
        StupidAgent,
        DoubleAgent,
        BestLineAgent,
        PersistentLineAgent,
        BasicValueAgent,
        LineValueAgent,
        LineValueAgentSmall,
        AttCnnLineValueAgent,
        AttSearchValueAgent,
        AttGraphValueAgent,
        AttGraphSearchValueAgent,
        AttTableGraphSearchValueAgent,
        AttTileValueAgent,
        AttOpenHandsValueAgent,
    )
}
"""Every agent class, by its ``name``."""

__all__ = [
    "AGENTS",
    "AttCnnLineValueAgent",
    "AttGraphSearchValueAgent",
    "AttGraphValueAgent",
    "AttOpenHandsValueAgent",
    "AttSearchValueAgent",
    "AttTableGraphSearchValueAgent",
    "AttTileValueAgent",
    "BasicValueAgent",
    "BestLineAgent",
    "DominoAgent",
    "DoubleAgent",
    "GreedyAgent",
    "LineValueAgent",
    "LineValueAgentSmall",
    "PersistentLineAgent",
    "StupidAgent",
    "ValueAgent",
]
