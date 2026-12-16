from .base import DominoAgent
from .rules import BestLineAgent, DoubleAgent, GreedyAgent, PersistentLineAgent, StupidAgent
from .value import BasicValueAgent, LineValueAgent, LineValueAgentSmall, ValueAgent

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
    )
}
"""Every agent class, by its ``name``."""

__all__ = [
    "AGENTS",
    "DominoAgent",
    "GreedyAgent",
    "StupidAgent",
    "DoubleAgent",
    "BestLineAgent",
    "PersistentLineAgent",
    "ValueAgent",
    "BasicValueAgent",
    "LineValueAgent",
    "LineValueAgentSmall",
]
