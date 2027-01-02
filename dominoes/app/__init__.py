"""Web interface for following a real hand with an agent advising one seat (``python -m dominoes.app``)."""

from .server import create_app

__all__ = ["create_app"]
