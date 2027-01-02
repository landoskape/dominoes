"""Run the advisor web app: ``python -m dominoes.app`` then open http://127.0.0.1:8000."""

import argparse
from pathlib import Path

import torch
import uvicorn

from .server import create_app, warm_up

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AGENT = "search"  # best or tied for best at every table in the Dec 2026 leagues (see agents/README.md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach it from other devices on your network")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--agents-dir", type=Path, default=ROOT / "agents", help="folder of the trained agents (.pt files) to offer")
    parser.add_argument(
        "--other-agents-dir",
        type=Path,
        default=ROOT / "experiments" / "savedNetworks",
        help='folder of more trained agents, offered under "Show all trained agents" when there are any',
    )
    parser.add_argument("--other-agent-pattern", default="*ValueAgent_*.pt", help="glob for the trained agents in --other-agents-dir")
    parser.add_argument("--default-agent", default=DEFAULT_AGENT, help="trained agent the page starts on (file name without .pt)")
    parser.add_argument("--games-dir", type=Path, default=ROOT / "live_games", help="where each hand is saved as JSON")
    args = parser.parse_args()
    torch.set_num_threads(1)  # one play at a time is too little work to share out, and this leaves the computer free
    folders = [args.agents_dir, args.other_agents_dir]
    default = next((path for folder in folders if (path := folder / f"{args.default_agent}.pt").exists()), None)
    if default is not None:
        warm_up(default)
    else:
        print(f"No agent named {args.default_agent}: starting on the first trained agent that fits the table")
    app = create_app(args.agents_dir, args.games_dir, args.default_agent, args.other_agents_dir, args.other_agent_pattern)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
