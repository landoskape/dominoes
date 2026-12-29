"""A small web server for following a real hand of dominoes with an agent advising one seat.

There is one table at a time, held in memory. Every change is also saved as
JSON (see :meth:`dominoes.live.LiveHand.to_dict`) so a hand can be looked at
or resumed later. The page in ``static/`` is the interface.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..agents import AGENTS
from ..agents.base import DominoAgent
from ..agents.value import ValueAgent
from ..io import incompatibility, load_agent
from ..live import DUMMY, IllegalMove, LiveHand, default_hand_sizes, domino_index, lower_is_better

STATIC = Path(__file__).parent / "static"

# rule-based agents offered by name; trained agents come from saved files
RULE_AGENTS = ["greedyAgent", "doubleAgent", "bestLineAgent", "persistentLineAgent", "stupidAgent", "dominoAgent"]


@dataclass
class SavedAgent:
    """A trained agent file and the table it was trained for."""

    path: Path
    agent: str
    num_players: int
    highest: int


def find_saved_agents(directory: Path, pattern: str) -> dict[str, SavedAgent]:
    """Trained value agents in ``directory`` matching ``pattern``, keyed by file stem.

    Files saved by an incompatible version are left out, with a note on the console.
    """
    found = {}
    for path in sorted(directory.glob(pattern)):
        saved = torch.load(path, map_location="cpu", weights_only=False)  # our own saves hold numpy values
        problem = incompatibility(saved)
        if problem is not None:
            print(f"Not offering {path.name}: {problem}")
            continue
        found[path.stem] = SavedAgent(path, saved["agent"], saved["parameters"]["num_players"], saved["parameters"]["highest"])
    return found


# ------------------------------------------------------------- requests ---
class NewHand(BaseModel):
    highest: int
    players: list[str]
    my_seat: int
    start_value: int
    first_player: int
    hand_sizes: list[int]
    my_hand: list[tuple[int, int]]
    agent: str


class Play(BaseModel):
    domino: tuple[int, int]
    line: int  # seat, or -1 for the dummy line


@dataclass
class Table:
    """The server's state: the current hand, its players' names and where it is saved."""

    saved_agents: dict[str, SavedAgent]
    games_dir: Path
    live: LiveHand | None = None
    players: list[str] = field(default_factory=list)
    agent_name: str = ""
    file: Path | None = None
    started: str = ""

    def make_agent(self, name: str, num_players: int, highest: int) -> DominoAgent:
        if name in self.saved_agents:
            return load_agent(self.saved_agents[name].path)
        if name in RULE_AGENTS:
            return AGENTS[name](num_players, highest)
        raise HTTPException(400, f"unknown agent {name!r}")

    def save(self) -> None:
        self.games_dir.mkdir(parents=True, exist_ok=True)
        data = dict(started=self.started, players=self.players, agent_name=self.agent_name, **self.live.to_dict())
        self.file.write_text(json.dumps(data, indent=1))


def view(table: Table) -> dict:
    """Everything the page needs to draw the table."""
    live = table.live
    if live is None:
        return dict(active=False)

    def tile(d):
        return list(live.pips(d))

    current = live.current_player
    advice = live.advise()
    value_label = "value"
    if isinstance(live.agent, ValueAgent) and live.agent.predict_score:
        value_label = "predicted pips left"
    elif not isinstance(live.agent, ValueAgent):
        value_label = "agent score"
    return dict(
        active=True,
        players=table.players,
        highest=live.highest,
        my_seat=live.my_seat,
        start_value=live.start_value,
        agent=table.agent_name,
        current_player=None if live.over else current,
        my_turn=live.my_turn,
        over=live.over,
        end_reason=live.end_reason,
        hand_sizes=live.state.hand_size.tolist(),
        my_hand=sorted((tile(d) for d in live.hand), key=lambda t: (-sum(t), t)),
        my_pips=live.my_pips(),
        lines=[
            dict(
                seat=seat,
                tiles=[list(t) for t in live.line_tiles[seat]],
                open=int(live.state.available[seat]),
                penny_up=bool(live.state.cant_play[seat]),
                passed=bool(live.state.didnt_play[seat]),
            )
            for seat in range(live.num_players)
        ],
        dummy=dict(tiles=[list(t) for t in live.dummy_tiles], open=int(live.state.dummy_available), playable=bool(live.state.dummy_playable)),
        open_lines=[] if live.over else [dict(line=line, value=value) for line, value in live.open_lines(current)],
        unseen=[tile(d) for d in live.unseen()],
        legal=[] if live.over else [dict(domino=tile(d), line=line) for d, line in live.legal_plays()],
        advice=[dict(domino=tile(o.domino), line=o.line, value=o.value if np.isfinite(o.value) else None, recommended=o.recommended) for o in advice],
        value_label=value_label,
        lower_is_better=lower_is_better(live.agent),
        moves=[dict(player=m.player, domino=None if m.domino is None else tile(m.domino), line=m.line) for m in live.moves],
        saved_to=str(table.file),
    )


def create_app(saved_agents_dir: Path, agent_pattern: str, games_dir: Path) -> FastAPI:
    """Build the app.

    Parameters
    ----------
    saved_agents_dir : Path
        Folder holding trained agent ``.pt`` files.
    agent_pattern : str
        Glob for the trained agent files to offer.
    games_dir : Path
        Folder where each hand is saved as JSON.

    Returns
    -------
    FastAPI
        The app; serve it with uvicorn.
    """
    table = Table(find_saved_agents(saved_agents_dir, agent_pattern), games_dir)
    app = FastAPI(title="Dominoes advisor")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def changed() -> dict:
        table.save()
        return view(table)

    def require_hand() -> LiveHand:
        if table.live is None:
            raise HTTPException(409, "no hand in progress")
        return table.live

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config():
        return dict(
            rule_agents=RULE_AGENTS,
            trained_agents=[dict(name=k, agent=v.agent, num_players=v.num_players, highest=v.highest) for k, v in table.saved_agents.items()],
            default_hand_sizes={f"{h},{n}": default_hand_sizes(h, n) for h in (6, 9, 12, 15) for n in range(2, 9)},
            dummy=DUMMY,
        )

    @app.get("/api/state")
    def state():
        return view(table)

    @app.post("/api/hand")
    def new_hand(req: NewHand):
        n = len(req.players)
        agent = table.make_agent(req.agent, n, req.highest)
        try:
            hand = [domino_index(req.highest, a, b) for a, b in req.my_hand]
            live = LiveHand(req.highest, n, req.my_seat, hand, req.start_value, req.first_player, req.hand_sizes, agent)
        except ValueError as err:
            raise HTTPException(400, str(err))
        table.live = live
        table.players = req.players
        table.agent_name = req.agent
        table.started = datetime.now().isoformat(timespec="seconds")
        table.file = table.games_dir / f"{datetime.now():%Y%m%d-%H%M%S}-double{req.start_value}.json"
        return changed()

    @app.post("/api/play")
    def play(req: Play):
        live = require_hand()
        try:
            live.play(domino_index(live.highest, *req.domino), req.line)
        except ValueError as err:  # IllegalMove, or a tile outside the set
            raise HTTPException(400, str(err))
        return changed()

    @app.post("/api/pass")
    def pass_turn():
        live = require_hand()
        try:
            live.pass_turn()
        except IllegalMove as err:
            raise HTTPException(400, str(err))
        return changed()

    @app.post("/api/undo")
    def undo():
        live = require_hand()
        try:
            live.undo()
        except IllegalMove as err:
            raise HTTPException(400, str(err))
        return changed()

    @app.post("/api/end")
    def end():
        table.live = None
        return view(table)

    return app
