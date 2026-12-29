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
from ..live import DUMMY, IllegalMove, LiveHand, domino_index, lower_is_better

STATIC = Path(__file__).parent / "static"

# rule-based agents offered by name; trained agents come from saved files
RULE_AGENTS = ["greedyAgent", "doubleAgent", "bestLineAgent", "persistentLineAgent", "stupidAgent", "dominoAgent"]


@dataclass
class SavedAgent:
    """A trained agent file and the tables it can play at: ranges of players and of highest dominoes."""

    path: Path
    agent: str
    min_players: int
    max_players: int
    min_highest: int
    max_highest: int


def find_saved_agents(directory: Path, pattern: str = "*.pt") -> dict[str, SavedAgent]:
    """Trained value agents in ``directory`` matching ``pattern``, keyed by file stem.

    Files saved by an incompatible version, and agents that need to see every
    hand, are left out, with a note on the console.
    """
    found = {}
    for path in sorted(directory.glob(pattern)):
        saved = torch.load(path, map_location="cpu", weights_only=False)  # our own saves hold numpy values
        problem = incompatibility(saved)
        if problem is not None:
            print(f"Not offering {path.name}: {problem}")
            continue
        if AGENTS[saved["agent"]].sees_all_hands:
            print(f"Not offering {path.name}: it needs to see every player's hand")
            continue
        prms = saved["parameters"]
        # agents that can move between tables were saved with the largest they can play at
        players = (prms["num_players"],) * 2 if prms.get("max_players") is None else (2, prms["max_players"])
        highest = (prms["highest"],) * 2 if prms.get("max_highest") is None else (1, prms["max_highest"])
        found[path.stem] = SavedAgent(path, saved["agent"], *players, *highest)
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


class Correction(BaseModel):
    my_hand: list[tuple[int, int]] | None = None  # every tile I was dealt
    tiles_left: list[int] | None = None  # what each seat holds now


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
        if not self.live.moves and not self.file.exists():
            return  # nothing has happened yet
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
    last = live.moves[-1] if live.moves else None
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
        first_player=live.first_player,
        agent=table.agent_name,
        current_player=None if live.over else current,
        my_turn=live.my_turn,
        goes_again=last is not None and last.domino is not None and not live.over and last.player == current,  # they played a double
        over=live.over,
        end_reason=live.end_reason,
        hand_sizes=live.state.hand_size.tolist(),
        my_hand=sorted((tile(d) for d in live.hand), key=lambda t: (-sum(t), t)),
        my_pips=live.my_pips(),
        my_dealt=[tile(d) for d in live.my_hand],
        my_run=[list(t) for t in live.best_run()],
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
        legal=[] if live.over else [dict(domino=tile(d), line=line, ruled_out=live.ruled_out(current, d)) for d, line in live.legal_plays()],
        advice=[dict(domino=tile(o.domino), line=o.line, value=o.value if np.isfinite(o.value) else None, recommended=o.recommended) for o in advice],
        value_label=value_label,
        lower_is_better=lower_is_better(live.agent),
        moves=[dict(player=m.player, domino=None if m.domino is None else tile(m.domino), line=m.line) for m in live.moves],
        saved_to=str(table.file),
    )


def warm_up(path: Path) -> None:
    """Load an agent and ask it for one play, so that the first real hand doesn't wait for that."""
    highest, num_players = 9, 3
    hand = [domino_index(highest, a, highest) for a in range(5)]
    LiveHand(highest, num_players, 0, hand, highest, 0, [6, 5, 5], load_agent(path)).best_run()


def create_app(
    agents_dir: Path,
    games_dir: Path,
    default_agent: str | None = None,
    other_agents_dir: Path | None = None,
    other_agent_pattern: str = "*.pt",
) -> FastAPI:
    """Build the app.

    Parameters
    ----------
    agents_dir : Path
        Folder of the trained agents (``.pt`` files) to offer.
    games_dir : Path
        Folder where each hand is saved as JSON, from its first move.
    default_agent : str, optional
        Name (file stem) of the trained agent to start on. The page falls back
        to the others when it isn't there or can't play at the table.
    other_agents_dir : Path, optional
        Folder of more trained agents, which the page only lists when asked to
        show them all. It needn't exist.
    other_agent_pattern : str
        Glob for the trained agents in ``other_agents_dir``.

    Returns
    -------
    FastAPI
        The app; serve it with uvicorn.
    """
    main_agents = find_saved_agents(agents_dir)
    other_agents = {} if other_agents_dir is None else find_saved_agents(other_agents_dir, other_agent_pattern)
    table = Table(other_agents | main_agents, games_dir)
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
            default_agent=default_agent if default_agent in table.saved_agents else None,
            rule_agents=RULE_AGENTS,
            trained_agents=[
                dict(
                    name=k,
                    agent=v.agent,
                    other=k not in main_agents and k != default_agent,  # only listed when the page shows them all
                    min_players=v.min_players,
                    max_players=v.max_players,
                    min_highest=v.min_highest,
                    max_highest=v.max_highest,
                )
                for k, v in table.saved_agents.items()
            ],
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

    @app.post("/api/correct")
    def correct(req: Correction):
        live = require_hand()
        try:
            hand = None if req.my_hand is None else [domino_index(live.highest, a, b) for a, b in req.my_hand]
            live.correct(hand, req.tiles_left)
        except ValueError as err:
            raise HTTPException(400, str(err))
        return changed()

    @app.post("/api/end")
    def end():
        table.live = None
        return view(table)

    return app
