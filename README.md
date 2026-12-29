# Dominoes ML Repository

This repository contains a package for running the game of dominoes with 
python code. It contains a gameplay engine that can manage a game, a library 
of agents that play the game with different strategies, and a league manager, 
which is used to manage a group of agents that play games with each other. 

I developed the repository to accomplish two main goals: 
1. Create a dominoes agent that plays the game better than me, and hopefully
   better than most humans!
2. Teach myself about deep reinforcement learning tools and standard coding
   practices. 

## Installation

Clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```
cd /path/to/cloned/repository
uv sync
```

This creates `.venv` with Python 3.12, the package (editable), and the `dev`
(tests, black) and `app` (advisor web app) dependency groups; skip a group with
e.g. `uv sync --no-group app`. Run anything inside it with `uv run`, e.g.
`uv run python -m experiments.train_value_agent --help` or `uv run pytest`, or
activate `.venv` first.

On Windows and Linux, PyTorch comes from the CUDA 13.2 build index (see
`[tool.uv.sources]` in `pyproject.toml`); it needs an NVIDIA driver recent
enough for CUDA 13.2 (`nvidia-smi` shows the highest CUDA version your driver
supports). To use another build, change the index URL there (e.g. `cu126`, or
`cpu`) and run `uv sync` again. macOS gets the regular PyPI build.

## Quick start

```python
import dominoes
from dominoes.agents import DoubleAgent, GreedyAgent, PersistentLineAgent

# a game between four agents (classes are instantiated for you)
game = dominoes.DominoGame(highest=9, agents=[GreedyAgent, DoubleAgent, PersistentLineAgent, GreedyAgent])
game.play_game()  # one hand per starting double, 9|9 down to 0|0
print(game.score)  # pips left at the end of each hand; low total wins
print(game.total_score, game.winner)

# a trained TD(lambda) agent (see "Trained agents" below)
agent = dominoes.load_agent("agents/search.pt")

# an ELO league
league = dominoes.League(highest=9, num_players=4)
league.add_agent(agent)
league.add_agent_type(PersistentLineAgent, 3, max_line_length=12)
league.add_agent_type(DoubleAgent, 4)
results = league.play_games(500)
print(league.elo)
```

## Advisor app (playing against people)

`dominoes.live.LiveHand` follows a real hand, entered one move at a time,
and has an agent rank your legal plays on your turn. `dominoes.app` puts a
web page in front of it:

```
uv run python -m dominoes.app
```

Then open http://127.0.0.1:8000. The players (in the order they play) are
remembered, so each hand goes:

1. Pick the double that starts the round and tap your tiles. The next hand
   moves on to the next double down.
2. Say who started. This is skipped when you hold the double: you're first, and
   the first suggestion is up.
3. Tap what each player did, one tap per tile and line. Faded tiles are ones
   that player can't have, because they passed when it would have fitted.
   **Enter** takes the main button (on your turn, the best play), **P** records
   a pass and **U** undoes.

Got something wrong? Undo goes back as far as you like, "Fix my tiles" corrects
your hand without losing the moves since, and tapping a player's tile count
corrects that. In "Players & settings" you can change the advisor, show dots
instead of numbers, and match the colour of each number to your own set.

Under your tiles, "a good run for your line" is one strong way to lay them end
to end (`dominoes.lines.best_line`), starting with the suggested play when that
goes on your own line. The advisor doesn't plan with it, so it may play
otherwise.

Each hand is saved as JSON in `live_games/` from its first move. Pass
`--host 0.0.0.0` to reach the app from other devices on your network.

The advisor starts on `search`, the best or tied for best at every table in the
December 2026 leagues (`--default-agent` changes it). The list has the trained
agents in [agents/](agents/README.md) and the rule-based ones. If you have
trained others, "Show all trained agents" adds the ones in
`experiments/savedNetworks`. It only lists agents that can play at the table you
set up: one trained at a mix of tables (e.g. 3–5 players with 9s and 12s) can
play at any of them, and rule-based agents work at any table. Line-building
agents re-plan from scratch every turn here, because the hand you actually
played may not be the one they suggested.

## Layout

| Path | What it is |
| --- | --- |
| `dominoes/tiles.py` | the domino set and basic helpers |
| `dominoes/state.py` | `GameState`: the public state of a hand and the rule for applying a play |
| `dominoes/game.py` | `DominoGame`: runs hands between agents and records them |
| `dominoes/lines.py` | the lines a player can build from their hand: the best one, and features summarising them all |
| `dominoes/agents/` | the base agent, hand-crafted agents, TD(lambda) value agents and their networks |
| `dominoes/league.py`, `dominoes/elo.py` | the ELO league |
| `agents/` | the trained agent to use, and how it was made (see [agents/README.md](agents/README.md)) |
| `experiments/` | scripts for the analyses in the docs (see [experiments/README.md](experiments/README.md)) |
| `tests/` | tests, including the fast line search and TD(lambda) update against slow reference versions |
| `benchmarks/` | speed comparisons of the hot paths with their earlier versions, on CPU and GPU |
| `archive/` | the pointer-network work, which now lives in its own repository |

## Trained agents

The best agent so far is in the repository: [agents/search.pt](agents/README.md)
plays double-nine and double-twelve. Other trained weights are not in git. They
live in `experiments/savedNetworks`, are written by
`experiments/train_value_agent.py`, and load with `dominoes.load_agent`. To
train a line value agent:

```
python -m experiments.train_value_agent --agent lineValueAgent --opponents doubleAgent --games 3000
```

One agent can learn several table sizes and domino sets, by drawing them at
random for each game (`--search-width` keeps the big double-twelve hands fast):

```
python -m experiments.train_value_agent --agent attSearchValueAgent --highest 9 12 --num-players 3 4 5 --search-width 100 --games 10000
```

Training runs on the GPU when there is one; playing (leagues, the advisor)
runs on the CPU, which is faster for choosing one play at a time (see
`experiments/common.py` and `benchmarks/`).

Line value agents trained with an earlier line feature version can't be loaded
(see `LineValueAgent.line_feature_version`; version 3, from December 2026,
enumerates the lines afresh for every state and forces doubles), so they need
retraining. Weights saved by the pre-2026 code (`.npy`) can no longer be loaded.

## Tests

```
python -m pytest
```

The fast paths (line search, line features, batched option scoring and the
TD(lambda) update) are checked against the slow versions they replaced, which
are kept in `benchmarks/reference.py`. The only
trained weights the tests need are `agents/search.pt`.

## Documentation
Until I learn how to build a project page, the presentation and documentation
of this repository is going to live on markdown files in the [docs](docs) 
folder. These files explain how to use this repository and present analyses of
the agents I have developed. This is a list of them with links to the file.

1. Groundwork for Dominoes in Python
    - [Rules of the game](docs/dominoeRules.md)
    - [Gameplay object](docs/gameplay.md)
    - Dominoe Agents (Code structure and hand-crafted policies)
        - [Anatomy of a dominoe agent](docs/agents.md)
        - [Basic policies](docs/basicPolicies.md)
    - [Multiplayer ELO System](docs/multiplayerElo.md)
    - [Tutorials and basic usage](docs/tutorials.md)
    - [Basic analysis (does table position matter?)](docs/basicAnalysis.md)
2. Reinforcement Learning Agents
   - [The TD-Lambda Algorithm](docs/TDLambdaAgents.md)

The pointer-network documentation moved to [archive/pointer/docs](archive/pointer/docs)
along with its code; that project now lives in its own repository.

## Contributing
Feel free to contribute to this project by opening issues or submitting pull 
requests. I'm doing this to learn about RL and ML so suggestions, 
improvements, and collaborations are more than welcome!

## License
This project is licensed under the MIT License.
