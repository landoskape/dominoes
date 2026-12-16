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

Clone the repository, then create the conda environment (it installs this
package in editable mode as its last step). I recommend
[miniforge](https://github.com/conda-forge/miniforge), which uses `mamba`;
plain `conda` works the same way.

```
cd /path/to/cloned/repository
mamba env create -f environment.yml
mamba activate dominoes
```

The environment installs PyTorch with CUDA 12.1. If that doesn't match your
machine (`nvidia-smi` shows your CUDA version), remove the `pytorch` lines from
`environment.yml`, create the environment, install PyTorch as recommended on
the [PyTorch website](https://pytorch.org/get-started/locally/), and then run
`pip install -e .` from the repository folder. Without conda, a plain
`pip install -e ".[dev]"` also works.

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
agent = dominoes.load_agent("experiments/savedNetworks/trainValueAgent_lineValueAgent_withReplay_against_doubleAgent.pt")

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
pip install -e ".[app]"
python -m dominoes.app
```

Then open http://127.0.0.1:8000. Set up the table (players in seat order,
which one is you, who holds the starting double, the advisor), tap in your
hand, then record each play as it happens. Each hand is saved as JSON in
`live_games/`. Pass `--host 0.0.0.0` to reach it from other devices on your
network.

Trained agents only fit the table they were trained for (the saved ones are
4 players, double-9); rule-based agents work at any table. Line-building
agents re-plan from scratch every turn here, because the hand you actually
played may not be the one they suggested.

## Layout

| Path | What it is |
| --- | --- |
| `dominoes/tiles.py` | the domino set and basic helpers |
| `dominoes/state.py` | `GameState`: the public state of a hand and the rule for applying a play |
| `dominoes/game.py` | `DominoGame`: runs hands between agents and records them |
| `dominoes/lines.py` | enumerating and updating the lines a player can build from their hand |
| `dominoes/agents/` | the base agent, hand-crafted agents, TD(lambda) value agents and their networks |
| `dominoes/league.py`, `dominoes/elo.py` | the ELO league |
| `experiments/` | scripts for the analyses in the docs (see [experiments/README.md](experiments/README.md)) |
| `scripts/convert_legacy_weights.py` | converts weights saved by the pre-2026 code |
| `tests/` | tests, including exact comparisons with the pre-refactor code |
| `benchmarks/` | speed comparisons of the hot paths with their earlier versions, on CPU and GPU |
| `archive/` | the pointer-network work, which now lives in its own repository |

## Trained agents

Trained weights are not in git. They live in `experiments/savedNetworks`, are
written by `experiments/train_value_agent.py`, and load with
`dominoes.load_agent`. To train the line value agent used in the examples:

```
python experiments/train_value_agent.py --agent lineValueAgent --opponents doubleAgent --games 3000
```

Training runs on the GPU when there is one; playing (leagues, the advisor)
runs on the CPU, which is faster for choosing one play at a time (see
`experiments/common.py` and `benchmarks/`).

Line value agents trained before December 2026 can't be loaded: line feature
2 changed (see `LineValueAgent.line_feature_version`), so they need
retraining. Basic value agents saved by the old code (`.npy`) still convert with:

```
python scripts/convert_legacy_weights.py experiments/savedNetworks/trainValueAgent_basicValueAgent_*.npy
```

## Tests

```
python -m pytest
```

`tests/test_legacy_parity.py` replays games, network outputs and TD(lambda)
updates recorded from the pre-refactor code (`tests/legacy/make_fixtures.py`
explains how). The tests that need trained weights are skipped on machines
without them.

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
