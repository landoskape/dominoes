# Dominoes ML Experiments

Scripts for the analyses in the [docs](../docs). Run them from the repository
folder after installing the package (see the top-level [README](../README.md)):

```
python experiments/<script>.py --help
```

Outputs go to `experiments/savedNetworks` (trained agents, `.pt`),
`experiments/savedResults` (numbers, `.npz`) and `docs/media` (figures). Pass
`--nosave` to skip saving and `--noshow` to skip opening the figure. All
scripts take `--seed` for reproducible runs and `--device`. Training defaults
to CUDA when available and leagues to the CPU (`TRAIN_DEVICE` and `PLAY_DEVICE`
in [common.py](common.py)): agents choose a play by scoring a few options at
once, which the GPU does more slowly than the CPU.

Line value agents need training with the current code before the league and
table-position scripts can use them (see the top-level README).

## [run_league.py](run_league.py) — ELO ratings
Plays many random tables in a league and estimates an ELO rating for each
group of agents. One script with four configs, replacing the old
`basicAgentELOs`, `bestLineAgentELOs`, `lineValueELOs`, `valueAgentELOs` and
`evaluateReplay` scripts:

- `basic`: the hand-crafted agents.
- `best_line`: best-line and persistent-line agents with max line lengths 6–12.
- `line_value`: a trained line-value agent (`--weights`) against the hand-crafted agents.
- `value`: any number of trained agents (`--weights a b c`) against the hand-crafted agents,
  e.g. the same agent trained with and without replay.

```
python experiments/run_league.py line_value --num-games 4000
python experiments/run_league.py value --weights trainValueAgent_lineValueAgent_against_doubleAgent trainValueAgent_lineValueAgent_withReplay_against_doubleAgent
```

## [train_value_agent.py](train_value_agent.py) — train a TD(lambda) agent
Trains a value agent (`--agent`) at a table with copies of an opponent and
saves it. Replaces `trainValueAgent`, `multiStageTraining` and `compareLambda`:

- several `--opponents` train in stages, one after the other;
- several `--lam` values train one fresh agent per value (add `--test-games` to
  compare them with learning off afterwards);
- `--no-replay` turns off the replay buffer.

```
python experiments/train_value_agent.py --agent lineValueAgent --opponents doubleAgent --games 3000
python experiments/train_value_agent.py --agent basicValueAgent --opponents dominoAgent persistentLineAgent --games 1000
python experiments/train_value_agent.py --agent basicValueAgent --lam 0.2 0.5 0.8 --games 2000 --test-games 500
```

## [table_position.py](table_position.py) — does table position matter?
Seats one strong agent with three random agents and measures the random
agents' score by how far they sit after it (see [basic analysis](../docs/basicAnalysis.md)).
