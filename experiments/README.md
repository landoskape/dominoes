# Dominoes ML Experiments

Scripts for the analyses in the [docs](../docs). Run them from the repository
folder after installing the package (see the top-level [README](../README.md)):

```
python -m experiments.<script> --help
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
python -m experiments.run_league line_value --num-games 4000
python -m experiments.run_league value --weights trainValueAgent_lineValueAgent_d9_p4_against_doubleAgent_run1 trainValueAgent_lineValueAgent_d9_p4_withReplay_against_doubleAgent_run1
```

## [train_value_agent.py](train_value_agent.py) — train a TD(lambda) agent
Trains a value agent (`--agent`) at a table with copies of an opponent
(default `doubleAgent`) and saves it. The file name is built from the settings
plus a run number, e.g. `trainValueAgent_lineValueAgent_d12_p4_lineAll_withReplay_against_doubleAgent_run1`;
training again with the same settings saves `_run2`, and so on. `--max-line-length`
sets the longest line a line agent summarises (default: no limit), named in the
file as `lineAll` or `line<n>`. `run_league.py`
and `table_position.py` pick the latest run of the matching `lineValueAgent` by
default from their own `--highest` and `--num-players`.

`--continue-run N` keeps training run N for `--games` more games against the
last opponent, saving over it and appending to its scores. It stops if the run
doesn't exist or if any training setting (opponents, set, players, replay,
lambda, rounds, seating) differs from the run's. Replaces `trainValueAgent`, `multiStageTraining` and `compareLambda`:

- several `--opponents` train in stages, one after the other;
- opponents joined by `+` are mixed: every other seat draws one of them for each
  game. They can be saved agents, which don't learn (give the run a `--name`);
- several `--num-players` or `--highest` values draw the table size and domino
  set of each game, and the agent can play at all of them afterwards. With one
  value it can only play at that table (the attention agents, `att...`, always
  take 2 to 8 players);
- several `--lam` values train one fresh agent per value (add `--test-games` to
  compare them with learning off afterwards);
- `--no-replay` turns off the replay buffer.

```
python -m experiments.train_value_agent --agent lineValueAgent --games 3000
python -m experiments.train_value_agent --agent lineValueAgent --highest 12 --games 3000
python -m experiments.train_value_agent --agent lineValueAgent --highest 12 --games 3000 --continue-run 1
python -m experiments.train_value_agent --agent basicValueAgent --opponents dominoAgent persistentLineAgent --games 1000
python -m experiments.train_value_agent --agent basicValueAgent --lam 0.2 0.5 0.8 --games 2000 --test-games 500
```

`--search-width` caps the search through the lines of a hand, which hands of
more than about 20 dominoes need; keeping 100 partial lines per open value is
exact for almost every smaller hand. `--search-turns` sets how many turns the
agents that search for the fewest pips left (`attSearchValueAgent` and the ones
built on it) look ahead, 14 by default.

A smaller set is played as the largest one with its higher dominoes already
gone, so one network covers both. To train a first round of agents at every
table, and then a second round against them:

```
python -m experiments.train_value_agent --agent attSearchValueAgent --highest 9 12 --num-players 3 4 5 --search-width 100 --games 10000
python -m experiments.train_value_agent --agent attSearchValueAgent --highest 9 12 --num-players 3 4 5 --start-from <round 1 agent> \
    --opponents <round 1 agent>+<another>+doubleAgent --name trainValueAgent_round2_attSearchValueAgent --games 5000
python -m experiments.train_value_agent --agent attSearchValueAgent --highest 12 --num-players 3 --search-turns 31 --search-width 100
```

`attOpenHandsValueAgent` cheats: it sees every player's hand. It's there to
measure how much knowing the other hands is worth, so the app doesn't offer it.

## [tile_positions.py](tile_positions.py) and [pretrain_tiles.py](pretrain_tiles.py) — learn lines first, then winning
`attTileValueAgent` learns in three stages. For every domino and every number
of turns at once, its network predicts whether the domino will still be there:

1. after the best line it could build with its own hand (labelled by a search);
2. after what really happens, in recorded hands of strong agents;
3. then it learns to win like any other value agent, and with `--rehearse` keeps
   practising the predictions, so they don't fade.

`tile_positions.py` records labelled positions (to `experiments/savedPositions`,
which git ignores: they're large and can be recorded again) and
`pretrain_tiles.py` does stages 1 and 2:

```
python -m experiments.tile_positions quick --players doubleAgent greedyAgent bestLineAgent persistentLineAgent dominoAgent --hands 60000 --seed 1
python -m experiments.tile_positions quick_test --players doubleAgent greedyAgent bestLineAgent persistentLineAgent dominoAgent --hands 3000 --seed 1000
python -m experiments.pretrain_tiles tiles_ideal --positions quick --test quick_test --real 0
python -m experiments.tile_positions strong --players <strong agent>.pt doubleAgent --weights 3 1 --seen-by <strong agent>.pt --hands 60000 --seed 2
python -m experiments.tile_positions strong_test --players <strong agent>.pt doubleAgent --weights 3 1 --seen-by <strong agent>.pt --hands 3000 --seed 1001
python -m experiments.pretrain_tiles tiles_real --positions strong --test strong_test --start-from tiles_ideal
python -m experiments.train_value_agent --agent attTileValueAgent --num-players 3 4 5 --start-from tiles_real --rehearse strong
```

## [table_position.py](table_position.py) — does table position matter?
Seats one strong agent with three random agents and measures the random
agents' score by how far they sit after it (see [basic analysis](../docs/basicAnalysis.md)).
