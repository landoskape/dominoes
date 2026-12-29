# Trained agents

The trained agents worth keeping. The advisor app offers the ones in this
folder; everything else that gets trained stays in `experiments/savedNetworks`,
which git ignores.

```python
import dominoes

agent = dominoes.load_agent("agents/search.pt")
```

## search.pt

The agent to use at every table: double-nine or double-twelve, 3 to 5 players.
It is an `attSearchValueAgent` ("round 2 Search"), which looks ahead at the
fewest pips it could have left after each of its next 14 turns, and attends over
the players. It can sit at any table of 2 to 8 players with any set up to
double-twelve, but it only trained on 9s and 12s with 3 to 5 players.

**Training** (December 2026), with the set and number of players drawn at random
for each game:

1. Round 1: 10,000 games against `doubleAgent`, alongside two other types of
   agent (`attCnnLineValueAgent` and `lineValueAgent`) trained the same way.
2. Round 2: 5,000 more games against all three round 1 agents and `doubleAgent`.

After each round, the weights were averaged over checkpoints from the last part
of the training. `experiments/train_value_agent.py` does the training, but not
the averaging.

**Results** in the final leagues, 4,000 games per table against 12 or more other
agents. Elo only compares agents within one table.

| Set | Players | Elo | Best other agent | `bestLineAgent` | Pips left per hand |
| --- | --- | --- | --- | --- | --- |
| Double-9 | 3 | 1808 ± 14 | 1838 (round 1 Search) | 1372 | 6.2 |
| Double-9 | 4 | 1722 ± 13 | 1737 (9s only, three-stage) | 1429 | 7.8 |
| Double-9 | 5 | 1676 ± 9 | 1688 (9s only, three-stage) | 1494 | 9.1 |
| Double-12 | 3 | 1883 ± 16 | 1867 (round 2 LineValue) | 1525 | 5.7 |
| Double-12 | 4 | 1875 ± 11 | 1869 (round 1 Search) | 1476 | 7.8 |
| Double-12 | 5 | 1832 ± 11 | 1832 (round 1 Search) | 1491 | 9.6 |

It is first or level with the best at every table, given the uncertainty. It
hasn't been measured against people.
