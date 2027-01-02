# Documentation: Creating a new policy

The central focus of this repository is developing strategies (i.e. a policy)
and analyzing how well they perform. This section of the documentation shows
the basic steps to develop an agent strategy by explaining the strategies used
by the hand-crafted agents in this repository. In another documentation file, 
I will explain and explore how to craft deep RL agents. 

For an analysis of how well these hand-crafted agents perform, see the 
[documentation](multiplayerElo.md) discussing multi-player ELO. 

Note: in my standard import of the agents package: 
```
from dominoes import agents as da
```
it is assumed that all agents are imported in the 
[`__init__.py`](../dominoes/agents/__init__.py) file. If you want this to 
work, make sure you add any agents you code to those imports (and to the 
`AGENTS` dictionary there, which is used to look up agents by name, e.g. when
loading a saved agent).

## Coding a policy
Coding a new policy requires overwriting the default dominoes agent functions.
For simple agents (examples below), this only requires overwriting the methods
documented under "Choosing an option to play" in the [agents](agents.md) 
documentation. For more advanced agents (such as the TD-lambda agents), some
methods related to processing the game state will need to be overwritten too. 

In general, the only methods that need overwriting are the `option_value` 
method, which assigns a value to each legal play, and the `make_choice` method,
which chooses a dominoe based on the option values of each legal play.
However, `select_play` sometimes needs overwriting, in particular for the 
TD-lambda agents, which cannot measure option value in parallel as is done
by the basic hand-crafted agents. 

## Basic policies employed by hand-crafted agents
This repository contains several hand-crafted agents that play the game with 
simple policies. This section of the documentation explains these policies and
in doing so, demonstrates how to develop a policy. 

### Dominoe Agent
The default dominoe agent (e.g. the top-level `DominoAgent` class found in the 
[`base.py`](../dominoes/agents/base.py) file) uses the 
simplest strategy: it plays a random option out of all legal plays. To 
accomplish this, it assigns an option value of 1 to each legal move, then 
chooses an option with Thompson sampling. (Since all options have the same
value, this means choosing randomly with a uniform distribution).

### Greedy Agent 
Greedy agents set the option value of each legal option to the total number of
points on each legal dominoe. For example, the dominoe (3|4) will be assigned 
a value of 7. To accomplish this: it overwrites the `option_value` function as 
follows: 
```
def option_value(self, locations, dominoes):
    return self.domino_value[dominoes]
```
Then, the greedy agent simply plays whichever option has the highest value by 
overwriting the `make_choice` function: 
```
def make_choice(self, option_value):
    return int(np.argmax(option_value))
```
Both agents are in the [`rules.py`](../dominoes/agents/rules.py) file, along
with the other hand-crafted agents below.

### Stupid Agent
Stupid agents work just like the greedy agent, except they play the dominoe 
with the least value by using `np.argmin` rather than `np.argmax`. 

### Double Agent
Double agents assign an infinite value to any double option (because it 
allows the agent to play again). Then, to any other option that isn't a 
double, the value is set to the number of points on the option, just like
for greedy agents. 

## Advanced Strategy: Best-line Agent
This repository also contains a slightly more advanced agent that chooses
plays in a way that maximizes it's ability to play all of it's dominoes during
a hand based on the way they connect to each other - i.e. where each dominoe
represents the edge of a graph. It requires additional functions beyond those
that are used in the default dominoe agent. 

### Best-line Agent strategy
Identifying a set of dominoes that form a sequence of legal plays, starting at
whatever number is available to play on an agent's own line, is fundamental to 
success in dominoes. This is a challenging computation, related to the 
traveling salesman problem. The best-line agent solves this with an 
abbreviated brute-force search, in which it stops sampling unique sequences 
after they reach a certain length, and in which it efficiently updates a 
precomputed list of all possible sequences rather than recomputing it every 
time. 

Once all sequences are computed, it picks the "best one" based on several 
meta-parameters. To do this, it measures the total discounted value of each
sequence based on how many turns it will take to play each dominoe in the 
sequence, then subtracts the discounted value of each dominoe in the agent's
hand that isn't in that sequence. 

Finally, the agent assigns the full sequence value to the first dominoe of the
"best" sequence, assigns an infinite value to any double, and assigns the 
standard dominoe value to all other dominoes (e.g. the total number of points 
on the dominoe). Then, it chooses the play with the highest value. This means 
that the best line agent will always play a double, then will usually play 
dominoes according to the best sequence on its own line, and only plays a 
different dominoe if that dominoe has a higher value than all dominoes in it's
best line. 

This strategy is good (it's the best out of all the hand-crafted agents, see
the [section](multiplayerElo.md) on ELO), but is missing several key ideas for
strong dominoes play. For example, the best sequence isn't necessarily the one 
with the highest overall value, it's more important to get rid of as many 
points as possible before the current hand is over. Suppose the best line 
agent had the dominoes (0|1)-(1|2)-(2|0)-(0|9)-(9|9) left in it's hand. 
Playing these in order would get all of it's dominoes out (assuming it has a 
0 available on it's line). However, if a different agent is likely to go out
in two turns, it should probably skip to (0|9)-(9|9) to get those points out
before the turn is over. This is something I hope to analyze in deep RL 
agents. However, letting the line discount factor be dependent on the expected
number of turns remaining might be a way to dramatically improve the agents 
performance (I might get to coding this later). 

### Meta-Parameters:
- in_line_discount: temporal discounting for dominoes in each line
- off_line_discount: temporal discounting for dominoes not in each line
- max_line_length: this is the maximum number of dominoes to sequence together
  into a possible line (default 12; `None` for no limit). The search for the
  best line is exact and fast up to it, but without a limit it can still get
  slow for very big hands (e.g. 20+ dominoes in a double-12 set).

### Measuring Line Value
The best line agent adds an intermediary step to computing option value for 
it's policy: the line value (`line_value` scores one line; `best_line` returns
the best line and its value). Line value is composed of two components: the
in-line value and the off-line value. 
- in-line value: the total number of discounted points in a sequence of dominoes
  where the discount factor is applied once for every turn required to get to
  that dominoe in the sequence (e.g. first dominoe in a sequence has value =
  1\*domino_value, second dominoe has value = in_line_discount\*domino_value,
  etc, skipping turns if they use a double).
- off-line value: thte total number of discounted points of dominoes not in a
  particular sequence (where the off_line_discount is applied as many times as
  there are turns in each sequence). 

### Finding the Best Line
The best line agent searches for its best line afresh every turn with
`best_line` in [lines.py](../dominoes/lines.py). It never lists the lines.
It is a depth-first search compiled with numba that remembers only the best
line found so far, and it skips any branch whose most optimistic score can't
beat it (branch and bound), so the answer is the same as scoring every line.
Two things keep it fast:
- forced doubles: a line that reaches a value whose double is still in hand
  plays the double next. A double costs no turn, so skipping it can never give
  a higher score.
- the bound: the score a branch could still reach is at most the discounted
  pips already in it, plus the biggest remaining pips with the smallest
  discounts they could get, for as many dominoes as `max_line_length` allows.

`construct_lines` (which lists every line) is still in lines.py for tests and
benchmarks.

## Advanced Strategy: Persistent-line Agent
The persistent line agent is a slight variation of the best line agent. 
Instead of choosing the best line on every turn, it chooses a best line once
(at the beginning), and only searches again if the line is disrupted. With
the fast search this barely saves time any more, but it results in a small
variation in policy. For a comparison of their policy performance, see the 
[experiment](multiplayerElo.md) where their ELOs are compared in a special 
league. 