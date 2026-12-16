# Documentation: Tutorials and Basic Usage
This section of the documentation provides examples of standard usage for this
repository. It is useful for anyone looking for instructions for how to run
dominoes games, create or load agents, analyze ELO scores, and print 
results and updates about gameplay and agent policy. 

For more examples on how to perform experiments and analyses, see the
[experiments](../experiments) folder, which contains python scripts with fully
fledged programs. The readme file in the experiments folder contains a table 
of contents explaining what each experiment does. 


## Standard Imports
The code depends on several modules written in this repository. To try all the
code examples below, first run the following import statements: 
```
from dominoes import DominoGame, League, load_agent
from dominoes import agents as da
```

## Creating a league, running a game, updating ELO scores
Start by creating a league. Specify which set of dominoes to use (e.g. the
highest dominoe and the number of players per game). 
```
# Start by creating a league
highest = 9 # Choose what the highest dominoe value is (usually 9 or 12)
num_players = 4 # Choose how many players per game
league = League(highest, num_players, shuffle_agents=True)
```

Add agents by class type (see the `League` class in
[league.py](../dominoes/league.py) for a full explanation of how to add agents
to a league):
```
league.add_agent_type(da.BestLineAgent)
league.add_agent_type(da.DoubleAgent)
league.add_agent_type(da.GreedyAgent)
league.add_agent_type(da.DominoAgent)
league.add_agent_type(da.StupidAgent)
```

Create a gameplay object from the league to specify which players will play
against each other and to operate the gameplay. Play the game and print the 
results.
```
game, league_index = league.create_game()
game.play_game()
print(game.total_score)
```

Finally, return the results to the league to update ELO scores. Note: 
thank you to [Tom Kerrigan](http://www.tckerrigan.com/Misc/Multiplayer_Elo/) 
for an efficient method for multiplayer ELO. 
```
league.update_elo(league_index, game.total_score)
print(league.elo)
```
To play many games in a row (creating a game, playing it and updating ELO each
time), use `results = league.play_games(num_games)`.

## Adding a trained agent to the league
If you have trained an agent and saved the agent (with `agent.save`), then you
can load it and add the agent to a league. Loaded agents have learning turned
off, which is what you want for testing. Weights saved by older versions of
this code (`.npy` files) need to be converted first with
[`convert_legacy_weights.py`](../scripts/convert_legacy_weights.py).
```
parameter_file = r'/path/to/parameterFile.pt'
line_value_agent = load_agent(parameter_file, device=league.device)
league.add_agent(line_value_agent)
```

## Running a game and showing the results: 
Start by creating a game object with a list of agents (here, every seat uses
the default agent type). Then, play game with a specified number of rounds.
Usually, the number of rounds is equal to the highest dominoe plus 1 (e.g. for
9s, play from 0-9). But for training or statistics purposes, it is useful to
set rounds to a high number.
```
highest = 9
num_players = 4
game = DominoGame(highest, [da.DominoAgent] * num_players) 
game.play_game(rounds=3) # Play the game 
```

Show the scores for each round, the final score, and the winner: 
```
print(game.score)
print(game.total_score)
print(game.winner)

# output: 
[[14 35  0 19]
 [ 8 17  0  7]
 [ 0  9  7  1]]
[22 61  7 27]
2
```

Then, you can display a record of the events in the gameplay with the
following lines. Each hand is stored as a `HandRecord` in `game.hands`, with
the dominoes played on each player's line and on the dummy line (by seat, see
`record.seat_order` to match seats to agents), and the direction they were
played in: 
```
def line_to_string(sequence, direction):
    return [f" {a}|{b} " if d == 0 else f" {b}|{a} " for (a, b), d in zip(game.dominoes[sequence], direction)]

record = game.hands[-1]
for seat, (sequence, direction) in enumerate(zip(record.line_sequence, record.line_direction)):
    print(f"player {seat}: ", line_to_string(sequence, direction))
print("dummy: ", line_to_string(record.dummy_sequence, record.dummy_direction))

output:
player 0:  [' 4|8 ', ' 8|2 ', ' 2|9 ', ' 9|9 ', ' 9|5 ', ' 5|5 ', ' 5|0 ', ' 0|4 ', ' 4|1 ', ' 1|2 ', ' 2|0 ', ' 0|1 ']
player 1:  [' 4|7 ', ' 7|7 ', ' 7|5 ', ' 5|6 ', ' 6|1 ', ' 1|9 ', ' 9|8 ', ' 8|8 ', ' 8|1 ', ' 1|3 ', ' 3|4 ']
player 2:  [' 4|6 ', ' 6|3 ', ' 3|5 ', ' 5|1 ']
player 3:  [' 4|9 ', ' 9|6 ', ' 6|6 ', ' 6|8 ', ' 8|5 ', ' 5|2 ', ' 2|6 ', ' 6|7 ', ' 7|0 ', ' 0|0 ', ' 0|6 ']
dummy:  [' 4|2 ', ' 2|3 ', ' 3|8 ', ' 8|0 ', ' 0|9 ', ' 9|3 ', ' 3|7 ', ' 7|9 ']
```

For a more verbose output, the record also stores who played each dominoe and
on which play of the hand (`record.line_player`, `record.line_play_number`,
`record.dummy_player` and `record.dummy_play_number`), and every turn in order,
including passes, in `record.moves`. This is a lot of text to look at, but
contains all the information needed to understand what happened each game. 
