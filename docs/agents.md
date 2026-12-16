# Documentation: Basic anatomy of an agent

This file explains how to manage agents and discusses the strategies of some
agents available in the agent library. This file focuses on managing agents, 
including how to create an agent, using an agent in a game, and how standard 
agents function. (Standard agents are the hand-crafted agents that don't
require trained RL networks). 

## Features of an Agent
Every dominoe agent is a subclass of the `DominoAgent` class found in the 
[`base.py`](../dominoes/agents/base.py) file. Dominoes agents 
contain all the methods and parameters required for playing legal moves with a
particular strategy in a dominoes game. 

### Initialization
Dominoes agents are initialized to play dominoes in matches with a 
pre-specified number of players and domiones set (i.e. the highest dominoe to 
play, usually 9s or 12s). The agent builds the list of dominoes in the set
from these. Some RL agents can only play the game size they were trained for,
due to constraints on the input array to their networks. At initialization, 
dominoes agents also preallocate several arrays that represent information 
about the game state. These are updated each time the agent needs to perform 
game-state related computations. 

Usage:
```
from dominoes import agents as da

num_players = 4
highest = 9
agent = da.DominoAgent(num_players, highest, device="cpu")
```

### Top-level methods
1. `parameters`: returns a dictionary of key parameters for the agent,
   primarily the number of players and the dominoes set (highest dominoe). If
   an agent has any special parameters (see below), these are added.
2. `special_parameters`: returns a dictionary of special parameters for the
   agent, coded in each subclass definition.
3. `setup`: subclass hook called at the end of `__init__`, where agents
   set their own attributes and meta-parameters.
4. `hand_pips`: each agent has an array of dominoes in their hand
   (`self.hand`), which is an index of the dominoes in the set (the values of
   each dominoe are in `self.hand_values`). This method returns the total
   number of points in the hand, i.e. the agent's score if the hand ended now.
5. `set_seat`: for each hand within a game, each agent has a seat
   (`self.seat`) indicating which "chair" the agent is sitting at a game
   table. Agents play in order (counter-clockwise in real life). The game
   object feeds each agent arrays indicating the game state starting at seat
   0, so this also creates an "`ego_shift`", which converts the game state to
   the agent's perspective.

### Processing the game state
1. `serve`: receives a list of indices corresponding to the dominoes in the
   agent's hand at the beginning of a round. The game object randomly assigns
   dominoes to each agent and then "serves" it to the agent.
2. `init_hand`: called whenever a new hand is initialized. This is unnecessary
   for some basic hand-crafted agents, but is overwritten and useful for more
   complex agents that have to perform strategy-specific functions at the
   beginning of each new hand.
3. `egocentric`: helper method for shifting the order of a game state array to
   to the agents egocentric perspective (with `ego_shift`).
4. `line_played_on`: like `init_hand`, this is usually not needed but is
   overwritten and called whenever an agents line is played on by a different
   agent.
5. `check_turn_update`: returns `True` or `False` depending on whether an agent
   should update its representation of the game state as a function of the
   who's turn it is and whether it is a pre- or post- state update (see
   below). The simple hand-crafted agents only need to update their game state
   representation for pre-state updates when it's their turn. Value agents
   update on every turn (to train their value networks on more game
   states), and also on the post-state update as a way to perform intermediary
   updates to their value function (with the TD-lambda algorithm, more below).
6. `game_state`: the agent receives a `GameState` describing the current
   game state from the game object. The agent loads these into its own
   representation of the game state (with appropriate shifts to egocentric
   perspective), and then performs additional processing using the
   `process_game_state` method.
7. `process_game_state`: this is not required for simple agents, but is
   overwritten and called for more complex agents that need to perform further
   processing on the game state.
8. `estimate_prestate_value`: specifically used for TD-lambda agents that
   perform various functions at the pre- and post- state stage to update their
   value function. This is present in the top-level agent class to simplify
   the `_do_turn` function in the gameplay code.
9. `update_poststate_value`: same as `estimate_prestate_value`, but calls
    post-state value updates for TD-lambda agents.

### Choosing an option to play
Choosing a play is divided into several modular methods that make it easy to 
explore different strategies for agents. The `play` method should not be 
changed for most agents, as it is contains the basic requirements for playing
a dominoe. However, each of the following methods are useful for exploring 
new strategies. 
1. `play`: this method is called by the game object to request a play. The
   agent selects a dominoe to play, removes it from its own hand, and then
   returns the dominoe index and location to the game object (or
   `(None, None)` to pass when it has no legal play).
2. `select_play`: selects which dominoe to play given the options that are
   available. Optionally accepts an "engine" function which is primarily used
   by the TD-lambda agents.
3. `play_options`: returns two paired arrays indicating all legal play options.
   Locations 0-n indicate plays that are on an agent's line, with this agent
   being location 0. The dummy line is represented as location -1.
4. `option_value`: returns the option value for each possible option. For
   simple agents, this is usually a straightforward function (for example),
   the default "`DominoAgent`" just assigns a value of `1` to each dominoe.
5. `make_choice`: chooses which dominoe to play given the option values.


    
