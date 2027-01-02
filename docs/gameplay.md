# Documentation: Gameplay

This file explains how to manage the gameplay of dominoes. Essentially, it
describes the `DominoGame` class, found in 
[`game`](../dominoes/game.py), which is the primary and exclusive 
(atm) method for running a game of domiones. The public state of a hand lives
in a `GameState` dataclass, found in [`state`](../dominoes/state.py).

## Initialization
The dominoes gameplay object is initialized with the meta-parameters for a 
game and the agents in the game. The meta-parameters include which dominoes 
set is to be used (i.e. the highest dominoe value, usually 9s or 12s) and 
whether or not to shuffle the order of agents each hand within a game. (Score
depends on order, so unbiased estimates of agent score require shuffling - 
see [Does Table Position Matter?](basicAnalysis.md)). 

Agents are assigned to a gameplay object with a list, `agents=<list>`, with one
entry per seat; the number of players is the length of the list. The elements
of the list can either contain instantiated agents or the type of an agent to
use (types are instantiated by the game). Instantiated agents must have been
built for the same number of players and dominoe set as the game, or an
exception will be raised.

Usage for a game with one GreedyAgent and three DominoAgents:
```
from dominoes import DominoGame
from dominoes import agents as da

highest = 9
agents = [da.GreedyAgent, da.DominoAgent, da.DominoAgent, da.DominoAgent]
game = DominoGame(highest, agents, shuffle_agents=True, device="cpu")
```
An optional `rng=<numpy Generator>` makes the deals and seating reproducible.

## Top-level methods and attributes
1. `get_agent`: this is a convenience function for returning a particular agent
   based on their index at initialization (e.g. the GreedyAgent above is idx=0
   and the DominoAgents have indices 1,2,3). This is critical to use when
   `shuffle_agents=True`, because the gameplay object will shuffle the order of
   the agents in the `agents` list and keep track of the original agent index
   (in `seat_order`).
2. `dominoes_per_seat`: at the beginning of each hand, dominoes are
   assigned to each player evenly and randomly. However, if the number of
   dominoes is not divisible by the number of players, then the remainder is
   handed out to as many players as needed such that no player has 2 more
   dominoes than any other player. This attribute holds how many dominoes to
   assign to each seat (when seats are fixed, it is rotated each hand so the
   extra dominoes move around the table).
3. `_deal`: this method creates a list of arrays of indices corresponding
   to the dominoes assigned to each player for a particular hand. 


## Methods to operate a game
1. `play_game`: play game is the primary method of the gameplay object. It
   loops around hands until a game is finished. The optional input `rounds`
   determines how many hands to play within a game (the default is the highest
   dominoe+1). This method resets and keeps track of scores throughout the
   game: it returns the score of each hand (also stored in `game.score`), and
   stores the totals in `game.total_score` and the original index of the
   winner in `game.winner`.
2. `play_hand`: play hand is used to operate a single hand. It initializes the
   hand (shuffles agents if requested, deals and serves the dominoes, creates
   the starting `GameState`, and informs the agents that a new hand has
   started), requests turns until the hand is no longer active, then informs
   the agents to perform final score updates (only relevant for TD-lambda
   agents). Optionally, a known `deal` can be passed in to replay a hand.
3. `_do_turn`: this method is the belly of the gameplay, it manages every
   process that needs to happen throughout each turn of a hand. In order:
   - It stores a copy of the current player (i.e. the index of the
     agent who's turn it is). This is necessary because the "next player"
     attribute will be updated but the current player needs to be stored.
   - Presents game state to each agent, indicating who's turn it is and that
     this is a "pre-state" game state update. Agents decide whether to process
     the game state based on whether it's their turn and if it's a pre/post
     game state update.
   - Tells agents to perform prestate value estimates. Agents decide whether
     to do so based on whether it is their turn. This is where TD-lambda
     agents estimate the current value and populate their eligibility traces
     for the TD-lambda update rule.
   - Requests a play from whatever agent is up next. It creates an "engine"
     function that is passed to the agent, allowing it to simulate the next
     game state for each possible move (`engine(domino, location)` returns
     the `GameState` that play would lead to). Basic agents ignore the
     engine input; TD-lambda agents use it.
   - Updates the game state based on what the agent's next play was.
   - Documents the gameplay so the user can assess what happened after the
     hand is completed.
   - Inform agents if their hand was played on (important for agents that
     process line sequences because it tells them they need to update their
     list of possible sequences).
   - Tells agents to perform poststate value updates. Agents decide whether to
     do so based on whether it is their turn and if they are set to "learning"
     mode (only TD-lambda agents do this).
4. `GameState.apply`: takes in the next play by whichever agent's turn it was
   and returns an updated copy of the game state according to the rules of
   dominoes (see [state](../dominoes/state.py)). The same method is the
   simulator behind the engine handed to agents.
5. `_record`: given the most recent play, record stores the move in a
   `HandRecord`, used for keeping track of what happened throughout a game.
   There is one record per hand in `game.hands` (with the deal, every move,
   the dominoes on each line and the dummy, who played them and when, and the
   score). It also checks whether every player has passed for more than a full
   round, which ends the hand.

## Methods used to communicate with agents
The game talks to the agents through these agent methods (see
[agents](agents.md)):
1. `serve`: assigns a list of dominoes the agent gets at the start of the hand.
2. `init_hand`: tells them to do any necessary methods to start a new hand.
3. `game_state`: called through `_present_state` to inform the agent
   of the current game state (a `GameState`). Additionally, it tells the agent
   who the current player is and whether this is a pre-state game state or a
   post-state game state so the agents can decide whether they need to process
   the game state at this time.
4. `estimate_prestate_value`: tells agents to perform pre-state value updates.
5. `update_poststate_value`: tells agents to perform post-state value updates.
6. Final score updates: at the end of a hand, `update_poststate_value` is
   called again with the final score, but forces an update by setting
   `current_player=agent.seat`, which makes them do the update (TD-lambda
   agents should perform a final score update regardless of whether they
   played the final move!).

