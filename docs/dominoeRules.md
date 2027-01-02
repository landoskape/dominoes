# Documentation: Rules of Dominoes

This file describes the variant of dominoes implemented by this repository. The
rules are defined by [`game.py`](../dominoes/game.py),
[`state.py`](../dominoes/state.py) and the `play_options` method of the agents
in [`base.py`](../dominoes/agents/base.py).

## Setup
- The game uses a double-`highest` set (usually 9s or 12s), with one dominoe
  for every pair of values from 0 to `highest`.
- A game is a series of hands. Each hand starts with a double, counting down
  from the highest: the first hand starts with `highest|highest`, the next
  with `highest-1|highest-1`, and so on (wrapping back to the top after 0|0).
  By default a game is `highest+1` hands, one for each double.
- Every dominoe is dealt at the start of each hand (there is no boneyard). The
  set is split as evenly as possible; if it doesn't divide evenly, some seats
  get one extra dominoe. When seats are shuffled each hand, the extras land on
  random players; when seats are fixed, the extras rotate around the table
  from hand to hand.
- The player holding the starting double places it in the middle, and then
  takes the first turn. Play continues around the table in seat order.

## Lines
- Every player has their own line, and there is one extra "dummy" line. All
  of them start open on the value of the starting double.
- A dominoe can be played on a line if one of its halves matches the value open
  at the end of that line; the other half becomes the new open value.
- On your turn, you can play on your own line, on any other player's line if
  they have a "penny up", or on the dummy line once it is open.
- Penny up: if you pass, a penny goes up on your line and everyone can play on
  it. It comes down when you play a non-double on your own line (playing a
  double on your own line, or playing on someone else's line, doesn't take it
  down).
- The dummy line opens once every player's line has had at least one dominoe
  played on it (by anyone).

## Turns
- Each turn, a player plays one dominoe or passes. Passing is only for when
  there is no legal play: the agents in this repository always play if they
  can (the game itself doesn't check this, or whether a line was open to the
  player).
- Playing a double gives you another turn. Any other play, or a pass, moves
  the turn to the next player.

## End of a hand and scoring
- A hand ends as soon as any player plays their last dominoe ("goes out").
- It also ends if the game is blocked: once every player's most recent turn
  was a pass, and that has stayed true for more than a full round of turns.
- Each player scores the total number of pips left in their hand (so going
  out scores 0). Scores are added up over the hands of the game, and the
  lowest total wins (on a tie, the player listed first in the game's agent
  list is named the winner).
