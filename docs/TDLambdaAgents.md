# Documentation: Basic TD-Lambda Agent Training

The primary focus of this repository is to train deep RL models to excel at 
the game of dominoes. For now, the repository exclusively uses agents trained
with the TD-lambda algorithm. I have explored how various TD-lambda agents 
perform, including analyses related to differences in input structure, 
network architectures, and training programs. 

This documentation file starts by explaining the TD-lambda algorithm and how 
it is applied to dominoes, then shows how it is implemented by TD-lambda 
agents.

## The TD-Lambda Algorithm
The foundation of the TD-Lambda algorithm is 
[Temporal Difference Learning](https://en.wikipedia.org/wiki/Temporal_difference_learning).
In temporal-difference learning, a value function $V(S)$ is used to predict 
the value ($V$) of the current state ($S$). The value function is adjusted by
any rewards (or punishments) that are received ($r$), and the predicted
value of the next observed state, with some learning rate $\alpha$ and a 
discounting of future reward $\gamma$. 

$$\large V(S) &larr; V(S) + \alpha (r + \gamma V(S') - V(S))$$

The term in the parentheses is called the temporal difference error because it
reflects the error in predicting the next states reward from the previous 
state. It is denoted as $\delta$:

$$\large \delta = (r + \gamma V(S') - V(S))$$ 

Suppose the value function is defined as a neural network $f$ with parameters 
$\theta$: 

$$\large V(S) = f_V(S, \theta)$$ 

How does one implement an update of the value function? To do so, we need to
determine how the parameters of the network affect the estimate of the value.
For this, we need the gradient of the value network with respect to the 
parameters $\theta$:

$$\large \nabla_{\theta}f_V(S, \theta)$$

In an autocorrelated games like dominoes, it makes sense to keep track of how
the parameters have been influencing the estimate of the final score 
throughout each hand. This value is a temporally discounted accumulation of
gradients that is referred to as the eligibility trace, because it represents
the "eligibility" of each parameter to be updated by temporal difference 
errors. The eligibility trace is denoted $Z$ and is measured as follows:

$$\large Z_t = \sum_{k=1}^{t}\lambda^{t-k}\nabla_{\theta}f_V(S_k, \theta)$$

Fortunately, this equation is recursive, so it can be updated each time step 
without recomputing the gradients of all past time steps as follows:

$$\large Z_{t+1} = \lambda Z_t + \nabla_{\theta}f_V(S_t, \theta)$$

Here, $\lambda$ represents the temporal discounting of past eligibility, and
is the reason that TD-Lambda gets its name. Lambda scales between zero and
one, i.e. $0\le\lambda\le1$. Higher values of lambda lead to longer-lasting
memory of how past states lead to future rewards. 

Now, we can't just add the eligibility trace to the networks parameters, we 
have to make sure that we update the parameters such that the value function 
will become progressively more accurate over time. To do that, the eligibility
trace needs to be scaled by the temporal difference error ($\delta$), which 
makes sure that the sign of the update is right, and also ensures that the 
scale of the update is proportional to how much error there was in the 
estimate. And of course, everything is scaled by a learning rate $\alpha$. So,
here we have it, looking at the update to a specific parameter $\theta_i$, 
associated with its own component of the elgibility trace $Z_i$:

$$\large \theta_i &larr; \theta_i + \alpha \delta Z_i$$

## Application of TD-Lambda Learning to Dominoes
In a game of dominoes, the goal of the game is to end each hand with as few
points as possible. Therefore, an agent's value function is defined as its
estimate of its final score at the end of the game (the sum of the points in
its hand when a player goes out - see the [rules](dominoeRules.md)). Final 
score is denoted by $R_{final}$. 

Following the convention of the influential 
[TD-Gammon](https://en.wikipedia.org/wiki/TD-Gammon) model of TD-Lambda 
learning, the temporal difference is defined in two different ways depending 
on the game state. 
- If the hand is not over, then the temporal difference is 
  defined as the difference in the models prediction of the final score before
  and after a turn occurs. The model prediction before and after a turn occurs 
  are referred to, respectively, as the pre-state and the post-state model 
  prediction. For mathematical notation, I will refer to these as $f_V(S_t)$
  for pre-state and $f_V(S_{t+})$ for post-state.

$$\large \text{if hand is not over:} \hspace{30pt}
\delta_t = f_V(S_{t+}, \theta) - f_V(S_t, \theta)$$

- If the hand is over, then the temporal difference is defined as the
  difference between the true final score ($R_{final}$) and the model
  prediction from the previous game state.
  
$$\large \text{if hand is over:} \hspace{30pt}
\delta_t = R_{final} - f_V(S_t, \theta)$$

To choose a move, TD-lambda agents simply simulate the future game state for
each possible legal move and estimate the final score given that simulated 
future state, then pick whichever move leads to the lowest estimate of their
final score. 

## Features of TD-Lambda Agents
Here, I explain the code that implements TD-lambda in value agents as they 
learn to play dominoes. This section provides an overview with a few key 
details; for further information see the 
[code](../dominoes/agents/value.py) defining TD-lambda agents and the 
[network architectures](../dominoes/agents/networks.py) that are used as value 
functions.

### Overall Architecture
Following the style of the hand-crafted agents in this repository, there is a
parent class called `ValueAgent` that defines the core code of any agent 
learning with the TD-lambda algorithm. This parent class is not meant to be 
used on its own. Child classes defined within the same file
(`BasicValueAgent`, `LineValueAgent` and `LineValueAgentSmall`) inherit from 
`ValueAgent` and add their own rules for measuring value. I'll also mention 
that if you add a new agent, then you should make sure to add it to the 
standard imports and the `AGENTS` dictionary
[here](../dominoes/agents/__init__.py). 

### Creating a deep network to represent the value function
This repository contains several network architectures designed to represent 
the value function (all coded in pytorch). These architectures are located in
the [networks](../dominoes/agents/networks.py) file (`ValueNetwork`,
`LineRepresentationNetwork` and `LineRepresentationNetworkSmall`) and are
created by the `make_network()` method of each `ValueAgent`. The eligibility
traces (torch tensors with the same shapes as the network parameters) and the
TD updates live in a [`TDLambda`](../dominoes/agents/td.py) object, built the
first time the agent learns (`agent.td`).

### Preparing input to the value function
Since all network architectures are coded in pytorch, the first step of 
measuring the value of a game state is converting the game state into a torch
tensor. Like every [`DominoAgent`](../dominoes/agents/base.py), 
TD-lambda agents have a method called `process_game_state()` that is called by 
the `game_state()` method when the [`DominoGame`](../dominoes/game.py) 
object feeds the game state to each agent. For TD-lambda agents, this takes 
each component of the game state and converts it to a binarized numpy
representation (the `state_array()` method), then uses the additional method
`value_arrays()` to package the array(s) that represent the input to the 
value function (line value agents add a summary of the lines in their hand),
and `to_input()` moves them to the agent's device as tensors. 

### Measuring pre-state value estimates
Every turn, the `DominoGame` object tells each agent to estimate the 
pre-state value $f_V(S)$ with the method `estimate_prestate_value()`. 
Each agent decides whether or not to estimate the pre-state value based on an
agent method called `check_turn_update()`, which returns `True` or `False` 
depending on who's turn it is, and also if agents are in the "learning" state, 
which can be updated by `set_learning()`. 

Note: I've found that TD-lambda agents learn most effectively when they 
estimate and update their value function on every turn, regardless of whether
it is their turn. This might be overkill, but it works so that's how the code 
is setup right now. 

Estimating pre-state value is exclusively used to measure the eligibility 
trace of the value functions's parameters $Z$ with the gradient of the value
function $\nabla_{\theta}f_V(S, \theta)$. The agent estimates the final score
given the current game state, then takes the gradient of each output to update
the eligibility. Here is the core of `TDLambda` (`traces[k]` are the traces of
output `k`, one tensor per parameter):

```
output = self.network_call(inputs)
for k in range(active):
    grads = torch.autograd.grad(output[k], self.params, retain_graph=k < active - 1)
    torch._foreach_mul_(self.traces[k], self.lam)  # discount past eligibility traces by lambda
    torch._foreach_add_(self.traces[k], grads)  # add the new gradient
```

We loop through the outputs (by default, this is just a single value
representing the own agent's final score estimate, but the code is written so
that it can have more outputs, e.g. `output_dim=num_players-1` with
`predict_score=False` predicts the probability of beating each opponent).
`torch.autograd.grad` returns the gradient of one output without touching the
parameters' `.grad`, and the `_foreach` operations update every parameter's
trace in one fused call.

The network sees one state at a time, so on a GPU this step is mostly the cost
of launching many small kernels. On CUDA, `TDLambda` captures the pre-state
step and the post-state update below as two CUDA graphs the first time they
run, and replays them every turn (about 5x faster). The graphs read the inputs,
traces, weights, $\lambda$ and $\alpha$ from fixed tensors, so changes to the
weights made elsewhere (the replay buffer's optimizer step, loading weights)
are seen by the next replay. 

### Choosing a move
On its turn, a value agent's `select_play()` gets the legal plays from
`play_options()` and scores them all with `option_values()`. For each play,
this calls the engine handed over by the game, `engine(domino, location)`,
which returns the `GameState` right after that play without changing the real
game; the agent removes the dominoe from a copy of its hand (line value agents
also work out the open value of their own line after the play) and converts the simulated state into network input
arrays. The inputs for all plays are stacked and run through the value network
in one batch. The output is reduced to one number per play
(the first output for basic value agents, the mean of the outputs for line
value agents). `make_choice()` then picks the play with the lowest predicted
final score, or the highest predicted win probability when the agent was built
with `predict_score=False`. The look-ahead is a single play: the agent doesn't
simulate what its opponents will do next.

### Updating the value function 
After every turn, the game presents the post-state to each agent and calls
`update_poststate_value()`. If the hand isn't over, the temporal difference is
the network's estimate for the post-state minus the stored `prestate_output`;
at the end of the hand, it is the true outcome (the agent's own final score, or
whether it beat each opponent) minus `prestate_output`. Each parameter is then
updated by `alpha * trace * td`, using the eligibility trace for each output,
as in the equation above (one fused `_foreach_add_` per output). Optionally (on by default, toggled with
`set_replay()`), the agent also keeps a replay buffer: during the pre-state
estimate it saves the current input with probability `prob_save_for_replay`,
these states are labelled with the final outcome when the hand ends, and at the
start of each new hand (`init_hand()`) it takes a supervised step on a weighted
L1 loss over the whole buffer, with the weight of older states decaying by
`replay_lambda` each hand. 

### Saving a trained agent
TD-lambda agents come pre-equipped with methods for saving and loading their
parameters, including all value function parameters and any ancillary 
parameters required by each agent type. An agent is saved with
`agent.save(path, description)`, which writes a `.pt` file, and loaded with
`dominoes.load_agent(path)` (learning is off for loaded agents unless you pass
`learning=True`).










