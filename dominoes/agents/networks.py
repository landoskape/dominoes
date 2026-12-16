"""Value networks for the TD(lambda) agents.

Layer names and order match the networks the 2023 agents were trained with,
so converted weights load directly (see ``scripts/convert_legacy_weights.py``).
"""

import torch
import torch.nn.functional as F
from torch import nn


def game_state_size(num_players: int, num_dominoes: int, highest: int) -> int:
    """Length of the flat game-state vector built by the value agents.

    Hand and played dominoes (one-hot each), the open value on each line and
    on the dummy (one-hot each), then hand sizes, penny-ups, passes and turn
    counters per player, and whether the dummy is open.
    """
    return 2 * num_dominoes + (highest + 1) * (num_players + 1) + 4 * num_players + 1


def _feedforward(input_dim: int, hidden: tuple[int, int, int], output_dim: int, weight_prms, bias_prms) -> tuple[nn.Sequential, list[nn.Linear]]:
    layers = [nn.Linear(input_dim, hidden[0]), nn.Linear(hidden[0], hidden[1]), nn.Linear(hidden[1], hidden[2]), nn.Linear(hidden[2], output_dim)]
    for layer in layers:
        nn.init.normal_(layer.weight, mean=weight_prms[0], std=weight_prms[1])
        nn.init.constant_(layer.bias, val=bias_prms)
    stack = nn.Sequential(
        layers[0],
        nn.ReLU(),
        nn.LayerNorm(hidden[0]),
        layers[1],
        nn.ReLU(),
        nn.LayerNorm(hidden[1]),
        layers[2],
        nn.ReLU(),
        nn.LayerNorm(hidden[2]),
        layers[3],
    )
    return stack, layers


class ValueNetwork(nn.Module):
    """MLP from the flat game-state vector to the predicted final score.

    Parameters
    ----------
    num_players, num_dominoes, highest : int
        Game size; sets the input dimension.
    output_dim : int
        Number of outputs (1 = this agent's own final score).
    weight_prms : (mean, std)
        Normal initialisation of weights.
    bias_prms : float
        Constant initialisation of biases.
    """

    def __init__(self, num_players: int, num_dominoes: int, highest: int, output_dim: int, weight_prms=(0.0, 0.1), bias_prms=0.0):
        super().__init__()
        if output_dim > num_players:
            raise ValueError(f"output_dim ({output_dim}) can't exceed the number of players ({num_players})")
        self.input_dim = game_state_size(num_players, num_dominoes, highest)
        self.output_dim = output_dim
        self.ff_layer, (self.fc1, self.fc2, self.fc3, self.fc4) = _feedforward(self.input_dim, (1000, 500, 500), output_dim, weight_prms, bias_prms)

    def forward(self, x: torch.Tensor, with_batch: bool = False) -> torch.Tensor:
        return self.ff_layer(x)


class LineRepresentationNetwork(nn.Module):
    """Value network that also reads the per-domino line features ("CNN" model).

    The input is a pair ``(line_features, game_state)``. ``line_features`` has
    shape ``(6, num_dominoes)``: six summaries of the lines each domino in hand
    could be played in (zero for dominoes not in hand). A 1x1 convolution
    applies the same small linear map to every domino, the result is flattened
    and compressed to ``num_output_cnn`` values, and those are concatenated
    with the game-state vector and passed through an MLP.

    Parameters
    ----------
    num_players, num_dominoes, highest : int
        Game size.
    output_dim : int
        Number of outputs (1 = this agent's final score; ``num_players - 1``
        when predicting win probability against each opponent).
    num_output_cnn : int
        Size of the compressed line representation.
    hidden : tuple of 3 int
        Hidden layer sizes of the MLP.
    weight_prms, bias_prms
        Initialisation, as in :class:`ValueNetwork`.
    predict_score : bool
        If False, outputs go through a sigmoid (win probabilities).
    """

    num_line_features = 6
    num_output_channels = 10

    def __init__(
        self,
        num_players: int,
        num_dominoes: int,
        highest: int,
        output_dim: int,
        num_output_cnn: int = 1000,
        hidden: tuple[int, int, int] = (1000, 500, 500),
        weight_prms=(0.0, 0.1),
        bias_prms=0.0,
        predict_score: bool = True,
    ):
        super().__init__()
        if output_dim > num_players:
            raise ValueError(f"output_dim ({output_dim}) can't exceed the number of players ({num_players})")
        if not predict_score and output_dim != num_players - 1:
            raise ValueError(f"predicting win probability needs output_dim == num_players - 1, got {output_dim}")
        self.num_output_cnn = num_output_cnn
        self.game_state_dim = game_state_size(num_players, num_dominoes, highest)
        self.input_dim = self.game_state_dim + num_output_cnn
        self.output_dim = output_dim
        self.predict_score = predict_score

        self.cnn_c1 = nn.Conv1d(self.num_line_features, self.num_output_channels, 1)
        self.cnn_f1 = nn.Linear(self.num_output_channels * num_dominoes, num_output_cnn)
        self.cnn_ln = nn.LayerNorm(num_output_cnn)
        self.ff_layer, (self.fc1, self.fc2, self.fc3, self.fc4) = _feedforward(self.input_dim, hidden, output_dim, weight_prms, bias_prms)

    def cnn_forward(self, x: torch.Tensor, with_batch: bool = False) -> torch.Tensor:
        x = F.relu(self.cnn_c1(x))
        x = x.view(x.size(0), -1) if with_batch else x.view(-1)
        return self.cnn_ln(F.relu(self.cnn_f1(x)))

    def forward(self, x: tuple[torch.Tensor, torch.Tensor], with_batch: bool = False) -> torch.Tensor:
        line_features, game_state = x
        out = self.ff_layer(torch.cat((self.cnn_forward(line_features, with_batch=with_batch), game_state), dim=1 if with_batch else 0))
        return out if self.predict_score else torch.sigmoid(out)


class LineRepresentationNetworkSmall(LineRepresentationNetwork):
    """A much smaller :class:`LineRepresentationNetwork` (10 line outputs, hidden 100/50/20)."""

    def __init__(self, num_players: int, num_dominoes: int, highest: int, output_dim: int, predict_score: bool = True, **kwargs):
        super().__init__(
            num_players, num_dominoes, highest, output_dim, num_output_cnn=10, hidden=(100, 50, 20), predict_score=predict_score, **kwargs
        )
