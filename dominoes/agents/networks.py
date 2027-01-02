"""Value networks for the TD(lambda) agents.

Layer names and order match the networks the 2023 agents were trained with.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..tiles import get_dominoes


def game_state_size(num_players: int, num_dominoes: int, highest: int) -> int:
    """Length of the flat game-state vector built by the value agents.

    Hand and played dominoes (one-hot each), the open value on each line and
    on the dummy (one-hot each), then hand sizes, penny-ups, passes and turn
    counters per player, and whether the dummy is open.
    """
    return 2 * num_dominoes + (highest + 1) * (num_players + 1) + 4 * num_players + 1


def _linear_stack(sizes: tuple[int, ...], weight_prms, bias_prms) -> list[nn.Linear]:
    """Linear layers between consecutive ``sizes``, initialised normal (weights) and constant (biases)."""
    layers = [nn.Linear(size_in, size_out) for size_in, size_out in zip(sizes[:-1], sizes[1:])]
    for layer in layers:
        nn.init.normal_(layer.weight, mean=weight_prms[0], std=weight_prms[1])
        nn.init.constant_(layer.bias, val=bias_prms)
    return layers


def _with_activations(layers: list[nn.Linear]) -> list[nn.Module]:
    """Each layer followed by ReLU and LayerNorm."""
    return [m for layer in layers for m in (layer, nn.ReLU(), nn.LayerNorm(layer.out_features))]


def _feedforward(input_dim: int, hidden: tuple[int, int, int], output_dim: int, weight_prms, bias_prms) -> tuple[nn.Sequential, list[nn.Linear]]:
    layers = _linear_stack((input_dim, *hidden, output_dim), weight_prms, bias_prms)
    return nn.Sequential(*_with_activations(layers[:-1]), layers[-1]), layers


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


def player_token_size(highest: int) -> int:
    """Length of one player token built by :class:`~dominoes.agents.value.AttCnnLineValueAgent`.

    One-hot open value on the player's line, then hand size, penny-up, pass and
    turn counter, five relative-seat features, and two features relating my
    hand to the line.
    """
    return (highest + 1) + 4 + 5 + 2


def global_state_size(num_dominoes: int, highest: int) -> int:
    """Length of the player-independent state vector used with player tokens.

    Hand and played dominoes (one-hot each), the open dummy value (one-hot),
    whether the dummy is open, 1 / number of players and the fraction of
    dominoes still unseen.
    """
    return 2 * num_dominoes + (highest + 1) + 3


class AttCnnNetwork(nn.Module):
    """Value network for any number of players: attention over players + line CNN.

    The input is ``(line_features, players, player_mask, global_state)``:

    - ``line_features`` ``(6, num_dominoes)``: as in :class:`LineRepresentationNetwork`.
    - ``players`` ``(P, player_token_size)``: one egocentric token per seat
      (row 0 is this agent), padded with rows of zeros up to any length.
    - ``player_mask`` ``(P,)``: 1 for real seats, 0 for padding.
    - ``global_state`` ``(global_state_size,)``: the player-independent state.

    The player tokens go through a small transformer encoder (padding masked
    out). This agent's own token and the mean of the opponents' tokens are
    concatenated with the compressed line features and the global state, and
    passed through an MLP. No weight depends on the number of players.

    Parameters
    ----------
    num_dominoes, highest : int
        Domino set size.
    predict_score : bool
        If True, output one value (this agent's final score). If False, output
        the probability of beating each opponent (one per opponent slot,
        ``P - 1``, zero for padding), from a head shared across opponents.
    d_model, n_heads, n_layers : int
        Player transformer width, heads and depth.
    num_output_cnn : int
        Size of the compressed line representation.
    hidden : tuple of 3 int
        Hidden layer sizes of the MLP.
    weight_prms, bias_prms
        Initialisation of the MLP and heads, as in :class:`ValueNetwork`.
    """

    num_line_features = 6
    num_output_channels = 10

    def __init__(
        self,
        num_dominoes: int,
        highest: int,
        predict_score: bool = True,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        num_output_cnn: int = 1000,
        hidden: tuple[int, int, int] = (1000, 500, 500),
        weight_prms=(0.0, 0.1),
        bias_prms=0.0,
    ):
        super().__init__()
        self.predict_score = predict_score

        self.player_in = nn.Linear(player_token_size(highest), d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.player_encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.player_ln = nn.LayerNorm(d_model)

        self.make_line_branch(num_dominoes, highest, d_model, num_output_cnn)

        trunk_input = num_output_cnn + global_state_size(num_dominoes, highest) + 2 * d_model
        self.trunk = nn.Sequential(*_with_activations(_linear_stack((trunk_input, *hidden), weight_prms, bias_prms)))
        if predict_score:
            (self.head,) = _linear_stack((hidden[2], 1), weight_prms, bias_prms)
        else:
            (self.head,) = _linear_stack((hidden[2] + d_model, 1), weight_prms, bias_prms)

    def make_line_branch(self, num_dominoes: int, highest: int, d_model: int, num_output: int) -> None:
        """Create the layers :meth:`line_branch` uses."""
        self.cnn_c1 = nn.Conv1d(self.num_line_features, self.num_output_channels, 1)
        self.cnn_f1 = nn.Linear(self.num_output_channels * num_dominoes, num_output)
        self.cnn_ln = nn.LayerNorm(num_output)

    def line_branch(self, lines: list[torch.Tensor], players: torch.Tensor, global_state: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """What the hand could play, as one ``(batch, num_output_cnn)`` vector.

        ``lines`` holds the inputs that come before ``players`` (here the line
        features) and ``table`` is the player transformer's summary: this
        agent's token and the opponents' mean.
        """
        x = F.relu(self.cnn_c1(lines[0]))
        return self.cnn_ln(F.relu(self.cnn_f1(x.flatten(1))))

    def read_players(self, players: torch.Tensor, player_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The player transformer's summary (this agent's token and the opponents' mean), every opponent's token, and which are real."""
        mask = player_mask > 0.5
        h = self.player_ln(self.player_encoder(self.player_in(players), src_key_padding_mask=~mask))
        me, opponents, opponent_mask = h[:, 0], h[:, 1:], mask[:, 1:, None].float()
        opponent_mean = (opponents * opponent_mask).sum(1) / opponent_mask.sum(1)
        return torch.cat((me, opponent_mean), dim=1), opponents, opponent_mask

    def forward(self, x: tuple[torch.Tensor, ...], with_batch: bool = False) -> torch.Tensor:
        *lines, players, player_mask, global_state = x if with_batch else (part.unsqueeze(0) for part in x)
        table, opponents, opponent_mask = self.read_players(players, player_mask)
        line_vector = self.line_branch(lines, players, global_state, table)
        z = self.trunk(torch.cat((line_vector, global_state, table), dim=1))
        if self.predict_score:
            out = self.head(z)
        else:
            pairs = torch.cat((z[:, None].expand(-1, opponents.size(1), -1), opponents), dim=-1)
            out = torch.sigmoid(self.head(pairs)).squeeze(-1) * opponent_mask[..., 0]
        return out if with_batch else out[0]


class PipGraph(nn.Module):
    """Message passing on the graph whose nodes are the pip values and whose edges are the dominoes.

    Every round, each domino sends a message to the two values on it, each
    value adds up its messages, and each domino then reads its two values back.
    After ``rounds`` rounds a domino's vector describes the dominoes up to that
    many steps away from it. The whole set is always there, with dominoes that
    aren't ``present`` sending nothing, so the shapes never change.

    Parameters
    ----------
    highest : int
        Highest domino in the set.
    pip_features, domino_features : int
        Inputs per pip value and per domino.
    width, rounds : int
        Size of the vectors and number of rounds.
    """

    def __init__(self, highest: int, pip_features: int, domino_features: int, width: int = 64, rounds: int = 4):
        super().__init__()

        def mlp(inputs: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(inputs * width, width), nn.GELU(), nn.Linear(width, width))

        def norms() -> nn.ModuleList:
            return nn.ModuleList(nn.LayerNorm(width) for _ in range(rounds))

        first, second = torch.as_tensor(get_dominoes(highest)).long().T
        self.register_buffer("sender", torch.cat((first, second)), persistent=False)  # each domino sends a message from either end...
        receiver = torch.cat((second, first))  # ...to the other
        self.register_buffer("delivery", F.one_hot(receiver, highest + 1).T.float(), persistent=False)
        self.register_buffer("first", first, persistent=False)
        self.register_buffer("second", second, persistent=False)
        ends = F.one_hot(first, highest + 1) + F.one_hot(second, highest + 1)
        self.register_buffer("either_end", ends.float(), persistent=False)  # adds up the two values on each domino
        self.pip_in, self.domino_in = nn.Linear(pip_features, width), nn.Linear(domino_features, width)
        self.message = nn.ModuleList(mlp(2) for _ in range(rounds))
        self.pip_update = nn.ModuleList(mlp(2) for _ in range(rounds))
        self.domino_update = nn.ModuleList(mlp(3) for _ in range(rounds))
        self.pip_norm, self.domino_norm, self.inbox_norm = norms(), norms(), norms()
        self.out_norm = nn.LayerNorm(width)

    def forward(
        self, pip_features: torch.Tensor, domino_features: torch.Tensor, present: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Domino vectors ``(batch, num_dominoes, width)`` from ``(batch, values, features)`` and ``(batch, num_dominoes, features)``.

        ``present`` is 1 for dominoes that send messages, else 0; ``context``
        ``(batch, width)`` is added to every pip value at the start.
        """
        pip, domino = self.pip_in(pip_features), self.domino_in(domino_features)
        if context is not None:
            pip = pip + context[:, None]
        sending = torch.cat((present, present), dim=1)[..., None]
        num_sent = self.delivery @ sending
        for message, pip_update, domino_update, pip_norm, domino_norm, inbox_norm in zip(
            self.message, self.pip_update, self.domino_update, self.pip_norm, self.domino_norm, self.inbox_norm
        ):
            # messages: an MLP of (sender, domino). Its first layer runs once per value and once per domino,
            # and its last after adding up the messages, which gives the same answer for much less work.
            p, d = pip_norm(pip), domino_norm(domino)
            first, activation, last = message
            from_pip, from_domino = first.weight.chunk(2, dim=1)
            messages = activation(F.linear(p, from_pip)[:, self.sender] + F.linear(d, from_domino, first.bias).repeat(1, 2, 1))
            inbox = F.linear(self.delivery @ (messages * sending), last.weight) + num_sent * last.bias
            pip = pip + pip_update(torch.cat((p, inbox_norm(inbox)), dim=-1))
            # dominoes read an MLP of (domino, sum of its values, difference of its values),
            # so it doesn't matter which way round a domino is stored
            p = pip_norm(pip)
            first, activation, last = domino_update
            from_domino, from_sum, from_difference = first.weight.chunk(3, dim=1)
            difference = (p[:, self.first] - p[:, self.second]).abs()
            update = F.linear(d, from_domino, first.bias) + self.either_end @ F.linear(p, from_sum) + F.linear(difference, from_difference)
            domino = domino + last(activation(update))
        return self.out_norm(domino)


SEARCH_TURNS = 14
"""Turns the search numbers look ahead by default (see :func:`dominoes.lines.pips_left_by_turn`)."""


class AttSearchNetwork(AttCnnNetwork):
    """:class:`AttCnnNetwork` whose line branch reads other inputs than the line features.

    Everything else (player transformer, trunk, head and the size of the line
    vector) is unchanged, so subclasses differ only in what the branch sees:

    - ``search``: the pips left after the best 0, 1, ... ``search_turns`` turns,
      as an extra ``(search_turns + 1,)`` input before ``players``.
    - ``graph``: a :class:`PipGraph` over the dominoes in hand, told which value
      this agent's line is open on. Its domino vectors are summed and maxed over the hand.
    - ``table``: the graph also gets the rest of the table: the dummy line, lines
      with a penny up, the dominoes in other hands (as edges marked "not mine")
      and the player transformer's summary.

    Parameters
    ----------
    num_dominoes, highest : int
        Domino set size.
    search_turns : int
        Turns the search numbers look ahead.
    **kwargs
        As in :class:`AttCnnNetwork`.
    """

    search = True
    graph = False
    table = False
    graph_width = 64
    graph_rounds = 4

    def __init__(self, num_dominoes: int, highest: int, search_turns: int = SEARCH_TURNS, **kwargs):
        self.search_turns = search_turns  # before the layers are made, which need it
        super().__init__(num_dominoes, highest, **kwargs)

    def graph_features(self) -> tuple[int, int]:
        """Inputs per pip value and per domino that :meth:`graph_inputs` gives the graph."""
        return (8, 5) if self.table else (4, 3)

    def make_line_branch(self, num_dominoes: int, highest: int, d_model: int, num_output: int) -> None:
        self.num_dominoes, self.num_values = num_dominoes, highest + 1
        width = self.graph_width
        pip_features, domino_features = self.graph_features()
        inputs = 0
        if self.search:
            inputs += self.search_turns + 1
        if self.graph:
            dominoes = torch.as_tensor(get_dominoes(highest)).float()
            low, high = dominoes.min(dim=1).values, dominoes.max(dim=1).values
            look = torch.stack(((low + high) / (2 * highest), (high - low) / highest, (low == high).float()), dim=1)
            has_value = F.one_hot(torch.as_tensor(get_dominoes(highest)).long(), highest + 1).amax(dim=1).float()
            self.register_buffer("domino_look", look, persistent=False)
            self.register_buffer("has_value", has_value, persistent=False)  # (num_dominoes, values)
            self.register_buffer("not_double", (low != high).float(), persistent=False)
            self.register_buffer("value_size", torch.arange(highest + 1) / highest, persistent=False)
            self.pip_graph = PipGraph(highest, pip_features, domino_features, width, self.graph_rounds)
            self.graph_summary = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            if self.table:
                self.table_in = nn.Linear(2 * d_model, width)
            inputs += 2 * width
        self.line_out = nn.Linear(inputs, num_output)
        self.line_ln = nn.LayerNorm(num_output)

    def graph_inputs(self, players: torch.Tensor, global_state: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        """Features per pip value, features per domino, and which dominoes send messages."""
        n, v = self.num_dominoes, self.num_values
        mine, played = global_state[:, :n], global_state[:, n : 2 * n]
        open_values = players[..., :v]  # (batch, seats, values), one-hot; rows of zeros for padding
        pips = [
            self.value_size.expand(len(mine), v),
            open_values[:, 0],
            mine @ self.has_value / 4,
            torch.remainder((mine * self.not_double) @ self.has_value, 2),  # an odd number of these can't all be passed through
        ]
        dominoes = [self.domino_look.expand(len(mine), n, 3)]
        present = mine
        if self.table:
            unseen = 1 - mine - played
            dummy, dummy_playable = global_state[:, 2 * n : 2 * n + v], global_state[:, 2 * n + v, None]
            penny_up = players[:, 1:, v + 1, None]
            pips += [dummy, dummy * dummy_playable, (open_values[:, 1:] * penny_up).sum(dim=1), unseen @ self.has_value / 4]
            dominoes += [mine[..., None], unseen[..., None]]
            present = mine + unseen
        return pips, dominoes, present

    def domino_vectors(self, players: torch.Tensor, global_state: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """The graph's ``(batch, num_dominoes, graph_width)`` vector for every domino."""
        pips, dominoes, present = self.graph_inputs(players, global_state)
        return self.pip_graph(torch.stack(pips, dim=-1), torch.cat(dominoes, dim=-1), present, self.table_in(table) if self.table else None)

    def summarise_hand(self, vectors: torch.Tensor, mine: torch.Tensor) -> torch.Tensor:
        """Sum and max over the dominoes in hand, as one ``(batch, 2 * graph_width)`` vector."""
        z = self.graph_summary(vectors) * mine[..., None]
        return torch.cat((z.sum(dim=1) / 4, z.amax(dim=1)), dim=1)

    def line_branch(self, lines, players, global_state, table):
        parts = [lines[0] / 20] if self.search else []
        if self.graph:
            parts.append(self.summarise_hand(self.domino_vectors(players, global_state, table), global_state[:, : self.num_dominoes]))
        return self.line_ln(F.relu(self.line_out(torch.cat(parts, dim=1))))


class AttOpenHandsNetwork(AttSearchNetwork):
    """:class:`AttSearchNetwork` that sees every player's hand.

    Each player token also holds that player's search numbers, on their own
    line, and their hand (one-hot): ``(search_turns + 1) + num_dominoes`` more
    features, after the usual ones.
    """

    def __init__(self, num_dominoes: int, highest: int, search_turns: int = SEARCH_TURNS, **kwargs):
        super().__init__(num_dominoes, highest, search_turns=search_turns, **kwargs)
        self.player_in = nn.Linear(player_token_size(highest) + search_turns + 1 + num_dominoes, self.player_in.out_features)


class AttGraphNetwork(AttSearchNetwork):
    """:class:`AttSearchNetwork` with the graph instead of the search numbers."""

    search = False
    graph = True


class AttGraphSearchNetwork(AttSearchNetwork):
    """:class:`AttSearchNetwork` with the graph and the search numbers."""

    graph = True


class AttTableGraphSearchNetwork(AttSearchNetwork):
    """:class:`AttSearchNetwork` with the search numbers and a graph that sees the whole table."""

    graph = True
    table = True


class AttTileNetwork(AttTableGraphSearchNetwork):
    """:class:`AttTableGraphSearchNetwork` that works out what the search would say, domino by domino, instead of being told.

    From each domino's graph vector it predicts the chance that the domino is
    still there after 1, 2, ... turns, in two ways:

    - ``ideal``: still in hand after the best 0, 1, ... ``SEARCH_TURNS`` turns
      on this agent's own line (see :func:`dominoes.lines.dominoes_left_by_turn`);
    - ``real``: still unplayed after this agent's next 1, 2, ... ``SEARCH_TURNS``
      turns of the actual game, and at the end of the hand. This one is also
      predicted for the dominoes in other hands.

    The predictions can be trained by themselves (see :meth:`predict_dominoes`).
    The line branch turns them into the pips expected to be left in hand, which
    it reads next to the graph's summary of the hand.

    The graph is also told how many lines are open on each value, and which
    values and dominoes are dead: no line is open on them, and no domino still
    to be played could open one.
    """

    search = False
    graph_rounds = 8

    def graph_features(self):
        pip_features, domino_features = super().graph_features()
        return pip_features + 2, domino_features + 1

    def make_line_branch(self, num_dominoes, highest, d_model, num_output):
        super().make_line_branch(num_dominoes, highest, d_model, num_output)
        dominoes = torch.as_tensor(get_dominoes(highest))
        self.register_buffer("domino_pips", dominoes.sum(dim=1).float(), persistent=False)
        self.ideal_out = nn.Linear(self.graph_width, SEARCH_TURNS + 1)
        self.real_out = nn.Linear(self.graph_width, SEARCH_TURNS + 1)
        self.line_out = nn.Linear(2 * self.graph_width + 2 * (SEARCH_TURNS + 1), num_output)

    def live_values(self, players: torch.Tensor, global_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """How many lines are open on each value, and whether a line is or could still become open on it: ``(batch, values)`` each."""
        n, v = self.num_dominoes, self.num_values
        lines_open = players[..., :v].sum(dim=1) + global_state[:, 2 * n : 2 * n + v]
        to_play = 1 - global_state[:, n : 2 * n]
        # a domino to be played opens one of its values if the other is live, so
        # follow them from value to value: each squaring doubles how many steps are covered
        reach = ((to_play[:, None] * self.has_value.T) @ self.has_value > 0).float()
        for _ in range((v - 1).bit_length()):
            reach = (reach @ reach > 0).float()
        live = (lines_open + (lines_open[:, None] @ reach)[:, 0] > 0).float()
        return lines_open, live

    def graph_inputs(self, players, global_state):
        pips, dominoes, present = super().graph_inputs(players, global_state)
        lines_open, live = self.live_values(players, global_state)
        dead = (live @ self.has_value.T == 0).float()
        return [*pips, lines_open / 4, live], [*dominoes, dead[..., None]], present

    def predict_dominoes(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(ideal, real)`` predictions, as ``(batch, num_dominoes, SEARCH_TURNS + 1)`` logits."""
        return self.ideal_out(vectors), self.real_out(vectors)

    def line_branch(self, lines, players, global_state, table):
        vectors, mine = self.domino_vectors(players, global_state, table), global_state[:, : self.num_dominoes]
        pips_left = [((mine * self.domino_pips)[:, None] @ torch.sigmoid(logits)).squeeze(1) / 20 for logits in self.predict_dominoes(vectors)]
        return self.line_ln(F.relu(self.line_out(torch.cat((self.summarise_hand(vectors, mine), *pips_left), dim=1))))

    def pretrain_outputs(self, players: torch.Tensor, player_mask: torch.Tensor, global_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`predict_dominoes` straight from the network's (batched) inputs."""
        return self.predict_dominoes(self.domino_vectors(players, global_state, self.read_players(players, player_mask)[0]))
