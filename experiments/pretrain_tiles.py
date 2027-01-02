"""Teach an attTileValueAgent which dominoes will be left after 1, 2, ... turns, before it learns to win.

Learns from labelled positions (see :mod:`experiments.tile_positions`). For every
position, the network predicts for every domino and every number of turns at once
whether the domino is still there, against the best line it could build (``ideal``)
and against what happened in the hand (``real``). Only the graph, its prediction
layers and the player transformer learn; the rest of the value network is untouched.

The agent is saved to experiments/savedNetworks. Train it to win from there with
``train_value_agent.py --agent attTileValueAgent --start-from <name>``.

Examples::

    python experiments/pretrain_tiles.py tiles_ideal --positions quick --test quick_test --real 0
    python experiments/pretrain_tiles.py tiles_real --positions strong --test strong_test --start-from tiles_ideal
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dominoes import load_agent
from dominoes.agents import AttTileValueAgent
from dominoes.agents.networks import SEARCH_TURNS, AttTileNetwork

from experiments.common import NETWORKS, TRAIN_DEVICE, ensure_dirs, weights_path
from experiments.tile_positions import NEVER, POSITIONS

Positions = dict[str, torch.Tensor]


def load_positions(names: list[str], highest: int, device: str) -> Positions:
    """Labelled positions from one or more files, on ``device``."""
    parts = []
    for name in names:
        with np.load(POSITIONS / f"{name}.npz") as saved:
            if int(saved["highest"]) != highest:
                raise ValueError(f"{name} has double-{int(saved['highest'])} positions, not double-{highest}")
            parts.append({key: saved[key] for key in saved.files if key != "highest"})
    seats = max(part["players"].shape[1] for part in parts)
    for part in parts:
        part["players"] = np.pad(part["players"], ((0, 0), (0, seats - part["players"].shape[1]), (0, 0)))
    return {key: torch.from_numpy(np.concatenate([part[key] for part in parts])).to(device) for key in parts[0]}


def predict(network: AttTileNetwork, batch: Positions) -> tuple[torch.Tensor, torch.Tensor]:
    """The network's ``(ideal, real)`` logits for a batch of positions."""
    players = batch["players"].float()
    seats = torch.arange(players.size(1), device=players.device)
    return network.pretrain_outputs(players, (seats < batch["num_players"][:, None]).float(), batch["global_state"].float())


def real_targets(turn_played: torch.Tensor) -> torch.Tensor:
    """Whether each domino is still unplayed after 1, ..., ``SEARCH_TURNS`` turns, and at the end: ``(batch, dominoes, SEARCH_TURNS + 1)``."""
    turns = torch.tensor([*range(1, SEARCH_TURNS + 1), NEVER - 1], device=turn_played.device)
    return (turn_played[..., None] > turns).float()


def domino_losses(network: AttTileNetwork, batch: Positions) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean cross-entropy of the ideal predictions (dominoes in hand) and the real ones (all dominoes not yet played)."""
    n = network.num_dominoes
    mine, unplayed = batch["global_state"][:, :n].float(), 1 - batch["global_state"][:, n : 2 * n].float()
    ideal, real = predict(network, batch)
    ideal_loss = F.binary_cross_entropy_with_logits(ideal, batch["ideal"].float().transpose(1, 2) / 255, reduction="none").mean(dim=2)
    real_loss = F.binary_cross_entropy_with_logits(real, real_targets(batch["turn_played"]), reduction="none").mean(dim=2)
    return (ideal_loss * mine).sum() / mine.sum(), (real_loss * unplayed).sum() / unplayed.sum()


def tile_parameters(network: AttTileNetwork) -> list[torch.nn.Parameter]:
    """The weights behind the domino predictions: the graph, its prediction layers and the player transformer."""
    return [p for name, p in network.named_parameters() if not name.startswith(("trunk", "head", "line_", "graph_summary"))]


class Rehearsal:
    """Keeps an agent practising its domino predictions while it learns something else.

    Parameters
    ----------
    agent : AttTileValueAgent
        Its network's :func:`tile_parameters` are updated in place.
    positions : list of str
        Files in experiments/savedPositions.
    batch : int
        Positions per step.
    lr : float
        Learning rate, far below pretraining's: enough to hold on to the predictions, not to relearn them.
    """

    def __init__(self, agent: AttTileValueAgent, positions: list[str], batch: int = 256, lr: float = 1e-5):
        self.network, self.batch = agent.network, batch
        self.positions = load_positions(positions, agent.highest, agent.device)
        self.optimizer = torch.optim.AdamW(tile_parameters(self.network), lr=lr, weight_decay=0.0)

    def practise(self, steps: int) -> None:
        """Take ``steps`` steps, each on a random batch."""
        for _ in range(steps):
            rows = torch.randint(len(self.positions["num_players"]), (self.batch,), device=self.positions["num_players"].device)
            self.optimizer.zero_grad()
            sum(domino_losses(self.network, {key: value[rows] for key, value in self.positions.items()})).backward()
            self.optimizer.step()
        self.optimizer.zero_grad()


@torch.no_grad()
def report(network: AttTileNetwork, test: Positions, names: list[str], chunk: int = 2000) -> None:
    """Print how far the ``names`` predictions are from the truth on held-out positions, after 1, 2, 3, 5, 8 and 14 turns."""
    n, pips = network.num_dominoes, network.domino_pips
    total: dict[str, torch.Tensor] = {}

    def add(name: str, value: torch.Tensor) -> None:
        total[name] = total.get(name, 0) + value

    for rows in torch.arange(len(test["num_players"]), device=pips.device).split(chunk):
        batch = {key: value[rows] for key, value in test.items()}
        mine, unplayed = batch["global_state"][:, :n].float(), 1 - batch["global_state"][:, n : 2 * n].float()
        ideal, real = (torch.sigmoid(logits) for logits in predict(network, batch))
        for name, chance, truth, who in (
            ("ideal", ideal, batch["ideal"].float().transpose(1, 2) / 255, mine),
            ("real", real, real_targets(batch["turn_played"]), mine),
            ("real, other hands", real, real_targets(batch["turn_played"]), unplayed - mine),
        ):
            add(f"{name}|count", who.sum())
            add(f"{name}|right", (((chance > 0.5) == (truth > 0.5)) * who[..., None]).sum(dim=(0, 1)))
            add(f"{name}|left", (truth * who[..., None]).sum(dim=(0, 1)))
            if who is mine:
                add(f"{name}|miss", (((chance - truth) * (mine * pips)[..., None]).sum(dim=1)).abs().sum(dim=0))
    for name in names:
        turns = [1, 2, 3, 5, 8, 14] if name == "ideal" else [0, 1, 2, 4, 7, 13, 14]  # real starts at 1 turn and ends with "at the end"
        rate = (total[f"{name}|right"] / total[f"{name}|count"])[turns].tolist()
        guess = (total[f"{name}|left"] / total[f"{name}|count"])[turns]
        line = f"{name:>18} | after {'1, 2, 3, 5, 8, 14' if name == 'ideal' else '1, 2, 3, 5, 8, 14 turns, the end'}: right {' '.join(f'{r:.1%}' for r in rate)}"
        line += f" (always guessing the commoner answer: {' '.join(f'{g:.1%}' for g in torch.maximum(guess, 1 - guess).tolist())})"
        if f"{name}|miss" in total:
            line += f" | pips left off by {' '.join(f'{m:.2f}' for m in (total[f'{name}|miss'] / len(test['num_players']))[turns].tolist())}"
        print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="name to save the agent under in experiments/savedNetworks")
    parser.add_argument("--positions", nargs="+", required=True, help="files in experiments/savedPositions to learn from")
    parser.add_argument("--test", nargs="+", required=True, help="files of held-out positions")
    parser.add_argument("--start-from", default=None, help="saved attTileValueAgent to keep training (default: a new one)")
    parser.add_argument("--ideal", type=float, default=1.0, help="weight of the best-line predictions in the loss")
    parser.add_argument("--real", type=float, default=1.0, help="weight of the real-hand predictions in the loss")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--highest", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=TRAIN_DEVICE)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.start_from is None:
        agent = AttTileValueAgent(4, args.highest, device=args.device, rng=np.random.default_rng(args.seed))
        agent.max_line_length = None
    else:
        agent = load_agent(weights_path(args.start_from), device=args.device, learning=True)
    network = agent.network
    positions, test = load_positions(args.positions, args.highest, args.device), load_positions(args.test, args.highest, args.device)

    shown = ["ideal"] * (args.ideal > 0) + ["real", "real, other hands"] * (args.real > 0)
    learning = tile_parameters(network)
    optimizer = torch.optim.AdamW(learning, lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps, pct_start=0.05)
    progress = tqdm(range(1, args.steps + 1), mininterval=5)
    for step in progress:
        rows = torch.randint(len(positions["num_players"]), (args.batch,), device=args.device)
        with torch.autocast(torch.device(args.device).type, torch.bfloat16):  # half precision: a third faster
            ideal_loss, real_loss = domino_losses(network, {key: value[rows] for key, value in positions.items()})
        optimizer.zero_grad()
        (args.ideal * ideal_loss + args.real * real_loss).backward()
        torch.nn.utils.clip_grad_norm_(learning, 1.0)
        optimizer.step()
        schedule.step()
        if step % 1000 == 0:
            progress.set_postfix(ideal=f"{ideal_loss.item():.4f}", real=f"{real_loss.item():.4f}")
        if step % max(args.steps // 4, 1) == 0:
            print(f"\n--- step {step}", flush=True)
            report(network, test, shown)

    ensure_dirs()
    description = f"{agent.name} trained for {args.steps} steps to predict which dominoes are left (ideal {args.ideal}, real {args.real}) in {', '.join(args.positions)}"
    print(f"saved {agent.save(NETWORKS / args.name, description=description)}")


if __name__ == "__main__":
    main()
