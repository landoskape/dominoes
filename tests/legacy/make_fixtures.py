"""Generate reference fixtures from the pre-refactor dominoes package.

The refactored package is tested against behaviour recorded from the legacy
code at commit 7a9cd65 (the last commit where the old ``dominoes`` package
imported cleanly). To regenerate the fixtures::

    git archive 7a9cd65 dominoes | tar -x -C <legacy_dir>
    python tests/legacy/make_fixtures.py <legacy_dir> <saved_networks_dir>

The output is written to ``tests/fixtures/legacy_reference.pt``. This script
is a record of how the fixtures were made; it is not imported by the tests.
"""

import sys
from pathlib import Path

import numpy as np
import torch

LEGACY_DIR = Path(sys.argv[1])
NETWORK_DIR = Path(sys.argv[2])
sys.path.insert(0, str(LEGACY_DIR))

from dominoes import agents as da  # noqa: E402  (legacy package)
from dominoes import functions as df  # noqa: E402
from dominoes import gameplay as dg  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "legacy_reference.pt"
HIGHEST = 9
NUM_PLAYERS = 4
DOMINOES = df.listDominoes(HIGHEST)


def as_lists(seqs):
    return [[int(x) for x in s] for s in seqs]


# ---------------------------------------------------------------- lines ----
def line_fixtures(rng, n=60):
    cases = []
    for _ in range(n):
        hand = np.sort(rng.choice(len(DOMINOES), size=rng.integers(4, 13), replace=False))
        available = int(rng.integers(0, HIGHEST + 1))
        max_len = [None, 6, 10][int(rng.integers(0, 3))]
        seqs, dirs = df.constructLineRecursive(DOMINOES, hand, available, maxLineLength=max_len)
        case = dict(hand=hand.tolist(), available=available, max_length=max_len, sequences=as_lists(seqs), directions=as_lists(dirs))
        # one update_line call on the result
        play = int(rng.choice(hand))
        on_own = bool(rng.integers(0, 2))
        seqs_np = [list(np.array(s, dtype=int)) for s in seqs]
        useqs, udirs = df.updateLine(seqs_np, [list(d) for d in dirs], np.int64(play), on_own)
        case.update(update_play=play, update_on_own=on_own, updated_sequences=as_lists(useqs), updated_directions=as_lists(udirs))
        cases.append(case)
    return cases


# ---------------------------------------------------------------- games ----
class RecordingGame(dg.dominoeGame):
    """Legacy game that records deals, seat order and every move."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hands = []

    def distribute(self, handCounter=0):
        assignments = super().distribute(handCounter)
        self.hands.append(
            dict(
                hand_number=int(self.handNumber),
                seat_order=list(self.originalAgentIndex),
                assignments=[a.tolist() for a in assignments],
                moves=[],
            )
        )
        return assignments

    def documentGameplay(self, dominoe, location, playerIndex, *args, **kwargs):
        self.hands[-1]["moves"].append((int(playerIndex), None if dominoe is None else int(dominoe), None if location is None else int(location)))
        super().documentGameplay(dominoe, location, playerIndex, *args, **kwargs)


def play_recorded(agent_list, rounds, seed, shuffle=False):
    np.random.seed(seed)
    torch.manual_seed(seed)
    game = RecordingGame(HIGHEST, agents=agent_list, shuffleAgents=shuffle, device="cpu")
    game.playGame(rounds=rounds)
    return dict(seed=seed, rounds=rounds, score=game.score.tolist(), hands=game.hands)


def rule_game_fixtures():
    configs = {
        "greedy_double_best_persistent": [da.greedyAgent, da.doubleAgent, da.bestLineAgent, da.persistentLineAgent],
        "stupid_greedy_best_best": [da.stupidAgent, da.greedyAgent, da.bestLineAgent, da.bestLineAgent],
        "persistent_x4": [da.persistentLineAgent] * 4,
    }
    out = {}
    for name, agent_types in configs.items():
        out[name] = [dict(agents=[a.agentName for a in agent_types], **play_recorded(list(agent_types), rounds=10, seed=s)) for s in range(3)]
    return out


# ------------------------------------------------------- value networks ----
def load_value_agent(kind, path):
    cls = {"basic": da.basicValueAgent, "line": da.lineValueAgent}[kind]
    agent = cls(NUM_PLAYERS, HIGHEST, DOMINOES, len(DOMINOES), device="cpu")
    agent.loadAgentParameters(path)
    agent.device = "cpu"
    agent.finalScoreNetwork.to("cpu")
    agent.setLearning(False)
    return agent


def instrument(agent, log):
    """Record every decision state and the simulated value of each option."""
    original_select = agent.selectPlay
    original_sample = agent.sampleFutureGamestate

    def sample(nextState, newHand, **kwargs):
        sim = original_sample(nextState, newHand, **kwargs)
        log[-1]["option_inputs"].append([t.clone() for t in sim] if isinstance(sim, tuple) else sim.clone())
        return sim

    def select(gameEngine):
        entry = dict(
            agent_index=int(agent.agentIndex),
            my_hand=[int(x) for x in agent.myHand],
            played=[int(x) for x in agent.played],
            available=agent.available.tolist(),
            handsize=agent.handsize.tolist(),
            cantplay=agent.cantplay.tolist(),
            didntplay=agent.didntplay.tolist(),
            turncounter=agent.turncounter.tolist(),
            dummy_available=int(agent.dummyAvailable),
            dummy_playable=bool(agent.dummyPlayable),
            option_inputs=[],
        )
        if hasattr(agent, "lineSequence"):
            entry["line_sequence_before"] = as_lists(agent.lineSequence)
            entry["line_direction_before"] = as_lists(agent.lineDirection)
        log.append(entry)
        dominoe, location = original_select(gameEngine)
        entry["choice"] = (None if dominoe is None else int(dominoe), None if location is None else int(location))
        return dominoe, location

    agent.selectPlay = select
    agent.sampleFutureGamestate = sample


def value_fixtures():
    files = sorted(NETWORK_DIR.glob("trainValueAgent_*Agent*.npy"))
    out = {}
    for f in files:
        kind = "line" if "lineValueAgent" in f.name else "basic"
        agent = load_value_agent(kind, f)
        log = []
        instrument(agent, log)
        opponents = [da.persistentLineAgent, da.doubleAgent, da.greedyAgent]
        game = play_recorded([agent, *opponents], rounds=3, seed=11)
        # network outputs on the recorded option inputs
        with torch.no_grad():
            for entry in log[:15]:
                entry["option_outputs"] = [agent.finalScoreNetwork(x).clone() for x in entry["option_inputs"]]
        params, state_dict, description = np.load(f, allow_pickle=True)
        out[f.name] = dict(kind=kind, game=game, decisions=log[:15], agent_parameters=dict(params))
    return out


# ---------------------------------------------------- learning (TD) game ----
def learning_fixtures(value):
    """TD(lambda) learning from trained weights, without replay (replay draws random numbers).

    Stores per-parameter checksums and outputs on probe inputs instead of full
    weights, to keep the fixture file small.
    """
    out = {}
    for kind, fname in (
        ("basic", "trainValueAgent_basicValueAgent_against_doubleAgent.npy"),
        ("line", "trainValueAgent_lineValueAgent_against_doubleAgent.npy"),
    ):
        agent = load_value_agent(kind, NETWORK_DIR / fname)
        agent.setLearning(True)
        agent.setReplay(False)
        game = play_recorded([agent, da.doubleAgent, da.greedyAgent, da.bestLineAgent], rounds=2, seed=5)
        probes = [x for entry in value[fname]["decisions"] for x in entry["option_inputs"]][:20]
        with torch.no_grad():
            outputs = [agent.finalScoreNetwork(x).clone() for x in probes]
        checksums = {k: (float(v.double().sum()), float(v.double().norm())) for k, v in agent.finalScoreNetwork.state_dict().items()}
        out[kind] = dict(weights=fname, game=game, probe_inputs=probes, probe_outputs=outputs, checksums=checksums, lam=agent.lam, alpha=agent.alpha)
    return out


# ---------------------------------------------------------------- elo ------
def elo_fixtures(rng, n=20):
    from dominoes import leagueManager as lm

    cases = []
    for _ in range(n):
        league = lm.leagueManager(HIGHEST, NUM_PLAYERS, device="cpu")
        league.elo = rng.uniform(1000, 2000, size=8).round(2).tolist()
        league.numAgents = 8
        idx = rng.choice(8, size=NUM_PLAYERS, replace=False).tolist()
        scores = rng.integers(0, 300, size=NUM_PLAYERS).tolist()
        before = list(league.elo)
        league.updateElo(idx, scores)
        cases.append(dict(elo_before=before, league_index=idx, scores=scores, elo_after=list(league.elo)))
    return cases


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    value = value_fixtures()
    fixtures = dict(
        legacy_commit="7a9cd65",
        highest=HIGHEST,
        num_players=NUM_PLAYERS,
        lines=line_fixtures(rng),
        rule_games=rule_game_fixtures(),
        value=value,
        learning=learning_fixtures(value),
        elo=elo_fixtures(rng),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fixtures, OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
