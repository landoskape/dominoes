"""Benchmark 1: scoring a value agent's legal plays one at a time vs. in one batch.

``ValueAgent.option_values`` builds every legal play's input in numpy, moves
the stack to the device once and runs one batched forward pass. Before, each
play was simulated, moved to the device and run through the network on its own
(``reference.serial_option_values``), and line features were computed with
loops (``reference.line_features_loop``).

Three parts:

A. Same answers: option values (max difference) and chosen play (agreement)
   for every recorded decision, both agents, both devices.
B. Full option scoring time per decision: old vs. new, CPU vs. GPU.
C. Network forward pass alone, batch size 1..256: where the GPU starts to win.

The line value agent is freshly initialised from a fixed seed (line agents need
retraining with the current features); the basic value agent uses trained weights.

Run from the repo root: ``python benchmarks/bench_option_scoring.py``.
"""

import argparse

import numpy as np
import torch

from bench_common import BASIC_WEIGHTS, collect_decisions, devices, environment, fmt_time, line_agent, print_table, restore, time_it
from dominoes import load_agent
from reference import line_features_loop, serial_option_values, using_line_features


def score_all(agent, decisions, method) -> list[np.ndarray]:
    values = []
    for decision in decisions:
        restore(agent, decision)
        values.append(method(agent, decision.locations, decision.dominoes, decision.engine))
    return values


def batched(agent, locations, dominoes, engine):
    return agent.option_values(locations, dominoes, engine)


def serial_loop_features(agent, locations, dominoes, engine):
    with using_line_features(agent, line_features_loop):
        return serial_option_values(agent, locations, dominoes, engine)


def batched_loop_features(agent, locations, dominoes, engine):
    with using_line_features(agent, line_features_loop):
        return agent.option_values(locations, dominoes, engine)


LINE_METHODS = {
    "old: serial + loop features": serial_loop_features,
    "batched + loop features": batched_loop_features,
    "new: batched + vectorised features": batched,
}
BASIC_METHODS = {"old: serial": serial_option_values, "new: batched": batched}


def main(num_hands: int, repeats: int) -> None:
    print(f"Environment: {environment()}\n")
    decisions = collect_decisions(num_hands=num_hands)
    options = np.array([len(d.locations) for d in decisions])
    print(f"{len(decisions)} decisions from {num_hands} hands; legal plays per decision: mean {options.mean():.1f}, max {options.max()}\n")

    agents = {}
    for device in devices():
        agents[("line", device)] = line_agent(device)
        agents[("basic", device)] = load_agent(BASIC_WEIGHTS, device=device)
    methods = {"line": LINE_METHODS, "basic": BASIC_METHODS}

    # ---- A. same answers
    print("## A. Same answers\n")
    print("Reference: the old code on CPU. 'Same choice' is the share of decisions where argmin picks the same play.\n")
    rows = []
    for kind in ("line", "basic"):
        reference_method = next(iter(methods[kind].values()))
        reference = score_all(agents[(kind, "cpu")], decisions, reference_method)
        for device in devices():
            for name, method in methods[kind].items():
                values = score_all(agents[(kind, device)], decisions, method)
                diff = max(float(np.max(np.abs(v - r))) for v, r in zip(values, reference))
                same = np.mean([np.argmin(v) == np.argmin(r) for v, r in zip(values, reference)])
                rows.append([f"{kind}ValueAgent", device, name, f"{diff:.2e}", f"{same:.1%}"])
    print_table(["agent", "device", "method", "max abs diff in value", "same choice"], rows)

    # ---- B. timing of the full option scoring
    print("## B. Time to score every option, per decision\n")
    rows = []
    for kind in ("line", "basic"):
        baseline = None
        for device in devices():
            for name, method in methods[kind].items():
                agent = agents[(kind, device)]
                seconds = time_it(lambda: score_all(agent, decisions, method), device=device, repeats=repeats) / len(decisions)
                baseline = baseline or seconds
                rows.append([f"{kind}ValueAgent", device, name, fmt_time(seconds), f"{baseline / seconds:.1f}x"])
    print_table(["agent", "device", "method", "time per decision", "speed-up vs old on CPU"], rows)

    # ---- C. forward pass only
    print("## C. Network forward pass alone (lineValueAgent network)\n")
    print("Same random inputs on each device; time for the whole batch and per sample.\n")
    rows = []
    cpu_agent = agents[("line", "cpu")]
    for batch in (1, 4, 16, 64, 256):
        torch.manual_seed(0)
        features = torch.rand(batch, 6, cpu_agent.num_dominoes)
        vectors = torch.rand(batch, cpu_agent.network.game_state_dim)
        outputs, times = {}, {}
        for device in devices():
            network = agents[("line", device)].network
            x = (features.to(device), vectors.to(device))
            with torch.no_grad():
                outputs[device] = network(x, with_batch=True).cpu()
                times[device] = time_it(lambda: network(x, with_batch=True), device=device, repeats=max(repeats, 20), warmup=3)
        row = [str(batch)]
        for device in devices():
            row += [fmt_time(times[device]), fmt_time(times[device] / batch)]
        if "cuda" in outputs:
            row += [f"{times['cpu'] / times['cuda']:.1f}x", f"{float((outputs['cpu'] - outputs['cuda']).abs().max()):.1e}"]
        rows.append(row)
    header = ["batch"] + [f"{d} {what}" for d in devices() for what in ("batch", "per sample")]
    if "cuda" in devices():
        header += ["GPU speed-up", "max |CPU-GPU|"]
    print_table(header, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, default=20, help="hands to play when collecting decisions")
    parser.add_argument("--repeats", type=int, default=3, help="timed repeats (median is reported)")
    args = parser.parse_args()
    main(args.hands, args.repeats)
