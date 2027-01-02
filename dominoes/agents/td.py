"""The TD(lambda) weight update: eligibility traces, run eagerly or as CUDA graphs.

Every turn a value agent takes two steps:

- prestate: its value of the current state, and the gradient of that value
  added to the eligibility traces (``traces = lam * traces + grad``);
- poststate: once the turn is played, a step of the weights towards its value
  of the new state (``weights += alpha * td_error * traces``), or at the end of
  the hand towards the final score.

The network sees one state at a time, so on a GPU these steps are mostly kernel
launch overhead. On CUDA each step is captured once as a CUDA graph and replayed
every turn (about 5x faster). Inputs, traces, weights, ``lam`` and ``alpha`` live
at fixed addresses that the graphs read, so changing the weights in place (the
replay buffer's optimizer step, loading a state dict) is seen by the graphs.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

NetworkCall = Callable[[tuple[torch.Tensor, ...]], torch.Tensor]


@dataclass
class _Graphs:
    """The two captured steps for one number of active outputs, with their static tensors."""

    pre: torch.cuda.CUDAGraph
    post: torch.cuda.CUDAGraph
    pre_input: list[torch.Tensor]
    post_input: list[torch.Tensor]
    pre_output: torch.Tensor


class TDLambda:
    """Eligibility traces and TD(lambda) updates for one network.

    Parameters
    ----------
    network : torch.nn.Module
        The value network; its parameters are updated in place.
    network_call : callable
        Runs the network on one value input (a tuple of tensors) and returns
        its ``(output_dim,)`` output.
    output_dim : int
        Number of network outputs (one trace per output).
    """

    def __init__(self, network: torch.nn.Module, network_call: NetworkCall, output_dim: int):
        self.network_call = network_call
        self.params = list(network.parameters())
        device = self.params[0].device
        self.traces = [[torch.zeros_like(p) for p in self.params] for _ in range(output_dim)]
        self.use_graphs = device.type == "cuda"
        self.lam = torch.zeros((), device=device)
        self.alpha = torch.zeros((), device=device)
        self.output: torch.Tensor | None = None  # the last prestate value
        self._graphs: dict[int, _Graphs] = {}

    def reset_traces(self) -> None:
        for traces in self.traces:
            torch._foreach_zero_(traces)

    def prestate(self, inputs: tuple[torch.Tensor, ...], active: int, lam: float) -> torch.Tensor:
        """Value of ``inputs``; decay the traces by ``lam`` and add the gradient of each of the first ``active`` outputs."""
        self.lam.fill_(lam)
        if self.use_graphs:
            graphs = self._graphs_for(active, inputs)
            for static, x in zip(graphs.pre_input, inputs):
                static.copy_(x)
            graphs.pre.replay()
            self.output = graphs.pre_output
        else:
            self.output = self._prestate(inputs, active)
        return self.output

    @torch.no_grad()
    def poststate(self, inputs: tuple[torch.Tensor, ...], active: int, alpha: float) -> None:
        """Step the weights by ``alpha`` towards the network's value of ``inputs``."""
        self.alpha.fill_(alpha)
        if self.use_graphs:
            graphs = self._graphs[active]
            for static, x in zip(graphs.post_input, inputs):
                static.copy_(x)
            graphs.post.replay()
        else:
            self._step(self.network_call(inputs) - self.output, active)

    @torch.no_grad()
    def final(self, target: torch.Tensor, active: int, alpha: float) -> None:
        """Step the weights by ``alpha`` towards ``target`` (the end of a hand)."""
        self.alpha.fill_(alpha)
        self._step(target - self.output, active)

    # ------------------------------------------------------------ the steps --
    def _prestate(self, inputs: tuple[torch.Tensor, ...], active: int) -> torch.Tensor:
        output = self.network_call(inputs)
        for k in range(active):
            grads = torch.autograd.grad(output[k], self.params, retain_graph=k < active - 1)
            torch._foreach_mul_(self.traces[k], self.lam)
            torch._foreach_add_(self.traces[k], grads)
        return output.detach()

    def _step(self, td_error: torch.Tensor, active: int) -> None:
        for k in range(active):
            torch._foreach_add_(self.params, torch._foreach_mul(self.traces[k], self.alpha * td_error[k]))

    def _graphs_for(self, active: int, inputs: tuple[torch.Tensor, ...]) -> _Graphs:
        """The captured steps for ``active`` outputs, capturing them on first use."""
        if active in self._graphs:
            return self._graphs[active]
        pre_input = [x.detach().clone() for x in inputs]
        post_input = [x.detach().clone() for x in inputs]

        # warm up on a side stream (library handles, autograd), leaving traces and weights alone;
        # capturing on the same stream keeps autograd's per-weight nodes on one stream
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                output = self.network_call(tuple(pre_input))
                torch.autograd.grad(output[0], self.params)
                with torch.no_grad():
                    self.network_call(tuple(post_input))
        torch.cuda.current_stream().wait_stream(side)

        pre = torch.cuda.CUDAGraph()
        with torch.cuda.graph(pre, stream=side):
            pre_output = self._prestate(tuple(pre_input), active)
        post = torch.cuda.CUDAGraph()
        with torch.cuda.graph(post, pool=pre.pool(), stream=side), torch.no_grad():
            self._step(self.network_call(tuple(post_input)) - pre_output, active)
        self._graphs[active] = _Graphs(pre, post, pre_input, post_input, pre_output)
        return self._graphs[active]
