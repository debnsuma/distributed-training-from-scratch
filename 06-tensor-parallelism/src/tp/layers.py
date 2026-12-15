"""Column-parallel and row-parallel linear layers, built by slicing an ordinary nn.Linear."""
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

network_seconds = 0.0          # time spent inside all-reduce, when TIMED is on
TIMED = False


def all_reduce(tensor):
    global network_seconds
    if dist.get_world_size() == 1:
        return tensor                      # one rank already has the whole thing
    if not TIMED:
        dist.all_reduce(tensor)
        return tensor
    torch.cuda.synchronize()
    start = time.perf_counter()
    dist.all_reduce(tensor)
    torch.cuda.synchronize()
    network_seconds += time.perf_counter() - start
    return tensor


class CopyToParallel(torch.autograd.Function):
    """Entering a split region. Forward does nothing. Backward sums the gradients.

    Every rank feeds the same input into its own slice of the weights. Each
    slice sends back a different piece of the input's gradient, and the true
    gradient is their sum.
    """

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        return all_reduce(grad.clone())


class ReduceFromParallel(torch.autograd.Function):
    """Leaving a split region. Forward sums the partial outputs. Backward does nothing."""

    @staticmethod
    def forward(ctx, x):
        return all_reduce(x.clone())

    @staticmethod
    def backward(ctx, grad):
        return grad


def my_slice(length):
    """The part of a dimension this rank owns."""
    rank, world = dist.get_rank(), dist.get_world_size()
    assert length % world == 0, f"{length} does not divide across {world} ranks"
    size = length // world
    return slice(rank * size, (rank + 1) * size)


class ColumnParallelLinear(nn.Module):
    """Keeps a slice of the output features. Same input everywhere, no communication."""

    def __init__(self, full):
        super().__init__()
        keep = my_slice(full.out_features)
        self.weight = nn.Parameter(full.weight.detach()[keep].clone())
        self.bias = None if full.bias is None else nn.Parameter(full.bias.detach()[keep].clone())

    def forward(self, x):
        return F.linear(CopyToParallel.apply(x), self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """Keeps a slice of the input features. Partial outputs are summed with one all-reduce."""

    def __init__(self, full):
        super().__init__()
        keep = my_slice(full.in_features)
        self.weight = nn.Parameter(full.weight.detach()[:, keep].clone())
        self.bias = None if full.bias is None else nn.Parameter(full.bias.detach().clone())

    def forward(self, x):
        out = ReduceFromParallel.apply(F.linear(x, self.weight))
        return out if self.bias is None else out + self.bias      # the bias is added once, after the sum
