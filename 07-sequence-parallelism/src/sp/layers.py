"""The collectives, and the linear layers that hold one slice of a weight matrix.

A collective is one operation that every rank takes part in. Three are used here,
and each is counted so that a script can report what a training step sent.
"""
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

TOKEN_DIM = 1                                   # activations are (batch, tokens, hidden)
calls = {"all-reduce": 0, "all-gather": 0, "reduce-scatter": 0, "shared gradients": 0}
elements = dict(calls)                          # size of the full tensor each call worked on


def count(name, tensor_elements):
    calls[name] += 1
    elements[name] += tensor_elements


def my_slice(length):
    """The part of a dimension this rank owns."""
    rank, world = dist.get_rank(), dist.get_world_size()
    assert length % world == 0, f"{length} does not divide across {world} ranks"
    size = length // world
    return slice(rank * size, (rank + 1) * size)


# ============================================================
# The three collectives
# ============================================================

def all_reduce(x, name="all-reduce"):
    """Every rank holds a full-size piece. Afterwards every rank holds their sum."""
    if dist.get_world_size() > 1:
        count(name, x.numel())
        dist.all_reduce(x)
    return x


def reduce_scatter_tokens(x):
    """Every rank holds a full-size piece. Afterwards each holds the sum for its own tokens."""
    world = dist.get_world_size()
    if world == 1:
        return x
    count("reduce-scatter", x.numel())
    pieces = [piece.contiguous() for piece in x.chunk(world, dim=TOKEN_DIM)]
    mine = torch.empty_like(pieces[0])
    dist.reduce_scatter(mine, pieces)
    return mine


def all_gather_tokens(x):
    """Every rank holds its own tokens. Afterwards every rank holds all the tokens."""
    world = dist.get_world_size()
    if world == 1:
        return x
    count("all-gather", x.numel() * world)
    everyone = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(everyone, x.contiguous())
    return torch.cat(everyone, dim=TOKEN_DIM)


# ============================================================
# The same collectives, taught to run backwards
# ============================================================
# Autograd has to know what each one does to a gradient. The rule is a mirror:
# whatever a collective does on the way forward, its partner does on the way back.

class CopyToParallel(torch.autograd.Function):
    """Forward: nothing, every rank already has the tensor. Backward: all-reduce."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        return all_reduce(grad.clone())


class ReduceFromParallel(torch.autograd.Function):
    """Forward: all-reduce the partial sums. Backward: nothing."""

    @staticmethod
    def forward(ctx, x):
        return all_reduce(x.clone())

    @staticmethod
    def backward(ctx, grad):
        return grad


class GatherTokens(torch.autograd.Function):
    """Forward: all-gather, my tokens become all tokens. Backward: reduce-scatter."""

    @staticmethod
    def forward(ctx, x):
        return all_gather_tokens(x)

    @staticmethod
    def backward(ctx, grad):
        return reduce_scatter_tokens(grad)


class ScatterTokens(torch.autograd.Function):
    """Forward: reduce-scatter, partial sums become my tokens. Backward: all-gather."""

    @staticmethod
    def forward(ctx, x):
        return reduce_scatter_tokens(x)

    @staticmethod
    def backward(ctx, grad):
        return all_gather_tokens(grad)


# ============================================================
# Linear layers that keep one slice of the weight
# ============================================================

class ColumnParallelLinear(nn.Module):
    """Keeps a slice of the output features. Needs the whole input, sends nothing."""

    def __init__(self, full):
        super().__init__()
        keep = my_slice(full.out_features)
        self.weight = nn.Parameter(full.weight.detach()[keep].clone())
        self.bias = None if full.bias is None else nn.Parameter(full.bias.detach()[keep].clone())

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """Keeps a slice of the input features. Its output is a partial sum.

    `leave` is the collective that turns the partial sums into the real output:
    ReduceFromParallel for plain tensor parallelism, ScatterTokens with
    sequence parallelism.
    """

    def __init__(self, full, leave):
        super().__init__()
        keep = my_slice(full.in_features)
        self.leave = leave
        self.weight = nn.Parameter(full.weight.detach()[:, keep].clone())
        self.bias = None if full.bias is None else nn.Parameter(full.bias.detach().clone())

    def forward(self, x):
        out = self.leave.apply(F.linear(x, self.weight))
        return out if self.bias is None else out + self.bias      # the bias is added once, after the sum


def sliced_parameters(model):
    """The weights that were cut up. Everything else is kept whole on every rank."""
    found = []
    for module in model.modules():
        if isinstance(module, ColumnParallelLinear):
            found += [p for p in (module.weight, module.bias) if p is not None]
        if isinstance(module, RowParallelLinear):
            found.append(module.weight)
    return found
