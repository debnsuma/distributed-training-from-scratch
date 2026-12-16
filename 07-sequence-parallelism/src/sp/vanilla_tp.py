"""Plain tensor parallelism: the baseline.

Every rank holds a slice of the six big matrices in a block. Between those
matrices, every rank holds the full activation: every token, at full width.
"""
import torch.distributed as dist
import torch.nn as nn
from layers import ColumnParallelLinear, CopyToParallel, ReduceFromParallel, RowParallelLinear
from model import Block


class TensorParallelBlock(Block):
    """A block holding 1/N of each big matrix.

    `enter` is applied where an activation goes into the split layers, and
    `leave` where it comes out. Here entering costs nothing going forward,
    because every rank already has the whole activation, and leaving is an
    all-reduce.
    """

    enter, leave = CopyToParallel, ReduceFromParallel

    def __init__(self, whole):
        nn.Module.__init__(self)
        self.heads = whole.heads // dist.get_world_size()        # whole heads per rank
        self.ln1, self.ln2, self.drop = whole.ln1, whole.ln2, whole.drop
        self.weigh, self.gelu = whole.weigh, whole.gelu
        self.q = ColumnParallelLinear(whole.q)
        self.k = ColumnParallelLinear(whole.k)
        self.v = ColumnParallelLinear(whole.v)
        self.o = RowParallelLinear(whole.o, self.leave)
        self.up = ColumnParallelLinear(whole.up)
        self.down = RowParallelLinear(whole.down, self.leave)

    def forward(self, x):
        # Layer norm, dropout and the residual additions sit outside the split layers.
        attended = self.attention(self.enter.apply(self.ln1(x)))
        x = x + self.drop(attended)
        expanded = self.up(self.enter.apply(self.ln2(x)))
        return x + self.drop(self.down(self.gelu(expanded)))


def split(model):
    """Swap every block for its tensor-parallel version. Embeddings and the head stay whole."""
    model.blocks = nn.ModuleList(TensorParallelBlock(block) for block in model.blocks)
    return model


def backward(model, loss):
    """Every rank computed the loss of the whole batch, so there is nothing to add."""
    loss.backward()


def total(loss):
    return loss.item()


def dropout_seed(rank):
    """Every rank holds a copy of the same activation, so every rank must drop the same entries."""
    return 1
