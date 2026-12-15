"""One transformer block, whole and tensor-parallel, with the same weights."""
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from layers import ColumnParallelLinear, RowParallelLinear


class Block(nn.Module):
    """The ordinary block. Every weight lives on one GPU."""

    def __init__(self, dim, heads, ffn):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.ln2 = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, ffn)
        self.down = nn.Linear(ffn, dim)

    def attention(self, x):
        b, t, _ = x.shape
        split = lambda z: z.view(b, t, self.heads, -1).transpose(1, 2)
        mixed = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(x)), split(self.v(x)),
                                               is_causal=True)
        return self.o(mixed.transpose(1, 2).reshape(b, t, -1))

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class TensorParallelBlock(Block):
    """The same block holding 1/N of each big matrix.

    Only the constructor changes. Q, K, V and the up projection are split by
    columns. The output projection and the down projection are split by rows.
    The layer norms are small and stay whole on every rank.
    """

    def __init__(self, whole):
        nn.Module.__init__(self)
        self.heads = whole.heads // dist.get_world_size()        # whole heads per rank
        self.ln1, self.ln2 = whole.ln1, whole.ln2
        self.q = ColumnParallelLinear(whole.q)
        self.k = ColumnParallelLinear(whole.k)
        self.v = ColumnParallelLinear(whole.v)
        self.o = RowParallelLinear(whole.o)                      # all-reduce 1
        self.up = ColumnParallelLinear(whole.up)
        self.down = RowParallelLinear(whole.down)                # all-reduce 2


def count(module):
    return sum(p.numel() for p in module.parameters())
