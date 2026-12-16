"""An ordinary GPT. Nothing here knows about more than one GPU."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import BATCH, DIM, DROPOUT, FFN, HEADS, LAYERS, MAX_TOKENS, TOKENS, VOCAB


class Block(nn.Module):
    """One transformer block: attention, then a feed-forward network."""

    def __init__(self, dim=DIM, heads=HEADS, ffn=FFN):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.weigh = nn.Softmax(dim=-1)
        self.o = nn.Linear(dim, dim, bias=False)
        self.ln2 = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, ffn)
        self.gelu = nn.GELU()
        self.down = nn.Linear(ffn, dim)
        self.drop = nn.Dropout(DROPOUT)

    def attention(self, x):
        b, t, _ = x.shape
        heads = lambda z: z.view(b, t, self.heads, -1).transpose(1, 2)
        q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(x))

        # One score for every pair of tokens: a (tokens x tokens) table per head.
        scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
        future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        mixed = self.weigh(scores.masked_fill(future, float("-inf"))) @ v
        return self.o(mixed.transpose(1, 2).reshape(b, t, -1))

    def forward(self, x):
        x = x + self.drop(self.attention(self.ln1(x)))
        return x + self.drop(self.down(self.gelu(self.up(self.ln2(x)))))


def all_tokens(x):
    return x


class GPT(nn.Module):
    def __init__(self, layers=LAYERS):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.position = nn.Embedding(MAX_TOKENS, DIM)
        self.blocks = nn.ModuleList(Block() for _ in range(layers))
        self.ln = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, VOCAB)
        self.keep = all_tokens              # which tokens this GPU works on outside the blocks

    def forward(self, tokens):
        """The training loss: predict every token from the ones before it."""
        inputs, targets = self.keep(tokens[:, :-1]), self.keep(tokens[:, 1:])
        places = self.keep(torch.arange(tokens.shape[1] - 1, device=tokens.device)[None])
        x = self.embed(inputs) + self.position(places)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln(x))
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())


def make_batch(seed, tokens=TOKENS):
    """Sequences that count upward. Every rank gets the same batch: the model is split, not the data."""
    g = torch.Generator().manual_seed(seed)
    start = torch.randint(0, VOCAB, (BATCH, 1), generator=g)
    return ((start + torch.arange(tokens + 1)) % VOCAB).cuda()
