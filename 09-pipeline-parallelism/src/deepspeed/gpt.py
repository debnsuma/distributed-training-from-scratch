"""A GPT-2 style model written as a flat list of layers, which is the form DeepSpeed's pipeline needs.

Every layer takes one tensor and returns one tensor, so the list can be cut
between any two layers and each piece placed on a different GPU.
"""
import torch
import torch.nn.functional as F
from torch import nn

BLOCKS, HIDDEN, HEADS, VOCAB, CONTEXT = 48, 1536, 24, 32000, 1024
SEQUENCES = 2                 # sequences in one microbatch
SAMPLES = 2048                # made-up sequences in the dataset


class Embed(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(VOCAB, HIDDEN)
        self.position = nn.Embedding(CONTEXT, HIDDEN)

    def forward(self, tokens):
        return self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN)
        self.qkv, self.out = nn.Linear(HIDDEN, 3 * HIDDEN), nn.Linear(HIDDEN, HIDDEN)
        self.up, self.down = nn.Linear(HIDDEN, 4 * HIDDEN), nn.Linear(4 * HIDDEN, HIDDEN)

    def forward(self, x):
        batch, tokens, _ = x.shape
        q, k, v = (t.view(batch, tokens, HEADS, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, tokens, HIDDEN))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.logits = nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, VOCAB, bias=False)

    def forward(self, x):
        return self.logits(self.norm(x))


def layers():
    """The model as a list: the embedding, the blocks, the head."""
    torch.manual_seed(0)
    return [Embed(), *[Block() for _ in range(BLOCKS)], Head()]


def loss(logits, targets):
    return F.cross_entropy(logits.float().reshape(-1, VOCAB), targets.reshape(-1))


class Tokens(torch.utils.data.Dataset):
    """Made-up token sequences. Each item is the inputs and the same tokens moved one place on."""

    def __init__(self):
        seed = torch.Generator().manual_seed(0)
        self.data = torch.randint(VOCAB, (SAMPLES, CONTEXT + 1), generator=seed)

    def __len__(self):
        return SAMPLES

    def __getitem__(self, index):
        return self.data[index, :-1], self.data[index, 1:]
