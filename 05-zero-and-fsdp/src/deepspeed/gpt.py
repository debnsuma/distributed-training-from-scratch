"""A GPT with about a billion parameters and a synthetic counting task. Nothing to download."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, CONTEXT, BATCH = 8192, 256, 4


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, 4 * dim)
        self.down = nn.Linear(4 * dim, dim)

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(mixed.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, dim=2048, layers=20, heads=16):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, dim)
        self.position = nn.Embedding(CONTEXT, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, VOCAB)

    def logits(self, inputs):
        x = self.embed(inputs) + self.position.weight[: inputs.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln(x))

    def forward(self, tokens):
        """The training loss: predict every token from the ones before it."""
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        return F.cross_entropy(self.logits(inputs).float().flatten(0, 1), targets.flatten())


def make_batch(seed):
    """Sequences that count upward from a random start."""
    g = torch.Generator().manual_seed(seed)
    start = torch.randint(0, VOCAB, (BATCH, 1), generator=g)
    return ((start + torch.arange(CONTEXT)) % VOCAB).cuda()
