"""A GPT built from Block, and the same GPT with every block tensor-parallel."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from block import Block, TensorParallelBlock

VOCAB, CONTEXT, BATCH = 8192, 256, 4
DIM, LAYERS, HEADS = 2048, 20, 16


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.position = nn.Embedding(CONTEXT, DIM)
        self.blocks = nn.ModuleList(Block(DIM, HEADS, 4 * DIM) for _ in range(LAYERS))
        self.ln = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, VOCAB)

    def forward(self, tokens):
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        x = self.embed(inputs) + self.position.weight[: inputs.shape[1]]
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln(x))
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())


def tensor_parallel(model):
    """Swap every block for its split version. Embeddings and the head stay whole."""
    model.blocks = nn.ModuleList(TensorParallelBlock(block) for block in model.blocks)
    return model


def make_batch(seed):
    """Sequences that count upward. Every rank gets the same batch: TP splits the model, not the data."""
    g = torch.Generator().manual_seed(seed)
    start = torch.randint(0, VOCAB, (BATCH, 1), generator=g)
    return ((start + torch.arange(CONTEXT)) % VOCAB).cuda()
