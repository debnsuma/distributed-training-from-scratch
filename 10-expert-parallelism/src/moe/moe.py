"""A small language model in two versions: a dense one, and one whose feed-forward layers are mixtures of experts."""
import math

import torch
import torch.nn.functional as F
from torch import nn

LAYERS, HEADS, HIDDEN, CONTEXT = 6, 6, 384, 128
EXPERTS, TOP_K = 4, 2         # experts in each layer, and how many of them a token visits
VOCAB, TOPICS, CHOICES = 512, 4, 4
ODDS = torch.tensor([0.4, 0.3, 0.2, 0.1])        # how likely each of a token's possible next tokens is
BEST_LOSS = -(ODDS * ODDS.log()).sum().item()    # no model can do better than this on the made-up text


# ============================================================
# Made-up text with four topics
# ============================================================

def text(sequences, seed):
    """Token sequences on four topics. Returns the tokens and the topic of each sequence.

    Every topic has its own rule for which tokens may follow which. A sequence
    opens with a token that names its topic, then follows that topic's rule.
    """
    rules = torch.randint(TOPICS, VOCAB, (TOPICS, VOCAB, CHOICES), generator=torch.Generator().manual_seed(0))
    draw = torch.Generator().manual_seed(seed)
    topic = torch.randint(TOPICS, (sequences,), generator=draw)
    tokens = torch.empty(sequences, CONTEXT + 1, dtype=torch.long)
    tokens[:, 0] = topic
    for position in range(CONTEXT):
        pick = torch.multinomial(ODDS, sequences, replacement=True, generator=draw)
        tokens[:, position + 1] = rules[topic, tokens[:, position], pick]
    return tokens.cuda(), topic.cuda()


# ============================================================
# The parts both models share
# ============================================================

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.out = nn.Linear(HIDDEN, 3 * HIDDEN), nn.Linear(HIDDEN, HIDDEN)

    def forward(self, x):
        batch, tokens, _ = x.shape
        q, k, v = (t.view(batch, tokens, HEADS, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(mixed.transpose(1, 2).reshape(batch, tokens, HIDDEN))


class FeedForward(nn.Module):
    """The dense model has one of these per layer. In the other model, each expert is one of these."""

    def __init__(self):
        super().__init__()
        self.up, self.down = nn.Linear(HIDDEN, 4 * HIDDEN), nn.Linear(4 * HIDDEN, HIDDEN)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


# ============================================================
# The mixture of experts
# ============================================================

class Experts(nn.Module):
    """Several feed-forward networks and a router that sends each token to TOP_K of them."""

    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList(FeedForward() for _ in range(EXPERTS))
        self.router = nn.Linear(HIDDEN, EXPERTS, bias=False)

    def forward(self, x):
        flat = x.reshape(-1, HIDDEN)                       # one row per token
        scores = self.router(flat)
        best, chosen = scores.topk(TOP_K, dim=-1)
        share = best.softmax(dim=-1)                       # shares add up to 1 over the chosen experts only

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (chosen == e).nonzero(as_tuple=True)
            out = out.index_add(0, token, share[token, slot, None] * expert(flat[token]))

        # The balance penalty: it is smallest when every expert gets the same share of the tokens.
        visits = F.one_hot(chosen, EXPERTS).sum(dim=1).float().mean(dim=0) / TOP_K
        likely = scores.softmax(dim=-1).mean(dim=0)
        self.penalty = EXPERTS * (visits * likely).sum()
        self.chosen = chosen.view(*x.shape[:2], TOP_K)     # kept so that a script can see who went where
        return out.view_as(x)


class Block(nn.Module):
    def __init__(self, mixture):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN)
        self.attention = Attention()
        self.feed_forward = Experts() if mixture else FeedForward()

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class LanguageModel(nn.Module):
    def __init__(self, mixture, balance=0.01):
        super().__init__()
        self.mixture, self.balance = mixture, balance
        self.token, self.position = nn.Embedding(VOCAB, HIDDEN), nn.Embedding(CONTEXT, HIDDEN)
        self.blocks = nn.ModuleList(Block(mixture) for _ in range(LAYERS))
        self.norm, self.logits = nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, VOCAB, bias=False)

    def forward(self, tokens):
        """Returns the loss of predicting each next token, and the balance penalty (zero for the dense model)."""
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        x = self.token(inputs) + self.position(torch.arange(inputs.shape[1], device=inputs.device))
        for block in self.blocks:
            x = block(x)
        loss = F.cross_entropy(self.logits(self.norm(x)).reshape(-1, VOCAB), targets.reshape(-1))
        penalty = sum(b.feed_forward.penalty for b in self.blocks) / LAYERS if self.mixture else torch.zeros(())
        return loss, penalty


def count(model):
    """Weights in the model, and how many of them one token passes through."""
    total = sum(p.numel() for p in model.parameters())
    if not model.mixture:
        return total, total
    one_expert = sum(p.numel() for p in model.blocks[0].feed_forward.experts[0].parameters())
    return total, total - LAYERS * (EXPERTS - TOP_K) * one_expert


def perplexity(loss):
    return math.exp(loss)
