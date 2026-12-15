"""A model with the shape of a 72B-parameter LLM, built one tensor-parallel slice at a time.

The weights are random. Nothing here depends on what the model says, only on
how much memory it takes and how long a forward pass lasts, and both of those
are set by the shapes. Building it from shapes means nothing is downloaded,
and no rank ever has to hold more than its own slice.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F

# The shape of Qwen2.5-72B: 80 layers, grouped-query attention, a gated feed-forward.
LAYERS, DIM, HEADS, KV_HEADS, FFN, VOCAB = 80, 8192, 64, 8, 29568, 152064
HEAD_DIM = DIM // HEADS
BYTES = 2                                        # bf16


def parameters():
    attention = DIM * DIM * 2 + DIM * KV_HEADS * HEAD_DIM * 2      # q and o, then k and v
    return LAYERS * (attention + 3 * DIM * FFN) + VOCAB * DIM


def weight(rows, cols):
    return torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * rows**-0.5


def norm(x):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)


class Layer:
    """One transformer layer holding 1/tp of every large matrix."""

    def __init__(self, tp):
        self.heads, self.kv_heads = HEADS // tp, KV_HEADS // tp          # whole heads per rank
        self.q = weight(DIM, self.heads * HEAD_DIM)                      # split by columns
        self.k = weight(DIM, self.kv_heads * HEAD_DIM)
        self.v = weight(DIM, self.kv_heads * HEAD_DIM)
        self.o = weight(self.heads * HEAD_DIM, DIM)                      # split by rows
        self.gate = weight(DIM, FFN // tp)                               # split by columns
        self.up = weight(DIM, FFN // tp)
        self.down = weight(FFN // tp, DIM)                               # split by rows

    def __call__(self, x, group):
        b, t, _ = x.shape
        h = norm(x)
        heads = lambda z, n: z.view(b, t, n, HEAD_DIM).transpose(1, 2)
        q, k, v = heads(h @ self.q, self.heads), heads(h @ self.k, self.kv_heads), heads(h @ self.v, self.kv_heads)

        share = HEADS // KV_HEADS                                        # query heads per key head
        mixed = F.scaled_dot_product_attention(q, k.repeat_interleave(share, 1),
                                               v.repeat_interleave(share, 1), is_causal=True)
        partial = mixed.transpose(1, 2).reshape(b, t, -1) @ self.o
        dist.all_reduce(partial, group=group)                            # all-reduce 1
        x = x + partial

        h = norm(x)
        partial = (F.silu(h @ self.gate) * (h @ self.up)) @ self.down
        dist.all_reduce(partial, group=group)                            # all-reduce 2
        return x + partial, (k, v)                                       # k and v are this rank's cache


class Model:
    def __init__(self, tp):
        self.embed = weight(VOCAB, DIM)                                  # small enough to keep whole
        self.layers = [Layer(tp) for _ in range(LAYERS)]

    @torch.no_grad()
    def prefill(self, tokens, group, keep_cache=False):
        """Run a prompt through every layer. Returns the next-token logits and the KV cache."""
        x = self.embed[tokens]
        cache = []
        for layer in self.layers:
            x, kv = layer(x, group)
            if keep_cache:
                cache.append(kv)
        return norm(x[:, -1]) @ self.embed.T, cache


def cache_gb(batch, tokens, tp):
    """KV cache one rank holds for a batch: keys and values, every layer, its share of the heads."""
    return 2 * LAYERS * (KV_HEADS // tp) * HEAD_DIM * tokens * batch * BYTES / 2**30
