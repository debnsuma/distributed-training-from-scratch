"""The mixture-of-experts layer on one GPU: every expert and every token in one place.

It plays the part of several ranks in turn, so its answer can be compared
with the expert-parallel run piece by piece.

usage: whole.py tiny 4        (the size, then how many ranks the batch would be shared between)
"""
import sys

import ep
import torch

size, world = sys.argv[1], int(sys.argv[2])
hidden, inner, experts, batch = ep.SIZES[size]
router = ep.router(size)
weights = [ep.expert(e, size) for e in range(experts)]
torch.cuda.reset_peak_memory_stats()


def layer(x):
    """Route every token, run each expert on the visits that chose it, and mix the answers."""
    chosen, share = ep.route(x, router)
    token = torch.arange(len(x), device="cuda").repeat_interleave(ep.TOP_K)   # one visit per (token, expert)
    wanted = chosen.flatten()
    visitors = x[token]
    answers = torch.zeros_like(visitors)
    for e in range(experts):
        rows = (wanted == e).nonzero().squeeze(1)
        answers[rows] = ep.run_expert(weights[e], visitors[rows])
    return torch.zeros_like(x).index_add(0, token, share.flatten()[:, None] * answers)


shards = [ep.tokens_of(r, world, size) for r in range(world)]    # the batch, in the pieces the ranks would hold
with torch.no_grad():                                      # the first run pays for start-up, so it is not timed
    layer(shards[0])
torch.cuda.reset_peak_memory_stats()
begin = ep.now()
with torch.no_grad():
    for x in shards:
        layer(x)
seconds = ep.now() - begin
peak = torch.cuda.max_memory_allocated() / 2**30

# ============================================================
# Once more with gradients, so that the expert-parallel run has something to compare with
# ============================================================
outputs = [layer(x) for x in shards]
sum(out.pow(2).sum() for out in outputs).backward()        # a made-up loss

result = {"mode": "whole", "size": size, "gpus": 1, "experts": experts, "tokens": batch,
          "expert_gb": experts * 2 * hidden * inner * ep.FLOAT_BYTES / 2**30,
          "peak_gb": peak, "ms": 1000 * seconds,
          "output": [out.double().pow(2).sum().item() for out in outputs],
          "expert_gradient": [sum(w.grad.double().pow(2).sum().item() for w in pair) for pair in weights],
          "router_gradient": router[0].grad.double().pow(2).sum().item()}
ep.save(f"whole-{size}-{world}", result,
        f"one GPU, {experts} experts, {batch:,} tokens: the experts take {result['expert_gb']:.2f} GB, "
        f"peak {result['peak_gb']:.2f} GB, {result['ms']:.1f} ms")
