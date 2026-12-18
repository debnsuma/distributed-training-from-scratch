"""Context parallelism, the simple way: every rank collects all the keys and values, then attends.

usage: gather.py 16384 [contiguous|zigzag]
"""
import sys

import cp
import torch
import torch.distributed as dist

tokens = int(sys.argv[1])
layout = sys.argv[2] if len(sys.argv) > 2 else "contiguous"
rank, world = cp.join()
mine = tokens // world
name = f"gather-{world}-{tokens}-{layout}"
result = {"mode": "gather", "gpus": world, "tokens": tokens, "layout": layout,
          "scores": [mine, tokens], "score_gb": cp.score_gb(mine, tokens)}

# ============================================================
# Ask before allocating: each rank scores its own queries against every key
# ============================================================
if not cp.everyone_fits(mine, tokens):
    cp.report(name, {**result, "status": "does not fit"},
              f"all-gather on {world} GPUs, {tokens:,} tokens: the {mine:,} x {tokens:,} score block needs "
              f"{result['score_gb']:.0f} GB and does not fit")
    sys.exit()

q, k, v = cp.chunk(rank, world, tokens)
my_pos = cp.positions(rank, world, tokens, layout)
all_pos = torch.cat([cp.positions(r, world, tokens, layout) for r in range(world)])
in_order = all_pos.argsort()                              # the gathered tokens, put back in sequence order


def gather(piece):
    """Every rank's piece of the sequence, joined along the token dimension."""
    pieces = torch.empty(world, *piece.shape, device="cuda")
    dist.all_gather_into_tensor(pieces.flatten(0, 1), piece)
    return pieces.movedim(0, -3).flatten(-3, -2)[..., in_order, :]


def attend():
    keys, values = gather(k), gather(v)                   # the only communication
    state = cp.start(q)
    work = cp.absorb(state, q, keys, values, my_pos, all_pos[in_order])
    return cp.finish(state), work


(out, work), seconds = cp.timed(attend)
result |= {"status": "ran", "peak_gb": cp.peak_gb(), "ms": 1000 * seconds,
           "work": cp.from_every_rank(work), "error": cp.error(out, rank, world, tokens, layout)}
checked = "" if result["error"] is None else f", largest difference from ordinary attention {result['error']:.1e}"
cp.report(name, result,
          f"all-gather on {world} GPUs, {tokens:,} tokens, {layout}: score block {mine:,} x {tokens:,}, "
          f"peak {result['peak_gb']:.2f} GB, {result['ms']:.1f} ms{checked}")
