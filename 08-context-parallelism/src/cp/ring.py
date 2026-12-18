"""Context parallelism with ring attention: keys and values travel round a ring, one block at a time.

usage: ring.py 16384 [contiguous|zigzag]
"""
import sys

import cp
import torch

tokens = int(sys.argv[1])
layout = sys.argv[2] if len(sys.argv) > 2 else "contiguous"
rank, world = cp.join()
left, right = (rank - 1) % world, (rank + 1) % world
mine = tokens // world
name = f"ring-{world}-{tokens}-{layout}"
result = {"mode": "ring", "gpus": world, "tokens": tokens, "layout": layout,
          "scores": [mine, mine], "score_gb": cp.score_gb(mine, mine)}

# ============================================================
# Ask before allocating: the largest thing is one block of scores
# ============================================================
if not cp.everyone_fits(mine, mine):
    cp.report(name, {**result, "status": "does not fit"},
              f"ring on {world} GPUs, {tokens:,} tokens: a {mine:,} x {mine:,} score block does not fit")
    sys.exit()

q, k, v = cp.chunk(rank, world, tokens)
where = [cp.positions(r, world, tokens, layout) for r in range(world)]
cp.shake_hands(left, right)


def attend():
    """One trip round the ring. Returns the output, the scores computed, and the seconds spent computing."""
    state = cp.start(q)
    holding = torch.stack([k, v])                 # the block in my hands: my own, to begin with
    arriving = torch.empty_like(holding)
    work, busy = 0, 0.0

    for step in range(world):
        owner = (rank - step) % world             # whose keys and values I am holding now
        last = step == world - 1
        if not last:                              # pass this block on and collect the next, without waiting
            sending, receiving = cp.exchange(holding, arriving, left, right)

        begin = cp.now()                          # meanwhile, use the block I have
        work += cp.absorb(state, q, *holding, where[rank], where[owner])
        busy += cp.now() - begin

        if not last:
            sending.wait()
            receiving.wait()
            holding, arriving = arriving, holding
    return cp.finish(state), work, busy


(out, work, busy), seconds = cp.timed(attend)
result |= {"status": "ran", "peak_gb": cp.peak_gb(), "ms": 1000 * seconds,
           "work": cp.from_every_rank(work), "busy_ms": cp.from_every_rank(1000 * busy),
           "error": cp.error(out, rank, world, tokens, layout)}
checked = "" if result["error"] is None else f", largest difference from ordinary attention {result['error']:.1e}"
cp.report(name, result,
          f"ring on {world} GPUs, {tokens:,} tokens, {layout}: score block {mine:,} x {mine:,}, "
          f"peak {result['peak_gb']:.2f} GB, {result['ms']:.1f} ms{checked}")
