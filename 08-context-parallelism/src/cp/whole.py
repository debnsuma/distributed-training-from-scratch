"""Causal attention over a whole sequence on one GPU: what context parallelism replaces. usage: whole.py 16384"""
import sys

import cp

tokens = int(sys.argv[1])
rank, world = cp.join()
assert world == 1, "run this one with a single rank"
result = {"mode": "whole", "gpus": 1, "tokens": tokens, "scores": [tokens, tokens],
          "score_gb": cp.score_gb(tokens, tokens)}

# ============================================================
# Ask before allocating: the score table is tokens by tokens
# ============================================================
if not cp.everyone_fits(tokens, tokens):
    cp.report(f"whole-{tokens}", {**result, "status": "does not fit"},
              f"one GPU, {tokens:,} tokens: the {tokens:,} x {tokens:,} score table needs "
              f"{result['score_gb']:.0f} GB and does not fit")
    sys.exit()

q, k, v = cp.chunk(0, 1, tokens)
where = cp.positions(0, 1, tokens, "contiguous")


def attend():
    state = cp.start(q)
    cp.absorb(state, q, k, v, where, where)               # one block: every key at once
    return cp.finish(state)


out, seconds = cp.timed(attend)
result |= {"status": "ran", "peak_gb": cp.peak_gb(), "ms": 1000 * seconds,
           "error": cp.error(out, rank, world, tokens, "contiguous")}
cp.report(f"whole-{tokens}", result,
          f"one GPU, {tokens:,} tokens: score table {tokens:,} x {tokens:,}, "
          f"peak {result['peak_gb']:.2f} GB, {result['ms']:.1f} ms")
