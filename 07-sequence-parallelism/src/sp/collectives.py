"""An all-reduce is a reduce-scatter followed by an all-gather. Check it on numbers you can add."""
import os

import torch
import torch.distributed as dist
from layers import all_gather_tokens, all_reduce, reduce_scatter_tokens

TOKENS, HIDDEN = 4, 2

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
assert world == 2, "this example is written for exactly 2 ranks"


def show(title, mine):
    """Collect what every rank holds and let rank 0 print it."""
    everyone = [torch.empty_like(mine) for _ in range(world)]
    dist.all_gather(everyone, mine.contiguous())
    if rank == 0:
        print(title)
        for r, held in enumerate(everyone):
            print(f"    rank {r} holds {tuple(held.shape[1:])}: {held[0].int().tolist()}")


# Each rank's partial sum: one row per token, one column per hidden feature.
# Rank 0 holds small numbers and rank 1 holds hundreds, so every sum shows where it came from.
partial = (rank * 99 + 1) * torch.arange(1.0, TOKENS * HIDDEN + 1, device="cuda").view(1, TOKENS, HIDDEN)
show("before: every rank holds a partial sum for all 4 tokens", partial)

# ============================================================
# One step: all-reduce
# ============================================================
summed = all_reduce(partial.clone())
show("\nall-reduce: every rank holds the sum for all 4 tokens", summed)

# ============================================================
# Two steps: reduce-scatter, then all-gather
# ============================================================
scattered = reduce_scatter_tokens(partial.clone())
show("\nreduce-scatter: each rank holds the sum for its own 2 tokens", scattered)

gathered = all_gather_tokens(scattered)
show("\nall-gather: every rank holds the sum for all 4 tokens again", gathered)

assert torch.equal(gathered, summed)
if rank == 0:
    print("\nreduce-scatter then all-gather gave exactly what all-reduce gave")
dist.destroy_process_group()
