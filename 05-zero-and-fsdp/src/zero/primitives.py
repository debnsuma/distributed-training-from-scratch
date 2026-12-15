"""The collectives ZeRO is built from, on vectors small enough to check by hand."""
import os

import torch
import torch.distributed as dist

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()


def report(title, mine):
    """Collect what every rank holds and let rank 0 print it, in rank order."""
    everyone = torch.empty(world * mine.numel(), device="cuda")
    dist.all_gather_into_tensor(everyone, mine)
    if rank != 0:
        return
    print(title)
    for r, held in enumerate(everyone.view(world, -1).int().tolist()):
        print(f"    rank {r} holds {held}")


# Each rank starts with a different gradient: [1, 2, 3, 4], then [10, 20, 30, 40].
size = 2 * world
gradient = torch.arange(1, size + 1, device="cuda").float() * 10**rank
report("start: every rank has its own gradient", gradient)

# all-reduce: everyone ends with the whole sum.
summed = gradient.clone()
dist.all_reduce(summed)
report("all-reduce: every rank has the full sum", summed)

# reduce-scatter: the same sum, but each rank keeps only its own slice of it.
mine = torch.empty(size // world, device="cuda")
dist.reduce_scatter_tensor(mine, gradient)
report("reduce-scatter: every rank has one slice of the sum", mine)

# all-gather: each rank contributes its slice and everyone gets all of them back.
rebuilt = torch.empty(size, device="cuda")
dist.all_gather_into_tensor(rebuilt, mine)
report("all-gather: every rank has every slice again", rebuilt)

assert torch.equal(rebuilt, summed), "reduce-scatter + all-gather must equal all-reduce"
if rank == 0:
    print("reduce-scatter followed by all-gather gave exactly what all-reduce gave")
dist.destroy_process_group()
