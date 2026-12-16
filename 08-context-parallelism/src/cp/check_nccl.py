"""Before anything else: can the GPUs talk to each other? Every rank adds its number to a shared sum."""
import os

import torch
import torch.distributed as dist

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

mine = torch.tensor([rank + 1.0], device="cuda")
dist.all_reduce(mine)                                   # afterwards every rank holds 1 + 2 + ... + world

expected = world * (world + 1) / 2
assert mine.item() == expected
print(f"rank {rank}: the sum is {mine.item():.0f}, expected {expected:.0f}", flush=True)
dist.destroy_process_group()
