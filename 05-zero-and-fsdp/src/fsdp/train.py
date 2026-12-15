"""Train the GPT under DDP or FSDP. usage: train.py ddp|fsdp|fsdp_keep"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist
from gpt import GPT, make_batch
from torch.distributed.fsdp import fully_shard
from torch.nn.parallel import DistributedDataParallel

MODE = sys.argv[1]
STEPS, WARMUP = 30, 5

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

torch.manual_seed(0)
model = GPT().cuda()
total = sum(p.numel() for p in model.parameters())

if MODE == "ddp":
    model = DistributedDataParallel(model)
    local = total
else:
    free_after_forward = MODE == "fsdp"
    for block in model.blocks:
        fully_shard(block, reshard_after_forward=free_after_forward)     # one unit per block
    fully_shard(model, reshard_after_forward=free_after_forward)         # embeddings and head
    local = sum(p.to_local().numel() for p in model.parameters())        # what this rank stores

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

losses, times = [], []
for step in range(STEPS):
    tokens = make_batch(seed=step * world + rank)
    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(tokens)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    times.append(time.perf_counter() - start)
    losses.append(loss.item())

peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**30], device="cuda")
dist.all_reduce(peak, op=dist.ReduceOp.MAX)

if rank == 0:
    timed = times[WARMUP:]
    step_ms = 1000 * sum(timed) / len(timed)
    with open(f"{MODE}.json", "w") as f:
        json.dump({"mode": MODE, "gpus": world, "params": total, "params_on_this_gpu": local,
                   "peak_gb": peak.item(), "step_ms": step_ms, "losses": losses}, f)
    print(f"{MODE} on {world} GPUs: {local / 1e6:.0f}M of {total / 1e6:.0f}M weights stored per GPU, "
          f"peak {peak.item():.1f} GB, {step_ms:.0f} ms per step")

dist.destroy_process_group()
