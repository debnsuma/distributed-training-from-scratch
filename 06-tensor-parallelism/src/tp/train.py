"""Train the GPT with as many tensor-parallel ranks as you launch. One rank is the plain model."""
import json
import os
import time

import layers
import torch
import torch.distributed as dist
from gpt import BATCH, CONTEXT, GPT, make_batch, tensor_parallel

STEPS, WARMUP = 30, 5

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

torch.manual_seed(0)
model = GPT()                                   # built whole on the CPU, the same on every rank
total = sum(p.numel() for p in model.parameters())
model = tensor_parallel(model).cuda()           # only this rank's slices go to the GPU
local = sum(p.numel() for p in model.parameters())
weights_gb = torch.cuda.memory_allocated() / 2**30
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def step(tokens):
    """One training step. Returns the loss and the seconds spent in forward, backward and update."""
    marks = [now()]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(tokens)
    marks.append(now())
    loss.backward()
    marks.append(now())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    marks.append(now())
    return loss.item(), [later - earlier for earlier, later in zip(marks, marks[1:])]


losses, phases = [], []
for i in range(STEPS):
    loss, seconds = step(make_batch(seed=i))
    losses.append(loss)
    phases.append(seconds)

peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**30], device="cuda")
dist.all_reduce(peak, op=dist.ReduceOp.MAX)

# A few more steps with a stopwatch around every all-reduce.
layers.TIMED = True
start = now()
for i in range(5):
    step(make_batch(seed=STEPS + i))
network_share = layers.network_seconds / (now() - start)

if rank == 0:
    forward, backward, update = (1000 * sum(col) / len(col) for col in zip(*phases[WARMUP:]))
    step_ms = forward + backward + update
    tokens_per_s = BATCH * (CONTEXT - 1) / (step_ms / 1000)
    with open(f"tp{world}.json", "w") as f:
        json.dump({"tp": world, "params": total, "params_on_this_gpu": local,
                   "weights_gb": weights_gb, "peak_gb": peak.item(),
                   "forward_ms": forward, "backward_ms": backward, "update_ms": update,
                   "step_ms": step_ms, "tokens_per_s": tokens_per_s,
                   "network_share": network_share, "losses": losses}, f)
    print(f"TP={world}: {local / 1e6:.0f}M of {total / 1e6:.0f}M weights per GPU, peak {peak.item():.1f} GB, "
          f"{step_ms:.0f} ms per step (forward {forward:.0f}, backward {backward:.0f}, update {update:.0f}), "
          f"{network_share:.0%} of the step inside all-reduce, loss {losses[0]:.2f} -> {losses[-1]:.2f}")
dist.destroy_process_group()
