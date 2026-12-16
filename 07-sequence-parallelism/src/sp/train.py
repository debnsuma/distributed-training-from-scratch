"""Train the model split across the ranks you launch. usage: train.py tp|sp [tokens]"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import tp_sp
import vanilla_tp
from config import BATCH, STEPS, TOKENS, WARMUP
from model import GPT, make_batch

MODE = sys.argv[1]
tokens = int(sys.argv[2]) if len(sys.argv) > 2 else TOKENS
strategy = {"tp": vanilla_tp, "sp": tp_sp}[MODE]
NAMES = {"tp": "tensor parallel", "sp": "tensor + sequence parallel"}

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

# Build the whole model on the CPU, the same on every rank, then keep this rank's slices.
torch.manual_seed(0)
model = strategy.split(GPT()).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
torch.manual_seed(strategy.dropout_seed(rank))


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def step(batch):
    """One training step. Returns the loss and the seconds spent in forward, backward and update."""
    marks = [now()]
    loss = model(batch)
    marks.append(now())
    strategy.backward(model, loss)
    marks.append(now())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    marks.append(now())
    return strategy.total(loss), [later - earlier for earlier, later in zip(marks, marks[1:])]


# Warm up first, so the optimizer's own state exists before memory is measured.
losses, phases = [], []
for i in range(WARMUP):
    losses.append(step(make_batch(i, tokens))[0])

# What the GPU holds between steps is weights and optimizer state. Whatever a
# step adds on top of that is activations and gradients.
resting = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
for i in range(WARMUP, STEPS):
    loss, seconds = step(make_batch(i, tokens))
    losses.append(loss)
    phases.append(seconds)

gb = lambda n: n / 2**30
memory = torch.tensor([gb(resting), gb(torch.cuda.max_memory_allocated() - resting),
                       gb(torch.cuda.max_memory_allocated())], device="cuda")
dist.all_reduce(memory, op=dist.ReduceOp.MAX)           # the busiest GPU decides whether the job fits
resting_gb, working_gb, peak_gb = memory.tolist()

if rank == 0:
    forward, backward, update = (1000 * sum(col) / len(col) for col in zip(*phases))
    step_ms = forward + backward + update
    with open(f"{MODE}-{world}-{tokens}.json", "w") as f:
        json.dump({"mode": MODE, "gpus": world, "tokens": tokens,
                   "resting_gb": resting_gb, "working_gb": working_gb, "peak_gb": peak_gb,
                   "forward_ms": forward, "backward_ms": backward, "update_ms": update,
                   "step_ms": step_ms, "tokens_per_s": BATCH * tokens / (step_ms / 1000),
                   "losses": losses}, f)
    print(f"{NAMES[MODE]}, {world} GPUs, {tokens} tokens: {working_gb:.2f} GB of activations on top of "
          f"{resting_gb:.2f} GB at rest, {step_ms:.0f} ms per step, loss {losses[0]:.2f} -> {losses[-1]:.2f}")
dist.destroy_process_group()
