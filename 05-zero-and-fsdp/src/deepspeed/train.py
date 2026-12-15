"""Train the GPT under DeepSpeed. The config file decides the ZeRO stage.

usage: train.py --deepspeed_config configs/zero2.json [--steps 30] [--lr 1e-4] [--save trained]
"""
import argparse
import json
import logging
import os
import time
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
from deepspeed.utils import logger
from gpt import BATCH, CONTEXT, GPT, make_batch

WARMUP = 5                                      # steps left out of the timing

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=30)
parser.add_argument("--save", default=None, help="folder to write the trained weights to")
parser.add_argument("--local_rank", type=int,                  # the deepspeed launcher passes it,
                    default=int(os.environ.get("LOCAL_RANK", 0)))  # torchrun sets the variable
parser = deepspeed.add_config_arguments(parser)                # adds --deepspeed_config
args = parser.parse_args()
name = args.save or Path(args.deepspeed_config).stem

logger.setLevel(logging.WARNING)                # DeepSpeed is chatty at INFO
torch.cuda.set_device(args.local_rank)
deepspeed.init_distributed()
rank, world = dist.get_rank(), dist.get_world_size()

torch.manual_seed(0)
model = GPT()
engine, *_ = deepspeed.initialize(args=args, model=model, model_parameters=model.parameters())
stage = engine.zero_optimization_stage()

losses, times = [], []
for step in range(args.steps):
    tokens = make_batch(seed=step * world + rank)
    torch.cuda.synchronize()
    start = time.perf_counter()

    loss = engine(tokens)                       # was: loss = model(tokens)
    engine.backward(loss)                       # was: loss.backward()
    engine.step()                               # was: optimizer.step()

    torch.cuda.synchronize()
    times.append(time.perf_counter() - start)
    losses.append(loss.item())

# The busiest GPU is the one that decides whether the job fits.
peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**30], device="cuda")
dist.all_reduce(peak, op=dist.ReduceOp.MAX)

if args.save and stage == 3:
    # No rank holds the whole model, so DeepSpeed gathers the shards before writing.
    engine.save_16bit_model(args.save, "model.pt")
elif args.save and rank == 0:
    os.makedirs(args.save, exist_ok=True)
    torch.save(engine.module.state_dict(), f"{args.save}/model.pt")

if rank == 0:
    timed = times[WARMUP:]
    step_s = sum(timed) / len(timed)
    tokens_per_s = world * BATCH * (CONTEXT - 1) / step_s
    with open(f"{name}.json", "w") as f:
        json.dump({"config": name, "stage": stage, "gpus": world,
                   "params": sum(p.numel() for p in model.parameters()),
                   "peak_gb": peak.item(), "step_ms": 1000 * step_s,
                   "tokens_per_s": tokens_per_s, "losses": losses}, f)
    print(f"{name}: stage {stage} on {world} GPUs, peak {peak.item():.1f} GB per GPU, "
          f"{1000 * step_s:.0f} ms per step, {tokens_per_s:,.0f} tokens per second, "
          f"loss {losses[0]:.2f} -> {losses[-1]:.2f}")

engine.destroy()
dist.destroy_process_group()
