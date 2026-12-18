"""Train the GPT as a DeepSpeed pipeline: one stage per GPU. The config file sets the microbatches.

usage: train.py --deepspeed_config configs/pp_m16.json [--steps 8]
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
from deepspeed.pipe import PipelineModule
from deepspeed.utils import RepeatingLoader, logger
from gpt import CONTEXT, Tokens, layers, loss

WARMUP = 2                                      # steps left out of the timing

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=8)
parser.add_argument("--local_rank", type=int,                  # the deepspeed launcher passes it,
                    default=int(os.environ.get("LOCAL_RANK", 0)))  # torchrun sets the variable
parser = deepspeed.add_config_arguments(parser)                # adds --deepspeed_config
args = parser.parse_args()
config = Path(args.deepspeed_config).stem

logger.setLevel(logging.WARNING)                # DeepSpeed is chatty at INFO
torch.cuda.set_device(args.local_rank)
deepspeed.init_distributed()
rank, stages = dist.get_rank(), dist.get_world_size()
name = f"{config}-{stages}"

# The whole change from ordinary training: hand DeepSpeed the list of layers and say how many stages.
model = PipelineModule(layers=layers(), loss_fn=loss, num_stages=stages,
                       partition_method="parameters",          # give every stage about the same number of weights
                       activation_checkpoint_interval=0)
engine, _, loader, _ = deepspeed.initialize(args=args, model=model,
                                            model_parameters=[p for p in model.parameters()],
                                            training_data=Tokens())
data = iter(RepeatingLoader(loader))
microbatches = engine.gradient_accumulation_steps()

losses, times = [], []
for step in range(args.steps):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = engine.train_batch(data_iter=data)  # every microbatch, forward and backward, and the update
    torch.cuda.synchronize()
    times.append(time.perf_counter() - start)
    losses.append(value.item())

mine = torch.tensor([torch.cuda.max_memory_allocated() / 2**30,
                     sum(p.numel() for p in model.parameters())], device="cuda", dtype=torch.float64)
everyone = torch.empty(2 * stages, device="cuda", dtype=torch.float64)
dist.all_gather_into_tensor(everyone, mine)

if rank == 0:
    timed = times[WARMUP:]
    step_s = sum(timed) / len(timed)
    peaks, params = everyone[0::2].tolist(), everyone[1::2].tolist()
    tokens_per_s = engine.train_batch_size() * CONTEXT / step_s
    with open(f"{name}.json", "w") as f:
        json.dump({"config": config, "gpus": stages, "microbatches": microbatches,
                   "stage_params": params, "peak_gb": peaks, "step_ms": 1000 * step_s,
                   "tokens_per_s": tokens_per_s, "losses": losses}, f)
    print(f"{config}: {stages} stage{'s' if stages > 1 else ''}, {microbatches} microbatches a step, peak per GPU "
          f"{', '.join(f'{p:.1f}' for p in peaks)} GB, {1000 * step_s:.0f} ms a step, "
          f"{tokens_per_s:,.0f} tokens per second")

engine.destroy()
dist.destroy_process_group()
