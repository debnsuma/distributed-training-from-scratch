"""What does sequence parallelism cost on the network? Count it, then time it."""
import json
import os
import time

import layers
import pandas as pd
import torch
import torch.distributed as dist
import tp_sp
import vanilla_tp
from config import BATCH, DIM, LAYERS, TOKENS
from model import GPT, make_batch

WARMUP, REPEATS = 5, 20

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()


# ============================================================
# Part 1: count every collective in one training step
# ============================================================
# A ring all-reduce over X elements makes each rank send 2 (N-1)/N X of them.
# A reduce-scatter or an all-gather over X elements makes each rank send (N-1)/N X.
RING = {"all-reduce": 2, "reduce-scatter": 1, "all-gather": 1, "shared gradients": 2}


def one_step(strategy):
    torch.manual_seed(0)
    model = strategy.split(GPT()).cuda()
    for name in layers.calls:
        layers.calls[name] = layers.elements[name] = 0
    strategy.backward(model, model(make_batch(seed=0)))
    sent = {name: RING[name] * (world - 1) / world * layers.elements[name] for name in RING}
    return {"calls": dict(layers.calls), "sent": sent}


counted = {"tp": one_step(vanilla_tp), "sp": one_step(tp_sp)}


# ============================================================
# Part 2: time the three collectives on one block-output-sized tensor
# ============================================================
def milliseconds(work):
    for _ in range(WARMUP):
        work()
    times = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        dist.barrier()                           # every rank starts the collective together
        start = time.perf_counter()
        work()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1000 * sum(times) / len(times)


full = torch.randn(BATCH, TOKENS, DIM, device="cuda")
share = full[:, layers.my_slice(TOKENS)].contiguous()
timing = {"all-reduce": milliseconds(lambda: dist.all_reduce(full)),
          "reduce-scatter": milliseconds(lambda: layers.reduce_scatter_tokens(full)),
          "all-gather": milliseconds(lambda: layers.all_gather_tokens(share))}

if rank == 0:
    with open(f"comm{world}.json", "w") as f:
        json.dump({"gpus": world, "layers": LAYERS, "block_output_elements": full.numel(),
                   "counted": counted, "timing_ms": timing}, f)

    names = {"tp": "tensor parallel", "sp": "tensor + sequence parallel"}
    calls = pd.DataFrame({names[k]: v["calls"] for k, v in counted.items()})
    sent = pd.DataFrame({names[k]: v["sent"] for k, v in counted.items()}) * 4 / 2**20
    sent.loc["total"] = sent.sum()

    pd.set_option("display.width", 200)
    print(f"One training step, {LAYERS} blocks, {world} GPUs\n")
    print(f"How many times each collective ran:\n\n{calls.to_string()}\n")
    print(f"MiB each GPU sent, counted the way a ring sends it:\n\n{sent.round(1).to_string()}\n")
    pair = timing["reduce-scatter"] + timing["all-gather"]
    print(f"One block output is {full.numel() * 4 / 2**20:.0f} MiB. Timed on that tensor:")
    print(f"    all-reduce                   {timing['all-reduce']:.2f} ms")
    print(f"    reduce-scatter + all-gather  {timing['reduce-scatter']:.2f} + {timing['all-gather']:.2f} = {pair:.2f} ms")
dist.destroy_process_group()
