"""Load the 72B-shaped model with tensor parallelism and measure what it can serve.

usage: serve.py TP        launched with N ranks, this makes N / TP independent replicas
"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist
from big import VOCAB, Model, cache_gb, parameters

TP = int(sys.argv[1])
PROMPT = 1024                      # tokens in the latency test
BIG_BATCH, BIG_PROMPT = 16, 4096   # the load a server has to hold
HEADROOM_GB = 4                    # left for activations on top of the cache

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
replicas = world // TP
name = f"tp{TP}x{replicas}"

# One process group per replica. A request is split inside a group and never leaves it.
groups = [dist.new_group(list(range(r * TP, (r + 1) * TP))) for r in range(replicas)]
group = groups[rank // TP]


def gb(n):
    return n / 2**30


def finish(result):
    if rank == 0:
        with open(f"{name}.json", "w") as f:
            json.dump(result, f)
    dist.destroy_process_group()
    sys.exit(0)


def timed(batch, tokens, repeats=3):
    """Median seconds for one prefill, with every rank starting together."""
    prompt = torch.randint(0, VOCAB, (batch, tokens), device="cuda")
    model.prefill(prompt, group)
    times = []
    for _ in range(repeats):
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.prefill(prompt, group)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


result = {"name": name, "tp": TP, "replicas": replicas, "gpus": world,
          "params_b": parameters() / 1e9, "card_gb": gb(torch.cuda.get_device_properties(0).total_memory)}

# ============================================================
# 1. does it load?
# ============================================================
try:
    model = Model(TP)
except torch.OutOfMemoryError:
    print(f"TP={TP}: out of memory while loading. Each GPU needs {gb(parameters() * 2) / TP:.0f} GB "
          f"of weights and has {result['card_gb']:.0f} GB")
    finish({**result, "status": "does not load"})

weights = gb(torch.cuda.memory_allocated())
free = result["card_gb"] - weights
result |= {"weights_gb": weights, "free_gb": free}

# ============================================================
# 2. how long does one request wait for its first token?
# ============================================================
result["first_token_ms"] = 1000 * timed(1, PROMPT)

# ============================================================
# 3. how many tokens per second, with every replica busy?
# ============================================================
seconds = timed(4, PROMPT)
result["tokens_per_s"] = replicas * 4 * PROMPT / seconds

# ============================================================
# 4. can it hold a real serving load? reserve the KV cache first, with no collective in flight
# ============================================================
need = cache_gb(BIG_BATCH, BIG_PROMPT, TP)
fits = torch.tensor([float(need + HEADROOM_GB <= free)], device="cuda")
dist.all_reduce(fits, op=dist.ReduceOp.MIN)
if fits.item():
    torch.cuda.reset_peak_memory_stats()
    prompt = torch.randint(0, VOCAB, (BIG_BATCH, BIG_PROMPT), device="cuda")
    _, cache = model.prefill(prompt, group, keep_cache=True)
    result |= {"status": "serves", "peak_gb": gb(torch.cuda.max_memory_allocated())}
else:
    result["status"] = "loads, cannot serve"
result["cache_gb"] = need

if rank == 0:
    line = (f"{name}: {weights:.0f} GB of weights per GPU, {free:.0f} GB free, "
            f"first token after {result['first_token_ms']:.0f} ms, {result['tokens_per_s']:.0f} tokens/s")
    load = f"batch {BIG_BATCH} x {BIG_PROMPT} tokens needs {need:.1f} GB of KV cache per GPU"
    print(line)
    print(f"    {load}: " + (f"served, peak {result['peak_gb']:.0f} GB" if fits.item() else "does not fit"))
finish(result)
