"""The first experiment: give each GPU fewer queries, and look only at memory and time.

Every GPU makes up random queries, keys and values. First it scores all S
queries against all S keys. Then it scores only S / N queries against all S
keys, as if the sequence had been cut into N pieces. Nothing is sent between
GPUs, and no answer is checked.
"""
import json
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

BATCH, HEADS, HEAD_DIM = 4, 16, 64
LENGTHS = (1024, 2048, 4096)
WARMUP, REPEATS = 3, 10

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()


def measure(queries, keys):
    """Peak MB and milliseconds for attention with this many queries against this many keys."""
    q = torch.randn(BATCH, HEADS, queries, HEAD_DIM, device="cuda")
    k = torch.randn(BATCH, HEADS, keys, HEAD_DIM, device="cuda")
    v = torch.randn(BATCH, HEADS, keys, HEAD_DIM, device="cuda")

    def attend():
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
        return F.softmax(scores, dim=-1) @ v

    for _ in range(WARMUP):
        attend()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(REPEATS):
        attend()
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - start) / REPEATS
    return torch.cuda.max_memory_allocated() / 2**20, ms


results = []
for length in LENGTHS:
    whole_mb, whole_ms = measure(length, length)
    torch.cuda.empty_cache()
    part_mb, part_ms = measure(length // world, length)
    torch.cuda.empty_cache()
    results.append({"tokens": length, "pieces": world,
                    "whole_scores": [length, length], "whole_mb": whole_mb, "whole_ms": whole_ms,
                    "part_scores": [length // world, length], "part_mb": part_mb, "part_ms": part_ms})
    if rank == 0:
        print(f"{length:>5} tokens: all queries {length} x {length} scores, {whole_mb:,.0f} MB, {whole_ms:.2f} ms | "
              f"1/{world} of the queries {length // world} x {length} scores, {part_mb:,.0f} MB, {part_ms:.2f} ms | "
              f"{1 - part_mb / whole_mb:.0%} less memory")

if rank == 0:
    with open("naive.json", "w") as f:
        json.dump(results, f)
dist.destroy_process_group()
