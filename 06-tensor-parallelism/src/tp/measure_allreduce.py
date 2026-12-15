"""Time one all-reduce at several sizes, and set it against the matmul it follows."""
import json
import os
import time

import pandas as pd
import torch
import torch.distributed as dist
from gpt import BATCH, CONTEXT, DIM

WARMUP, REPEATS = 5, 20
TOKENS = BATCH * (CONTEXT - 1)
SIZES = {
    "1 thousand elements": 1024,
    "64 thousand elements": 65536,
    f"this model, {BATCH} x {CONTEXT - 1} tokens x {DIM}": TOKENS * DIM,
    "a larger model, 8 x 2048 tokens x 4096": 8 * 2048 * 4096,
}

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()


def microseconds(work, together=False):
    """Average time of `work` over REPEATS runs, after a warmup."""
    for _ in range(WARMUP):
        work()
    times = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        if together:
            dist.barrier()                      # every rank starts the collective at the same moment
        start = time.perf_counter()
        work()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1e6 * sum(times) / len(times)


rows = []
for name, elements in SIZES.items():
    payload = torch.randn(elements, device="cuda", dtype=torch.bfloat16)
    rows.append({"payload": name, "elements": elements, "MB": elements * 2 / 1e6,
                 "microseconds": microseconds(lambda: dist.all_reduce(payload), together=True)})

# The up projection of the feed-forward network on this rank, then the all-reduce
# that the down projection ends with.
x = torch.randn(TOKENS, DIM, device="cuda", dtype=torch.bfloat16)
w = torch.randn(DIM, 4 * DIM // world, device="cuda", dtype=torch.bfloat16)
summed = torch.randn(TOKENS * DIM, device="cuda", dtype=torch.bfloat16)
matmul = microseconds(lambda: x @ w)
reduce = microseconds(lambda: dist.all_reduce(summed), together=True)

if rank == 0:
    with open(f"allreduce{world}.json", "w") as f:
        json.dump({"tp": world, "sizes": rows, "matmul_us": matmul, "allreduce_us": reduce}, f)
    pd.set_option("display.width", 200)
    print(f"One all-reduce across {world} GPUs\n")
    print(pd.DataFrame(rows).set_index("payload").round(1).to_string())
    print(f"\nUp projection on this rank: {matmul:,.0f} microseconds")
    print(f"All-reduce of the block output: {reduce:,.0f} microseconds, "
          f"{reduce / matmul:.1f} times the matmul")
dist.destroy_process_group()
