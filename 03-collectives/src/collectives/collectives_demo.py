'''Run every collective and print each rank's buffer before and after.'''
import os

import torch
import torch.distributed as dist

CHUNK = 2   # elements per rank, so a full buffer is CHUNK * world_size


def table(label, tensor, rank, world_size):
    '''Gather to rank 0 and print one row per rank, so output is deterministic.'''
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    if rank != 0:
        return

    print(f"    {label}")
    for r, t in enumerate(gathered):
        print(f"      rank{r}: {t.tolist()}")


def section(title, rank):
    if rank == 0:
        print(f"\n=== {title} ===")


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # Integers, so every comparison in this notebook is exact.
    full = torch.arange(CHUNK * world_size, dtype=torch.int64, device=device) + rank * 100
    scalar = torch.full((CHUNK,), rank + 1, dtype=torch.int64, device=device)

    # ============================================================
    # Broadcast: rank 0's buffer overwrites everyone else's
    # ============================================================
    section("broadcast (src=0)", rank)
    buf = scalar.clone()
    table("before", buf, rank, world_size)
    dist.broadcast(buf, src=0)
    table("after", buf, rank, world_size)

    # ============================================================
    # All_gather: every rank ends up with every rank's chunk
    # ============================================================
    section("all_gather", rank)
    table("before", scalar, rank, world_size)
    out = [torch.zeros_like(scalar) for _ in range(world_size)]
    dist.all_gather(out, scalar)
    if rank == 0:
        print(f"      concatenated: {torch.cat(out).tolist()}")

    # ============================================================
    # Reduce: only the destination rank gets the sum
    # ============================================================
    section("reduce (sum, dst=0)", rank)
    buf = scalar.clone()
    table("before", buf, rank, world_size)
    dist.reduce(buf, dst=0, op=dist.ReduceOp.SUM)
    table("after", buf, rank, world_size)

    # ============================================================
    # All_reduce: every rank gets the sum
    # ============================================================
    section("all_reduce (sum)", rank)
    buf = scalar.clone()
    table("before", buf, rank, world_size)
    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    table("after", buf, rank, world_size)

    # ============================================================
    # Reduce_scatter: sum, then each rank keeps only its own slice
    # ============================================================
    section("reduce_scatter (sum)", rank)
    table("before (full buffer)", full, rank, world_size)
    shard = torch.zeros(CHUNK, dtype=torch.int64, device=device)
    dist.reduce_scatter(shard, list(full.chunk(world_size)), op=dist.ReduceOp.SUM)
    table("after (one shard each)", shard, rank, world_size)

    # ============================================================
    # All_to_all: a transpose across ranks
    # ============================================================
    section("all_to_all", rank)
    table("before", full, rank, world_size)
    recv = torch.zeros_like(full)
    dist.all_to_all_single(recv, full)
    table("after", recv, rank, world_size)

    # ============================================================
    # Scatter and gather need gloo: NCCL does not implement them
    # ============================================================
    gloo = dist.new_group(backend="gloo")

    section("scatter (src=0, gloo/cpu)", rank)
    src_chunks = [torch.full((CHUNK,), r + 1, dtype=torch.int64) for r in range(world_size)]
    got = torch.zeros(CHUNK, dtype=torch.int64)
    dist.scatter(got, src_chunks if rank == 0 else None, src=0, group=gloo)
    if rank == 0:
        print(f"      rank0 sent: {[c.tolist() for c in src_chunks]}")
    table("after", got.to(device), rank, world_size)

    section("gather (dst=0, gloo/cpu)", rank)
    mine = torch.full((CHUNK,), rank + 1, dtype=torch.int64)
    bucket = [torch.zeros(CHUNK, dtype=torch.int64) for _ in range(world_size)] if rank == 0 else None
    dist.gather(mine, bucket, dst=0, group=gloo)
    if rank == 0:
        print(f"      rank0 received: {[b.tolist() for b in bucket]}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
