'''Prove that all_reduce equals reduce_scatter followed by all_gather.'''
import torch
import torch.distributed as dist

ELEMENTS_PER_RANK = 4
SEED = 1234


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # Integer data: all_reduce on int64 is exact, so a bitwise check is valid.
    torch.manual_seed(SEED + rank)
    size = ELEMENTS_PER_RANK * world_size
    data = torch.randint(0, 1000, (size,), dtype=torch.int64, device=device)

    # Path A: a single all_reduce.
    direct = data.clone()
    dist.all_reduce(direct, op=dist.ReduceOp.SUM)

    # Path B: reduce_scatter, then all_gather the shards back together.
    shard = torch.zeros(ELEMENTS_PER_RANK, dtype=torch.int64, device=device)
    dist.reduce_scatter(shard, list(data.clone().chunk(world_size)), op=dist.ReduceOp.SUM)

    shards = [torch.zeros_like(shard) for _ in range(world_size)]
    dist.all_gather(shards, shard)
    composed = torch.cat(shards)

    identical = torch.equal(direct, composed)

    # Every rank must agree, so reduce the boolean before reporting.
    agreement = torch.tensor([int(identical)], dtype=torch.int64, device=device)
    dist.all_reduce(agreement, op=dist.ReduceOp.SUM)

    if rank == 0:
        print(f"  all_reduce            : {direct.tolist()}")
        print(f"  reduce_scatter+gather : {composed.tolist()}")
        print(f"  bitwise identical     : {identical}")
        print(f"  ranks agreeing        : {agreement.item()}/{world_size}")
        assert agreement.item() == world_size, "identity failed on at least one rank"
        print("\n  PASS: all_reduce == reduce_scatter + all_gather")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
