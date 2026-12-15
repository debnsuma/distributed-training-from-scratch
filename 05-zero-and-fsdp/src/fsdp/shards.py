"""What fully_shard does to a model small enough to print."""
import os

import torch
import torch.distributed as dist
from gpt import GPT
from torch.distributed.fsdp import fully_shard

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

model = GPT(dim=64, layers=2, heads=4).cuda()
for block in model.blocks:
    fully_shard(block)                    # each block is one unit
fully_shard(model)                        # the rest: embeddings, final norm, head

if rank == 0:
    print(f"{world} ranks. Every parameter, as the model sees it and as rank 0 stores it:")
    print(f"    {'parameter':<24}{'full shape':<16}{'stored on rank 0'}")
    for name, p in model.named_parameters():
        if "blocks.1" in name:
            continue                      # identical to block 0
        print(f"    {name:<24}{str(tuple(p.shape)):<16}{tuple(p.to_local().shape)}")

    total = sum(p.numel() for p in model.parameters())
    local = sum(p.to_local().numel() for p in model.parameters())
    print(f"whole model: {total:,} parameters, rank 0 stores {local:,} ({local / total:.1%})")
dist.destroy_process_group()
