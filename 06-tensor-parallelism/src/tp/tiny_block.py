"""Split the walkthrough's tiny block across 2 GPUs and check nothing changed."""
import os

import torch
import torch.distributed as dist
from block import Block, TensorParallelBlock, count

DIM, HEADS, FFN, TOKENS = 4, 2, 16, 3

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

torch.manual_seed(0)                                   # every rank builds the same block
whole = Block(DIM, HEADS, FFN).cuda()
x = torch.randn(1, TOKENS, DIM, device="cuda")

expected = whole(x)                                    # one GPU, all the weights
split = TensorParallelBlock(whole)
got = split(x)                                         # this rank's slice, plus two all-reduces

if rank == 0:
    print(f"whole block: {count(whole)} parameters")
    print(f"tensor parallel, {world} ranks: {count(split)} parameters on each GPU")
    for name, p in split.named_parameters():
        print(f"    {name:<12} {tuple(dict(whole.named_parameters())[name].shape)!s:<10} -> {tuple(p.shape)}")
    print(f"largest difference from the whole block: {(got - expected).abs().max().item():.1e}")
assert torch.allclose(got, expected, atol=1e-6)
dist.destroy_process_group()
