"""Which tensors of one block are split, and which are kept whole, on this rank."""
import os

import pandas as pd
import torch
import torch.distributed as dist
from block import Block, TensorParallelBlock
from gpt import DIM, HEADS

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

HOW = {"q": "by columns, whole heads", "k": "by columns, whole heads", "v": "by columns, whole heads",
       "o": "by rows", "up": "by columns", "down": "by rows"}

torch.manual_seed(0)
whole = Block(DIM, HEADS, 4 * DIM)
full = {name: p for name, p in whole.named_parameters()}
mine = TensorParallelBlock(whole)

rows = []
for name, p in mine.named_parameters():
    split = p.shape != full[name].shape
    rows.append({"tensor": name, "whole block": tuple(full[name].shape), "this GPU": tuple(p.shape),
                 "elements here": p.numel(),
                 "split": HOW[name.split(".")[0]] if split else "no, kept whole"})

if rank == 0:
    table = pd.DataFrame(rows).set_index("tensor")
    here, everything = table["elements here"].sum(), sum(p.numel() for p in full.values())
    kept_whole = table.loc[table.split == "no, kept whole", "elements here"].sum()
    pd.set_option("display.width", 200)
    print(f"One block at TP={world}. PyTorch stores a linear weight as (outputs, inputs).\n")
    print(table.to_string())
    print(f"\nOn this GPU: {here:,} of {everything:,} elements, {here / everything:.1%} of the block")
    print(f"Split across ranks: {here - kept_whole:,}. Kept whole on every rank: {kept_whole:,}, "
          f"{kept_whole / here:.2%} of what this GPU holds")
dist.destroy_process_group()
