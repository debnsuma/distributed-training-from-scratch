"""The same split with PyTorch's own tensor-parallel API."""
import os

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
mesh = init_device_mesh("cuda", (world,))

DIM, FFN = 64, 256


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(DIM, FFN)
        self.down = nn.Linear(FFN, DIM)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


torch.manual_seed(0)
model = FeedForward().cuda()
x = torch.randn(8, DIM, device="cuda")
expected = model(x)

# The plan is the whole of it: columns for the first layer, rows for the second.
model = parallelize_module(model, mesh, {"up": ColwiseParallel(), "down": RowwiseParallel()})
got = model(x)

if rank == 0:
    print(f"{world} ranks")
    for name, p in model.named_parameters():
        print(f"    {name:<12} full {tuple(p.shape)!s:<12} stored on rank 0 {tuple(p.to_local().shape)}")
    print(f"largest difference from the unsplit model: {(got - expected).abs().max().item():.1e}")
assert torch.allclose(got, expected, atol=1e-5)
dist.destroy_process_group()
