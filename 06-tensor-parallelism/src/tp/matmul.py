"""Tensor parallelism on a matrix product small enough to check by hand. Run with 2 ranks."""
import os

import torch
import torch.distributed as dist

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
assert world == 2, "this example splits a 2-column weight across exactly 2 ranks"

X = torch.tensor([[0., 1.], [2., 3.], [4., 5.], [6., 7.]], device="cuda")
W = torch.tensor([[10., 30.], [20., 40.]], device="cuda")
expected = X @ W


def show(title, mine):
    """Collect what every rank holds and let rank 0 print it."""
    everyone = torch.empty(world, *mine.shape, device="cuda")
    dist.all_gather_into_tensor(everyone.view(-1), mine.contiguous().view(-1))
    if rank == 0:
        print(title)
        for r in range(world):
            print(f"    rank {r}: {everyone[r].int().tolist()}")


if rank == 0:
    print(f"X = {X.int().tolist()}")
    print(f"W = {W.int().tolist()}")
    print(f"X @ W on one GPU = {expected.int().tolist()}\n")

# ============================================================
# Split W by columns: every rank has all of X and one column of W
# ============================================================
my_column = W[:, rank : rank + 1]
partial = X @ my_column
show("column split: each rank computes one column of the answer", partial)

columns = torch.empty(world, X.shape[0], device="cuda")
dist.all_gather_into_tensor(columns.view(-1), partial.contiguous().view(-1))      # side by side
by_columns = columns.T
assert torch.equal(by_columns, expected)

# ============================================================
# Split W by rows: every rank has one column of X and one row of W
# ============================================================
my_inputs, my_row = X[:, rank : rank + 1], W[rank : rank + 1, :]
partial = my_inputs @ my_row
show("\nrow split: each rank computes a full-size piece of the answer", partial)

by_rows = partial.clone()
dist.all_reduce(by_rows)                                                         # added together
assert torch.equal(by_rows, expected)

# ============================================================
# Two layers: columns first, rows second, and nothing sent in between
# ============================================================
W1 = torch.tensor([[1., 3.], [2., 4.]], device="cuda")
W2 = torch.tensor([[1., 3.], [2., 4.]], device="cuda")
hidden = X @ W1[:, rank : rank + 1]          # my slice of the first layer's output
partial = hidden @ W2[rank : rank + 1, :]    # is exactly the input my slice of the second layer needs
show("\ntwo layers: each rank's piece after both, with no communication so far", partial)

two_layers = partial.clone()
dist.all_reduce(two_layers)
assert torch.equal(two_layers, X @ W1 @ W2)

if rank == 0:
    print(f"\nall-gather of the columns  = {by_columns.int().tolist()}")
    print(f"all-reduce of the row parts = {by_rows.int().tolist()}")
    print(f"two layers, one all-reduce  = {two_layers.int().tolist()}")
    print("all three match the single-GPU products")
dist.destroy_process_group()
