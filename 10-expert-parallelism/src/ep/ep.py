"""What every expert-parallel script here shares: one mixture-of-experts layer, and how its tokens travel."""
import json
import os
import time

import torch
import torch.distributed as dist

TOP_K = 2                     # experts each token visits
FLOAT_BYTES = 4
SIZES = {                     # name: (hidden size, expert inner size, experts, tokens in the batch)
    "tiny": (64, 256, 8, 4096),
    "large": (2048, 8192, 16, 65536),
}


def join():
    """Start this rank. Returns (rank, number of ranks)."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    return dist.get_rank(), dist.get_world_size()


# ============================================================
# The pieces of the layer, each seeded so that any script builds the same one
# ============================================================

def tokens_of(rank, world, size):
    """The token vectors one rank starts with: its share of the batch."""
    hidden, _, _, batch = SIZES[size]
    seed = torch.Generator().manual_seed(1000 + rank)
    return torch.randn(batch // world, hidden, generator=seed).cuda()


def router(size, skew=0.0):
    """The router: one row of weights per expert, the same on every rank.

    skew > 0 tilts every token towards expert 0, to show what an unbalanced router does.
    """
    hidden, _, experts, _ = SIZES[size]
    seed = torch.Generator().manual_seed(1)
    weight = torch.randn(hidden, experts, generator=seed) / hidden ** 0.5
    bias = torch.zeros(experts)
    bias[0] = skew
    return weight.cuda().requires_grad_(), bias.cuda()


def expert(index, size):
    """One expert: a small feed-forward network, two weight matrices."""
    hidden, inner, _, _ = SIZES[size]
    seed = torch.Generator().manual_seed(100 + index)
    up = torch.randn(hidden, inner, generator=seed) / hidden ** 0.5
    down = torch.randn(inner, hidden, generator=seed) / inner ** 0.5
    return up.cuda().requires_grad_(), down.cuda().requires_grad_()


def run_expert(weights, x):
    up, down = weights
    return torch.relu(x @ up) @ down


def route(x, router_weights):
    """For every token: the TOP_K experts it visits, and the share each one gets in the answer."""
    weight, bias = router_weights
    scores = x @ weight + bias
    best, chosen = scores.topk(TOP_K, dim=-1)
    return chosen, best.softmax(dim=-1)              # shares add up to 1 over the chosen experts only


def home_of(expert_index, world, size):
    """The rank that holds an expert: experts are dealt out in order, the same number to each rank."""
    experts = SIZES[size][2]
    return expert_index // (experts // world)


# ============================================================
# Sending rows to other ranks, in a way autograd can follow backwards
# ============================================================

class Exchange(torch.autograd.Function):
    """An all-to-all: this rank sends `leaving[r]` rows to each rank r and gets `arriving[r]` rows back.

    The backward pass is the same exchange in reverse: the gradient of every
    row returns to the rank the row came from.
    """

    @staticmethod
    def forward(ctx, rows, leaving, arriving):
        ctx.leaving, ctx.arriving = leaving, arriving
        received = rows.new_empty((sum(arriving),) + rows.shape[1:])
        dist.all_to_all_single(received, rows.contiguous(), output_split_sizes=arriving, input_split_sizes=leaving)
        return received

    @staticmethod
    def backward(ctx, gradient):
        returned = gradient.new_empty((sum(ctx.leaving),) + gradient.shape[1:])
        dist.all_to_all_single(returned, gradient.contiguous(),
                               output_split_sizes=ctx.leaving, input_split_sizes=ctx.arriving)
        return returned, None, None


def counts_from_everyone(leaving):
    """Tell every rank how many rows I am sending it, and learn how many each rank is sending me."""
    world, rank = dist.get_world_size(), dist.get_rank()
    mine = torch.tensor(leaving, device="cuda")
    table = torch.empty(world * world, device="cuda", dtype=mine.dtype)
    dist.all_gather_into_tensor(table, mine)
    return table.view(world, world)[:, rank].tolist()


# ============================================================
# Small helpers for measuring and reporting
# ============================================================

def across_ranks(value, op=dist.ReduceOp.MAX):
    box = torch.tensor([float(value)], device="cuda", dtype=torch.float64)
    dist.all_reduce(box, op=op)
    return box.item()


def from_every_rank(value):
    mine = torch.tensor([float(value)], device="cuda", dtype=torch.float64)
    everyone = torch.empty(dist.get_world_size(), device="cuda", dtype=torch.float64)
    dist.all_gather_into_tensor(everyone, mine)
    return everyone.tolist()


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def save(name, result, line):
    with open(f"{name}.json", "w") as f:
        json.dump(result, f)
    print(line)


def load(name):
    if not os.path.exists(f"{name}.json"):
        return None
    with open(f"{name}.json") as f:
        return json.load(f)
