"""A transformer small enough to count by hand, and the collectives ZeRO needs."""
import json
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

DIM, HEADS, FFN, VOCAB, TOKENS, BATCH = 4, 2, 16, 8, 3, 2
STEPS = 5

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
RANK, WORLD = dist.get_rank(), dist.get_world_size()
sent = 0                                   # elements this rank has put on the wire


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM, DIM, bias=False)
        self.k = nn.Linear(DIM, DIM, bias=False)
        self.v = nn.Linear(DIM, DIM, bias=False)
        self.o = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x):
        h = self.ln(x)
        heads = lambda z: z.view(*z.shape[:2], HEADS, DIM // HEADS).transpose(1, 2)
        mixed = F.scaled_dot_product_attention(heads(self.q(h)), heads(self.k(h)), heads(self.v(h)))
        return x + self.o(mixed.transpose(1, 2).reshape(x.shape))


class FeedForwardBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(DIM)
        self.up = nn.Linear(DIM, FFN)
        self.down = nn.Linear(FFN, DIM)

    def forward(self, x):
        return x + self.down(F.relu(self.up(self.ln(x))))


def build_model():
    torch.manual_seed(0)                   # every rank starts from the same weights
    head = nn.Linear(DIM, VOCAB, bias=False)
    return nn.Sequential(AttentionBlock(), FeedForwardBlock(), head).cuda()


def my_batch(step):
    """Each rank sees different data. That is what makes it data parallelism."""
    g = torch.Generator().manual_seed(1000 * step + RANK)
    x = torch.randn(BATCH, TOKENS, DIM, generator=g).cuda()
    targets = torch.randint(0, VOCAB, (BATCH, TOKENS), generator=g).cuda()
    return x, targets


def loss_fn(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


class Adam:
    """Adam for one tensor: master weights, momentum and variance."""

    def __init__(self, weights, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.w = weights.detach().clone()
        self.m = torch.zeros_like(self.w)
        self.v = torch.zeros_like(self.w)
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0

    def step(self, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad**2
        m_hat = self.m / (1 - self.b1**self.t)
        v_hat = self.v / (1 - self.b2**self.t)
        self.w = self.w - self.lr * m_hat / (v_hat.sqrt() + self.eps)
        return self.w


def shard_len(numel):
    return -(-numel // WORLD)              # numel / WORLD, rounded up


def padded(tensor):
    """Flatten, then pad so the length divides evenly among the ranks."""
    flat = tensor.detach().flatten()
    return F.pad(flat, (0, shard_len(flat.numel()) * WORLD - flat.numel()))


def my_slice(tensor):
    """The 1/N of this tensor that this rank owns."""
    n = shard_len(tensor.numel())
    return padded(tensor)[RANK * n : (RANK + 1) * n].clone()


def all_reduce(grad):
    """Every rank ends with the full averaged gradient."""
    global sent
    sent += 2 * grad.numel()               # a ring all-reduce passes the data around twice
    dist.all_reduce(grad)
    return grad / WORLD


def reduce_scatter(grad):
    """The same sum, but each rank keeps only its own slice of the result."""
    global sent
    sent += grad.numel()
    mine = torch.empty(shard_len(grad.numel()), device=grad.device)
    dist.reduce_scatter_tensor(mine, padded(grad))
    return mine / WORLD


def all_gather(shard, shape, counted=True):
    """Every rank contributes its slice and ends with the full tensor."""
    global sent
    sent += shape.numel() if counted else 0
    full = torch.empty(shard.numel() * WORLD, device=shard.device)
    dist.all_gather_into_tensor(full, shard)
    return full[: shape.numel()].view(shape)


def count(tensors):
    return sum(t.numel() for t in tensors)


def report(stage, weights, params, grads, optimizer):
    """Save what one GPU held, what it sent, and the weights it ended with."""
    if RANK == 0:
        flat = torch.cat([w.flatten() for w in weights]).tolist()
        row = {"stage": stage, "ranks": WORLD, "params": params, "grads": grads,
               "optimizer": optimizer, "sent_per_step": sent // STEPS, "weights": flat}
        with open(f"{stage}-{WORLD}.json", "w") as f:
            json.dump(row, f)
        print(f"{stage} on {WORLD} ranks: one GPU held {params} weights, {grads} gradients, "
              f"{optimizer} optimizer elements and sent {sent // STEPS} elements per step")
    dist.destroy_process_group()
