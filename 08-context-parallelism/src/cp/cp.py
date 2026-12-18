"""What every context-parallel script here shares: the sequence, who holds which tokens, and attention one block at a time."""
import json
import math
import os
import time

import torch
import torch.distributed as dist

BATCH, HEADS, HEAD_DIM = 1, 8, 64
FLOAT_BYTES = 4
CHECK_UP_TO = 4096            # sequences this short are also compared with ordinary attention
USABLE = 0.9                  # plan to use at most this share of the free memory
SCRATCH = 1.1                 # the score block, plus the small tensors made beside it


def join():
    """Start this rank. Returns (rank, number of ranks)."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    return dist.get_rank(), dist.get_world_size()


# ============================================================
# The sequence, and which of its tokens each rank holds
# ============================================================

def positions(rank, world, tokens, layout):
    """The positions in the sequence of the tokens one rank holds, in increasing order.

    contiguous: rank 0 gets the first tokens, rank 1 the next, and so on.
    zigzag:     every rank gets half its tokens from the front and half from the back.
    """
    assert tokens % (2 * world) == 0, f"{tokens} tokens do not split evenly over {world} ranks"
    if layout == "contiguous":
        mine = tokens // world
        return torch.arange(rank * mine, (rank + 1) * mine, device="cuda")
    half = tokens // (2 * world)
    early = torch.arange(rank * half, (rank + 1) * half, device="cuda")
    late = torch.arange(tokens - (rank + 1) * half, tokens - rank * half, device="cuda")
    return torch.cat([early, late])


def chunk(rank, world, tokens):
    """Queries, keys and values for one rank's tokens.

    Seeded by the rank, so any rank can rebuild any other rank's chunk when it
    wants to check an answer. Nothing in the real computation uses that.
    """
    seed = torch.Generator().manual_seed(rank)
    q, k, v = torch.randn(3, BATCH, HEADS, tokens // world, HEAD_DIM, generator=seed).cuda()
    return q, k, v


# ============================================================
# Attention, one block of keys and values at a time
# ============================================================

def start(q):
    """Nothing seen yet: no largest score, no total weight, no output."""
    one_per_query = q.shape[:-1] + (1,)
    return {"max": q.new_full(one_per_query, -math.inf),
            "total": q.new_zeros(one_per_query),
            "out": torch.zeros_like(q)}


def absorb(state, q, k, v, q_pos, k_pos):
    """Fold one block of keys and values into the running answer for these queries.

    Returns how many scores it had to compute. A query may only look at keys
    that are not after it, so rows and columns that would be entirely masked
    are cut away first. Positions must be in increasing order.
    """
    rows = int((q_pos < k_pos[0]).sum())          # queries that come before every key in this block
    cols = int((k_pos <= q_pos[-1]).sum())        # keys that at least the last query may look at
    if rows == len(q_pos) or cols == 0:
        return 0
    q, k, v = q[..., rows:, :], k[..., :cols, :], v[..., :cols, :]
    hidden = k_pos[:cols] > q_pos[rows:, None]

    # The block of scores is the one big tensor here, so everything is done in place.
    scores = (q / math.sqrt(q.shape[-1])) @ k.transpose(-1, -2)
    scores.masked_fill_(hidden, -math.inf)

    old_max = state["max"][..., rows:, :]
    new_max = torch.maximum(old_max, scores.amax(dim=-1, keepdim=True))
    shrink = torch.exp(old_max - new_max)         # what the earlier blocks are worth under the new maximum
    weights = scores.sub_(new_max).exp_()

    state["total"][..., rows:, :] = state["total"][..., rows:, :] * shrink + weights.sum(dim=-1, keepdim=True)
    state["out"][..., rows:, :] = state["out"][..., rows:, :] * shrink + weights @ v
    state["max"][..., rows:, :] = new_max
    return weights.shape[-2] * weights.shape[-1]


def finish(state):
    """Divide once, at the end, by the total weight every block contributed."""
    return state["out"] / state["total"]


def ordinary(q, k, v, q_pos, k_pos):
    """Attention the usual way, with a whole row of scores at once. Only used to check answers."""
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(k_pos > q_pos[:, None], -math.inf)
    return scores.softmax(dim=-1) @ v


def error(out, rank, world, tokens, layout):
    """Largest difference, on any rank, from ordinary attention over the whole sequence.

    Rebuilds every chunk on this GPU, which is only reasonable for a short
    sequence. Returns None for a long one.
    """
    if tokens > CHECK_UP_TO:
        return None
    q = chunk(rank, world, tokens)[0]
    others = [chunk(r, world, tokens) for r in range(world)]
    k = torch.cat([k for _, k, _ in others], dim=-2)
    v = torch.cat([v for _, _, v in others], dim=-2)
    k_pos = torch.cat([positions(r, world, tokens, layout) for r in range(world)])
    expected = ordinary(q, k, v, positions(rank, world, tokens, layout), k_pos)
    return across_ranks((out - expected).abs().max().item())


# ============================================================
# Small helpers for talking between ranks and for measuring
# ============================================================

def across_ranks(value, op=dist.ReduceOp.MAX):
    """One number per rank goes in, one number comes out on every rank."""
    box = torch.tensor([float(value)], device="cuda")
    dist.all_reduce(box, op=op)
    return box.item()


def from_every_rank(value):
    """One number per rank goes in, the list of all of them comes out."""
    mine = torch.tensor([float(value)], device="cuda")
    everyone = torch.empty(dist.get_world_size(), device="cuda")
    dist.all_gather_into_tensor(everyone, mine)
    return everyone.tolist()


def score_gb(rows, cols):
    return BATCH * HEADS * rows * cols * FLOAT_BYTES / 2**30


def everyone_fits(rows, cols):
    """Will a score block of this shape fit on every rank?

    Asked before anything large is allocated. A rank that ran out of memory in
    the middle of a collective would leave the others waiting for it forever.
    """
    free_gb = torch.cuda.mem_get_info()[0] / 2**30
    fits = SCRATCH * score_gb(rows, cols) <= USABLE * free_gb
    return bool(across_ranks(float(fits), op=dist.ReduceOp.MIN))


def shake_hands(left, right):
    """Exchange one number with each neighbour before the real work.

    The first message between two ranks sets up their connection, and that
    waits until both of them have arrived. If every rank sent first, each would
    be waiting for the next one round the whole ring. So even ranks send first
    and odd ranks receive first.
    """
    if left == dist.get_rank():
        return
    hello, reply = torch.zeros(1, device="cuda"), torch.zeros(1, device="cuda")
    if dist.get_rank() % 2 == 0:
        dist.send(hello, right)
        dist.recv(reply, left)
    else:
        dist.recv(reply, left)
        dist.send(hello, right)


def exchange(holding, arriving, left, right):
    """Start passing my block to the right and collecting one from the left, without waiting.

    Returns the two handles to wait on later. Even ranks queue the send first
    and odd ranks the receive first. If every rank queued its send first, each
    send would wait for a receive that sits behind another send, all the way
    round the ring.
    """
    if dist.get_rank() % 2 == 0:
        sending = dist.isend(holding, right)
        receiving = dist.irecv(arriving, left)
    else:
        receiving = dist.irecv(arriving, left)
        sending = dist.isend(holding, right)
    return sending, receiving


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def timed(run, repeats=3):
    """Run once to warm up, then a few more times. Returns the last result and the median seconds.

    Every rank times itself and the slowest rank's time is the one reported,
    because the group is not finished until its slowest member is.
    """
    run()
    torch.cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(repeats):
        dist.barrier()
        begin = now()
        result = run()
        seconds.append(now() - begin)
    return result, across_ranks(sorted(seconds)[len(seconds) // 2])


def peak_gb():
    """Peak memory on the busiest rank."""
    return across_ranks(torch.cuda.max_memory_allocated() / 2**30)


def report(name, result, line):
    """Rank 0 writes the result next to the script and prints one line."""
    if dist.get_rank() == 0:
        with open(f"{name}.json", "w") as f:
            json.dump(result, f)
        print(line)
    dist.destroy_process_group()
