"""What every pipeline script here shares: the model as a list of layers, the cut into stages, and the two timetables."""
import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

BLOCKS, HIDDEN, HEADS, VOCAB, CONTEXT = 24, 1024, 16, 16384, 256
SEQUENCES = 8                 # sequences in one microbatch
LEARNING_RATE = 1e-4
FILL_DRAIN, ONE_F_ONE_B = "fill-drain", "1f1b"


# ============================================================
# The model, written as a list so that it can be cut anywhere
# ============================================================

class Embed(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(VOCAB, HIDDEN)
        self.position = nn.Embedding(CONTEXT, HIDDEN)

    def forward(self, tokens):
        return self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN)
        self.qkv, self.out = nn.Linear(HIDDEN, 3 * HIDDEN), nn.Linear(HIDDEN, HIDDEN)
        self.up, self.down = nn.Linear(HIDDEN, 4 * HIDDEN), nn.Linear(4 * HIDDEN, HIDDEN)

    def forward(self, x):
        batch, tokens, _ = x.shape
        q, k, v = (t.view(batch, tokens, HEADS, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, tokens, HIDDEN))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.logits = nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, VOCAB, bias=False)

    def forward(self, x):
        return self.logits(self.norm(x))


LAYERS = BLOCKS + 2           # the embedding, the blocks, the head


def layer(index):
    """Build one layer. Seeded by its index, so every script builds the same weights for it."""
    torch.manual_seed(index)
    if index == 0:
        return Embed()
    return Head() if index == LAYERS - 1 else Block()


def cut(stages):
    """Which layers each stage holds: the blocks shared out evenly, the embedding first, the head last."""
    assert BLOCKS % stages == 0, f"{BLOCKS} blocks do not split evenly into {stages} stages"
    each = BLOCKS // stages
    spans = [range(1 + s * each, 1 + (s + 1) * each) for s in range(stages)]
    spans[0] = range(0, spans[0].stop)
    spans[-1] = range(spans[-1].start, LAYERS)
    return spans


def stage(layers, device="cuda"):
    return nn.Sequential(*[layer(i) for i in layers]).to(device)


def microbatch(step, index, device="cuda"):
    """Made-up tokens for one microbatch: the inputs, and the same tokens moved one place on as targets."""
    seed = torch.Generator().manual_seed(1000 * step + index)
    tokens = torch.randint(VOCAB, (SEQUENCES, CONTEXT + 1), generator=seed).to(device)
    return tokens[:, :-1], tokens[:, 1:]


def loss_of(logits, targets, microbatches):
    """Cross entropy for one microbatch, scaled so that the microbatches of a step add up to their mean."""
    return F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1)) / microbatches


def squared_gradients(model):
    """One number per layer: the sum of its squared gradients. Used to compare two ways of training."""
    return [sum(p.grad.double().pow(2).sum().item() for p in part.parameters()) for part in model]


# ============================================================
# The timetables
# ============================================================

def warmup(stage_index, stages, microbatches):
    """How many forward passes a stage runs under 1F1B before its first backward pass."""
    return min(stages - stage_index - 1, microbatches)


def timetable(schedule, stages, microbatches):
    """Who does what, and when, if a forward and a backward pass each take one tick.

    Returns one row per stage. Each row is a list of ticks holding "F3" (forward
    pass of microbatch 3), "B3", or "" when the stage has nothing it can do.
    A stage can run a forward pass once the stage before it has finished that
    microbatch, and a backward pass once the stage after it has.
    """
    order = [_order(schedule, s, stages, microbatches) for s in range(stages)]
    done, rows, tick = {}, [[] for _ in range(stages)], 0
    while any(order):
        finished = []
        for s in range(stages):
            job = order[s][0] if order[s] else None
            ready = job and _ready(job, s, stages, done, tick)
            rows[s].append(f"{job[0]}{job[1]}" if ready else "")
            if ready:
                finished.append((order[s].pop(0), s))
        for job, s in finished:
            done[(job, s)] = tick
        tick += 1
    return rows


def _order(schedule, s, stages, microbatches):
    forward = [("F", i) for i in range(microbatches)]
    backward = [("B", i) for i in range(microbatches)]
    if schedule == FILL_DRAIN:
        return forward + backward
    first = warmup(s, stages, microbatches)
    steady = [job for pair in zip(forward[first:], backward) for job in pair]
    return forward[:first] + steady + backward[microbatches - first:]


def _ready(job, s, stages, done, tick):
    kind, i = job
    if kind == "F":
        return s == 0 or done.get((job, s - 1), tick) < tick
    if s == stages - 1:
        return done.get((("F", i), s), tick) < tick
    return done.get((job, s + 1), tick) < tick


def idle_share(rows):
    """The share of all stage-ticks in which a stage had nothing to do: the bubble."""
    ticks = sum(len(row) for row in rows)
    return sum(cell == "" for row in rows for cell in row) / ticks


def most_held(row):
    """The most microbatches a stage holds at once: forward done, backward still to come."""
    held = peak = 0
    for cell in row:
        held += {"F": 1, "B": -1}.get(cell[:1], 0)
        peak = max(peak, held)
    return peak


# ============================================================
# Starting a rank, measuring, reporting
# ============================================================

def join():
    """Start this rank. Returns (rank, number of ranks)."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    return dist.get_rank(), dist.get_world_size()


def from_every_rank(value):
    """One number per rank goes in, the list of all of them comes out."""
    mine = torch.tensor([float(value)], device="cuda", dtype=torch.float64)
    everyone = torch.empty(dist.get_world_size(), device="cuda", dtype=torch.float64)
    dist.all_gather_into_tensor(everyone, mine)
    return everyone.tolist()


def now(device=None):
    torch.cuda.synchronize(device)
    return time.perf_counter()


def median(values):
    return sorted(values)[len(values) // 2]


def tokens_per_second(microbatches, seconds):
    return microbatches * SEQUENCES * CONTEXT / seconds


def save(name, result, line):
    with open(f"{name}.json", "w") as f:
        json.dump(result, f)
    print(line)


def load(name):
    if not os.path.exists(f"{name}.json"):
        return None
    with open(f"{name}.json") as f:
        return json.load(f)
