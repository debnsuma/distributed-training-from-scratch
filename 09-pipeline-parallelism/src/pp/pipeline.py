"""A pipeline: every GPU is one stage, and several microbatches are in flight at once.

Each rank holds its own layers and nothing else. It receives an activation
from the stage before it, runs its layers, and sends the result on. On the way
back it receives a gradient from the stage after it and sends one to the stage
before it.

usage: pipeline.py fill-drain 8      (the schedule, then the microbatches in a step)
       pipeline.py 1f1b 8
"""
import sys

import pp
import torch
import torch.distributed as dist

STEPS = 4
schedule, microbatches = sys.argv[1], int(sys.argv[2])
rank, stages = pp.join()
first, last = rank == 0, rank == stages - 1
model = pp.stage(pp.cut(stages)[rank])
optimizer = torch.optim.Adam(model.parameters(), lr=pp.LEARNING_RATE)
shape = (pp.SEQUENCES, pp.CONTEXT, pp.HIDDEN)             # what travels between two stages
held = {}                                                 # microbatch -> (what came in, what went out)


# ============================================================
# The four messages a stage can send or receive
# ============================================================

def send(tensor, to):
    return dist.P2POp(dist.isend, tensor, to)


def receive(to_fill, source):
    return dist.P2POp(dist.irecv, to_fill, source)


def talk(*messages):
    """Send and receive everything listed, together, and wait until it is all done."""
    messages = [m for m in messages if m is not None]
    if messages:
        for request in dist.batch_isend_irecv(messages):
            request.wait()


def activation_in():
    return None if first else torch.empty(shape, device="cuda")


def gradient_in():
    return None if last else torch.empty(shape, device="cuda")


# ============================================================
# One forward pass and one backward pass of this stage
# ============================================================

def forward(step, i, came_in):
    """Run my layers on microbatch i. Returns what to send on, or None on the last stage."""
    tokens, targets = pp.microbatch(step, i)
    if first:
        came_in = tokens
    else:
        came_in.requires_grad_()                          # so that autograd works out the gradient to send back
    out = model(came_in)
    if last:
        out = pp.loss_of(out, targets, microbatches)
    held[i] = (came_in, out)
    return None if last else out.detach()


def backward(i, gradient):
    """Backward pass of microbatch i through my layers. Returns the gradient to send back, or None."""
    came_in, out = held.pop(i)                            # after this the activations of i can be freed
    out.backward(gradient)
    return None if first else came_in.grad


# ============================================================
# The two timetables
# ============================================================

def fill_drain(step):
    """Every forward pass first, then every backward pass."""
    for i in range(microbatches):
        came_in = activation_in()
        talk(None if first else receive(came_in, rank - 1))
        out = forward(step, i, came_in)
        talk(None if last else send(out, rank + 1))
    for i in range(microbatches):
        gradient = gradient_in()
        talk(None if last else receive(gradient, rank + 1))
        back = backward(i, gradient)
        talk(None if first else send(back, rank - 1))


def one_f_one_b(step):
    """A few forward passes to fill the pipeline, then one forward and one backward in turn."""
    ahead = pp.warmup(rank, stages, microbatches)
    came_in = None

    for i in range(ahead):                                # fill
        came_in = activation_in()
        talk(None if first else receive(came_in, rank - 1))
        out = forward(step, i, came_in)
        talk(None if last else send(out, rank + 1))

    if ahead < microbatches:
        came_in = activation_in()
        talk(None if first else receive(came_in, rank - 1))
    for i in range(ahead, microbatches):                  # one forward, one backward
        out = forward(step, i, came_in)
        gradient = gradient_in()
        talk(None if last else send(out, rank + 1),       # my result goes forward while
             None if last else receive(gradient, rank + 1))   # a gradient for an older microbatch comes back
        back = backward(i - ahead, gradient)
        more = i + 1 < microbatches
        came_in = activation_in() if more else None
        talk(None if first else send(back, rank - 1),
             None if first or not more else receive(came_in, rank - 1))

    for i in range(microbatches - ahead, microbatches):   # drain
        gradient = gradient_in()
        talk(None if last else receive(gradient, rank + 1))
        back = backward(i, gradient)
        talk(None if first else send(back, rank - 1))


run = fill_drain if schedule == pp.FILL_DRAIN else one_f_one_b
seconds, gradients = [], None
for step in range(STEPS):
    dist.barrier()
    begin = pp.now()
    run(step)
    gradients = gradients or pp.squared_gradients(model)
    optimizer.step()                                      # every stage updates its own layers, no messages needed
    optimizer.zero_grad(set_to_none=True)
    dist.barrier()
    seconds.append(pp.now() - begin)

# ============================================================
# Compare with one GPU, and report
# ============================================================
step_s = pp.median(seconds[1:])
peaks = pp.from_every_rank(torch.cuda.max_memory_allocated() / 2**30)
mine = torch.tensor(gradients + [0.0] * (pp.LAYERS - len(gradients)), device="cuda", dtype=torch.float64)
everyone = torch.empty(stages * pp.LAYERS, device="cuda", dtype=torch.float64)
dist.all_gather_into_tensor(everyone, mine)

if rank == 0:
    spans = pp.cut(stages)
    gradients = [everyone[s * pp.LAYERS + j].item() for s in range(stages) for j in range(len(spans[s]))]
    whole = pp.load(f"whole-{microbatches}")
    error = None
    if whole:
        error = max(abs(a - b) / b for a, b in zip(gradients, whole["squared_gradients"]))
    result = {"mode": schedule, "gpus": stages, "microbatches": microbatches, "peak_gb": peaks,
              "ms": 1000 * step_s, "tokens_per_s": pp.tokens_per_second(microbatches, step_s), "error": error}
    checked = "" if error is None else f", gradients differ from one GPU by at most {error:.1e}"
    pp.save(f"{schedule}-{stages}-{microbatches}", result,
            f"{schedule} on {stages} GPUs, {microbatches} microbatches: peak per GPU "
            f"{', '.join(f'{p:.1f}' for p in peaks)} GB, {result['ms']:.0f} ms a step, "
            f"{result['tokens_per_s']:,.0f} tokens per second{checked}")
dist.destroy_process_group()
