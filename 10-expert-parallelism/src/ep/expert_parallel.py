"""Expert parallelism: every rank holds some of the experts and some of the tokens.

A token is routed where it lives. If the expert it chose is on another rank,
the token travels there, is processed, and its answer travels back.

usage: expert_parallel.py tiny [skew]     (the size, then how hard to tilt the router towards expert 0)
"""
import sys

import ep
import torch
import torch.distributed as dist

REPEATS = 5
size = sys.argv[1]
skew = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
rank, world = ep.join()
hidden, inner, experts, batch = ep.SIZES[size]
each = experts // world
mine = range(rank * each, (rank + 1) * each)              # the experts this rank holds
x = ep.tokens_of(rank, world, size)
router = ep.router(size, skew)
weights = {e: ep.expert(e, size) for e in mine}
torch.cuda.reset_peak_memory_stats()
clock = {}


def timed(phase, begin):
    clock[phase] = clock.get(phase, 0.0) + ep.now() - begin
    return ep.now()


def layer(x):
    """One mixture-of-experts layer, with the experts spread over the ranks."""
    t = ep.now()

    # 1. Route, here, with my own copy of the router. No messages.
    chosen, share = ep.route(x, router)
    token = torch.arange(len(x), device="cuda").repeat_interleave(ep.TOP_K)   # one visit per (token, expert)
    wanted = chosen.flatten()
    order = (wanted // each).argsort(stable=True)         # group the visits by the rank they are going to
    token, wanted = token[order], wanted[order]
    leaving = torch.bincount(wanted // each, minlength=world).tolist()
    arriving = ep.counts_from_everyone(leaving)
    t = timed("route", t)

    # 2. Dispatch: every visit goes to the rank that holds its expert.
    visitors = ep.Exchange.apply(x[token], leaving, arriving)
    which = ep.Exchange.apply(wanted, leaving, arriving)
    t = timed("dispatch", t)

    # 3. Each of my experts works on the visits that asked for it.
    answers = torch.zeros_like(visitors)
    for e in mine:
        rows = (which == e).nonzero().squeeze(1)
        answers[rows] = ep.run_expert(weights[e], visitors[rows])
    t = timed("experts", t)

    # 4. Return: every answer goes back to the rank its token lives on.
    back = ep.Exchange.apply(answers, arriving, leaving)
    t = timed("return", t)

    # 5. Combine, here: each token adds up its answers, weighted by the router's shares.
    weight = share.flatten()[order, None]
    out = torch.zeros_like(x).index_add(0, token, weight * back)
    timed("combine", t)
    return out, leaving, arriving


with torch.no_grad():                                     # the first run sets up the connections
    layer(x)
clock.clear()
torch.cuda.reset_peak_memory_stats()
dist.barrier()
begin = ep.now()
for _ in range(REPEATS):
    with torch.no_grad():
        out, leaving, arriving = layer(x)
seconds = (ep.now() - begin) / REPEATS
phases = {phase: [1000 * s for s in ep.from_every_rank(spent / REPEATS)] for phase, spent in clock.items()}
peak = ep.from_every_rank(torch.cuda.max_memory_allocated() / 2**30)

# ============================================================
# One more pass with gradients, to compare with one GPU
# ============================================================
out, leaving, arriving = layer(x)
out.pow(2).sum().backward()
dist.all_reduce(router[0].grad)                           # the router is a copy on every rank, so its gradients add up
gradients = torch.zeros(experts, device="cuda", dtype=torch.float64)
for e in mine:
    gradients[e] = sum(w.grad.double().pow(2).sum() for w in weights[e])
dist.all_reduce(gradients)

crossing = sum(n for r, n in enumerate(leaving) if r != rank)
result = {"mode": "expert parallel", "size": size, "gpus": world, "experts": experts, "tokens": batch,
          "skew": skew, "ms": 1000 * ep.across_ranks(seconds), "phases_ms": phases, "peak_gb": peak,
          "expert_gb": each * 2 * hidden * inner * ep.FLOAT_BYTES / 2**30,
          "visits_in": ep.from_every_rank(sum(arriving)),
          "sent_mb": ep.from_every_rank(2 * crossing * hidden * ep.FLOAT_BYTES / 2**20),
          "output": ep.from_every_rank(out.double().pow(2).sum().item())}

if rank == 0:
    whole = ep.load(f"whole-{size}-{world}") if skew == 0 else None
    if whole:
        def worst(ours, theirs):
            return max(abs(a - b) / b for a, b in zip(ours, theirs))
        result["error"] = max(worst(result["output"], whole["output"]),
                              worst(gradients.tolist(), whole["expert_gradient"]),
                              worst([router[0].grad.double().pow(2).sum().item()], [whole["router_gradient"]]))
    checked = f", outputs and gradients differ from one GPU by at most {result['error']:.1e}" if whole else ""
    busiest = max(result["visits_in"])
    ep.save(f"ep-{size}-{world}-{skew:g}", result,
            f"{world} GPUs, {experts} experts, {batch:,} tokens: the experts take {result['expert_gb']:.2f} GB "
            f"per GPU, peak {max(peak):.2f} GB, {result['ms']:.1f} ms, "
            f"busiest GPU handles {busiest:,.0f} of {ep.TOP_K * batch:,} visits{checked}")
dist.destroy_process_group()
