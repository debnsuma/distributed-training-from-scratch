"""The model cut across GPUs, with one microbatch travelling through at a time.

One process drives every GPU. The activation hops from GPU to GPU on the way
forward, and autograd follows the same path back.

usage: naive.py 4 8      (4 stages, 8 microbatches in a step)
"""
import sys

import pp
import torch

STEPS = 4
stages, microbatches = int(sys.argv[1]), int(sys.argv[2])
devices = [f"cuda:{s}" for s in range(stages)]
parts = [pp.stage(layers, device) for layers, device in zip(pp.cut(stages), devices)]
optimizers = [torch.optim.Adam(part.parameters(), lr=pp.LEARNING_RATE) for part in parts]
seconds, gradients = [], None

for step in range(STEPS):
    begin = pp.now()
    for i in range(microbatches):
        tokens, targets = pp.microbatch(step, i, devices[0])
        x = tokens
        for part, device in zip(parts, devices):          # forward: hop from GPU to GPU
            x = part(x.to(device))
        pp.loss_of(x, targets.to(devices[-1]), microbatches).backward()   # backward: the same path in reverse
    gradients = gradients or [g for part in parts for g in pp.squared_gradients(part)]
    for optimizer in optimizers:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    for device in devices:
        torch.cuda.synchronize(device)
    seconds.append(pp.now() - begin)

step_s = pp.median(seconds[1:])
whole = pp.load(f"whole-{microbatches}")
error = None
if whole:
    error = max(abs(a - b) / b for a, b in zip(gradients, whole["squared_gradients"]))
result = {"mode": "naive", "gpus": stages, "microbatches": microbatches,
          "peak_gb": [torch.cuda.max_memory_allocated(d) / 2**30 for d in devices],
          "ms": 1000 * step_s, "tokens_per_s": pp.tokens_per_second(microbatches, step_s), "error": error}
checked = "" if error is None else f", gradients differ from one GPU by at most {error:.1e}"
pp.save(f"naive-{stages}-{microbatches}", result,
        f"{stages} GPUs, one microbatch at a time: peak {max(result['peak_gb']):.1f} GB on the fullest GPU, "
        f"{result['ms']:.0f} ms a step, {result['tokens_per_s']:,.0f} tokens per second{checked}")
