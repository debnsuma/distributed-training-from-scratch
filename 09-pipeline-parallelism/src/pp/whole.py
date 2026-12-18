"""The whole model on one GPU: the answer every pipeline has to reproduce, and the speed to beat.

usage: whole.py 8        (8 microbatches in a step)
"""
import sys

import pp
import torch

STEPS = 4
microbatches = int(sys.argv[1])
model = pp.stage(range(pp.LAYERS))
optimizer = torch.optim.Adam(model.parameters(), lr=pp.LEARNING_RATE)
seconds, gradients, losses = [], None, []

for step in range(STEPS):
    begin = pp.now()
    total = 0.0
    for i in range(microbatches):                      # gradients add up over the microbatches
        tokens, targets = pp.microbatch(step, i)
        loss = pp.loss_of(model(tokens), targets, microbatches)
        loss.backward()
        total += loss.item()
    gradients = gradients or pp.squared_gradients(model)   # kept from the first step, to compare
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    seconds.append(pp.now() - begin)
    losses.append(total)

step_s = pp.median(seconds[1:])
result = {"mode": "whole", "gpus": 1, "microbatches": microbatches,
          "params": sum(p.numel() for p in model.parameters()),
          "peak_gb": [torch.cuda.max_memory_allocated() / 2**30], "ms": 1000 * step_s,
          "tokens_per_s": pp.tokens_per_second(microbatches, step_s),
          "squared_gradients": gradients, "losses": losses}
pp.save(f"whole-{microbatches}", result,
        f"one GPU, {result['params'] / 1e6:.0f}M parameters, {microbatches} microbatches: "
        f"peak {result['peak_gb'][0]:.1f} GB, {result['ms']:.0f} ms a step, "
        f"{result['tokens_per_s']:,.0f} tokens per second")
