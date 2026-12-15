from tiny import *

model = build_model()
shapes = {name: p.shape for name, p in model.named_parameters()}
shard = {name: my_slice(p) for name, p in model.named_parameters()}  # the weights I own
adam = {name: Adam(s) for name, s in shard.items()}
units = list(model.named_children())            # attention block, feed-forward block, head


def gather(prefix, unit):
    for name, p in unit.named_parameters():
        key = f"{prefix}.{name}"
        p.data = all_gather(shard[key], shapes[key])                 # borrow the full weights


def flush(unit):
    for p in unit.parameters():
        p.data = torch.empty(0, device="cuda")                       # give them back


for prefix, unit in units:
    flush(unit)                                                      # at rest nobody has the model

for step in range(STEPS):
    x, targets = my_batch(step)

    inputs = []
    for prefix, unit in units:                                       # forward
        gather(prefix, unit)
        inputs.append(x)
        with torch.no_grad():
            x = unit(x)
        flush(unit)

    upstream, grads = None, 0
    for (prefix, unit), x_in in zip(reversed(units), reversed(inputs)):    # backward
        gather(prefix, unit)
        x_in.requires_grad_()
        out = unit(x_in)
        if upstream is None:
            loss_fn(out, targets).backward()
        else:
            out.backward(upstream)
        upstream = x_in.grad

        for name, p in unit.named_parameters():
            key = f"{prefix}.{name}"
            mine = reduce_scatter(p.grad)
            shard[key] = adam[key].step(mine)                        # no all-gather after this
            grads += mine.numel()
            p.grad = None
        flush(unit)

# Rebuild the full weights once, only so they can be compared with the other stages.
weights = [all_gather(shard[key], shapes[key], counted=False) for key in shapes]
report("zero3", weights, count(shard.values()), grads,
       optimizer=3 * count(a.w for a in adam.values()))
