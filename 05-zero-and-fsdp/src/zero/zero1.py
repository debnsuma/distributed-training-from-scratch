from tiny import *

model = build_model()
adam = {name: Adam(my_slice(p)) for name, p in model.named_parameters()}    # only my 1/N

for step in range(STEPS):
    x, targets = my_batch(step)
    loss_fn(model(x), targets).backward()                            # still the full gradient
    grads = count(p.grad for p in model.parameters())

    for name, p in model.named_parameters():
        mine = reduce_scatter(p.grad)                                # my slice of the average
        updated = adam[name].step(mine)                              # update only what I own
        p.data = all_gather(updated, p.shape)                        # rebuild the full weights
        p.grad = None

report("zero1", model.parameters(), count(model.parameters()), grads,
       optimizer=3 * count(a.w for a in adam.values()))
