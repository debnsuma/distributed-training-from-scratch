from tiny import *

model = build_model()
adam = {name: Adam(my_slice(p)) for name, p in model.named_parameters()}
kept = {}                                                            # gradient slices I own


def scatter_when_ready(name):
    def hook(p):
        kept[name] = reduce_scatter(p.grad)                          # fires during the backward
        p.grad = None                                                # the full gradient is gone
    return hook


for name, p in model.named_parameters():
    p.register_post_accumulate_grad_hook(scatter_when_ready(name))

for step in range(STEPS):
    x, targets = my_batch(step)
    loss_fn(model(x), targets).backward()
    grads = count(kept.values())

    for name, p in model.named_parameters():
        updated = adam[name].step(kept.pop(name))
        p.data = all_gather(updated, p.shape)

report("zero2", model.parameters(), count(model.parameters()), grads,
       optimizer=3 * count(a.w for a in adam.values()))
