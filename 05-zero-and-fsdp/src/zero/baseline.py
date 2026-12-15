from tiny import *

model = build_model()
adam = {name: Adam(p) for name, p in model.named_parameters()}       # full optimizer state

for step in range(STEPS):
    x, targets = my_batch(step)
    loss_fn(model(x), targets).backward()                            # full gradient
    grads = count(p.grad for p in model.parameters())

    for name, p in model.named_parameters():
        averaged = all_reduce(p.grad)                                # everyone gets everything
        p.data = adam[name].step(averaged).clone()                   # everyone updates everything
        p.grad = None

report("baseline", model.parameters(), count(model.parameters()), grads,
       optimizer=3 * count(a.w for a in adam.values()))
