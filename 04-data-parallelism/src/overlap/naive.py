from model import *

model, x, y = setup()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
world = dist.get_world_size()


def step():
    with record_function("forward"):
        loss = (model(x) - y).pow(2).mean()
    optimizer.zero_grad()

    with record_function("backward"):
        loss.backward()
        torch.cuda.synchronize()              # every gradient exists before we go on

    with record_function("sync"):
        for p in model.parameters():          # only now does the network start
            dist.all_reduce(p.grad)
            p.grad /= world
        torch.cuda.synchronize()

    with record_function("optimizer"):
        optimizer.step()
        torch.cuda.synchronize()


measure(step, "naive")
