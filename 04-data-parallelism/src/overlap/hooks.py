from model import *

model, x, y = setup()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
world = dist.get_world_size()
pending = []


def send_when_ready(p):
    pending.append(dist.all_reduce(p.grad, async_op=True))     # returns at once


for p in model.parameters():
    p.register_post_accumulate_grad_hook(send_when_ready)


def step():
    with record_function("forward"):
        loss = (model(x) - y).pow(2).mean()
    optimizer.zero_grad()

    with record_function("backward"):
        loss.backward()                       # every hook fires in here
        for work in pending:
            work.wait()
        pending.clear()
        for p in model.parameters():
            p.grad /= world
        torch.cuda.synchronize()

    with record_function("optimizer"):
        optimizer.step()
        torch.cuda.synchronize()


measure(step, "hooks")
