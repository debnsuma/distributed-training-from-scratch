"""usage: ddp.py [bucket_cap_mb] [copy|view]"""
from model import *
from torch.nn.parallel import DistributedDataParallel

bucket_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 25
as_view = len(sys.argv) > 2 and sys.argv[2] == "view"

model, x, y = setup()
model = DistributedDataParallel(model, bucket_cap_mb=bucket_mb, gradient_as_bucket_view=as_view)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)


def step():
    with record_function("forward"):
        loss = (model(x) - y).pow(2).mean()
    optimizer.zero_grad()

    with record_function("backward"):
        loss.backward()                       # all-reduces fire in here, bucket by bucket
        torch.cuda.synchronize()

    with record_function("optimizer"):
        optimizer.step()
        torch.cuda.synchronize()


measure(step, f"ddp_{bucket_mb}_{'view' if as_view else 'copy'}")
