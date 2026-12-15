"""One ZeRO-1 step on one weight matrix, printed number by number. Run with 2 ranks."""
from tiny import *

NAME = "0.q.weight"                                   # the query projection, 4 by 4

model = build_model()
weight = dict(model.named_parameters())[NAME]
adam = Adam(my_slice(weight))                         # optimizer state for my half only


def everyone(mine):
    """What every rank holds, stacked, so rank 0 can print it."""
    out = torch.empty(WORLD * mine.numel(), device="cuda")
    dist.all_gather_into_tensor(out, mine.detach().flatten().contiguous())
    return out.view(WORLD, *mine.shape)


def rows(tensor):
    return [[round(v, 4) for v in row] for row in tensor.tolist()]


x, targets = my_batch(0)
loss_fn(model(x), targets).backward()                 # each rank: a full gradient from its own data
local = everyone(weight.grad)

mine = reduce_scatter(weight.grad)                    # each rank: its half of the average
scattered = everyone(mine)

before = adam.w.clone()
updated = adam.step(mine)                             # each rank: Adam on its half
m, v = everyone(adam.m), everyone(adam.v)

weight.data = all_gather(updated, weight.shape)       # everyone: the whole matrix again
after = everyone(weight.data)

if RANK == 0:
    for r in range(WORLD):
        print(f"rank {r} computed this gradient from its own batch:")
        for row in rows(local[r]):
            print(f"    {row}")
    print("the average of the two, which no rank ever holds in full:")
    for row in rows(local.mean(0)):
        print(f"    {row}")
    for r in range(WORLD):
        print(f"after the reduce-scatter, rank {r} holds {scattered[r].numel()} values:")
        print(f"    {[round(g, 4) for g in scattered[r].tolist()]}")

    g, w0 = scattered[0][0].item(), before[0].item()
    print("rank 0 runs Adam on its first weight:")
    print(f"    gradient {g:.4f}, momentum {m[0][0].item():.5f}, variance {v[0][0].item():.8f}")
    print(f"    weight {w0:.4f} -> {updated[0].item():.4f}")
    print(f"after the all-gather, both ranks hold the same matrix: {torch.equal(after[0], after[1])}")
    for row in rows(after[0]):
        print(f"    {row}")

    with open("one_step.json", "w") as f:
        json.dump({"name": NAME, "local": [rows(g) for g in local], "average": rows(local.mean(0)),
                   "scattered": [[round(g, 4) for g in s.tolist()] for s in scattered],
                   "gradient": g, "momentum": m[0][0].item(), "variance": v[0][0].item(),
                   "before": w0, "after": updated[0].item(),
                   "lr": adam.lr, "weights": rows(after[0])}, f)
dist.destroy_process_group()
