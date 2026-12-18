"""One model, three ways: on one GPU, tensor parallel, and tensor + sequence parallel.

All three must give the same loss and the same gradients. Dropout is switched
off for the comparison, because the three versions draw their random masks
differently.
"""
import os

import pandas as pd
import torch
import torch.distributed as dist
import tp_sp
import vanilla_tp
from layers import my_slice
from model import GPT, make_batch

LAYERS, TOKENS = 2, 64                       # small, and in fp32, so the comparison is tight

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
batch = make_batch(seed=0, tokens=TOKENS)


def build():
    torch.manual_seed(0)                     # the same weights every time, on every rank
    return GPT(layers=LAYERS).eval()


# ============================================================
# The reference: the whole model on this one GPU
# ============================================================
whole = build().cuda()
loss = whole(batch)
loss.backward()
reference = {"loss": loss.item(),
             "layer norm gain": whole.blocks[0].ln1.weight.grad.clone(),
             "query weight": whole.blocks[0].q.weight.grad[my_slice(whole.blocks[0].q.out_features)].clone()}

scale = reference["layer norm gain"].abs().max().item()         # how big a gradient is, for comparison

# ============================================================
# The two split versions, compared with it
# ============================================================
rows = []
for name, strategy in (("tensor parallel", vanilla_tp), ("tensor + sequence parallel", tp_sp)):
    model = strategy.split(build()).cuda()
    loss = model(batch)
    strategy.backward(model, loss)
    block = model.blocks[0]

    gap = lambda mine, theirs: (mine - theirs).abs().max().item()
    worst = torch.tensor([abs(strategy.total(loss) - reference["loss"]),
                          gap(block.ln1.weight.grad, reference["layer norm gain"]),
                          gap(block.q.weight.grad, reference["query weight"])], device="cuda")
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)                # the worst rank
    rows.append({"version": name, "loss": strategy.total(loss),
                 "loss differs by": worst[0].item(),
                 "gradient of a layer norm differs by": worst[1].item(),
                 "gradient of a sliced weight differs by": worst[2].item()})
    assert worst[0] < 1e-4 and worst[1:].max() < 1e-3 * scale

if rank == 0:
    pd.set_option("display.width", 200)
    print(f"whole model on one GPU: loss {reference['loss']:.6f}\n")
    print(pd.DataFrame(rows).set_index("version").T.to_string(float_format=lambda v: f"{v:.2e}" if v < 1 else f"{v:.6f}"))
    print(f"\nfor scale, the largest entry of that layer norm gradient is {scale:.2e}")
    print(f"all three agree, on every one of the {world} ranks")
dist.destroy_process_group()
