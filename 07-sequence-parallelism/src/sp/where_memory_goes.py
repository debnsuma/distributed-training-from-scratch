"""Where does the memory of one training step go? Stop at three places and look."""
import json
import os

import pandas as pd
import torch
import torch.distributed as dist
import tp_sp
import vanilla_tp
from model import GPT, make_batch

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
gb = lambda n: n / 2**30


def measure(strategy):
    """GB held at rest, added by the blocks, added by the head and the loss, and added by backward."""
    torch.manual_seed(0)
    model = strategy.split(GPT()).cuda()
    batch = make_batch(seed=0)
    seen = {}

    # A hook that notes how much memory is in use the moment a layer finishes.
    note = lambda name: lambda *_: seen.update({name: torch.cuda.memory_allocated()})
    model.blocks[-1].register_forward_hook(note("blocks"))

    torch.cuda.reset_peak_memory_stats()
    rest = torch.cuda.memory_allocated()
    loss = model(batch)
    after_loss = torch.cuda.memory_allocated()
    strategy.backward(model, loss)
    peak = torch.cuda.max_memory_allocated()

    held = torch.tensor([gb(rest), gb(seen["blocks"] - rest), gb(after_loss - seen["blocks"]),
                         gb(peak - after_loss)], device="cuda")
    dist.all_reduce(held, op=dist.ReduceOp.MAX)
    return dict(zip(("weights", "activations kept by the blocks", "the head and the loss",
                     "extra during the backward pass"), held.tolist()))


results = {"tensor parallel": measure(vanilla_tp), "tensor + sequence parallel": measure(tp_sp)}

if rank == 0:
    with open(f"memory{world}.json", "w") as f:
        json.dump({"gpus": world, "held": results}, f)
    table = pd.DataFrame(results)
    table.loc["total at the peak"] = table.sum()
    print(f"GB on the busiest of {world} GPUs, one training step\n")
    print(table.round(2).to_string())
dist.destroy_process_group()
