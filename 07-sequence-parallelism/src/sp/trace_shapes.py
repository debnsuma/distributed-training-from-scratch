"""Follow one activation through one block and write down its shape at every stop.

Nothing here is a formula. A hook records the real tensor that comes out of
every layer of the first block, once for each version of the model.
"""
import json
import os

import pandas as pd
import torch
import torch.distributed as dist
import tp_sp
import vanilla_tp
from config import TOKENS
from model import GPT, make_batch

BETWEEN, INSIDE, COPY = "between the split layers", "inside the split layers", "gathered copy"

# stop on the way, the layer to watch, whether to take what goes in or what comes out, where it sits
STOPS = (
    ("block input", "ln1", "in", BETWEEN),
    ("layer norm 1", "ln1", "out", BETWEEN),
    ("what Q, K and V read", "q", "in", COPY),
    ("Q", "q", "out", INSIDE),
    ("K", "k", "out", INSIDE),
    ("V", "v", "out", INSIDE),
    ("attention weights", "weigh", "out", INSIDE),
    ("output projection", "o", "out", BETWEEN),
    ("dropout 1", "drop", "out", BETWEEN),
    ("layer norm 2", "ln2", "out", BETWEEN),
    ("what the up projection reads", "up", "in", COPY),
    ("up projection", "up", "out", INSIDE),
    ("GELU", "gelu", "out", INSIDE),
    ("down projection", "down", "out", BETWEEN),
    ("dropout 2", "drop", "out", BETWEEN),
)

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()


def trace(strategy):
    """Run one forward pass and return {stop: shape} for the first block."""
    torch.manual_seed(0)
    model = strategy.split(GPT(layers=1)).cuda()
    seen = {}

    def watch(layer):
        def hook(module, inputs, output):
            seen.setdefault((layer, "in"), []).append(tuple(inputs[0].shape))
            seen.setdefault((layer, "out"), []).append(tuple(output.shape))
        return hook

    for layer, module in model.blocks[0].named_children():
        module.register_forward_hook(watch(layer))
    with torch.no_grad():
        model(make_batch(seed=0))

    visits = {}                                  # dropout is visited twice, in order
    shapes = {}
    for stop, layer, side, _ in STOPS:
        n = visits.get((layer, side), 0)
        shapes[stop] = seen[(layer, side)][n]
        visits[(layer, side)] = n + 1
    return shapes


plain, sequence = trace(vanilla_tp), trace(tp_sp)

if rank == 0:
    size = lambda shape: int(torch.tensor(shape).prod())
    rows = [{"stop": stop, "where": where,
             "tensor parallel": plain[stop], "with sequence parallelism": sequence[stop],
             "elements, TP": size(plain[stop]), "elements, TP + SP": size(sequence[stop])}
            for stop, _, _, where in STOPS]
    # In plain tensor parallelism the split layers read the layer norm's own output. No copy is made.
    for row in rows:
        if row["where"] == COPY:
            row["elements, TP"] = 0
    table = pd.DataFrame(rows).set_index("stop")
    table["kept"] = [f"{b / a:.0%}" if a else "new" for a, b in zip(table["elements, TP"], table["elements, TP + SP"])]

    with open(f"shapes{world}.json", "w") as f:
        json.dump({"gpus": world, "tokens": TOKENS, "rows": rows}, f)

    pd.set_option("display.width", 220)
    print(f"One block, {world} GPUs, shapes are (batch, tokens, hidden) on one GPU\n")
    print(table[["tensor parallel", "with sequence parallelism", "kept"]].to_string())

    mib = lambda column: table.groupby("where")[column].sum() * 4 / 2**20           # fp32, 4 bytes each
    totals = pd.DataFrame({"TP, MiB": mib("elements, TP"), "TP + SP, MiB": mib("elements, TP + SP")})
    totals.loc["total"] = totals.sum()
    print(f"\nAdded up, for this one block on one GPU:\n\n{totals.round(1).to_string()}")
dist.destroy_process_group()
