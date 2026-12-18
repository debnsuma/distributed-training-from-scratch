"""Train the dense model or the mixture-of-experts model on the made-up text, on one GPU.

usage: train.py dense
       train.py moe [balance]       (balance is the weight of the penalty that evens out the experts, default 0.01)
"""
import json
import sys
import time

import moe
import torch

STEPS, BATCH, REPORT_EVERY = 1500, 64, 100
kind = sys.argv[1]
balance = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
name = "dense" if kind == "dense" else f"moe-{balance:g}"

torch.manual_seed(0)
model = moe.LanguageModel(mixture=kind == "moe", balance=balance).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
total, used = moe.count(model)
losses, seconds = [], []

for step in range(STEPS):
    tokens, _ = moe.text(BATCH, seed=step + 1)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, penalty = model(tokens)
    (loss + model.balance * penalty).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    seconds.append(time.perf_counter() - begin)
    if step % REPORT_EVERY == 0 or step == STEPS - 1:
        losses.append((step, loss.item()))

# ============================================================
# Text the model has not seen: its loss, and where the router sent each topic
# ============================================================
model.eval()
tokens, topic = moe.text(512, seed=0)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    held_out = model(tokens)[0].item()

result = {"model": name, "params": total, "params_used": used, "losses": losses, "held_out": held_out,
          "best": moe.BEST_LOSS, "ms": 1000 * sorted(seconds)[len(seconds) // 2],
          "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
line = (f"{name}: {total / 1e6:.1f}M weights, {used / 1e6:.1f}M used per token, "
        f"loss on unseen text {held_out:.3f} (best possible {moe.BEST_LOSS:.3f}), {result['ms']:.1f} ms a step")

if model.mixture:
    last = model.blocks[-1].feed_forward.chosen                        # (sequences, tokens, TOP_K)
    visits = torch.zeros(moe.TOPICS, moe.EXPERTS)
    for t in range(moe.TOPICS):
        visits[t] = torch.bincount(last[topic == t].flatten(), minlength=moe.EXPERTS).float().cpu()
    result["visits_by_topic"] = (visits / visits.sum(dim=1, keepdim=True)).tolist()
    result["share"] = (visits.sum(dim=0) / visits.sum()).tolist()
    line += ", share of visits per expert in the last layer " + " ".join(f"{s:.0%}" for s in result["share"])

with open(f"{name}.json", "w") as f:
    json.dump(result, f)
print(line)
