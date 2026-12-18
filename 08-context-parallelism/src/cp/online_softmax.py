"""Softmax attention without ever seeing a whole row of scores. Runs on the CPU, in numbers you can check by hand."""
import math

import cp
import torch

# ============================================================
# One query, four keys, arriving two at a time
# ============================================================
# The scores are logs of whole numbers, so that e to the power of each score is that whole number.
scores = torch.log(torch.tensor([[1.0, 3.0], [2.0, 6.0]]))      # block 0, then block 1
values = torch.tensor([[12.0, 24.0], [36.0, 48.0]])

all_at_once = (torch.softmax(scores.flatten(), dim=0) * values.flatten()).sum()
print("all four scores at once")
print(f"    weights {[round(w, 4) for w in torch.softmax(scores.flatten(), dim=0).tolist()]}")
print(f"    answer  {all_at_once.item():.4f}\n")

# What is carried from one block to the next: the largest score so far, the
# total weight so far, and the weighted sum of values so far.
largest, total, output = -math.inf, 0.0, 0.0
for block, (s, v) in enumerate(zip(scores, values)):
    new_largest = max(largest, s.max().item())
    shrink = math.exp(largest - new_largest)             # the old sums, measured against the new largest
    weights = torch.exp(s - new_largest)
    total = total * shrink + weights.sum().item()
    output = output * shrink + (weights * v).sum().item()
    largest = new_largest
    print(f"after block {block}: largest score = ln {math.exp(largest):.0f}, "
          f"total weight = {total:.4f}, weighted sum = {output:.4f}")

one_block_at_a_time = output / total
print(f"\ndivide once at the end: {output:.4f} / {total:.4f} = {one_block_at_a_time:.4f}")
assert math.isclose(one_block_at_a_time, all_at_once.item(), rel_tol=1e-6)

# ============================================================
# The same idea on real queries, keys and values, with the causal mask
# ============================================================
torch.manual_seed(0)
tokens, block = 8, 2
q, k, v = torch.randn(3, 1, 1, tokens, 4)
where = torch.arange(tokens)

state = cp.start(q)
for begin in range(0, tokens, block):
    piece = slice(begin, begin + block)
    cp.absorb(state, q, k[..., piece, :], v[..., piece, :], where, where[piece])
gap = (cp.finish(state) - cp.ordinary(q, k, v, where, where)).abs().max().item()

print(f"\n{tokens} tokens, {tokens // block} blocks of {block}, causal mask: "
      f"largest difference from ordinary attention {gap:.1e}")
assert gap < 1e-6
