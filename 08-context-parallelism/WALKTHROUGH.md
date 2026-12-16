# Context parallelism, a concrete walkthrough with actual numbers

Sixteen tokens, four GPUs, one attention head, followed through ring attention with
every number written out. Every number on this page was computed, and the ring's answer
is checked against ordinary attention.
[`01_context_parallelism_from_scratch.ipynb`](01_context_parallelism_from_scratch.ipynb)
runs the same thing on real GPUs at real sizes.

## The problem: why context parallelism is needed

Tensor parallelism splits the model's weights. Sequence parallelism shrinks the
activations between the large layers. One tensor escapes both: the attention scores,
with shape `(batch, heads, tokens, tokens)`. It grows with the square of the sequence
length.

For a batch of 1 and 32 heads, at 2 bytes a score:

| Sequence length | Score table | Memory, one layer |
|---|---|---|
| 1,024 | 1,024 x 1,024 x 32 heads | 64 MiB |
| 4,096 | 4,096 x 4,096 x 32 heads | 1 GiB |
| 16,384 | 16,384 x 16,384 x 32 heads | 16 GiB |
| 65,536 | 65,536 x 65,536 x 32 heads | 256 GiB |
| 131,072 | 131,072 x 131,072 x 32 heads | 1,024 GiB |

![Double the prompt and the score table gets four times bigger](../assets/diagrams/cp-square.svg)

Neither earlier technique helps. Tensor parallelism splits the heads, giving
`(batch, heads/N, tokens, tokens)` per GPU, which still has the square in it. Sequence
parallelism does not touch attention at all.

Context parallelism splits the sequence inside attention itself.

## The setup

| | |
|---|---|
| Sequence length | 16 tokens |
| GPUs | 4 |
| Tokens per GPU | 16 / 4 = 4 |
| Attention heads followed here | 1 |
| Numbers per query, key and value | 4 |

## The idea: the sequence stays split through the whole model

| | Sequence parallelism | Context parallelism |
|---|---|---|
| Where the sequence is split | Only between the large layers | Everywhere, attention included |
| Tokens a GPU holds inside attention | All of them | Its own share |
| Score table on one GPU | tokens x tokens | A block at a time |
| What attention needs from other GPUs | Nothing more | Their keys and values |

![One long sequence, cut into pieces across the GPUs](../assets/diagrams/cp-chunks.svg)

| | Tokens | Holds |
|---|---|---|
| GPU 0 | 0 to 3 | Q0, K0, V0 |
| GPU 1 | 4 to 7 | Q1, K1, V1 |
| GPU 2 | 8 to 11 | Q2, K2, V2 |
| GPU 3 | 12 to 15 | Q3, K3, V3 |

Everything outside attention works one token at a time and needs nothing from another
GPU.

![One block when the sequence stays split throughout](../assets/diagrams/cp-stack.svg)

## The attention problem: each query needs all the keys before it

A language model uses causal attention: the query at position `i` looks at the keys at
positions 0 to `i`.

| Query at position | Needs the keys at | Held by |
|---|---|---|
| 0 | 0 | GPU 0 |
| 1 | 0 to 1 | GPU 0 |
| 2 | 0 to 2 | GPU 0 |
| 7 | 0 to 7 | GPU 0, GPU 1 |
| 12 | 0 to 12 | GPU 0, GPU 1, GPU 2, GPU 3 |
| 15 | 0 to 15 | GPU 0, GPU 1, GPU 2, GPU 3 |

GPU 3 holds the queries for tokens 12 to 15. To answer them it needs K0 and V0 from
GPU 0, K1 and V1 from GPU 1, K2 and V2 from GPU 2, and its own K3 and V3.

![Most of the keys a query needs live on another GPU](../assets/diagrams/cp-needs-keys.svg)

## Ring attention

One way is for every GPU to collect every key and value first. That works, and it costs
memory. The alternative is to pass the keys and values around a ring, one block at a
time.

Each GPU starts with its own block. At every step it uses the block in its hands and
passes it to the next GPU. The table shows which block each GPU holds at each step.

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| step 0 | K0 V0 | K1 V1 | K2 V2 | K3 V3 |
| step 1 | K3 V3, all masked | K0 V0 | K1 V1 | K2 V2 |
| step 2 | K2 V2, all masked | K3 V3, all masked | K0 V0 | K1 V1 |
| step 3 | K1 V1, all masked | K2 V2, all masked | K3 V3, all masked | K0 V0 |

![Round the ring, every query meets every key](../assets/diagrams/cp-ring-steps.svg)

After 4 steps every block has visited every GPU. A block that comes from later in
the sequence than a GPU's own tokens is entirely masked, so that GPU skips it.

![Ring attention, one step at a time](../assets/diagrams/cp-ring.gif)

## The running softmax: how partial results are combined

A softmax divides each weight by the sum over the whole row:

```text
attention = softmax(Q K^T / sqrt(d)) V        softmax(x)_i = e^(x_i) / sum over j of e^(x_j)
```

The sum covers every key, and a GPU in the ring only ever has one block of them. The
way round it is to keep three running numbers for each query and update them as blocks
arrive.

| Running number | Meaning |
|---|---|
| `largest` | The largest score seen so far. Scores are measured against it so nothing overflows |
| `total` | The sum of `e^(score - largest)` over every key seen so far |
| `output` | The sum of `e^(score - largest) x value` over every key seen so far |

When a block arrives: find the new largest score, shrink the old `total` and `output`
by `e^(old largest - new largest)` so they are measured against it, then add the new
block's weights. At the end, the answer is `output / total`.

![Softmax one block at a time](../assets/diagrams/cp-blockwise.svg)

### Four scores you can check

Take four scores that are the logs of 1, 3, 2 and 6, with values
12, 24, 36 and 48, arriving two at a time.

```text
all at once       weights 1, 3, 2, 6 out of 12
                  answer  = (1 x 12 + 3 x 24 + 2 x 36 + 6 x 48) / 12 = 37.0000

after block 0     largest = ln 3
                  total   = 1/3 + 3/3                       = 1.3333
                  output  = (1 x 12 + 3 x 24) / 3           = 28.0000

after block 1     largest = ln 6, so the old numbers shrink by 3/6
                  total   = 1.3333 x 3/6 + 2/6 + 6/6        = 2.0000
                  output  = 28.0000 x 3/6 + (2 x 36 + 6 x 48) / 6 = 74.0000

divide once       74.0000 / 2.0000 = 37.0000
```

### The code

This is the function every script in `src/cp/` uses to fold one block into the running
answer:

```python
def absorb(state, q, k, v, q_pos, k_pos):
    """Fold one block of keys and values into the running answer for these queries.

    Returns how many scores it had to compute. A query may only look at keys
    that are not after it, so rows and columns that would be entirely masked
    are cut away first. Positions must be in increasing order.
    """
    rows = int((q_pos < k_pos[0]).sum())          # queries that come before every key in this block
    cols = int((k_pos <= q_pos[-1]).sum())        # keys that at least the last query may look at
    if rows == len(q_pos) or cols == 0:
        return 0
    q, k, v = q[..., rows:, :], k[..., :cols, :], v[..., :cols, :]
    hidden = k_pos[:cols] > q_pos[rows:, None]

    # The block of scores is the one big tensor here, so everything is done in place.
    scores = (q / math.sqrt(q.shape[-1])) @ k.transpose(-1, -2)
    scores.masked_fill_(hidden, -math.inf)

    old_max = state["max"][..., rows:, :]
    new_max = torch.maximum(old_max, scores.amax(dim=-1, keepdim=True))
    shrink = torch.exp(old_max - new_max)         # what the earlier blocks are worth under the new maximum
    weights = scores.sub_(new_max).exp_()

    state["total"][..., rows:, :] = state["total"][..., rows:, :] * shrink + weights.sum(dim=-1, keepdim=True)
    state["out"][..., rows:, :] = state["out"][..., rows:, :] * shrink + weights @ v
    state["max"][..., rows:, :] = new_max
    return weights.shape[-2] * weights.shape[-1]
```

The same idea is what lets a fused attention kernel avoid storing the score table on a
single GPU. Here it is used across GPUs.

## Actual numbers: one trip round the ring

Queries, keys and values for the 16 tokens are made up from a fixed seed. Follow
GPU 3's first query, the one for token 12. It has to look at tokens 0 to 12.

| Step | Block in hand | Largest score so far | Running total | Answer if it stopped here |
|---|---|---|---|---|
| 0 | K3 V3, tokens 12 to 15 | 1.9227 | 1.0000 | [-0.103, -1.287,  1.415,  0.447] |
| 1 | K2 V2, tokens 8 to 11 | 1.9227 | 1.3231 | [-0.181, -1.009,  1.031,  0.349] |
| 2 | K1 V1, tokens 4 to 7 | 1.9227 | 1.9035 | [-0.155, -0.963,  0.585,  0.076] |
| 3 | K0 V0, tokens 0 to 3 | 2.6547 | 1.9561 | [-0.032, -0.467, -0.523, -0.217] |

The last row is the finished answer. Ordinary causal attention over all 16 tokens
at once gives, for token 12:

```text
[-0.032, -0.467, -0.523, -0.217]
```

The same check holds for all 16 queries on all 4 GPUs: the largest difference is
2e-16.

What each GPU did, block by block:

| | Step 0 | Step 1 | Step 2 | Step 3 |
|---|---|---|---|---|
| GPU 0, queries 0 to 3 | its own K0 V0 | skip | skip | skip |
| GPU 1, queries 4 to 7 | its own K1 V1 | K0 V0 arrives, fold it in | skip | skip |
| GPU 2, queries 8 to 11 | its own K2 V2 | K1 V1 | K0 V0 | skip |
| GPU 3, queries 12 to 15 | its own K3 V3 | K2 V2 | K1 V1 | K0 V0, finished |

## The load imbalance problem

Count the scores each GPU really computes. Token `t` looks at `t + 1` keys.

| | Tokens | Scores computed | Against GPU 0 |
|---|---|---|---|
| GPU 0 | 0 to 3 | 1 + 2 + 3 + 4 = 10 | 1x |
| GPU 1 | 4 to 7 | 5 + 6 + 7 + 8 = 26 | 2.6x |
| GPU 2 | 8 to 11 | 9 + 10 + 11 + 12 = 42 | 4.2x |
| GPU 3 | 12 to 15 | 13 + 14 + 15 + 16 = 58 | 5.8x |

If you count whole blocks instead, ignoring that a GPU's own block is half masked, the
numbers are 16, 32, 48, 64. Either way the last GPU does several times the
work of the first. The first finishes early and waits, and the ring moves at the pace of
the slowest.

![The causal mask gives the GPUs unequal work](../assets/diagrams/cp-causal.svg)

## Balanced assignment: the zig-zag

Do not hand the tokens out in order. Deal them like a snake, forwards then backwards:

```text
position   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
GPU        0  1  2  3  3  2  1  0  0  1  2  3  3  2  1  0
```

Every GPU now has some early tokens, which look at few keys, and some late ones, which
look at many.

|  | Tokens, in order | Scores | Tokens, zig-zag | Scores  | Tokens, two runs | Scores   |
|---|---|---|---|---|---|---|
| GPU 0 | 0, 1, 2, 3 | 10 | 0, 7, 8, 15 | 34 | 0, 1, 14, 15 | 34 |
| GPU 1 | 4, 5, 6, 7 | 26 | 1, 6, 9, 14 | 34 | 2, 3, 12, 13 | 34 |
| GPU 2 | 8, 9, 10, 11 | 42 | 2, 5, 10, 13 | 34 | 4, 5, 10, 11 | 34 |
| GPU 3 | 12, 13, 14, 15 | 58 | 3, 4, 11, 12 | 34 | 6, 7, 8, 9 | 34 |

All 4 GPUs compute exactly 34 scores, and the total is still
136.

![Each GPU takes tokens from both ends](../assets/diagrams/cp-causal-striped.svg)

The last two columns are a coarser version of the same idea: one run of tokens from the
front and the matching run from the back. It balances the work just as well and keeps
each GPU's tokens in two neat pieces, which is why the scripts in `src/cp/` use it.

![The same work in total, and nobody left waiting](../assets/diagrams/cp-work.svg)

## Memory saved

Take a 65,536-token sequence, 32 heads and a batch of 1, with tensor parallelism across
2 GPUs so that each holds 16 heads.

| | Score block on one GPU | Memory |
|---|---|---|
| Tensor parallelism only | 16 heads x 65,536 x 65,536 | 128 GiB |
| Add context parallelism over 4 GPUs, gathering all keys | 16 heads x 16,384 x 65,536 | 32 GiB |
| Add context parallelism over 4 GPUs, with the ring | 16 heads x 16,384 x 16,384 | 8 GiB |

The ring holds one block of scores at a time, because the running softmax never needs
more.

![What one GPU has to hold at once](../assets/diagrams/cp-memory.svg)

Measured in the companion notebook, with 8 heads and 4 bytes a score:

| Tokens | Method | Score block | Peak memory |
|---|---|---|---|
| 16,384 | one GPU | 16,384 x 16,384 | 8.50 GB |
| 16,384 | all-gather, 8 GPUs | 2,048 x 16,384 | 1.13 GB |
| 16,384 | ring, 8 GPUs | 2,048 x 2,048 | 0.18 GB |
| 65,536 | one GPU | 65,536 x 65,536 | does not fit |
| 65,536 | all-gather, 8 GPUs | 8,192 x 65,536 | 16.88 GB |
| 65,536 | ring, 8 GPUs | 8,192 x 8,192 | 2.25 GB |

And the effect of balancing the work at 65,536 tokens on 8 GPUs: the ring takes 190 ms with the tokens in order and 117 ms with the balanced assignment.

## Two ways to communicate: all-gather or the ring

![Two ways to bring the keys and values together](../assets/diagrams/cp-timelines.svg)

| | All-gather | Ring |
|---|---|---|
| What happens | Every GPU collects every key and value, then attends | Blocks are passed neighbour to neighbour, and used as they arrive |
| Keys and values held | All of them | Two blocks: the one in use and the one arriving |
| Score block | tokens/N by tokens | tokens/N by tokens/N |
| Communication | Up front, before any computing | Spread over N steps, overlapping the computing |
| To implement | Simple | More involved |

Whether the ring's handoffs slow it down depends on the block size. The computation on
a block grows with the square of the block, and the data to send grows only in step
with it, so a large enough block hides its own delivery.

![A large enough block hides its own delivery](../assets/diagrams/cp-overlap.svg)

## Putting it together with tensor and sequence parallelism

The three techniques cut along different lines, so they stack. Context parallelism
decides which tokens a group of GPUs works on. Inside that group, tensor and sequence
parallelism work exactly as before, on that share of the tokens.

| Step in a block | What happens | Shape on one GPU |
|---|---|---|
| Layer norm | Runs on this GPU's tokens | `(B, S/CP/TP, h)` with sequence parallelism |
| Q, K and V projections | Split by columns across the tensor-parallel group | `(B, S/CP, h/TP)` |
| Attention | Keys and values go round the context-parallel ring, queries stay | `(B, S/CP, h/TP)` |
| Output projection | Split by rows, then summed | back to the layout layer norm uses |
| Feed-forward network | Per token, so nothing from other context-parallel GPUs | `(B, S/CP, ffn/TP)` inside |

## Communication cost

In one trip round the ring, a GPU passes on N - 1 blocks, each holding the keys and the
values for its share of the tokens.

```text
sent per attention layer = 2 x (CP - 1) x B x (S / CP) x (numbers per token on this GPU) x 2 bytes
```

Example, with the shapes assumed: 131,072 tokens, CP = 8, a hidden size of
8,192 split by TP = 8, so 1,024 numbers per token on a GPU, and a
batch of 1.

```text
2 x 7 x 16,384 x 1,024 x 2 bytes = 448 MiB per attention layer
across 80 layers                 = 35.0 GiB per forward pass
```

The backward pass makes the same trip again. That is a lot of data, and it is the price
of a sequence that otherwise would not fit at all. Most of it travels while the GPU is
busy computing.

## When to use it

Use context parallelism when the attention scores are what does not fit. The table
gives the size of one GPU's score block in GiB, for 32 heads at 2 bytes a score, so you
can read off the degree a sequence length needs.

| Tokens | CP = 1 | CP = 2 | CP = 4 | CP = 8 | CP = 16 |
|---|---|---|---|---|---|
| 4,096 | 1.0 | 0.2 | 0.1 | 0.0 | 0.0 |
| 16,384 | 16.0 | 4.0 | 1.0 | 0.2 | 0.1 |
| 65,536 | 256.0 | 64.0 | 16.0 | 4.0 | 1.0 |
| 262,144 | 4,096.0 | 1,024.0 | 256.0 | 64.0 | 16.0 |

Below a few thousand tokens the block is small and context parallelism only adds
communication. As the sequence grows, each doubling of the degree cuts the block to a
quarter.

## Summary: the toolkit so far

| Technique | What it splits | Memory it saves | When to use it |
|---|---|---|---|
| Data parallelism | The batch | None | Always, for throughput |
| ZeRO and FSDP | Stored weights, gradients and optimizer state | Up to 1/N of the model state | The state does not fit on each GPU |
| Tensor parallelism | The weight matrices, by columns and rows | 1/N of the weights, part of the activations | The model is too large for one GPU |
| Sequence parallelism | Layer norm, dropout and residual tensors, by tokens | 1/N of those activations | Whenever tensor parallelism is used |
| Context parallelism | The sequence, inside attention too | The score block shrinks by N squared with the ring | Long sequences |
