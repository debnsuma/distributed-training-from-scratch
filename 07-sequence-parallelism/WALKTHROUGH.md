# Sequence parallelism, a concrete walkthrough with actual numbers

One tiny transformer block on two GPUs, followed through tensor parallelism and then
through tensor parallelism with sequence parallelism, with every shape and every number
written out. Every number on this page was computed from the weights it shows.
[`01_sequence_parallelism_from_scratch.ipynb`](01_sequence_parallelism_from_scratch.ipynb)
runs the same thing on real GPUs.

## The problem: what tensor parallelism leaves on the table

Tensor parallelism cuts the large weight matrices across GPUs, so each GPU holds about
1/N of the parameters. It leaves some operations alone.

| Split by tensor parallelism | Not split by tensor parallelism |
|---|---|
| The query, key and value projections, by columns | Layer norm, which needs the full hidden size |
| The output projection, by rows | Dropout, which needs the full hidden size |
| The first feed-forward layer, by columns | The residual additions, at the full hidden size |
| The second feed-forward layer, by rows | Whatever is kept between layers for the backward pass |

The operations on the right all need the full hidden vector of a token, so every GPU
keeps a complete copy of their inputs and outputs. Nothing is saved on them.

![What tensor parallelism leaves whole](../assets/diagrams/sp-leftover.svg)

Sequence parallelism fixes this by splitting those tensors along the sequence instead
of along the hidden size.

## The tiny transformer

| | |
|---|---|
| Hidden size, `h` | 4 |
| Attention heads | 2, so 2 hidden numbers per head |
| Feed-forward width | 16, four times the hidden size |
| Sequence length, `s` | 4 tokens |
| Batch size, `B` | 2 |
| GPUs, `N` | 2 |

An activation has shape `(B, s, h)` = (2, 4, 4), which is
32 numbers.

## The key idea: swap the all-reduce for a reduce-scatter and an all-gather

![Two ways to share out one activation](../assets/diagrams/sp-layouts.svg)

**Plain tensor parallelism:** After a row-split layer, each GPU holds a partial sum of
shape (2, 4, 4). An all-reduce adds them, and both GPUs end up with the
full (2, 4, 4). Layer norm and dropout then run on that full tensor on
both GPUs, doing the same work twice.

**With sequence parallelism:** After the same row-split layer, a reduce-scatter adds the
partial sums and hands each GPU the result for its own tokens only.

| | Receives | Shape |
|---|---|---|
| GPU 0 | the summed tokens 0 and 1 | (2, 2, 4) |
| GPU 1 | the summed tokens 2 and 3 | (2, 2, 4) |

Layer norm and dropout run on (2, 2, 4) per GPU, half the
memory. Before the next column-split layer, an all-gather rebuilds the full
(2, 4, 4) on both.

![An all-reduce pulled apart in time](../assets/diagrams/sp-identity.svg)

The data moved is the same either way, because an all-reduce is a reduce-scatter
followed by an all-gather. Sequence parallelism does the two halves at different
moments and uses the gap between them.

## Shapes through a transformer block

Write `h/N` for the hidden size cut across GPUs (2 here) and `s/N` for the
sequence cut across GPUs (2 here). Both GPUs hold the same shapes, so one
column is enough.

| Step | Tensor parallel | With sequence parallelism | Note |
|---|---|---|---|
| Input to the block | (2, 4, 4) | (2, 2, 4) | tokens shared out, half the size |
| Layer norm 1 | (2, 4, 4) | (2, 2, 4) | tokens shared out, half the size |
| All-gather before the split layers |  | (2, 4, 4) | new: a temporary full copy |
| Q, K and V, each | (2, 4, 2) | (2, 4, 2) | unchanged |
| Attention scores | (2, 1, 4, 4) | (2, 1, 4, 4) | unchanged |
| Attention output | (2, 4, 2) | (2, 4, 2) | unchanged |
| After the output projection | (2, 4, 4) | (2, 2, 4) | tokens shared out, half the size |
| Residual addition | (2, 4, 4) | (2, 2, 4) | tokens shared out, half the size |
| Layer norm 2 | (2, 4, 4) | (2, 2, 4) | tokens shared out, half the size |
| All-gather before the split layers |  | (2, 4, 4) | new: a temporary full copy |
| Up projection and GELU | (2, 4, 8) | (2, 4, 8) | unchanged |
| After the down projection | (2, 4, 4) | (2, 2, 4) | tokens shared out, half the size |
| Dropout | (2, 4, 4) | (2, 2, 4) | tokens shared out, half the size |
| Residual addition, the block's output | (2, 4, 4) | (2, 2, 4) | tokens shared out, half the size |

![One block with its two kinds of region](../assets/diagrams/sp-block.svg)

The largest single tensor, the feed-forward activation of 64
numbers, is the same in both. What changes is every tensor between the split layers:
32 numbers each under tensor parallelism,
16 with sequence parallelism.

## Actual numbers: the feed-forward network

Follow one sequence of the batch through the feed-forward half of the block.

### The input, split by tokens

```text
GPU 0 holds tokens 0 and 1                  GPU 1 holds tokens 2 and 3
[ 0.5, -0.3,  0.8,  0.1]                    [-0.6,  0.3,  0.5, -0.2]
[ 0.2,  0.7, -0.1,  0.4]                    [ 0.4, -0.5,  0.3,  0.6]
```

### Step 1: all-gather, back to all the tokens

The first feed-forward layer is split by columns, so it needs every token. GPU 0 sends
its two tokens to GPU 1 and GPU 1 sends its two to GPU 0. Both now hold:

```text
    [ 0.5, -0.3,  0.8,  0.1]
    [ 0.2,  0.7, -0.1,  0.4]
    [-0.6,  0.3,  0.5, -0.2]
    [ 0.4, -0.5,  0.3,  0.6]
```

Each GPU sent 16 numbers for the whole batch, which is
32 bytes in bf16.

### Step 2: the column-split first layer

GPU 0 holds columns 0 to 7 of `W1` and GPU 1 holds columns 8 to 15.
Each multiplies all four tokens by its own half. Nothing is sent.

```text
GPU 0, x @ W1[:, 0:8] + b1[0:8]
    [ 0.281, -0.033, -0.024,  0.218, -0.087,  0.033,  0.152, -0.161]
    [-0.063,  0.239, -0.075,  0.042,  0.170, -0.033,  0.075,  0.177]
    [ 0.057, -0.031,  0.215, -0.072, -0.088,  0.181, -0.141, -0.041]
    [ 0.147,  0.063, -0.113,  0.272, -0.008, -0.109,  0.213, -0.109]

GPU 1, x @ W1[:, 8:16] + b1[8:16]
    [ 0.220,  0.060,  0.015,  0.085,  0.131, -0.034,  0.140,  0.079]
    [ 0.132, -0.035,  0.068,  0.143,  0.008,  0.168, -0.008, -0.010]
    [ 0.046, -0.031, -0.108,  0.071,  0.206, -0.004, -0.076,  0.202]
    [ 0.118,  0.185, -0.042,  0.029,  0.120, -0.100,  0.204, -0.066]
```

### Step 3: GELU, on each GPU's own half

```text
GPU 0
    [ 0.172, -0.016, -0.012,  0.128, -0.040,  0.017,  0.085, -0.070]
    [-0.030,  0.142, -0.035,  0.022,  0.096, -0.016,  0.040,  0.101]
    [ 0.030, -0.015,  0.126, -0.034, -0.041,  0.103, -0.063, -0.020]
    [ 0.082,  0.033, -0.051,  0.165, -0.004, -0.050,  0.124, -0.050]

GPU 1
    [ 0.129,  0.031,  0.008,  0.045,  0.072, -0.017,  0.078,  0.042]
    [ 0.073, -0.017,  0.036,  0.080,  0.004,  0.095, -0.004, -0.005]
    [ 0.024, -0.015, -0.049,  0.038,  0.120, -0.002, -0.036,  0.117]
    [ 0.065,  0.106, -0.020,  0.015,  0.066, -0.046,  0.118, -0.031]
```

### Step 4: the row-split second layer

Each GPU multiplies its half of the activation by its half of the rows of `W2`. The
result has the full output shape, but it is only part of the answer.

```text
GPU 0 partial sum                           GPU 1 partial sum
[-0.017,  0.022,  0.004,  0.002]            [-0.001,  0.054,  0.000,  0.027]
[ 0.009,  0.019,  0.027, -0.030]            [ 0.025,  0.009, -0.005,  0.041]
[ 0.029, -0.005,  0.001,  0.049]            [-0.031,  0.022,  0.028, -0.006]
[-0.038,  0.033, -0.004, -0.028]            [-0.014,  0.052,  0.002,  0.010]
```

Plain tensor parallelism would all-reduce these now, leaving the full sum on both GPUs.

### Step 5: reduce-scatter

This is where sequence parallelism differs. First the partial sums are added:

```text
    [-0.018,  0.076,  0.004,  0.029]
    [ 0.034,  0.028,  0.022,  0.011]
    [-0.003,  0.017,  0.029,  0.043]
    [-0.052,  0.085, -0.002, -0.018]
```

Then each GPU keeps only the rows for its own tokens:

```text
GPU 0 keeps tokens 0 and 1                  GPU 1 keeps tokens 2 and 3
[-0.018,  0.076,  0.004,  0.029]            [-0.003,  0.017,  0.029,  0.043]
[ 0.034,  0.028,  0.022,  0.011]            [-0.052,  0.085, -0.002, -0.018]
```

In the real collective the full sum is never assembled on any one GPU. Each GPU
receives only its share, already added.

### Step 6: dropout, on half the tokens

Dropout now draws a mask over 16 numbers per GPU where
plain tensor parallelism needed 32.

### Step 7: the residual addition

Each GPU adds the block's input for its own tokens, which it kept, and the bias of the
second layer. With dropout left out so the numbers can be checked:

```text
GPU 0, tokens 0 and 1                       GPU 1, tokens 2 and 3
[ 0.492, -0.244,  0.834,  0.129]            [-0.593,  0.297,  0.559, -0.157]
[ 0.244,  0.708, -0.048,  0.411]            [ 0.358, -0.435,  0.328,  0.582]
```

The same feed-forward network computed whole, on one GPU, gives:

```text
    [ 0.492, -0.244,  0.834,  0.129]
    [ 0.244,  0.708, -0.048,  0.411]
    [-0.593,  0.297,  0.559, -0.157]
    [ 0.358, -0.435,  0.328,  0.582]
```

The top two rows are GPU 0's result and the bottom two are GPU 1's.

## The embedding and the output layer

**The embedding:** Every GPU looks up the same token ids. Under plain tensor parallelism
each then holds the full (2, 4, 4). With sequence parallelism there is
nothing to add up, so no collective is needed: each GPU simply keeps its own slice of
the tokens.

| | Keeps | Shape |
|---|---|---|
| GPU 0 | tokens 0 to 1 | (2, 2, 4) |
| GPU 1 | tokens 2 to 3 | (2, 2, 4) |

**The output layer:** If the projection to the vocabulary is split by columns, it needs
every token, so an all-gather comes first, exactly as before the other column-split
layers. The companion notebook takes the simpler route of keeping the output layer
whole on each GPU and running it on that GPU's tokens.

## Memory accounting

Numbers held by one GPU for one block of the tiny model:

| Step | Tensor parallel | With sequence parallelism |
|---|---|---|
| Input to the block | 32 | 16 |
| Layer norm 1 | 32 | 16 |
| All-gather before the split layers | 0 | 32 |
| Q, K and V, each | 16 | 16 |
| Attention scores | 32 | 32 |
| Attention output | 16 | 16 |
| After the output projection | 32 | 16 |
| Residual addition | 32 | 16 |
| Layer norm 2 | 32 | 16 |
| All-gather before the split layers | 0 | 32 |
| Up projection and GELU | 64 | 64 |
| After the down projection | 32 | 16 |
| Dropout | 32 | 16 |
| Residual addition, the block's output | 32 | 16 |
| **Total kept** | 384 | 256 |
| Temporary gathered copies | 0 | 64 |

Sequence parallelism keeps 256 numbers where tensor parallelism keeps 384,
33% fewer. The gathered copies are temporary: each exists only
while the split layers it feeds are running.

### For a real model

Assume a batch of 8, 2,048 tokens, a hidden size of 4,096, a
feed-forward width of 16,384, 32 heads and 8 GPUs, in bf16. One of each
tensor:

| Tensor | Tensor parallel, N = 8 | With sequence parallelism |
|---|---|---|
| Layer norm output | 128 MiB | 16 MiB |
| Dropout output | 128 MiB | 16 MiB |
| Tensor kept for the residual | 128 MiB | 16 MiB |
| Feed-forward activation | 64 MiB | 64 MiB |
| Q, K or V | 16 MiB | 16 MiB |
| Attention scores | 256 MiB | 256 MiB |

That is 720 MiB against 384 MiB, 47% less.
The attention scores are the largest line and sequence parallelism does not touch them.

Measured in the companion notebook on a 120M-parameter model with 512 tokens:

| GPUs | A step adds, tensor parallel | With sequence parallelism | Saved | Step, tensor parallel | Step, with it |
|---|---|---|---|---|---|
| 2 | 2.22 GB | 1.88 GB | 15% | 117 ms | 113 ms |
| 8 | 1.28 GB | 0.67 GB | 48% | 54 ms | 51 ms |

## Communication cost

Count the bytes one GPU sends, for the tiny model. An activation is
32 numbers, 64 bytes in bf16.

| | Collectives per block, forward | Bytes one GPU sends |
|---|---|---|
| Tensor parallel | 2 all-reduces | 2 x 64 = 128 |
| With sequence parallelism | 2 all-gathers and 2 reduce-scatters | 4 x 32 = 128 |

It can look as if four collectives must cost twice what two cost. They do not. In a
ring all-reduce a GPU sends `2 (N - 1) / N` of the tensor: half of that is the
reduce-scatter and half is the all-gather. Sequence parallelism runs those two halves
as separate collectives, so each sends `(N - 1) / N` of the tensor, and the total is
unchanged.

Two things are not quite free, and the companion notebook measures both. The small
parameters that every GPU keeps whole, such as the layer norm weights, each see only
that GPU's tokens, so their gradients need one extra all-reduce per training step. And
two collectives launched separately take a little longer than one fused all-reduce.

## The code changes

Three pieces from the scripts in `src/sp/`. The first two teach autograd what each
collective does on the way back: whatever a collective does going forward, its partner
does going backward.

```python
class GatherTokens(torch.autograd.Function):
    """Forward: all-gather, my tokens become all tokens. Backward: reduce-scatter."""

    @staticmethod
    def forward(ctx, x):
        return all_gather_tokens(x)

    @staticmethod
    def backward(ctx, grad):
        return reduce_scatter_tokens(grad)


class ScatterTokens(torch.autograd.Function):
    """Forward: reduce-scatter, partial sums become my tokens. Backward: all-gather."""

    @staticmethod
    def forward(ctx, x):
        return reduce_scatter_tokens(x)

    @staticmethod
    def backward(ctx, grad):
        return all_gather_tokens(grad)
```

The row-split layer takes the collective to finish with as an argument, so the same
class serves both versions:

```python
class RowParallelLinear(nn.Module):
    """Keeps a slice of the input features. Its output is a partial sum.

    `leave` is the collective that turns the partial sums into the real output:
    ReduceFromParallel for plain tensor parallelism, ScatterTokens with
    sequence parallelism.
    """

    def __init__(self, full, leave):
        super().__init__()
        keep = my_slice(full.in_features)
        self.leave = leave
        self.weight = nn.Parameter(full.weight.detach()[:, keep].clone())
        self.bias = None if full.bias is None else nn.Parameter(full.bias.detach().clone())

    def forward(self, x):
        out = self.leave.apply(F.linear(x, self.weight))
        return out if self.bias is None else out + self.bias      # the bias is added once, after the sum
```

And the block itself changes by two names:

```python
class SequenceParallelBlock(TensorParallelBlock):
    """The same block with two collectives swapped.

    Entering the split layers is now an all-gather: my tokens become all tokens.
    Leaving them is a reduce-scatter: the partial sums are added up and each
    rank keeps the result for its own tokens only. The forward pass is
    inherited unchanged. Only the shapes flowing through it differ:

        x                  (batch, tokens / N, hidden)    my tokens, full width
        after `enter`      (batch, tokens, hidden)        all tokens, for the split layers
        after `leave`      (batch, tokens / N, hidden)    my tokens again
    """

    enter, leave = GatherTokens, ScatterTokens
```

## Data flow through the block

Light boxes are the sequence layout, where a GPU holds its own tokens at full width.
Dark boxes are the tensor-parallel layout, where it holds all tokens and a slice of the
layer. Amber boxes are the two collectives that convert between them.

![One block with its two kinds of region](../assets/diagrams/sp-block.svg)

## Summary: shapes by region

| Region | Operation | Shape | Split along |
|---|---|---|---|
| Sequence layout | Input to the block, layer norm, residual, dropout | `(B, s/N, h)` | the sequence |
| Into the split layers | All-gather | `(B, s/N, h)` to `(B, s, h)` | |
| Tensor-parallel layout | Q, K and V | `(B, s, h/N)` | the hidden size |
| | Attention scores | `(B, heads/N, s, s)` | the heads |
| | Feed-forward activation | `(B, s, ffn/N)` | the feed-forward width |
| | Output of a row-split layer, before it is summed | `(B, s, h)`, partial | |
| Out of the split layers | Reduce-scatter | `(B, s, h)` to `(B, s/N, h)` | |

| | Against plain tensor parallelism |
|---|---|
| Layer norm, dropout and residual tensors | 1/N of the size |
| Tensors inside the split layers | the same |
| Data sent by the collectives in the blocks | the same |

## When to use it

Use sequence parallelism whenever you use tensor parallelism. It saves a real share of
activation memory, and what it adds is small: one all-reduce per step and a little
launch overhead. The frameworks that implement tensor parallelism implement this too,
so in practice it is a setting to turn on.

![What sequence parallelism leaves untouched](../assets/diagrams/sp-limit.svg)

What it does not do is shrink the attention scores. For long sequences those dominate,
and they need the sequence to be split inside attention as well.

### Where it sits among the other techniques

A large training run stacks several kinds of splitting. One illustrative layout:

| Technique | Degree | Where |
|---|---|---|
| Tensor parallelism, with sequence parallelism | 8 | inside each machine, on its fastest links |
| Pipeline parallelism | 4 | across machines, different layers on each |
| Data parallelism, with ZeRO-1 | 16 | across copies of all of the above |

That is 8 x 4 x 16 = 512 GPUs. For a
70B-parameter model, each GPU holds
70B / 8 / 4 = 2.2B parameters, which is
4.4 GB of weights in bf16, and
1.6 GB of optimizer state once ZeRO-1 has shared that out
across the 16 copies. Activations come on top and depend on the batch.
