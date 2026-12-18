# Sequence parallelism, a concrete walkthrough with actual numbers

Tensor parallelism splits the large weight matrices across GPUs, but it leaves every
GPU with a full copy of the activations between them. Sequence parallelism splits
those activations along the sequence. This page follows one tiny transformer block on
2 GPUs through both, with every shape and every number written out. With sequence
parallelism one GPU keeps 256 numbers for the block where plain tensor
parallelism keeps 384, which is 33% fewer, and the
collectives in the block send the same number of bytes.

Every number on this page is computed from the weights it shows, and the split result
is checked against the unsplit one. The page says split layers for the attention and
feed-forward layers whose matrices tensor parallelism cuts.
[`01_sequence_parallelism_from_scratch.ipynb`](01_sequence_parallelism_from_scratch.ipynb)
runs the same steps on real GPUs.

## What tensor parallelism leaves whole

Tensor parallelism cuts the large weight matrices across GPUs, so each GPU holds about
1/N of the weights. It leaves some operations alone. The table lists both groups.

| Split by tensor parallelism | Not split by tensor parallelism |
|---|---|
| The query, key and value projections, by columns | Layer norm, which needs the full hidden size |
| The output projection, by rows | Dropout, which needs the full hidden size |
| The first feed-forward layer, by columns | The residual additions, at the full hidden size |
| The second feed-forward layer, by rows | Whatever is kept between layers for the backward pass |

The operations on the right all need the full hidden vector of a token, so every GPU
keeps a complete copy of their inputs and outputs. Tensor parallelism saves nothing on
them, as Figure 1 shows. Sequence parallelism fixes this by splitting those
tensors along the sequence instead of along the hidden size.

![What tensor parallelism leaves whole](../assets/diagrams/sp-leftover.svg)

<sub><b>Figure 1.</b> One transformer block on one GPU under tensor parallelism, in the order the data passes through it. The filled boxes are the split layers, where each GPU holds a 1/N slice. The outlined boxes are layer norm, dropout and the additions, which work on every token at full width and hold the same full copy on every GPU.</sub>

## The tiny transformer

The model is small enough to follow by hand. The table gives the sizes used on the rest
of the page.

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

## Split the all-reduce in two

Sequence parallelism replaces the all-reduce after a row-split layer with a
reduce-scatter in the same place and an all-gather later. Between the two, each GPU
holds only its own tokens. Figure 2 shows the two ways to share out one
activation: by hidden size, as the split layers need, and by tokens, as everything
between them allows.

![Two ways to share out one activation](../assets/diagrams/sp-layouts.svg)

<sub><b>Figure 2.</b> One activation of 4 tokens (rows) with 8 hidden numbers each (columns), shared between two GPUs in two ways. Each shade of blue is one GPU. Split by hidden size, a GPU holds all tokens and half of each one's numbers, which the split layers need; split by tokens, it holds half the tokens and all of each one's numbers, which is enough for layer norm, dropout and the addition.</sub>

**Plain tensor parallelism:** A row-split layer has its weight matrix cut by rows, and
a column-split layer by columns. After a row-split layer, each GPU holds a partial sum
of shape (2, 4, 4). An all-reduce adds them, and both GPUs end up
with the full (2, 4, 4). Layer norm and dropout then run on that full
tensor on both GPUs, so the same work is done twice.

**With sequence parallelism:** After the same row-split layer, a reduce-scatter adds the
partial sums and hands each GPU the result for its own tokens only. The table shows
what each GPU receives.

| | Receives | Shape |
|---|---|---|
| GPU 0 | the summed tokens 0 and 1 | (2, 2, 4) |
| GPU 1 | the summed tokens 2 and 3 | (2, 2, 4) |

Layer norm and dropout run on (2, 2, 4) per GPU, which is
half the memory. Before the next column-split layer, an all-gather rebuilds the full
(2, 4, 4) on both GPUs. Figure 3 sets the two versions side by
side.

![An all-reduce pulled apart in time](../assets/diagrams/sp-identity.svg)

<sub><b>Figure 3.</b> The end of a row-split layer on two GPUs, done two ways, with the network in amber. In the top row one all-reduce adds the partial sums, and every GPU runs layer norm, dropout and the addition on all tokens. In the bottom row a reduce-scatter leaves each GPU the sum for its own tokens, the small operations run on that share, and an all-gather restores all tokens, so the same data moves either way.</sub>

The data moved is the same either way, because an all-reduce is a reduce-scatter
followed by an all-gather. Sequence parallelism runs the two halves at different
moments and uses the gap between them. The communication section below counts the
bytes.

## Shapes through a transformer block

The table follows the activation through one block and gives its shape at each step,
with and without sequence parallelism. Write `h/N` for the hidden size cut across GPUs
(2 here) and `s/N` for the sequence cut across GPUs (2
here). Both GPUs hold the same shapes, so one column is enough for each version.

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

Figure 4 draws the same block, with one box for each group of rows in the
table.

![One block with its two kinds of region](../assets/diagrams/sp-block.svg)

<sub><b>Figure 4.</b> One transformer block on two GPUs with sequence parallelism, the attention half on top and the feed-forward half below. Light boxes hold a GPU's own tokens at full width, which are the half-size rows of the table. Dark boxes hold all tokens and a slice of the layer, which are the unchanged rows, and amber boxes are the collectives that convert between the two.</sub>

The largest single tensor, the feed-forward activation of
64 numbers, is the same in both versions. What
changes is every tensor between the split layers: 32 numbers
each under tensor parallelism, 16 with sequence
parallelism. The price is the two gathered copies, which the memory section counts.

## The feed-forward network in numbers

This section follows one sequence of the batch through the feed-forward half of the
block. The steps run in this order: an all-gather, the first layer, the Gaussian Error
Linear Unit (GELU) activation function, the second layer, a reduce-scatter, dropout and
the residual addition. The result at the end matches the same network computed whole on
one GPU.

### The input, split by tokens

Each GPU starts with its own two tokens at full width.

```text
GPU 0 holds tokens 0 and 1                  GPU 1 holds tokens 2 and 3
[ 0.5, -0.3,  0.8,  0.1]                    [-0.6,  0.3,  0.5, -0.2]
[ 0.2,  0.7, -0.1,  0.4]                    [ 0.4, -0.5,  0.3,  0.6]
```

### All-gather, back to all the tokens

The first feed-forward layer is split by columns, so it needs every token. GPU 0 sends
its two tokens to GPU 1 and GPU 1 sends its two to GPU 0. Both now hold:

```text
    [ 0.5, -0.3,  0.8,  0.1]
    [ 0.2,  0.7, -0.1,  0.4]
    [-0.6,  0.3,  0.5, -0.2]
    [ 0.4, -0.5,  0.3,  0.6]
```

Each GPU sent 16 numbers for the whole batch, which is
32 bytes in bf16, a 16-bit number format
that takes 2 bytes per number.

### The column-split first layer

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

### GELU on each GPU's half

GELU works on one number at a time, so each GPU applies it to its own half and nothing
is sent.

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

### The row-split second layer

Each GPU multiplies its half of the activation by its half of the rows of `W2`. The
result has the full output shape, but it is only part of the answer.

```text
GPU 0 partial sum                           GPU 1 partial sum
[-0.017,  0.022,  0.004,  0.002]            [-0.001,  0.054,  0.000,  0.027]
[ 0.009,  0.019,  0.027, -0.030]            [ 0.025,  0.009, -0.005,  0.041]
[ 0.029, -0.005,  0.001,  0.049]            [-0.031,  0.022,  0.028, -0.006]
[-0.038,  0.033, -0.004, -0.028]            [-0.014,  0.052,  0.002,  0.010]
```

Plain tensor parallelism runs an all-reduce on these now and leaves the full sum on
both GPUs.

### Reduce-scatter

This step is where sequence parallelism differs. First the partial sums are added:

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

### Dropout on half the tokens

Dropout now draws a mask over 16 numbers per GPU where
plain tensor parallelism needs 32.

### The residual addition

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

The top two rows are the result of GPU 0 and the bottom two are the result of GPU 1.

## The embedding and the output layer

The two ends of the model need less communication than the blocks. The embedding needs
no collective, and the output layer needs at most one all-gather.

**The embedding:** Every GPU looks up the same token ids. Under plain tensor parallelism
each GPU then holds the full (2, 4, 4). With sequence parallelism
there is nothing to add up, so no collective is needed. Each GPU keeps its own slice of
the tokens, as the table shows.

| | Keeps | Shape |
|---|---|---|
| GPU 0 | tokens 0 to 1 | (2, 2, 4) |
| GPU 1 | tokens 2 to 3 | (2, 2, 4) |

**The output layer:** If the projection to the vocabulary is split by columns, it needs
every token. An all-gather then comes first, as it does before the other column-split
layers. The companion notebook takes the simpler route: it keeps the output layer whole
on each GPU and runs it on the tokens of that GPU.

## Memory accounting

Sequence parallelism lowers the count of numbers a GPU keeps for a block, and the
saving depends on how much of the total sits between the split layers. This section
counts the tiny model first and a model of realistic size second.

### The tiny model

The table counts the numbers one GPU holds for one block of the tiny model.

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
which is 33% fewer. The gathered copies are temporary. Each
exists only while the split layers it feeds are running.

### A real model

Assume a batch of 8, 2,048 tokens, a hidden size of 4,096, a
feed-forward width of 16,384, 32 heads and 8 GPUs, in bf16. The table
gives the size of one of each tensor in mebibytes (MiB), where one MiB is 2^20 bytes.

| Tensor | Tensor parallel, N = 8 | With sequence parallelism |
|---|---|---|
| Layer norm output | 128 MiB | 16 MiB |
| Dropout output | 128 MiB | 16 MiB |
| Tensor kept for the residual | 128 MiB | 16 MiB |
| Feed-forward activation | 64 MiB | 64 MiB |
| Q, K or V | 16 MiB | 16 MiB |
| Attention scores | 256 MiB | 256 MiB |

The totals are 720 MiB against 384 MiB, which is
47% less. The attention scores are the largest line, and
sequence parallelism does not touch them.

The companion notebook measures the same comparison on real GPUs, on a model of about 120 million weights with 512 tokens. The table gives the memory a training step adds and the time of a step on that machine.

| GPUs | A step adds, tensor parallel | With sequence parallelism | Saved | Step, tensor parallel | Step, with it |
|---|---|---|---|---|---|
| 2 | 2.22 GB | 1.88 GB | 15% | 117 ms | 113 ms |
| 8 | 1.28 GB | 0.67 GB | 48% | 54 ms | 51 ms |

## Communication cost

Sequence parallelism sends the same bytes inside a block as plain tensor parallelism.
The table counts the bytes one GPU sends for the tiny model. An activation is
32 numbers, which is 64 bytes in bf16.

| | Collectives per block, forward | Bytes one GPU sends |
|---|---|---|
| Tensor parallel | 2 all-reduces | 2 x 64 = 128 |
| With sequence parallelism | 2 all-gathers and 2 reduce-scatters | 4 x 32 = 128 |

Four collectives do not cost twice what two cost. In a ring all-reduce a GPU sends
`2 (N - 1) / N` of the tensor: half of that is the reduce-scatter and half is the
all-gather. Sequence parallelism runs those two halves as separate collectives, so each
sends `(N - 1) / N` of the tensor, and the total is unchanged.

Two things do cost something, and the companion notebook measures both. The first is
the small weights that every GPU keeps whole, such as the layer norm weights. Each sees
only the tokens of its GPU, so their gradients need one extra all-reduce per training
step. The second is time: two collectives launched separately take longer than one
fused all-reduce.

## The code changes

The change is three pieces of code from the scripts in `src/sp/`. The first two teach
autograd, the part of PyTorch that computes gradients, what each collective does on the
way back. Whatever a collective does on the way forward, its partner does on the way
back.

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

The block itself changes by two names:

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

Figure 5 shows the whole block again, now read as the path of the data. Light
boxes are the sequence layout, where a GPU holds its own tokens at full width. Dark
boxes are the tensor-parallel layout, where it holds all tokens and a slice of the
layer. Amber boxes are the two collectives that convert between them.

![One block with its two kinds of region](../assets/diagrams/sp-block.svg)

<sub><b>Figure 5.</b> The path of one activation through a block on two GPUs, left to right, attention half on top and feed-forward half below. Each half starts in the sequence layout (light), passes through an all-gather (amber) into the tensor-parallel layout (dark), and returns through a reduce-scatter. The activation changes layout four times in one block.</sub>

## Shapes by region

The first table sums up the shape of the activation in each region of a block and the
dimension it is split along.

| Region | Operation | Shape | Split along |
|---|---|---|---|
| Sequence layout | Input to the block, layer norm, residual, dropout | `(B, s/N, h)` | the sequence |
| Into the split layers | All-gather | `(B, s/N, h)` to `(B, s, h)` | |
| Tensor-parallel layout | Q, K and V | `(B, s, h/N)` | the hidden size |
| | Attention scores | `(B, heads/N, s, s)` | the heads |
| | Feed-forward activation | `(B, s, ffn/N)` | the feed-forward width |
| | Output of a row-split layer, before it is summed | `(B, s, h)`, partial | |
| Out of the split layers | Reduce-scatter | `(B, s, h)` to `(B, s/N, h)` | |

The second table compares each kind of cost with plain tensor parallelism.

| | Against plain tensor parallelism |
|---|---|
| Layer norm, dropout and residual tensors | 1/N of the size |
| Tensors inside the split layers | the same |
| Data sent by the collectives in the blocks | the same |

## When to use it

Use sequence parallelism whenever you use tensor parallelism. It saves a share of the
activation memory, and what it adds is small: one all-reduce per step and some launch
overhead. The frameworks that implement tensor parallelism implement sequence
parallelism too, so in practice it is a setting to turn on.

Sequence parallelism does not shrink the attention scores, as Figure 6 shows. For
long sequences those take most of the memory. They need the sequence to be split inside
attention as well.

![What sequence parallelism leaves untouched](../assets/diagrams/sp-limit.svg)

<sub><b>Figure 6.</b> The three kinds of activation one GPU holds, each with its size and what sequence parallelism does to it. The tensors between the split layers are divided by N. The feed-forward activation and the attention scores are unchanged. The attention scores, which the picture calls attention weights, are the only tensor that grows with the square of the sequence length.</sub>

## Where it sits in a large run

A large training run stacks several kinds of splitting. The table gives one
illustrative layout.

| Technique | Degree | Where |
|---|---|---|
| Tensor parallelism, with sequence parallelism | 8 | inside each machine, on its fastest links |
| Pipeline parallelism | 4 | across machines, different layers on each |
| Data parallelism, with ZeRO-1 | 16 | across copies of all of the above |

That is 8 x 4 x 16 = 512 GPUs. For a
model of 70 billion weights, each GPU holds
70 billion / 8 / 4 = 2.2 billion weights, which is
4.4 GB of weights in bf16. ZeRO-1 shares the optimizer state out
across the 16 data-parallel copies, which leaves
1.6 GB of optimizer state on each GPU. Activations come on
top and depend on the batch.

## What to remember

- Tensor parallelism leaves layer norm, dropout and the residual additions on a full
  copy of the activation on every GPU.
- Sequence parallelism swaps each all-reduce for a reduce-scatter and a later
  all-gather, so each GPU holds 1/N of the tokens between the split layers.
- For the tiny block, one GPU keeps 256 numbers in place of 384, which is
  33% fewer.
- The collectives in a block send 128 bytes per GPU either way.
- At the assumed real size the saving is 47%, because the
  attention scores are the largest tensor and stay whole.

These numbers say where sequence parallelism pays. It removes memory that grows in step
with the sequence length, at the cost of one extra all-reduce per step and the launch
time of the extra collectives. It leaves the tensors inside the split layers alone, so
the saving falls as those tensors take a larger share. For long sequences the attention
scores take that share, and splitting them is the job of context parallelism.
