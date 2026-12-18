# Tensor parallelism, a worked example

A model whose layers do not fit on one GPU needs the weight matrices themselves divided.
Tensor parallelism (TP) does that: it splits each weight matrix across GPUs, and the
GPUs compute every layer together. This page follows one tiny transformer block through
tensor parallelism on two GPUs and writes out every number on the way. The split block
gives the same output as the block on one GPU, each GPU holds 124 of its 228
parameters, and the only communication is two all-reduces.

Every value below is computed from the weights shown and checked against the same block
computed on a single GPU with nothing split. Two notebooks run the same ideas on real
GPUs:
[`01_tensor_parallelism_from_scratch.ipynb`](01_tensor_parallelism_from_scratch.ipynb) for
training and
[`02_tensor_parallelism_for_inference.ipynb`](02_tensor_parallelism_for_inference.ipynb)
for serving.

## What tensor parallelism is

Tensor parallelism splits the individual weight matrices across GPUs, where data
parallelism gives every GPU the full model and a different batch. Each GPU holds a slice
of every layer and computes a partial result. The partial results are then combined.
Figure 1 and the table below compare the two on two GPUs.

![Data parallelism copies the model, tensor parallelism cuts it](../assets/diagrams/tp-walk-versus.svg)

<sub><b>Figure 1.</b> Two GPUs under data parallelism and under tensor parallelism. Data parallelism gives each GPU the full model and its own batch, and the GPUs exchange gradients. Tensor parallelism gives each GPU half of the weights and the full batch, and the GPUs exchange activations.</sub>

| | Data parallelism | Tensor parallelism |
|---|---|---|
| GPU 0 | full model, batch A | left half of the weights, the full batch |
| GPU 1 | full model, batch B | right half of the weights, the full batch |
| What is exchanged | gradients | activations, the partial results |
| When | once, after the backward pass | inside every layer, during the forward pass |

Tensor parallelism reduces the memory each GPU needs by splitting the model itself.
ZeRO-3, the third stage of the Zero Redundancy Optimizer (ZeRO), does that too, in a
different way. ZeRO-3 stores a shard of every weight on each GPU, but before a layer
runs it gathers the weights of that layer in full, so every GPU still computes the whole
layer on its own batch. Tensor parallelism never assembles the layer, and each GPU
computes with its slice only. The activations inside the layer are therefore split as
well, as Figure 2 shows, and the GPUs have to exchange data in the middle of the
forward pass and not only at its edges.

![Only tensor parallelism splits the activations](../assets/diagrams/tp-split.svg)

<sub><b>Figure 2.</b> What one GPU holds under data parallelism, ZeRO-3 and tensor parallelism. A full bar is the whole of that kind of state and a short bar is a 1/N share. Tensor parallelism is the only one of the three that shortens the bar for activations.</sub>

## The tiny transformer

The example is one transformer block small enough to compute by hand. The table below
gives its sizes.

| | |
|---|---|
| Hidden dimension, `d_model` | 4 |
| Attention heads | 2, so each head has dimension 4 / 2 = 2 |
| Feed-forward inner dimension, `d_ff` | 16, a 4x expansion |
| Sequence length | 3 tokens |
| GPUs, the TP degree | 2, called GPU 0 and GPU 1 |

The block is layer norm, attention, a residual add, layer norm, a feed-forward network
(FFN) and a second residual add. There is no vocabulary projection on this page. The
block stops at its own output, because the output head adds nothing new to the split.

A weight is written with one row per input feature and one column per output feature,
so a layer computes `x W`. The input is three tokens, one row each:

```text
x =
    [ 0.5, -0.3,  0.8,  0.1]
    [ 0.2,  0.7, -0.1,  0.4]
    [-0.6,  0.3,  0.5, -0.2]
```

## The two ways to split a weight

Tensor parallelism uses two complementary cuts. A cut by columns divides the output of a
layer, and a cut by rows divides its input.

### By columns

A column split gives each GPU a vertical slice of the weight matrix. A 4 x 16 weight
becomes two 4 x 8 weights: GPU 0 gets `W[:, 0:8]` and GPU 1 gets `W[:, 8:16]`. The input
`x` is the same on both GPUs. The output is split: each GPU produces half of the output
dimensions, as Figure 3 shows. The picture uses whole numbers small enough to
multiply mentally, and the rule is the same at any size.

![Split the weights by columns and the outputs sit side by side](../assets/diagrams/tp-column.svg)

<sub><b>Figure 3.</b> A matrix product with the weight split by columns across two GPUs. Every GPU needs all of `x` and multiplies it by its own columns of the weight. The pieces of the output are laid side by side. Amber arrows use the network.</sub>

### By rows

A row split gives each GPU a horizontal slice of the weight matrix. A 16 x 4 weight
becomes two 8 x 4 weights: GPU 0 gets `W[0:8, :]` and GPU 1 gets `W[8:16, :]`. The input
must be split: each GPU needs only half of the input dimensions. The output is partial.
It has the full shape on each GPU, but each GPU has computed only part of a sum, and the
parts have to be added, as Figure 4 shows.

![Split the weights by rows and the outputs have to be added](../assets/diagrams/tp-row.svg)

<sub><b>Figure 4.</b> A matrix product with the weight split by rows across two GPUs. Each GPU needs only its own slice of the input and produces a partial result with the full shape of the output. An all-reduce adds the partial results. Amber arrows use the network.</sub>

The table below sets the two cuts side by side.

| | Split by columns | Split by rows |
|---|---|---|
| What is cut | the output features | the input features |
| What each GPU needs | the whole input | its own slice of the input |
| What each GPU produces | a slice of the output | a full-size partial sum |
| How the pieces combine | side by side, a concatenation | added, an all-reduce |

## Applying it to the feed-forward network

The feed-forward network takes one cut of each kind: `W1` by columns and `W2` by rows.
It has two linear layers:

```text
FFN(x) = relu(x W1 + b1) W2 + b2

W1   4 x 16    the up projection, d_model to d_ff
b1   16
W2   16 x 4    the down projection, d_ff back to d_model
b2   4
```

### W1 by columns, W2 by rows

This order needs a single all-reduce, as Figure 5 shows. The input is the same on
both GPUs. `W1` is cut by columns, which needs no communication. The activation is
applied locally. `W2` is cut by rows, which ends in a sum, and that sum is the one
all-reduce. After it both GPUs hold the same output again.

![Columns first, rows second, and one all-reduce for two layers](../assets/diagrams/tp-mlp.svg)

<sub><b>Figure 5.</b> A two-layer network on two GPUs, with the first weight split by columns and the second by rows. The slice of the first output that a GPU computes is the slice of input its second layer needs, so the only exchange after the broadcast is one all-reduce (amber).</sub>

Figure 6 shows where the two cuts fall on the weights of this block.

![The two feed-forward weights are cut in different directions](../assets/diagrams/tp-walk-ffn-weights.svg)

<sub><b>Figure 6.</b> The two feed-forward weights of the tiny block and the GPU that holds each part. `W1`, 4 x 16, is cut by columns: columns 0 to 7 on GPU 0 and columns 8 to 15 on GPU 1. `W2`, 16 x 4, is cut by rows: rows 0 to 7 on GPU 0 and rows 8 to 15 on GPU 1.</sub>

### The weights

`W1`, 4 x 16. The gap marks the cut: the left eight columns go to GPU 0 and the right
eight to GPU 1.

```text
          columns 0 to 7, GPU 0                                      columns 8 to 15, GPU 1
[ 0.10,  0.05, -0.22,  0.13,  0.08, -0.11,  0.19,  0.03]    [ 0.15, -0.07,  0.21,  0.04, -0.18,  0.12,  0.06, -0.09]
[-0.08,  0.17,  0.03, -0.11,  0.14,  0.09, -0.05,  0.20]    [ 0.11, -0.14,  0.08,  0.16, -0.03,  0.22, -0.10,  0.07]
[ 0.25, -0.06,  0.14,  0.09, -0.12,  0.18,  0.02, -0.15]    [ 0.19,  0.05, -0.08,  0.13,  0.21, -0.04,  0.10,  0.17]
[-0.03,  0.21, -0.07,  0.18,  0.11, -0.09,  0.16,  0.04]    [ 0.06,  0.23, -0.12,  0.09,  0.14, -0.06,  0.20, -0.11]
```

`b1` is cut with the columns it belongs to:

```text
GPU 0:  [ 0.01,  0.02, -0.01,  0.03,  0.00, -0.02,  0.01,  0.00]
GPU 1:  [ 0.02, -0.01,  0.01,  0.00,  0.03,  0.01, -0.02,  0.02]
```

`W2`, 16 x 4. The top eight rows go to GPU 0 and the bottom eight to GPU 1.

```text
rows 0 to 7, GPU 0
    [ 0.11, -0.05,  0.18,  0.03]
    [-0.06,  0.13,  0.02, -0.17]
    [ 0.15, -0.02,  0.09,  0.21]
    [-0.10,  0.07, -0.13,  0.05]
    [ 0.19, -0.06,  0.14,  0.01]
    [ 0.08,  0.12, -0.04,  0.16]
    [-0.07,  0.20,  0.11, -0.09]
    [ 0.14, -0.03,  0.17,  0.06]

rows 8 to 15, GPU 1
    [ 0.09,  0.15, -0.08,  0.12]
    [-0.11,  0.04,  0.19, -0.02]
    [ 0.16, -0.09,  0.03,  0.20]
    [ 0.02,  0.18, -0.06,  0.11]
    [-0.14,  0.07,  0.13,  0.04]
    [ 0.10, -0.12,  0.08,  0.17]
    [ 0.05,  0.21, -0.10,  0.09]
    [-0.08,  0.06,  0.15, -0.04]
```

`b2` is not split. It is added once, after the all-reduce:

```text
b2 = [ 0.01, -0.02,  0.03,  0.00]
```

## The feed-forward pass, step by step

The pass takes five steps, and only one of them uses the network. Figure 7 shows
the steps with the shape each GPU holds at each one.

![The feed-forward network on two GPUs, with every shape](../assets/diagrams/tp-walk-ffn-path.svg)

<sub><b>Figure 7.</b> The feed-forward network of the tiny block on two GPUs, with the shape of every tensor. Each GPU multiplies by its columns of `W1`, applies the activation and multiplies by its rows of `W2` without communication. One all-reduce of a 3 by 4 tensor (amber) then gives both GPUs the sum, and each GPU adds `b2`.</sub>

The worked numbers follow token 0, the first row of `x`: `[ 0.5, -0.3,  0.8,  0.1]`.
Products are rounded to three places, so a line of them can differ from its total in the
last digit.

### Step 1: column-split product with W1

Both GPUs receive the same `x`. Each computes `x` times its own eight columns, plus its
half of `b1`. The result on each GPU is 3 x 8.

GPU 0 computes `h0 = x W1[:, 0:8] + b1[0:8]`. Element 0 for token 0 is `x[0]` times
column 0 of `W1`, plus `b1[0]`:

```text
    0.5 x 0.10 + (-0.3) x (-0.08) + 0.8 x 0.25 + 0.1 x (-0.03) + 0.01
    = 0.050 + 0.024 + 0.200 + (-0.003) + 0.010
    = 0.281
```

Element 1 uses column 1:

```text
    0.5 x 0.05 + (-0.3) x 0.17 + 0.8 x (-0.06) + 0.1 x 0.21 + 0.02
    = 0.025 + (-0.051) + (-0.048) + 0.021 + 0.020
    = -0.033
```

The same arithmetic for all eight elements gives:

```text
h0[0] = [ 0.281, -0.033, -0.024,  0.218, -0.087,  0.033,  0.152, -0.161]
```

GPU 1 computes `h1 = x W1[:, 8:16] + b1[8:16]`. Its element 0 uses column 8:

```text
    0.5 x 0.15 + (-0.3) x 0.11 + 0.8 x 0.19 + 0.1 x 0.06 + 0.02
    = 0.075 + (-0.033) + 0.152 + 0.006 + 0.020
    = 0.220
```

```text
h1[0] = [ 0.220,  0.060,  0.015,  0.085,  0.131, -0.034,  0.140,  0.079]
```

The state after `W1`, for all three tokens:

```text
GPU 0 holds h0, hidden dimensions 0 to 7
    [ 0.281, -0.033, -0.024,  0.218, -0.087,  0.033,  0.152, -0.161]
    [-0.063,  0.239, -0.075,  0.042,  0.170, -0.033,  0.075,  0.177]
    [ 0.057, -0.031,  0.215, -0.072, -0.088,  0.181, -0.141, -0.041]

GPU 1 holds h1, hidden dimensions 8 to 15
    [ 0.220,  0.060,  0.015,  0.085,  0.131, -0.034,  0.140,  0.079]
    [ 0.132, -0.035,  0.068,  0.143,  0.008,  0.168, -0.008, -0.010]
    [ 0.046, -0.031, -0.108,  0.071,  0.206, -0.004, -0.076,  0.202]
```

Nothing has been sent so far. Each GPU holds an independent half of the hidden vector.

### Step 2: the activation

ReLU works on one number at a time, so each GPU applies it to its own half
independently.

```text
GPU 0, token 0
  before  [ 0.281, -0.033, -0.024,  0.218, -0.087,  0.033,  0.152, -0.161]
  after   [ 0.281,  0.000,  0.000,  0.218,  0.000,  0.033,  0.152,  0.000]
  set to zero: positions 1, 2, 4, 7

GPU 1, token 0
  before  [ 0.220,  0.060,  0.015,  0.085,  0.131, -0.034,  0.140,  0.079]
  after   [ 0.220,  0.060,  0.015,  0.085,  0.131,  0.000,  0.140,  0.079]
  set to zero: position 5
```

### Step 3: row-split product with W2

Each GPU multiplies its 8-dimensional activation by its 8 x 4 slice of `W2`. The result
is 3 x 4, the full output shape, but it is a partial output.

GPU 0 computes `y0 = a0 W2[0:8, :]`. Element 0 for token 0 is `a0[0]` times column 0 of
its slice:

```text
    0.281 x 0.11 + 0.000 x (-0.06) + 0.000 x 0.15 + 0.218 x (-0.10) +
      0.000 x 0.19 + 0.033 x 0.08 + 0.152 x (-0.07) + 0.000 x 0.14
    = 0.031 + 0.000 + 0.000 + (-0.022) + 0.000 + 0.003 + (-0.011) + 0.000
    = 0.001
```

Element 1 uses column 1:

```text
    0.281 x (-0.05) + 0.000 x 0.13 + 0.000 x (-0.02) + 0.218 x 0.07 +
      0.000 x (-0.06) + 0.033 x 0.12 + 0.152 x 0.20 + 0.000 x (-0.03)
    = (-0.014) + 0.000 + 0.000 + 0.015 + 0.000 + 0.004 + 0.030 + 0.000
    = 0.036
```

```text
y0[0] = [ 0.001,  0.036,  0.038,  0.011]      partial, not final
```

GPU 1 computes `y1 = a1 W2[8:16, :]`. Its element 0:

```text
    0.220 x 0.09 + 0.060 x (-0.11) + 0.015 x 0.16 + 0.085 x 0.02 +
      0.131 x (-0.14) + 0.000 x 0.10 + 0.140 x 0.05 + 0.079 x (-0.08)
    = 0.020 + (-0.007) + 0.002 + 0.002 + (-0.018) + 0.000 + 0.007 + (-0.006)
    = 0.000
```

```text
y1[0] = [ 0.000,  0.093,  0.004,  0.052]      partial, not final
```

### Step 4: the all-reduce

This step is the only communication in the feed-forward network. Both GPUs hold a
partial output, and the all-reduce sums the two.

```text
GPU 0 has   y0[0] = [ 0.001,  0.036,  0.038,  0.011]
GPU 1 has   y1[0] = [ 0.000,  0.093,  0.004,  0.052]

after the all-reduce, both GPUs have
            y[0]  = [ 0.001,  0.128,  0.042,  0.063]
```

Each GPU contributes 4 values per token and ends up with 4 values per token. The
collective runs once for all three tokens together, so it carries 3 x 4 = 12 values.

### Step 5: add the bias

Both GPUs add the same `b2` to the same sum, so their outputs stay identical.

```text
y[0] + b2 = [ 0.001,  0.128,  0.042,  0.063] + [ 0.01, -0.02,  0.03,  0.00]
          = [ 0.011,  0.108,  0.072,  0.063]
```

The same FFN computed on one GPU with nothing split gives, for token 0,
`[ 0.011,  0.108,  0.072,  0.063]`. The two results match. For all three tokens:

```text
    [ 0.011,  0.108,  0.072,  0.063]
    [ 0.085,  0.033,  0.089,  0.041]
    [ 0.024,  0.041,  0.102,  0.089]
```

## Why this particular split works

Cutting `W1` by columns and then `W2` by rows keeps the communication to a single sum.
Write `W1` as its left and right halves and `W2` as its top and bottom halves.

```text
h = x [W1_left , W1_right]
  = [x W1_left , x W1_right]            two independent products, laid side by side
  = [h0 , h1]

a = relu(h)
  = [relu(h0) , relu(h1)]               element by element, still independent
  = [a0 , a1]

y = a [W2_top over W2_bottom]
  = a0 W2_top  +  a1 W2_bottom          a sum of two independent products
  = y0 + y1
```

The first group of lines says a column split needs no communication: the two halves of
`h` never mix. The last group says a row split ends in a sum, and a sum across GPUs is
exactly what an all-reduce computes. In between, the activation touches one number at a
time, so nothing has to move.

Communication happens once, at the end of the FFN, and not between its operations. The
reverse order does not work this way: cutting `W1` by rows needs the sum before the
activation can run. Figure 8 compares the two orders. With columns first, the input
is broadcast, each GPU keeps its slice of the hidden vector to itself, and one
all-reduce finishes the job. With rows first, the input is scattered, an all-reduce has
to rebuild the whole hidden vector in the middle, and the output slices then need an
all-gather.

![The order of the two cuts decides how often the GPUs talk](../assets/diagrams/tp-order.svg)

<sub><b>Figure 8.</b> Two layers, `Y = X W1` then `Z = Y W2`, split in both orders on two GPUs. Amber steps use the network. Columns then rows needs a broadcast and one all-reduce. Rows then columns needs a scatter, an all-reduce between the layers and an all-gather at the end.</sub>

## Applying it to attention

Multi-head attention divides along its heads, because a head needs nothing from any
other head. With 2 heads and 2 GPUs, each GPU takes one head, as Figure 9
shows.

![Attention heads are already independent](../assets/diagrams/tp-attention.svg)

<sub><b>Figure 9.</b> Attention on two GPUs with one head each. The query, key and value projections are split by columns, each GPU runs attention for its own head, and the output projection is split by rows. Nothing is exchanged until the single all-reduce (amber) after the output projection.</sub>

### The structure of attention

Attention computes queries, keys and values, mixes the values inside each head, and
projects the joined heads:

```text
Q = x W_q        3 x 4, read as 2 heads of 3 x 2
K = x W_k        3 x 4, read as 2 heads of 3 x 2
V = x W_v        3 x 4, read as 2 heads of 3 x 2

for each head h:
    A_h = softmax(Q_h K_h^T / sqrt(d_k))        3 x 3
    O_h = A_h V_h                               3 x 2

O = [O_0 , O_1]        the heads side by side, 3 x 4
y = O W_o              the output projection, 3 x 4
```

### The weights

`W_q`, `W_k` and `W_v` are cut by columns, on the boundary between heads. Columns 0 and
1 produce head 0 and go to GPU 0. Columns 2 and 3 produce head 1 and go to GPU 1. `W_o`
is cut by rows the same way: its rows 0 and 1 consume the output of head 0, and rows 2
and 3 consume the output of head 1. Figure 10 shows the four cuts.

![Each GPU takes one attention head](../assets/diagrams/tp-walk-attention-weights.svg)

<sub><b>Figure 10.</b> The four attention weights of the tiny block and the GPU that holds each part. `W_q`, `W_k` and `W_v` are cut by columns, so each GPU holds the two columns that produce its head. `W_o` is cut by rows, so each GPU holds the two rows that take the output of its head.</sub>

```text
GPU 0, head 0                           GPU 1, head 1

W_q[:, 0:2]                             W_q[:, 2:4]
[ 0.12,  0.34]                          [-0.21,  0.05]
[-0.15,  0.22]                          [ 0.11, -0.08]
[ 0.30, -0.10]                          [ 0.18,  0.27]
[-0.05,  0.14]                          [-0.33,  0.09]

W_k[:, 0:2]                             W_k[:, 2:4]
[ 0.20, -0.11]                          [ 0.07,  0.15]
[ 0.03,  0.28]                          [-0.14,  0.10]
[-0.22,  0.06]                          [ 0.31, -0.05]
[ 0.17, -0.09]                          [ 0.02,  0.24]

W_v[:, 0:2]                             W_v[:, 2:4]
[ 0.08,  0.19]                          [-0.12,  0.25]
[-0.07,  0.33]                          [ 0.04, -0.16]
[ 0.21, -0.03]                          [ 0.15,  0.11]
[-0.14,  0.08]                          [ 0.26, -0.02]
```

```text
W_o[0:2, :], on GPU 0
    [ 0.13, -0.08,  0.22,  0.05]
    [-0.11,  0.17,  0.04, -0.14]

W_o[2:4, :], on GPU 1
    [ 0.19, -0.03,  0.15,  0.10]
    [-0.06,  0.21, -0.09,  0.12]
```

## The attention pass, step by step

The pass takes four steps, and only the last one uses the network. To keep the
arithmetic easy to follow, this section feeds `x` straight into attention. The layer
norm that comes first in the real block returns in the next section.

### Step 1: queries, keys and values

GPU 0 computes `Q0 = x W_q[:, 0:2]`, which is 3 x 2. For token 0:

```text
Q0[0,0]
    0.5 x 0.12 + (-0.3) x (-0.15) + 0.8 x 0.30 + 0.1 x (-0.05)
    = 0.060 + 0.045 + 0.240 + (-0.005)
    = 0.340

Q0[0,1]
    0.5 x 0.34 + (-0.3) x 0.22 + 0.8 x (-0.10) + 0.1 x 0.14
    = 0.170 + (-0.066) + (-0.080) + 0.014
    = 0.038
```

The same arithmetic for every token, and for keys and values, on both GPUs gives:

```text
GPU 0, head 0                           GPU 1, head 1

Q0 =                                    Q1 =
[ 0.340,  0.038]                        [-0.027,  0.274]
[-0.131,  0.288]                        [-0.115, -0.037]
[ 0.043, -0.216]                        [ 0.315,  0.063]

K0 =                                    K1 =
[-0.068, -0.100]                        [ 0.327,  0.029]
[ 0.151,  0.132]                        [-0.107,  0.201]
[-0.255,  0.198]                        [ 0.067, -0.133]

V0 =                                    V1 =
[ 0.215, -0.020]                        [ 0.074,  0.259]
[-0.110,  0.304]                        [ 0.093, -0.081]
[ 0.064, -0.046]                        [ 0.107, -0.139]
```

Nothing has been sent yet. Each GPU has computed queries, keys and values for its own
head.

### Step 2: attention scores per head

Each GPU compares its queries with its keys and divides by `sqrt(d_k)`, independently
of the other GPU. Here `d_k = 2`, so the divisor is 1.414.

On GPU 0, the scores of token 0 against tokens 0, 1 and 2:

```text
S[0,0] = (0.340 x (-0.068) + 0.038 x (-0.100)) / 1.414 = -0.0190
S[0,1] = (0.340 x 0.151 + 0.038 x 0.132) / 1.414 = 0.0398
S[0,2] = (0.340 x (-0.255) + 0.038 x 0.198) / 1.414 = -0.0560
```

All the scores, before the softmax. Row i is how strongly token i looks at each token:

```text
S0, on GPU 0                            S1, on GPU 1
[-0.0190,  0.0398, -0.0560]             [-0.0006,  0.0410, -0.0270]
[-0.0141,  0.0129,  0.0639]             [-0.0273,  0.0034, -0.0020]
[ 0.0132, -0.0156, -0.0380]             [ 0.0741, -0.0149,  0.0090]
```

After the softmax, each row sums to 1:

```text
A0, on GPU 0                            A1, on GPU 1
[ 0.331,  0.351,  0.319]                [ 0.332,  0.346,  0.323]
[ 0.322,  0.330,  0.348]                [ 0.327,  0.337,  0.336]
[ 0.342,  0.333,  0.325]                [ 0.351,  0.321,  0.329]
```

The rows are close to uniform, about a third each. The weights here are small and
arbitrary, so the scores are all near zero. A trained model shows sharper patterns, and
the arithmetic is the same.

### Step 3: attention output per head

Each GPU mixes its values with its attention weights, again independently: `O = A V`,
which is 3 x 2. On GPU 0 for token 0:

```text
O[0,0] = 0.331 x 0.215 + 0.351 x (-0.110) + 0.319 x 0.064 = 0.053
O[0,1] = 0.331 x (-0.020) + 0.351 x 0.304 + 0.319 x (-0.046) = 0.085
```

```text
O0, on GPU 0                            O1, on GPU 1
[ 0.053,  0.085]                        [ 0.091,  0.013]
[ 0.055,  0.078]                        [ 0.091,  0.011]
[ 0.058,  0.079]                        [ 0.091,  0.019]
```

Still nothing has been sent. A head needs nothing from any other head.

### Step 4: output projection and all-reduce

Each GPU multiplies the output of its head by its two rows of `W_o`. The result is
3 x 4, the full width, and partial.

GPU 0, token 0, `y0 = O0 W_o[0:2, :]`:

```text
    y[0,0] = 0.053 x 0.13 + 0.085 x (-0.11) = -0.003
    y[0,1] = 0.053 x (-0.08) + 0.085 x 0.17 = 0.010
    y[0,2] = 0.053 x 0.22 + 0.085 x 0.04 = 0.015
    y[0,3] = 0.053 x 0.05 + 0.085 x (-0.14) = -0.009
```

GPU 1, token 0, `y1 = O1 W_o[2:4, :]`:

```text
    y[0,0] = 0.091 x 0.19 + 0.013 x (-0.06) = 0.017
    y[0,1] = 0.091 x (-0.03) + 0.013 x 0.21 = 0.000
    y[0,2] = 0.091 x 0.15 + 0.013 x (-0.09) = 0.013
    y[0,3] = 0.091 x 0.10 + 0.013 x 0.12 = 0.011
```

The all-reduce adds them:

```text
GPU 0 has   y0[0] = [-0.003,  0.010,  0.015, -0.009]
GPU 1 has   y1[0] = [ 0.017,  0.000,  0.013,  0.011]

after the all-reduce, both GPUs have
            y[0]  = [ 0.014,  0.010,  0.028,  0.001]
```

The final attention output, identical on both GPUs:

```text
    [ 0.014,  0.010,  0.028,  0.001]
    [ 0.015,  0.008,  0.028,  0.002]
    [ 0.015,  0.010,  0.028,  0.003]
```

Attention computed on one GPU, with both heads and the whole of `W_o`, gives the same
matrix.

## The full transformer block with tensor parallelism

The whole block needs two all-reduces, one after attention and one after the FFN, and
everything else runs on each GPU alone. Figure 11 shows which parts of the block
are split.

![Two all-reduces per transformer block](../assets/diagrams/tp-block.svg)

<sub><b>Figure 11.</b> One transformer block under tensor parallelism. Filled boxes hold a slice of a layer and outlined boxes hold all of it. The two amber boxes are the all-reduces, one after attention and one after the feed-forward network.</sub>

### Where the block communicates

The table below lists the steps of the block in the order the data meets them. Only the
two all-reduce rows use the network.

| Step | What it does | Split? | Communication |
|---|---|---|---|
| Layer norm 1 | normalizes the full hidden vector | no, computed in full on both GPUs | none |
| `W_q`, `W_k`, `W_v` | queries, keys and values | by columns, one head per GPU | none |
| Attention | scores, softmax, mixing the values | each GPU does its own head | none |
| `W_o` | the output projection | by rows | none yet, the result is partial |
| All-reduce | sums the partial outputs | | communication point 1 |
| Add | the residual connection | no, computed in full on both GPUs | none |
| Layer norm 2 | normalizes the full hidden vector | no | none |
| `W1` | the up projection | by columns, half the hidden dimensions per GPU | none |
| ReLU | the activation | each GPU does its own half | none |
| `W2` | the down projection | by rows | none yet, the result is partial |
| All-reduce | sums the partial outputs | | communication point 2 |
| Add | the residual connection | no | none |

Per transformer block that is two all-reduces, each carrying `batch x tokens x d_model`
values: one after attention and one after the FFN. The layer norms and the residual
additions need the full hidden vector, so they are not split. They can run on every GPU
because each all-reduce hands every GPU the full vector before they run.

### The block, run end to end

With the layer norms in place (gain 1 and bias 0, their initial values), token 0 goes
through layer norm 1 as follows:

```text
mean   = (0.5 + (-0.3) + 0.8 + 0.1) / 4 = 0.275
spread = sqrt(the mean of the squared distances from 0.275) = 0.415
LN1(x)[0] = (x[0] - 0.275) / 0.415 = [ 0.543, -1.387,  1.266, -0.422]
```

Then come attention on two GPUs, all-reduce 1 and the residual add:

```text
x + attention(LN1(x)) =
    [ 0.517, -0.321,  0.820,  0.093]
    [ 0.235,  0.662, -0.065,  0.407]
    [-0.573,  0.284,  0.524, -0.183]
```

Then come layer norm 2, the FFN on two GPUs, all-reduce 2 and the second residual add.
The output of the block, on both GPUs:

```text
    [ 0.530, -0.221,  0.951,  0.163]
    [ 0.412,  0.618,  0.133,  0.455]
    [-0.523,  0.401,  0.715,  0.029]
```

The same block computed on one GPU with nothing split gives the same three rows. Two
all-reduces are the only communication.

## Memory: tensor parallelism against none

Each GPU holds 124 of the 228 parameters of the block, a 45.6% reduction
and not 50%. Figure 12 shows the count for each part of the block. The two tables
below give the same count tensor by tensor and then by part.

![Each GPU holds 124 of the block's 228 parameters](../assets/diagrams/tp-walk-params.svg)

<sub><b>Figure 12.</b> Parameters in each part of the tiny block. For each part, the upper bar counts the whole block on one GPU and the lower bar counts one GPU of two under tensor parallelism. The matrices halve and the pieces that work on the full hidden vector do not, so each GPU holds 124 of the 228 parameters.</sub>

| tensor | part of | shape | whole block | one GPU | split |
|---|---|---|---|---|---|
| W_q | attention | 4 x 4 | 16 | 8 | by columns |
| W_k | attention | 4 x 4 | 16 | 8 | by columns |
| W_v | attention | 4 x 4 | 16 | 8 | by columns |
| W_o | attention | 4 x 4 | 16 | 8 | by rows |
| W1 | feed-forward | 4 x 16 | 64 | 32 | by columns |
| b1 | feed-forward | 16 | 16 | 8 | by columns |
| W2 | feed-forward | 16 x 4 | 64 | 32 | by rows |
| b2 | feed-forward | 4 | 4 | 4 | kept whole |
| LN1 gain | layer norms | 4 | 4 | 4 | kept whole |
| LN1 bias | layer norms | 4 | 4 | 4 | kept whole |
| LN2 gain | layer norms | 4 | 4 | 4 | kept whole |
| LN2 bias | layer norms | 4 | 4 | 4 | kept whole |

| part of the block | whole block | one GPU |
|---|---|---|
| attention | 64 | 32 |
| feed-forward | 148 | 76 |
| layer norms | 16 | 16 |
| total | 228 | 124 |

The reduction is not 50%, because `b2` and the layer norms work on the full hidden
vector and every GPU keeps them whole.

### Activations in the forward pass

Activations follow the same pattern as the weights: they halve inside the split regions
and stay whole between them. The table below counts the values each GPU holds for this
block.

| activation | shape, whole block | values | shape, one GPU | values on one GPU |
|---|---|---|---|---|
| hidden vector between the two feed-forward layers | 3 x 16 | 48 | 3 x 8 | 24 |
| queries, keys and values together | 3 x (3 x 4) | 36 | 3 x (3 x 2) | 18 |
| block input, residual stream, layer norm output | 3 x 4 | 12 | 3 x 4 | 12 |

The activations that carry the full hidden vector between regions are the second reason
the memory a GPU needs does not fall all the way to 1/N.

### The same counts, measured

The companion notebook trains a 1.04B-parameter model at every
degree this machine allows. The table below gives its measured numbers, one row per
degree.

| degree | share of the weights on one GPU | peak GB per GPU | ms per step | share of the step inside all-reduce | final loss |
|---|---|---|---|---|---|
| TP=1 | 100% | 19.4 | 103 | 0% | 4.456 |
| TP=2 | 52% | 10.0 | 78 | 20% | 4.456 |
| TP=4 | 27% | 5.3 | 68 | 28% | 4.456 |
| TP=8 | 15% | 3.0 | 72 | 44% | 4.456 |

The share of the weights does not reach 1/8 at TP=8, for the reason the tiny
block shows: some tensors are kept whole. The loss is the same at every degree, because
the split changes where the arithmetic happens and not what it computes. The step gets
1.4x shorter on 8 GPUs, not 8x, and the column for the share of the
step inside all-reduce shows where the rest goes. Most of the gain comes from the
optimizer update, which shrinks with the weights each GPU holds. The forward and
backward passes trade smaller matrix products for all-reduces.

### Sequence parallelism

Sequence parallelism removes the full copy that stays on every GPU between split
regions. Every GPU still holds the full hidden vector for every token there, because
layer norm and the residual addition work across the whole width. As Figure 13
shows, the row-split layer ends with a reduce-scatter along the token dimension, so each
GPU receives the summed output for 1/N of the tokens. Layer norm works one token at a
time and runs on that share. An all-gather brings the tokens back together before the
next column-split layer. A reduce-scatter and an all-gather together move the same
volume as the all-reduce they replace.

![Sequence parallelism splits the tokens between split layers](../assets/diagrams/tp-sequence.svg)

<sub><b>Figure 13.</b> The feed-forward half of a block with sequence parallelism on two GPUs. Outlined boxes hold 1/N of the tokens at full width, and filled boxes hold all tokens at 1/N width. An all-gather before the column split and a reduce-scatter after the row split (both amber) take the place of the all-reduce.</sub>

## Communication cost

Every block puts one full activation on the network twice, as Figure 14 shows, and
the size of that activation does not depend on the TP degree.

![Every block puts one full activation on the network twice](../assets/diagrams/tp-walk-comm.svg)

<sub><b>Figure 14.</b> One block of the tiny model (top) and of a larger shape (bottom), as attention, all-reduce, feed-forward network, all-reduce. Each all-reduce (amber) carries one activation of `batch x tokens x d_model` values, whatever the TP degree. The other steps are local work on a slice.</sub>

An all-reduce carries one activation: `batch x tokens x d_model` values. For this block
that is 3 x 4 = 12 values, or 24 bytes in bf16,
which stores each value in 2 bytes. The table below applies the same formula to a batch
of 8, 2048 tokens, a hidden size of 4096 and bf16.

|  | this block | the larger shape |
|---|---|---|
| one all-reduce carries | 12 values, 24 bytes | 67,108,864 values, 128 MiB (134 MB) |
| one block, two all-reduces | 48 bytes | 256 MiB |
| a forward pass through 32 blocks |  | 8 GiB |
| a training step, forward and backward |  | 16 GiB |

The payload does not depend on the TP degree. What each GPU has to send does. A ring
all-reduce over N GPUs has each GPU send `2 (N - 1) / N` times the payload: once around
the ring to build the sum and once more to hand it out. The table below gives that
amount for three group sizes.

| GPUs in the group | one GPU sends | this block | the larger shape |
|---|---|---|---|
| 2 | 1.00 x the payload | 24 bytes | 128 MiB |
| 4 | 1.50 x the payload | 36 bytes | 192 MiB |
| 8 | 1.75 x the payload | 42 bytes | 224 MiB |

With two GPUs each one sends the payload once, and the amount approaches twice the
payload as the group grows. Training pays this twice. The backward pass meets the same
two points in every block: the gradient that flows back into the input of a column-split
layer is a sum over the GPUs, and an all-reduce forms it.

None of this traffic can hide behind computation, as Figure 15 shows. The
operation after each all-reduce needs its result, so the GPUs wait. Tensor parallelism
is therefore normally kept to the GPUs inside one node, a single machine whose GPUs are
joined by its fastest links. It is not stretched across nodes over the slower network
between them.

![A tensor-parallel all-reduce cannot hide](../assets/diagrams/tp-critical-path.svg)

<sub><b>Figure 15.</b> Timelines of one step under data parallelism and under tensor parallelism. Amber bars are all-reduces. In data parallelism the gradients travel while the backward pass continues. In tensor parallelism every layer stops until its own all-reduce returns.</sub>

## Scaling to real models

The arithmetic of the tiny block carries over to real shapes. This section applies it to
a 7B model inside one node and to a 70B
model on 64 GPUs. The shapes are assumptions, not measurements.

### A 7B model at TP=8

The model sits inside a single node of 8 GPUs. The assumed shapes are
7B parameters, a hidden size of 4096, 32 heads of
dimension 128, a feed-forward width of 11008, a batch of 8
and 2048 tokens. The right column of the table below divides by 8
everything that tensor parallelism splits.

|  | no tensor parallelism | TP=8, one GPU |
|---|---|---|
| parameters | 7B | 0.875B |
| weights in bf16 | 14 GB | 1.75 GB |
| feed-forward hidden activation, one layer | 8 x 2048 x 11008 = 180M values | 8 x 2048 x 1376 = 22.5M values |
| attention heads | 32 | 4 |
| key and value cache, one layer | 2 x 8 x 2048 x 128 x 32 = 134M values | 2 x 8 x 2048 x 128 x 4 = 17M values |

The parameter and weight rows are upper bounds on the saving. They treat every parameter
as split, and the tiny block above shows that a few are not. During generation each GPU
keeps the cached keys and values for its own heads only, so the cache is split along
with the heads.

### With data parallelism

Take 64 GPUs training a 70B model, arranged
as Figure 16 shows.

![64 GPUs as 8 nodes of 8](../assets/diagrams/tp-walk-hybrid.svg)

<sub><b>Figure 16.</b> 64 GPUs arranged as 8 nodes of 8. Inside a node the GPUs run tensor parallelism, with an all-reduce in every layer (amber) on the fast links of the node. Across nodes, data parallelism averages the gradients once per step.</sub>

- Tensor parallelism at degree 8 runs inside each node, across its
  8 GPUs and their fast links.
- Data parallelism at degree 8 runs across the 8 nodes, over the
  slower network between them.

Each GPU holds 1/8 of every split layer: at most 8.75B
parameters, or 17.5 GB of weights in bf16, where a whole
copy would be 140 GB. Each node works on
1/8 of the global batch, and all 8 GPUs of a node work on that same
share together.

The two kinds of traffic match the two kinds of link. The tensor-parallel all-reduces
happen in every layer and the computation waits for each one, so they stay on the fast
links inside a node. The data-parallel gradient sync happens once per step and can
overlap with the backward pass, so it tolerates the slower network.

The same layout serves inference, as Figure 17 shows. There the groups do not
synchronize at all. Each tensor-parallel group is an independent replica of the model
and answers different requests.

![Tensor parallel inside a group, replicas across groups](../assets/diagrams/tp-layout.svg)

<sub><b>Figure 17.</b> Eight GPUs arranged as two replicas of the model, each split four ways. One request is split across the GPUs of a group, with an all-reduce on every layer (amber). Different requests go to different replicas.</sub>

## Summary: why tensor parallelism works

Tensor parallelism works because a column split followed by a row split confines the
communication to one sum. On the tiny block, two GPUs reproduce the output of the
unsplit block with two all-reduces, and each GPU holds 124 of the 228 parameters.
The rest of this section turns those results into rules for using the technique.

### The three rules

1. **Columns for the layers that expand or project:** `W1` in the FFN, and `W_q`, `W_k`,
   `W_v` in attention. A column split divides the output dimension and needs no
   communication. Each GPU computes an independent piece of the hidden state.
2. **Rows for the layers that bring it back:** `W2` in the FFN and `W_o` in attention.
   A row split divides the input dimension. The outputs are partial sums, and an
   all-reduce adds them. In the forward pass this is the only communication.
3. **Whole heads for attention:** Heads are already independent. With H heads and N
   GPUs, GPU i takes heads `i x H / N` up to `(i + 1) x H / N`, and the load is balanced
   as long as N divides H.

### Choosing the degrees

Figure 18 reduces the choice to two questions: whether the model fits on one GPU,
and whether the job is training or inference.

![When to use tensor parallelism](../assets/sketches/sketch-choose-tp.svg)

<sub><b>Figure 18.</b> A decision tree for tensor parallelism. A model that fits on one GPU needs none, only data-parallel replicas for throughput. A model that does not fit uses tensor parallelism inside a node, with data parallelism across nodes for training, or tensor parallelism alone for inference, sized so the weights and the cache fit.</sub>

**The tensor-parallel degree:** It is at most the number of GPUs in a node, typically 8,
and it has to divide the number of attention heads. It uses the fast links of the node
and reduces the memory each GPU needs. It adds two all-reduces to every block, and the
computation waits for each one.

**The data-parallel degree:** It is the number of tensor-parallel groups. It uses the
slower network between nodes and adds throughput, because more data is processed at
once. It synchronizes gradients only at the step boundary.

The inference notebook measures that choice on eight GPUs with a 72B-shaped model. The
table below gives the latency of one request and the total throughput for three ways to
group the GPUs.

| 8 GPUs as | ms to first token | tokens per second, all replicas |
|---|---|---|
| 1 x TP=8 | 164 | 7,806 |
| 2 x TP=4 | 230 | 10,278 |
| 4 x TP=2 | 376 | 12,018 |

One large group answers a single request soonest. Several small groups get through the
most tokens. The right plan depends on whether a user is waiting for one answer or a
queue of requests is waiting to be cleared.

### The tradeoffs

The table below compares tensor parallelism with data parallelism and ZeRO-3 on what
each one saves and what each one asks of the network.

|  | Data parallelism | Tensor parallelism | ZeRO-3 |
|---|---|---|---|
| Memory it saves | none: every GPU holds the whole model | weights, gradients, optimizer state and activations, by about 1/N | weights, gradients and optimizer state by 1/N, activations not at all |
| When it communicates | gradients, once per step | two all-reduces in every block, forward and again backward | an all-gather of each layer's weights, forward and again backward |
| What the network must be good at | moving a lot, tolerant of delay | low delay: the next operation waits for the result | moving a lot, tolerant of delay |
| Where it is used | across nodes | inside one node, on its fastest links | across nodes |
| How far it scales | many nodes | the GPUs of one node | many nodes |

### How large runs combine them

Large runs stack the techniques, each on the link that suits it. The table below
illustrates the arithmetic and does not describe any particular system.

| Technique | Degree | Where it sits |
|---|---|---|
| Tensor parallelism | 8 | inside each node |
| Pipeline parallelism, which gives consecutive groups of layers to different nodes | 8 | across the nodes of one model copy |
| Data parallelism | 64 | across model copies |
| ZeRO-1, which shards the optimizer state | | inside each data-parallel group |

One copy of the model then spans 8 x 8 = 64
GPUs, and 64 copies make 8 x 8 x 64 =
4,096 GPUs. In such a stack the tensor-parallel
degree still stops at the size of one node, because the computation waits for every one
of its all-reduces.
