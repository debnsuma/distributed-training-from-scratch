# Tensor parallelism, a concrete walkthrough with actual numbers

This page follows one tiny transformer block through tensor parallelism on two GPUs and
writes out every number on the way. Every value below is computed from the weights shown
and checked against the same block computed on a single GPU with nothing split.

Two notebooks run the same ideas on real GPUs:
[`01_tensor_parallelism_from_scratch.ipynb`](01_tensor_parallelism_from_scratch.ipynb) for
training and
[`02_tensor_parallelism_for_inference.ipynb`](02_tensor_parallelism_for_inference.ipynb)
for serving.

## What tensor parallelism is

Data parallelism gives every GPU the full model and a different batch. Tensor
parallelism (TP) splits the individual weight matrices across GPUs. Each GPU holds a
slice of every layer and computes a partial result. The partial results are then
combined.

![Data parallelism copies the model, tensor parallelism cuts it](../assets/diagrams/tp-walk-versus.png)

| | Data parallelism | Tensor parallelism |
|---|---|---|
| GPU 0 | full model, batch A | left half of the weights, the full batch |
| GPU 1 | full model, batch B | right half of the weights, the full batch |
| What is exchanged | gradients | activations, the partial results |
| When | once, after the backward pass | inside every layer, during the forward pass |

Tensor parallelism reduces the memory each GPU needs by splitting the model itself.
ZeRO-3 does that too, in a different way. ZeRO-3 stores a shard of every weight on each
GPU, but before a layer runs it gathers that layer's weights in full, so every GPU still
computes the whole layer on its own batch. Tensor parallelism never assembles the layer.
Each GPU computes with its slice only, which is why the activations inside the layer are
split as well, and why the GPUs have to talk to each other in the middle of the forward
pass and not only at its edges.

![Only tensor parallelism splits the activations](../assets/diagrams/tp-split.png)

## The tiny transformer

| | |
|---|---|
| Hidden dimension, `d_model` | 4 |
| Attention heads | 2, so each head has dimension 4 / 2 = 2 |
| Feed-forward inner dimension, `d_ff` | 16, a 4x expansion |
| Sequence length | 3 tokens |
| GPUs, the TP degree | 2, called GPU 0 and GPU 1 |

The block is layer norm, attention, a residual add, layer norm, a feed-forward network
(FFN) and a second residual add. There is no vocabulary projection on this page: the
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

Tensor parallelism uses two complementary cuts.

### By columns

Split the weight matrix along its columns. Each GPU gets a vertical slice. A 4 x 16
weight becomes two 4 x 8 weights: GPU 0 gets `W[:, 0:8]` and GPU 1 gets `W[:, 8:16]`.

The input `x` is the same on both GPUs. The output is split: each GPU produces half of
the output dimensions.

![Split the weights by columns and the outputs sit side by side](../assets/diagrams/tp-column.png)

The picture uses whole numbers small enough to multiply in your head. The rule is the
same at any size: every GPU needs all of `x`, and the pieces of the output are laid side
by side.

### By rows

Split the weight matrix along its rows. Each GPU gets a horizontal slice. A 16 x 4
weight becomes two 8 x 4 weights: GPU 0 gets `W[0:8, :]` and GPU 1 gets `W[8:16, :]`.

The input must be split: each GPU needs only half of the input dimensions. The output is
partial. It has the full shape on each GPU, but each GPU has computed only part of a sum,
and the parts have to be added.

![Split the weights by rows and the outputs have to be added](../assets/diagrams/tp-row.png)

| | Split by columns | Split by rows |
|---|---|---|
| What is cut | the output features | the input features |
| What each GPU needs | the whole input | its own slice of the input |
| What each GPU produces | a slice of the output | a full-size partial sum |
| How the pieces combine | side by side, a concatenation | added, an all-reduce |

## Applying it to the feed-forward network

The FFN has two linear layers:

```text
FFN(x) = relu(x W1 + b1) W2 + b2

W1   4 x 16    the up projection, d_model to d_ff
b1   16
W2   16 x 4    the down projection, d_ff back to d_model
b2   4
```

### The strategy: W1 by columns, W2 by rows

![Columns first, rows second, and one all-reduce for two layers](../assets/diagrams/tp-mlp.png)

The input is the same on both GPUs. `W1` is cut by columns, which needs no
communication. The activation is applied locally. `W2` is cut by rows, which ends in a
sum, and that sum is the one all-reduce. After it both GPUs hold the same output again.

![The two feed-forward weights are cut in different directions](../assets/diagrams/tp-walk-ffn-weights.png)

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

![The feed-forward network on two GPUs, with every shape](../assets/diagrams/tp-walk-ffn-path.png)

The worked numbers follow token 0, the first row of `x`: `[ 0.5, -0.3,  0.8,  0.1]`.
Products are rounded to three places, so a line of them can differ from its total in the
last digit.

### Step 1: the column-parallel product with W1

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

Continuing for all eight elements:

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

No communication has happened. Each GPU holds an independent half of the hidden
representation.

### Step 2: the activation, independently

ReLU works on one number at a time, so each GPU applies it to its own half.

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

### Step 3: the row-parallel product with W2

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

### Step 4: the all-reduce combines the partial results

This is the communication step of tensor parallelism. Both GPUs hold a partial output
and the two must be summed.

```text
GPU 0 has   y0[0] = [ 0.001,  0.036,  0.038,  0.011]
GPU 1 has   y1[0] = [ 0.000,  0.093,  0.004,  0.052]

after the all-reduce, both GPUs have
            y[0]  = [ 0.001,  0.128,  0.042,  0.063]
```

Each GPU contributes 4 values per token and ends up with 4 values per token. The
collective runs once for all three tokens together, so it carries 3 x 4 = 12 values.

### Step 5: add the bias, identically on both GPUs

```text
y[0] + b2 = [ 0.001,  0.128,  0.042,  0.063] + [ 0.01, -0.02,  0.03,  0.00]
          = [ 0.011,  0.108,  0.072,  0.063]
```

The same FFN computed on one GPU with nothing split gives, for token 0,
`[ 0.011,  0.108,  0.072,  0.063]`. They match. For all three tokens:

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
reverse order would not work this way: cutting `W1` by rows would need the sum before
the activation could run.

![The order of the two cuts decides how often the GPUs talk](../assets/diagrams/tp-order.png)

With columns first, the input is broadcast, each GPU keeps its slice of the hidden
vector to itself, and one all-reduce finishes the job. With rows first, the input is
scattered, an all-reduce has to rebuild the whole hidden vector in the middle, and the
output slices then need an all-gather.

## Applying it to attention

Multi-head attention divides naturally along its heads. With 2 heads and 2 GPUs, each
GPU takes one head.

![Attention heads are already independent](../assets/diagrams/tp-attention.png)

### The structure of attention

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
is cut by rows the same way: its rows 0 and 1 consume head 0's output, and rows 2 and 3
consume head 1's.

![Each GPU takes one attention head](../assets/diagrams/tp-walk-attention-weights.png)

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

To keep the arithmetic easy to follow, this section feeds `x` straight into attention.
The layer norm that comes first in the real block is added back in the next section.

### Step 1: queries, keys and values for each head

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

Doing the same for every token, and for keys and values, on both GPUs:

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

No communication yet. Each GPU has computed queries, keys and values for its own head.

### Step 2: attention scores, independently per head

Each GPU compares its queries with its keys and divides by `sqrt(d_k)`. Here `d_k = 2`,
so the divisor is 1.414.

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

The rows are close to uniform, about a third each. That is because these weights are
small and arbitrary, so the scores are all near zero. A trained model would show sharper
patterns. The arithmetic would be the same.

### Step 3: the attention output, independently per head

Each GPU mixes its values with its attention weights: `O = A V`, which is 3 x 2. On GPU
0 for token 0:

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

### Step 4: the output projection, by rows, then the all-reduce

Each GPU multiplies its head's output by its two rows of `W_o`. The result is 3 x 4, the
full width, and partial.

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

![Two all-reduces per transformer block](../assets/diagrams/tp-block.png)

Putting the pieces together, in the order the data meets them:

| Step | What it does | Split? | Communication |
|---|---|---|---|
| Layer norm 1 | normalises the full hidden vector | no, computed in full on both GPUs | none |
| `W_q`, `W_k`, `W_v` | queries, keys and values | by columns, one head per GPU | none |
| Attention | scores, softmax, mixing the values | each GPU does its own head | none |
| `W_o` | the output projection | by rows | none yet, the result is partial |
| **All-reduce** | sums the partial outputs | | **communication point 1** |
| Add | the residual connection | no, computed in full on both GPUs | none |
| Layer norm 2 | normalises the full hidden vector | no | none |
| `W1` | the up projection | by columns, half the hidden dimensions per GPU | none |
| ReLU | the activation | each GPU does its own half | none |
| `W2` | the down projection | by rows | none yet, the result is partial |
| **All-reduce** | sums the partial outputs | | **communication point 2** |
| Add | the residual connection | no | none |

Per transformer block that is two all-reduces, each carrying `batch x tokens x d_model`
values: one after attention and one after the FFN.

The layer norms and the residual additions need the full hidden vector, so they are not
split. They can run on every GPU because each all-reduce has just handed every GPU the
full vector.

### The block, run end to end

With the layer norms in place (gain 1, bias 0, as they are initialised), token 0 goes
through layer norm 1 like this:

```text
mean   = (0.5 + (-0.3) + 0.8 + 0.1) / 4 = 0.275
spread = sqrt(the mean of the squared distances from 0.275) = 0.415
LN1(x)[0] = (x[0] - 0.275) / 0.415 = [ 0.543, -1.387,  1.266, -0.422]
```

Then attention on two GPUs, all-reduce 1 and the residual add:

```text
x + attention(LN1(x)) =
    [ 0.517, -0.321,  0.820,  0.093]
    [ 0.235,  0.662, -0.065,  0.407]
    [-0.573,  0.284,  0.524, -0.183]
```

Then layer norm 2, the FFN on two GPUs, all-reduce 2 and the second residual add. The
block's output, on both GPUs:

```text
    [ 0.530, -0.221,  0.951,  0.163]
    [ 0.412,  0.618,  0.133,  0.455]
    [-0.523,  0.401,  0.715,  0.029]
```

The same block computed on one GPU with nothing split gives the same three rows. Two
all-reduces were the only communication.

## Memory: tensor parallelism against none

![Each GPU holds 124 of the block's 228 parameters](../assets/diagrams/tp-walk-params.png)

Tensor by tensor, counted from the tensors above:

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

The block has 228 parameters and each GPU holds 124, a 45.6% reduction. It
is not 50%, because `b2` and the layer norms work on the full hidden vector and every
GPU keeps them whole.

### Activations during the forward pass

| activation | shape, whole block | values | shape, one GPU | values on one GPU |
|---|---|---|---|---|
| hidden vector between the two feed-forward layers | 3 x 16 | 48 | 3 x 8 | 24 |
| queries, keys and values together | 3 x (3 x 4) | 36 | 3 x (3 x 2) | 18 |
| block input, residual stream, layer norm output | 3 x 4 | 12 | 3 x 4 | 12 |

The activations inside the split regions halve. The ones that carry the full hidden
vector between regions do not. That is the second reason the memory a GPU needs does not
fall all the way to 1/N.

### The same counts on a real model

The companion notebook trains a 1.04B-parameter model at every degree
this machine allows. These are its numbers.

| degree | share of the weights on one GPU | peak GB per GPU | ms per step | share of the step inside all-reduce | final loss |
|---|---|---|---|---|---|
| TP=1 | 100% | 19.4 | 103 | 0% | 4.456 |
| TP=2 | 52% | 10.0 | 78 | 21% | 4.456 |
| TP=4 | 27% | 5.3 | 71 | 25% | 4.456 |
| TP=8 | 15% | 3.0 | 77 | 38% | 4.456 |

The share of the weights does not reach 1/8 at TP=8, for the reason the tiny block shows:
some tensors are kept whole. The loss is the same at every degree, because the split
changes where the arithmetic happens and not what it is. The step gets 1.3x
shorter on 8 GPUs, not 8x, and the last column says where the rest went. Most of
what is gained comes from the optimizer update, which shrinks with the weights each GPU
holds. The forward and backward passes trade smaller matmuls for all-reduces.

### What stays whole, and sequence parallelism

![Sequence parallelism splits the tokens between split layers](../assets/diagrams/tp-sequence.png)

Between split regions every GPU still holds the full hidden vector for every token,
because layer norm and the residual addition work across the whole width. Sequence
parallelism removes that copy. The row-split layer ends with a reduce-scatter along the
token dimension, so each GPU receives the summed output for 1/N of the tokens. Layer
norm works one token at a time and runs on that share. An all-gather brings the tokens
back together just before the next column-split layer. A reduce-scatter and an
all-gather move the same volume as the all-reduce they replace.

## Communication cost

![Every block puts one full activation on the network twice](../assets/diagrams/tp-walk-comm.png)

An all-reduce carries one activation: `batch x tokens x d_model` values. For this block
that is 3 x 4 = 12 values, or 24 bytes in bf16.
The same formula with a batch of 8, 2048 tokens, a hidden size
of 4096 and bf16:

|  | this block | the larger shape |
|---|---|---|
| one all-reduce carries | 12 values, 24 bytes | 67,108,864 values, 128 MiB (134 MB) |
| one block, two all-reduces | 48 bytes | 256 MiB |
| a forward pass through 32 blocks |  | 8 GiB |
| a training step, forward and backward |  | 16 GiB |

The payload does not depend on the TP degree. What each GPU has to send does. A ring
all-reduce over N GPUs has each GPU send `2 (N - 1) / N` times the payload: once around
the ring to build the sum and once more to hand it out.

| GPUs in the group | one GPU sends | this block | the larger shape |
|---|---|---|---|
| 2 | 1.00 x the payload | 24 bytes | 128 MiB |
| 4 | 1.50 x the payload | 36 bytes | 192 MiB |
| 8 | 1.75 x the payload | 42 bytes | 224 MiB |

So with two GPUs each one sends the payload once, and the figure approaches twice the
payload as the group grows.

Training pays this twice. The backward pass meets the same two points in every block:
the gradient that flows back into a column-split layer's input is a sum over the GPUs,
and it takes an all-reduce to form it.

None of this traffic can be hidden behind computation.

![A tensor-parallel all-reduce cannot hide](../assets/diagrams/tp-critical-path.png)

The operation after each all-reduce needs its result, so the GPUs wait. This is why
tensor parallelism is normally kept to the GPUs inside one node, which are joined by
that node's fastest links, and is not stretched across nodes over the slower network
between them.

## Scaling to real models

### A 7B model with TP=8, inside a single 8-GPU node

Assumed shapes: 7B parameters, hidden size 4096, 32
heads of dimension 128, a feed-forward width of 11008, a batch of
8 and 2048 tokens. The right column divides by 8 everything that
tensor parallelism splits.

|  | no tensor parallelism | TP=8, one GPU |
|---|---|---|
| parameters | 7B | 0.875B |
| weights in bf16 | 14 GB | 1.75 GB |
| feed-forward hidden activation, one layer | 8 x 2048 x 11008 = 180M values | 8 x 2048 x 1376 = 22.5M values |
| attention heads | 32 | 4 |
| key and value cache, one layer | 2 x 8 x 2048 x 128 x 32 = 134M values | 2 x 8 x 2048 x 128 x 4 = 17M values |

The parameter and weight rows are upper bounds on the saving. They treat every parameter
as split, and the tiny block above shows that a few are not.

During generation each GPU keeps the cached keys and values for its own heads only, so
the cache is split along with the heads.

### Combining tensor parallelism with data parallelism

Take 64 GPUs training a 70B model.

![64 GPUs as 8 nodes of 8](../assets/diagrams/tp-walk-hybrid.png)

- **TP = 8** inside each node, across its 8 GPUs and their fast links.
- **DP = 8** across the 8 nodes, over the slower network between them.

Each GPU holds 1/8 of every split layer: at most 8.75B
parameters, or 17.5 GB of weights in bf16, where a whole
copy would be 140 GB. Each node works on
1/8 of the global batch, and all 8 GPUs of a node work on that same
share together.

The two kinds of traffic match the two kinds of link. The tensor-parallel all-reduces
happen in every layer and the computation waits for each one, so they stay on the fast
links inside a node. The data-parallel gradient sync happens once per step and can
overlap with the backward pass, so it can live with the slower network.

![Tensor parallel inside a group, replicas across groups](../assets/diagrams/tp-layout.png)

The same layout serves inference. There the groups do not synchronise at all: each
tensor-parallel group is an independent replica of the model answering different
requests.

## Summary: why tensor parallelism works

### The key insights

1. **Split by columns the layers that expand or project**: `W1` in the FFN, and `W_q`,
   `W_k`, `W_v` in attention. This splits the output dimension. It needs no
   communication. Each GPU computes an independent piece of the hidden state.
2. **Split by rows the layers that bring it back**: `W2` in the FFN and `W_o` in
   attention. This splits the input dimension. The outputs are partial sums, and an
   all-reduce adds them. In the forward pass this is the only communication.
3. **Multi-head attention fits naturally.** Heads are already independent. With H heads
   and N GPUs, GPU i takes heads `i x H / N` up to `(i + 1) x H / N`, and the load is
   balanced as long as N divides H.

### When to use what

```mermaid
flowchart TD
    fits{"Does the model fit on one GPU?"}
    fits -- yes --> none["No tensor parallelism. Add data-parallel replicas if you want more throughput"]
    fits -- no --> kind{"Training or inference?"}
    kind -- training --> train["Tensor parallelism inside each node, data parallelism across nodes, ZeRO for the optimizer state"]
    kind -- inference --> serve["Tensor parallelism alone, sized so the weights and the cache fit"]
```

**The TP degree** is at most the number of GPUs in a node, typically 8, and it has to
divide the number of attention heads. It uses the node's fast links, it reduces the
memory each GPU needs, and it adds two all-reduces to every block that the computation
has to wait for.

**The DP degree** is the number of tensor-parallel groups. It uses the slower network
between nodes, it adds throughput because more data is processed at once, and it
synchronises gradients only at the step boundary.

The inference notebook measures that choice on eight GPUs with a 72B-shaped model:

| 8 GPUs as | ms to first token | tokens per second, all replicas |
|---|---|---|
| 1 x TP=8 | 164 | 7,794 |
| 2 x TP=4 | 230 | 10,266 |
| 4 x TP=2 | 376 | 12,005 |

One large group answers a single request soonest. Several small groups get through the
most tokens. Which one is right depends on whether a user is waiting or a queue is.

### The tradeoffs

|  | Data parallelism | Tensor parallelism | ZeRO-3 |
|---|---|---|---|
| Memory it saves | none: every GPU holds the whole model | weights, gradients, optimizer state and activations, by about 1/N | weights, gradients and optimizer state by 1/N, activations not at all |
| When it communicates | gradients, once per step | two all-reduces in every block, forward and again backward | an all-gather of each layer's weights, forward and again backward |
| What the network must be good at | moving a lot, tolerant of delay | low delay: the next operation waits for the result | moving a lot, tolerant of delay |
| Where it is used | across nodes | inside one node, on its fastest links | across nodes |
| How far it scales | many nodes | the GPUs of one node | many nodes |

### How the largest training runs combine them

Large runs stack the strategies, each on the link that suits it. As an illustration of
the arithmetic, not a description of any particular system:

| Strategy | Degree | Where it sits |
|---|---|---|
| Tensor parallelism | 8 | inside each node |
| Pipeline parallelism, which gives consecutive groups of layers to different nodes | 8 | across the nodes of one model copy |
| Data parallelism | 64 | across model copies |
| ZeRO-1, which shards the optimizer state | | inside each data-parallel group |

One copy of the model then spans 8 x 8 = 64
GPUs, and 64 copies make 8 x 8 x 64 =
4,096 GPUs.
