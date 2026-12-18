# ZeRO walkthrough in numbers

Data parallelism keeps a full copy of the model state on every GPU, and those copies
fill GPU memory. The Zero Redundancy Optimizer (ZeRO) removes them in three stages:
ZeRO-1, ZeRO-2 and ZeRO-3. This page follows one tiny transformer on two GPUs through
one training step under each stage. On this model the state on one GPU falls from
4,160 bytes to 2,600, then 2,340, then 2,080. Only ZeRO-3 sends more data than before,
1.5x as much.

Every matrix fits on the page, and every number is computed from the weights printed
here. The page has a shared setup and then three parts. Each part opens with what it
needs from the one before, so any part can be read alone.
[`01_zero_from_scratch.ipynb`](01_zero_from_scratch.ipynb) runs the same three stages on
real GPUs.

## The tiny transformer

The model is small enough to write out in full. The table gives its sizes.

| | |
|---|---|
| Hidden dimension `d` | 4 |
| Attention heads | 2, so each head has dimension 4 / 2 = 2 |
| FFN inner dimension | 16, a 4x expansion |
| Vocabulary size | 8 |
| Sequence length `T` | 3 tokens |
| GPUs | 2, called GPU 0 and GPU 1 |

A token passes through seven stops. They are LayerNorm 1, attention, a residual
connection, LayerNorm 2, the feed-forward network (FFN), a second residual connection,
and the output head. The listings shorten the two LayerNorms to LN1 and LN2. The output
head produces logits, one score per vocabulary entry, and a softmax turns the logits
into probabilities.

## Every weight and its shape

This section lists every tensor of the model and where it sits in memory. A weight is
one number the model learns, also called a parameter, and this page says weight
throughout. A weight matrix is written as (inputs, outputs), so a layer computes
`x @ W`. The table gives each tensor's shape and size.

| layer | what | name | shape | elements | flat indices |
|---|---|---|---|---|---|
| LayerNorm 1 | scale | `γ1` | (4,) | 4 | 0 to 3 |
| LayerNorm 1 | shift | `β1` | (4,) | 4 | 4 to 7 |
| Attention | query weights | `W_q` | (4, 4) | 16 | 8 to 23 |
| Attention | key weights | `W_k` | (4, 4) | 16 | 24 to 39 |
| Attention | value weights | `W_v` | (4, 4) | 16 | 40 to 55 |
| Attention | output projection | `W_o` | (4, 4) | 16 | 56 to 71 |
| LayerNorm 2 | scale | `γ2` | (4,) | 4 | 72 to 75 |
| LayerNorm 2 | shift | `β2` | (4,) | 4 | 76 to 79 |
| FFN | up-projection | `W1` | (4, 16) | 64 | 80 to 143 |
| FFN | bias 1 | `b1` | (16,) | 16 | 144 to 159 |
| FFN | down-projection | `W2` | (16, 4) | 64 | 160 to 223 |
| FFN | bias 2 | `b2` | (4,) | 4 | 224 to 227 |
| Output head | projection to the vocabulary | `W_vocab` | (4, 8) | 32 | 228 to 259 |

The model has 260 weights in all. The last column is where each tensor lands when all of
them are laid end to end in one flat vector. That flat vector is what ZeRO cuts.

## The starting weights

These are the weights the model starts with, tensor by tensor. All three parts start
from the same values.

`W_q`, the query weights, shape (4, 4):

```text
    [  0.12,   0.34,  -0.21,   0.05]
    [ -0.15,   0.22,   0.11,  -0.08]
    [  0.30,  -0.10,   0.18,   0.27]
    [ -0.05,   0.14,  -0.33,   0.09]
```

`W_k`, the key weights, shape (4, 4):

```text
    [  0.20,  -0.11,   0.07,   0.15]
    [  0.03,   0.28,  -0.14,   0.10]
    [ -0.22,   0.06,   0.31,  -0.05]
    [  0.17,  -0.09,   0.02,   0.24]
```

`W_v`, the value weights, shape (4, 4):

```text
    [  0.08,   0.19,  -0.12,   0.25]
    [ -0.07,   0.33,   0.04,  -0.16]
    [  0.21,  -0.03,   0.15,   0.11]
    [ -0.14,   0.08,   0.26,  -0.02]
```

`W_o`, the output projection of attention, shape (4, 4):

```text
    [  0.13,  -0.08,   0.22,   0.05]
    [ -0.11,   0.17,   0.04,  -0.14]
    [  0.19,  -0.03,   0.15,   0.10]
    [ -0.06,   0.21,  -0.09,   0.12]
```

`W1`, the FFN up-projection, shape (4, 16). Each of the four rows is printed as two lines
of eight columns:

```text
    [  0.10,   0.05,  -0.22,   0.13,   0.08,  -0.11,   0.19,   0.03]
    [  0.15,  -0.07,   0.21,   0.04,  -0.18,   0.12,   0.06,  -0.09]

    [ -0.08,   0.17,   0.03,  -0.11,   0.14,   0.09,  -0.05,   0.20]
    [  0.11,  -0.14,   0.08,   0.16,  -0.03,   0.22,  -0.10,   0.07]

    [  0.25,  -0.06,   0.14,   0.09,  -0.12,   0.18,   0.02,  -0.15]
    [  0.19,   0.05,  -0.08,   0.13,   0.21,  -0.04,   0.10,   0.17]

    [ -0.03,   0.21,  -0.07,   0.18,   0.11,  -0.09,   0.16,   0.04]
    [  0.06,   0.23,  -0.12,   0.09,   0.14,  -0.06,   0.20,  -0.11]
```

`b1`, the first FFN bias, shape (16,):

```text
    [  0.01,   0.02,  -0.01,   0.03,   0.00,  -0.02,   0.01,   0.00]
    [  0.02,  -0.01,   0.01,   0.00,   0.03,   0.01,  -0.02,   0.02]
```

`W2`, the FFN down-projection, shape (16, 4):

```text
    [  0.11,  -0.05,   0.18,   0.03]
    [ -0.06,   0.13,   0.02,  -0.17]
    [  0.15,  -0.02,   0.09,   0.21]
    [ -0.10,   0.07,  -0.13,   0.05]
    [  0.19,  -0.06,   0.14,   0.01]
    [  0.08,   0.12,  -0.04,   0.16]
    [ -0.07,   0.20,   0.11,  -0.09]
    [  0.14,  -0.03,   0.17,   0.06]
    [  0.09,   0.15,  -0.08,   0.12]
    [ -0.11,   0.04,   0.19,  -0.02]
    [  0.16,  -0.09,   0.03,   0.20]
    [  0.02,   0.18,  -0.06,   0.11]
    [ -0.14,   0.07,   0.13,   0.04]
    [  0.10,  -0.12,   0.08,   0.17]
    [  0.05,   0.21,  -0.10,   0.09]
    [ -0.08,   0.06,   0.15,  -0.04]
```

`b2`, the second FFN bias, shape (4,):

```text
    [  0.01,  -0.02,   0.03,   0.00]
```

`W_vocab`, the output head, shape (4, 8):

```text
    [  0.11,  -0.05,   0.18,   0.03,  -0.14,   0.22,  -0.09,   0.07]
    [ -0.06,   0.13,   0.02,  -0.17,   0.08,   0.04,   0.20,  -0.11]
    [  0.15,  -0.02,   0.09,   0.21,  -0.08,   0.12,  -0.03,   0.16]
    [ -0.10,   0.07,  -0.13,   0.05,   0.19,  -0.06,   0.14,   0.01]
```

The LayerNorm scales `γ` start at ones and the shifts `β` start at zeros:

```text
    γ1 = [  1.0,   1.0,   1.0,   1.0]     β1 = [  0.0,   0.0,   0.0,   0.0]
    γ2 = [  1.0,   1.0,   1.0,   1.0]     β2 = [  0.0,   0.0,   0.0,   0.0]
```

## Part 1: ZeRO-1

ZeRO-1 shards the optimizer state and changes nothing else. To **shard** is to cut into
equal pieces, one per GPU, and each piece is also called a shard. Part 1 counts the
memory this saves, cuts the model in two, and follows one training step. On this model
each GPU holds 2,600 bytes instead of 4,160, and the step sends as many bytes as before.

### Why ZeRO-1 matters

Mixed-precision training with the Adam optimizer stores five numbers for each of the 260
weights. Mixed precision means the model computes in bf16, a 16-bit floating-point
format of 2 bytes, while the optimizer works in fp32, the 32-bit format of 4 bytes. The
**gradient** of a weight says how the loss changes when that weight changes. The
**optimizer state** is what Adam keeps for each weight between steps. The table lists the
five numbers and the bytes each one costs.

| What | Precision | Bytes per weight |
|---|---|---|
| The weight, used by the forward and backward passes | bf16 | 2 |
| Its gradient, produced by the backward pass | bf16 | 2 |
| Optimizer state: the master weight, a full-precision copy | fp32 | 4 |
| Optimizer state: momentum `m` | fp32 | 4 |
| Optimizer state: variance `v` | fp32 | 4 |
| Total per weight | | 16 |

**Without ZeRO:** Plain data parallelism gives each GPU all five numbers for every
weight:

```text
per GPU   = 260 weights x 16 bytes = 4,160 bytes
GPU 0     : 4,160 bytes   full weights, full gradients, full optimizer state
GPU 1     : 4,160 bytes   the same again
cluster   : 8,320 bytes
```

Everything on GPU 1 is a copy of what is on GPU 0. The redundancy is 100%. It is as if
two clerks each kept a complete copy of the same ledger.

**With ZeRO-1:** Only the optimizer state is cut in two:

```text
weights, full, bf16         260 x 2   =   520 bytes
gradients, full, bf16       260 x 2   =   520 bytes
optimizer, half, fp32       130 x 12  = 1,560 bytes     this is the saving
per GPU                              = 2,600 bytes     was 4,160
```

That is 37.5% less memory per GPU. Figure 1 draws the same count for every
stage on this page.

![What one GPU holds at each stage](../assets/diagrams/zero-walk-holdings.svg)

<sub><b>Figure 1.</b> Bytes held by one GPU of the tiny model at each stage. Each bar is one stage, split into weights, gradients and optimizer state, with the total at its right end. Halving the optimizer state, the longest segment, takes a GPU from 4,160 bytes without ZeRO to 2,600 with ZeRO-1.</sub>

The optimizer state dominates a real model in the same way. Take a model of 7B weights:

- Without ZeRO, 7B x 16 bytes is 112 GB per GPU.
- With ZeRO-1 on 8 GPUs, weights and gradients take 7B x 4 bytes and the optimizer
  shard takes 7B x 12 / 8, which is 28 + 10.5 = 38.5 GB per GPU.

### Who owns what

ZeRO lays all 260 weights end to end in one flat vector and cuts it in half. GPU 0 owns
indices 0 to 129 and GPU 1 owns indices 130 to 259. The cut does not respect tensor
boundaries. As Figure 2 shows, it lands inside `W1`.

![One flat vector, cut in the middle](../assets/diagrams/zero-walk-vector.svg)

<sub><b>Figure 2.</b> The 260 weights of the tiny model as one flat vector, each tensor a block in index order. The cut at index 130 gives GPU 0 the left half and GPU 1 the right half, and it falls inside `W1`. Under ZeRO-1 a GPU keeps optimizer state only for the half it owns.</sub>

**GPU 0:** It keeps the optimizer state of `γ1`, `β1`, `W_q`, `W_k`, `W_v`, `W_o`, `γ2`, `β2`, and of the first 50 values of
`W1`, which are its first 3 rows and 2 values of the next. That is 80 + 50 = 130 weights.
GPU 0 stores:

```text
m0[130]   momentum, fp32          520 bytes
v0[130]   variance, fp32          520 bytes
p0[130]   master weights, fp32    520 bytes
                                 1,560 bytes of optimizer state
```

**GPU 1:** It keeps the optimizer state of the remaining 14 values of `W1`, and of
`b1`, `W2`, `b2`, `W_vocab`. That is also 130 weights, and GPU 1 stores the matching `m1[130]`, `v1[130]` and
`p1[130]`.

**Both GPUs:** Each still stores the full weights `θ[260]` in bf16, because the forward and
backward passes need all of them. Each also stores the full gradient `g[260]` in bf16,
which the backward pass produces before anything is communicated.

### One ZeRO-1 step

A ZeRO-1 step has four moves: a local forward and backward pass, a reduce-scatter of
the gradients, a local optimizer step, and an all-gather of the new weights.
Figure 3 shows what each GPU holds after each move. The sections below take
the moves one at a time, with the numbers.

![One ZeRO-1 step on two GPUs](../assets/diagrams/zero-walk-step.svg)

<sub><b>Figure 3.</b> One ZeRO-1 step on two GPUs. Each bar is the flat vector, left half owned by GPU 0 and right half by GPU 1, shown after the backward pass, the reduce-scatter, the Adam step and the all-gather. Amber arrows cross the network and the dark arrow is local arithmetic. After Adam each GPU holds one new half and one old half, and the all-gather makes both halves new.</sub>

**The input:** GPU 0 gets batch A and GPU 1 gets batch B. Each batch is three token
embeddings of dimension 4, shape (3, 4), with the three tokens that should come next as
targets. The two batches differ. The weights are the same on both GPUs.

```text
batch A, on GPU 0                           targets [3, 1, 6]
    [  0.5,  -0.3,   0.8,   0.1]
    [  0.2,   0.7,  -0.1,   0.4]
    [ -0.6,   0.3,   0.5,  -0.2]

batch B, on GPU 1                           targets [5, 0, 2]
    [ -0.4,   0.6,   0.1,   0.9]
    [  0.7,  -0.2,   0.3,  -0.5]
    [  0.1,   0.8,  -0.7,   0.2]
```

### Forward and backward

Each GPU runs the whole model on its own batch, with no communication. This section
traces GPU 0 through the forward pass, layer by layer, and ends with the gradients both
GPUs compute.

**LayerNorm 1:** It rescales each token to mean 0 and spread 1 with
`x1 = γ1 * (x0 - μ) / σ + β1`, where `μ` is the mean of the token's four values and `σ`
their standard deviation. For token 0:

```text
μ      = (0.5 + -0.3 + 0.8 + 0.1) / 4 = 0.275
var    = mean of (x - μ)^2  = 0.1719
σ      = sqrt(var + 1e-5)   = 0.4146

x1[0]  = 1.0 x (x0[0] - 0.275) / 0.4146 + 0.0
       = [  0.543,  -1.387,   1.266,  -0.422]
```

**Attention, 2 heads of dimension 2:** The layer computes the queries `Q`, the keys `K`
and the values `V` for all three tokens:

```text
Q = x1 @ W_q      (3, 4) x (4, 4) = (3, 4)
K = x1 @ W_k      (3, 4) x (4, 4) = (3, 4)
V = x1 @ W_v      (3, 4) x (4, 4) = (3, 4)
```

The first two elements of `Q` for token 0 are written out below. Each is `x1[0]` times
one column of `W_q`:

```text
Q[0][0] = (0.543 x 0.12) + (-1.387 x -0.15) + (1.266 x 0.30) + (-0.422 x -0.05)
        = 0.674
Q[0][1] = (0.543 x 0.34) + (-1.387 x 0.22) + (1.266 x -0.10) + (-0.422 x 0.14)
        = -0.306

Q[0]    = [  0.674,  -0.306,   0.101,   0.442]
```

The result is split into two heads. The first two dimensions are head 0 and the last
two are head 1:

```text
head 0:  Q0 = Q[:, 0:2]   K0 = K[:, 0:2]   V0 = V[:, 0:2]
head 1:  Q1 = Q[:, 2:4]   K1 = K[:, 2:4]   V1 = V[:, 2:4]
```

The attention weights of head 0 are `A0 = softmax(Q0 @ K0.T / sqrt(2))`, a (3, 3) matrix.
Its first raw score is `Q0[0] . K0[0] / 1.414 = -0.0887 / 1.414 = -0.0627`. After the
softmax each row sums to 1:

```text
A0 =
    [  0.346,   0.403,   0.251]
    [  0.302,   0.266,   0.431]
    [  0.389,   0.324,   0.287]
```

No row is far from uniform, because small weights produce small scores. The attention
output is `x_attn = concat(A0 @ V0, A1 @ V1) @ W_o`, shape (3, 4).

**Residual, LayerNorm 2, FFN, residual:** The rest of the block keeps the shape (3, 4):

```text
x_res1  = x0 + x_attn                                 (3, 4)
x2      = LN2(x_res1)                                 (3, 4)
x_ffn   = ReLU(x2 @ W1 + b1) @ W2 + b2                (3, 4)
          inside: (3, 4) x (4, 16) = (3, 16), then (3, 16) x (16, 4) = (3, 4)
x_final = x_res1 + x_ffn                              (3, 4)
```

**Output and loss:** The output head scores the 8 vocabulary entries, and the loss
compares those scores with the targets:

```text
logits = x_final @ W_vocab       (3, 4) x (4, 8) = (3, 8)
z      = softmax(logits)         (3, 8), probabilities over the vocabulary
loss   = cross-entropy(z, targets), a scalar

loss on GPU 0, batch A = 1.9905
loss on GPU 1, batch B = 2.0825
```

Both are close to `ln 8 = 2.0794`, the loss of a model that spreads its guess evenly over
8 tokens. An untrained model starts there.

**Backward:** Backpropagation computes the derivative of the loss with respect to every
weight. Afterwards GPU 0 holds one gradient per tensor, each the shape of its tensor, in
bf16:

```text
g_q   = dLoss_A / dW_q       (4, 4)    16 values
g_k   = dLoss_A / dW_k       (4, 4)    16 values
g_v   = dLoss_A / dW_v       (4, 4)    16 values
g_o   = dLoss_A / dW_o       (4, 4)    16 values
g_W1  = dLoss_A / dW1        (4, 16)   64 values
g_W2  = dLoss_A / dW2        (16, 4)   64 values
and one for every other tensor, 260 values in all
```

The two batches differ, so the two GPUs compute different gradients. For `W_q`:

```text
GPU 0, from batch A            g_q(A) =
    [  0.004187,   0.003400,   0.006128,  -0.001147]
    [ -0.005598,  -0.004304,  -0.007374,   0.001470]
    [  0.001661,   0.000996,   0.001166,  -0.000355]
    [ -0.000250,  -0.000092,   0.000080,   0.000033]

GPU 1, from batch B            g_q(B) =
    [ -0.000201,  -0.000264,   0.000144,  -0.000014]
    [  0.000330,   0.000497,   0.001848,  -0.001013]
    [ -0.000318,  -0.000488,  -0.002023,   0.001098]
    [  0.000190,   0.000255,   0.000031,  -0.000071]
```

Each GPU now holds 260 gradient values.

### Reduce-scatter the gradients

The step needs the average of the two gradients. An **all-reduce** would give every GPU
the whole average. ZeRO-1 uses a **reduce-scatter**, which gives each GPU the average of
only the shard it owns:

```text
GPU 0 receives  avg_g[0:130]    = (g(A)[0:130]    + g(B)[0:130])    / 2
GPU 1 receives  avg_g[130:260]  = (g(A)[130:260]  + g(B)[130:260])  / 2
```

`W_q` sits at indices 8 to 23, inside GPU 0's shard, so GPU 0 ends up with:

```text
avg_g_q = (g_q(A) + g_q(B)) / 2 =
    [  0.001993,   0.001568,   0.003136,  -0.000581]
    [ -0.002634,  -0.001903,  -0.002763,   0.000228]
    [  0.000671,   0.000254,  -0.000428,   0.000372]
    [ -0.000030,   0.000081,   0.000055,  -0.000019]
```

GPU 1 does not have `avg_g_q`. It holds averaged gradients for indices 130 to 259 only.
In the same way GPU 1 holds the averaged gradient of `W_vocab`, and GPU 0 does not.

### The optimizer step

Each GPU runs Adam on its own 130 weights, with the optimizer state it stores. This is the
first step, so `m` and `v` start at zero. Take GPU 0 and the weight `W_q[0,0]`:

```text
lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-08

master weight (fp32)   p = 0.12
averaged gradient      g = 0.001993

momentum       m = 0.9 x 0 + 0.1 x g      = 0.0001993
variance       v = 0.999 x 0 + 0.001 x g^2  = 3.971e-09

corrected      m / (1 - 0.9)   = 0.001993
corrected      v / (1 - 0.999) = 3.971e-06

update         lr x m / (sqrt(v) + eps)
               = 0.001 x 0.001993 / 0.001993
               = 0.001000

new weight     p = 0.12 - (0.001000) = 0.119000
cast to bf16   W_q[0,0] = 0.119141
```

On the first step the corrected momentum is `g` and the corrected variance is `g^2`, so
the update is the learning rate times the sign of the gradient. The size of the gradient
cancels out. This gradient is positive, so the weight moves down by 0.001.
All 260 weights have a nonzero gradient here, so every one of them moves by 0.001, up or down.

The last line of the listing shows why the optimizer keeps its own fp32 master weights.
bf16 keeps 8 significant bits, so its values near 0.12 are 0.000488 apart, and the weight
the forward pass uses is 0.1191, not 0.119. An update smaller than that spacing would
vanish if it were added to the bf16 weight directly. The optimizer therefore steps the
fp32 master weight and casts the result to bf16.

GPU 0 repeats this for all 130 weights of its shard, and GPU 1 does the same for its 130.
The table shows what each GPU holds afterwards.

| | Its own shard | The other shard | Optimizer state |
|---|---|---|---|
| GPU 0 | `θ[0:130]` updated | `θ[130:260]` still the old values | `m0`, `v0`, `p0` updated |
| GPU 1 | `θ[130:260]` updated | `θ[0:130]` still the old values | `m1`, `v1`, `p1` updated |

The model is now inconsistent: each GPU has half new weights and half old ones.

### All-gather the new weights

An **all-gather** gives every GPU the pieces held by all the others. Each GPU sends its
updated shard to the other one:

```text
GPU 0 sends   new θ[0:130]     to GPU 1
GPU 1 sends   new θ[130:260]   to GPU 0

afterwards both hold [ new θ[0:130] | new θ[130:260] ], the full updated model
```

`W_q` is identical on both GPUs again:

```text
W_q, updated, on both GPUs =
    [  0.119,   0.339,  -0.211,   0.051]
    [ -0.149,   0.221,   0.111,  -0.081]
    [  0.299,  -0.101,   0.181,   0.269]
    [ -0.049,   0.139,  -0.331,   0.091]
```

Compare it with the starting `W_q`. Every entry moved by 0.001, in the direction opposite to
the sign of its averaged gradient.

### What ZeRO-1 leaves in memory

At the end of the step each GPU holds the full weights, the full local gradient until it
is freed, and the optimizer state of its own shard. The two tables list the bytes, one
GPU each.

| GPU 0 holds | precision | bytes |
|---|---|---|
| `θ[260]`, the full model | bf16 | 520 |
| `g[260]`, the full local gradient, free after the step | bf16 | 520 |
| `m[0:130]`, momentum | fp32 | 520 |
| `v[0:130]`, variance | fp32 | 520 |
| `p[0:130]`, master weights | fp32 | 520 |
| total |  | 2,600 |

| GPU 1 holds | precision | bytes |
|---|---|---|
| `θ[260]`, the full model | bf16 | 520 |
| `g[260]`, the full local gradient, free after the step | bf16 | 520 |
| `m[130:260]`, momentum | fp32 | 520 |
| `v[130:260]`, variance | fp32 | 520 |
| `p[130:260]`, master weights | fp32 | 520 |
| total |  | 2,600 |

Data parallelism without ZeRO holds 4,160 bytes per GPU. Figure 4 puts the same
step on a timeline for one GPU.

![ZeRO-1 shards the optimizer state](../assets/diagrams/zero-1.svg)

<sub><b>Figure 4.</b> One GPU through one ZeRO-1 step. Columns are moments of the step and rows are weights, gradients and optimizer state. A full-width bar is a full copy and a short bar is a shard. Weights and gradients stay full and only the optimizer state is a shard, with a reduce-scatter before the optimizer step and an all-gather after it.</sub>

### ZeRO-1 communication cost

ZeRO-1 sends as many bytes as data parallelism without ZeRO. Count one pass over all 260
weights as 260 x 2 = 520 bytes on the wire. The table counts the passes of each
operation.

| | What moves | Bytes |
|---|---|---|
| All-reduce, no ZeRO | 260 gradient values out and 260 averaged values back | 2 x 260 x 2 = 1,040 |
| ZeRO-1, reduce-scatter | each GPU sends 130 values and receives 130 | 260 x 2 = 520 |
| ZeRO-1, all-gather | each GPU sends 130 values and receives 130 | 260 x 2 = 520 |
| ZeRO-1, total | | 1,040 |

The two totals are identical because an all-reduce is already built as a reduce-scatter
followed by an all-gather. ZeRO-1 puts the local optimizer step between those two
halves. It saves memory and sends nothing extra.

### ZeRO-1 on a 7B model

The same accounting applies to a model of 7B weights on 8 GPUs. The table gives GB
per GPU for each kind of state.

| stage | weights (bf16) | gradients (bf16) | momentum (fp32) | variance (fp32) | master weights (fp32) | total GB per GPU | saved |
|---|---|---|---|---|---|---|---|
| No ZeRO | 14 | 14 | 28 | 28 | 28 | 112 |  |
| ZeRO-1 | 14 | 14 | 3.5 | 3.5 | 3.5 | 38.5 | 65.6% |

ZeRO-1 removes most of the memory per GPU, because most of it is optimizer state, and it
adds no communication. That makes it the cheapest stage to turn on. It is not on by
default in DeepSpeed, a library that implements ZeRO: the default there is stage 0,
which shards nothing. ZeRO-1 also has a floor. The weights and gradients stay full on
every GPU, so 4 bytes per weight remain however many GPUs are added.

### ZeRO-1 in short

ZeRO-1 changes where the optimizer state is stored and when the optimizer runs. The
table compares it with data parallelism without ZeRO.

| | Each GPU stores | Bytes per weight per GPU |
|---|---|---|
| No ZeRO | full weights, full gradients, full optimizer state | 16 |
| ZeRO-1 | full weights, full gradients, 1/N of the optimizer state | 4 + 12 / N |

The step, in order:

1. After the backward pass, a reduce-scatter gives each GPU the averaged gradient of its
   own shard only.
2. Each GPU runs Adam on its own shard, which is local and cheap.
3. An all-gather shares the updated shards of the weights.
4. The communication equals one all-reduce, split in two around the optimizer step.
5. The saving is (N - 1) / N of the optimizer state.

## Part 2: ZeRO-2

ZeRO-2 shards the gradients as well as the optimizer state. It does so by moving the
reduce-scatter inside the backward pass. On this model that takes one GPU from 2,600 bytes
to 2,340, and the step sends the same number of bytes.

**What Part 1 established:** The model has 260 weights, flattened into one vector that is
cut at index 130, and each of the 2 GPUs owns one half, its shard. Every weight costs 16
bytes: 2 for the bf16 weight, 2 for its gradient, 12 for the three fp32 tensors of the
Adam optimizer. ZeRO-1 gives each GPU the optimizer state of only its own shard and pays
nothing extra in communication. ZeRO-2 starts from the same model, the same weights and
the same two batches.

### ZeRO-2 memory

No GPU needs the full gradient vector. A GPU updates only its own shard, so it needs
only the averaged gradient of that shard. ZeRO-2 therefore shards the gradients too. The
table gives bytes per GPU for 260 weights on 2 GPUs.

| stage | weights (bf16) | gradients (bf16) | optimizer (fp32) | total per GPU | saved |
|---|---|---|---|---|---|
| No ZeRO | 520 | 520 | 3120 | 4,160 |  |
| ZeRO-1 | 520 | 520 | 1560 | 2,600 | 37.5% |
| ZeRO-2 | 520 | 260 | 1560 | 2,340 | 43.8% |

The extra saving over ZeRO-1 is 260 bytes, which is half the gradient storage on each GPU.

### What a GPU owns now

The cut is the same as in ZeRO-1: the flat vector is split at index 130, as
Figure 5 shows. What changes is how much a GPU keeps for its half.

![One flat vector, cut in the middle](../assets/diagrams/zero-walk-vector.svg)

<sub><b>Figure 5.</b> The flat vector of 260 weights, cut at index 130, with GPU 0 owning the left half and GPU 1 the right half. Under ZeRO-2 a GPU keeps the averaged gradient, as well as the optimizer state, only for the half it owns.</sub>

The table lists what each GPU keeps for its own shard.

| | Optimizer state, fp32, as in ZeRO-1 | Averaged gradient, bf16, new in ZeRO-2 |
|---|---|---|
| GPU 0, shard `[0:130]` | `m0[130]`, `v0[130]`, `p0[130]` | `avg_g[0:130]` |
| GPU 1, shard `[130:260]` | `m1[130]`, `v1[130]`, `p1[130]` | `avg_g[130:260]` |

Both GPUs still store the weights in full, `θ[260]` in bf16, because the forward and
backward passes need all of them. Nothing else is fully replicated.

### One ZeRO-2 step

The ZeRO-2 step differs from the ZeRO-1 step in one place: the reduce-scatter runs
inside the backward pass. The optimizer step and the all-gather are unchanged.

**The input:** The two batches are the same as in Part 1, A on GPU 0 and B on GPU 1.

```text
batch A, on GPU 0
    [  0.5,  -0.3,   0.8,   0.1]
    [  0.2,   0.7,  -0.1,   0.4]
    [ -0.6,   0.3,   0.5,  -0.2]
```

### Backward with a fused reduce-scatter

This is the difference from ZeRO-1. ZeRO-1 runs the whole backward pass, stores all 260
local gradients, and then does one reduce-scatter. ZeRO-2 fuses the reduce-scatter into
the backward pass. A gradient is reduce-scattered as soon as it is computed, and the
full local copy is discarded at once.

**Forward pass, identical to ZeRO-1:** Each GPU runs the full model on its own batch:

```text
x1      = LN1(x0)                                     (3, 4)
Q, K, V = x1 @ W_q,  x1 @ W_k,  x1 @ W_v              each (3, 4)
x_attn  = Attention(Q, K, V) @ W_o                    (3, 4)
x_res1  = x0 + x_attn                                 (3, 4)
x2      = LN2(x_res1)                                 (3, 4)
x_ffn   = ReLU(x2 @ W1 + b1) @ W2 + b2                (3, 4)
x_final = x_res1 + x_ffn                              (3, 4)
logits  = x_final @ W_vocab                           (3, 8)
z       = softmax(logits)                             (3, 8)
loss    = cross-entropy(z, targets)                   scalar
```

**Backward pass, with an immediate reduce-scatter:** Backpropagation runs through the
layers in reverse order. The lists below track how many gradient values each GPU keeps
after each tensor.

*Through `W_vocab`*, which is in GPU 1's shard:

- Both GPUs compute their local gradient, shape (4, 8), 32 values.
- It is reduce-scattered immediately. GPU 1 receives `avg_g_vocab = (g_vocab(A) + g_vocab(B)) / 2`.
- GPU 0 receives nothing for `W_vocab` and discards its local copy now.
- Gradient values kept: GPU 0 has 0, GPU 1 has 32.

*Through `W2` and `b2`*, also in GPU 1's shard:

- Both GPUs compute the local gradients, 64 and 4 values.
- GPU 1 receives both averages. GPU 0 discards both.
- Gradient values kept: GPU 0 has 0, GPU 1 has 32 + 64 + 4 = 100.

*Through `W1` and `b1`*, where the cut falls:

- `W1` has 64 values. Its first 50 are in GPU 0's shard and its last 14 are in GPU 1's.
- Both GPUs compute the local gradients, 64 values for `W1` and 16 for `b1`.
- GPU 0 receives the average of its 50 values of `W1`. GPU 1 receives the average of the
  other 14, and all 16 of `b1`. Each discards the rest.
- Gradient values kept: GPU 0 has 50, GPU 1 has 100 + 14 + 16 = 130. The shard of
  GPU 1 is now complete.

*Through `γ2`, `β2`, `W_o`, `W_v`, `W_k`, `W_q`, `β1`, `γ1`*, all in GPU 0's shard. For each
one both GPUs compute a local gradient. For `W_q`:

```text
GPU 0   g_q(A) =
    [  0.004187,   0.003400,   0.006128,  -0.001147]
    [ -0.005598,  -0.004304,  -0.007374,   0.001470]
    [  0.001661,   0.000996,   0.001166,  -0.000355]
    [ -0.000250,  -0.000092,   0.000080,   0.000033]

GPU 1   g_q(B) =
    [ -0.000201,  -0.000264,   0.000144,  -0.000014]
    [  0.000330,   0.000497,   0.001848,  -0.001013]
    [ -0.000318,  -0.000488,  -0.002023,   0.001098]
    [  0.000190,   0.000255,   0.000031,  -0.000071]

reduce-scattered at once. GPU 0 receives avg_g_q = (g_q(A) + g_q(B)) / 2 =
    [  0.001993,   0.001568,   0.003136,  -0.000581]
    [ -0.002634,  -0.001903,  -0.002763,   0.000228]
    [  0.000671,   0.000254,  -0.000428,   0.000372]
    [ -0.000030,   0.000081,   0.000055,  -0.000019]
```

GPU 1 receives nothing for `W_q` and discards `g_q(B)` immediately.

**End of the backward pass:** Each GPU holds the averaged gradient of its own shard and
nothing else:

```text
GPU 0   avg_g[0:130]     exactly 130 averaged gradient values, nothing for indices 130 to 259
GPU 1   avg_g[130:260]   exactly 130 averaged gradient values, nothing for indices 0 to 129
```

In ZeRO-1 both GPUs hold all 260 gradient values at this point, and the reduce-scatter is
still to come.

### Peak gradient memory

The gradient memory of ZeRO-2 is lower at its peak as well as at the end. The table
compares the two stages during the backward pass.

| | During backward | Peak gradient memory per GPU |
|---|---|---|
| ZeRO-1 | accumulates the full gradient, frees the part it does not own after the reduce-scatter | 260 x 2 = 520 bytes |
| ZeRO-2 | keeps only the gradients of its own shard, the rest is scattered and discarded on the way | 130 x 2 = 260 bytes at the end of backward |

The ZeRO-2 figure has one qualification. A GPU holds the full local gradient of a
tensor for the moment between computing it and scattering it. With that transient
counted, the most GPU 0 ever holds is 130 values. The most GPU 1 ever holds is 164, for the
instant it has all 64 local gradient values of `W1` on top of the 100 it has already
kept. Both are under the 260 of ZeRO-1, and in a model with many layers one tensor is a
far smaller share of the whole.

### Optimizer step and all-gather

The rest of the step is the same as in ZeRO-1, with the same numbers.

**Optimizer step:** Each GPU runs Adam on only the 130 weights of its shard. For GPU 0 and
`W_q[0,0]`, at the first step:

```text
lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-08

master weight (fp32)   p = 0.12
averaged gradient      g = 0.001993

momentum       m = 0.9 x 0 + 0.1 x g      = 0.0001993
variance       v = 0.999 x 0 + 0.001 x g^2  = 3.971e-09

corrected      m / (1 - 0.9)   = 0.001993
corrected      v / (1 - 0.999) = 3.971e-06

update         lr x m / (sqrt(v) + eps)
               = 0.001 x 0.001993 / 0.001993
               = 0.001000

new weight     p = 0.12 - (0.001000) = 0.119000
cast to bf16   W_q[0,0] = 0.119141
```

GPU 0 repeats this for all 130 of its weights and GPU 1 for its 130. Afterwards GPU 0 has
new values in `θ[0:130]` and old ones in `θ[130:260]`, and GPU 1 has the opposite.

**All-gather:** Each GPU sends its updated shard to the other, and both hold the full
updated model again.

```text
W_q, updated, on both GPUs =
    [  0.119,   0.339,  -0.211,   0.051]
    [ -0.149,   0.221,   0.111,  -0.081]
    [  0.299,  -0.101,   0.181,   0.269]
    [ -0.049,   0.139,  -0.331,   0.091]
```

### What ZeRO-2 leaves in memory

At the end of the step each GPU holds the full weights and, for its own shard, the
averaged gradient and the optimizer state. The two tables list the bytes, one GPU each.

| GPU 0 holds | precision | bytes |
|---|---|---|
| `θ[260]`, the full model | bf16 | 520 |
| `avg_g[0:130]`, free after the step | bf16 | 260 |
| `m[0:130]`, momentum | fp32 | 520 |
| `v[0:130]`, variance | fp32 | 520 |
| `p[0:130]`, master weights | fp32 | 520 |
| total |  | 2,340 |

| GPU 1 holds | precision | bytes |
|---|---|---|
| `θ[260]`, the full model | bf16 | 520 |
| `avg_g[130:260]`, free after the step | bf16 | 260 |
| `m[130:260]`, momentum | fp32 | 520 |
| `v[130:260]`, variance | fp32 | 520 |
| `p[130:260]`, master weights | fp32 | 520 |
| total |  | 2,340 |

That is 2,340 bytes per GPU, down from 2,600 in ZeRO-1 and 4,160 without ZeRO.
Figure 6 puts the step on a timeline for one GPU.

![ZeRO-2 drops the gradients it does not own](../assets/diagrams/zero-2.svg)

<sub><b>Figure 6.</b> One GPU through one ZeRO-2 step. Columns are moments of the step and rows are weights, gradients and optimizer state. A full-width bar is a full copy and a short bar is a shard. The gradient is a shard by the time the optimizer steps, and the reduce-scatter and the all-gather sit where they do in ZeRO-1.</sub>

### ZeRO-2 communication cost

ZeRO-2 sends the same bytes as ZeRO-1 and as data parallelism without ZeRO. The table
lists each transfer and its size.

| | What moves | Bytes |
|---|---|---|
| All-reduce, no ZeRO | | 1,040 |
| ZeRO-1, reduce-scatter after backward | 260 x 2 | 520 |
| ZeRO-1, all-gather after the optimizer | 260 x 2 | 520 |
| ZeRO-1, total | | 1,040 |
| ZeRO-2, reduce-scatter during backward, tensor by tensor | 260 x 2, the same total, spread out | 520 |
| ZeRO-2, all-gather after the optimizer | 260 x 2 | 520 |
| ZeRO-2, total | | 1,040 |

All three totals are equal. What differs is when the communication happens and how long
the data stays in memory. ZeRO-2 spreads the reduce-scatter through the backward pass,
and that lets it give gradient memory back at once.

### Gradients held during backward

This section puts the two stages side by side, tensor by tensor. The table gives the
gradient values a GPU holds after each tensor's gradient has been produced and, in
ZeRO-2, scattered. Figure 7 plots the same counts.

| gradient just produced | values | ZeRO-1 holds | ZeRO-2, GPU 0 keeps | ZeRO-2, GPU 1 keeps |
|---|---|---|---|---|
| `W_vocab` | 32 | 32 | 0 | 32 |
| `W2` | 64 | 96 | 0 | 96 |
| `b2` | 4 | 100 | 0 | 100 |
| `W1` | 64 | 164 | 50 | 114 |
| `b1` | 16 | 180 | 50 | 130 |
| `γ2` | 4 | 184 | 54 | 130 |
| `β2` | 4 | 188 | 58 | 130 |
| `W_o` | 16 | 204 | 74 | 130 |
| `W_v` | 16 | 220 | 90 | 130 |
| `W_k` | 16 | 236 | 106 | 130 |
| `W_q` | 16 | 252 | 122 | 130 |
| `β1` | 4 | 256 | 126 | 130 |
| `γ1` | 4 | 260 | 130 | 130 |

![Gradient values held while the backward pass runs](../assets/diagrams/zero-walk-backward.svg)

<sub><b>Figure 7.</b> Gradient values held on one GPU while the backward pass runs, last tensor first, from left to right. The ZeRO-1 line climbs to all 260 values. The ZeRO-2 lines stop at the 130 values each GPU owns, so ZeRO-2 ends the backward pass with half the gradient memory.</sub>

ZeRO-1 ends the backward pass holding all 260 values, 520 bytes, and only then
reduce-scatters down to 130. ZeRO-2 arrives at 130 values, 260 bytes, with the
reduce-scatter already done.

### ZeRO-2 on a 7B model

The table repeats the accounting for a model of 7B weights on 8 GPUs, in GB per GPU.

| stage | weights (bf16) | gradients (bf16) | momentum (fp32) | variance (fp32) | master weights (fp32) | total GB per GPU | saved |
|---|---|---|---|---|---|---|---|
| No ZeRO | 14 | 14 | 28 | 28 | 28 | 112 |  |
| ZeRO-1 | 14 | 14 | 3.5 | 3.5 | 3.5 | 38.5 | 65.6% |
| ZeRO-2 | 14 | 1.75 | 3.5 | 3.5 | 3.5 | 26.25 | 76.6% |

ZeRO-2 saves a further 12.25 GB per GPU over ZeRO-1, at no extra communication.

### Why not always ZeRO-2?

ZeRO-2 is usually the better choice. It sends the same volume as ZeRO-1 and holds less
memory, and its only extra cost is implementation complexity. The table compares the
two stages attribute by attribute.

| | ZeRO-1 | ZeRO-2 |
|---|---|---|
| Gradient memory | full | sharded, 1/N |
| When gradients are communicated | one reduce-scatter after the whole backward pass | reduce-scatter during backward, bucket by bucket |
| Implementation | one call | hooks into autograd |
| Communication volume | identical | identical |
| Optimizer step | identical | identical |
| All-gather | identical | identical |

A bucket is a group of gradients sent together. The fused reduce-scatter has to hook
into autograd, the engine that runs the backward pass, and fire for each bucket as it
becomes ready. Frameworks such as DeepSpeed do this for the user.

### The one change from ZeRO-1

ZeRO-2 changes one term of the memory formula. The table sets the two steps side by
side.

| | ZeRO-1 | ZeRO-2 |
|---|---|---|
| Backward pass | computes all gradients, stores the full `g[260]` | computes gradients and reduce-scatters them as it goes, only ever keeps `g[130]` |
| Reduce-scatter | a separate step after backward | inside backward |
| Optimizer step | Adam on the local 130 weights | the same |
| All-gather | share the updated weights | the same |
| Bytes per GPU | 2P + 2P + 12P/N | 2P + 2P/N + 12P/N |

The gradient term, 2P becoming 2P/N, is the only change:

```text
tiny model, P = 260, N = 2
    ZeRO-1   520 + 520 + 1560 = 2,600 bytes
    ZeRO-2   520 + 260 + 1560 = 2,340 bytes     260 bytes saved, the gradient shard

7B weights on 8 GPUs
    ZeRO-1   14 + 14 + 10.5 = 38.5 GB
    ZeRO-2   14 + 1.75 + 10.5 = 26.25 GB    12.25 GB saved per GPU
```

The weights are now the last full copy. ZeRO-3 shards them as well. That removes the
remaining 2P term, at the price of extra all-gathers during the forward pass.

## Part 3: ZeRO-3, also known as FSDP

ZeRO-3 shards the weights themselves, along with the gradients and the optimizer state,
so no GPU holds a full copy of the model. PyTorch ships the same design as Fully
Sharded Data Parallel (FSDP). A GPU now borrows each layer over the network before it
uses that layer, the way a reader borrows a library book and returns it. On this model
that brings one GPU to 2,080 bytes and raises the bytes sent per step to 1.5x.

**What Parts 1 and 2 established:** The model has 260 weights in one flat vector cut at
index 130, one half per GPU, called its shard. Each weight costs 2 bytes as a bf16 weight,
2 as a gradient and 12 as optimizer state. ZeRO-1 shards the optimizer state. ZeRO-2
also shards the gradients, by reduce-scattering each one during the backward pass. Both
leave a full copy of the weights on every GPU, and both communicate exactly as much as
one all-reduce.

### ZeRO-3 memory

No GPU holds a full copy of the model at rest. The table gives bytes per GPU for 260
weights on 2 GPUs, at every stage.

| stage | weights (bf16) | gradients (bf16) | optimizer (fp32) | total per GPU | saved |
|---|---|---|---|---|---|
| No ZeRO | 520 | 520 | 3120 | 4,160 |  |
| ZeRO-1 | 520 | 520 | 1560 | 2,600 | 37.5% |
| ZeRO-2 | 520 | 260 | 1560 | 2,340 | 43.8% |
| ZeRO-3 | 260 | 260 | 1560 | 2,080 | 50.0% |

Memory is half of what it is without ZeRO, and every term now scales as 1/N with more
GPUs. Figure 8 shows the four stages as bars.

![What one GPU holds at each stage](../assets/diagrams/zero-walk-holdings.svg)

<sub><b>Figure 8.</b> Bytes held by one GPU of the tiny model at each stage. Each bar is one stage, split into weights, gradients and optimizer state, with the total at its right end. ZeRO-3 is the only stage in which all three segments are shards, and its total is 2,080 bytes.</sub>

### Who owns what at rest

The flat vector is cut at the same index, and now the weights are sharded by it too, as
Figure 9 shows. To own a half now means to store everything for it: weights,
gradients and optimizer state.

![One flat vector, cut in the middle](../assets/diagrams/zero-walk-vector.svg)

<sub><b>Figure 9.</b> The flat vector of 260 weights, cut at index 130. Under ZeRO-3 GPU 0 stores only the left half of the weights and GPU 1 only the right half, so neither GPU can run the model without the other.</sub>

```text
GPU 0 stores at rest
    θ0[130]   weight shard, bf16        260 bytes
    m0[130]   momentum, fp32            520 bytes
    v0[130]   variance, fp32            520 bytes
    p0[130]   master weights, fp32      520 bytes
                                      1,820 bytes

GPU 1 stores at rest
    θ1[130]   weight shard, bf16        260 bytes
    m1, v1, p1, fp32                 1,560 bytes
                                      1,820 bytes
```

Neither GPU can run the model alone, because each holds half the weights. In ZeRO-1 and
ZeRO-2 every GPU has all of them. The table lists what the weight shard of GPU 0,
indices 0 to 129, contains.

| Tensor | Values held by GPU 0 |
|---|---|
| `γ1`, `β1` | 4 + 4 |
| `W_q`, `W_k`, `W_v`, `W_o` | 16 + 16 + 16 + 16 |
| `γ2`, `β2` | 4 + 4 |
| `W1`, rows 0 to 2 in full | 48 |
| `W1`, the first 2 values of row 3 | 2 |
| Total | 130 |

GPU 0 does not have the other 14 values of `W1`, or `b1`, `W2`, `b2` and `W_vocab`. GPU 1 has
those.

### One ZeRO-3 step

A ZeRO-3 step gathers each layer's weights before the forward pass uses them and again
before the backward pass uses them. It then runs the same optimizer step as before and
skips the all-gather at the end.

**The input:** The two batches are the same as before, A on GPU 0 and B on GPU 1.

```text
batch A, on GPU 0
    [  0.5,  -0.3,   0.8,   0.1]
    [  0.2,   0.7,  -0.1,   0.4]
    [ -0.6,   0.3,   0.5,  -0.2]
```

### Forward: gather, compute, flush

This is the new cost of ZeRO-3. Before a GPU can compute a layer it all-gathers the full
weights of that layer from all GPUs. It computes, and then it **flushes** the gathered
copy, which means it frees that memory at once. Figure 10 shows the pattern on both
GPUs.

![ZeRO-3 borrows a layer, uses it, and gives it back](../assets/diagrams/zero-walk-gather.svg)

<sub><b>Figure 10.</b> One layer under ZeRO-3 on two GPUs, in four moments from left to right: at rest, gathered, computing and flushed. Each GPU keeps its own shard throughout and holds the borrowed layer in a separate buffer only while it computes. The full weights of a layer exist on a GPU only for that time.</sub>

The model is grouped into five layers for this pattern. The table lists the tensors of
each layer, how many of its weights each GPU owns, and the bytes of the gathered copy.

| layer | tensors | weights | GPU 0 owns | GPU 1 owns | gathered bytes |
|---|---|---|---|---|---|
| LN1 | `γ1`, `β1` | 8 | 8 | 0 | 16 |
| Attention | `W_q`, `W_k`, `W_v`, `W_o` | 64 | 64 | 0 | 128 |
| LN2 | `γ2`, `β2` | 8 | 8 | 0 | 16 |
| FFN | `W1`, `b1`, `W2`, `b2` | 148 | 50 | 98 | 296 |
| Output | `W_vocab` | 32 | 0 | 32 | 64 |

A gathered layer is a buffer of its own, next to the shard a GPU owns. Its bytes are
therefore extra on both GPUs, even on the one that owns the values.

**Layer 0, LN1:**

- *Gather.* All-gather `γ1` and `β1`. They sit in GPU 0's shard and GPU 1 has none of them.
  Afterwards both GPUs temporarily hold `γ1 = [  1.0,   1.0,   1.0,   1.0]` and `β1 = [  0.0,   0.0,   0.0,   0.0]`.
  Temporary cost: 8 x 2 = 16 bytes per GPU.
- *Compute.* `x1 = γ1 * (x0 - μ) / σ + β1`. For token 0 of batch A, `μ = 0.275` and
  `σ = 0.4146`, so `x1[0] = [  0.543,  -1.387,   1.266,  -0.422]`. The arithmetic is the same as in ZeRO-1
  and ZeRO-2.
- *Flush.* Both GPUs free the gathered buffer. GPU 0 still has `γ1` and `β1` in its shard.
  Memory returns to its resting level.

**Layer 1, attention:**

- *Gather.* All-gather `W_q`, `W_k`, `W_v`, `W_o`. All four are in GPU 0's shard. Afterwards
  both GPUs temporarily hold all 64 values: 64 x 2 = 128 bytes per GPU.
- *Compute.* Full attention, on each GPU independently, on its own batch:
  `Q = x1 @ W_q`, `K = x1 @ W_k`, `V = x1 @ W_v`, each (3, 4). For token 0 on GPU 0,
  `Q[0] = [  0.674,  -0.306,   0.101,   0.442]`. Split into heads, take `A0 = softmax(Q0 @ K0.T / sqrt(2))`, and
  form `x_attn = concat(A0 @ V0, A1 @ V1) @ W_o`, shape (3, 4).
- *Flush.* Both GPUs free the 128 gathered bytes.

**Layer 2, LN2:**

- *Gather.* All-gather `γ2` and `β2`: 8 values, 16 bytes temporarily.
- *Compute.* `x_res1 = x0 + x_attn`, then `x2 = LN2(x_res1)`, both (3, 4).
- *Flush.* Free the gathered `γ2` and `β2`.

**Layer 3, the FFN:**

- *Gather.* All-gather `W1`, `b1`, `W2`, `b2`. This is the largest layer: 148 values.
  GPU 0 owns 50 of them, the first part of `W1`. GPU 1 owns the other 98. Afterwards both
  GPUs temporarily hold all 148: 148 x 2 = 296 bytes per GPU.
- *Peak.* This is the peak of the step. Each GPU holds its shard of 130 weights, 260 bytes,
  plus the full FFN weights, 296 bytes, plus the activations of the layers before it.
- *Compute.* `x_ffn = ReLU(x2 @ W1 + b1) @ W2 + b2`, where (3, 4) x (4, 16) = (3, 16) and
  (3, 16) x (16, 4) = (3, 4). Then `x_final = x_res1 + x_ffn`.
- *Flush.* Both GPUs free the gathered FFN weights and are back to their shard of 130
  weights.

**Layer 4, the output head:**

- *Gather.* All-gather `W_vocab`: 32 values, 64 bytes temporarily.
- *Compute.* `logits = x_final @ W_vocab`, (3, 4) x (4, 8) = (3, 8). Then the softmax and the
  cross-entropy loss, a scalar: 1.9905 on GPU 0 and 2.0825 on GPU 1, the same values
  as under ZeRO-1 and ZeRO-2, because the arithmetic has not changed.
- *Flush.* Free the gathered `W_vocab`.

The forward pass is complete. The table lists its all-gathers, one per layer.

| layer | all-gather, weights |
|---|---|
| LN1 | 8 x 2 = 16 B |
| Attention | 64 x 2 = 128 B |
| LN2 | 8 x 2 = 16 B |
| FFN | 148 x 2 = 296 B |
| Output | 32 x 2 = 64 B |

The total is 260 x 2 = 520 bytes, and this communication is new. ZeRO-1 and ZeRO-2 send
nothing during the forward pass.

### Backward: gather again, then scatter

The backward pass mirrors the forward pass. For each layer, last to first, the weights
are gathered again, because they were flushed. The gradients are computed, the weights
are flushed again, and the gradients are reduce-scattered as in ZeRO-2.

**Backward through layer 4, the output head:**

- *Gather.* All-gather `W_vocab` again: 64 bytes temporarily.
- *Backward.* GPU 0 computes `g_vocab(A)` and GPU 1 computes `g_vocab(B)`, each (4, 8), 32
  values.
- *Flush and reduce-scatter.* The gathered `W_vocab` is freed. The gradients are
  reduce-scattered: GPU 1 keeps `avg_g_vocab`, because `W_vocab` is in its shard, and GPU 0
  discards its copy.

**Backward through layer 3, the FFN:**

- *Gather.* All-gather `W1`, `b1`, `W2`, `b2` again: 296 bytes temporarily. This is the peak
  again.
- *Backward.* Both GPUs compute local gradients: 64 values for `W1`, 16 for `b1`, 64 for
  `W2`, 4 for `b2`.
- *Flush and reduce-scatter.* The full FFN weights are freed. GPU 0 keeps the averaged
  gradient of its 50 values of `W1`. GPU 1 keeps the rest of `W1`, and `b1`, `W2`, `b2`. What a
  GPU does not own it discards.

**Backward through layer 2, LN2:** Gather `γ2` and `β2`, 16 bytes temporarily. Backpropagate
through LN2. Flush the weights and reduce-scatter the gradients.

**Backward through layer 1, attention:**

- *Gather.* All-gather `W_q`, `W_k`, `W_v`, `W_o`: 128 bytes temporarily.
- *Backward.* For `W_q`:

```text
GPU 0   g_q(A) =
    [  0.004187,   0.003400,   0.006128,  -0.001147]
    [ -0.005598,  -0.004304,  -0.007374,   0.001470]
    [  0.001661,   0.000996,   0.001166,  -0.000355]
    [ -0.000250,  -0.000092,   0.000080,   0.000033]

GPU 1   g_q(B) =
    [ -0.000201,  -0.000264,   0.000144,  -0.000014]
    [  0.000330,   0.000497,   0.001848,  -0.001013]
    [ -0.000318,  -0.000488,  -0.002023,   0.001098]
    [  0.000190,   0.000255,   0.000031,  -0.000071]
```

- *Flush and reduce-scatter.* The gathered weights are freed. GPU 0 receives `avg_g_q`,
  `avg_g_k`, `avg_g_v` and `avg_g_o`, all in its shard. GPU 1 discards every attention
  gradient.

```text
avg_g_q = (g_q(A) + g_q(B)) / 2 =
    [  0.001993,   0.001568,   0.003136,  -0.000581]
    [ -0.002634,  -0.001903,  -0.002763,   0.000228]
    [  0.000671,   0.000254,  -0.000428,   0.000372]
    [ -0.000030,   0.000081,   0.000055,  -0.000019]
```

**Backward through layer 0, LN1:** Gather `γ1` and `β1`, 16 bytes temporarily. Backpropagate
through LN1. Flush the weights and reduce-scatter the gradients.

The backward pass is complete. The table lists its communication, one row per layer.

| layer | all-gather, weights | reduce-scatter, gradients |
|---|---|---|
| Output | 32 x 2 = 64 B | 32 x 2 = 64 B |
| FFN | 148 x 2 = 296 B | 148 x 2 = 296 B |
| LN2 | 8 x 2 = 16 B | 8 x 2 = 16 B |
| Attention | 64 x 2 = 128 B | 64 x 2 = 128 B |
| LN1 | 8 x 2 = 16 B | 8 x 2 = 16 B |

The totals are 520 bytes of all-gather, which is new, and 520 bytes of reduce-scatter,
which is the same as in ZeRO-2.

### Optimizer step without an all-gather

The optimizer step is unchanged, and the all-gather that follows it in ZeRO-1 and ZeRO-2
is gone.

**Optimizer step:** Each GPU runs Adam on only the 130 weights of its shard, as in ZeRO-1
and ZeRO-2. For GPU 0 and `W_q[0,0]`, at the first step:

```text
lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-08

master weight (fp32)   p = 0.12
averaged gradient      g = 0.001993

momentum       m = 0.9 x 0 + 0.1 x g      = 0.0001993
variance       v = 0.999 x 0 + 0.001 x g^2  = 3.971e-09

corrected      m / (1 - 0.9)   = 0.001993
corrected      v / (1 - 0.999) = 3.971e-06

update         lr x m / (sqrt(v) + eps)
               = 0.001 x 0.001993 / 0.001993
               = 0.001000

new weight     p = 0.12 - (0.001000) = 0.119000
cast to bf16   W_q[0,0] = 0.119141
```

GPU 0 repeats this for all 130 of its weights and GPU 1 for its 130.

**No all-gather:** This is the other difference from ZeRO-1 and ZeRO-2. There, the
all-gather after the optimizer step rebuilds the full weights on every GPU. ZeRO-3 skips
it. Each GPU keeps its updated shard, and the full weights are gathered on demand at the
start of the next forward pass, layer by layer.

```text
after the optimizer step
    GPU 0   new θ[0:130]     bf16, updated, and that is all it keeps
    GPU 1   new θ[130:260]   bf16, updated, and that is all it keeps

no communication here. The model stays sharded.
```

### What ZeRO-3 leaves in memory

At the end of the step each GPU holds a shard of the weights and the optimizer state of
that shard, and nothing else. The two tables list the bytes, one GPU each.

| GPU 0 holds | precision | bytes |
|---|---|---|
| `θ[0:130]`, this GPU's shard | bf16 | 260 |
| `m[0:130]`, momentum | fp32 | 520 |
| `v[0:130]`, variance | fp32 | 520 |
| `p[0:130]`, master weights | fp32 | 520 |
| total |  | 1,820 |

| GPU 1 holds | precision | bytes |
|---|---|---|
| `θ[130:260]`, this GPU's shard | bf16 | 260 |
| `m[130:260]`, momentum | fp32 | 520 |
| `v[130:260]`, variance | fp32 | 520 |
| `p[130:260]`, master weights | fp32 | 520 |
| total |  | 1,820 |

That is 1,820 bytes at rest, against 2,340 in ZeRO-2, 2,600 in ZeRO-1 and 4,160 without ZeRO.
No gradients are stored at rest, because they are freed after the optimizer step. With
the gradient shard that exists during a step the figure is 2,080. There is no full copy
of the weights, only shards. Figure 11 puts the step on a timeline for one
GPU.

![ZeRO-3 borrows each layer then gives it back](../assets/diagrams/zero-3.svg)

<sub><b>Figure 11.</b> One GPU through one ZeRO-3 step. Columns are moments of the step and rows are weights, gradients and optimizer state, and a short bar is a shard. A full bar here stands for one gathered layer at a time. At rest and at the optimizer step the GPU holds only shards.</sub>

Figure 12 plays the same pattern layer by layer. It shows that only one layer
is gathered at any moment.

![ZeRO-3, one layer at a time](../assets/diagrams/zero-3.gif)

<sub><b>Figure 12.</b> ZeRO-3 as an animation, one row per layer and one column per GPU. Each frame names its phase: a layer is gathered, used and flushed before the next layer is gathered. Amber marks the frames in which weights cross the network.</sub>

### The price in communication

ZeRO-3 is the first stage that sends more than an all-reduce. The table counts the
bytes each stage sends per step, split by where in the step they move.

| stage | forward pass | backward, all-gather weights | backward, gradients | after the optimizer | total bytes |
|---|---|---|---|---|---|
| No ZeRO | 0 | 0 | 1040 | 0 | 1,040 |
| ZeRO-1 | 0 | 0 | 520 | 520 | 1,040 |
| ZeRO-2 | 0 | 0 | 520 | 520 | 1,040 |
| ZeRO-3 | 520 | 520 | 520 | 0 | 1,560 |

Without ZeRO the gradients travel as one all-reduce, which is a reduce-scatter and an
all-gather back to back, so its two passes are both counted under the backward pass.
Figure 13 draws the four totals.

![What each stage sends in one step](../assets/diagrams/zero-walk-comm.svg)

<sub><b>Figure 13.</b> Bytes sent in one step at each stage. Each bar is one stage and each amber block is one transfer, with the total at the right end. No ZeRO, ZeRO-1 and ZeRO-2 send 1,040 bytes each, and ZeRO-3 sends 1,560.</sub>

ZeRO-3 trades 50% more communication for the ability to shard the weights. The weights
are gathered twice, once going forward and once going backward, in place of the single
all-gather that ZeRO-1 and ZeRO-2 do after the optimizer step. Dropping that all-gather
recovers part of the cost. The net is one extra all-gather of all the weights per step.

### How prefetching hides the cost

**Prefetching** overlaps the all-gathers with computation. While a GPU computes one
layer, the network is already gathering the next one. Figure 14 compares a
forward pass without and with prefetching.

![Prefetching gathers the next layer while this one computes](../assets/diagrams/zero-walk-prefetch.svg)

<sub><b>Figure 14.</b> A forward pass through five layers as two timelines, each with a compute lane and an all-gather lane, where the labels name the layer. Without prefetching the compute waits for every gather. With prefetching only the first gather is exposed, and the pass ends earlier by the span marked as recovered.</sub>

The backward pass does the same in the other direction. While one layer is being
differentiated, the layer before it is gathered, as Figure 15 shows.

![The backward pass prefetches in the other direction](../assets/diagrams/zero-walk-prefetch-backward.svg)

<sub><b>Figure 15.</b> The backward pass with prefetching, as a backward lane and an all-gather lane, last layer first. Each gather runs under the differentiation of the layer after it, so again only the first gather is exposed.</sub>

Prefetching has a limit. It works for as long as gathering a layer takes no longer than
computing the one before it. An all-gather gets slower as the data-parallel group, the
set of GPUs that share the shards, grows, and compute per layer does not. Past some
group size the gather can no longer hide behind the compute and the overlap breaks
down. Where that happens depends on the model and the network, and it needs measurement
on the cluster in question. Figure 16 shows the step with nothing hidden.

![ZeRO-3 pays for its memory in network time](../assets/diagrams/zero-overlap.svg)

<sub><b>Figure 16.</b> One step of a three-layer model as timelines with compute lanes and a network lane, with no overlap. Under ZeRO-1 and ZeRO-2 the network works only during the backward pass. Under ZeRO-3 it works through the whole step, and the compute waits for every gather.</sub>

### Weight memory during the forward pass

This section follows the weight bytes on GPU 0 through one forward pass. ZeRO-2 has every
weight in memory the whole time. ZeRO-3 has its shard, plus whichever layer it has
gathered. The table gives both at each moment, and Figure 17 plots them.

| moment | ZeRO-2 weight bytes | ZeRO-3 shard | ZeRO-3 gathered layer | ZeRO-3 weight bytes |
|---|---|---|---|---|
| at rest | 520 | 260 | 0 | 260 |
| computing LN1 | 520 | 260 | 16 | 276 |
| computing Attention | 520 | 260 | 128 | 388 |
| computing LN2 | 520 | 260 | 16 | 276 |
| computing FFN | 520 | 260 | 296 | 556 |
| computing Output | 520 | 260 | 64 | 324 |
| after | 520 | 260 | 0 | 260 |

![Weight bytes on one GPU during a forward pass](../assets/diagrams/zero-walk-forward-bytes.svg)

<sub><b>Figure 17.</b> Weight bytes on one GPU at each moment of a forward pass. Each ZeRO-3 bar stacks the shard the GPU owns and the layer it has gathered, and the horizontal line marks the 520 bytes that ZeRO-2 holds throughout. ZeRO-3 stays below the line except while the FFN is gathered, when it reaches 556 bytes.</sub>

At rest, with the optimizer state added, that is 520 + 1,560 = 2,080 bytes for ZeRO-2 and
260 + 1,560 = 1,820 for ZeRO-3.

**The peak:** While the largest layer is gathered, ZeRO-3 holds 260 + 296 = 556 bytes
of weights, which is briefly more than the 520 of ZeRO-2. That happens here because this
model has only 2 GPUs and one layer, the FFN, that holds 57% of all the weights. In
general the peak is the shard, P/N, plus the largest single layer, and for a model with
many layers on many GPUs that is a small fraction of P. Everywhere else in the pass
ZeRO-3 holds less, because the full weights of only one layer exist at a time.

### ZeRO-3 on a 7B model

The table repeats the accounting for a model of 7B weights on 8 GPUs, in GB per GPU,
for all four stages.

| stage | weights (bf16) | gradients (bf16) | momentum (fp32) | variance (fp32) | master weights (fp32) | total GB per GPU | saved |
|---|---|---|---|---|---|---|---|
| No ZeRO | 14 | 14 | 28 | 28 | 28 | 112 |  |
| ZeRO-1 | 14 | 14 | 3.5 | 3.5 | 3.5 | 38.5 | 65.6% |
| ZeRO-2 | 14 | 1.75 | 3.5 | 3.5 | 3.5 | 26.25 | 76.6% |
| ZeRO-3 | 1.75 | 1.75 | 3.5 | 3.5 | 3.5 | 14 | 87.5% |

Relative to one all-reduce, the communication is 1x for no ZeRO, ZeRO-1 and ZeRO-2, and
1.5x for ZeRO-3. ZeRO-3 needs 14 GB per GPU of model state, for a model that needs
112 GB per GPU without ZeRO. That figure is the model state only. Activations come on
top, and they depend on the batch size and the sequence length, so the figure does not
by itself say the job fits on a 16 GB GPU.

The temporary peak in weight memory is the shard, 1.75 GB, plus the largest layer
gathered in full. If the model were 32 equal blocks, one block would be 7B / 32 = 0.22B
weights, or 0.44 GB in bf16.

### The full ZeRO progression

Each stage shards one more kind of state, and only the last one costs communication.
The table gives what a GPU holds at each stage, in bytes, where P is the number of
weights and N the number of GPUs.

| | Weights | Gradients | Optimizer state | Communication |
|---|---|---|---|---|
| No ZeRO | full, 2P | full, 2P | full, 12P | 1x, an all-reduce |
| ZeRO-1 | full, 2P | full, 2P | shard, 12P/N | 1x, the same |
| ZeRO-2 | full, 2P | shard, 2P/N | shard, 12P/N | 1x, the same |
| ZeRO-3, FSDP | shard, 2P/N | shard, 2P/N | shard, 12P/N | 1.5x |

Bytes per GPU:

```text
No ZeRO    2P   + 2P   + 12P     = 16P
ZeRO-1     2P   + 2P   + 12P/N   = (4 + 12/N) P
ZeRO-2     2P   + 2P/N + 12P/N   = (2 + 14/N) P
ZeRO-3     2P/N + 2P/N + 12P/N   = 16P/N           every term scales with N
```

For the tiny model, P = 260 and N = 2:

```text
No ZeRO    4,160 bytes
ZeRO-1     2,600 bytes    optimizer state sharded
ZeRO-2     2,340 bytes    gradients sharded too
ZeRO-3     2,080 bytes    weights sharded too
ZeRO-3     1,820 bytes    at rest, with no gradients: a shard and its optimizer state
```

The same formulas hold at any size. Figure 18 draws them to scale for a larger
model on more GPUs.

![ZeRO removes the copies one state at a time](../assets/diagrams/zero-memory.svg)

<sub><b>Figure 18.</b> Model state on one GPU at each stage for a larger model on more GPUs, drawn to scale. Each bar is one stage, from no ZeRO at the top to ZeRO-3 at the bottom, split into weights, gradients and optimizer state. The amber line marks the memory of one GPU, and each stage removes one more full copy.</sub>

### What ZeRO-3 gives and costs

ZeRO-3 buys the lowest memory of the three stages and pays for it on the network. It
gives:

- Memory of 16P/N per GPU, which falls in proportion to the number of GPUs.
- The ability to train a model whose state does not fit in the memory of one GPU.
- A model with no full copy anywhere.

It costs:

- 1.5x the communication, from the all-gathers in the forward and backward passes.
- Implementation complexity, because every layer needs a gather, a compute and a flush.
- Sensitivity to the size of the data-parallel group, because prefetching stops hiding
  the gathers once they take longer than the compute of a layer.

### Which stage to use

The choice follows from what fits in the memory of one GPU. Figure 19 gives it as two
questions, and the list below gives the same rule in words.

![When to use which stage](../assets/sketches/sketch-choose-stage-simple.svg)

<sub><b>Figure 19.</b> A decision tree for choosing a stage. Start at the top question and follow the yes or no answers. Weights that do not fit on one GPU lead to ZeRO-3 or FSDP, tight memory leads to ZeRO-2, and otherwise ZeRO-1 is the simplest choice.</sub>

- **The model fits in GPU memory comfortably:** ZeRO-1. It is the simplest, and it adds no
  communication.
- **Memory is tight but the weights fit:** ZeRO-2. The gradient saving costs nothing.
- **The weights do not fit on a single GPU:** ZeRO-3, or FSDP. It is the only option here.

## What to remember

- Mixed-precision training with Adam costs 16 bytes per weight: 2 for the weight, 2 for
  its gradient and 12 for the optimizer state. Without ZeRO every GPU holds all of it,
  which is 4,160 bytes for this model.
- ZeRO-1 shards the optimizer state, ZeRO-2 also shards the gradients, and ZeRO-3 also
  shards the weights. One GPU of this model then holds 2,600, 2,340 and 2,080 bytes.
- ZeRO-1 and ZeRO-2 send 1,040 bytes per step, the same as one all-reduce. ZeRO-3
  sends 1,560, which is 50% more.
- The sharded step gives the same new weights as the unsharded one. ZeRO changes where
  numbers are stored and when they travel, not the arithmetic.

These counts set an order of preference. ZeRO-2 sends nothing more than ZeRO-1, so the
choice between them is a matter of implementation. ZeRO-3 is for a model whose weights
do not fit on one GPU. Its saving grows with the number of GPUs, but its extra traffic
has to hide behind compute, and whether it does needs measurement on the cluster in
question.

Two limits remain. The peak under ZeRO-3 is the shard plus the largest gathered layer,
and on this tiny model that peak is briefly above the weight memory of ZeRO-2. ZeRO also
shards the model state only. Activations stay on every GPU and grow with the batch size
and the sequence length, so a model whose state fits can still run out of memory.
