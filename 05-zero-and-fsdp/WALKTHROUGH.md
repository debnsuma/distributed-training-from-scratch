# ZeRO, a concrete walkthrough with actual numbers

One tiny transformer, two GPUs, one training step, followed three times: once under
ZeRO-1, once under ZeRO-2, and once under ZeRO-3, which PyTorch calls FSDP. Every matrix
fits on the page and every number on it was computed from the weights shown here.
[`01_zero_from_scratch.ipynb`](01_zero_from_scratch.ipynb) runs the same three stages on
real GPUs.

The page has a shared setup and then three parts. Each part opens with what it needs
from the one before, so any of them can be read alone.

## The tiny transformer

The model is deliberately small enough that every matrix fits on paper.

| | |
|---|---|
| Hidden dimension `d` | 4 |
| Attention heads | 2, so each head has dimension 4 / 2 = 2 |
| FFN inner dimension | 16, a 4x expansion |
| Vocabulary size | 8 |
| Sequence length `T` | 3 tokens |
| GPUs | 2, called GPU 0 and GPU 1 |

A token passes through LayerNorm 1, attention, a residual connection, LayerNorm 2, the
feed-forward network (FFN), a second residual connection, and the output head, whose
logits go through a softmax.

## Every parameter, with its shape

A weight matrix is written as (inputs, outputs), so a layer computes `x @ W`.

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

**Total: 260 parameters.** The last column is where each tensor lands when all of them are
laid end to end in one flat vector. That vector is what ZeRO cuts.

## The parameter values

These are the weights the model starts with. All three parts start from the same ones.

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

`b1`, shape (16,):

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

`b2`, shape (4,):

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

The LayerNorm parameters start at ones and zeros:

```text
    γ1 = [  1.0,   1.0,   1.0,   1.0]     β1 = [  0.0,   0.0,   0.0,   0.0]
    γ2 = [  1.0,   1.0,   1.0,   1.0]     β2 = [  0.0,   0.0,   0.0,   0.0]
```

## Part 1: ZeRO-1

ZeRO-1 shards the optimizer state. Nothing else changes.

### Memory accounting: why ZeRO-1 matters

For each of the 260 parameters, mixed-precision training with Adam stores five numbers.

| What | Precision | Bytes per element |
|---|---|---|
| The parameter, used by forward and backward | bf16 | 2 |
| Its gradient, after backward | bf16 | 2 |
| Optimizer: a master copy of the parameter | fp32 | 4 |
| Optimizer: first moment `m` | fp32 | 4 |
| Optimizer: second moment `v` | fp32 | 4 |
| **Total per element** | | **16** |

**Without ZeRO**, which is standard data parallelism, each GPU holds all of it:

```text
per GPU   = 260 elements x 16 bytes = 4,160 bytes
GPU 0     : 4,160 bytes   full parameters, full gradients, full optimizer state
GPU 1     : 4,160 bytes   the same again
cluster   : 8,320 bytes
```

Everything on GPU 1 is a copy of what is on GPU 0. That is 100% redundancy.

**With ZeRO-1**, only the optimizer state is partitioned:

```text
parameters, full, bf16      260 x 2   =   520 bytes
gradients, full, bf16       260 x 2   =   520 bytes
optimizer, half, fp32       130 x 12  = 1,560 bytes     this is the saving
per GPU                              = 2,600 bytes     was 4,160
```

That is 37.5% less memory per GPU.

![What one GPU holds at each stage](../assets/diagrams/zero-walk-holdings.png)

For a real model the optimizer state dominates. Take 7B parameters:

- Without ZeRO: 7B x 16 bytes = 112 GB per GPU.
- ZeRO-1 on 8 GPUs: 7B x 4 bytes for parameters and gradients, plus 7B x 12 / 8 for
  the optimizer shard, which is 28 + 10.5 = **38.5 GB per GPU**.

### The partition: who owns what

Flatten all 260 parameters into one vector and cut it in half.

![One flat vector, cut in the middle](../assets/diagrams/zero-walk-vector.png)

GPU 0 owns indices 0 to 129 and GPU 1 owns indices 130 to 259. The cut does not
respect tensor boundaries. It lands inside `W1`.

**GPU 0 is responsible for the optimizer state of** `γ1`, `β1`, `W_q`, `W_k`, `W_v`, `W_o`, `γ2`, `β2`, and the first 50 values of
`W1`: its first 3 rows and 2 values of the next. That is 80 + 50 = 130 elements.
GPU 0 stores:

```text
m0[130]   first moments, fp32     520 bytes
v0[130]   second moments, fp32    520 bytes
p0[130]   master weights, fp32    520 bytes
                                 1,560 bytes of optimizer state
```

**GPU 1 is responsible for the optimizer state of** the remaining 14 values of `W1`, and
`b1`, `W2`, `b2`, `W_vocab`. That is also 130 elements, and GPU 1 stores the matching `m1[130]`, `v1[130]` and
`p1[130]`.

**Both GPUs still store** the full parameters `θ[260]` in bf16, because forward and backward
need all of them, and the full gradient `g[260]` in bf16, which backward produces before
anything is communicated.

### One training step

![One ZeRO-1 step on two GPUs](../assets/diagrams/zero-walk-step.png)

#### The input

GPU 0 gets micro-batch A and GPU 1 gets micro-batch B. Each is three token embeddings
of dimension 4, shape (3, 4), with the three tokens that should come next as targets.
The two batches differ. The model parameters are the same on both GPUs.

```text
micro-batch A, on GPU 0                     targets [3, 1, 6]
    [  0.5,  -0.3,   0.8,   0.1]
    [  0.2,   0.7,  -0.1,   0.4]
    [ -0.6,   0.3,   0.5,  -0.2]

micro-batch B, on GPU 1                     targets [5, 0, 2]
    [ -0.4,   0.6,   0.1,   0.9]
    [  0.7,  -0.2,   0.3,  -0.5]
    [  0.1,   0.8,  -0.7,   0.2]
```

#### Step 1: forward and backward, local compute

Each GPU runs the whole model on its own batch. Trace GPU 0.

**LayerNorm 1.** `x1 = γ1 * (x0 - μ) / σ + β1`, computed per token. For token 0:

```text
μ      = (0.5 + -0.3 + 0.8 + 0.1) / 4 = 0.275
var    = mean of (x - μ)^2  = 0.1719
σ      = sqrt(var + 1e-5)   = 0.4146

x1[0]  = 1.0 x (x0[0] - 0.275) / 0.4146 + 0.0
       = [  0.543,  -1.387,   1.266,  -0.422]
```

**Attention, 2 heads of dimension 2.** Compute `Q`, `K` and `V` for all three tokens:

```text
Q = x1 @ W_q      (3, 4) x (4, 4) = (3, 4)
K = x1 @ W_k      (3, 4) x (4, 4) = (3, 4)
V = x1 @ W_v      (3, 4) x (4, 4) = (3, 4)
```

For token 0, the first two elements of `Q` written out. Each is `x1[0]` times one column
of `W_q`:

```text
Q[0][0] = (0.543 x 0.12) + (-1.387 x -0.15) + (1.266 x 0.30) + (-0.422 x -0.05)
        = 0.674
Q[0][1] = (0.543 x 0.34) + (-1.387 x 0.22) + (1.266 x -0.10) + (-0.422 x 0.14)
        = -0.306

Q[0]    = [  0.674,  -0.306,   0.101,   0.442]
```

Split into two heads. The first two dimensions are head 0 and the last two are head 1:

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

No row is far from uniform, because small random weights produce small scores. Then
`x_attn = concat(A0 @ V0, A1 @ V1) @ W_o`, shape (3, 4).

**Residual, LayerNorm 2, FFN, residual.**

```text
x_res1  = x0 + x_attn                                 (3, 4)
x2      = LN2(x_res1)                                 (3, 4)
x_ffn   = ReLU(x2 @ W1 + b1) @ W2 + b2                (3, 4)
          inside: (3, 4) x (4, 16) = (3, 16), then (3, 16) x (16, 4) = (3, 4)
x_final = x_res1 + x_ffn                              (3, 4)
```

**Output and loss.**

```text
logits = x_final @ W_vocab       (3, 4) x (4, 8) = (3, 8)
z      = softmax(logits)         (3, 8), probabilities over the vocabulary
loss   = cross-entropy(z, targets), a scalar

loss on GPU 0, micro-batch A = 1.9905
loss on GPU 1, micro-batch B = 2.0825
```

Both are close to `ln 8 = 2.0794`, the loss of a model that spreads its guess evenly over
8 tokens. An untrained model should start there.

**Backward.** Backpropagation computes the derivative of the loss with respect to every
parameter. After it, GPU 0 holds one gradient per tensor, each the shape of its
parameter, in bf16:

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
GPU 0, from micro-batch A      g_q(A) =
    [  0.004187,   0.003400,   0.006128,  -0.001147]
    [ -0.005598,  -0.004304,  -0.007374,   0.001470]
    [  0.001661,   0.000996,   0.001166,  -0.000355]
    [ -0.000250,  -0.000092,   0.000080,   0.000033]

GPU 1, from micro-batch B      g_q(B) =
    [ -0.000201,  -0.000264,   0.000144,  -0.000014]
    [  0.000330,   0.000497,   0.001848,  -0.001013]
    [ -0.000318,  -0.000488,  -0.002023,   0.001098]
    [  0.000190,   0.000255,   0.000031,  -0.000071]
```

Both GPUs now hold 260 gradient values.

#### Step 2: reduce-scatter, communicate the gradients

The gradients from the two GPUs have to be averaged. An all-reduce would give every GPU
the whole average. ZeRO-1 uses a **reduce-scatter** instead: each GPU receives the
average of only the slice it owns.

```text
GPU 0 receives  avg_g[0:130]    = (g(A)[0:130]    + g(B)[0:130])    / 2
GPU 1 receives  avg_g[130:260]  = (g(A)[130:260]  + g(B)[130:260])  / 2
```

`W_q` sits at indices 8 to 23, inside GPU 0's slice, so GPU 0 ends up with:

```text
avg_g_q = (g_q(A) + g_q(B)) / 2 =
    [  0.001993,   0.001568,   0.003136,  -0.000581]
    [ -0.002634,  -0.001903,  -0.002763,   0.000228]
    [  0.000671,   0.000254,  -0.000428,   0.000372]
    [ -0.000030,   0.000081,   0.000055,  -0.000019]
```

**GPU 1 does not have `avg_g_q`.** It holds averaged gradients for indices 130 to 259 only.
In the same way GPU 1 holds the averaged gradient of `W_vocab`, and GPU 0 does not.

#### Step 3: optimizer step, update the local slice

Each GPU runs Adam on its own 130 elements, using the optimizer state it stores. This is
the first step, so `m` and `v` start at zero. Take GPU 0 and the element `W_q[0,0]`:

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

bf16 keeps 8 significant bits, so its values near 0.12 are 0.000488 apart, and the weight
the forward pass will use is 0.1191, not 0.119. An update smaller than that spacing would
vanish if it were added to the bf16 weight directly. That is why the optimizer keeps its
own fp32 master copy and steps that.

GPU 0 repeats this for all 130 elements of its slice. GPU 1 does the same for its 130.
Afterwards:

| | Its own slice | The other slice | Optimizer state |
|---|---|---|---|
| GPU 0 | `θ[0:130]` updated | `θ[130:260]` still the old values | `m0`, `v0`, `p0` updated |
| GPU 1 | `θ[130:260]` updated | `θ[0:130]` still the old values | `m1`, `v1`, `p1` updated |

The model is now inconsistent. Each GPU has half new parameters and half old ones.

#### Step 4: all-gather, sync the new parameters

Each GPU sends its freshly updated slice to the other.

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

#### Step 5: end of the step, what lives where

| GPU 0 holds | precision | bytes |
|---|---|---|
| `θ[260]`, the full model | bf16 | 520 |
| `g[260]`, the full local gradient, free after the step | bf16 | 520 |
| `m[0:130]`, momentum | fp32 | 520 |
| `v[0:130]`, variance | fp32 | 520 |
| `p[0:130]`, master weights | fp32 | 520 |
| **total** |  | **2,600** |

| GPU 1 holds | precision | bytes |
|---|---|---|
| `θ[260]`, the full model | bf16 | 520 |
| `g[260]`, the full local gradient, free after the step | bf16 | 520 |
| `m[130:260]`, momentum | fp32 | 520 |
| `v[130:260]`, variance | fp32 | 520 |
| `p[130:260]`, master weights | fp32 | 520 |
| **total** |  | **2,600** |

Standard data parallelism holds 4,160 bytes per GPU.

![ZeRO-1 shards the optimizer state](../assets/diagrams/zero-1.png)

### Communication cost

Count one pass over all 260 parameters as 260 x 2 = 520 bytes on the wire.

| | What moves | Bytes |
|---|---|---|
| Standard all-reduce, no ZeRO | 260 gradient values out and 260 averaged values back | 2 x 260 x 2 = 1,040 |
| ZeRO-1, reduce-scatter | each GPU sends 130 values and receives 130 | 260 x 2 = 520 |
| ZeRO-1, all-gather | each GPU sends 130 values and receives 130 | 260 x 2 = 520 |
| ZeRO-1, total | | 1,040 |

**The communication volume is identical.** A standard all-reduce is already built as a
reduce-scatter followed by an all-gather. ZeRO-1 puts the local optimizer step between
those two halves, so it saves memory without sending anything extra.

### Scaling to a real model: 7B parameters on 8 GPUs

| stage | weights (bf16) | gradients (bf16) | momentum (fp32) | variance (fp32) | master weights (fp32) | total GB per GPU | saved |
|---|---|---|---|---|---|---|---|
| No ZeRO | 14 | 14 | 28 | 28 | 28 | 112 |  |
| ZeRO-1 | 14 | 14 | 3.5 | 3.5 | 3.5 | 38.5 | 65.6% |

ZeRO-1 removes most of the per-GPU memory, which is the optimizer state, with no added
communication. That makes it the cheapest stage to turn on. It is not on by default in
DeepSpeed: the default is stage 0, which shards nothing.

### Summary: the key insight

| | Each GPU stores | Bytes per parameter per GPU |
|---|---|---|
| Standard data parallelism | full parameters, full gradients, full optimizer state | 16 |
| ZeRO-1 | full parameters, full gradients, 1/N of the optimizer state | 4 + 12 / N |

The trick, in order:

1. After backward, a reduce-scatter gives each GPU only its slice of the averaged
   gradient.
2. Each GPU runs Adam on only its slice. That is cheap and local.
3. An all-gather shares the updated parameter slices.
4. Communication is the same as a standard all-reduce, reordered.
5. The saving is (N - 1) / N of the optimizer state.

## Part 2: ZeRO-2

What Part 1 established: the model has 260 parameters, flattened into one vector that is
cut at index 130, and each of the 2 GPUs owns one half. Every parameter costs 16 bytes:
2 for the bf16 weight, 2 for its gradient, 12 for Adam's three fp32 tensors. ZeRO-1 gave
each GPU the optimizer state of only its own half and paid nothing extra for it in
communication. ZeRO-2 starts from the same model, the same weights and the same two
micro-batches.

### Memory accounting: ZeRO-2 against ZeRO-1 and the baseline

The key insight of ZeRO-2 is that **there is no reason to keep the full gradient vector on
every GPU**. A GPU only needs the averaged gradient of the slice it will update. So the
gradients are partitioned too.

Per GPU, for 260 parameters on 2 GPUs, in bytes:

| stage | weights (bf16) | gradients (bf16) | optimizer (fp32) | total per GPU | saved |
|---|---|---|---|---|---|
| No ZeRO | 520 | 520 | 3120 | 4,160 |  |
| ZeRO-1 | 520 | 520 | 1560 | 2,600 | 37.5% |
| ZeRO-2 | 520 | 260 | 1560 | 2,340 | 43.8% |

The extra saving over ZeRO-1 is **260 bytes**: half the gradient storage on each GPU.

### The partition: who owns what

The partition is the same as in ZeRO-1. The flat vector is cut at index 130.

![One flat vector, cut in the middle](../assets/diagrams/zero-walk-vector.png)

"Owns" now covers more.

| | Optimizer state, fp32, as in ZeRO-1 | Averaged gradient, bf16, new in ZeRO-2 |
|---|---|---|
| GPU 0, slice `[0:130]` | `m0[130]`, `v0[130]`, `p0[130]` | `avg_g[0:130]` |
| GPU 1, slice `[130:260]` | `m1[130]`, `v1[130]`, `p1[130]` | `avg_g[130:260]` |

What both GPUs still store in full is the parameters, `θ[260]` in bf16, because the
forward and backward passes need all of them. Nothing else is fully replicated.

### One training step

#### The input

The same two micro-batches as in Part 1: A on GPU 0, B on GPU 1.

```text
micro-batch A, on GPU 0
    [  0.5,  -0.3,   0.8,   0.1]
    [  0.2,   0.7,  -0.1,   0.4]
    [ -0.6,   0.3,   0.5,  -0.2]
```

#### Steps 1 and 2, fused: forward and backward with reduce-scatter

This is the difference from ZeRO-1. ZeRO-1 ran the whole backward pass, stored all 260
local gradients, and then did one reduce-scatter. ZeRO-2 **fuses** the reduce-scatter
into the backward pass. A gradient is reduce-scattered as soon as it is computed, and
the full local copy is discarded at once.

**Forward pass, identical to ZeRO-1.** Each GPU runs the full model on its own batch:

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

**Backward pass, layer by layer, with an immediate reduce-scatter.** Backpropagation
runs in reverse order. Watch what happens to gradient memory.

*Through `W_vocab`*, which is in GPU 1's slice:

- Both GPUs compute their local gradient, shape (4, 8), 32 values.
- It is reduce-scattered immediately. GPU 1 receives `avg_g_vocab = (g_vocab(A) + g_vocab(B)) / 2`.
- GPU 0 receives nothing for `W_vocab` and discards its local copy now.
- Gradient values kept: GPU 0 has 0, GPU 1 has 32.

*Through `W2` and `b2`*, also in GPU 1's slice:

- Both GPUs compute the local gradients, 64 and 4 values.
- GPU 1 receives both averages. GPU 0 discards both.
- Gradient values kept: GPU 0 has 0, GPU 1 has 32 + 64 + 4 = 100.

*Through `W1` and `b1`*, where the cut falls:

- `W1` has 64 elements. Its first 50 are in GPU 0's slice and its last 14 are in GPU 1's.
- Both GPUs compute the local gradients, 64 values for `W1` and 16 for `b1`.
- GPU 0 receives the average of its 50 values of `W1`. GPU 1 receives the average of the
  other 14, and all 16 of `b1`. Each discards the rest.
- Gradient values kept: GPU 0 has 50, GPU 1 has 100 + 14 + 16 = 130. GPU 1's slice is now
  complete.

*Through `γ2`, `β2`, `W_o`, `W_v`, `W_k`, `W_q`, `β1`, `γ1`*, all in GPU 0's slice. For each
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

**End of the backward pass.**

```text
GPU 0   avg_g[0:130]     exactly 130 averaged gradient values, nothing for indices 130 to 259
GPU 1   avg_g[130:260]   exactly 130 averaged gradient values, nothing for indices 0 to 129
```

In ZeRO-1 both GPUs held all 260 gradient values at this point and the reduce-scatter was
still to come.

#### Peak gradient memory, the real win

| | During backward | Peak gradient memory per GPU |
|---|---|---|
| ZeRO-1 | accumulates the full gradient, frees the part it does not own after the reduce-scatter | 260 x 2 = 520 bytes |
| ZeRO-2 | keeps only the gradients of its own slice, the rest is scattered and discarded on the way | 130 x 2 = 260 bytes at the end of backward |

There is a nuance. A GPU holds a tensor's full local gradient for the moment between
computing it and scattering it. Counting that transient, the most GPU 0 ever holds is
130 values, and the most GPU 1 ever holds is 164, for the instant it has all 64 local
gradient values of `W1` on top of the 100 it has already kept. Both are well under ZeRO-1's
260, and in a model with many layers one tensor is a far smaller share of the whole.

#### Step 3: optimizer step, update the local slice

**Identical to ZeRO-1.** Each GPU runs Adam on only its 130-element slice. For GPU 0 and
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

GPU 0 repeats this for all 130 of its elements and GPU 1 for its 130. Afterwards GPU 0 has
new values in `θ[0:130]` and old ones in `θ[130:260]`, and GPU 1 has the opposite.

#### Step 4: all-gather, sync the new parameters

**Identical to ZeRO-1.** Each GPU sends its updated slice to the other, and both hold the
full updated model again.

```text
W_q, updated, on both GPUs =
    [  0.119,   0.339,  -0.211,   0.051]
    [ -0.149,   0.221,   0.111,  -0.081]
    [  0.299,  -0.101,   0.181,   0.269]
    [ -0.049,   0.139,  -0.331,   0.091]
```

#### Step 5: end of the step, what lives where

| GPU 0 holds | precision | bytes |
|---|---|---|
| `θ[260]`, the full model | bf16 | 520 |
| `avg_g[0:130]`, free after the step | bf16 | 260 |
| `m[0:130]`, momentum | fp32 | 520 |
| `v[0:130]`, variance | fp32 | 520 |
| `p[0:130]`, master weights | fp32 | 520 |
| **total** |  | **2,340** |

| GPU 1 holds | precision | bytes |
|---|---|---|
| `θ[260]`, the full model | bf16 | 520 |
| `avg_g[130:260]`, free after the step | bf16 | 260 |
| `m[130:260]`, momentum | fp32 | 520 |
| `v[130:260]`, variance | fp32 | 520 |
| `p[130:260]`, master weights | fp32 | 520 |
| **total** |  | **2,340** |

That is 2,340 bytes per GPU, down from 2,600 in ZeRO-1 and 4,160 without ZeRO.

![ZeRO-2 drops the gradients it does not own](../assets/diagrams/zero-2.png)

### Communication cost

| | What moves | Bytes |
|---|---|---|
| Standard all-reduce, no ZeRO | | 1,040 |
| ZeRO-1, reduce-scatter after backward | 260 x 2 | 520 |
| ZeRO-1, all-gather after the optimizer | 260 x 2 | 520 |
| ZeRO-1, total | | 1,040 |
| ZeRO-2, reduce-scatter during backward, tensor by tensor | 260 x 2, the same total, spread out | 520 |
| ZeRO-2, all-gather after the optimizer | 260 x 2 | 520 |
| ZeRO-2, total | | 1,040 |

**All three have the same communication volume.** The difference is when the
communication happens and how long the data stays in memory. ZeRO-2 spreads the
reduce-scatter through the backward pass, and that lets it give gradient memory back
immediately.

### Side by side: what happens during backward

Gradient values held after each tensor's gradient has been produced and, in ZeRO-2,
scattered:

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

![Gradient values held while the backward pass runs](../assets/diagrams/zero-walk-backward.png)

ZeRO-1 ends the backward pass holding all 260 values, 520 bytes, and only then
reduce-scatters down to 130. ZeRO-2 arrives at 130 values, 260 bytes, with the
reduce-scatter already done.

### Scaling to a real model: 7B parameters on 8 GPUs

| stage | weights (bf16) | gradients (bf16) | momentum (fp32) | variance (fp32) | master weights (fp32) | total GB per GPU | saved |
|---|---|---|---|---|---|---|---|
| No ZeRO | 14 | 14 | 28 | 28 | 28 | 112 |  |
| ZeRO-1 | 14 | 14 | 3.5 | 3.5 | 3.5 | 38.5 | 65.6% |
| ZeRO-2 | 14 | 1.75 | 3.5 | 3.5 | 3.5 | 26.25 | 76.6% |

ZeRO-2 saves a further 12.25 GB per GPU over ZeRO-1, at no extra communication.

### Why not always use ZeRO-2 over ZeRO-1?

There is no real overhead to ZeRO-2 over ZeRO-1 besides implementation complexity, and
ZeRO-2 is usually the better option. The communication volume is identical. What
differs:

| | ZeRO-1 | ZeRO-2 |
|---|---|---|
| Gradient memory | full | partitioned, 1/N |
| When gradients are communicated | one reduce-scatter after the whole backward pass | reduce-scatter during backward, bucket by bucket |
| Implementation | simple, one call | more involved, hooks into autograd |
| Communication volume | identical | identical |
| Optimizer step | identical | identical |
| All-gather | identical | identical |

The fused reduce-scatter has to hook into the autograd engine and fire for each bucket
of gradients as it becomes ready. Frameworks such as DeepSpeed do this for you.

### Summary: the one change from ZeRO-1 to ZeRO-2

| | ZeRO-1 | ZeRO-2 |
|---|---|---|
| Backward pass | computes all gradients, stores the full `g[260]` | computes gradients and reduce-scatters them as it goes, only ever keeps `g[130]` |
| Reduce-scatter | a separate step after backward | inside backward |
| Optimizer step | Adam on the local 130 elements | the same |
| All-gather | share the updated parameters | the same |
| Bytes per GPU | 2P + 2P + 12P/N | 2P + 2P/N + 12P/N |

The gradient term, 2P becoming 2P/N, is the only change.

```text
tiny model, P = 260, N = 2
    ZeRO-1   520 + 520 + 1560 = 2,600 bytes
    ZeRO-2   520 + 260 + 1560 = 2,340 bytes     260 bytes saved, the gradient partition

7B parameters on 8 GPUs
    ZeRO-1   14 + 14 + 10.5 = 38.5 GB
    ZeRO-2   14 + 1.75 + 10.5 = 26.25 GB    12.25 GB saved per GPU
```

The step to ZeRO-3 is now natural. If gradients can be partitioned, why not the
parameters themselves? That removes the remaining 2P term, at the price of extra
all-gathers during the forward pass.

## Part 3: ZeRO-3, also known as FSDP

What Parts 1 and 2 established: the model has 260 parameters in one flat vector cut at
index 130, one half per GPU. Each parameter costs 2 bytes as a bf16 weight, 2 as a
gradient and 12 as optimizer state. ZeRO-1 sharded the optimizer state. ZeRO-2 also
sharded the gradients, by reduce-scattering each one during the backward pass. Both left
a full copy of the weights on every GPU, and both communicate exactly as much as a plain
all-reduce.

ZeRO-3 is also known as **FSDP, fully sharded data parallelism**. Along with the
optimizer state and the gradients, it **shards the model parameters themselves**. There
is no full replica of the model anywhere.

### Memory accounting: ZeRO-3 against everything before it

No GPU holds a full copy of the model at rest.

Per GPU, for 260 parameters on 2 GPUs, in bytes:

| stage | weights (bf16) | gradients (bf16) | optimizer (fp32) | total per GPU | saved |
|---|---|---|---|---|---|
| No ZeRO | 520 | 520 | 3120 | 4,160 |  |
| ZeRO-1 | 520 | 520 | 1560 | 2,600 | 37.5% |
| ZeRO-2 | 520 | 260 | 1560 | 2,340 | 43.8% |
| ZeRO-3 | 260 | 260 | 1560 | 2,080 | 50.0% |

Memory is cut in half against the baseline, and **every term** now scales as 1/N with more
GPUs.

![What one GPU holds at each stage](../assets/diagrams/zero-walk-holdings.png)

### The partition: who owns what, at rest

The same flat partition, and now the parameters are sharded by it too.

![One flat vector, cut in the middle](../assets/diagrams/zero-walk-vector.png)

"Owns" now means everything: parameters, gradients and optimizer state.

```text
GPU 0 stores at rest
    θ0[130]   parameter shard, bf16     260 bytes
    m0[130]   first moments, fp32       520 bytes
    v0[130]   second moments, fp32      520 bytes
    p0[130]   master weights, fp32      520 bytes
                                      1,820 bytes

GPU 1 stores at rest
    θ1[130]   parameter shard, bf16     260 bytes
    m1, v1, p1, fp32                 1,560 bytes
                                      1,820 bytes
```

**Neither GPU can run the model alone.** Each holds half the parameters. In ZeRO-1 and
ZeRO-2 every GPU had all of them.

What GPU 0's parameter shard, indices 0 to 129, contains:

| Tensor | Values held by GPU 0 |
|---|---|
| `γ1`, `β1` | 4 + 4 |
| `W_q`, `W_k`, `W_v`, `W_o` | 16 + 16 + 16 + 16 |
| `γ2`, `β2` | 4 + 4 |
| `W1`, rows 0 to 2 in full | 48 |
| `W1`, the first 2 values of row 3 | 2 |
| **Total** | **130** |

GPU 0 does not have the other 14 values of `W1`, or `b1`, `W2`, `b2` and `W_vocab`. GPU 1 has
those.

### One training step

#### The input

The same two micro-batches: A on GPU 0, B on GPU 1.

```text
micro-batch A, on GPU 0
    [  0.5,  -0.3,   0.8,   0.1]
    [  0.2,   0.7,  -0.1,   0.4]
    [ -0.6,   0.3,   0.5,  -0.2]
```

#### Step 1: forward pass, layer by layer, with gather and flush

**This is the new cost of ZeRO-3.** Before a GPU can compute a layer it must all-gather
that layer's full parameters from all GPUs. It computes, and then it **flushes** the
gathered parameters immediately.

![ZeRO-3 borrows a layer, uses it, and gives it back](../assets/diagrams/zero-walk-gather.png)

The model is grouped into five layers for this gather, compute, flush pattern:

| layer | tensors | weights | GPU 0 owns | GPU 1 owns | gathered bytes |
|---|---|---|---|---|---|
| LN1 | `γ1`, `β1` | 8 | 8 | 0 | 16 |
| Attention | `W_q`, `W_k`, `W_v`, `W_o` | 64 | 64 | 0 | 128 |
| LN2 | `γ2`, `β2` | 8 | 8 | 0 | 16 |
| FFN | `W1`, `b1`, `W2`, `b2` | 148 | 50 | 98 | 296 |
| Output | `W_vocab` | 32 | 0 | 32 | 64 |

A gathered layer is a buffer of its own, next to the shard a GPU owns, so its bytes are
extra on both GPUs, even on the one that owns the values.

**Layer 0, LN1.**

- *Gather.* All-gather `γ1` and `β1`. They sit in GPU 0's shard and GPU 1 has none of them.
  Afterwards both GPUs temporarily hold `γ1 = [  1.0,   1.0,   1.0,   1.0]` and `β1 = [  0.0,   0.0,   0.0,   0.0]`.
  Temporary cost: 8 x 2 = 16 bytes per GPU.
- *Compute.* `x1 = γ1 * (x0 - μ) / σ + β1`. For token 0 of micro-batch A, `μ = 0.275` and
  `σ = 0.4146`, so `x1[0] = [  0.543,  -1.387,   1.266,  -0.422]`. The arithmetic is the same as in ZeRO-1
  and ZeRO-2.
- *Flush.* Both GPUs free the gathered buffer. GPU 0 still has `γ1` and `β1` in its shard.
  Memory returns to its resting level.

**Layer 1, attention.**

- *Gather.* All-gather `W_q`, `W_k`, `W_v`, `W_o`. All four are in GPU 0's shard. Afterwards
  both GPUs temporarily hold all 64 values: 64 x 2 = 128 bytes per GPU.
- *Compute.* Full attention, on each GPU independently, on its own micro-batch:
  `Q = x1 @ W_q`, `K = x1 @ W_k`, `V = x1 @ W_v`, each (3, 4). For token 0 on GPU 0,
  `Q[0] = [  0.674,  -0.306,   0.101,   0.442]`. Split into heads, take `A0 = softmax(Q0 @ K0.T / sqrt(2))`, and
  form `x_attn = concat(A0 @ V0, A1 @ V1) @ W_o`, shape (3, 4).
- *Flush.* Both GPUs free the 128 gathered bytes.

**Layer 2, LN2.**

- *Gather.* All-gather `γ2` and `β2`: 8 values, 16 bytes temporarily.
- *Compute.* `x_res1 = x0 + x_attn`, then `x2 = LN2(x_res1)`, both (3, 4).
- *Flush.* Free the gathered `γ2` and `β2`.

**Layer 3, the FFN.**

- *Gather.* All-gather `W1`, `b1`, `W2`, `b2`. This is the big layer: 148 values.
  GPU 0 owns 50 of them, the first part of `W1`. GPU 1 owns the other 98. Afterwards both
  GPUs temporarily hold all 148: 148 x 2 = 296 bytes per GPU.
- **This is the peak.** Each GPU holds its 130-element shard, 260 bytes, plus the full FFN
  parameters, 296 bytes, plus the activations of the layers before it.
- *Compute.* `x_ffn = ReLU(x2 @ W1 + b1) @ W2 + b2`, where (3, 4) x (4, 16) = (3, 16) and
  (3, 16) x (16, 4) = (3, 4). Then `x_final = x_res1 + x_ffn`.
- *Flush.* Both GPUs free the gathered FFN parameters and are back to their 130-element
  shard.

**Layer 4, the output head.**

- *Gather.* All-gather `W_vocab`: 32 values, 64 bytes temporarily.
- *Compute.* `logits = x_final @ W_vocab`, (3, 4) x (4, 8) = (3, 8). Then the softmax and the
  cross-entropy loss, a scalar: 1.9905 on GPU 0 and 2.0825 on GPU 1, the same values
  as under ZeRO-1 and ZeRO-2, because the arithmetic has not changed.
- *Flush.* Free the gathered `W_vocab`.

**The forward pass is complete.** Its all-gathers:

| layer | all-gather, weights |
|---|---|
| LN1 | 8 x 2 = 16 B |
| Attention | 64 x 2 = 128 B |
| LN2 | 8 x 2 = 16 B |
| FFN | 148 x 2 = 296 B |
| Output | 32 x 2 = 64 B |

**Total: 260 x 2 = 520 bytes. This communication is new.** ZeRO-1 and ZeRO-2 send nothing
during the forward pass.

#### Step 2: backward pass, layer by layer, in reverse

The backward pass mirrors the forward. For each layer, last to first, the parameters
must be gathered again, because they were flushed. The gradients are computed, the
parameters are flushed again, and the gradients are reduce-scattered as in ZeRO-2.

**Backward through layer 4, the output head.**

- *Gather.* All-gather `W_vocab` again: 64 bytes temporarily.
- *Backward.* GPU 0 computes `g_vocab(A)` and GPU 1 computes `g_vocab(B)`, each (4, 8), 32
  values.
- *Flush and reduce-scatter.* The gathered `W_vocab` is freed. The gradients are
  reduce-scattered: GPU 1 keeps `avg_g_vocab`, because `W_vocab` is in its slice, and GPU 0
  discards its copy.

**Backward through layer 3, the FFN.**

- *Gather.* All-gather `W1`, `b1`, `W2`, `b2` again: 296 bytes temporarily. This is the peak
  again.
- *Backward.* Both GPUs compute local gradients: 64 values for `W1`, 16 for `b1`, 64 for
  `W2`, 4 for `b2`.
- *Flush and reduce-scatter.* The full FFN parameters are freed. GPU 0 keeps the averaged
  gradient of its 50 values of `W1`. GPU 1 keeps the rest of `W1`, and `b1`, `W2`, `b2`. What a
  GPU does not own it discards.

**Backward through layer 2, LN2.** Gather `γ2` and `β2`, 16 bytes temporarily. Backpropagate
through LN2. Flush the parameters and reduce-scatter the gradients.

**Backward through layer 1, attention.**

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

- *Flush and reduce-scatter.* The gathered parameters are freed. GPU 0 receives `avg_g_q`,
  `avg_g_k`, `avg_g_v` and `avg_g_o`, all in its slice. GPU 1 discards every attention
  gradient.

```text
avg_g_q = (g_q(A) + g_q(B)) / 2 =
    [  0.001993,   0.001568,   0.003136,  -0.000581]
    [ -0.002634,  -0.001903,  -0.002763,   0.000228]
    [  0.000671,   0.000254,  -0.000428,   0.000372]
    [ -0.000030,   0.000081,   0.000055,  -0.000019]
```

**Backward through layer 0, LN1.** Gather `γ1` and `β1`, 16 bytes temporarily. Backpropagate
through LN1. Flush the parameters and reduce-scatter the gradients.

**The backward pass is complete.** Its communication:

| layer | all-gather, weights | reduce-scatter, gradients |
|---|---|---|
| Output | 32 x 2 = 64 B | 32 x 2 = 64 B |
| FFN | 148 x 2 = 296 B | 148 x 2 = 296 B |
| LN2 | 8 x 2 = 16 B | 8 x 2 = 16 B |
| Attention | 64 x 2 = 128 B | 64 x 2 = 128 B |
| LN1 | 8 x 2 = 16 B | 8 x 2 = 16 B |

**Totals: 520 bytes of all-gather, which is new, and 520 bytes of reduce-scatter, which is the
same as ZeRO-2.**

#### Step 3: optimizer step, update the local slice

**Identical to ZeRO-1 and ZeRO-2.** Each GPU runs Adam on only its 130-element slice. For
GPU 0 and `W_q[0,0]`, at the first step:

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

GPU 0 repeats this for all 130 of its elements and GPU 1 for its 130.

#### Step 4: no all-gather

**This is the other difference from ZeRO-1 and ZeRO-2.** There is no all-gather after the
optimizer step.

In ZeRO-1 and ZeRO-2 the all-gather rebuilt the full parameter set on every GPU. ZeRO-3
does not bother. Each GPU keeps its updated shard, and the full parameters are gathered
on demand at the start of the next forward pass, layer by layer.

```text
after the optimizer step
    GPU 0   new θ[0:130]     bf16, updated, and that is all it keeps
    GPU 1   new θ[130:260]   bf16, updated, and that is all it keeps

no communication here. The model stays sharded.
```

#### Step 5: end of the step, what lives where

| GPU 0 holds | precision | bytes |
|---|---|---|
| `θ[0:130]`, this GPU's shard | bf16 | 260 |
| `m[0:130]`, momentum | fp32 | 520 |
| `v[0:130]`, variance | fp32 | 520 |
| `p[0:130]`, master weights | fp32 | 520 |
| **total** |  | **1,820** |

| GPU 1 holds | precision | bytes |
|---|---|---|
| `θ[130:260]`, this GPU's shard | bf16 | 260 |
| `m[130:260]`, momentum | fp32 | 520 |
| `v[130:260]`, variance | fp32 | 520 |
| `p[130:260]`, master weights | fp32 | 520 |
| **total** |  | **1,820** |

That is 1,820 bytes at rest, against 2,340 in ZeRO-2, 2,600 in ZeRO-1 and 4,160 without ZeRO.
No gradients are stored at rest, because they are freed after the optimizer step. With
the gradient shard that exists during a step the figure is 2,080. There is no full
parameter replica, only shards.

![ZeRO-3 borrows each layer then gives it back](../assets/diagrams/zero-3.png)

![ZeRO-3, one layer at a time](../assets/diagrams/zero-3.gif)

### Communication cost: the price of ZeRO-3

Bytes per step:

| stage | forward pass | backward, all-gather weights | backward, gradients | after the optimizer | total bytes |
|---|---|---|---|---|---|
| No ZeRO | 0 | 0 | 1040 | 0 | 1,040 |
| ZeRO-1 | 0 | 0 | 520 | 520 | 1,040 |
| ZeRO-2 | 0 | 0 | 520 | 520 | 1,040 |
| ZeRO-3 | 520 | 520 | 520 | 0 | 1,560 |

Without ZeRO the gradients travel as one all-reduce, which is a reduce-scatter and an
all-gather back to back, so its two passes are both counted under the backward pass.

![What each stage sends in one step](../assets/diagrams/zero-walk-comm.png)

**ZeRO-3 trades 50% more communication for the ability to partition the parameters.** The
parameters are gathered twice, once going forward and once going backward, in place of
the single all-gather that ZeRO-1 and ZeRO-2 do after the optimizer. Dropping that
post-optimizer all-gather recovers part of the cost. The net is one extra all-gather of
all the parameters per step.

### Prefetching: how ZeRO-3 hides the communication cost

The all-gathers of the forward and backward passes can be **overlapped with
computation**. While a layer is being computed, the network is already gathering the
next one.

![Prefetching gathers the next layer while this one computes](../assets/diagrams/zero-walk-prefetch.png)

The backward pass does the same in the other direction: while one layer is being
differentiated, the layer before it is gathered.

![The backward pass prefetches in the other direction](../assets/diagrams/zero-walk-prefetch-backward.png)

Prefetching works for as long as gathering a layer takes no longer than computing the
one before it. An all-gather gets slower as the data-parallel group grows, and compute
per layer does not, so past some group size the gather can no longer hide behind the
compute and the overlap breaks down. Where that happens depends on the model and the
network. It needs measurement on the cluster in question.

![ZeRO-3 pays for its memory in network time](../assets/diagrams/zero-overlap.png)

### Frame by frame: memory during the forward pass

Weight bytes on GPU 0. ZeRO-2 has every parameter in memory the whole time. ZeRO-3 has
its shard, plus whichever layer it has gathered.

| moment | ZeRO-2 weight bytes | ZeRO-3 shard | ZeRO-3 gathered layer | ZeRO-3 weight bytes |
|---|---|---|---|---|
| at rest | 520 | 260 | 0 | 260 |
| computing LN1 | 520 | 260 | 16 | 276 |
| computing Attention | 520 | 260 | 128 | 388 |
| computing LN2 | 520 | 260 | 16 | 276 |
| computing FFN | 520 | 260 | 296 | 556 |
| computing Output | 520 | 260 | 64 | 324 |
| after | 520 | 260 | 0 | 260 |

![Weight bytes on one GPU during a forward pass](../assets/diagrams/zero-walk-forward-bytes.png)

At rest, with the optimizer state added, that is 520 + 1,560 = 2,080 bytes for ZeRO-2 and
260 + 1,560 = 1,820 for ZeRO-3.

**The key insight.** While the largest layer is gathered, ZeRO-3 holds 260 + 296 = 556 bytes
of weights, which is briefly more than ZeRO-2's 520. That happens here because this model
has only 2 GPUs and one layer, the FFN, that holds 57% of all the parameters. In
general the peak is the shard, P/N, plus the largest single layer, and for a model with
many layers on many GPUs that is a small fraction of P. Everywhere else in the pass
ZeRO-3 holds far less, because only one layer's full parameters exist at a time.

### Scaling to a real model: 7B parameters on 8 GPUs

| stage | weights (bf16) | gradients (bf16) | momentum (fp32) | variance (fp32) | master weights (fp32) | total GB per GPU | saved |
|---|---|---|---|---|---|---|---|
| No ZeRO | 14 | 14 | 28 | 28 | 28 | 112 |  |
| ZeRO-1 | 14 | 14 | 3.5 | 3.5 | 3.5 | 38.5 | 65.6% |
| ZeRO-2 | 14 | 1.75 | 3.5 | 3.5 | 3.5 | 26.25 | 76.6% |
| ZeRO-3 | 1.75 | 1.75 | 3.5 | 3.5 | 3.5 | 14 | 87.5% |

Communication, relative to a plain all-reduce: 1x for no ZeRO, ZeRO-1 and ZeRO-2, and
1.5x for ZeRO-3.

**14 GB per GPU** of model state, for a model that needed 112 GB per GPU. That figure
is the model state only. Activations come on top, and they depend on the batch size and
the sequence length, so it does not by itself say the job fits on a 16 GB card.

The temporary peak in parameter memory is the shard, 1.75 GB, plus the largest layer
gathered in full. If the model were 32 equal blocks, one block would be 7B / 32 = 0.22B
parameters, or 0.44 GB in bf16.

### Summary: the full ZeRO progression

| | Parameters | Gradients | Optimizer state | Communication |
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
ZeRO-3     2,080 bytes    parameters sharded too
ZeRO-3     1,820 bytes    at rest, with no gradients: a shard and its optimizer state
```

![ZeRO removes the copies one state at a time](../assets/diagrams/zero-memory.png)

#### The tradeoff

ZeRO-3 gives you:

- 16P/N memory, which scales linearly with the number of GPUs.
- The ability to train a model whose state does not fit in one GPU's memory at all.
- No full replica of the model anywhere.

ZeRO-3 costs you:

- 1.5x the communication, from the all-gathers in the forward and backward passes.
- Implementation complexity: gather, compute and flush for every layer.
- Sensitivity to the size of the data-parallel group, because prefetching stops hiding
  the gathers once they take longer than a layer's compute.

#### When to use which

```mermaid
flowchart TD
    A[Do the weights fit on one GPU?] -- no --> Z3[ZeRO-3 or FSDP]
    A -- yes --> B[Is memory tight?]
    B -- no --> Z1[ZeRO-1, the simplest]
    B -- yes --> Z2[ZeRO-2, the gradient saving is free]
```

- **The model fits in GPU memory comfortably.** ZeRO-1. It is the simplest, and it adds no
  communication.
- **Memory is tight but the weights fit.** ZeRO-2. The gradient saving costs nothing.
- **The weights do not fit on a single GPU.** ZeRO-3, or FSDP. It is the only option here.
