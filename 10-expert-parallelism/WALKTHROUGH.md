# Expert parallelism with actual numbers

A mixture of experts (MoE) layer replaces the one feed-forward network of a transformer
block with several smaller ones, called **experts**. A small **router** sends each token
to a few of them. Expert parallelism puts the experts on different GPUs, so a token
often has to travel to its expert and the answer has to travel back. This page follows
4 tokens and 4 experts on 2 GPUs through one layer, with every
number written out. The layer split across the 2 GPUs gives the same output as
the layer computed in one place, to within 1e-12. The price is two exchanges of
32 bytes per GPU in this example. For a layer the size of Mixtral 8x7B's the
same exchanges, sent over InfiniBand, take about 22 times as long as the
experts take to compute.

A hospital is a fair picture of the layer. A receptionist (the router) sends each
patient (a token) to the two specialists (experts) best suited to the case, and some of
those specialists work in the other building (the other GPU). Every number on this page
is computed, and the split layer is checked against the unsplit one before the page is
written.
[`01_mixture_of_experts_from_scratch.ipynb`](01_mixture_of_experts_from_scratch.ipynb) runs the same steps on real GPUs at real sizes.

Two words recur. A **visit** is one token going to one expert, so 4 tokens with
2 experts each make 8 visits. A **share** is the weight the router
gives a chosen expert when the answers are added up. The two shares of a token sum to 1.

## The model in numbers

The model is small enough for every value to be checked by hand. The table lists its
configuration.

| | |
|---|---|
| Vocabulary size | 8 |
| Sequence length | 4 tokens, 2 per GPU |
| Numbers per token (hidden size) | 4 |
| Attention heads | 2, each 2 numbers wide |
| Experts | 4 |
| Experts chosen per token (top-k) | 2 |
| Inner width of an expert | 8 |
| GPUs | 2 |
| How the work is split | Data parallelism together with expert parallelism |

An expert widens a token from 4 numbers to 8 and narrows it back, so
its expansion ratio is 8 / 4 = 2x. In a layer the
size of Mixtral 8x7B's the same ratio is 14,336 / 4,096 =
3.5x. The structure is identical and only the sizes differ.

## Two GPUs, two kinds of split

Each GPU holds its own part of the tokens and its own part of the experts. The tokens
are split by data parallelism: GPU 0 holds T0 and T1, and GPU 1 holds T2 and T3. The
experts are split by expert parallelism: GPU 0 holds E0 and E1, and GPU 1 holds E2 and
E3. Figure 1 draws the layout, and the table under it lists what each GPU holds.

![Two GPUs, each with half the tokens and half the experts](../assets/diagrams/ep-layout.svg)

<sub><b>Figure 1.</b> Two GPUs under data parallelism and expert parallelism together. Each GPU holds two of the four tokens, a copy of attention, a copy of the router and two of the four experts. The amber double arrow is the all-to-all, the one step where tokens and answers move between the GPUs.</sub>

| | GPU 0 | GPU 1 |
|---|---|---|
| Tokens | T0, T1 | T2, T3 |
| Embedding table | a copy, 8 x 4 | a copy, 8 x 4 |
| Attention | a copy, runs on T0 and T1 only | a copy, runs on T2 and T3 only |
| Router | a copy, routes T0 and T1 | a copy, routes T2 and T3 |
| Experts | E0, E1 | E2, E3 |
| Expert weights | 2 x 64 = 128 numbers | 2 x 64 = 128 numbers |

One expert has two matrices, 4 x 8 and 8 x 4, which is
32 + 32 = 64 numbers.

The data split is what makes the exchange run both ways. With expert parallelism alone,
every token starts on one GPU and travels in one direction. With both splits, GPU 0 has
tokens that need experts on GPU 1, and GPU 1 has tokens that need experts on GPU 0.
Every GPU is a sender and a receiver in the same exchange. An exchange in which every
GPU sends a different message to every other GPU is called an **all-to-all**.

## The weights

The layer has one router and 4 experts, and their weights are fixed for the
whole page. Attention uses identity matrices for its four weight matrices, so it needs
no listing.

### The router

The router is a 4 x 4 matrix with one column per expert, in the
order E0 to E3. Both GPUs hold the same copy.

```text
    [ 0.5, -0.3,  0.8, -0.1]
    [-0.2,  0.7, -0.4,  0.9]
    [ 0.3,  0.2,  0.5, -0.6]
    [-0.8,  0.4, -0.2,  0.3]
```

### The four experts

Each expert has a first matrix of 4 rows and 8 columns and a second
matrix of 8 rows and 4 columns. The listings print the second matrix
in two halves, rows 0 to 3 on the left and rows 4 to
7 on the right.

**Expert 0, on GPU 0:**

```text
first matrix, 4 x 8
    [ 0.6, -0.4,  0.3,  0.2, -0.1,  0.5, -0.3,  0.4]
    [-0.3,  0.7, -0.2,  0.5,  0.4, -0.2,  0.6, -0.1]
    [ 0.2, -0.3,  0.8, -0.1,  0.3,  0.4, -0.5,  0.2]
    [-0.4,  0.1, -0.3,  0.7,  0.2, -0.6,  0.3,  0.5]

second matrix, 8 x 4
[ 0.3, -0.2,  0.4, -0.1]      [ 0.1,  0.4, -0.2,  0.3]
[-0.1,  0.5, -0.3,  0.2]      [-0.3,  0.2, -0.1,  0.5]
[ 0.4, -0.1,  0.2, -0.4]      [ 0.5, -0.3,  0.3, -0.2]
[-0.2,  0.3,  0.5, -0.1]      [-0.2,  0.1,  0.4, -0.3]
```

**Expert 1, on GPU 0:**

```text
first matrix, 4 x 8
    [ 0.4,  0.5, -0.3,  0.1, -0.2,  0.6,  0.2, -0.4]
    [-0.5,  0.3,  0.6, -0.4,  0.3, -0.1,  0.4,  0.2]
    [ 0.3, -0.2,  0.4,  0.5, -0.3,  0.2, -0.1,  0.6]
    [-0.1,  0.4, -0.5,  0.3,  0.6, -0.4,  0.5, -0.3]

second matrix, 8 x 4
[ 0.2,  0.4, -0.1,  0.3]      [ 0.3, -0.1,  0.4, -0.3]
[-0.3,  0.1,  0.5, -0.2]      [ 0.1,  0.3, -0.4,  0.2]
[ 0.4, -0.2,  0.3,  0.1]      [-0.2,  0.4,  0.1, -0.1]
[-0.1,  0.5, -0.2,  0.4]      [ 0.5, -0.3,  0.2,  0.4]
```

**Expert 2, on GPU 1:**

```text
first matrix, 4 x 8
    [-0.2,  0.6,  0.4, -0.3,  0.5,  0.1, -0.4,  0.3]
    [ 0.5, -0.4, -0.1,  0.6, -0.2,  0.4,  0.3, -0.5]
    [ 0.1,  0.3, -0.5,  0.4,  0.6, -0.3,  0.2,  0.4]
    [-0.4,  0.2,  0.6, -0.1, -0.3,  0.5,  0.1, -0.2]

second matrix, 8 x 4
[ 0.4, -0.3,  0.2,  0.1]      [-0.4,  0.2,  0.1, -0.3]
[-0.2,  0.5,  0.3, -0.4]      [ 0.5,  0.1, -0.2,  0.4]
[ 0.3, -0.1,  0.5,  0.2]      [ 0.2, -0.4,  0.4, -0.1]
[ 0.1,  0.4, -0.3,  0.5]      [-0.1,  0.3, -0.5,  0.2]
```

**Expert 3, on GPU 1:**

```text
first matrix, 4 x 8
    [ 0.3, -0.1,  0.5,  0.4, -0.6,  0.2,  0.1, -0.3]
    [-0.4,  0.6, -0.2,  0.1,  0.4, -0.5,  0.3,  0.2]
    [ 0.2,  0.4,  0.3, -0.5,  0.1,  0.6, -0.2, -0.1]
    [-0.5,  0.2, -0.4,  0.6,  0.3, -0.1,  0.5,  0.4]

second matrix, 8 x 4
[ 0.1,  0.5, -0.3,  0.4]      [-0.2,  0.4,  0.1,  0.5]
[-0.4,  0.2,  0.5, -0.1]      [ 0.4, -0.5,  0.3, -0.3]
[ 0.3, -0.1,  0.4, -0.2]      [-0.1,  0.2, -0.4,  0.6]
[ 0.5,  0.3, -0.2,  0.1]      [ 0.3,  0.1,  0.2, -0.5]
```

## Before the experts

Each GPU runs the first five steps of the block on its own two tokens, with no
communication. These steps are the same as in any transformer, so this page describes
them in words and starts its arithmetic from their result.

1. **Embedding:** each token id picks its row of the embedding table. Call the result X.
2. **First layer norm:** each token's 4 numbers are shifted to a mean of 0 and
   scaled to a spread of 1.
3. **Attention:** each GPU attends only among its own 2 tokens.
4. **Residual:** the attention output is added to X. Call the sum Y.
5. **Second layer norm:** Z = LN(Y). Z is what the router and the experts read.

This page takes Y as its starting point. The listing gives Y for each token, the mean
and the spread (the standard deviation) of its 4 numbers, and the resulting
Z = (Y - mean) / spread.

```text
T0   Y      = [-1.240,  1.866, -1.214,  1.387]
     mean   = 0.200      spread = 1.437
     Z      = [-1.002,  1.160, -0.984,  0.826]

T1   Y      = [ 0.613, -2.030,  0.424,  1.594]
     mean   = 0.150      spread = 1.335
     Z      = [ 0.347, -1.633,  0.205,  1.082]

T2   Y      = [ 1.155, -1.549,  1.746, -0.553]
     mean   = 0.200      spread = 1.316
     Z      = [ 0.726, -1.329,  1.175, -0.572]

T3   Y      = [-1.911,  1.513, -0.686,  1.187]
     mean   = 0.026      spread = 1.398
     Z      = [-1.385,  1.064, -0.509,  0.831]
```

Each GPU now holds the Z rows of its own tokens, and every later step reads them.

```text
GPU 0 holds
    Z[T0] = [-1.002,  1.160, -0.984,  0.826]
    Z[T1] = [ 0.347, -1.633,  0.205,  1.082]
GPU 1 holds
    Z[T2] = [ 0.726, -1.329,  1.175, -0.572]
    Z[T3] = [-1.385,  1.064, -0.509,  0.831]
```

## The router

The router turns each token into one score per expert and keeps the 2 highest.
A score is the token's Z row multiplied by that expert's column of the router matrix.
Both GPUs hold a copy of the router, so each GPU routes its own tokens and nothing
crosses the network in this step. The listings show values rounded to three places
while the computation carries full precision, so a last digit can differ by one from
the sum of the rounded terms.

### Scores on GPU 0

GPU 0 scores T0 and T1 against all 4 experts.

```text
T0 on GPU 0     Z = [-1.002,  1.160, -0.984,  0.826]

E0 = (-1.002) x 0.5 + 1.160 x (-0.2) + (-0.984) x 0.3 + 0.826 x (-0.8)
   = (-0.501) + (-0.232) + (-0.295) + (-0.661) = -1.689

E1 = (-1.002) x (-0.3) + 1.160 x 0.7 + (-0.984) x 0.2 + 0.826 x 0.4
   = 0.301 + 0.812 + (-0.197) + 0.331 = 1.246

E2 = (-1.002) x 0.8 + 1.160 x (-0.4) + (-0.984) x 0.5 + 0.826 x (-0.2)
   = (-0.802) + (-0.464) + (-0.492) + (-0.165) = -1.923

E3 = (-1.002) x (-0.1) + 1.160 x 0.9 + (-0.984) x (-0.6) + 0.826 x 0.3
   = 0.100 + 1.044 + 0.590 + 0.248 = 1.982

scores of T0 = [-1.689,  1.246, -1.923,  1.982]
two highest: E3 (1.982), E1 (1.246)
```

```text
T1 on GPU 0     Z = [ 0.347, -1.633,  0.205,  1.082]

E0 = 0.347 x 0.5 + (-1.633) x (-0.2) + 0.205 x 0.3 + 1.082 x (-0.8)
   = 0.173 + 0.327 + 0.062 + (-0.865) = -0.304

E1 = 0.347 x (-0.3) + (-1.633) x 0.7 + 0.205 x 0.2 + 1.082 x 0.4
   = (-0.104) + (-1.143) + 0.041 + 0.433 = -0.774

E2 = 0.347 x 0.8 + (-1.633) x (-0.4) + 0.205 x 0.5 + 1.082 x (-0.2)
   = 0.277 + 0.653 + 0.103 + (-0.216) = 0.817

E3 = 0.347 x (-0.1) + (-1.633) x 0.9 + 0.205 x (-0.6) + 1.082 x 0.3
   = (-0.035) + (-1.470) + (-0.123) + 0.324 = -1.303

scores of T1 = [-0.304, -0.774,  0.817, -1.303]
two highest: E2 (0.817), E0 (-0.304)
```

### Scores on GPU 1

GPU 1 does the same for T2 and T3 at the same time.

```text
T2 on GPU 1     Z = [ 0.726, -1.329,  1.175, -0.572]

E0 = 0.726 x 0.5 + (-1.329) x (-0.2) + 1.175 x 0.3 + (-0.572) x (-0.8)
   = 0.363 + 0.266 + 0.352 + 0.458 = 1.439

E1 = 0.726 x (-0.3) + (-1.329) x 0.7 + 1.175 x 0.2 + (-0.572) x 0.4
   = (-0.218) + (-0.930) + 0.235 + (-0.229) = -1.142

E2 = 0.726 x 0.8 + (-1.329) x (-0.4) + 1.175 x 0.5 + (-0.572) x (-0.2)
   = 0.581 + 0.532 + 0.587 + 0.114 = 1.814

E3 = 0.726 x (-0.1) + (-1.329) x 0.9 + 1.175 x (-0.6) + (-0.572) x 0.3
   = (-0.073) + (-1.196) + (-0.705) + (-0.172) = -2.145

scores of T2 = [ 1.439, -1.142,  1.814, -2.145]
two highest: E2 (1.814), E0 (1.439)
```

```text
T3 on GPU 1     Z = [-1.385,  1.064, -0.509,  0.831]

E0 = (-1.385) x 0.5 + 1.064 x (-0.2) + (-0.509) x 0.3 + 0.831 x (-0.8)
   = (-0.693) + (-0.213) + (-0.153) + (-0.665) = -1.723

E1 = (-1.385) x (-0.3) + 1.064 x 0.7 + (-0.509) x 0.2 + 0.831 x 0.4
   = 0.416 + 0.745 + (-0.102) + 0.332 = 1.391

E2 = (-1.385) x 0.8 + 1.064 x (-0.4) + (-0.509) x 0.5 + 0.831 x (-0.2)
   = (-1.108) + (-0.426) + (-0.255) + (-0.166) = -1.954

E3 = (-1.385) x (-0.1) + 1.064 x 0.9 + (-0.509) x (-0.6) + 0.831 x 0.3
   = 0.139 + 0.957 + 0.305 + 0.249 = 1.651

scores of T3 = [-1.723,  1.391, -1.954,  1.651]
two highest: E3 (1.651), E1 (1.391)
```

### All sixteen scores

The listing collects the scores, one row per token and one column per expert.

```text
              E0      E1      E2      E3
T0     [-1.689,  1.246, -1.923,  1.982]    GPU 0
T1     [-0.304, -0.774,  0.817, -1.303]    GPU 0
T2     [ 1.439, -1.142,  1.814, -2.145]    GPU 1
T3     [-1.723,  1.391, -1.954,  1.651]    GPU 1
```

### The top two experts

Each token keeps its 2 highest scores and drops the rest. The table gives the
chosen experts and their scores.

| Token | First expert | Score | Second expert | Score |
|---|---|---|---|---|
| T0 | E3 | 1.982 | E1 | 1.246 |
| T1 | E2 | 0.817 | E0 | -0.304 |
| T2 | E2 | 1.814 | E0 | 1.439 |
| T3 | E3 | 1.651 | E1 | 1.391 |

### The shares

A token's shares come from a softmax over its 2 chosen scores only. The scores
of the experts it did not choose play no part.

```text
share(token, expert) = e^score(token, expert) / sum of e^score over the token's 2 chosen experts
```

```text
T0, experts E3 and E1
    e^1.982 = 7.259     e^1.246 = 3.477     sum = 10.736
    share of E3 = 7.259 / 10.736 = 0.676
    share of E1 = 3.477 / 10.736 = 0.324

T1, experts E2 and E0
    e^0.817 = 2.263     e^(-0.304) = 0.738     sum = 3.002
    share of E2 = 2.263 / 3.002 = 0.754
    share of E0 = 0.738 / 3.002 = 0.246

T2, experts E2 and E0
    e^1.814 = 6.135     e^1.439 = 4.215     sum = 10.350
    share of E2 = 6.135 / 10.350 = 0.593
    share of E0 = 4.215 / 10.350 = 0.407

T3, experts E3 and E1
    e^1.651 = 5.210     e^1.391 = 4.018     sum = 9.228
    share of E3 = 5.210 / 9.228 = 0.565
    share of E1 = 4.018 / 9.228 = 0.435
```

### The routing table

The routing table is the result of the whole step: for each token, its 2
experts, their shares, and whether the visit stays on the token's GPU or crosses to the
other one. Figure 2 draws the same table.

| Token | Lives on | First expert | Share | Expert lives on | Visit | Second expert | Share | Expert lives on | Visit |
|---|---|---|---|---|---|---|---|---|---|
| T0 | GPU 0 | E3 | 0.676 | GPU 1 | crosses | E1 | 0.324 | GPU 0 | stays |
| T1 | GPU 0 | E2 | 0.754 | GPU 1 | crosses | E0 | 0.246 | GPU 0 | stays |
| T2 | GPU 1 | E2 | 0.593 | GPU 1 | stays | E0 | 0.407 | GPU 0 | crosses |
| T3 | GPU 1 | E3 | 0.565 | GPU 1 | stays | E1 | 0.435 | GPU 0 | crosses |

![Each token and its two chosen experts](../assets/diagrams/ep-routing.svg)

<sub><b>Figure 2.</b> The four tokens, each with its two chosen experts and their shares. An expert box is blue when the expert lives on the token's own GPU and amber when it lives on the other GPU, so the token has to travel. Every token has one blue and one amber expert in this example.</sub>

Every token has one visit that stays and one that crosses. Of the 8 visits,
4 cross the network, 2 from each GPU.

## Load balance and capacity

The router's choices decide how much work each expert gets, and here the work is spread
evenly. The table counts the visits each expert receives once the tokens have been
exchanged.

| Expert | Lives on | Visits it receives | Count |
|---|---|---|---|
| E0 | GPU 0 | T1 from GPU 0, T2 from GPU 1 | 2 |
| E1 | GPU 0 | T0 from GPU 0, T3 from GPU 1 | 2 |
| E2 | GPU 1 | T1 from GPU 0, T2 from GPU 1 | 2 |
| E3 | GPU 1 | T0 from GPU 0, T3 from GPU 1 | 2 |

**Capacity:** an expert has room for a fixed number of visits, so that its input buffer
has a known size. The capacity is the fair load times a factor that allows some slack.

```text
capacity = ceiling of (tokens x k / experts x capacity factor)
         = ceiling of (4 x 2 / 4 x 1.0) = 2 visits per expert
```

Every expert receives exactly 2 visits, one from each GPU, so the load
matches the capacity and no visit is dropped.

### The balance penalty

Nothing forces a trained router to stay this even. Without a correction a router tends
to send every token to the same one or two experts, and the others sit idle. The usual
correction is a penalty added to the loss during training:

```text
penalty = alpha x E x sum over experts of (f_e x P_e)

f_e   = fraction of tokens sent to expert e
      = (number of tokens with e among their chosen experts) / tokens
P_e   = mean probability the router gives expert e
      = mean over tokens of softmax(all E scores of the token)[e]
alpha = a small weight, about 0.01
```

P_e uses a softmax over all 4 scores of a token, unlike the shares, which use
only the chosen 2. The listing gives those probabilities for this example, with
their mean over the tokens in the last row.

```text
              E0      E1      E2      E3
T0     [ 0.017,  0.314,  0.013,  0.656]
T1     [ 0.198,  0.124,  0.606,  0.073]
T2     [ 0.391,  0.030,  0.569,  0.011]
T3     [ 0.019,  0.421,  0.015,  0.546]
mean   [ 0.156,  0.222,  0.301,  0.321]
```

The table multiplies the two quantities for each expert.

| Expert | f_e | P_e | f_e x P_e |
|---|---|---|---|
| E0 | 2 / 4 = 0.50 | 0.156 | 0.078 |
| E1 | 2 / 4 = 0.50 | 0.222 | 0.111 |
| E2 | 2 / 4 = 0.50 | 0.301 | 0.150 |
| E3 | 2 / 4 = 0.50 | 0.321 | 0.161 |

```text
penalty = 0.01 x 4 x 0.500 = 0.0200
```

An expert that receives many tokens and also has a high probability contributes most to
the sum. Minimizing the penalty therefore pushes the router toward an even spread.

## The dispatch all-to-all

The dispatch moves each token's Z row to the GPUs that hold its chosen experts. A
visit to a local expert needs no network. A visit to an expert on the other GPU is
sent. The table lists all 8 visits and what happens to each.

| GPU | Visit | Expert lives on | Action |
|---|---|---|---|
| GPU 0 | Z[T0] for E1 | GPU 0 | keep |
| GPU 0 | Z[T1] for E0 | GPU 0 | keep |
| GPU 0 | Z[T0] for E3 | GPU 1 | send to GPU 1 |
| GPU 0 | Z[T1] for E2 | GPU 1 | send to GPU 1 |
| GPU 1 | Z[T2] for E2 | GPU 1 | keep |
| GPU 1 | Z[T3] for E3 | GPU 1 | keep |
| GPU 1 | Z[T2] for E0 | GPU 0 | send to GPU 0 |
| GPU 1 | Z[T3] for E1 | GPU 0 | send to GPU 0 |

Both GPUs send and receive in the same exchange. The table gives the traffic in each
direction.

| | Sends | Receives |
|---|---|---|
| GPU 0 | Z[T1] for E2, Z[T0] for E3 | Z[T2] for E0, Z[T3] for E1 |
| GPU 1 | Z[T2] for E0, Z[T3] for E1 | Z[T1] for E2, Z[T0] for E3 |

Each GPU sends 2 vectors of 4 numbers and receives 2.

### The buffers after the dispatch

After the exchange each GPU holds, for each of its experts, a buffer with the Z rows
that expert has to process. The listings mark each row as local or received.

```text
GPU 0, ready to run E0 and E1

input of E0
    slot 0   T1, local      [ 0.347, -1.633,  0.205,  1.082]
    slot 1   T2, received   [ 0.726, -1.329,  1.175, -0.572]

input of E1
    slot 0   T0, local      [-1.002,  1.160, -0.984,  0.826]
    slot 1   T3, received   [-1.385,  1.064, -0.509,  0.831]
```

```text
GPU 1, ready to run E2 and E3

input of E2
    slot 0   T1, received   [ 0.347, -1.633,  0.205,  1.082]
    slot 1   T2, local      [ 0.726, -1.329,  1.175, -0.572]

input of E3
    slot 0   T0, received   [-1.002,  1.160, -0.984,  0.826]
    slot 1   T3, local      [-1.385,  1.064, -0.509,  0.831]
```

**Volume:** 2 vectors x 4 numbers x 4 bytes = 32
bytes sent per GPU at 4 bytes a number. In bf16, at 2 bytes a number, it is
16 bytes.

## The expert computations

All 4 experts now run at the same time, 2 on each GPU, and no
GPU waits for the other. An expert multiplies its input by the first matrix, applies a
ReLU (which replaces every negative value by zero), and multiplies by the second matrix:

```text
expert(x) = ReLU(x times first matrix) times second matrix

x: 4 numbers     after the first matrix: 8 numbers     answer: 4 numbers
```

The sections below work through all 8 visits. Each listing gives the
8 values before the ReLU with their terms, the values after it, and the
4 numbers of the answer. In the answer, the values the ReLU set to zero are
left out of the sums because they add nothing. In the first visit the ReLU keeps
3 of the 8 values. This thinning comes from the ReLU and happens in
any feed-forward network.

### Expert 0 on GPU 0

E0 lives on GPU 0 and receives two visits: T1, which is local, and T2, which arrived from GPU 1.

**T1 through E0:** the ReLU keeps 3 of the 8 values and sets the other 5 to zero. This first visit also writes out the products behind each answer.

```text
input x, the Z row of T1
    [ 0.347, -1.633,  0.205,  1.082]

before the ReLU: h = x times the first matrix of E0
h[0] = 0.347 x 0.6 + (-1.633) x (-0.3) + 0.205 x 0.2 + 1.082 x (-0.4) =  0.306
h[1] = 0.347 x (-0.4) + (-1.633) x 0.7 + 0.205 x (-0.3) + 1.082 x 0.1 = -1.235
h[2] = 0.347 x 0.3 + (-1.633) x (-0.2) + 0.205 x 0.8 + 1.082 x (-0.3) =  0.270
h[3] = 0.347 x 0.2 + (-1.633) x 0.5 + 0.205 x (-0.1) + 1.082 x 0.7    = -0.011
h[4] = 0.347 x (-0.1) + (-1.633) x 0.4 + 0.205 x 0.3 + 1.082 x 0.2    = -0.410
h[5] = 0.347 x 0.5 + (-1.633) x (-0.2) + 0.205 x 0.4 + 1.082 x (-0.6) = -0.067
h[6] = 0.347 x (-0.3) + (-1.633) x 0.6 + 0.205 x (-0.5) + 1.082 x 0.3 = -0.862
h[7] = 0.347 x 0.4 + (-1.633) x (-0.1) + 0.205 x 0.2 + 1.082 x 0.5    =  0.884

after the ReLU
    [ 0.306,  0.000,  0.270,  0.000,  0.000,  0.000,  0.000,  0.884]

answer: the values that survive, times the second matrix of E0
out[0] = 0.306 x 0.3 + 0.270 x 0.4 + 0.884 x (-0.2)
       = 0.092 + 0.108 + (-0.177) = 0.023
out[1] = 0.306 x (-0.2) + 0.270 x (-0.1) + 0.884 x 0.1
       = (-0.061) + (-0.027) + 0.088 = 0.000
out[2] = 0.306 x 0.4 + 0.270 x 0.2 + 0.884 x 0.4
       = 0.123 + 0.054 + 0.354 = 0.530
out[3] = 0.306 x (-0.1) + 0.270 x (-0.4) + 0.884 x (-0.3)
       = (-0.031) + (-0.108) + (-0.265) = -0.404

E0(T1) = [ 0.023,  0.000,  0.530, -0.404]
```

**T2 through E0:** the ReLU keeps 4 of the 8 values and sets the other 4 to zero.

```text
input x, the Z row of T2
    [ 0.726, -1.329,  1.175, -0.572]

before the ReLU: h = x times the first matrix of E0
h[0] = 0.726 x 0.6 + (-1.329) x (-0.3) + 1.175 x 0.2 + (-0.572) x (-0.4) =  1.298
h[1] = 0.726 x (-0.4) + (-1.329) x 0.7 + 1.175 x (-0.3) + (-0.572) x 0.1 = -1.630
h[2] = 0.726 x 0.3 + (-1.329) x (-0.2) + 1.175 x 0.8 + (-0.572) x (-0.3) =  1.595
h[3] = 0.726 x 0.2 + (-1.329) x 0.5 + 1.175 x (-0.1) + (-0.572) x 0.7    = -1.037
h[4] = 0.726 x (-0.1) + (-1.329) x 0.4 + 1.175 x 0.3 + (-0.572) x 0.2    = -0.366
h[5] = 0.726 x 0.5 + (-1.329) x (-0.2) + 1.175 x 0.4 + (-0.572) x (-0.6) =  1.442
h[6] = 0.726 x (-0.3) + (-1.329) x 0.6 + 1.175 x (-0.5) + (-0.572) x 0.3 = -1.774
h[7] = 0.726 x 0.4 + (-1.329) x (-0.1) + 1.175 x 0.2 + (-0.572) x 0.5    =  0.372

after the ReLU
    [ 1.298,  0.000,  1.595,  0.000,  0.000,  1.442,  0.000,  0.372]

answer: the values that survive, times the second matrix of E0
out[0] = 1.298 x 0.3 + 1.595 x 0.4 + 1.442 x (-0.3) + 0.372 x (-0.2)    =  0.520
out[1] = 1.298 x (-0.2) + 1.595 x (-0.1) + 1.442 x 0.2 + 0.372 x 0.1    = -0.093
out[2] = 1.298 x 0.4 + 1.595 x 0.2 + 1.442 x (-0.1) + 0.372 x 0.4       =  0.843
out[3] = 1.298 x (-0.1) + 1.595 x (-0.4) + 1.442 x 0.5 + 0.372 x (-0.3) = -0.159

E0(T2) = [ 0.520, -0.093,  0.843, -0.159]
```

### Expert 1 on GPU 0

E1 lives on GPU 0 and receives two visits: T0, which is local, and T3, which arrived from GPU 1.

**T0 through E1:** the ReLU keeps 4 of the 8 values and sets the other 4 to zero.

```text
input x, the Z row of T0
    [-1.002,  1.160, -0.984,  0.826]

before the ReLU: h = x times the first matrix of E1
h[0] = (-1.002) x 0.4 + 1.160 x (-0.5) + (-0.984) x 0.3 + 0.826 x (-0.1) = -1.358
h[1] = (-1.002) x 0.5 + 1.160 x 0.3 + (-0.984) x (-0.2) + 0.826 x 0.4    =  0.374
h[2] = (-1.002) x (-0.3) + 1.160 x 0.6 + (-0.984) x 0.4 + 0.826 x (-0.5) =  0.190
h[3] = (-1.002) x 0.1 + 1.160 x (-0.4) + (-0.984) x 0.5 + 0.826 x 0.3    = -0.808
h[4] = (-1.002) x (-0.2) + 1.160 x 0.3 + (-0.984) x (-0.3) + 0.826 x 0.6 =  1.339
h[5] = (-1.002) x 0.6 + 1.160 x (-0.1) + (-0.984) x 0.2 + 0.826 x (-0.4) = -1.245
h[6] = (-1.002) x 0.2 + 1.160 x 0.4 + (-0.984) x (-0.1) + 0.826 x 0.5    =  0.775
h[7] = (-1.002) x (-0.4) + 1.160 x 0.2 + (-0.984) x 0.6 + 0.826 x (-0.3) = -0.206

after the ReLU
    [ 0.000,  0.374,  0.190,  0.000,  1.339,  0.000,  0.775,  0.000]

answer: the values that survive, times the second matrix of E1
out[0] = 0.374 x (-0.3) + 0.190 x 0.4 + 1.339 x 0.3 + 0.775 x (-0.2)    =  0.210
out[1] = 0.374 x 0.1 + 0.190 x (-0.2) + 1.339 x (-0.1) + 0.775 x 0.4    =  0.176
out[2] = 0.374 x 0.5 + 0.190 x 0.3 + 1.339 x 0.4 + 0.775 x 0.1          =  0.857
out[3] = 0.374 x (-0.2) + 0.190 x 0.1 + 1.339 x (-0.3) + 0.775 x (-0.1) = -0.535

E1(T0) = [ 0.210,  0.176,  0.857, -0.535]
```

**T3 through E1:** the ReLU keeps 5 of the 8 values and sets the other 3 to zero.

```text
input x, the Z row of T3
    [-1.385,  1.064, -0.509,  0.831]

before the ReLU: h = x times the first matrix of E1
h[0] = (-1.385) x 0.4 + 1.064 x (-0.5) + (-0.509) x 0.3 + 0.831 x (-0.1) = -1.322
h[1] = (-1.385) x 0.5 + 1.064 x 0.3 + (-0.509) x (-0.2) + 0.831 x 0.4    =  0.061
h[2] = (-1.385) x (-0.3) + 1.064 x 0.6 + (-0.509) x 0.4 + 0.831 x (-0.5) =  0.435
h[3] = (-1.385) x 0.1 + 1.064 x (-0.4) + (-0.509) x 0.5 + 0.831 x 0.3    = -0.569
h[4] = (-1.385) x (-0.2) + 1.064 x 0.3 + (-0.509) x (-0.3) + 0.831 x 0.6 =  1.247
h[5] = (-1.385) x 0.6 + 1.064 x (-0.1) + (-0.509) x 0.2 + 0.831 x (-0.4) = -1.372
h[6] = (-1.385) x 0.2 + 1.064 x 0.4 + (-0.509) x (-0.1) + 0.831 x 0.5    =  0.615
h[7] = (-1.385) x (-0.4) + 1.064 x 0.2 + (-0.509) x 0.6 + 0.831 x (-0.3) =  0.212

after the ReLU
    [ 0.000,  0.061,  0.435,  0.000,  1.247,  0.000,  0.615,  0.212]

answer: the values that survive, times the second matrix of E1
out[0] = 0.061 x (-0.3) + 0.435 x 0.4 + 1.247 x 0.3 + 0.615 x (-0.2) + 0.212 x 0.5    =  0.513
out[1] = 0.061 x 0.1 + 0.435 x (-0.2) + 1.247 x (-0.1) + 0.615 x 0.4 + 0.212 x (-0.3) = -0.023
out[2] = 0.061 x 0.5 + 0.435 x 0.3 + 1.247 x 0.4 + 0.615 x 0.1 + 0.212 x 0.2          =  0.764
out[3] = 0.061 x (-0.2) + 0.435 x 0.1 + 1.247 x (-0.3) + 0.615 x (-0.1) + 0.212 x 0.4 = -0.319

E1(T3) = [ 0.513, -0.023,  0.764, -0.319]
```

### Expert 2 on GPU 1

E2 lives on GPU 1 and receives two visits: T1, which arrived from GPU 0, and T2, which is local.

**T1 through E2:** the ReLU keeps 4 of the 8 values and sets the other 4 to zero.

```text
input x, the Z row of T1
    [ 0.347, -1.633,  0.205,  1.082]

before the ReLU: h = x times the first matrix of E2
h[0] = 0.347 x (-0.2) + (-1.633) x 0.5 + 0.205 x 0.1 + 1.082 x (-0.4) = -1.298
h[1] = 0.347 x 0.6 + (-1.633) x (-0.4) + 0.205 x 0.3 + 1.082 x 0.2    =  1.139
h[2] = 0.347 x 0.4 + (-1.633) x (-0.1) + 0.205 x (-0.5) + 1.082 x 0.6 =  0.848
h[3] = 0.347 x (-0.3) + (-1.633) x 0.6 + 0.205 x 0.4 + 1.082 x (-0.1) = -1.110
h[4] = 0.347 x 0.5 + (-1.633) x (-0.2) + 0.205 x 0.6 + 1.082 x (-0.3) =  0.299
h[5] = 0.347 x 0.1 + (-1.633) x 0.4 + 0.205 x (-0.3) + 1.082 x 0.5    = -0.139
h[6] = 0.347 x (-0.4) + (-1.633) x 0.3 + 0.205 x 0.2 + 1.082 x 0.1    = -0.480
h[7] = 0.347 x 0.3 + (-1.633) x (-0.5) + 0.205 x 0.4 + 1.082 x (-0.2) =  0.786

after the ReLU
    [ 0.000,  1.139,  0.848,  0.000,  0.299,  0.000,  0.000,  0.786]

answer: the values that survive, times the second matrix of E2
out[0] = 1.139 x (-0.2) + 0.848 x 0.3 + 0.299 x (-0.4) + 0.786 x (-0.1) = -0.171
out[1] = 1.139 x 0.5 + 0.848 x (-0.1) + 0.299 x 0.2 + 0.786 x 0.3       =  0.780
out[2] = 1.139 x 0.3 + 0.848 x 0.5 + 0.299 x 0.1 + 0.786 x (-0.5)       =  0.403
out[3] = 1.139 x (-0.4) + 0.848 x 0.2 + 0.299 x (-0.3) + 0.786 x 0.2    = -0.218

E2(T1) = [-0.171,  0.780,  0.403, -0.218]
```

**T2 through E2:** the ReLU keeps 3 of the 8 values and sets the other 5 to zero.

```text
input x, the Z row of T2
    [ 0.726, -1.329,  1.175, -0.572]

before the ReLU: h = x times the first matrix of E2
h[0] = 0.726 x (-0.2) + (-1.329) x 0.5 + 1.175 x 0.1 + (-0.572) x (-0.4) = -0.463
h[1] = 0.726 x 0.6 + (-1.329) x (-0.4) + 1.175 x 0.3 + (-0.572) x 0.2    =  1.205
h[2] = 0.726 x 0.4 + (-1.329) x (-0.1) + 1.175 x (-0.5) + (-0.572) x 0.6 = -0.507
h[3] = 0.726 x (-0.3) + (-1.329) x 0.6 + 1.175 x 0.4 + (-0.572) x (-0.1) = -0.488
h[4] = 0.726 x 0.5 + (-1.329) x (-0.2) + 1.175 x 0.6 + (-0.572) x (-0.3) =  1.505
h[5] = 0.726 x 0.1 + (-1.329) x 0.4 + 1.175 x (-0.3) + (-0.572) x 0.5    = -1.097
h[6] = 0.726 x (-0.4) + (-1.329) x 0.3 + 1.175 x 0.2 + (-0.572) x 0.1    = -0.511
h[7] = 0.726 x 0.3 + (-1.329) x (-0.5) + 1.175 x 0.4 + (-0.572) x (-0.2) =  1.466

after the ReLU
    [ 0.000,  1.205,  0.000,  0.000,  1.505,  0.000,  0.000,  1.466]

answer: the values that survive, times the second matrix of E2
out[0] = 1.205 x (-0.2) + 1.505 x (-0.4) + 1.466 x (-0.1) = -0.990
out[1] = 1.205 x 0.5 + 1.505 x 0.2 + 1.466 x 0.3          =  1.344
out[2] = 1.205 x 0.3 + 1.505 x 0.1 + 1.466 x (-0.5)       = -0.221
out[3] = 1.205 x (-0.4) + 1.505 x (-0.3) + 1.466 x 0.2    = -0.640

E2(T2) = [-0.990,  1.344, -0.221, -0.640]
```

### Expert 3 on GPU 1

E3 lives on GPU 1 and receives two visits: T0, which arrived from GPU 0, and T3, which is local.

**T0 through E3:** the ReLU keeps 5 of the 8 values and sets the other 3 to zero.

```text
input x, the Z row of T0
    [-1.002,  1.160, -0.984,  0.826]

before the ReLU: h = x times the first matrix of E3
h[0] = (-1.002) x 0.3 + 1.160 x (-0.4) + (-0.984) x 0.2 + 0.826 x (-0.5) = -1.374
h[1] = (-1.002) x (-0.1) + 1.160 x 0.6 + (-0.984) x 0.4 + 0.826 x 0.2    =  0.568
h[2] = (-1.002) x 0.5 + 1.160 x (-0.2) + (-0.984) x 0.3 + 0.826 x (-0.4) = -1.359
h[3] = (-1.002) x 0.4 + 1.160 x 0.1 + (-0.984) x (-0.5) + 0.826 x 0.6    =  0.703
h[4] = (-1.002) x (-0.6) + 1.160 x 0.4 + (-0.984) x 0.1 + 0.826 x 0.3    =  1.215
h[5] = (-1.002) x 0.2 + 1.160 x (-0.5) + (-0.984) x 0.6 + 0.826 x (-0.1) = -1.453
h[6] = (-1.002) x 0.1 + 1.160 x 0.3 + (-0.984) x (-0.2) + 0.826 x 0.5    =  0.858
h[7] = (-1.002) x (-0.3) + 1.160 x 0.2 + (-0.984) x (-0.1) + 0.826 x 0.4 =  0.961

after the ReLU
    [ 0.000,  0.568,  0.000,  0.703,  1.215,  0.000,  0.858,  0.961]

answer: the values that survive, times the second matrix of E3
out[0] = 0.568 x (-0.4) + 0.703 x 0.5 + 1.215 x (-0.2) + 0.858 x (-0.1) + 0.961 x 0.3 =  0.084
out[1] = 0.568 x 0.2 + 0.703 x 0.3 + 1.215 x 0.4 + 0.858 x 0.2 + 0.961 x 0.1          =  1.078
out[2] = 0.568 x 0.5 + 0.703 x (-0.2) + 1.215 x 0.1 + 0.858 x (-0.4) + 0.961 x 0.2    =  0.114
out[3] = 0.568 x (-0.1) + 0.703 x 0.1 + 1.215 x 0.5 + 0.858 x 0.6 + 0.961 x (-0.5)    =  0.655

E3(T0) = [ 0.084,  1.078,  0.114,  0.655]
```

**T3 through E3:** the ReLU keeps 5 of the 8 values and sets the other 3 to zero.

```text
input x, the Z row of T3
    [-1.385,  1.064, -0.509,  0.831]

before the ReLU: h = x times the first matrix of E3
h[0] = (-1.385) x 0.3 + 1.064 x (-0.4) + (-0.509) x 0.2 + 0.831 x (-0.5) = -1.358
h[1] = (-1.385) x (-0.1) + 1.064 x 0.6 + (-0.509) x 0.4 + 0.831 x 0.2    =  0.739
h[2] = (-1.385) x 0.5 + 1.064 x (-0.2) + (-0.509) x 0.3 + 0.831 x (-0.4) = -1.390
h[3] = (-1.385) x 0.4 + 1.064 x 0.1 + (-0.509) x (-0.5) + 0.831 x 0.6    =  0.305
h[4] = (-1.385) x (-0.6) + 1.064 x 0.4 + (-0.509) x 0.1 + 0.831 x 0.3    =  1.455
h[5] = (-1.385) x 0.2 + 1.064 x (-0.5) + (-0.509) x 0.6 + 0.831 x (-0.1) = -1.198
h[6] = (-1.385) x 0.1 + 1.064 x 0.3 + (-0.509) x (-0.2) + 0.831 x 0.5    =  0.698
h[7] = (-1.385) x (-0.3) + 1.064 x 0.2 + (-0.509) x (-0.1) + 0.831 x 0.4 =  1.012

after the ReLU
    [ 0.000,  0.739,  0.000,  0.305,  1.455,  0.000,  0.698,  1.012]

answer: the values that survive, times the second matrix of E3
out[0] = 0.739 x (-0.4) + 0.305 x 0.5 + 1.455 x (-0.2) + 0.698 x (-0.1) + 1.012 x 0.3 = -0.200
out[1] = 0.739 x 0.2 + 0.305 x 0.3 + 1.455 x 0.4 + 0.698 x 0.2 + 1.012 x 0.1          =  1.062
out[2] = 0.739 x 0.5 + 0.305 x (-0.2) + 1.455 x 0.1 + 0.698 x (-0.4) + 1.012 x 0.2    =  0.377
out[3] = 0.739 x (-0.1) + 0.305 x 0.1 + 1.455 x 0.5 + 0.698 x 0.6 + 1.012 x (-0.5)    =  0.597

E3(T3) = [-0.200,  1.062,  0.377,  0.597]
```

### All eight answers

The table collects the answer of every visit, grouped by expert.

| Expert | Lives on | Token | Answer |
|---|---|---|---|
| E0 | GPU 0 | T1 | `[ 0.023,  0.000,  0.530, -0.404]` |
| E0 | GPU 0 | T2 | `[ 0.520, -0.093,  0.843, -0.159]` |
| E1 | GPU 0 | T0 | `[ 0.210,  0.176,  0.857, -0.535]` |
| E1 | GPU 0 | T3 | `[ 0.513, -0.023,  0.764, -0.319]` |
| E2 | GPU 1 | T1 | `[-0.171,  0.780,  0.403, -0.218]` |
| E2 | GPU 1 | T2 | `[-0.990,  1.344, -0.221, -0.640]` |
| E3 | GPU 1 | T0 | `[ 0.084,  1.078,  0.114,  0.655]` |
| E3 | GPU 1 | T3 | `[-0.200,  1.062,  0.377,  0.597]` |

## The return all-to-all

Each GPU now holds answers that belong to tokens on the other GPU, and the second
all-to-all sends them home. It mirrors the dispatch: every answer goes back along the
path its token came by. The table lists what each GPU computed and where each answer
goes.

| GPU | Answer | Token lives on | Action |
|---|---|---|---|
| GPU 0 | E0(T2) | GPU 1 | send to GPU 1 |
| GPU 0 | E1(T3) | GPU 1 | send to GPU 1 |
| GPU 0 | E0(T1) | GPU 0 | keep |
| GPU 0 | E1(T0) | GPU 0 | keep |
| GPU 1 | E2(T1) | GPU 0 | send to GPU 0 |
| GPU 1 | E3(T0) | GPU 0 | send to GPU 0 |
| GPU 1 | E2(T2) | GPU 1 | keep |
| GPU 1 | E3(T3) | GPU 1 | keep |

Again both GPUs send and receive at once. The table gives the traffic.

| | Sends | Receives |
|---|---|---|
| GPU 0 | E0(T2), E1(T3) | E2(T1), E3(T0) |
| GPU 1 | E2(T1), E3(T0) | E0(T2), E1(T3) |

After the return, each GPU holds both answers for each of its own tokens. The listings
mark each answer as computed on the GPU or received.

```text
GPU 0, tokens T0 and T1
  T0
    E1(T0) = [ 0.210,  0.176,  0.857, -0.535]   computed here by E1
    E3(T0) = [ 0.084,  1.078,  0.114,  0.655]   received from GPU 1
  T1
    E0(T1) = [ 0.023,  0.000,  0.530, -0.404]   computed here by E0
    E2(T1) = [-0.171,  0.780,  0.403, -0.218]   received from GPU 1
```

```text
GPU 1, tokens T2 and T3
  T2
    E2(T2) = [-0.990,  1.344, -0.221, -0.640]   computed here by E2
    E0(T2) = [ 0.520, -0.093,  0.843, -0.159]   received from GPU 0
  T3
    E3(T3) = [-0.200,  1.062,  0.377,  0.597]   computed here by E3
    E1(T3) = [ 0.513, -0.023,  0.764, -0.319]   received from GPU 0
```

**Volume:** 2 vectors x 4 numbers x 4 bytes = 32
bytes sent per GPU, the same as the dispatch.

## Combining the answers

Each GPU adds up the two answers of each of its tokens, weighted by the shares. This
step is local.

```text
mixed[token] = sum over the token's 2 chosen experts of share(token, expert) x expert(token)
```

### On GPU 0

GPU 0 combines the answers for T0 and T1.

```text
T0 on GPU 0
mixed = 0.676 x [ 0.084,  1.078,  0.114,  0.655]   E3
      + 0.324 x [ 0.210,  0.176,  0.857, -0.535]   E1

mix[0] = 0.676 x 0.084 + 0.324 x 0.210 = 0.057 + 0.068 = 0.125
mix[1] = 0.676 x 1.078 + 0.324 x 0.176 = 0.729 + 0.057 = 0.786
mix[2] = 0.676 x 0.114 + 0.324 x 0.857 = 0.077 + 0.278 = 0.355
mix[3] = 0.676 x 0.655 + 0.324 x (-0.535) = 0.443 + (-0.173) = 0.269

mixed[T0] = [ 0.125,  0.786,  0.355,  0.269]
```

```text
T1 on GPU 0
mixed = 0.754 x [-0.171,  0.780,  0.403, -0.218]   E2
      + 0.246 x [ 0.023,  0.000,  0.530, -0.404]   E0

mix[0] = 0.754 x (-0.171) + 0.246 x 0.023 = (-0.129) + 0.006 = -0.124
mix[1] = 0.754 x 0.780 + 0.246 x 0.000 = 0.589 + 0.000 = 0.589
mix[2] = 0.754 x 0.403 + 0.246 x 0.530 = 0.304 + 0.130 = 0.434
mix[3] = 0.754 x (-0.218) + 0.246 x (-0.404) = (-0.165) + (-0.099) = -0.264

mixed[T1] = [-0.124,  0.589,  0.434, -0.264]
```

### On GPU 1

GPU 1 combines the answers for T2 and T3.

```text
T2 on GPU 1
mixed = 0.593 x [-0.990,  1.344, -0.221, -0.640]   E2
      + 0.407 x [ 0.520, -0.093,  0.843, -0.159]   E0

mix[0] = 0.593 x (-0.990) + 0.407 x 0.520 = (-0.587) + 0.212 = -0.375
mix[1] = 0.593 x 1.344 + 0.407 x (-0.093) = 0.796 + (-0.038) = 0.758
mix[2] = 0.593 x (-0.221) + 0.407 x 0.843 = (-0.131) + 0.343 = 0.212
mix[3] = 0.593 x (-0.640) + 0.407 x (-0.159) = (-0.380) + (-0.065) = -0.444

mixed[T2] = [-0.375,  0.758,  0.212, -0.444]
```

```text
T3 on GPU 1
mixed = 0.565 x [-0.200,  1.062,  0.377,  0.597]   E3
      + 0.435 x [ 0.513, -0.023,  0.764, -0.319]   E1

mix[0] = 0.565 x (-0.200) + 0.435 x 0.513 = (-0.113) + 0.223 = 0.110
mix[1] = 0.565 x 1.062 + 0.435 x (-0.023) = 0.600 + (-0.010) = 0.589
mix[2] = 0.565 x 0.377 + 0.435 x 0.764 = 0.213 + 0.332 = 0.546
mix[3] = 0.565 x 0.597 + 0.435 x (-0.319) = 0.337 + (-0.139) = 0.198

mixed[T3] = [ 0.110,  0.589,  0.546,  0.198]
```

## The residual and the output

Each GPU adds the mixed answer back to Y, the values its tokens had before the layer.
This residual addition is local as well.

```text
output = Y + mixed
```

```text
GPU 0
  T0   Y      = [-1.240,  1.866, -1.214,  1.387]
       mixed  = [ 0.125,  0.786,  0.355,  0.269]
       output = [-1.115,  2.652, -0.859,  1.656]
  T1   Y      = [ 0.613, -2.030,  0.424,  1.594]
       mixed  = [-0.124,  0.589,  0.434, -0.264]
       output = [ 0.489, -1.441,  0.858,  1.330]

GPU 1
  T2   Y      = [ 1.155, -1.549,  1.746, -0.553]
       mixed  = [-0.375,  0.758,  0.212, -0.444]
       output = [ 0.780, -0.791,  1.958, -0.997]
  T3   Y      = [-1.911,  1.513, -0.686,  1.187]
       mixed  = [ 0.110,  0.589,  0.546,  0.198]
       output = [-1.801,  2.102, -0.140,  1.385]
```

These are the outputs of the block:

```text
GPU 0   output[T0] = [-1.115,  2.652, -0.859,  1.656]
GPU 0   output[T1] = [ 0.489, -1.441,  0.858,  1.330]
GPU 1   output[T2] = [ 0.780, -0.791,  1.958, -0.997]
GPU 1   output[T3] = [-1.801,  2.102, -0.140,  1.385]
```

The same layer computed in one place, with all 4 experts and all 4
tokens together, gives these outputs to within 1e-12. Splitting the experts across
GPUs changes where the work happens and leaves the result alone.

## The whole layer at a glance

One layer is five steps, and two of them use the network. Figure 3 draws the steps
on the two GPUs, and the table lists the four phases of the forward pass.

![One layer in five steps on two GPUs](../assets/diagrams/ep-flow.svg)

<sub><b>Figure 3.</b> One mixture of experts layer as five steps on two GPU lanes: route, dispatch, experts, return and combine. The two amber steps are the all-to-all exchanges and are the only ones that use the network. Routing and combining are local, and the experts on both GPUs compute at the same time.</sub>

| Phase | What each GPU does | Communication |
|---|---|---|
| 1. Before the experts | Embedding, layer norm, attention among its own 2 tokens, residual, layer norm. The result is Z | None |
| 2. Routing | Scores its tokens against all 4 experts, keeps the top 2, computes the shares | None |
| 3. Expert parallelism | Sends Z rows to the other GPU's experts, runs its own 2 experts, sends the answers back | Two all-to-all exchanges |
| 4. Combine and residual | Adds the answers weighted by the shares, then adds Y | None |

The table repeats the routing decision of phase 2, which fixes all the traffic of
phase 3.

| Token | Lives on | Chosen experts |
|---|---|---|
| T0 | GPU 0 | E3 (other GPU) and E1 (local) |
| T1 | GPU 0 | E2 (other GPU) and E0 (local) |
| T2 | GPU 1 | E2 (local) and E0 (other GPU) |
| T3 | GPU 1 | E3 (local) and E1 (other GPU) |

### Communication in one layer

The communication of one layer comes to the following.

- One layer runs exactly two all-to-all exchanges, the dispatch and the return.
- Both run in both directions: every GPU sends and receives in each.
- Each GPU sends 2 x 2 vectors x 4 numbers x 4 bytes =
  64 bytes per layer in this example.

The general formula counts every visit as if it crossed the network:

```text
bytes per GPU per layer = 2 x (tokens / GPUs) x k x hidden size x bytes per number
                        = 2 x 2 x 2 x 4 x 4 = 128
```

The formula gives 128 bytes and the example sends 64, because half of the
visits here go to a local expert and never touch the network. The formula is an upper
limit. With many GPUs almost every visit crosses and the limit is nearly reached.

## Memory, compute and communication

Expert parallelism divides the expert weights and the expert computation among the
GPUs, and it pays with a communication volume that does not shrink as GPUs are added.
This section derives the three quantities and then puts numbers on them for a layer
the size of Mixtral 8x7B's.

### Notation

The formulas use the symbols in the table.

| Symbol | Meaning |
|---|---|
| E | Number of experts |
| k | Experts chosen per token |
| N | Number of GPUs. The formulas assume E = N, one expert per GPU |
| B | Tokens in a batch |
| d | Hidden size, the numbers per token |
| d_ff | Inner width of a feed-forward network |
| P | Bytes per number, 2 in bf16 |

### Memory

Expert parallelism divides the memory for expert weights by the number of GPUs. A
dense feed-forward network has two matrices, d x d_ff and d_ff x d. A mixture of
experts layer holds E such networks.

```text
dense network            2 x d x d_ff               numbers
all E experts, one GPU   E x 2 x d x d_ff x P       bytes
E experts over N GPUs    (E / N) x 2 x d x d_ff x P bytes per GPU

reduction = (E x 2 x d x d_ff x P) / ((E / N) x 2 x d x d_ff x P) = N
```

In the example on this page, all 4 experts on one GPU take 4 x
64 x 4 = 1024 bytes, and each of the 2 GPUs
holds 512 bytes, which is 2 times less. With 8
GPUs and 8 experts, each GPU holds one eighth of the expert weights.

**The same compute as a dense model:** the comparison that matters more keeps the
computation per token equal to that of a dense model. A token runs through k experts,
so each expert is made k times narrower than the dense network.

```text
inner width of an expert = d_ff / k

dense network                  2 x d x d_ff
all E experts                  E x 2 x d x (d_ff / k) = (E / k) x 2 x d x d_ff
one GPU, one expert (N = E)    2 x d x (d_ff / k)
```

Each GPU then holds one narrow expert, 1/k of the dense network, and each token costs
the same computation as in the dense model. The whole system holds E / k times the
weights of the dense network. A larger model for the same computation per token is the
reason to build a mixture of experts.

### Compute

Expert parallelism divides the time of the expert computation by the number of GPUs,
provided the load is balanced. Count one multiply and one add as two floating-point
operations (FLOPs), so a matrix product of d by d_ff costs 2 x d x d_ff.

```text
dense network, one token       4 x d x d_ff          two matrix products
mixture of experts, one token  k x 4 x d x d_ff      k experts run
```

In the example on this page one visit costs 4 x 4 x 8 = 128
FLOPs and one token costs 2 x 128 = 256.

**All experts on one GPU:** with B tokens, each expert receives B x k / E visits on
average, and the one GPU works through the E experts one after another.

```text
work = E x (B x k / E) x 4 x d x d_ff = B x k x 4 x d x d_ff
```

**One expert per GPU:** each GPU receives B x k / E visits and runs only its own expert,
and all GPUs run at the same time.

```text
work per GPU = (B x k / E) x 4 x d x d_ff

speedup = (B x k x 4 x d x d_ff) / ((B x k / E) x 4 x d x d_ff) = E
```

The speedup is E because the notation puts one expert on each GPU, so it is the number
of GPUs. On this page, with 4 experts on 2 GPUs, each GPU runs
4 of the 8 visits and the speedup is 2x. The
figure counts the expert computation only and assumes an even load. The time of the two
all-to-all exchanges is not in it.

### Communication volume

The volume of the two all-to-all exchanges depends on k, B and d, and on neither the
number of experts nor the number of GPUs. Each GPU starts with B / N tokens, and each
token goes to k experts. Visits to a local expert stay, and the rest cross the network.

```text
visits sent per GPU    = k x (B / N) x (1 - 1 / N)      close to k x B / N for large N
bytes sent per GPU     = k x (B / N) x d x P            one exchange, at most

summed over the N GPUs
dispatch               = k x B x d x P    bytes
return                 = k x B x d x P    bytes
total                  = 2 x k x B x d x P bytes per layer
```

On this page the first line gives 2 x 2 x (1 - 1 / 2) =
2 visits sent per GPU, which is what the
routing table shows. The summed limit for one exchange is 2 x 4 x
4 x 4 = 128 bytes, and the example sends 64.
More GPUs do not change the total. They spread the same bytes over more links.

### A Mixtral-sized layer

The table gives the sizes of one layer of a model shaped like Mixtral 8x7B, with one
expert per GPU.

| Symbol | Value |
|---|---|
| E | 8 |
| k | 2 |
| N | 8 GPUs |
| d | 4,096 |
| d_ff | 14,336 |
| B | 1,024 tokens |
| P | 2 bytes (bf16) |

**Memory:**

```text
weights of one expert, on one GPU   2 x 4,096 x 14,336 = 117.4 million numbers = 234.9 MB
all 8 experts on one GPU            8 x 234.9 MB = 1.88 GB
reduction                           8x
```

**Compute:** the time uses 989 TFLOPS, the peak rate of an H100 GPU in
bf16, so it is a lower limit for the expert computation.

```text
FLOPs per token                2 x 4 x 4,096 x 14,336 = 470 million
one GPU, experts in turn       1,024 x 470 million = 481 GFLOPs
one GPU of 8, its own expert   256 visits (B x k / E), 60 GFLOPs
speedup                        8x

time for the experts, per layer   60 GFLOPs / 989 TFLOPS = 0.06 ms
```

**Communication:** the estimate sends the whole volume of the layer through a link of
25 GB/s, the rate of InfiniBand HDR at 200 Gb/s.

```text
total = 2 x k x B x d x P
      = 2 x 2 x 1,024 x 4,096 x 2
      = 33.6 MB per layer

time  = 33.6 MB / 25 GB/s = 1.34 ms per layer
```

### Compute against communication

Over InfiniBand the all-to-all takes far longer than the experts it serves.
Figure 4 draws the three times, and the listing gives the ratio.

```text
experts compute            0.06 ms
all-to-all, InfiniBand     1.34 ms
ratio                      22x
```

![Compute time against all-to-all time for a Mixtral-sized layer](../assets/diagrams/ep-ratio.svg)

<sub><b>Figure 4.</b> Three times for one Mixtral-sized layer: the experts computing on one GPU, the two all-to-all exchanges over InfiniBand at 25 GB/s, and the same exchanges over NVLink at 600 GB/s. Over InfiniBand the exchanges take about 22 times as long as the computation. Over NVLink the two are about equal.</sub>

The experts finish in a small fraction of the time the exchange needs. Expert
parallelism across machines is therefore limited by communication, and the 8x
speedup of the expert computation does not carry over to the layer. On these numbers
one GPU running all 8 experts in turn needs 0.49 ms. Eight GPUs
joined by InfiniBand need 0.06 + 1.34 =
1.40 ms, which is slower.

### Summary

The table collects the formulas and their values for the Mixtral-sized layer.

| Quantity | Formula | Mixtral-sized layer |
|---|---|---|
| Memory reduction | N | 8x (234.9 MB against 1.88 GB) |
| Speedup of the expert computation | E | 8x |
| Weights for the same compute per token | (E / k) x dense | 4x |
| Dispatch volume | k x B x d x P | 16.8 MB per layer |
| Return volume | k x B x d x P | 16.8 MB per layer |
| Total volume | 2 x k x B x d x P | 33.6 MB per layer |
| Compute time against all-to-all time, InfiniBand | | 0.05x (the all-to-all takes 22 times as long) |

### Keep it inside one machine

Expert parallelism works best when all the experts sit on GPUs of one machine. NVLink,
which joins the GPUs inside a machine, carries about 600 GB/s against the
25 GB/s of InfiniBand between machines. That is 24 times
the rate, and it brings the all-to-all down to 0.06 ms,
0.9 times the compute time. A model with 8 experts fits the
8 GPUs of one such machine. The table sets what expert parallelism gives
against what it costs.

| What it gives | What it costs |
|---|---|
| A larger model for the same compute: each GPU stores only its own experts | Communication limits it on slow links: the all-to-all takes 22 times the compute time over InfiniBand |
| The same FLOPs per token whatever the number of experts: only k of E run | The router needs a balance penalty, or a few experts take all the tokens and the rest sit idle |
| More GPUs hold more experts at the same memory per GPU | Batches must be large enough to keep every expert busy |
| No GPU waits: all of them compute and exchange at the same time | Two all-to-all exchanges in every layer |

## What to remember

- The layer split across 2 GPUs gives the output of the unsplit layer, to within
  1e-12. Expert parallelism moves the work and does not change the result.
- The router gives each token 2 experts and two shares that sum to 1. Here each
  of the 4 experts receives 2 visits, and 4 of
  the 8 visits cross the network.
- One layer runs two all-to-all exchanges. In this example each GPU sends 32
  bytes in each, 64 bytes per layer.
- With one expert per GPU, the memory for expert weights and the time of the expert
  computation both fall by the number of GPUs. The communication volume, 2 x k x B x d
  x P, does not fall.
- For a Mixtral-sized layer the experts take 0.06 ms and the
  all-to-all takes 1.34 ms over InfiniBand and 0.06 ms
  over NVLink.

These numbers say where expert parallelism belongs. It suits a model whose experts do
not fit on one GPU, on GPUs joined by a fast link inside one machine. Across machines
the all-to-all costs more time than the parallel experts save. The even load on this
page is a property of the chosen weights, and a trained router keeps it only with the
balance penalty. The times in the last section are estimates from peak rates, with the
whole volume of a layer sent through one link. This page measures none of them.
